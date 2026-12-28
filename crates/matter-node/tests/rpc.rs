//! The RPC, against a real chain over real HTTP.
//!
//! These are the calls the website, the wallet and SWARMTR make, so they are
//! tested the way those callers make them: over a socket, as JSON.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use matter_core::codec::Canonical;
use matter_core::hash::hex;
use matter_core::keys::SecretKey;
use matter_core::{params, Tx, TxBody, TxKind};
use matter_node::{genesis, Datasets, DiskKv, NodeChain, State};
use matter_p2p::{Config, Service};

fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("mrpc-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Tests run in parallel in one process and redb holds its database
/// exclusively, so every test needs a directory of its own.
fn unique_tag(name: &str) -> String {
    use std::sync::atomic::{AtomicU32, Ordering};
    static N: AtomicU32 = AtomicU32::new(0);
    format!("{name}-{}", N.fetch_add(1, Ordering::Relaxed))
}

/// Minimal HTTP/1.1 client: the point is to exercise the server the way a
/// browser would, not to depend on a client library for it.
async fn request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut sock = tokio::net::TcpStream::connect(addr).await.expect("connect");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(b) = body {
        req.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    if let Some(b) = body {
        req.push_str(b);
    }
    sock.write_all(req.as_bytes()).await.expect("write");
    let mut raw = String::new();
    sock.read_to_string(&mut raw).await.expect("read");
    let status: u16 = raw.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let body = raw.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    (status, body)
}

fn field<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    // Good enough for assertions: find "key": and read the value that follows.
    let at = body.find(&format!("\"{key}\":"))? + key.len() + 3;
    let rest = &body[at..];
    let end = rest.find([',', '}'])?;
    Some(rest[..end].trim_matches('"'))
}

async fn start(name: &str) -> (SocketAddr, SecretKey, std::path::PathBuf) {
    let dir = tmp(&unique_tag(name));
    let sk = SecretKey::from_seed([42u8; 32]);
    let mut kv = DiskKv::open(&dir.join("chain.matterdb")).unwrap();
    {
        let mut st = State::new(&mut kv);
        genesis(&mut st, &sk.address());
    }
    let chain = NodeChain::new(kv, Datasets::new(dir.join("datasets"), matter_train::synth::BITS)).unwrap();

    let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p2p = probe.local_addr().unwrap();
    drop(probe);
    let cfg = Config {
        listen: p2p,
        seeds: vec![],
        lan_discovery: false,
        allow_local: true,
        agent: "rpc-test".into(),
        peers_file: None,
    };
    let svc = Arc::new(Service::start(cfg, chain).await.unwrap());

    let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc = probe.local_addr().unwrap();
    drop(probe);
    let best = Arc::new(Mutex::new(None));
    // The RPC verifies a submitted nonce by re-training it, so it needs the
    // same datasets the miner used.
    let mut rpc_ds = Datasets::new(dir.join("datasets"), matter_train::synth::BITS);
    rpc_ds.insert(matter_train::synth::idle());
    tokio::spawn(matter_node::rpc::serve(rpc, svc, best, Arc::new(Mutex::new(rpc_ds))));
    // Give the listener a moment to come up.
    tokio::time::sleep(Duration::from_millis(200)).await;
    (rpc, sk, dir)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_dashboard_can_read_the_chain_in_one_call() {
    let (rpc, sk, dir) = start("dash").await;

    let (code, body) = request(rpc, "GET", "/v1/status", None).await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(field(&body, "height"), Some("0"), "a fresh chain is at genesis: {body}");
    assert_eq!(field(&body, "peers"), Some("0"));
    assert_eq!(field(&body, "synced"), Some("false"), "with no peers it does not claim to be in sync");
    assert_eq!(field(&body, "network").map(str::len), Some(64), "the network id is a 32-byte hash");

    // The wallet's own view of itself: the genesis faucet, and nonce zero.
    let (code, body) = request(rpc, "GET", &format!("/v1/account/{}", sk.address()), None).await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(field(&body, "nonce"), Some("0"));
    assert_eq!(
        field(&body, "balance_quanta").and_then(|x| x.parse::<u64>().ok()),
        Some(params::GENESIS_FAUCET),
        "{body}"
    );

    // With no task open, say so rather than inventing one.
    let (code, body) = request(rpc, "GET", "/v1/task", None).await;
    assert_eq!(code, 200);
    assert_eq!(field(&body, "open"), Some("false"), "{body}");

    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_miner_is_given_work_it_can_act_on() {
    let (rpc, _sk, dir) = start("work").await;
    let (code, body) = request(rpc, "GET", "/v1/work", None).await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(field(&body, "height"), Some("1"), "the next block, not the current one: {body}");
    assert_eq!(field(&body, "prev").map(str::len), Some(64));
    assert_eq!(field(&body, "target").map(str::len), Some(64));
    // A miner must be told what to train on, and with no task open that is the
    // idle dataset every node generates for itself.
    assert_eq!(field(&body, "data_hash"), Some(hex(&matter_train::synth::idle().hash()).as_str()), "{body}");
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_wallet_can_send_and_a_forgery_cannot() {
    let (rpc, sk, dir) = start("wallet").await;
    let to = SecretKey::from_seed([9u8; 32]).address();
    // Priced by size: a post-quantum transfer is about 5.3 KB and pays for it.
    let body = |fee| TxBody { nonce: 0, from: sk.public(), fee, kind: TxKind::Transfer { to, amount: 5 } };
    let probe = Tx::sign(body(0), &sk);
    let tx = Tx::sign(body(matter_core::params::min_fee_for(probe.encode().len())), &sk);
    let raw = hex(&tx.encode());

    // Forge it: flip bytes deep inside the signature, keeping the length
    // identical so it still decodes and the signature check is what rejects it.
    let mut forged: Vec<char> = raw.chars().collect();
    let at = forged.len() - 2000;
    for c in forged.iter_mut().skip(at).take(8) {
        *c = if *c == 'f' { '0' } else { 'f' };
    }
    let forged: String = forged.into_iter().collect();
    assert_eq!(forged.len(), raw.len());

    let (code, body) = request(rpc, "POST", "/v1/tx", Some(&format!("{{\"hex\":\"{forged}\"}}"))).await;
    assert_eq!(code, 400, "a forged signature is refused: {body}");
    assert!(body.contains("signature"), "and it says why: {body}");

    let (code, body) = request(rpc, "POST", "/v1/tx", Some(&format!("{{\"hex\":\"{raw}\"}}"))).await;
    assert_eq!(code, 200, "the genuine one is accepted: {body}");
    assert_eq!(field(&body, "id"), Some(hex(&tx.id()).as_str()));

    // Sending it twice is a replay, and the second is turned away.
    let (code, body) = request(rpc, "POST", "/v1/tx", Some(&format!("{{\"hex\":\"{raw}\"}}"))).await;
    assert_eq!(code, 400, "the same transaction twice: {body}");

    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bad_input_gets_a_message_rather_than_a_crash() {
    let (rpc, _sk, dir) = start("bad").await;
    for (path, method, body) in [
        ("/v1/account/notanaddress", "GET", None),
        ("/v1/tx", "POST", Some("{\"hex\":\"zzzz\"}")),
        ("/v1/submit", "POST", Some("{\"hex\":\"00\"}")),
    ] {
        let (code, text) = request(rpc, method, path, body).await;
        assert_eq!(code, 400, "{path} should refuse this: {text}");
        assert!(text.contains("error"), "{path} should say what is wrong: {text}");
    }
    // And the node is still answering afterwards.
    let (code, _) = request(rpc, "GET", "/v1/status", None).await;
    assert_eq!(code, 200, "still serving after bad input");
    std::fs::remove_dir_all(&dir).ok();
}

/// A GPU miner has to be able to submit what it finds.
///
/// `/v1/submit` takes a whole block, which mining hardware cannot build: it has
/// no mempool and no view of the open task. Before `/v1/submit-work` existed a
/// miner could be given work, do it, and then have nowhere to send the answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_gpu_miner_can_submit_a_nonce_and_get_a_block() {
    use matter_core::block::{meets_target, pot_seed};
    use matter_core::types::NanoSpec;
    use matter_train::{train, ARCH_FP1024_H16, HP_DEFAULT};

    let (rpc, sk, dir) = start("submitwork").await;
    let miner = sk.address();

    let (code, body) = request(rpc, "GET", "/v1/work", None).await;
    assert_eq!(code, 200, "{body}");
    let prev = field(&body, "prev").expect("work carries a parent").to_string();
    let target_hex = field(&body, "target").expect("and a target").to_string();
    let prev_h: matter_core::hash::Hash32 =
        matter_core::hash::unhex(&prev).unwrap().try_into().unwrap();
    let target: matter_core::hash::Hash32 =
        matter_core::hash::unhex(&target_hex).unwrap().try_into().unwrap();

    // Do the work the node just handed out, exactly as a rig would.
    let data = matter_train::synth::idle();
    let mut winner = None;
    for nonce in 0u64..200_000 {
        let spec = NanoSpec {
            task_id: [0u8; 32],
            seed: pot_seed(&prev_h, &miner, nonce, &[0u8; 32]),
            arch_id: ARCH_FP1024_H16,
            hparam_id: HP_DEFAULT,
            data_hash: data.hash(),
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        };
        let w = train(&data, &spec, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
        if meets_target(&w.hash(), &target) {
            winner = Some(nonce);
            break;
        }
    }
    let nonce = winner.expect("a block at the difficulty floor");

    // Note on what is not asserted here: a fresh chain sits at the difficulty
    // floor, where the target is every bit set and so every hash meets it.
    // There is therefore no nonce at this height that the target check could
    // reject, and a test that mined to a real difficulty would take far too
    // long. The target check itself is exercised by the chain tests, which
    // build headers at a chosen difficulty directly.

    // A miner address that is not an address is refused before any work is done.
    let nonsense = format!(
        "{{\"nonce\":{},\"miner\":\"matter1notarealaddress\",\"prev\":\"{}\"}}",
        nonce, prev
    );
    let (code, body) = request(rpc, "POST", "/v1/submit-work", Some(&nonsense)).await;
    assert_eq!(code, 400, "{body}");
    assert!(body.contains("MATTER address"), "the error should name the problem: {body}");

    // Work for a parent the chain has left behind is refused as stale, not
    // mined onto the wrong tip.
    let stale = format!(
        "{{\"nonce\":{},\"miner\":\"{}\",\"prev\":\"{}\"}}",
        nonce,
        miner,
        "11".repeat(32)
    );
    let (code, body) = request(rpc, "POST", "/v1/submit-work", Some(&stale)).await;
    assert_eq!(code, 400, "{body}");
    assert!(body.contains("stale"), "the error should say the work is stale: {body}");

    // And the real one is accepted and becomes the tip.
    let good = format!("{{\"nonce\":{},\"miner\":\"{}\",\"prev\":\"{}\"}}", nonce, miner, prev);
    let (code, body) = request(rpc, "POST", "/v1/submit-work", Some(&good)).await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(field(&body, "accepted"), Some("true"), "{body}");
    assert_eq!(field(&body, "height"), Some("1"), "{body}");

    let (_, body) = request(rpc, "GET", "/v1/status", None).await;
    assert_eq!(field(&body, "height"), Some("1"), "the chain should have grown: {body}");

    std::fs::remove_dir_all(&dir).ok();
}

/// A peer must not be able to make this node train for nothing.
///
/// Verifying a block costs one training, around 40 ms of solid CPU. That is the
/// designed price and it is cheap against the millions a miner performs — but it
/// must only be paid for a block that could plausibly be real. A node that
/// trained first and checked afterwards could be made to burn a core by anyone
/// able to open a socket and send well-formed rubbish.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rubbish_blocks_are_refused_without_training() {
    use matter_core::types::NanoSpec;
    use std::time::Instant;

    let (rpc, sk, dir) = start("cheap").await;
    let (_, body) = request(rpc, "GET", "/v1/work", None).await;
    let prev: matter_core::hash::Hash32 =
        matter_core::hash::unhex(field(&body, "prev").unwrap()).unwrap().try_into().unwrap();

    // A block that claims weights which do not meet its own target. Nothing
    // about it needs training to refuse: the claim refutes itself.
    let junk = matter_core::Block {
        header: matter_core::BlockHeader {
            version: 1,
            prev,
            height: 1,
            time_unix: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(),
            epoch: 0,
            task_id: [0u8; 32],
            miner: sk.address(),
            nonce: 1,
            nano: NanoSpec {
                task_id: [0u8; 32],
                // The seed this position really does force, so the block gets
                // past the binding check and the target check is what has to
                // stop it. Otherwise this test passes for the wrong reason.
                seed: matter_core::block::pot_seed(&prev, &sk.address(), 1, &[0u8; 32]),
                arch_id: matter_train::ARCH_FP1024_H16,
                hparam_id: matter_train::HP_DEFAULT,
                data_hash: matter_train::synth::idle().hash(),
                code_version: matter_core::types::TRAINER_CODE_VERSION,
            },
            // Claims a hash of all ones against a target of all zeroes: as far
            // from meeting it as a block can be.
            weights_hash: [0xffu8; 32],
            tx_root: matter_core::tx_root(&[]),
            swarm_root: matter_core::swarm_root(&[]),
            target: [0u8; 32],
        },
        txs: vec![],
        swarm: vec![],
    };

    let hex = matter_core::hash::hex(&junk.encode());
    let payload = format!("{{\"hex\":\"{hex}\"}}");

    let t = Instant::now();
    let rounds = 20;
    for _ in 0..rounds {
        let (code, _) = request(rpc, "POST", "/v1/submit", Some(&payload)).await;
        assert_eq!(code, 400, "self-refuting blocks must be refused");
    }
    let each = t.elapsed() / rounds;

    // One training is tens of milliseconds. Refusing these should be orders of
    // magnitude under that; the generous bound here is about catching a
    // regression that puts training back in front of the cheap checks, not
    // about measuring the machine.
    assert!(
        each < std::time::Duration::from_millis(15),
        "refusing a self-refuting block took {each:?} each, which suggests it is being trained first"
    );

    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------- browsers

/// Like `request`, but sends extra headers and returns the raw response head, so
/// a test can see exactly what a browser would see.
async fn request_raw(addr: SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: Option<&str>) -> (u16, String) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut sock = tokio::net::TcpStream::connect(addr).await.expect("connect");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(b) = body {
        req.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    if let Some(b) = body {
        req.push_str(b);
    }
    sock.write_all(req.as_bytes()).await.expect("write");
    let mut raw = String::new();
    sock.read_to_string(&mut raw).await.expect("read");
    let status: u16 = raw.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let head = raw.split("\r\n\r\n").next().unwrap_or("").to_string();
    (status, head)
}

fn header_value(head: &str, name: &str) -> Option<String> {
    head.lines().skip(1).find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.trim().eq_ignore_ascii_case(name).then(|| v.trim().to_string())
    })
}

/// A page on the website reads the node from the visitor's browser, and a
/// browser only allows that if the node says so. Until the node did, every
/// read from the website failed in a way that looked like a node that was down.
/// Reading is open to every site; sending a signed transaction is open to the
/// project's own sites; nothing else that writes is open to any browser.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn browsers_may_read_and_only_our_sites_may_send() {
    let (rpc, _sk, dir) = start("cors").await;

    // Reads: any origin.
    for origin in ["https://lifecompute.ai", "https://example.org"] {
        let (code, head) = request_raw(rpc, "GET", "/v1/status", &[("Origin", origin)], None).await;
        assert_eq!(code, 200);
        assert_eq!(header_value(&head, "access-control-allow-origin").as_deref(), Some("*"), "{origin} may read");
    }

    // The preflight for sending: allowed for our sites, with Chrome's private-network answer.
    for origin in [
        "https://lifecompute.ai",
        "https://www.lifecompute.ai",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "https://lifecompute-site.pages.dev",
        "https://a1b2c3d4.lifecompute-site.pages.dev",
        "https://v46-preview.lifecompute-site.pages.dev",
    ] {
        let h = [("Origin", origin), ("Access-Control-Request-Method", "POST"), ("Access-Control-Request-Private-Network", "true")];
        let (code, head) = request_raw(rpc, "OPTIONS", "/v1/tx", &h, None).await;
        assert_eq!(code, 204, "{origin}");
        assert_eq!(header_value(&head, "access-control-allow-origin").as_deref(), Some(origin), "{origin} may send");
        assert!(header_value(&head, "access-control-allow-methods").unwrap().contains("POST"));
        assert_eq!(header_value(&head, "access-control-allow-headers").as_deref(), Some("content-type"));
        assert_eq!(header_value(&head, "access-control-allow-private-network").as_deref(), Some("true"));
    }

    // ...and refused for everyone else, including look-alikes.
    for origin in [
        "https://example.org",
        "http://lifecompute.ai",
        "https://lifecompute.ai.evil.example",
        "https://evil.example/lifecompute.ai",
        "https://evil.com.lifecompute-site.pages.dev",
        "https://lifecompute-site.pages.dev.evil.example",
        "https://.lifecompute-site.pages.dev",
        "null",
    ] {
        let h = [("Origin", origin), ("Access-Control-Request-Method", "POST")];
        let (code, head) = request_raw(rpc, "OPTIONS", "/v1/tx", &h, None).await;
        assert_eq!(code, 204, "{origin}");
        assert_eq!(header_value(&head, "access-control-allow-origin"), None, "{origin} must not be allowed to send");
    }

    // The sending itself: the response carries the answer for a listed site only,
    // and it carries it on errors too, because the page has to read the reason.
    let bad = "{\"hex\":\"zzzz\"}";
    let (code, head) = request_raw(rpc, "POST", "/v1/tx", &[("Origin", "https://lifecompute.ai")], Some(bad)).await;
    assert_eq!(code, 400);
    assert_eq!(header_value(&head, "access-control-allow-origin").as_deref(), Some("https://lifecompute.ai"));
    let (_, head) = request_raw(rpc, "POST", "/v1/tx", &[("Origin", "https://example.org")], Some(bad)).await;
    assert_eq!(header_value(&head, "access-control-allow-origin"), None);

    // Blocks and mined work are not for browsers: no permission, from anyone.
    for path in ["/v1/submit", "/v1/submit-work"] {
        let h = [("Origin", "https://lifecompute.ai"), ("Access-Control-Request-Method", "POST")];
        let (_, head) = request_raw(rpc, "OPTIONS", path, &h, None).await;
        let methods = header_value(&head, "access-control-allow-methods").unwrap_or_default();
        assert!(!methods.contains("POST"), "{path} must not be open to a browser's POST: {methods}");
        let (_, head) = request_raw(rpc, "POST", path, &[("Origin", "https://lifecompute.ai")], Some(bad)).await;
        assert_eq!(header_value(&head, "access-control-allow-origin"), None, "{path}");
    }

    // A program on this machine sends no Origin and is not affected: it still works.
    let (code, _) = request(rpc, "POST", "/v1/tx", Some(bad)).await;
    assert_eq!(code, 400, "a local tool still reaches /v1/tx");
    std::fs::remove_dir_all(&dir).ok();
}
