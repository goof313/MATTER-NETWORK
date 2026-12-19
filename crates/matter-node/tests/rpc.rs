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
    tokio::spawn(matter_node::rpc::serve(rpc, svc, best));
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
    let tx = Tx::sign(TxBody { nonce: 0, from: sk.public(), fee: 0, kind: TxKind::Transfer { to, amount: 5 } }, &sk);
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
