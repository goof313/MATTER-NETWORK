//! matter-node — the Matter Network node.
//!
//!   matter-node init <dir>     create a chain and a wallet
//!   matter-node status <dir>   tip, balances, the book
//!   matter-node demo <dir>     run a whole epoch locally with real training
//!   matter-node run <dir>      join the network and stay in sync
//!
//! `run` joins the network with no seed server: it dials any peer given with
//! --peer, the peers it met last run, and anything that answers a beacon on the
//! local network, then learns the rest by asking those peers who else they know.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Instant;

use matter_core::block::pot_seed;
use matter_core::codec::Canonical;
use matter_core::hash::{hex, tagged};
use matter_core::keys::{Address, SecretKey};
use matter_core::score::spearman_scaled;
use matter_core::types::*;
use matter_core::{params, target_from_difficulty, BlockHeader, Tx, TxBody, TxKind};
use matter_node::chain::{close_epoch, required_difficulty, Block};
use matter_node::{genesis, Datasets, DiskKv, NodeChain, State};
use matter_p2p::{ChainView, Config, Service};
use matter_train::{predict_all, synth, train, Dataset, ARCH_FP1024_H16, HP_DEFAULT};

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn db_path(dir: &Path) -> PathBuf {
    dir.join("chain.matterdb")
}

fn key_path(dir: &Path) -> PathBuf {
    dir.join("wallet.seed")
}

fn open(dir: &Path) -> Result<DiskKv, String> {
    if !db_path(dir).exists() {
        return Err(format!("no chain in {} — run: matter-node init {}", dir.display(), dir.display()));
    }
    DiskKv::open(&db_path(dir))
}

/// The wallet is its 32-byte seed and nothing else: back that up and the account
/// is recoverable.
fn load_or_create_key(dir: &Path) -> Result<SecretKey, String> {
    let p = key_path(dir);
    if let Ok(raw) = std::fs::read(&p) {
        let s: [u8; 32] = raw.try_into().map_err(|_| format!("{} is not a 32-byte seed", p.display()))?;
        return Ok(SecretKey::from_seed(s));
    }
    let mut s = [0u8; 32];
    getrandom(&mut s)?;
    std::fs::write(&p, s).map_err(|e| format!("cannot write {}: {e}", p.display()))?;
    Ok(SecretKey::from_seed(s))
}

fn getrandom(buf: &mut [u8; 32]) -> Result<(), String> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(buf))
        .map_err(|e| format!("no system randomness available: {e}"))
}

// ---------------------------------------------------------------- commands

/// Create a chain. Without `--authority` this starts a brand-new network whose
/// authority is this node's own wallet. To join an existing network, pass that
/// network's authority address: the genesis block is a pure function of it, so
/// every node that passes the same address computes the same genesis and lands
/// on the same chain. Pass a different one and you are on a chain of your own —
/// which the handshake will tell you immediately.
fn init(dir: &Path, authority: Option<Address>) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    if db_path(dir).exists() {
        return Err(format!("{} already holds a chain", dir.display()));
    }
    let sk = load_or_create_key(dir)?;
    let joining = authority.is_some();
    let authority = authority.unwrap_or_else(|| sk.address());
    let mut kv = DiskKv::open(&db_path(dir))?;
    let gid = {
        let mut st = State::new(&mut kv);
        genesis(&mut st, &authority)
    };
    println!("Chain created in {}", dir.display());
    println!("Network    {}", hex(&gid));
    println!("Authority  {authority}");
    println!("Your address: {}", sk.address());
    println!("Your wallet seed is {} — back it up; it is the whole key.", key_path(dir).display());
    if !joining {
        println!("\nThis is a new network. For others to join it, they run:");
        println!("  matter-node init <dir> --authority {authority}");
    }
    Ok(())
}

fn status(dir: &Path) -> Result<(), String> {
    let mut kv = open(dir)?;
    let size = std::fs::metadata(db_path(dir)).map(|m| m.len()).unwrap_or(0);
    let sk = load_or_create_key(dir)?;
    let st = State::new(&mut kv);
    match st.tip() {
        Some((hash, height)) => {
            println!("Height    {height}");
            println!("Tip       {}", hex(&hash));
            println!("Epoch     {}", height / params::EPOCH_BLOCKS);
        }
        None => println!("Height    (no blocks yet)"),
    }
    let epoch = st.height() / params::EPOCH_BLOCKS;
    println!("Task      {}", st.task(epoch).map(|t| hex(&t.id())).unwrap_or_else(|| "none open".into()));
    println!("Pool      {} MATTER", st.pool(epoch) / params::QUANTA_PER_MATTER);
    println!("Book      {} pages", st.book_len());
    println!("Balance   {} MATTER", st.account(&sk.address()).balance / params::QUANTA_PER_MATTER);
    println!("Database  {:.1} MB", size as f64 / 1e6);
    Ok(())
}

/// Mine one block by actually training nanos until one's weights hash meets the
/// target. This is Proof of Training: the work is the science.
fn mine_block(
    chain: &mut NodeChain<DiskKv>,
    sk: &SecretKey,
    data: &Dataset,
    txs: Vec<Tx>,
    swarm: Vec<NanoSpec>,
) -> Result<u64, String> {
    let (prev, height, task_id, difficulty, earliest) = {
        let st = chain.state();
        let (prev, height) = match st.tip() {
            Some((h, n)) => (h, n + 1),
            None => ([0u8; 32], 0),
        };
        let epoch = height / params::EPOCH_BLOCKS;
        let task_id = st.task(epoch).map(|t| t.id()).unwrap_or([0u8; 32]);
        // Blocks must be strictly later than the median of the recent past, so
        // when several are made in the same second the clock is nudged forward.
        let earliest = matter_node::chain::median_past_time(&st, height) + 1;
        let difficulty = required_difficulty(&st, height);
        (prev, height, task_id, difficulty, earliest)
    };
    let target = target_from_difficulty(difficulty);
    let miner = sk.address();

    for nonce in 0u64..100_000 {
        let spec = NanoSpec {
            task_id,
            seed: pot_seed(&prev, &miner, nonce, &task_id),
            arch_id: ARCH_FP1024_H16,
            hparam_id: HP_DEFAULT,
            data_hash: data.hash(),
            code_version: 1,
        };
        let w = train(data, &spec, ARCH_FP1024_H16, HP_DEFAULT).map_err(|e| format!("{e:?}"))?;
        let wh = w.hash();
        if !matter_core::block::meets_target(&wh, &target) {
            continue;
        }
        let header = BlockHeader {
            version: 1,
            prev,
            height,
            time_unix: now().max(earliest),
            epoch: height / params::EPOCH_BLOCKS,
            task_id,
            miner,
            nonce,
            nano: spec,
            weights_hash: wh,
            tx_root: matter_core::tx_root(&txs),
            swarm_root: matter_core::swarm_root(&swarm),
            target,
        };
        let block = Block { header, txs, swarm };
        // Through the chain, so the body is stored and this node can serve the
        // block to peers. A block nobody can fetch is a block nobody can verify.
        return chain.accept_own(&block, &wh).map(|_| nonce + 1).map_err(|e| format!("{e:?}"));
    }
    Err("no block found in 100,000 trainings — difficulty is too high for this machine".into())
}

fn send(chain: &mut NodeChain<DiskKv>, sk: &SecretKey, kind: TxKind) -> Tx {
    let nonce = chain.state().account(&sk.address()).nonce;
    Tx::sign(TxBody { nonce, from: sk.public(), fee: 0, kind }, sk)
}

fn demo(dir: &Path) -> Result<(), String> {
    let kv = open(dir)?;
    let sk = load_or_create_key(dir)?;
    let cutoff = 1_767_225_600u64;

    // A task over a back-dated split, with the scored answers committed up front.
    let all = synth::dataset(tagged("MATTER/DEMO", &[b"v1"]), 1_200, cutoff);
    let (train_set, scored) = all.back_dated_split(cutoff);
    let truth: Vec<i32> = scored.rows.iter().map(|r| r.value).collect();
    println!(
        "Dataset: {} rows to train on, {} scored rows published after the cutoff",
        train_set.rows.len(),
        truth.len()
    );

    // Publish it: any node that wants to verify these blocks must be able to
    // reload exactly this data and get the same hash.
    let ds_dir = dir.join("datasets");
    std::fs::create_dir_all(&ds_dir).map_err(|e| format!("cannot create {}: {e}", ds_dir.display()))?;
    let ds_path = ds_dir.join(format!("{}.csv", hex(&train_set.hash())));
    std::fs::write(&ds_path, train_set.to_csv()).map_err(|e| format!("cannot write {}: {e}", ds_path.display()))?;
    println!("Dataset published to {}", ds_path.display());

    let mut datasets = Datasets::new(ds_dir, matter_train::synth::BITS);
    datasets.insert(train_set.clone());
    let mut chain = NodeChain::new(kv, datasets).ok_or("this chain has no genesis block")?;

    let target = Target {
        name: "KRAS G12C".into(),
        class: TargetClass::Oncology,
        sequence_hash: tagged("MATTER/DEMO", &[b"seq"]),
        external_ref: "UniProt:P01116".into(),
    };
    let epoch = chain.state().height() / params::EPOCH_BLOCKS;
    let task = Task {
        epoch,
        target_id: target.id(),
        dataset_hash: train_set.hash(),
        dataset_url: "local://demo".into(),
        holdout: Holdout::BackDated { cutoff_unix: cutoff, scored_commitment: Holdout::commit(epoch, &truth) },
        scoring_rule: RULE_SPEARMAN_TOPK,
        topk: 20,
        baseline: 0,
        caps: NanoCaps::default(),
        reward_pool: 0,
        proposer: sk.address(),
        open_block: epoch * params::EPOCH_BLOCKS,
    };

    println!("\nMining (each block is a nano whose weights hash beat the target)");
    // Everything goes on the chain, in order: the target, then the task that
    // names it, then the funds the miners will spend. A chain whose state came
    // from anywhere but its own blocks is a chain nobody else can check — which
    // is exactly what the two-node test caught.
    let mut nonce = chain.state().account(&sk.address()).nonce;
    let mut authority_tx = |kind| {
        let t = Tx::sign(TxBody { nonce, from: sk.public(), fee: 0, kind }, &sk);
        nonce += 1;
        t
    };
    let miners: Vec<SecretKey> = (0..3).map(|i| SecretKey::from_seed(tagged("MATTER/DEMOMINER", &[&[i]]))).collect();
    let mut setup = vec![
        authority_tx(TxKind::PostTarget(Box::new(target.clone()))),
        authority_tx(TxKind::PostTask(Box::new(task.clone()))),
    ];
    for m in &miners {
        setup.push(authority_tx(TxKind::Transfer { to: m.address(), amount: params::QUANTA_PER_MATTER }));
    }
    let t = Instant::now();
    let tried = mine_block(&mut chain, &sk, &train_set, setup, vec![])?;
    println!("  block 1: target, task and miner funding, found after {tried} training(s) in {:.1?}", t.elapsed());

    // Real findings: nanos trained for real, scored on data they never saw.
    // The proposer may not earn from their own task, so these use other keys.
    println!("\nTraining a swarm and submitting it");
    for (i, m) in miners.iter().enumerate() {
        let spec = NanoSpec {
            task_id: task.id(),
            seed: tagged("MATTER/DEMOSWARM", &[&[i as u8]]),
            arch_id: ARCH_FP1024_H16,
            hparam_id: HP_DEFAULT,
            data_hash: train_set.hash(),
            code_version: 1,
        };
        let t = Instant::now();
        let w = train(&train_set, &spec, ARCH_FP1024_H16, HP_DEFAULT).map_err(|e| format!("{e:?}"))?;
        let preds = predict_all(&w, &scored);
        let rho = spearman_scaled(&preds, &truth).unwrap_or(0);
        let f = Finding { nano: spec, miner: m.address(), predictions: preds, weights_hash: w.hash() };
        let tx = send(&mut chain, m, TxKind::SubmitNano(Box::new(f)));
        let tried = mine_block(&mut chain, &sk, &train_set, vec![tx], vec![])?;
        println!(
            "  nano {i}: spearman {rho:>8}, submitted in block {} ({} training(s), {:.1?})",
            i + 2,
            tried,
            t.elapsed()
        );
    }

    // The answers reach the chain only once submissions close, checked against
    // the task's commitment. Skipping ahead to that point for the demo.
    println!("\nRevealing the answers and closing the epoch");
    {
        let mut st = chain.state();
        st.put_reveal(epoch, &truth);
        let height = st.height();
        close_epoch(&mut st, epoch, height);
    }

    let st = chain.state();
    println!("  book: {} page(s)", st.book_len());
    for m in &miners {
        println!("  {} earned {} MATTER", m.address(), st.account(&m.address()).balance / params::QUANTA_PER_MATTER);
    }
    println!("\nRun `matter-node status {}` to see the chain.", dir.display());
    Ok(())
}

/// Join the network and stay in sync until interrupted.
async fn run(dir: &Path, listen: SocketAddr, seeds: Vec<SocketAddr>, lan: bool) -> Result<(), String> {
    let kv = open(dir)?;
    let ds_dir = dir.join("datasets");
    std::fs::create_dir_all(&ds_dir).ok();
    let datasets = Datasets::new(ds_dir, matter_train::synth::BITS);
    let chain = NodeChain::new(kv, datasets).ok_or("this chain has no genesis block")?;
    let (tip, height) = ChainView::tip(&chain);
    println!("Starting at height {height}, tip {}", hex(&tip));

    let cfg = Config {
        listen,
        seeds: seeds.clone(),
        lan_discovery: lan,
        allow_local: listen.ip().is_loopback() || seeds.iter().any(|s| s.ip().is_loopback()),
        agent: format!("matter/{}", env!("CARGO_PKG_VERSION")),
        peers_file: Some(dir.join("peers.txt")),
    };
    let svc = Service::start(cfg, chain).await.map_err(|e| format!("cannot listen on {listen}: {e}"))?;
    println!("Listening on {listen}");
    if lan {
        println!("Looking for peers on the local network; no seed server is used.");
    }
    if !seeds.is_empty() {
        println!("Dialling {} given peer(s)", seeds.len());
    }

    let mut tick = tokio::time::interval(std::time::Duration::from_secs(15));
    let mut last = height;
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!("\nSaving peers and stopping.");
                svc.save_peers().await;
                return Ok(());
            }
            _ = tick.tick() => {
                // The chain lives in the service's task and holds the database
                // exclusively, so progress is read through the service.
                let (_, h) = svc.tip();
                let peers = svc.peer_count();
                // Saved every tick, not only on a clean stop: the address book
                // is one of the ways this node finds the network next time, and
                // a crash must not cost it.
                svc.save_peers().await;
                if h != last {
                    println!("height {h} (+{}) · {peers} peer(s)", h - last);
                    last = h;
                } else {
                    println!("height {h} · {peers} peer(s)");
                }
            }
        }
    }
}

fn parse_addrs(list: &str) -> Result<Vec<SocketAddr>, String> {
    list.split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<SocketAddr>().map_err(|_| format!("not a host:port address: {s}")))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args.get(1).map(PathBuf::from);
    let flag =
        |name: &str| -> Option<String> { args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned() };

    let r = match (args.first().map(String::as_str), dir) {
        (Some("init"), Some(d)) => match flag("--authority").map(|a| Address::parse(&a)) {
            Some(Ok(a)) => init(&d, Some(a)),
            Some(Err(_)) => Err("--authority wants a matter1... address".to_string()),
            None => init(&d, None),
        },
        (Some("status"), Some(d)) => status(&d),
        (Some("demo"), Some(d)) => demo(&d),
        (Some("run"), Some(d)) => {
            let listen = flag("--listen").unwrap_or_else(|| "0.0.0.0:30333".into());
            let listen = match listen.parse::<SocketAddr>() {
                Ok(a) => a,
                Err(_) => {
                    eprintln!("ERROR: --listen wants host:port, got {listen}");
                    std::process::exit(2);
                }
            };
            let seeds = match flag("--peer").map(|s| parse_addrs(&s)).transpose() {
                Ok(v) => v.unwrap_or_default(),
                Err(e) => {
                    eprintln!("ERROR: {e}");
                    std::process::exit(2);
                }
            };
            let lan = !args.iter().any(|a| a == "--no-lan");
            let rt = tokio::runtime::Runtime::new().expect("runtime");
            rt.block_on(run(&d, listen, seeds, lan))
        }
        _ => {
            eprintln!("usage:");
            eprintln!("  matter-node init   <dir> [--authority matter1...]");
            eprintln!("  matter-node status <dir>");
            eprintln!("  matter-node demo   <dir>");
            eprintln!("  matter-node run    <dir> [--listen 0.0.0.0:30333] [--peer host:port,...] [--no-lan]");
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
