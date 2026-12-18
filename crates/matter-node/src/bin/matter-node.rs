//! matter-node — the Matter Network node.
//!
//!   matter-node init <dir>     create a chain and a wallet
//!   matter-node status <dir>   tip, balances, the book
//!   matter-node demo <dir>     run a whole epoch locally with real training
//!
//! Peer-to-peer networking is Phase 3b; today this runs a chain on one machine,
//! which is what proves the rules work end to end.

use std::path::{Path, PathBuf};
use std::time::Instant;

use matter_core::block::pot_seed;
use matter_core::codec::Canonical;
use matter_core::hash::{hex, tagged, Hash32};
use matter_core::keys::SecretKey;
use matter_core::score::spearman_scaled;
use matter_core::types::*;
use matter_core::{params, target_from_difficulty, BlockHeader, Tx, TxBody, TxKind};
use matter_node::chain::{apply_block, close_epoch, required_difficulty, Block, ChainErr};
use matter_node::{apply_writes, genesis, DiskKv, Overlay, State};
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

fn init(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    if db_path(dir).exists() {
        return Err(format!("{} already holds a chain", dir.display()));
    }
    let sk = load_or_create_key(dir)?;
    let mut kv = DiskKv::open(&db_path(dir))?;
    {
        let mut st = State::new(&mut kv);
        // A local chain funds its own authority so it can post tasks and pay
        // fees. Mainnet genesis has no premine.
        genesis(&mut st, &sk.address(), 1_000_000 * params::QUANTA_PER_MATTER);
    }
    println!("Chain created in {}", dir.display());
    println!("Your address: {}", sk.address());
    println!("Your wallet seed is {} — back it up; it is the whole key.", key_path(dir).display());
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
fn mine_block(kv: &mut DiskKv, sk: &SecretKey, data: &Dataset, txs: Vec<Tx>, swarm: Vec<NanoSpec>) -> Result<u64, String> {
    let (prev, height, task_id, difficulty, earliest) = {
        let st = State::new(kv);
        let (prev, height) = match st.tip() {
            Some((h, n)) => (h, n + 1),
            None => ([0u8; 32], 0),
        };
        let epoch = height / params::EPOCH_BLOCKS;
        let task_id = st.task(epoch).map(|t| t.id()).unwrap_or([0u8; 32]);
        // Blocks must be strictly later than the median of the recent past, so
        // when several are made in the same second the clock is nudged forward.
        let earliest = matter_node::chain::median_past_time(&State::new(kv), height) + 1;
        (prev, height, task_id, required_difficulty(&State::new(kv), height), earliest)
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
        return push(kv, &block, &wh).map(|_| nonce + 1).map_err(|e| format!("{e:?}"));
    }
    Err("no block found in 100,000 trainings — difficulty is too high for this machine".into())
}

/// Apply a block atomically: into an overlay, committed only if the whole block
/// is valid, so a rejected block never leaves the chain half-written.
fn push(kv: &mut DiskKv, b: &Block, recomputed: &Hash32) -> Result<(), ChainErr> {
    let mut ov = Overlay::new(&*kv);
    let mut st = State::new(&mut ov);
    let r = apply_block(&mut st, b, recomputed, now());
    if r.is_ok() {
        let writes = ov.into_writes();
        apply_writes(kv, writes);
    }
    r
}

fn send(kv: &mut DiskKv, sk: &SecretKey, kind: TxKind) -> Tx {
    let nonce = State::new(kv).account(&sk.address()).nonce;
    Tx::sign(TxBody { nonce, from: sk.public(), fee: 0, kind }, sk)
}

fn demo(dir: &Path) -> Result<(), String> {
    let mut kv = open(dir)?;
    let sk = load_or_create_key(dir)?;
    let cutoff = 1_767_225_600u64;

    // A task over a back-dated split, with the scored answers committed up front.
    let all = synth::dataset(tagged("MATTER/DEMO", &[b"v1"]), 1_200, cutoff);
    let (train_set, scored) = all.back_dated_split(cutoff);
    let truth: Vec<i32> = scored.rows.iter().map(|r| r.value).collect();
    println!("Dataset: {} rows to train on, {} scored rows published after the cutoff", train_set.rows.len(), truth.len());

    let target = Target {
        name: "KRAS G12C".into(),
        class: TargetClass::Oncology,
        sequence_hash: tagged("MATTER/DEMO", &[b"seq"]),
        external_ref: "UniProt:P01116".into(),
    };
    {
        let mut st = State::new(&mut kv);
        st.put_target(&target);
    }
    let epoch = State::new(&mut kv).height() / params::EPOCH_BLOCKS;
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
    let post = send(&mut kv, &sk, TxKind::PostTask(Box::new(task.clone())));
    let t = Instant::now();
    let tried = mine_block(&mut kv, &sk, &train_set, vec![post], vec![])?;
    println!("  block 0: task posted, found after {tried} training(s) in {:.1?}", t.elapsed());

    // Real findings: nanos trained for real, scored on data they never saw.
    // The proposer may not earn from their own task, so these use other keys.
    println!("\nTraining a swarm and submitting it");
    let miners: Vec<SecretKey> = (0..3).map(|i| SecretKey::from_seed(tagged("MATTER/DEMOMINER", &[&[i]]))).collect();
    {
        let mut st = State::new(&mut kv);
        for m in &miners {
            st.credit(&m.address(), params::QUANTA_PER_MATTER);
        }
    }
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
        let tx = send(&mut kv, m, TxKind::SubmitNano(Box::new(f)));
        let tried = mine_block(&mut kv, &sk, &train_set, vec![tx], vec![])?;
        println!("  nano {i}: spearman {rho:>8}, submitted in block {} ({} training(s), {:.1?})", i + 1, tried, t.elapsed());
    }

    // The answers reach the chain only once submissions close, checked against
    // the task's commitment. Skipping ahead to that point for the demo.
    println!("\nRevealing the answers and closing the epoch");
    {
        let mut st = State::new(&mut kv);
        st.put_reveal(epoch, &truth);
        let height = st.height();
        close_epoch(&mut st, epoch, height);
    }

    let st = State::new(&mut kv);
    println!("  book: {} page(s)", st.book_len());
    for m in &miners {
        println!("  {} earned {} MATTER", m.address(), st.account(&m.address()).balance / params::QUANTA_PER_MATTER);
    }
    println!("\nRun `matter-node status {}` to see the chain.", dir.display());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args.get(1).map(PathBuf::from);
    let r = match (args.first().map(String::as_str), dir) {
        (Some("init"), Some(d)) => init(&d),
        (Some("status"), Some(d)) => status(&d),
        (Some("demo"), Some(d)) => demo(&d),
        _ => {
            eprintln!("usage: matter-node init|status|demo <dir>");
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
