//! matter-node — the Matter Network node.
//!
//!   matter-node init <dir>     create a chain and a wallet
//!   matter-node status <dir>   tip, balances, the book
//!   matter-node demo <dir>     run a whole epoch locally with real training
//!   matter-node run <dir>      join the network and stay in sync
//!   matter-node swarm <dir>    put the released nanos to work on a target
//!   matter-node send <dir> ...  sign a transfer for the network to relay
//!
//! `run` joins the network with no seed server: it dials any peer given with
//! --peer, the peers it met last run, and anything that answers a beacon on the
//! local network, then learns the rest by asking those peers who else they know.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use matter_core::block::pot_seed;
use matter_core::codec::Canonical;
use matter_core::hash::{hex, tagged, Hash32};
use matter_core::keys::{Address, SecretKey};
use matter_core::score::spearman_scaled;
use matter_core::types::*;
use matter_core::wallet::Wallet;
use matter_core::{params, target_from_difficulty, BlockHeader, Tx, TxBody, TxKind};
use matter_node::chain::{close_epoch, required_difficulty, Block};
use matter_node::{genesis, swarm, Assessment, Datasets, DiskKv, NodeChain, State, Swarm};
use matter_p2p::{ChainView, Config, Service};
use matter_train::{predict_all, synth, train, Dataset, ARCH_FP1024_H16, HP_CONSENSUS};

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

/// Write a file only this user can read. A wallet in a world-readable file is
/// not a wallet.
fn write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("cannot restrict {}: {e}", path.display()))?;
    }
    Ok(())
}

fn save_wallet(dir: &Path, w: &Wallet) -> Result<(), String> {
    write_private(&key_path(dir), &w.entropy())
}

/// Load the wallet's key. The 32 bytes on disk are the same 32 bytes the
/// recovery phrase spells out, so either one restores the account.
fn load_key(dir: &Path) -> Result<SecretKey, String> {
    let p = key_path(dir);
    let raw = std::fs::read(&p).map_err(|_| format!("no wallet in {} — run: matter-node init", dir.display()))?;
    let e: [u8; 32] = raw.try_into().map_err(|_| format!("{} is not a 32-byte wallet", p.display()))?;
    Ok(Wallet::from_entropy(e).secret_key())
}

/// Print the phrase in numbered columns, which is how somebody copies 24 words
/// onto paper without losing their place.
fn show_phrase(w: &Wallet) {
    let words = w.words();
    println!("\nWrite these 24 words down, in order, and keep them somewhere safe.");
    println!("They are the only way to recover this wallet. Anyone who has them has your coins.\n");
    let rows = words.len() / 4;
    for r in 0..rows {
        let mut line = String::new();
        for c in 0..4 {
            let i = c * rows + r;
            line.push_str(&format!("{:>3}. {:<12}", i + 1, words[i]));
        }
        println!("  {}", line.trim_end());
    }
    println!();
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
    let wallet = Wallet::create().map_err(|e| e.to_string())?;
    save_wallet(dir, &wallet)?;
    let sk = wallet.secret_key();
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
    show_phrase(&wallet);
    if !joining {
        println!("\nThis is a new network. For others to join it, they run:");
        println!("  matter-node init <dir> --authority {authority}");
    }
    Ok(())
}

/// Rebuild a wallet from a written-down phrase, into a directory that has no
/// wallet yet. The chain itself is untouched: the words restore an account, and
/// its balance comes from the blocks.
fn restore(dir: &Path, phrase: &str) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    if key_path(dir).exists() {
        return Err(format!(
            "{} already holds a wallet. Move it aside first if you mean to replace it.",
            key_path(dir).display()
        ));
    }
    let w = Wallet::from_phrase(phrase).map_err(|e| e.to_string())?;
    save_wallet(dir, &w)?;
    println!("Wallet restored.");
    println!("Your address: {}", w.address());
    println!("\nIts balance is whatever the chain says it is, so run the node and let it sync.");
    Ok(())
}

fn status(dir: &Path) -> Result<(), String> {
    let mut kv = open(dir)?;
    let size = std::fs::metadata(db_path(dir)).map(|m| m.len()).unwrap_or(0);
    let sk = load_key(dir)?;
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
    println!("Difficulty {}", required_difficulty(&st, st.height() + 1));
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
            hparam_id: HP_CONSENSUS,
            data_hash: data.hash(),
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        };
        let w = train(data, &spec, ARCH_FP1024_H16, HP_CONSENSUS).map_err(|e| format!("{e:?}"))?;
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
    // Priced by size, so the fee is measured rather than guessed: sign once to
    // find out how large the transaction is, then sign it again paying for that.
    let probe = Tx::sign(TxBody { nonce, from: sk.public(), fee: 0, kind: kind.clone() }, sk);
    let fee = params::min_fee_for(probe.encode().len());
    Tx::sign(TxBody { nonce, from: sk.public(), fee, kind }, sk)
}

fn demo(dir: &Path) -> Result<(), String> {
    let kv = open(dir)?;
    let sk = load_key(dir)?;
    let cutoff = 1_767_225_600u64;

    // A task over a back-dated split, with the scored answers committed up front.
    let all = synth::dataset(tagged("MATTER/DEMO", &[b"v1"]), 1_200, cutoff);
    let (train_set, scored) = all.back_dated_split(cutoff);
    let truth: Vec<i32> = scored.rows.iter().map(|r| r.value).collect();
    // What miners are given to predict over: the same rows, same order, with
    // the answers taken out. The real values are committed to below and
    // published once submissions close.
    let scored_inputs = scored.without_values();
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
    // And the scored rows, with their answers taken out. A finding is a list of
    // predictions in the task's canonical row order, and this file is that
    // order: without it a miner has nothing to be scored on.
    let sc_path = ds_dir.join(format!("{}.csv", hex(&scored_inputs.hash())));
    std::fs::write(&sc_path, scored_inputs.to_csv())
        .map_err(|e| format!("cannot write {}: {e}", sc_path.display()))?;
    println!("Training rows published to {}", ds_path.display());
    println!("Scored rows (answers withheld) published to {}", sc_path.display());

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
        scored_hash: scored_inputs.hash(),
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
    // Block space is priced by the byte, so a zero fee is refused by every
    // node — including this one. The demo signs twice: once to measure the
    // transaction, once to pay for it.
    let mut authority_tx = |kind: TxKind| {
        let probe = Tx::sign(TxBody { nonce, from: sk.public(), fee: 0, kind: kind.clone() }, &sk);
        let fee = params::min_fee_for(probe.encode().len());
        let t = Tx::sign(TxBody { nonce, from: sk.public(), fee, kind }, &sk);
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
            hparam_id: HP_CONSENSUS,
            data_hash: train_set.hash(),
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        };
        let t = Instant::now();
        let w = train(&train_set, &spec, ARCH_FP1024_H16, HP_CONSENSUS).map_err(|e| format!("{e:?}"))?;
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

// ---------------------------------------------------------------- mining

/// How many nanos to train before checking whether the chain moved. At roughly
/// 38 ms each this is about a second of work, so a block found by somebody else
/// is noticed quickly instead of after a long run on a stale parent.
const ATTEMPTS_PER_ROUND: u64 = 24;

/// Sign a transfer. The wallet signs; the node relays.
///
/// Deliberately does not speak HTTP: signing belongs to whoever holds the key,
/// and relaying belongs to whoever holds a node. Keeping them apart means a
/// wallet never needs a node's database, and a node never needs a wallet's key.
fn send_cmd(dir: &Path, to: &str, amount_matter: &str, nonce: Option<u64>, fee: Option<u64>) -> Result<(), String> {
    let sk = load_key(dir)?;
    let to = Address::parse(to).map_err(|_| "the recipient is not a matter1 address".to_string())?;
    let whole: u64 = amount_matter
        .parse()
        .map_err(|_| format!("the amount should be a whole number of MATTER, got {amount_matter}"))?;
    let amount = whole
        .checked_mul(params::QUANTA_PER_MATTER)
        .ok_or("that amount is larger than every coin that will ever exist")?;

    // The nonce has to match the account's next one, or the chain rejects the
    // transfer as a replay. Read it locally when the database is free; ask the
    // running node's /v1/account for it otherwise.
    let nonce = match nonce {
        Some(n) => n,
        None => {
            let mut kv = open(dir).map_err(|_| {
                "pass --nonce: the chain database is in use by the running node, so read it from /v1/account"
                    .to_string()
            })?;
            State::new(&mut kv).account(&sk.address()).nonce
        }
    };

    // Block space is priced by the byte, and a post-quantum transfer is about
    // 5.3 KB. Defaulting to zero would hand the sender a transaction that no
    // node will accept, so the default is what the rule actually asks for.
    let body = |fee| TxBody { nonce, from: sk.public(), fee, kind: TxKind::Transfer { to, amount } };
    let needed = params::min_fee_for(Tx::sign(body(0), &sk).encode().len());
    let fee = match fee {
        Some(f) if f < needed => {
            return Err(format!(
                "a fee of {f} does not pay for this transaction's {} bytes; {needed} quanta is the minimum",
                Tx::sign(body(0), &sk).encode().len()
            ))
        }
        Some(f) => f,
        None => needed,
    };
    let tx = Tx::sign(body(fee), &sk);
    let raw = hex(&tx.encode());
    println!("From    {}", sk.address());
    println!("To      {to}");
    println!("Amount  {whole} MATTER   (nonce {nonce}, fee {fee})");
    println!("Id      {}", hex(&tx.id()));
    // On its own line and unescaped, so it can be piped somewhere.
    println!("Hex     {raw}\n");
    println!("Hand it to any node to relay:");
    println!("  curl -s http://127.0.0.1:30334/v1/tx -H 'content-type: application/json' \\");
    println!("    -d '{{\"hex\":\"{raw}\"}}'");
    Ok(())
}

/// Put every nano the chain has released to work on a target's candidates.
///
/// This is what the chain is for. Mining trained these nanos; confirming their
/// blocks released them; here they are, judging compounds together.
fn swarm_cmd(dir: &Path, count: usize) -> Result<(), String> {
    let kv = open(dir)?;
    let ds_dir = dir.join("datasets");
    let datasets = Datasets::new(ds_dir.clone(), matter_train::synth::BITS);
    let mut chain = NodeChain::new(kv, datasets).ok_or("this chain has no genesis block")?;

    let height = chain.state().height();
    let epoch = height / params::EPOCH_BLOCKS;
    let task = chain.state().task(epoch);
    let nanos = chain.released_nanos(1, 10_000);
    if nanos.is_empty() {
        return Err("no blocks yet, so no nanos have been released — mine some first".into());
    }

    // The nanos were trained on the open task's data where there is one, and on
    // the idle dataset otherwise; either way they must be judged on the same
    // data they learned from.
    let data_hash = nanos[0].data_hash;
    let mut ds = Datasets::new(ds_dir, matter_train::synth::BITS);
    let data = ds.get(&data_hash).ok_or_else(|| {
        format!("this node does not hold the dataset {} that those nanos were trained on", hex(&data_hash))
    })?;

    let (target_id, target_name) = match &task {
        Some(t) => {
            let name = chain.state().target(&t.target_id).map(|x| x.name).unwrap_or_else(|| "unnamed".into());
            (t.target_id, name)
        }
        // No task open: judge against the chain's own idle work, so the command
        // still shows what a swarm does.
        None => ([0u8; 32], "no open task (idle work)".to_string()),
    };
    let candidates = swarm::placeholder_candidates(&target_id, count, matter_train::synth::BITS);

    println!("Target      {target_name}");
    println!("Nanos       {} released by {} block(s)", nanos.len(), height);
    println!("Candidates  {}\n", candidates.len());

    let mut swarm = Swarm::new(10_000);
    let started = Instant::now();
    let ranked = swarm.judge(&nanos, &data, &candidates);
    let (trained, hits) = swarm.stats();

    println!("  rank  candidate      score     spread   voters");
    for (i, a) in ranked.iter().take(10).enumerate() {
        println!("  {:>4}  {:>9}  {:>9}  {:>9}  {:>7}", i + 1, a.candidate, a.score, a.spread, a.voters);
    }
    println!("\n{} nano(s) trained, {hits} from cache, in {:.1?}", trained, started.elapsed());
    println!("Score is the swarm's median view in Q16; spread is how far apart its members are.");
    println!("A tight spread on a high score is the swarm agreeing something is worth a look.");
    Ok(())
}

/// Where the miner has got to in its search.
///
/// Training is deterministic, so the same parent and nonce always produce the
/// same nano and the same weights. A miner that began at nonce zero every round
/// would therefore retry work it already knows fails, and once a parent needed
/// more attempts than one round allows it would never find another block. The
/// nonce only restarts when the parent changes.
#[derive(Default)]
struct Search {
    parent: Option<Hash32>,
    next_nonce: u64,
}

impl Search {
    /// The nonce to start this round at, given the parent being mined on.
    fn round(&mut self, parent: Hash32, per_round: u64) -> u64 {
        if self.parent != Some(parent) {
            self.parent = Some(parent);
            self.next_nonce = 0;
        }
        let start = self.next_nonce;
        self.next_nonce = self.next_nonce.saturating_add(per_round);
        start
    }
}

/// Mine until the node stops, announcing each block found.
///
/// Training is pure CPU work and runs on a blocking thread, so it never stalls
/// the network tasks sharing this runtime.
async fn mine_loop(svc: Arc<Service<NodeChain<DiskKv>>>, sk: SecretKey, datasets: Arc<Mutex<Datasets>>) {
    let miner = sk.address();
    let mut announced_wait = false;
    // Where to carry on from. Training is deterministic: the same parent and the
    // same nonce always produce the same nano, so a miner that restarted its
    // nonce each round would retry identical work for ever and never find
    // another block. The nonce only resets when the parent changes, because that
    // is the only thing that makes the old attempts worth repeating.
    let mut search = Search::default();
    loop {
        let Some(work) = svc.with_chain(|c| c.mining_work()).await else { return };
        let data = datasets.lock().expect("datasets").get(&work.data_hash);
        let Some(data) = data else {
            // Nothing here can train on this task's data, so there is nothing
            // this node could mine that anybody would accept. Say so once.
            if !announced_wait {
                println!("Waiting for the current task's dataset before mining.");
                announced_wait = true;
            }
            tokio::time::sleep(Duration::from_secs(10)).await;
            continue;
        };
        announced_wait = false;

        let start = search.round(work.prev, ATTEMPTS_PER_ROUND);

        let found = tokio::task::spawn_blocking({
            let (prev, task_id, data_hash, target) = (work.prev, work.task_id, work.data_hash, work.target);
            move || {
                // Every nano trained on the way to a block is a trained model,
                // and the point of the design is that they go to work on the
                // open target once the block confirms. So the round keeps them
                // and the winning block carries them.
                let mut trained: Vec<NanoSpec> = Vec::new();
                for nonce in start..start + ATTEMPTS_PER_ROUND {
                    let spec = NanoSpec {
                        task_id,
                        seed: pot_seed(&prev, &miner, nonce, &task_id),
                        arch_id: ARCH_FP1024_H16,
                        hparam_id: HP_CONSENSUS,
                        data_hash,
                        code_version: matter_core::types::TRAINER_CODE_VERSION,
                    };
                    let Ok(w) = train(&data, &spec, ARCH_FP1024_H16, HP_CONSENSUS) else { return None };
                    let wh = w.hash();
                    if matter_core::block::meets_target(&wh, &target) {
                        return Some((spec, wh, nonce, trained));
                    }
                    // The winner travels in the header, so it is not repeated
                    // here; the rest are the swarm.
                    if trained.len() < params::MAX_SWARM_PER_BLOCK {
                        trained.push(spec);
                    }
                }
                None
            }
        })
        .await;

        let Ok(Some((nano, weights_hash, nonce, swarm))) = found else { continue };

        // Transactions waiting in the mempool. Without these the chain produces
        // blocks for ever and no balance ever changes.
        let txs = svc
            .with_chain(move |c| c.select_txs(work.height, work.height / params::EPOCH_BLOCKS))
            .await
            .unwrap_or_default();

        let header = BlockHeader {
            version: 1,
            prev: work.prev,
            height: work.height,
            time_unix: now().max(work.earliest_time),
            epoch: work.height / params::EPOCH_BLOCKS,
            task_id: work.task_id,
            miner,
            nonce,
            nano,
            weights_hash,
            tx_root: matter_core::tx_root(&txs),
            swarm_root: matter_core::swarm_root(&swarm),
            target: work.target,
        };
        let block = Block { header, txs, swarm };
        let (id, height) = (block.id(), block.header.height);

        // Through the service, so the block is applied in the same place as
        // every block from a peer and two can never be applied at once.
        // Somebody else may have got there first, in which case the parent moved
        // under us and this block simply does not apply. That is not an error.
        if let Some(Ok(())) = svc.with_chain(move |c| c.accept_own(&block, &weights_hash)).await {
            println!("Mined block {height}");
            svc.announce_block(id).await;
        }
    }
}

/// Keep the released nanos working on the open target, for as long as the node
/// runs.
///
/// This is the node's standing job. Mining finds blocks; confirming them
/// releases nanos; this is where those nanos earn their keep. It runs on a
/// blocking thread and at a gentle cadence, because serving peers and verifying
/// blocks come first: a node that stops answering the network to do science is
/// not helping the network.
async fn swarm_loop(
    svc: Arc<Service<NodeChain<DiskKv>>>,
    ds_dir: PathBuf,
    candidates: usize,
    best: Arc<Mutex<Option<Assessment>>>,
) {
    let mut tick = tokio::time::interval(SWARM_EVERY);
    loop {
        tick.tick().await;
        let Some((nanos, target_id)) = svc
            .with_chain(move |c| {
                let height = c.state().height();
                let epoch = height / params::EPOCH_BLOCKS;
                let target_id = c.state().task(epoch).map(|t| t.target_id).unwrap_or([0u8; 32]);
                (c.released_nanos(1, MAX_SWARM_NANOS), target_id)
            })
            .await
        else {
            return;
        };
        if nanos.is_empty() {
            continue;
        }
        let ds_dir = ds_dir.clone();
        let best = best.clone();
        let done = tokio::task::spawn_blocking(move || {
            let mut ds = Datasets::new(ds_dir, matter_train::synth::BITS);
            let data = ds.get(&nanos[0].data_hash)?;
            let cands = swarm::placeholder_candidates(&target_id, candidates, matter_train::synth::BITS);
            let ranked = Swarm::new(MAX_SWARM_NANOS).judge(&nanos, &data, &cands);
            let top = ranked.first().copied();
            if let (Some(top), Ok(mut slot)) = (top, best.lock()) {
                *slot = Some(top);
            }
            top.map(|t| (t, nanos.len()))
        })
        .await;
        if let Ok(Some((top, n))) = done {
            println!(
                "Swarm: {n} nano(s) judged {candidates} candidates — best is #{} at {} (spread {})",
                top.candidate, top.score, top.spread
            );
        }
    }
}

/// How often the swarm takes a pass, and the most nanos it puts to work. Both
/// are limits on this node's effort, not on the chain.
const SWARM_EVERY: Duration = Duration::from_secs(120);
const MAX_SWARM_NANOS: usize = 2_000;

/// Describe catching up the way somebody watching a progress bar would want it:
/// how far behind, and roughly how long is left at the rate it is actually
/// going.
fn sync_line(height: u64, best: u64, blocks_per_sec: f64, peers: usize) -> String {
    // With nobody to compare against, this node does not know whether it is in
    // sync, and saying so would be a confident guess.
    if peers == 0 {
        return format!("At block {height}, looking for peers");
    }
    if best <= height {
        return format!("In sync at block {height}");
    }
    let behind = best - height;
    if blocks_per_sec <= 0.0 {
        return format!("Catching up: {behind} block(s) behind");
    }
    let secs = (behind as f64 / blocks_per_sec).round() as u64;
    format!("Catching up: {behind} block(s) behind, about {} left", plain_duration(secs))
}

/// A duration in words, not seconds: "about 3 minutes left" rather than "187s".
fn plain_duration(secs: u64) -> String {
    match secs {
        0..=45 => "under a minute".to_string(),
        // Past about three quarters of an hour, "52 minutes" is less use than
        // "about an hour".
        46..=2700 => {
            let m = (secs as f64 / 60.0).round() as u64;
            if m <= 1 {
                "about a minute".to_string()
            } else {
                format!("{m} minutes")
            }
        }
        _ => {
            let h = (secs as f64 / 3600.0).round() as u64;
            if h <= 1 {
                "about an hour".to_string()
            } else {
                format!("{h} hours")
            }
        }
    }
}

/// Join the network and stay in sync until interrupted.
#[allow(clippy::too_many_arguments)]
async fn run(
    dir: &Path,
    listen: SocketAddr,
    seeds: Vec<SocketAddr>,
    lan: bool,
    mining: bool,
    swarming: bool,
    rpc: Option<SocketAddr>,
    assume_valid: Option<(Hash32, u64)>,
) -> Result<(), String> {
    let kv = open(dir)?;
    let ds_dir = dir.join("datasets");
    std::fs::create_dir_all(&ds_dir).ok();
    // One copy for the chain's own verification, one for the miner.
    let datasets = Datasets::new(ds_dir.clone(), matter_train::synth::BITS);
    // Shared: the mining loop trains with it, and the RPC needs it to verify a
    // nonce submitted by an external GPU miner.
    let shared_datasets = Arc::new(Mutex::new(Datasets::new(ds_dir, matter_train::synth::BITS)));
    let mut chain = NodeChain::new(kv, datasets).ok_or("this chain has no genesis block")?;
    if let Some((id, h)) = assume_valid {
        chain.set_assume_valid(Some((id, h)));
        println!("Taking block {} at height {h} on trust: blocks below it are applied", hex(&id));
        println!("without retraining, and their datasets are never fetched. Everything from");
        println!("that height on is verified in full. If a different block turns up there,");
        println!("this node stops rather than keep a history it was not told to expect.");
    }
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
    let svc = Arc::new(Service::start(cfg, chain).await.map_err(|e| format!("cannot listen on {listen}: {e}"))?);
    println!("Listening on {listen}");
    if lan {
        println!("Looking for peers on the local network; no seed server is used.");
    }
    if !seeds.is_empty() {
        println!("Dialling {} given peer(s)", seeds.len());
    }
    if mining {
        let sk = load_key(dir)?;
        println!("Mining to {}", sk.address());
        tokio::spawn(mine_loop(svc.clone(), sk, shared_datasets.clone()));
    }
    let best: Arc<Mutex<Option<Assessment>>> = Arc::new(Mutex::new(None));
    if let Some(addr) = rpc {
        let (svc2, best2, ds2) = (svc.clone(), best.clone(), shared_datasets.clone());
        tokio::spawn(async move {
            if let Err(e) = matter_node::rpc::serve(addr, svc2, best2, ds2).await {
                eprintln!("RPC stopped: {e}");
            }
        });
        println!("RPC on http://{addr}  (try /v1/status)");
        if !addr.ip().is_loopback() {
            println!("  Note: this port accepts transactions and blocks. Put a reverse proxy in front of it.");
        }
    }
    if swarming {
        println!("Released nanos will work the open target as blocks confirm.");
        tokio::spawn(swarm_loop(svc.clone(), dir.join("datasets"), 200, best.clone()));
    }

    let mut tick = tokio::time::interval(Duration::from_secs(15));
    let mut last = height;
    let mut last_at = std::time::Instant::now();
    let mut rate = 0.0f64;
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

                // Smooth the rate, so one slow tick does not swing the estimate.
                let elapsed = last_at.elapsed().as_secs_f64().max(0.001);
                let this_rate = (h.saturating_sub(last)) as f64 / elapsed;
                rate = if rate == 0.0 { this_rate } else { rate * 0.6 + this_rate * 0.4 };
                last = h;
                last_at = std::time::Instant::now();

                let best = svc.best_peer_height().max(h);
                println!("{} · {peers} peer(s)", sync_line(h, best, rate, peers));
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
        (Some("restore"), Some(d)) => {
            // The words come from a prompt, not the command line: a shell keeps
            // a history, and a recovery phrase does not belong in it.
            println!("Type or paste your 24 recovery words, then press Enter:");
            let mut line = String::new();
            match std::io::stdin().read_line(&mut line) {
                Ok(_) => restore(&d, &line),
                Err(e) => Err(format!("could not read the phrase: {e}")),
            }
        }
        (Some("demo"), Some(d)) => demo(&d),
        (Some("send"), Some(d)) => {
            let to = args.get(2).cloned().unwrap_or_default();
            let amount = args.get(3).cloned().unwrap_or_default();
            if to.is_empty() || amount.is_empty() {
                Err("usage: matter-node send <dir> <matter1address> <amount> [--nonce N] [--fee quanta]".into())
            } else {
                let nonce = flag("--nonce").and_then(|x| x.parse().ok());
                let fee = flag("--fee").and_then(|x| x.parse().ok());
                send_cmd(&d, &to, &amount, nonce, fee)
            }
        }
        (Some("post-task"), Some(d)) => {
            let csv = args.get(2).cloned().unwrap_or_default();
            let name = flag("--name").unwrap_or_default();
            let cutoff = flag("--cutoff").and_then(|x| x.parse().ok());
            let epoch = flag("--epoch").and_then(|x| x.parse().ok());
            match (csv.is_empty() || name.is_empty(), cutoff, epoch) {
                (false, Some(cutoff), Some(epoch)) => post_task_cmd(
                    &d,
                    &csv,
                    &name,
                    &flag("--ref").unwrap_or_default(),
                    cutoff,
                    epoch,
                    flag("--pool").and_then(|x| x.parse().ok()).unwrap_or(0),
                    flag("--topk").and_then(|x| x.parse().ok()).unwrap_or(20),
                ),
                _ => Err("usage: matter-node post-task <dir> <data.csv> --name <target> --cutoff <unix> \
                          --epoch <n> [--ref UniProt:XXXXX] [--pool MATTER] [--topk N]"
                    .into()),
            }
        }
        (Some("swarm"), Some(d)) => {
            let n = flag("--candidates").and_then(|x| x.parse().ok()).unwrap_or(200);
            swarm_cmd(&d, n)
        }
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
            let mining = args.iter().any(|a| a == "--mine");
            let swarming = !args.iter().any(|a| a == "--no-swarm");
            // Localhost by default: the RPC accepts writes, and a node open to
            // the whole internet without a proxy in front of it is a problem.
            let rpc = match flag("--rpc").as_deref() {
                Some("off") => None,
                Some(a) => match a.parse::<SocketAddr>() {
                    Ok(a) => Some(a),
                    Err(_) => {
                        eprintln!("ERROR: --rpc wants host:port or off, got {a}");
                        std::process::exit(2);
                    }
                },
                None => Some("127.0.0.1:30334".parse().unwrap()),
            };
            let rt = tokio::runtime::Runtime::new().expect("runtime");
            // Joining without retraining the whole chain. Both parts are
            // required together: a height alone would mean trusting whatever a
            // peer put there, which is the one thing this must not mean.
            let assume_valid = match (flag("--assume-valid"), flag("--assume-height")) {
                (Some(id), Some(h)) => {
                    let id32: Option<Hash32> =
                        matter_core::hash::unhex(&id).and_then(|v| v.try_into().ok());
                    match (id32, h.parse::<u64>()) {
                        (Some(id), Ok(h)) => Some((id, h)),
                        _ => {
                            eprintln!("--assume-valid takes a 32-byte block id in hex, --assume-height a number");
                            std::process::exit(2);
                        }
                    }
                }
                (None, None) => None,
                _ => {
                    eprintln!("--assume-valid and --assume-height are given together or not at all:");
                    eprintln!("a height on its own would mean trusting whatever a peer puts there.");
                    std::process::exit(2);
                }
            };
            rt.block_on(run(&d, listen, seeds, lan, mining, swarming, rpc, assume_valid))
        }
        _ => {
            eprintln!("usage:");
            eprintln!("  matter-node init   <dir> [--authority matter1...]");
            eprintln!("  matter-node restore <dir>");
            eprintln!("  matter-node status <dir>");
            eprintln!("  matter-node demo   <dir>");
            eprintln!("  matter-node swarm  <dir> [--candidates 200]");
            eprintln!("  matter-node send   <dir> <matter1address> <amount> [--nonce N] [--fee quanta]");
            eprintln!("                           [--mine] [--no-swarm] [--no-lan]");
            eprintln!("  matter-node run    <dir> [--listen 0.0.0.0:30333] [--peer host:port,...] [--mine] [--no-lan]
  matter-node post-task <dir> <data.csv> --name <target> --cutoff <unix> --epoch <n>
                           [--ref UniProt:XXXXX] [--pool MATTER] [--topk N]");
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

/// Post a real task from a dataset on disk.
///
/// This is what turns a CSV into something the network will work on, and until
/// now there was no way to do it: the chain has carried `PostTarget` and
/// `PostTask` from the start, but nothing built them except the demo, with
/// synthetic data it generated itself.
///
/// The split is the whole point. Rows published before the cutoff are what a
/// nano trains on; rows published after it are what it is scored against, and
/// they go out with their values removed. The answers are committed to in the
/// task and published only once submissions close, so the inputs can be handed
/// to anybody while the answers stay out of reach — and because the answers
/// already exist in the world and the cutoff is on the chain, anyone can audit
/// afterwards that the scored rows really did postdate it. Nobody, the proposer
/// included, can forge them.
#[allow(clippy::too_many_arguments)]
fn post_task_cmd(
    dir: &Path,
    csv_path: &str,
    name: &str,
    external_ref: &str,
    cutoff: u64,
    epoch: u64,
    pool_matter: u64,
    topk: u32,
) -> Result<(), String> {
    let sk = load_key(dir)?;
    let text = std::fs::read_to_string(csv_path).map_err(|e| format!("cannot read {csv_path}: {e}"))?;
    let all = Dataset::from_csv(&text, synth::BITS).map_err(|e| format!("{csv_path} is not a dataset: {e:?}"))?;
    let (train_set, scored) = all.back_dated_split(cutoff);
    if train_set.rows.is_empty() || scored.rows.is_empty() {
        return Err(format!(
            "the cutoff leaves {} training rows and {} scored rows; both sides need data",
            train_set.rows.len(),
            scored.rows.len()
        ));
    }
    let scored_inputs = scored.without_values();
    let truth: Vec<i32> = scored.rows.iter().map(|r| r.value).collect();

    let ds_dir = dir.join("datasets");
    std::fs::create_dir_all(&ds_dir).map_err(|e| format!("cannot create {}: {e}", ds_dir.display()))?;
    for (d, what) in [(&train_set, "training rows"), (&scored_inputs, "scored rows, answers withheld")] {
        let p = ds_dir.join(format!("{}.csv", hex(&d.hash())));
        std::fs::write(&p, d.to_csv()).map_err(|e| format!("cannot write {}: {e}", p.display()))?;
        println!("{:<34} {} rows -> {}", what, d.rows.len(), p.display());
    }

    let target = Target {
        name: name.into(),
        class: TargetClass::Oncology,
        sequence_hash: matter_core::hash::tagged("MATTER/TARGET", &[name.as_bytes(), external_ref.as_bytes()]),
        external_ref: external_ref.into(),
    };
    let task = Task {
        epoch,
        target_id: target.id(),
        dataset_hash: train_set.hash(),
        scored_hash: scored_inputs.hash(),
        // Datasets travel between peers by hash, so this is a courtesy for
        // anyone fetching out of band rather than something nodes rely on.
        dataset_url: String::new(),
        holdout: Holdout::BackDated { cutoff_unix: cutoff, scored_commitment: Holdout::commit(epoch, &truth) },
        scoring_rule: RULE_SPEARMAN_TOPK,
        topk,
        // Paid only above what the published baseline reaches, so a finding has
        // to beat the obvious answer and not merely exist.
        baseline: 0,
        caps: NanoCaps::default(),
        reward_pool: pool_matter.saturating_mul(params::QUANTA_PER_MATTER),
        proposer: sk.address(),
        open_block: epoch * params::EPOCH_BLOCKS,
    };
    matter_core::safety::task_is_admissible(&task, &target).map_err(|e| format!("{e:?}"))?;

    let nonce = read_nonce(dir, &sk.address())?;
    let mut txs = Vec::new();
    for (i, kind) in [TxKind::PostTarget(Box::new(target)), TxKind::PostTask(Box::new(task))].into_iter().enumerate() {
        let n = nonce + i as u64;
        let probe = Tx::sign(TxBody { nonce: n, from: sk.public(), fee: 0, kind: kind.clone() }, &sk);
        let fee = params::min_fee_for(probe.encode().len());
        txs.push(Tx::sign(TxBody { nonce: n, from: sk.public(), fee, kind }, &sk));
    }

    println!("\nEpoch      {epoch}  (opens at block {})", epoch * params::EPOCH_BLOCKS);
    println!("Cutoff     {cutoff}");
    println!("Pool       {pool_matter} MATTER");
    println!("\nTwo transactions, in this order. The target has to be on the chain before");
    println!("the task that names it, so relay them in order and let the first confirm:");
    for (label, t) in [("target", &txs[0]), ("task", &txs[1])] {
        println!("\n{label} (nonce {}, fee {}):", t.body.nonce, t.body.fee);
        println!("  curl -s <node>/v1/tx -H 'content-type: application/json' \\");
        println!("    -d '{{\"hex\":\"{}\"}}'", hex(&t.encode()));
    }
    println!("\nThe answers are committed to, not published. After submissions close, reveal");
    println!("them with the values of the scored rows in the same order as the file above.");
    Ok(())
}

/// The authority's next nonce, from the chain if it can be opened.
fn read_nonce(dir: &Path, who: &Address) -> Result<u64, String> {
    match DiskKv::open(&dir.join("chain.matterdb")) {
        Ok(mut kv) => Ok(State::new(&mut kv).account(who).nonce),
        // A running node holds the database, which is the usual case.
        Err(_) => Err("the chain database is in use by the running node, so read the nonce from \
                       /v1/account/<address> and pass it with --nonce"
            .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_search_never_retries_work_it_already_did() {
        // The bug this guards: with the nonce restarting each round, a miner
        // retried the same nanos for ever and the chain stopped dead.
        let mut s = Search::default();
        let a = [1u8; 32];
        assert_eq!(s.round(a, 24), 0);
        assert_eq!(s.round(a, 24), 24, "the second round carries on where the first left off");
        assert_eq!(s.round(a, 24), 48);
        // A new parent makes the old attempts worth repeating, because the seed
        // is bound to the parent.
        assert_eq!(s.round([2u8; 32], 24), 0, "a new parent starts a new search");
        assert_eq!(s.round([2u8; 32], 24), 24);
    }

    #[test]
    fn progress_is_reported_in_words_a_person_can_use() {
        assert_eq!(sync_line(10, 10, 5.0, 3), "In sync at block 10");
        assert_eq!(sync_line(10, 4, 5.0, 3), "In sync at block 10", "ahead of every peer still counts as in sync");
        // With no peers, claiming to be in sync would be a guess.
        assert_eq!(sync_line(0, 0, 0.0, 0), "At block 0, looking for peers");
        assert!(
            sync_line(0, 500, 0.0, 1).contains("500 block(s) behind"),
            "with no rate yet, still say how far behind"
        );
        let line = sync_line(0, 600, 10.0, 1);
        assert!(line.contains("about a minute left"), "600 blocks at 10/s is about a minute: {line}");

        assert_eq!(plain_duration(5), "under a minute");
        assert_eq!(plain_duration(600), "10 minutes");
        assert_eq!(plain_duration(3600), "about an hour");
        assert_eq!(plain_duration(36_000), "10 hours");
    }
}
