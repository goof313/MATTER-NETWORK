//! The real chain, behind the network layer's `ChainView`.
//!
//! Verifying a block means retraining its nano, which needs the task's dataset.
//! A node keeps the datasets it has seen under `datasets/<hash>.csv` in its data
//! directory and looks them up by the `data_hash` in the block's nano spec; a
//! block whose dataset is not held cannot be verified, so it is kept rather than
//! accepted, and nobody is blamed for it.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use matter_core::codec::Canonical;
use matter_core::hash::{hex, Hash32};
use matter_core::params;
use matter_core::types::NanoSpec;
use matter_core::{Block, BlockHeader, Tx};
use matter_p2p::chain::{ChainView, Reject};
use matter_train::{train, Dataset};

use crate::chain::{apply_block, settle_with, ChainErr, Verdict};
use crate::{apply_writes, Kv, Overlay, State};

/// Everything needed to begin mining the next block.
#[derive(Debug, Clone)]
pub struct MiningWork {
    pub prev: Hash32,
    pub height: u64,
    pub task_id: Hash32,
    pub data_hash: Hash32,
    pub target: Hash32,
    /// The chain rejects a block at or before the median of the recent past, so
    /// a block made in the same second as its parent is nudged forward.
    pub earliest_time: u64,
}

/// Datasets this node holds, loaded from disk on demand and then kept.
pub struct Datasets {
    dir: PathBuf,
    n_bits: u32,
    cache: HashMap<Hash32, Arc<Dataset>>,
}

impl Datasets {
    pub fn new(dir: PathBuf, n_bits: u32) -> Self {
        let mut cache = HashMap::new();
        // Always available, on every node, with nothing to fetch: the dataset
        // nanos train on when no task is open.
        let idle = matter_train::synth::idle();
        cache.insert(idle.hash(), Arc::new(idle));
        Datasets { dir, n_bits, cache }
    }

    /// Make a dataset available without a file, for tests and for the node that
    /// posted the task.
    pub fn insert(&mut self, d: Dataset) {
        self.cache.insert(d.hash(), Arc::new(d));
    }

    /// The raw bytes of a dataset this node holds, for serving to a peer.
    ///
    /// Read from the file rather than re-encoded from the parsed form: a peer
    /// checks what it receives against the hash, and only the exact bytes that
    /// produced that hash will do.
    pub fn raw(&self, h: &Hash32) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(format!("{}.csv", hex(h)))).ok()
    }

    /// Store a dataset received from a peer, keeping it only if the bytes are
    /// the ones asked for.
    ///
    /// This is what makes fetching from strangers safe. A dataset is named by
    /// the hash of its contents, so a peer cannot substitute different data: it
    /// either sends the bytes that hash to the name, or what it sends is thrown
    /// away. Nothing else about the peer has to be trusted.
    pub fn store(&mut self, h: &Hash32, bytes: &[u8]) -> bool {
        let Ok(text) = std::str::from_utf8(bytes) else { return false };
        let Ok(d) = Dataset::from_csv(text, self.n_bits) else { return false };
        if d.hash() != *h {
            return false;
        }
        std::fs::create_dir_all(&self.dir).ok();
        if std::fs::write(self.dir.join(format!("{}.csv", hex(h))), bytes).is_err() {
            return false;
        }
        self.cache.insert(*h, Arc::new(d));
        true
    }

    /// Drop a dataset from this node, cache and file alike.
    ///
    /// The idle dataset is never dropped: every node must always be able to
    /// train when no task is open.
    pub fn forget(&mut self, h: &Hash32) {
        if *h == matter_train::synth::idle().hash() {
            return;
        }
        self.cache.remove(h);
        std::fs::remove_file(self.dir.join(format!("{}.csv", hex(h)))).ok();
    }

    pub fn has(&self, h: &Hash32) -> bool {
        self.cache.contains_key(h) || self.dir.join(format!("{}.csv", hex(h))).exists()
    }

    pub fn get(&mut self, h: &Hash32) -> Option<Arc<Dataset>> {
        if let Some(d) = self.cache.get(h) {
            return Some(d.clone());
        }
        let path = self.dir.join(format!("{}.csv", hex(h)));
        let text = std::fs::read_to_string(path).ok()?;
        let d = Dataset::from_csv(&text, self.n_bits).ok()?;
        // Only trust a file whose contents hash to the name it was asked for.
        if d.hash() != *h {
            return None;
        }
        let d = Arc::new(d);
        self.cache.insert(*h, d.clone());
        Some(d)
    }
}

/// A transaction may sit this far ahead of the sender's current nonce, so a
/// short run can be sent at once without the mempool holding anything forever.
const MEMPOOL_NONCE_LOOKAHEAD: u64 = 16;

/// How many transactions a node will hold for later.
///
/// Unbounded, this is free memory for anyone who can sign: transactions are
/// gossiped to every peer and kept until they are mined, so a sender who never
/// expects them to confirm can still make every node store them.
pub const MEMPOOL_MAX: usize = 50_000;

/// How many pending transactions one sender may have waiting.
///
/// The nonce lookahead deliberately lets a sender queue a short run at once, and
/// without a cap that becomes the whole mempool: one funded account can crowd
/// out every other sender on the network for the price of the fees.
pub const MEMPOOL_PER_SENDER: usize = 32;

/// How far back a reorganisation will go.
///
/// A bound is needed for two reasons. Walking back to genesis on every competing
/// block is work a peer can ask for for free, and a node that would undo
/// thousands of blocks on request can be made to throw away a day of history by
/// a branch that is cheap to fake at low difficulty. Beyond this depth a node
/// keeps what it has and waits for a human.
pub const MAX_REORG_DEPTH: usize = 128;

/// How far ahead of our clock a block may be timestamped is a consensus rule in
/// `apply_block`; this is just the node's own clock.
pub(crate) fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub struct NodeChain<K: Kv> {
    kv: K,
    genesis: Hash32,
    datasets: Datasets,
    /// Transactions heard but not yet in a block.
    mempool: HashMap<Hash32, Tx>,
    /// A block this node takes on trust, and the height it sits at.
    ///
    /// Joining the network otherwise means retraining every block from genesis —
    /// about 40 ms each, so better than five hours at half a million blocks — and
    /// holding every dataset any task ever used, because a block can only be
    /// checked against the data it was trained on. That second cost is the
    /// harder one: it makes joining depend on fetching gigabytes of history
    /// nobody needs afterwards.
    ///
    /// With this set, blocks below that height are applied without retraining.
    /// Their structure is still checked in full, and that check is not weakened
    /// by skipping the training: every block commits to its parent, so when the
    /// block at this height turns out to have the expected id, every ancestor
    /// leading to it is confirmed to be the one this node was told to expect.
    /// Verifying one id settles the whole prefix's shape.
    ///
    /// What is taken on trust is only that the skipped blocks' training was
    /// real — that the network validated it when they were new. Everything from
    /// this height on is verified in full. That is the bargain, and it is the
    /// operator's to make: `None` by default, and a node that sets it is saying
    /// it believes this block is in the real chain.
    assume_valid: Option<(Hash32, u64)>,
    /// What this node believes the time is, when it should not ask the system.
    ///
    /// A block is refused for claiming a time too far ahead of the node's own
    /// clock, so testing that rule at all means being able to say what the
    /// clock reads. Left as `None` in a real node, which asks the system.
    clock: Option<u64>,
}

impl<K: Kv> NodeChain<K> {
    pub fn new(mut kv: K, datasets: Datasets) -> Option<Self> {
        let genesis = State::new(&mut kv).header_at(0)?.id();
        Some(NodeChain { kv, genesis, datasets, mempool: HashMap::new(), assume_valid: None, clock: None })
    }

    /// The datasets this node holds. The network task serves them to peers and
    /// fills in the ones a task needs.
    /// Take a block on trust, so joining need not retrain the whole chain.
    /// See the field's own note for what this does and does not assume.
    pub fn set_assume_valid(&mut self, at: Option<(Hash32, u64)>) {
        self.assume_valid = at;
    }

    /// Whether this block's training may be skipped.
    fn assumed(&self, h: &BlockHeader) -> bool {
        matches!(self.assume_valid, Some((_, height)) if h.height < height)
    }

    /// Fix what this node thinks the time is, instead of asking the system.
    pub fn set_clock(&mut self, t: Option<u64>) {
        self.clock = t;
    }

    fn now(&self) -> u64 {
        self.clock.unwrap_or_else(now)
    }

    /// Take the store back out. For tests that want to drive the real node and
    /// then go on inspecting the state directly.
    pub fn into_kv(self) -> K {
        self.kv
    }

    pub fn datasets_mut(&mut self) -> &mut Datasets {
        &mut self.datasets
    }

    /// The dataset the epoch's open task needs, if this node does not have it.
    ///
    /// A block during an open task's epoch must be trained on that task's data,
    /// so a node without it can neither mine nor check anybody else's blocks: it
    /// drops off the chain until the epoch ends. Nothing distributed the data,
    /// either — a task carried a URL that nothing ever fetched, so in practice a
    /// task could only be worked by whoever already had the file on disk.
    pub fn missing_task_dataset(&mut self) -> Option<Hash32> {
        let work = self.mining_work();
        if !self.datasets.has(&work.data_hash) {
            return Some(work.data_hash);
        }
        // The scored rows too: a miner needs them to predict over, and a node
        // needs them to check that a revealed holdout has the right length.
        let epoch = work.height / params::EPOCH_BLOCKS;
        let scored = State::new(&mut self.kv).task(epoch).map(|t| t.scored_hash)?;
        if self.datasets.has(&scored) {
            return None;
        }
        Some(scored)
    }

    /// Direct access to chain state, for the commands that set a chain up
    /// (posting a task, revealing a holdout, closing an epoch).
    pub fn state(&mut self) -> State<'_, K> {
        State::new(&mut self.kv)
    }

    /// Everything a miner needs to start the next block, read in one pass:
    /// where it attaches, which task it serves, how hard it has to be, the
    /// earliest timestamp the chain will accept, and the data to train on.
    ///
    /// With no task open the nano trains on the idle dataset, which every node
    /// generates identically — so the chain keeps producing blocks between
    /// epochs instead of stalling, and those blocks are still verifiable.
    pub fn mining_work(&mut self) -> MiningWork {
        let idle = matter_train::synth::idle().hash();
        let st = State::new(&mut self.kv);
        let (prev, height) = match st.tip() {
            Some((h, n)) => (h, n + 1),
            None => ([0u8; 32], 0),
        };
        let epoch = height / params::EPOCH_BLOCKS;
        let open = st.task(epoch);
        let in_window = height % params::EPOCH_BLOCKS < params::SUBMIT_END;
        let (task_id, data_hash) = match open {
            Some(t) if in_window => (t.id(), t.dataset_hash),
            _ => ([0u8; 32], idle),
        };
        let difficulty = crate::chain::required_difficulty(&st, height);
        MiningWork {
            prev,
            height,
            task_id,
            data_hash,
            target: matter_core::target_from_difficulty(difficulty),
            earliest_time: crate::chain::median_past_time(&st, height) + 1,
        }
    }

    /// The nanos a confirmed block released: the one that found it, plus the
    /// swarm the miner trained on the way. These are what go to work on the
    /// targets once the block is part of the chain.
    pub fn released_nanos(&mut self, from_height: u64, limit: usize) -> Vec<NanoSpec> {
        let mut out = Vec::new();
        let st = State::new(&mut self.kv);
        let tip = st.height();
        for h in from_height..=tip {
            let Some(header) = st.header_at(h) else { continue };
            out.push(header.nano);
            if out.len() >= limit {
                break;
            }
            // The swarm specs live in the body, which this node keeps so it can
            // serve blocks to peers.
            let Some(raw) = st.body(&header.id()) else { continue };
            let Ok(b) = Block::decode(&raw) else { continue };
            for spec in b.swarm {
                out.push(spec);
                if out.len() >= limit {
                    return out;
                }
            }
        }
        out
    }

    pub fn mempool(&self) -> Vec<Tx> {
        self.mempool.values().cloned().collect()
    }

    /// Apply a block atomically: into an overlay first, committed only if every
    /// rule passed, so a rejected block leaves nothing behind.
    /// Re-run a challenged finding from the data it declared, and say whether
    /// what it claimed comes back.
    ///
    /// This is the verification `SubmitNano` deliberately skips. Checking every
    /// submission would mean retraining every one, so the chain takes a finding
    /// on trust and lets anyone stake against it; this is where that stake is
    /// decided. A miner can otherwise submit predictions it never trained for —
    /// copied from a rival, or fitted to a holdout it guessed — and keep the
    /// payout, because nothing ever looks.
    ///
    /// Deterministic on purpose: fixed-point training from a 104-byte seed, so
    /// every node re-running this gets the same weights and the same answer.
    /// There is no vote and no reporter to trust.
    fn verdict_for(&mut self, finding_id: &Hash32) -> Option<Verdict> {
        // Read what the re-run needs, then let go of the store: the datasets
        // live beside it and both cannot be borrowed at once.
        let (f, task) = {
            let st = State::new(&mut self.kv);
            let f = st.finding_by_id(finding_id)?;
            let page = st.page(finding_id)?;
            // The task, found by the id the page records. Tasks are kept by
            // epoch, so this walks back from the finding's accepted block.
            let task = (0..=page.accepted_block / params::EPOCH_BLOCKS)
                .rev()
                .find_map(|e| st.task(e).filter(|t| t.id() == page.task_id))?;
            (f, task)
        };
        let train_rows = self.datasets.get(&task.dataset_hash)?;
        let scored = self.datasets.get(&task.scored_hash)?;

        let w = train(&train_rows, &f.nano, f.nano.arch_id, f.nano.hparam_id).ok()?;
        // Both halves have to hold: genuine weights with invented predictions is
        // still a fabrication, and checking only the weights would miss it.
        let reproduces = w.hash() == f.weights_hash
            && f.predictions.len() == scored.rows.len()
            && scored.rows.iter().zip(&f.predictions).all(|(r, p)| w.predict(&r.bits) == *p);
        Some(Verdict { finding_id: *finding_id, reproduces })
    }

    fn apply(&mut self, b: &Block, recomputed: &Hash32) -> Result<(), ChainErr> {
        // The overlay borrows the store, so the writes are taken out of it
        // before the store is mutated: that is what ends the borrow, and it is
        // also what makes the block all-or-nothing.
        // Challenges coming due with this block, decided from the state before
        // it: a challenge posted in this very block does not settle in it.
        //
        // The re-runs happen out here because the overlay borrows the store and
        // because `apply_block` cannot train; a verdict that cannot be reached
        // fails the whole block rather than being skipped, since a node that
        // settled a different set from its peers would silently fork.
        let clock = self.now();
        let due = State::new(&mut self.kv).challenges_due(b.header.height);
        let mut verdicts = Vec::with_capacity(due.len());
        for id in &due {
            match self.verdict_for(id) {
                Some(v) => verdicts.push(v),
                None => return Err(ChainErr::CannotSettle(
                    "a challenged finding came due and this node cannot re-run it",
                )),
            }
        }

        let (result, writes) = {
            let mut ov = Overlay::new(&self.kv);
            let mut st = State::new(&mut ov);
            let r = apply_block(&mut st, b, recomputed, clock);
            if r.is_ok() {
                settle_with(&mut st, &verdicts, b.header.height);
                st.put_body(&b.id(), &b.encode());
                (r, Some(ov.into_writes()))
            } else {
                (r, None)
            }
        };
        if let Some(w) = writes {
            // What each of those keys held beforehand, read before anything is
            // overwritten. This is the only record of how to undo the block, and
            // without it a competing branch could never be switched to.
            let before: Vec<crate::state::UndoEntry> =
                w.iter().map(|(t, k, _)| (*t, k.clone(), self.kv.get(*t, k))).collect();
            let id = b.id();
            apply_writes(&mut self.kv, w);
            let mut st = State::new(&mut self.kv);
            st.put_undo(&id, &before);
            // Cumulative work, so branches can be compared later without
            // walking and re-deriving every difficulty on the way.
            let parent_work = if b.header.height == 0 { 0 } else { st.work(&b.header.prev).unwrap_or(0) };
            let w = parent_work.saturating_add(matter_core::block::work_from_target(&b.header.target));
            st.set_work(&id, w);
        }
        result
    }

    /// Undo the tip, putting back what every key it changed held before.
    ///
    /// The mempool gets the block's transactions back: they were valid when they
    /// were mined and are very likely still valid, and dropping them would make
    /// a reorganisation quietly lose people's transfers.
    fn rollback_tip(&mut self) -> Result<(), ChainErr> {
        let (tip, height) = match State::new(&mut self.kv).tip() {
            Some(t) => t,
            None => return Err(ChainErr::CannotReorganize("there is no tip to roll back")),
        };
        if height == 0 {
            return Err(ChainErr::CannotReorganize("genesis cannot be rolled back"));
        }
        let st = State::new(&mut self.kv);
        let Some(undo) = st.undo(&tip) else {
            // Without an undo record there is no way back, and guessing would
            // corrupt the state silently. Better to refuse the reorganisation.
            return Err(ChainErr::CannotReorganize("no undo record for the tip"));
        };
        let header = st.header_by_id(&tip).ok_or(ChainErr::CannotReorganize("the tip's header is missing"))?;
        let body = st.body(&tip).and_then(|raw| Block::decode(&raw).ok());

        for (t, k, v) in undo {
            match v {
                Some(val) => self.kv.put(t, &k, &val),
                None => self.kv.del(t, &k),
            }
        }
        let mut st = State::new(&mut self.kv);
        st.drop_undo(&tip);
        st.clear_height_index(height);
        // The header and body stay: this block may well become canonical again
        // if the other branch turns out to be shorter-lived.
        st.put_header_only(&header);
        st.set_tip(&header.prev, height.saturating_sub(1));

        if let Some(b) = body {
            for t in b.txs {
                let id = t.id();
                if self.mempool.len() < MEMPOOL_MAX {
                    self.mempool.insert(id, t);
                }
            }
        }
        Ok(())
    }

    /// Walk back from two blocks until they meet.
    ///
    /// Returns the common ancestor and the branch from it up to `other`, in the
    /// order the blocks must be applied.
    fn path_to(&mut self, other: &Hash32) -> Option<(Hash32, Vec<Hash32>)> {
        let st = State::new(&mut self.kv);
        let (tip, _) = st.tip()?;

        // Collect the current chain's ids by walking back from the tip, so an
        // ancestor can be recognised when the other branch reaches it.
        let mut ours = std::collections::HashSet::new();
        let mut cur = tip;
        for _ in 0..MAX_REORG_DEPTH {
            ours.insert(cur);
            match st.header_by_id(&cur) {
                Some(h) if h.height > 0 => cur = h.prev,
                _ => break,
            }
        }

        let mut branch = Vec::new();
        let mut cur = *other;
        for _ in 0..MAX_REORG_DEPTH {
            if ours.contains(&cur) {
                branch.reverse();
                return Some((cur, branch));
            }
            branch.push(cur);
            match st.header_by_id(&cur) {
                Some(h) if h.height > 0 => cur = h.prev,
                _ => return None,
            }
        }
        None
    }

    /// Switch to a heavier branch.
    ///
    /// Rolls back to the common ancestor, then applies the new branch. Every
    /// block is verified on the way, by re-training its nano exactly as a block
    /// arriving at the tip would be: a branch is not trusted because it claims
    /// more work, it is trusted because the work checks out.
    ///
    /// If any of it fails the original chain is put back. A half-applied
    /// reorganisation would leave a node on a state no other node shares, which
    /// is worse than refusing to switch at all.
    fn reorganize(&mut self, to: &Hash32) -> Result<(), ChainErr> {
        let old_tip = match State::new(&mut self.kv).tip() {
            Some((t, _)) => t,
            None => return Err(ChainErr::CannotReorganize("there is no tip to move from")),
        };
        let (ancestor, branch) = self
            .path_to(to)
            .ok_or(ChainErr::CannotReorganize("no common ancestor within the reorganisation limit"))?;
        if branch.is_empty() {
            return Ok(());
        }

        // Everything needed must be in hand before anything is undone.
        let mut blocks = Vec::with_capacity(branch.len());
        {
            let st = State::new(&mut self.kv);
            for id in &branch {
                let raw = st.body(id).ok_or(ChainErr::CannotReorganize("a block on the other branch is missing its body"))?;
                blocks.push(Block::decode(&raw).map_err(|_| ChainErr::CannotReorganize("a stored body does not decode"))?);
            }
        }

        // Remember how to get home if the new branch does not apply.
        let undone = {
            let st = State::new(&mut self.kv);
            let mut ids = Vec::new();
            let mut cur = old_tip;
            while cur != ancestor {
                ids.push(cur);
                match st.header_by_id(&cur) {
                    Some(h) => cur = h.prev,
                    None => return Err(ChainErr::CannotReorganize("a header on this chain is missing")),
                }
            }
            ids
        };
        let mut restore = Vec::with_capacity(undone.len());
        for id in &undone {
            let st = State::new(&mut self.kv);
            if let Some(raw) = st.body(id) {
                if let Ok(b) = Block::decode(&raw) {
                    restore.push(b);
                }
            }
            self.rollback_tip()?;
        }
        restore.reverse();

        let mut applied = 0usize;
        let mut failure = None;
        for b in &blocks {
            let Some(data) = self.datasets.get(&b.header.nano.data_hash) else {
                failure = Some(ChainErr::CannotReorganize("this node does not hold a dataset the other branch needs"));
                break;
            };
            let w = match train(&data, &b.header.nano, b.header.nano.arch_id, b.header.nano.hparam_id) {
                Ok(w) => w,
                Err(_) => {
                    failure = Some(ChainErr::CannotReorganize("a nano on the other branch does not train"));
                    break;
                }
            };
            match self.apply(b, &w.hash()) {
                Ok(()) => applied += 1,
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }

        if let Some(e) = failure {
            // Put the chain back exactly as it was.
            for _ in 0..applied {
                self.rollback_tip()?;
            }
            for b in &restore {
                let Some(data) = self.datasets.get(&b.header.nano.data_hash) else { break };
                let Ok(w) = train(&data, &b.header.nano, b.header.nano.arch_id, b.header.nano.hparam_id) else {
                    break;
                };
                let _ = self.apply(b, &w.hash());
            }
            return Err(e);
        }

        // Transactions that made it into the new branch are no longer pending,
        // including ones handed back by the rollback.
        for b in &blocks {
            for t in &b.txs {
                self.mempool.remove(&t.id());
            }
        }
        Ok(())
    }

    /// Choose the transactions to put in the next block.
    ///
    /// Without this a miner builds empty blocks, and the mempool fills up and
    /// never drains: transactions are accepted, gossiped to every peer, and
    /// then sit there for ever because nothing ever puts them in a block. No
    /// transfer can confirm, so no balance can ever change.
    ///
    /// Admission into the mempool only checks the signature and that the nonce
    /// is not already spent, because nothing else can be judged until the state
    /// a transaction will apply to is known. So each candidate is applied here
    /// for real, against an overlay of the current state, and kept only if it
    /// succeeds. One that fails is left in the mempool rather than dropped: it
    /// may well apply against a later block, as a transfer short of funds does
    /// once its sender is paid.
    ///
    /// Order is by sender and then nonce, so a sender's transactions go in in
    /// sequence, and by id to break ties. The mempool is a hash map, whose
    /// iteration order differs between nodes and between runs; block contents
    /// must not.
    pub fn select_txs(&mut self, height: u64, epoch: u64) -> Vec<Tx> {
        let mut cand: Vec<Tx> = self.mempool.values().cloned().collect();
        cand.sort_by_key(|t| (t.sender(), t.body.nonce, t.id()));

        // apply_tx reads only the height and epoch off the header, so the roots
        // can stay empty: they are computed from whatever this returns.
        let probe = BlockHeader {
            version: 1,
            prev: [0u8; 32],
            height,
            time_unix: 0,
            epoch,
            task_id: [0u8; 32],
            miner: matter_core::keys::Address([0u8; 32]),
            nonce: 0,
            nano: NanoSpec {
                task_id: [0u8; 32],
                seed: [0u8; 32],
                arch_id: 0,
                hparam_id: 0,
                data_hash: [0u8; 32],
                code_version: matter_core::types::TRAINER_CODE_VERSION,
            },
            weights_hash: [0u8; 32],
            tx_root: [0u8; 32],
            swarm_root: [0u8; 32],
            target: [0u8; 32],
        };

        let mut chosen = Vec::new();
        let mut trial = Overlay::new(&self.kv);
        let mut st = State::new(&mut trial);
        for t in cand {
            if chosen.len() >= params::MAX_TXS_PER_BLOCK {
                break;
            }
            if crate::chain::apply_tx(&mut st, &t, &probe).is_ok() {
                chosen.push(t);
            }
        }
        chosen
    }

    /// Apply a block this node mined itself.
    pub fn accept_own(&mut self, b: &Block, recomputed: &Hash32) -> Result<(), ChainErr> {
        let r = self.apply(b, recomputed);
        if r.is_ok() {
            for t in &b.txs {
                self.mempool.remove(&t.id());
            }
        }
        r
    }
}

impl<K: Kv + Send + 'static> ChainView for NodeChain<K> {
    fn genesis(&self) -> Hash32 {
        self.genesis
    }

    fn tip(&self) -> (Hash32, u64) {
        // State::new needs &mut, and ChainView::tip does not have it, so the
        // read goes straight to the store.
        let id = self.kv.get(crate::Table::Meta, b"tip").and_then(|v| v.try_into().ok()).unwrap_or(self.genesis);
        let h = self
            .kv
            .get(crate::Table::Meta, b"height")
            .and_then(|v| v.try_into().ok())
            .map(u64::from_be_bytes)
            .unwrap_or(0);
        (id, h)
    }

    fn has_block(&self, id: &Hash32) -> bool {
        self.kv.get(crate::Table::Bodies, id).is_some() || self.kv.get(crate::Table::Headers, id).is_some()
    }

    fn header_at(&self, height: u64) -> Option<BlockHeader> {
        let id = self.kv.get(crate::Table::HeightIndex, &height.to_be_bytes())?;
        let raw = self.kv.get(crate::Table::Headers, &id)?;
        BlockHeader::decode(&raw).ok()
    }

    fn block(&self, id: &Hash32) -> Option<Block> {
        Block::decode(&self.kv.get(crate::Table::Bodies, id)?).ok()
    }

    fn has_tx(&self, id: &Hash32) -> bool {
        self.mempool.contains_key(id)
    }

    fn tx(&self, id: &Hash32) -> Option<Tx> {
        self.mempool.get(id).cloned()
    }

    fn accept_block(&mut self, b: Block) -> Result<(), Reject> {
        let id = b.id();
        if self.has_block(&id) {
            return Err(Reject::Known);
        }
        let (tip, _) = self.tip();

        // Everything that can be judged without training is judged first.
        //
        // Verification costs one training, around 40 ms of solid CPU. That is
        // the designed price of checking a block, but it must only ever be paid
        // for a block that could plausibly be real: otherwise a peer sends
        // well-formed rubbish as fast as the socket allows and every node burns
        // a core on it. None of these checks need the chain state, so they are
        // nearly free, and each rules out a block that could not be valid
        // whatever retraining produced.
        //
        // The order matters. A claimed weights hash that does not meet its own
        // claimed target is self-refuting and costs one comparison to reject. A
        // seed that is not the one this block's position forces means the nano
        // was not trained for this slot at all. Only a block that passes both is
        // worth spending a training on.
        if !matter_core::block::meets_target(&b.header.weights_hash, &b.header.target) {
            return Err(Reject::Invalid("the claimed weights do not meet the claimed target".into()));
        }
        if b.header.nano.seed != matter_core::block::pot_seed(&b.header.prev, &b.header.miner, b.header.nonce, &b.header.task_id) {
            return Err(Reject::Invalid("the nano's seed is not the one this position forces".into()));
        }
        if b.header.nano.task_id != b.header.task_id {
            return Err(Reject::Invalid("the nano was trained for a different task".into()));
        }
        if b.header.nano.code_version != matter_core::types::TRAINER_CODE_VERSION {
            return Err(Reject::Invalid("trained by a version of the trainer this node cannot reproduce".into()));
        }
        if matter_core::tx_root(&b.txs) != b.header.tx_root || matter_core::swarm_root(&b.swarm) != b.header.swarm_root {
            return Err(Reject::Invalid("the block's contents do not match its roots".into()));
        }

        // The block this node was told to expect, where it was told to expect
        // it. Checked before anything is applied: if the history being offered
        // is not the one the checkpoint names, the honest thing is to refuse to
        // advance rather than quietly keep a chain the operator did not ask for.
        if let Some((want, height)) = self.assume_valid {
            if b.header.height == height && id != want {
                return Err(Reject::Invalid(
                    "a different block sits at the assumed-valid height, so this history is not the one this node trusts"
                        .into(),
                ));
            }
            // History below the checkpoint has been asserted, so it is not open
            // to being replaced by a branch this node never verified.
            if b.header.height < height && b.header.prev != tip {
                return Err(Reject::Invalid("a competing branch below the assumed-valid height".into()));
            }
        }

        // Now the expensive part: retrain the nano and see that its weights are
        // the ones the header claims. One training, however many the miner
        // needed. A block on a competing branch is checked exactly as hard as
        // one at the tip — a branch is never believed because it claims work,
        // only because the work is there.
        //
        // Unless this block is below a checkpoint the operator chose to trust,
        // in which case the header's own hash stands in. Note what is still done
        // above: the claimed weights must meet the claimed target, and the seed
        // must be the one this position forces. A skipped block is not an
        // unchecked one.
        let weights_hash = if self.assumed(&b.header) {
            b.header.weights_hash
        } else {
            let Some(data) = self.datasets.get(&b.header.nano.data_hash) else {
                // Cannot check it, so will not accept it. Not the peer's fault.
                return Err(Reject::Orphan);
            };
            let w = train(&data, &b.header.nano, b.header.nano.arch_id, b.header.nano.hparam_id)
                .map_err(|e| Reject::Invalid(format!("{e:?}")))?;
            if w.hash() != b.header.weights_hash {
                return Err(Reject::Invalid("retraining produced different weights".into()));
            }
            w.hash()
        };

        // The ordinary case: it extends what we already have.
        if b.header.prev == tip {
            // apply_block writes the header and claims the height for it.
            self.apply(&b, &weights_hash).map_err(|e| Reject::Invalid(format!("{e:?}")))?;
            for t in &b.txs {
                self.mempool.remove(&t.id());
            }
            return Ok(());
        }

        // Otherwise it belongs to a competing branch. This used to be rejected
        // outright, which meant two miners finding a block at the same moment
        // split the network permanently: each half kept its own and refused the
        // other's for ever, and the chain stopped being one chain. So the block
        // is kept, and whether it wins is decided by work.
        let parent_work = {
            let st = State::new(&mut self.kv);
            match st.work(&b.header.prev) {
                Some(w) => w,
                // Its parent is unknown, so where it sits cannot be judged yet.
                // Sync will fetch the missing run and it will be offered again.
                None => return Err(Reject::Orphan),
            }
        };
        let their_work = parent_work.saturating_add(matter_core::block::work_from_target(&b.header.target));
        let our_work = {
            let st = State::new(&mut self.kv);
            st.work(&tip).unwrap_or(0)
        };

        {
            let mut st = State::new(&mut self.kv);
            st.put_header_only(&b.header);
            st.put_body(&id, &b.encode());
            st.set_work(&id, their_work);
        }

        // Equal work keeps what we have. Switching on a tie would have the
        // network flap between two branches of the same weight, and every node
        // would pick whichever it happened to hear last.
        if their_work <= our_work {
            return Ok(());
        }
        self.reorganize(&id).map_err(|e| Reject::Invalid(format!("{e:?}")))?;
        Ok(())
    }

    fn accept_tx(&mut self, t: Tx) -> Result<(), Reject> {
        let id = t.id();
        if self.mempool.contains_key(&id) {
            return Err(Reject::Known);
        }
        if t.verify().is_err() {
            return Err(Reject::Invalid("signature".into()));
        }
        // Priced and bounded at the door as well as in a block, so spam is
        // dropped before it is stored and forwarded to every peer.
        let size = t.encode().len();
        if size > params::MAX_TX_BYTES {
            return Err(Reject::Invalid(format!("{size} bytes is larger than a transaction may be")));
        }
        let want = params::min_fee_for(size);
        if t.body.fee < want {
            return Err(Reject::Invalid(format!("fee {} does not pay for {size} bytes; {want} is the minimum", t.body.fee)));
        }
        if self.mempool.len() >= MEMPOOL_MAX {
            return Err(Reject::Invalid("the mempool is full".into()));
        }
        // One sender cannot take the whole mempool. Without this, a single
        // funded account can fill it on its own and crowd out everybody else,
        // because the nonce lookahead lets it hold several at once.
        let from = t.sender();
        let mine = self.mempool.values().filter(|x| x.sender() == from).count();
        if mine >= MEMPOOL_PER_SENDER {
            return Err(Reject::Invalid("too many pending transactions from this sender".into()));
        }
        // Admission check only: the signature must be good and the nonce must be
        // the sender's next one. Everything else is checked when the transaction
        // goes into a block, which is the only place it can be checked against
        // the state it will actually apply to.
        let sender = t.sender();
        let acc = State::new(&mut self.kv).account(&sender);
        if t.body.nonce < acc.nonce {
            return Err(Reject::Invalid("nonce already used".into()));
        }
        if t.body.nonce > acc.nonce.saturating_add(MEMPOOL_NONCE_LOOKAHEAD) {
            return Err(Reject::Invalid("nonce too far ahead".into()));
        }
        self.mempool.insert(id, t);
        Ok(())
    }

    fn dataset_raw(&mut self, hash: &Hash32) -> Option<Vec<u8>> {
        self.datasets.raw(hash)
    }

    fn dataset_store(&mut self, hash: &Hash32, bytes: &[u8]) -> bool {
        self.datasets.store(hash, bytes)
    }

    fn missing_dataset(&mut self) -> Option<Hash32> {
        self.missing_task_dataset()
    }
}
