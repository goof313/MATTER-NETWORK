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

use crate::chain::{apply_block, ChainErr};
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
}

impl<K: Kv> NodeChain<K> {
    pub fn new(mut kv: K, datasets: Datasets) -> Option<Self> {
        let genesis = State::new(&mut kv).header_at(0)?.id();
        Some(NodeChain { kv, genesis, datasets, mempool: HashMap::new() })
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
    fn apply(&mut self, b: &Block, recomputed: &Hash32) -> Result<(), ChainErr> {
        // The overlay borrows the store, so the writes are taken out of it
        // before the store is mutated: that is what ends the borrow, and it is
        // also what makes the block all-or-nothing.
        let (result, writes) = {
            let mut ov = Overlay::new(&self.kv);
            let mut st = State::new(&mut ov);
            let r = apply_block(&mut st, b, recomputed, now());
            if r.is_ok() {
                st.put_body(&b.id(), &b.encode());
                (r, Some(ov.into_writes()))
            } else {
                (r, None)
            }
        };
        if let Some(w) = writes {
            apply_writes(&mut self.kv, w);
        }
        result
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
        if b.header.prev != tip {
            return Err(Reject::Orphan);
        }
        // The verification: retrain the nano and see that its weights are the
        // ones the header claims. One training, however many the miner needed.
        let Some(data) = self.datasets.get(&b.header.nano.data_hash) else {
            // Cannot check it, so will not accept it. Not the peer's fault.
            return Err(Reject::Orphan);
        };
        let w = train(&data, &b.header.nano, b.header.nano.arch_id, b.header.nano.hparam_id)
            .map_err(|e| Reject::Invalid(format!("{e:?}")))?;
        self.apply(&b, &w.hash()).map_err(|e| Reject::Invalid(format!("{e:?}")))?;
        for t in &b.txs {
            self.mempool.remove(&t.id());
        }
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
}
