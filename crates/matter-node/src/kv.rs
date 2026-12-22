//! The storage interface the state machine is written against.
//!
//! Consensus code never touches a database directly: it reads and writes
//! through [`Kv`], so the same rules run over an in-memory map in tests and over
//! redb on a real node, and a storage bug can never be mistaken for a consensus
//! bug.

use std::collections::BTreeMap;

/// One table of the node's state. Kept explicit so a key can never be written
/// into the wrong namespace.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Table {
    /// Chain tip, height, and the task authority.
    Meta = 0,
    /// Address → balance and nonce.
    Accounts = 1,
    /// Block hash → header.
    Headers = 2,
    /// Height → block hash.
    HeightIndex = 3,
    /// Target id → target.
    Targets = 4,
    /// Epoch → task.
    Tasks = 5,
    /// Nano claim key → finding.
    Nanos = 6,
    /// Epoch ‖ finding id → claim key, so an epoch's submissions can be walked.
    NanosByEpoch = 7,
    /// Epoch → MATTER accumulated for that epoch's pool.
    Pools = 8,
    /// Epoch → revealed scored values.
    Reveals = 9,
    /// Finding id → what it was paid, which is also the stake to challenge it.
    Payouts = 10,
    /// Finding id → open challenge.
    Challenges = 11,
    /// Page id → book page.
    Book = 12,
    /// Finding id → claim key, so a challenge can find what it is about.
    FindingIndex = 13,
    /// Full block bodies, so this node can serve blocks to peers.
    Bodies = 14,
    /// Block id → the values every key it changed held beforehand.
    ///
    /// This is what makes a reorganisation possible. Applying a block is a set
    /// of writes; undoing one means putting back what those keys held before,
    /// so the previous values are recorded at the moment they are overwritten.
    /// Replaying the whole chain from genesis would also work and need no
    /// storage, but a node would stall for minutes on a one-block fork.
    Undo = 15,
    /// Block id → cumulative work from genesis, as a big-endian u128.
    ///
    /// Height cannot decide between branches: two chains of the same length can
    /// represent very different amounts of training, and a miner can always
    /// make a long chain of easy blocks. Work can only be accumulated by doing
    /// it.
    Work = 16,
    /// Address ‖ height ‖ sequence → one line of that account's history.
    History = 17,
}

pub const TABLES: [Table; 18] = [
    Table::Meta,
    Table::Accounts,
    Table::Headers,
    Table::HeightIndex,
    Table::Targets,
    Table::Tasks,
    Table::Nanos,
    Table::NanosByEpoch,
    Table::Pools,
    Table::Reveals,
    Table::Payouts,
    Table::Challenges,
    Table::Book,
    Table::FindingIndex,
    Table::Bodies,
    Table::Undo,
    Table::Work,
    Table::History,
];

impl Table {
    pub fn name(self) -> &'static str {
        match self {
            Table::Meta => "meta",
            Table::Accounts => "accounts",
            Table::Headers => "headers",
            Table::HeightIndex => "height_index",
            Table::Targets => "targets",
            Table::Tasks => "tasks",
            Table::Nanos => "nanos",
            Table::NanosByEpoch => "nanos_by_epoch",
            Table::Pools => "pools",
            Table::Reveals => "reveals",
            Table::Payouts => "payouts",
            Table::Challenges => "challenges",
            Table::Book => "book",
            Table::FindingIndex => "finding_index",
            Table::Bodies => "bodies",
            Table::Undo => "undo",
            Table::Work => "work",
            Table::History => "history",
        }
    }
}

pub trait Kv {
    fn get(&self, t: Table, key: &[u8]) -> Option<Vec<u8>>;
    fn put(&mut self, t: Table, key: &[u8], val: &[u8]);
    fn del(&mut self, t: Table, key: &[u8]);
    /// Keys in a table beginning with `prefix`, in ascending byte order — the
    /// order matters, because scoring walks an epoch's submissions and every
    /// node must walk them identically.
    fn scan(&self, t: Table, prefix: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)>;
}

/// In-memory store, for tests and for a node that has not yet written to disk.
#[derive(Default, Debug, Clone)]
pub struct MemKv {
    map: BTreeMap<(u8, Vec<u8>), Vec<u8>>,
}

impl Kv for MemKv {
    fn get(&self, t: Table, key: &[u8]) -> Option<Vec<u8>> {
        self.map.get(&(t as u8, key.to_vec())).cloned()
    }
    fn put(&mut self, t: Table, key: &[u8], val: &[u8]) {
        self.map.insert((t as u8, key.to_vec()), val.to_vec());
    }
    fn del(&mut self, t: Table, key: &[u8]) {
        self.map.remove(&(t as u8, key.to_vec()));
    }
    fn scan(&self, t: Table, prefix: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
        self.map
            .range((t as u8, prefix.to_vec())..)
            .take_while(|((tt, k), _)| *tt == t as u8 && k.starts_with(prefix))
            .map(|((_, k), v)| (k.clone(), v.clone()))
            .collect()
    }
}

/// A write buffer over another store.
///
/// A block is validated and applied in one pass, and it can be rejected halfway
/// through — after some transactions have already moved money. Applying it to an
/// overlay and committing only on success makes that all-or-nothing, so a
/// rejected block can never leave the chain in a half-applied state.
pub struct Overlay<'a, K: Kv> {
    base: &'a K,
    /// `None` marks a deletion, which must shadow the base rather than fall
    /// through to it.
    writes: BTreeMap<(u8, Vec<u8>), Option<Vec<u8>>>,
}

impl<'a, K: Kv> Overlay<'a, K> {
    pub fn new(base: &'a K) -> Self {
        Overlay { base, writes: BTreeMap::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.writes.is_empty()
    }

    /// Everything this overlay changed, in table and key order.
    pub fn into_writes(self) -> Vec<(Table, Vec<u8>, Option<Vec<u8>>)> {
        self.writes
            .into_iter()
            .filter_map(|((t, k), v)| TABLES.iter().find(|x| **x as u8 == t).map(|x| (*x, k, v)))
            .collect()
    }
}

impl<K: Kv> Kv for Overlay<'_, K> {
    fn get(&self, t: Table, key: &[u8]) -> Option<Vec<u8>> {
        match self.writes.get(&(t as u8, key.to_vec())) {
            Some(v) => v.clone(),
            None => self.base.get(t, key),
        }
    }
    fn put(&mut self, t: Table, key: &[u8], val: &[u8]) {
        self.writes.insert((t as u8, key.to_vec()), Some(val.to_vec()));
    }
    fn del(&mut self, t: Table, key: &[u8]) {
        self.writes.insert((t as u8, key.to_vec()), None);
    }
    fn scan(&self, t: Table, prefix: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
        let mut out: BTreeMap<Vec<u8>, Vec<u8>> = self.base.scan(t, prefix).into_iter().collect();
        for ((tt, k), v) in self.writes.range((t as u8, prefix.to_vec())..) {
            if *tt != t as u8 || !k.starts_with(prefix) {
                break;
            }
            match v {
                Some(val) => {
                    out.insert(k.clone(), val.clone());
                }
                None => {
                    out.remove(k);
                }
            }
        }
        out.into_iter().collect()
    }
}

/// Apply an overlay's writes to a store. Takes the writes rather than the
/// overlay so the overlay's borrow of the base has already ended.
pub fn apply_writes<K: Kv>(base: &mut K, writes: Vec<(Table, Vec<u8>, Option<Vec<u8>>)>) {
    for (t, k, v) in writes {
        match v {
            Some(val) => base.put(t, &k, &val),
            None => base.del(t, &k),
        }
    }
}
