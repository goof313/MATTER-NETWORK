//! Typed access to the node's state, on top of [`Kv`].

use matter_core::codec::Canonical;
use matter_core::hash::Hash32;
use matter_core::keys::Address;
use matter_core::params;
use matter_core::types::{BookPage, Finding, Target, Task};
use matter_core::BlockHeader;

use crate::kv::{Kv, Table, TABLES};

/// One entry of an undo record: the table and key that changed, and what it held
/// before. `None` means it did not exist, and is restored by deleting it again.
pub type UndoEntry = (Table, Vec<u8>, Option<Vec<u8>>);

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Account {
    pub balance: u64,
    /// The next nonce this account may use. Prevents replay.
    pub nonce: u64,
}

fn be(v: u64) -> [u8; 8] {
    v.to_be_bytes()
}

/// An epoch's submission key: epoch, then finding id, so `scan` walks an
/// epoch's nanos in a fixed order on every node.
fn epoch_key(epoch: u64, finding_id: &Hash32) -> Vec<u8> {
    let mut k = be(epoch).to_vec();
    k.extend_from_slice(finding_id);
    k
}

pub struct State<'a, K: Kv> {
    pub kv: &'a mut K,
}

impl<K: Kv> State<'_, K> {
    pub fn new(kv: &mut K) -> State<'_, K> {
        State { kv }
    }

    // ---------------- meta

    pub fn tip(&self) -> Option<(Hash32, u64)> {
        let h = self.kv.get(Table::Meta, b"tip")?;
        let n = self.kv.get(Table::Meta, b"height")?;
        Some((h.try_into().ok()?, u64::from_be_bytes(n.try_into().ok()?)))
    }

    pub fn set_tip(&mut self, hash: &Hash32, height: u64) {
        self.kv.put(Table::Meta, b"tip", hash);
        self.kv.put(Table::Meta, b"height", &be(height));
    }

    pub fn height(&self) -> u64 {
        self.tip().map(|(_, h)| h).unwrap_or(0)
    }

    /// The only account allowed to post tasks. Set at genesis; governance later.
    pub fn authority(&self) -> Option<Address> {
        self.kv.get(Table::Meta, b"authority").and_then(|v| v.try_into().ok()).map(Address)
    }

    pub fn set_authority(&mut self, a: &Address) {
        self.kv.put(Table::Meta, b"authority", &a.0);
    }

    /// The account a standing proposal names as the next authority, if any. It
    /// has no power until it accepts: until then this is a name on the chain and
    /// nothing more.
    pub fn authority_next(&self) -> Option<Address> {
        self.kv.get(Table::Meta, b"authority_next").and_then(|v| v.try_into().ok()).map(Address)
    }

    pub fn set_authority_next(&mut self, a: &Address) {
        self.kv.put(Table::Meta, b"authority_next", &a.0);
    }

    pub fn clear_authority_next(&mut self) {
        self.kv.del(Table::Meta, b"authority_next");
    }

    // ---------------- accounts

    pub fn account(&self, a: &Address) -> Account {
        match self.kv.get(Table::Accounts, &a.0) {
            Some(v) if v.len() == 16 => Account {
                balance: u64::from_be_bytes(v[..8].try_into().unwrap()),
                nonce: u64::from_be_bytes(v[8..].try_into().unwrap()),
            },
            _ => Account::default(),
        }
    }

    pub fn set_account(&mut self, a: &Address, acc: Account) {
        let mut v = acc.balance.to_be_bytes().to_vec();
        v.extend_from_slice(&acc.nonce.to_be_bytes());
        self.kv.put(Table::Accounts, &a.0, &v);
    }

    /// Add to an account, and say why.
    ///
    /// Every increase in every balance goes through here — block rewards, task
    /// payouts, transfers in, settled challenges — so recording history here
    /// means no source of money can be left out of it. The reason is an
    /// argument rather than something inferred, which makes it a compile error
    /// to add a new way of paying an account and forget to account for it.
    pub fn credit(&mut self, a: &Address, amount: u64, at: u64, why: Reason) {
        let mut acc = self.account(a);
        acc.balance = acc.balance.saturating_add(amount);
        self.set_account(a, acc);
        self.note(a, at, why, amount);
    }

    /// Record one line of an account's history.
    ///
    /// Keyed by address, then height, then a sequence number, so a scan by
    /// address reads back in the order things happened and two movements in one
    /// block cannot overwrite each other.
    pub fn note(&mut self, a: &Address, at: u64, why: Reason, amount: u64) {
        let seq = self.kv.get(Table::Meta, b"history_seq").and_then(|v| v.try_into().ok()).map(u64::from_be_bytes).unwrap_or(0);
        self.kv.put(Table::Meta, b"history_seq", &be(seq + 1));
        let mut key = a.0.to_vec();
        key.extend_from_slice(&be(at));
        key.extend_from_slice(&be(seq));
        let mut v = vec![why.tag()];
        v.extend_from_slice(&be(amount));
        v.extend_from_slice(&why.other().0);
        self.kv.put(Table::History, &key, &v);
    }

    /// An account's history, oldest first. `limit` caps how much is returned.
    pub fn history(&self, a: &Address, limit: usize) -> Vec<Movement> {
        self.kv
            .scan(Table::History, &a.0)
            .into_iter()
            .filter_map(|(k, v)| {
                if k.len() != 48 || v.len() != 41 {
                    return None;
                }
                Some(Movement {
                    height: u64::from_be_bytes(k[32..40].try_into().ok()?),
                    kind: v[0],
                    amount: u64::from_be_bytes(v[1..9].try_into().ok()?),
                    other: Address(v[9..41].try_into().ok()?),
                })
            })
            .take(limit)
            .collect()
    }

    // ---------------- blocks

    pub fn put_header(&mut self, h: &BlockHeader) {
        let id = h.id();
        self.kv.put(Table::Headers, &id, &h.encode());
        self.kv.put(Table::HeightIndex, &be(h.height), &id);
    }

    /// Keep a block's body so this node can serve it to peers.
    pub fn put_body(&mut self, id: &Hash32, encoded: &[u8]) {
        self.kv.put(Table::Bodies, id, encoded);
    }

    pub fn body(&self, id: &Hash32) -> Option<Vec<u8>> {
        self.kv.get(Table::Bodies, id)
    }

    /// Store a header without claiming a height for it.
    ///
    /// `put_header` also writes the height index, which names the canonical
    /// block at each height. A block on a competing branch must be kept — it may
    /// turn out to be the heavier chain — but it must not be indexed as though
    /// it were canonical, or reads by height would return a block that is not on
    /// the chain.
    pub fn put_header_only(&mut self, h: &BlockHeader) {
        self.kv.put(Table::Headers, &h.id(), &h.encode());
    }

    pub fn header_by_id(&self, id: &Hash32) -> Option<BlockHeader> {
        BlockHeader::decode(&self.kv.get(Table::Headers, id)?).ok()
    }

    /// Point a height at a block, when a reorganisation makes it canonical.
    pub fn set_height_index(&mut self, height: u64, id: &Hash32) {
        self.kv.put(Table::HeightIndex, &be(height), id);
    }

    pub fn clear_height_index(&mut self, height: u64) {
        self.kv.del(Table::HeightIndex, &be(height));
    }

    // ---------------- work

    /// Cumulative work from genesis up to and including this block.
    pub fn work(&self, id: &Hash32) -> Option<u128> {
        let v = self.kv.get(Table::Work, id)?;
        Some(u128::from_be_bytes(v.try_into().ok()?))
    }

    pub fn set_work(&mut self, id: &Hash32, w: u128) {
        self.kv.put(Table::Work, id, &w.to_be_bytes());
    }

    // ---------------- undo

    /// Record what every key a block changed held beforehand.
    pub fn put_undo(&mut self, id: &Hash32, before: &[UndoEntry]) {
        self.kv.put(Table::Undo, id, &encode_undo(before));
    }

    pub fn undo(&self, id: &Hash32) -> Option<Vec<UndoEntry>> {
        decode_undo(&self.kv.get(Table::Undo, id)?)
    }

    pub fn drop_undo(&mut self, id: &Hash32) {
        self.kv.del(Table::Undo, id);
    }

    pub fn header_at(&self, height: u64) -> Option<BlockHeader> {
        let id = self.kv.get(Table::HeightIndex, &be(height))?;
        let raw = self.kv.get(Table::Headers, &id)?;
        BlockHeader::decode(&raw).ok()
    }

    // ---------------- targets, tasks

    pub fn target(&self, id: &Hash32) -> Option<Target> {
        self.kv.get(Table::Targets, id).and_then(|v| Target::decode(&v).ok())
    }

    pub fn put_target(&mut self, t: &Target) {
        self.kv.put(Table::Targets, &t.id(), &t.encode());
    }

    pub fn task(&self, epoch: u64) -> Option<Task> {
        self.kv.get(Table::Tasks, &be(epoch)).and_then(|v| Task::decode(&v).ok())
    }

    pub fn put_task(&mut self, t: &Task) {
        self.kv.put(Table::Tasks, &be(t.epoch), &t.encode());
    }

    // ---------------- nanos

    pub fn nano_claimed(&self, claim_key: &Hash32) -> bool {
        self.kv.get(Table::Nanos, claim_key).is_some()
    }

    pub fn finding(&self, claim_key: &Hash32) -> Option<Finding> {
        self.kv.get(Table::Nanos, claim_key).and_then(|v| Finding::decode(&v).ok())
    }

    pub fn put_nano(&mut self, epoch: u64, f: &Finding) {
        let key = f.claim_key();
        self.kv.put(Table::Nanos, &key, &f.encode());
        self.kv.put(Table::NanosByEpoch, &epoch_key(epoch, &f.id()), &key);
        self.kv.put(Table::FindingIndex, &f.id(), &key);
    }

    /// Look a finding up by its id, which is how a challenge names one.
    pub fn finding_by_id(&self, finding_id: &Hash32) -> Option<Finding> {
        let claim = self.kv.get(Table::FindingIndex, finding_id)?;
        self.finding(&claim.try_into().ok()?)
    }

    /// An epoch's submissions, in finding-id order — identical on every node.
    pub fn epoch_nanos(&self, epoch: u64) -> Vec<Finding> {
        self.kv
            .scan(Table::NanosByEpoch, &be(epoch))
            .into_iter()
            .filter_map(|(_, claim)| claim.try_into().ok().and_then(|c: Hash32| self.finding(&c)))
            .collect()
    }

    // ---------------- pools, reveals, payouts

    pub fn pool(&self, epoch: u64) -> u64 {
        self.kv.get(Table::Pools, &be(epoch)).and_then(|v| v.try_into().ok()).map(u64::from_be_bytes).unwrap_or(0)
    }

    pub fn add_pool(&mut self, epoch: u64, amount: u64) {
        let v = self.pool(epoch).saturating_add(amount);
        self.kv.put(Table::Pools, &be(epoch), &be(v));
    }

    pub fn set_pool(&mut self, epoch: u64, amount: u64) {
        self.kv.put(Table::Pools, &be(epoch), &be(amount));
    }

    pub fn reveal(&self, epoch: u64) -> Option<Vec<i32>> {
        let v = self.kv.get(Table::Reveals, &be(epoch))?;
        if !v.len().is_multiple_of(4) {
            return None;
        }
        let (words, _) = v.as_chunks::<4>();
        Some(words.iter().map(|w| i32::from_be_bytes(*w)).collect())
    }

    pub fn put_reveal(&mut self, epoch: u64, values: &[i32]) {
        let mut b = Vec::with_capacity(values.len() * 4);
        for v in values {
            b.extend_from_slice(&v.to_be_bytes());
        }
        self.kv.put(Table::Reveals, &be(epoch), &b);
    }

    pub fn payout(&self, finding_id: &Hash32) -> u64 {
        self.kv.get(Table::Payouts, finding_id).and_then(|v| v.try_into().ok()).map(u64::from_be_bytes).unwrap_or(0)
    }

    pub fn set_payout(&mut self, finding_id: &Hash32, amount: u64) {
        self.kv.put(Table::Payouts, finding_id, &be(amount));
    }

    // ---------------- challenges

    pub fn challenge(&self, finding_id: &Hash32) -> Option<(Address, u64, u64)> {
        let v = self.kv.get(Table::Challenges, finding_id)?;
        if v.len() != 48 {
            return None;
        }
        Some((
            Address(v[..32].try_into().unwrap()),
            u64::from_be_bytes(v[32..40].try_into().unwrap()),
            u64::from_be_bytes(v[40..].try_into().unwrap()),
        ))
    }

    pub fn put_challenge(&mut self, finding_id: &Hash32, challenger: &Address, stake: u64, height: u64) {
        let mut v = challenger.0.to_vec();
        v.extend_from_slice(&be(stake));
        v.extend_from_slice(&be(height));
        self.kv.put(Table::Challenges, finding_id, &v);
    }

    /// Challenges whose settlement delay has elapsed by `height`, in finding-id
    /// order so that every node settles the same ones in the same sequence.
    ///
    /// Read from the state before a block is applied, so a challenge posted in
    /// that same block is not settled by it.
    pub fn challenges_due(&self, height: u64) -> Vec<Hash32> {
        let mut out: Vec<Hash32> = self
            .kv
            .scan(Table::Challenges, b"")
            .into_iter()
            .filter(|(_, v)| {
                v.len() == 48
                    && u64::from_be_bytes(v[40..48].try_into().unwrap()).saturating_add(params::SETTLE_BLOCKS) <= height
            })
            .filter_map(|(k, _)| k.try_into().ok())
            .collect();
        out.sort_unstable();
        out
    }

    pub fn clear_challenge(&mut self, finding_id: &Hash32) {
        self.kv.del(Table::Challenges, finding_id);
    }

    // ---------------- the book

    /// Pages are keyed by the finding they record: a finding has at most one
    /// page, and a challenge names a finding, so this is the key that lookups
    /// and strikes both need.
    pub fn put_page(&mut self, p: &BookPage) {
        self.kv.put(Table::Book, &p.finding_id, &p.encode());
    }

    /// The most recently accepted pages, newest first. The book is small
    /// compared with the chain — one page per accepted finding — so this reads
    /// it whole and takes the top; when it stops being small this wants an
    /// index by block height.
    pub fn recent_pages(&self, limit: usize) -> Vec<BookPage> {
        let mut all: Vec<BookPage> =
            self.kv.scan(Table::Book, b"").into_iter().filter_map(|(_, v)| BookPage::decode(&v).ok()).collect();
        all.sort_by_key(|p| std::cmp::Reverse((p.accepted_block, p.score, p.finding_id)));
        all.truncate(limit);
        all
    }

    pub fn page(&self, finding_id: &Hash32) -> Option<BookPage> {
        self.kv.get(Table::Book, finding_id).and_then(|v| BookPage::decode(&v).ok())
    }

    pub fn strike_page(&mut self, finding_id: &Hash32) {
        self.kv.del(Table::Book, finding_id);
    }

    pub fn book_len(&self) -> usize {
        self.kv.scan(Table::Book, b"").len()
    }
}


/// Undo entries, length-prefixed. Nothing clever: this is read only by the node
/// that wrote it, never sent to a peer, and never hashed into consensus.
fn encode_undo(entries: &[UndoEntry]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for (t, k, v) in entries {
        out.push(*t as u8);
        out.extend_from_slice(&(k.len() as u32).to_be_bytes());
        out.extend_from_slice(k);
        match v {
            // A key that did not exist before is restored by deleting it, which
            // is not the same as restoring it empty.
            None => out.push(0),
            Some(val) => {
                out.push(1);
                out.extend_from_slice(&(val.len() as u32).to_be_bytes());
                out.extend_from_slice(val);
            }
        }
    }
    out
}

fn decode_undo(raw: &[u8]) -> Option<Vec<UndoEntry>> {
    let mut p = 0usize;
    let take = |p: &mut usize, n: usize| -> Option<&[u8]> {
        if *p + n > raw.len() {
            return None;
        }
        let s = &raw[*p..*p + n];
        *p += n;
        Some(s)
    };
    let n = u32::from_be_bytes(take(&mut p, 4)?.try_into().ok()?) as usize;
    let mut out = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        let tag = take(&mut p, 1)?[0];
        let t = TABLES.iter().copied().find(|t| *t as u8 == tag)?;
        let kl = u32::from_be_bytes(take(&mut p, 4)?.try_into().ok()?) as usize;
        let k = take(&mut p, kl)?.to_vec();
        let v = match take(&mut p, 1)?[0] {
            0 => None,
            _ => {
                let vl = u32::from_be_bytes(take(&mut p, 4)?.try_into().ok()?) as usize;
                Some(take(&mut p, vl)?.to_vec())
            }
        };
        out.push((t, k, v));
    }
    Some(out)
}


/// Why an account's balance moved. Carried into `credit` so that history is
/// recorded from what the chain knows at the time, not guessed afterwards.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reason {
    /// Found a block: the miner's share plus that block's fees.
    BlockReward,
    /// Paid from a task's reward pool for a ranked finding.
    TaskPayout,
    /// Received a transfer from another account.
    TransferIn(Address),
    /// Sent a transfer, including the fee paid to send it.
    TransferOut(Address),
    /// The fee and any stake a transaction cost, where nothing else covers it.
    Spent,
    /// A challenge settled in this account's favour.
    ChallengeWon,
    /// A challenge settled against it, or a payout clawed back.
    ChallengeLost,
    /// The genesis faucet, which is zero outside a test chain.
    Genesis,
}

impl Reason {
    pub fn tag(&self) -> u8 {
        match self {
            Reason::BlockReward => 1,
            Reason::TaskPayout => 2,
            Reason::TransferIn(_) => 3,
            Reason::TransferOut(_) => 4,
            Reason::Spent => 5,
            Reason::ChallengeWon => 6,
            Reason::ChallengeLost => 7,
            Reason::Genesis => 8,
        }
    }

    /// The other side of the movement, where there is one.
    pub fn other(&self) -> Address {
        match self {
            Reason::TransferIn(a) | Reason::TransferOut(a) => *a,
            _ => Address([0u8; 32]),
        }
    }

    pub fn name(tag: u8) -> &'static str {
        match tag {
            1 => "block reward",
            2 => "task payout",
            3 => "received",
            4 => "sent",
            5 => "spent",
            6 => "challenge won",
            7 => "challenge lost",
            8 => "genesis",
            _ => "unknown",
        }
    }
}

/// One line of an account's history.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Movement {
    pub height: u64,
    pub kind: u8,
    pub amount: u64,
    pub other: Address,
}
