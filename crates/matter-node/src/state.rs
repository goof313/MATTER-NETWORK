//! Typed access to the node's state, on top of [`Kv`].

use matter_core::codec::Canonical;
use matter_core::hash::Hash32;
use matter_core::keys::Address;
use matter_core::types::{BookPage, Finding, Target, Task};
use matter_core::BlockHeader;

use crate::kv::{Kv, Table};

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

    pub fn credit(&mut self, a: &Address, amount: u64) {
        let mut acc = self.account(a);
        acc.balance = acc.balance.saturating_add(amount);
        self.set_account(a, acc);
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
