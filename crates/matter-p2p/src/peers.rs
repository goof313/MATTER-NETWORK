//! The address book: who we know, how they have behaved, and who to try next.
//!
//! Reputation is a score that starts at zero and falls when a peer sends
//! something invalid. Below the ban threshold the peer is dropped and not dialled
//! again for a while. Honest mistakes — a block that arrives out of order, a
//! duplicate — cost nothing, because punishing those would split the network
//! every time two miners found a block at once.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// A peer at or below this score is banned.
pub const BAN_SCORE: i32 = -100;
/// How long a ban lasts.
pub const BAN_SECONDS: u64 = 3600;
/// How many peers we try to keep outbound connections to.
pub const TARGET_OUTBOUND: usize = 8;
/// Hard cap on inbound connections, so a node cannot be swamped.
pub const MAX_INBOUND: usize = 64;
/// Addresses remembered at most; the oldest are forgotten first.
pub const MAX_KNOWN: usize = 4_096;

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerInfo {
    pub addr: SocketAddr,
    /// When we last had a working connection, or 0 if never.
    pub last_ok: u64,
    /// Failed dials since the last success.
    pub failures: u32,
    pub score: i32,
    pub banned_until: u64,
}

impl PeerInfo {
    fn new(addr: SocketAddr) -> Self {
        PeerInfo { addr, last_ok: 0, failures: 0, score: 0, banned_until: 0 }
    }

    pub fn is_banned(&self, t: u64) -> bool {
        self.banned_until > t
    }
}

/// Kept separate from PeerInfo's persisted fields: attempt times are per-run.
#[derive(Debug, Default, Clone)]
struct Attempt {
    last_attempt: u64,
}

#[derive(Debug, Default)]
pub struct AddrBook {
    known: HashMap<SocketAddr, PeerInfo>,
    attempts: HashMap<SocketAddr, Attempt>,
}

impl AddrBook {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.known.len()
    }

    pub fn is_empty(&self) -> bool {
        self.known.is_empty()
    }

    pub fn get(&self, a: &SocketAddr) -> Option<&PeerInfo> {
        self.known.get(a)
    }

    /// Learn an address. Loopback and unspecified addresses are kept only when
    /// `allow_local` is set, so a node does not gossip useless addresses to the
    /// wider network — but tests and LAN setups need them.
    pub fn add(&mut self, a: SocketAddr, allow_local: bool) -> bool {
        if a.port() == 0 {
            return false;
        }
        if !allow_local && (a.ip().is_loopback() || a.ip().is_unspecified()) {
            return false;
        }
        if self.known.contains_key(&a) {
            return false;
        }
        if self.known.len() >= MAX_KNOWN {
            self.forget_oldest();
        }
        self.known.insert(a, PeerInfo::new(a));
        true
    }

    fn forget_oldest(&mut self) {
        if let Some(&victim) =
            self.known.values().filter(|p| !p.is_banned(now())).min_by_key(|p| (p.last_ok, -p.score)).map(|p| &p.addr)
        {
            self.known.remove(&victim);
            self.attempts.remove(&victim);
        }
    }

    pub fn mark_ok(&mut self, a: &SocketAddr) {
        if let Some(p) = self.known.get_mut(a) {
            p.last_ok = now();
            p.failures = 0;
        }
    }

    pub fn mark_failed(&mut self, a: &SocketAddr) {
        if let Some(p) = self.known.get_mut(a) {
            p.failures = p.failures.saturating_add(1);
        }
        self.attempts.entry(*a).or_default().last_attempt = now();
    }

    pub fn mark_attempt(&mut self, a: &SocketAddr) {
        self.attempts.entry(*a).or_default().last_attempt = now();
    }

    /// Dock a peer's reputation; returns true if that banned it.
    pub fn penalise(&mut self, a: &SocketAddr, points: i32) -> bool {
        let p = self.known.entry(*a).or_insert_with(|| PeerInfo::new(*a));
        p.score -= points.abs();
        if p.score <= BAN_SCORE {
            p.banned_until = now() + BAN_SECONDS;
            p.score = 0;
            return true;
        }
        false
    }

    pub fn ban(&mut self, a: &SocketAddr) {
        let p = self.known.entry(*a).or_insert_with(|| PeerInfo::new(*a));
        p.banned_until = now() + BAN_SECONDS;
    }

    /// Addresses worth dialling now, best first: ones that have worked before,
    /// then ones never tried, skipping banned peers and those still backing off.
    pub fn candidates(&self, exclude: &[SocketAddr]) -> Vec<SocketAddr> {
        let t = now();
        let mut v: Vec<&PeerInfo> = self
            .known
            .values()
            .filter(|p| !p.is_banned(t))
            .filter(|p| !exclude.contains(&p.addr))
            .filter(|p| {
                let last = self.attempts.get(&p.addr).map(|x| x.last_attempt).unwrap_or(0);
                if p.failures == 0 {
                    return true;
                }
                let backoff = 30u64.saturating_mul(1 << p.failures.min(7)).min(3600);
                t >= last.saturating_add(backoff)
            })
            .collect();
        // Known-good first, then least-recently-failed.
        v.sort_by_key(|p| (p.last_ok == 0, p.failures, std::cmp::Reverse(p.last_ok)));
        v.into_iter().map(|p| p.addr).collect()
    }

    /// Addresses to hand a peer that asked. Only ones we have actually reached,
    /// so we do not spread junk.
    pub fn shareable(&self, limit: usize) -> Vec<SocketAddr> {
        let t = now();
        let mut v: Vec<&PeerInfo> = self.known.values().filter(|p| p.last_ok > 0 && !p.is_banned(t)).collect();
        v.sort_by_key(|p| std::cmp::Reverse(p.last_ok));
        v.into_iter().take(limit).map(|p| p.addr).collect()
    }

    /// Persist as plain text, one peer per line, so it can be read and edited.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut s = String::from("# addr last_ok failures score banned_until\n");
        for p in self.known.values() {
            if p.last_ok == 0 && p.score == 0 && p.banned_until == 0 {
                continue;
            }
            s.push_str(&format!("{} {} {} {} {}\n", p.addr, p.last_ok, p.failures, p.score, p.banned_until));
        }
        std::fs::write(path, s)
    }

    pub fn load(path: &Path) -> Self {
        let mut b = AddrBook::new();
        let Ok(text) = std::fs::read_to_string(path) else { return b };
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split_whitespace().collect();
            let Ok(addr) = f[0].parse::<SocketAddr>() else { continue };
            let mut p = PeerInfo::new(addr);
            p.last_ok = f.get(1).and_then(|x| x.parse().ok()).unwrap_or(0);
            p.failures = f.get(2).and_then(|x| x.parse().ok()).unwrap_or(0);
            p.score = f.get(3).and_then(|x| x.parse().ok()).unwrap_or(0);
            p.banned_until = f.get(4).and_then(|x| x.parse().ok()).unwrap_or(0);
            b.known.insert(addr, p);
        }
        b
    }
}

/// How long a connection may sit silent before we ping it, and then drop it.
pub const PING_AFTER: Duration = Duration::from_secs(60);
pub const DROP_AFTER: Duration = Duration::from_secs(150);
