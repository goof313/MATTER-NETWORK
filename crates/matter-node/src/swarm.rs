//! The swarm: what released nanos do once their block is confirmed.
//!
//! Mining trains a nano. A confirmed block releases it into the node, where it
//! joins every other released nano and goes to work on the targets. A single
//! nano is a small model with a view; thousands of them, trained from different
//! seeds on the same data, are an ensemble — and an ensemble's median is both
//! better than any one member and hard for any one member to mislead.
//!
//! Everything here is integer and deterministic, so two nodes holding the same
//! released nanos and the same candidates produce the same ranking, down to the
//! order of ties. That is what makes the swarm's output something the chain
//! could one day commit to rather than merely something each node believes.

use std::collections::HashMap;
use std::sync::Arc;

use matter_core::hash::Hash32;
use matter_core::types::NanoSpec;
use matter_train::{train, Dataset, Weights};

/// A compound to be judged: an id and its fingerprint bits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub id: u32,
    /// Indices of the set bits, ascending — the same sparse form a nano trains on.
    pub bits: Vec<u32>,
}

impl Candidate {
    /// Read candidates from `id,bits_hex` lines. Deliberately the same hex form
    /// as a dataset, minus the columns a candidate cannot have: nobody knows the
    /// answer yet, which is the whole point.
    pub fn from_csv(text: &str, n_bits: u32) -> Result<Vec<Candidate>, String> {
        let mut out = Vec::new();
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header = lines.next().ok_or("the file is empty")?;
        if !header.to_lowercase().contains("bits_hex") {
            return Err("the first line must name the columns, including bits_hex".into());
        }
        for (n, line) in lines.enumerate() {
            let f: Vec<&str> = line.split(',').map(|x| x.trim()).collect();
            if f.len() < 2 {
                return Err(format!("line {} has fewer than two columns", n + 2));
            }
            let id: u32 = f[0].parse().map_err(|_| format!("line {} has a bad id", n + 2))?;
            let mut bits = Vec::new();
            let bytes = f[1].as_bytes();
            if !bytes.len().is_multiple_of(2) {
                return Err(format!("line {} has an odd number of hex digits", n + 2));
            }
            for (byte_i, pair) in bytes.chunks(2).enumerate() {
                let txt = std::str::from_utf8(pair).map_err(|_| format!("line {} is not text", n + 2))?;
                let b = u8::from_str_radix(txt, 16).map_err(|_| format!("line {} has a bad hex pair", n + 2))?;
                for k in 0..8u32 {
                    if b & (0x80 >> k) != 0 {
                        let idx = byte_i as u32 * 8 + k;
                        if idx >= n_bits {
                            return Err(format!("line {} sets a bit past {n_bits}", n + 2));
                        }
                        bits.push(idx);
                    }
                }
            }
            out.push(Candidate { id, bits });
        }
        Ok(out)
    }
}

/// What the swarm concluded about one candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Assessment {
    pub candidate: u32,
    /// The ensemble's prediction: the median of its members, in Q16.
    pub score: i32,
    /// How far apart the members are — the gap between the quarter and
    /// three-quarter points. Small means they agree; large means the swarm is
    /// split and the number should not be leaned on.
    pub spread: i32,
    /// How many nanos had a view.
    pub voters: u32,
}

impl Assessment {
    /// Ranked by score, then by the tighter spread, then by id. A total order
    /// with no ties, so two nodes produce the same list in the same order.
    fn rank_key(&self) -> (std::cmp::Reverse<i32>, i32, u32) {
        (std::cmp::Reverse(self.score), self.spread, self.candidate)
    }
}

/// The released nanos, and the trained weights for the ones in use.
///
/// A nano is its 104-byte spec; the 33 KB of weights are reproduced from it in
/// about 38 ms. Keeping every nano's weights would cost more memory than any
/// node has, so a bounded number are held and the rest are retrained when
/// wanted. The cache is what makes the swarm practical, not what makes it
/// correct: evicting everything changes nothing but the time taken.
pub struct Swarm {
    cache: HashMap<Hash32, Arc<Weights>>,
    /// Insertion order, for evicting the least recently added.
    order: Vec<Hash32>,
    capacity: usize,
    trainings: u64,
    hits: u64,
}

impl Swarm {
    /// `capacity` is how many nanos' weights to keep. At roughly 33 KB each,
    /// 10,000 is about 330 MB.
    pub fn new(capacity: usize) -> Swarm {
        Swarm { cache: HashMap::new(), order: Vec::new(), capacity: capacity.max(1), trainings: 0, hits: 0 }
    }

    pub fn held(&self) -> usize {
        self.cache.len()
    }

    /// Nanos retrained, and times the cache spared us.
    pub fn stats(&self) -> (u64, u64) {
        (self.trainings, self.hits)
    }

    /// The weights for one nano, retraining it if they are not held.
    pub fn weights(&mut self, spec: &NanoSpec, data: &Dataset) -> Option<Arc<Weights>> {
        let id = matter_core::codec::Canonical::id(spec);
        if let Some(w) = self.cache.get(&id) {
            self.hits += 1;
            return Some(w.clone());
        }
        let w = Arc::new(train(data, spec, spec.arch_id, spec.hparam_id).ok()?);
        self.trainings += 1;
        if self.cache.len() >= self.capacity {
            if let Some(old) = self.order.first().copied() {
                self.order.remove(0);
                self.cache.remove(&old);
            }
        }
        self.cache.insert(id, w.clone());
        self.order.push(id);
        Some(w)
    }

    /// Put the whole swarm to work on a set of candidates.
    ///
    /// Each nano predicts every candidate; the candidate's verdict is the median
    /// of those predictions. Nanos that cannot be reproduced are skipped rather
    /// than counted as zero, because a missing opinion is not an opinion of zero.
    pub fn judge(&mut self, nanos: &[NanoSpec], data: &Dataset, candidates: &[Candidate]) -> Vec<Assessment> {
        if candidates.is_empty() {
            return Vec::new();
        }
        // One column of predictions per candidate, gathered nano by nano so the
        // order never depends on timing.
        let mut columns: Vec<Vec<i32>> = vec![Vec::with_capacity(nanos.len()); candidates.len()];
        for spec in nanos {
            let Some(w) = self.weights(spec, data) else { continue };
            for (c, col) in candidates.iter().zip(columns.iter_mut()) {
                col.push(w.predict(&c.bits));
            }
        }
        let mut out: Vec<Assessment> = candidates
            .iter()
            .zip(columns.iter_mut())
            .map(|(c, col)| {
                col.sort_unstable();
                Assessment { candidate: c.id, score: median(col), spread: iqr(col), voters: col.len() as u32 }
            })
            .collect();
        out.sort_by_key(|v| v.rank_key());
        out
    }
}

/// The middle value of a sorted slice. With an even count, the lower of the two
/// middles rather than their mean: averaging would invent a value no nano held,
/// and in integers it would also depend on rounding.
fn median(sorted: &[i32]) -> i32 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[(sorted.len() - 1) / 2]
}

/// The gap between the quarter and three-quarter points of a sorted slice.
fn iqr(sorted: &[i32]) -> i32 {
    if sorted.len() < 4 {
        return 0;
    }
    let q1 = sorted[sorted.len() / 4];
    let q3 = sorted[sorted.len() * 3 / 4];
    q3.saturating_sub(q1)
}

/// Candidates generated from a target's id, for a node with no candidate file.
///
/// A target with nothing to judge gives the swarm nothing to do, and a network
/// whose swarm is idle proves nothing. These stand in until real candidate sets
/// are published, and because they come from the target id every node generates
/// the same ones.
pub fn placeholder_candidates(target_id: &Hash32, count: usize, n_bits: u32) -> Vec<Candidate> {
    let mut stream = matter_train::prng::Stream::new("MATTER/CANDIDATES", target_id);
    (0..count)
        .map(|i| {
            let set = 8 + stream.below(24) as usize;
            let mut bits: Vec<u32> = (0..set).map(|_| stream.below(n_bits)).collect();
            bits.sort_unstable();
            bits.dedup();
            Candidate { id: i as u32, bits }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use matter_core::hash::tagged;

    fn data() -> Dataset {
        matter_train::synth::dataset(tagged("SWARM/TEST", &[b"v1"]), 300, 0)
    }

    fn specs(n: usize, data: &Dataset) -> Vec<NanoSpec> {
        (0..n)
            .map(|i| NanoSpec {
                task_id: [1u8; 32],
                seed: tagged("SWARM/NANO", &[&[i as u8]]),
                arch_id: matter_train::ARCH_FP1024_H16,
                hparam_id: matter_train::HP_CONSENSUS,
                data_hash: data.hash(),
                code_version: matter_core::types::TRAINER_CODE_VERSION,
            })
            .collect()
    }

    #[test]
    fn two_nodes_reach_the_same_verdicts_in_the_same_order() {
        let d = data();
        let nanos = specs(5, &d);
        let cands = placeholder_candidates(&[7u8; 32], 20, matter_train::synth::BITS);

        let a = Swarm::new(100).judge(&nanos, &d, &cands);
        // A second node with a cache too small to hold anything must agree: the
        // cache is a speed-up, never part of the answer.
        let b = Swarm::new(1).judge(&nanos, &d, &cands);
        assert_eq!(a, b, "the ranking does not depend on what is cached");
        assert_eq!(a.len(), cands.len());
        assert!(a.windows(2).all(|w| w[0].rank_key() <= w[1].rank_key()), "ranked best first");
        assert!(a.iter().all(|v| v.voters == 5), "every nano had a view on every candidate");
    }

    #[test]
    fn the_median_shrugs_off_a_few_liars() {
        // Half the swarm could be nonsense and the middle still holds. This is
        // why the ensemble is aggregated by median and not by mean.
        let honest = vec![100, 101, 102, 103, 104];
        let mut poisoned = honest.clone();
        poisoned.extend([i32::MAX, i32::MAX, i32::MIN, i32::MIN]);
        poisoned.sort_unstable();
        assert_eq!(median(&poisoned), 102, "four extreme votes out of nine do not move the median");

        let mut mean_shifted = honest.clone();
        mean_shifted.push(1_000_000);
        let mean: i64 = mean_shifted.iter().map(|&x| x as i64).sum::<i64>() / mean_shifted.len() as i64;
        assert!(mean > 100_000, "whereas one liar drags the mean to {mean}");
    }

    #[test]
    fn a_cache_that_evicts_still_answers_and_says_what_it_cost() {
        let d = data();
        let nanos = specs(4, &d);
        let cands = placeholder_candidates(&[2u8; 32], 5, matter_train::synth::BITS);

        let mut small = Swarm::new(2);
        small.judge(&nanos, &d, &cands);
        let (trained, _) = small.stats();
        assert_eq!(trained, 4);
        assert!(small.held() <= 2, "it holds no more than it was told to");

        let mut big = Swarm::new(100);
        big.judge(&nanos, &d, &cands);
        big.judge(&nanos, &d, &cands);
        let (trained, hits) = big.stats();
        assert_eq!(trained, 4, "the second pass retrained nothing");
        assert_eq!(hits, 4, "it came from the cache instead");
    }

    #[test]
    fn candidates_read_back_from_their_file_form() {
        let cands = placeholder_candidates(&[9u8; 32], 3, matter_train::synth::BITS);
        let bytes = matter_train::synth::BITS.div_ceil(8) as usize;
        let mut csv = String::from("id,bits_hex\n");
        for c in &cands {
            let mut buf = vec![0u8; bytes];
            for &b in &c.bits {
                buf[(b / 8) as usize] |= 0x80 >> (b % 8);
            }
            csv.push_str(&format!("{},{}\n", c.id, buf.iter().map(|b| format!("{b:02x}")).collect::<String>()));
        }
        let back = Candidate::from_csv(&csv, matter_train::synth::BITS).expect("reads");
        assert_eq!(back, cands);

        // And a malformed file says what is wrong with it, by line.
        let bad = Candidate::from_csv("id,bits_hex\n1,xyz\n", matter_train::synth::BITS).unwrap_err();
        assert!(bad.contains("line 2"), "the error names the line: {bad}");
    }
}
