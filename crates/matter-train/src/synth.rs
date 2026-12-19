//! A synthetic assay table, for tests and for proving a GPU kernel matches this
//! reference without needing a real dataset on hand.
//!
//! It stands in for a real table while the mechanism is being proven. The
//! protocol properties — determinism, re-run, contamination detection, scoring —
//! do not depend on the data being real. The *science* does, which is why
//! [`crate::Dataset::from_csv`] exists.

use crate::prng::Stream;
use crate::{Dataset, Row, ONE};

pub const BITS: u32 = 1024;
const SET_BITS: usize = 50;

/// A sparse structure-activity relationship: some fingerprint bits raise or
/// lower the value, and some pairs of bits matter together. Rows published later
/// explore slightly different chemistry, so a back-dated split is harder than a
/// random one — as it is in reality.
pub fn dataset(seed: [u8; 32], n_rows: usize, cutoff: u64) -> Dataset {
    let mut rng = Stream::new("MATTER/SYNTH", &seed);
    let truth: Vec<(u32, i32)> = (0..40).map(|_| (rng.below(BITS), rng.centered(ONE / 2))).collect();
    let pairs: Vec<(u32, u32, i32)> =
        (0..20).map(|_| (rng.below(BITS), rng.below(BITS), rng.centered(ONE / 3))).collect();

    let mut rows = Vec::with_capacity(n_rows);
    for k in 0..n_rows {
        let late = k * 100 / n_rows >= 70;
        let lo = if late { BITS / 4 } else { 0 };
        let span = if late { BITS - BITS / 4 } else { BITS };

        let mut bits: Vec<u32> = (0..SET_BITS).map(|_| lo + rng.below(span)).collect();
        bits.sort_unstable();
        bits.dedup();

        let mut v: i64 = 0;
        for (b, w) in &truth {
            if bits.binary_search(b).is_ok() {
                v += *w as i64;
            }
        }
        for (a, b, w) in &pairs {
            if bits.binary_search(a).is_ok() && bits.binary_search(b).is_ok() {
                v += *w as i64;
            }
        }
        v += rng.centered(ONE / 8) as i64; // measurement noise
        let published_unix = cutoff - 86_400 * 365 + (k as u64 * 86_400 * 500 / n_rows as u64);
        rows.push(Row { bits, value: v.clamp(i32::MIN as i64, i32::MAX as i64) as i32, published_unix });
    }
    Dataset { n_bits: BITS, rows }
}

/// The dataset a nano trains on when no task is open.
///
/// A block has to train on something, and between epochs there is no task to
/// train on. Rather than stall the chain, miners train on this one: it is
/// generated from fixed parameters, so every node produces it identically and
/// can verify such a block with no file to fetch. It earns no task reward —
/// only the block's own emission — so there is no reason to prefer it to real
/// work.
pub const IDLE_SEED: [u8; 32] = *b"MATTER/IDLE/v1\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
pub const IDLE_ROWS: usize = 1024;

pub fn idle() -> Dataset {
    // Cutoff 0 means nothing is held back: there is nothing to score here.
    dataset(IDLE_SEED, IDLE_ROWS, 0)
}
