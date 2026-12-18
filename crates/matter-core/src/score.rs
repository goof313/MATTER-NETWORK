//! Scoring, in integers only.
//!
//! Every node must reach the identical ranking from the identical data, so no
//! floating point appears anywhere in this module: a float's last bit can differ
//! between machines, and consensus cannot tolerate that.

use crate::hash::Hash32;

/// Scores are fixed-point with this scale: 1_000_000 means +1.0.
pub const SCORE_SCALE: i64 = 1_000_000;

/// Averaged competition ranks, doubled so halves stay integral.
/// Smallest value gets rank 1; ties share the average of their ranks.
pub fn ranks_doubled(v: &[i32]) -> Vec<i64> {
    let n = v.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| v[a].cmp(&v[b]).then(a.cmp(&b)));
    let mut out = vec![0i64; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let doubled = (i as i64 + 1) + (j as i64 + 1);
        for k in idx.iter().take(j + 1).skip(i) {
            out[*k] = doubled;
        }
        i = j + 1;
    }
    out
}

/// Spearman rank correlation, scaled by `SCORE_SCALE`, from the d² formula with
/// averaged ranks. Under ties this is the usual approximation — which is fine
/// here, because consensus needs a *defined* rule, not a statistical ideal.
/// Returns `None` for mismatched or degenerate input.
pub fn spearman_scaled(pred: &[i32], truth: &[i32]) -> Option<i64> {
    if pred.len() != truth.len() || pred.len() < 2 {
        return None;
    }
    let n = pred.len() as i128;
    let (ra, rb) = (ranks_doubled(pred), ranks_doubled(truth));
    let mut sum_d2: i128 = 0;
    for i in 0..pred.len() {
        let d = (ra[i] - rb[i]) as i128;
        sum_d2 += d * d;
    }
    // rho = 1 - (3 * Σd²_doubled) / (2 n (n² - 1))
    let num = 3i128 * SCORE_SCALE as i128 * sum_d2;
    let den = 2i128 * n * (n * n - 1);
    Some(SCORE_SCALE - (num / den) as i64)
}

/// Indices of the `k` largest values, ties broken by lowest index.
fn top_k(v: &[i32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].cmp(&v[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// How many of the true top-k the prediction also put in its top-k.
pub fn topk_enrichment(pred: &[i32], truth: &[i32], k: usize) -> u32 {
    if pred.len() != truth.len() || k == 0 {
        return 0;
    }
    let k = k.min(pred.len());
    let t = top_k(truth, k);
    top_k(pred, k).iter().filter(|i| t.contains(i)).count() as u32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scored {
    pub finding_id: Hash32,
    pub primary: i64,
    pub secondary: u32,
}

/// Total order: primary descending, then secondary descending, then id ascending.
/// The id tiebreak makes the ranking identical on every node.
pub fn rank_findings(mut s: Vec<Scored>) -> Vec<Scored> {
    s.sort_by(|a, b| {
        b.primary.cmp(&a.primary).then(b.secondary.cmp(&a.secondary)).then(a.finding_id.cmp(&b.finding_id))
    });
    s
}

/// Reward split for the top ten, in basis points.
pub const PAYOUT_BPS: [u64; 10] = [4000, 2000, 1200, 800, 500, 500, 400, 300, 200, 100];

/// Payouts for a ranked list. Anything below `baseline` is paid nothing, and the
/// unpaid remainder is returned as the rollover to the next epoch.
pub fn payouts(pool: u64, ranked: &[Scored], baseline: i64) -> (Vec<u64>, u64) {
    let mut out = vec![0u64; ranked.len()];
    let mut paid = 0u64;
    for (i, s) in ranked.iter().enumerate().take(PAYOUT_BPS.len()) {
        if s.primary < baseline {
            break;
        }
        let amt = (pool as u128 * PAYOUT_BPS[i] as u128 / 10_000u128) as u64;
        out[i] = amt;
        paid += amt;
    }
    (out, pool - paid)
}
