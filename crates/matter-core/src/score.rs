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

/// Integer square root, by Newton's method. Exact, and identical everywhere:
/// no floating point goes anywhere near a consensus value.
fn isqrt(n: i128) -> i128 {
    if n <= 0 {
        return 0;
    }
    let mut x = n;
    let mut y = (x + 1) / 2;
    while y < x {
        x = y;
        y = (x + n / x) / 2;
    }
    x
}

/// Spearman rank correlation, scaled by `SCORE_SCALE`, as Pearson correlation
/// over averaged ranks.
///
/// Returns `None` when no correlation is defined, which includes the case where
/// one side is entirely tied.
///
/// This used to be computed from the d² shortcut, `1 - 6Σd²/(n(n²-1))`. That
/// form is only valid when neither side has ties, and its failure here was not
/// academic. Given a constant prediction every predicted rank is the mean rank,
/// and the arithmetic collapses to exactly half of `SCORE_SCALE`: a nano that
/// emitted one number for every compound scored 0.500, while a swarm genuinely
/// ranking real held-out compounds scored about 0.243. Findings are paid in
/// score order, so predicting a constant was not merely allowed, it was twice as
/// profitable as doing the work — and it costs a miner nothing to produce. A
/// long enough training run reaches that state on its own.
///
/// Pearson over ranks is exact under ties, and a constant prediction now has no
/// rank variance at all, so it scores `None` and earns nothing.
pub fn spearman_scaled(pred: &[i32], truth: &[i32]) -> Option<i64> {
    if pred.len() != truth.len() || pred.len() < 2 {
        return None;
    }
    let n = pred.len() as i128;
    let (ra, rb) = (ranks_doubled(pred), ranks_doubled(truth));

    // Deviations are kept as `n * rank - Σrank` so the means stay exact in
    // integers. The factor of n appears in the numerator and in both sums under
    // the square root, so it cancels and the ratio is unchanged.
    let (sum_a, sum_b) = (ra.iter().map(|&x| x as i128).sum::<i128>(), rb.iter().map(|&x| x as i128).sum::<i128>());
    let (mut num, mut sa, mut sb) = (0i128, 0i128, 0i128);
    for i in 0..pred.len() {
        let da = n * ra[i] as i128 - sum_a;
        let db = n * rb[i] as i128 - sum_b;
        num += da * db;
        sa += da * da;
        sb += db * db;
    }

    // Either side flat means there is nothing to correlate against.
    let (qa, qb) = (isqrt(sa), isqrt(sb));
    if qa == 0 || qb == 0 {
        return None;
    }
    // The roots are taken separately: sa * sb would overflow 128 bits at the
    // row counts a real task reaches.
    let scaled = SCORE_SCALE as i128 * num / (qa * qb);
    Some(scaled.clamp(-(SCORE_SCALE as i128), SCORE_SCALE as i128) as i64)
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
