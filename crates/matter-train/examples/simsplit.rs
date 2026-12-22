//! Does a similarity-separated validation slice predict real generalisation?
//!
//! Pre-cutoff rows cannot be split at random: medicinal chemistry arrives in
//! series of near-identical analogues, so a random slice always contains close
//! relatives of the fit set and reports memorisation as success. A back-dated
//! slice inside the training data fares little better.
//!
//! This tries the split a node could actually compute: choose validation rows,
//! then drop from the fit set every row too similar to any of them, measuring
//! similarity by Tanimoto over the fingerprint bits that are already in hand.
//! No chemistry library, integer arithmetic, same answer on every node.

use matter_core::hash::tagged;
use matter_core::score::{spearman_scaled, SCORE_SCALE};
use matter_core::types::*;
use matter_train::prng::Stream;
use matter_train::synth::BITS;
use matter_train::*;

/// Tanimoto as a percentage, integer only: 100*|A&B| / |A|B||.
fn tanimoto_pct(a: &[u32], b: &[u32]) -> u32 {
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0u32);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => { inter += 1; i += 1; j += 1; }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    let union = a.len() as u32 + b.len() as u32 - inter;
    (inter * 100).checked_div(union).unwrap_or(0)
}

fn rho_on(w: &Weights, d: &Dataset, idx: &[u32]) -> f64 {
    let mut pred = Vec::new();
    let mut truth = Vec::new();
    for &i in idx {
        let r = &d.rows[i as usize];
        pred.push(w.predict(&r.bits));
        truth.push(r.value);
    }
    spearman_scaled(&pred, &truth).unwrap_or(0) as f64 / SCORE_SCALE as f64
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).expect("csv");
    let all = Dataset::from_csv(&text, BITS).expect("parse");
    let cutoff: u64 = a[2].parse().unwrap();
    let thresh: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(40);
    let (tr, sc) = all.back_dated_split(cutoff);
    let truth: Vec<i32> = sc.rows.iter().map(|r| r.value).collect();
    let arch_ = arch(ARCH_FP1024_H16).unwrap();
    let n = tr.rows.len();

    let mut st = Stream::new("MATTER/VALSPLIT", &[7u8; 32]);
    let mut perm: Vec<u32> = (0..n as u32).collect();
    st.shuffle(&mut perm);
    let val: Vec<u32> = perm[..n / 4].to_vec();

    // Fit set: everything else that is not a close analogue of a validation row.
    let mut fit: Vec<u32> = Vec::new();
    for &i in &perm[n / 4..] {
        let bi = &tr.rows[i as usize].bits;
        let close = val.iter().any(|&v| tanimoto_pct(bi, &tr.rows[v as usize].bits) >= thresh);
        if !close {
            fit.push(i);
        }
    }
    println!("{n} train rows -> {} validation, {} fit after dropping analogues at Tanimoto >= {}%",
             val.len(), fit.len(), thresh);
    println!("  ({} rows dropped as too similar to the validation slice)\n", n - val.len() - fit.len());

    let sub = |idx: &[u32]| Dataset { n_bits: BITS, rows: idx.iter().map(|&i| tr.rows[i as usize].clone()).collect() };
    let fd = sub(&fit);

    println!("{:>7}  {:>14}  {:>14}", "steps", "sim-split val", "HOLDOUT rho");
    let mut best_v = (f64::MIN, 0u32);
    let mut best_h = (f64::MIN, 0u32);
    for steps in [250u32, 500, 1_000, 1_500, 2_000, 4_000, 8_000, 16_000, 24_000] {
        let mk = |dh| NanoSpec {
            task_id: tagged("MATTER/EVAL", &[b"ss"]),
            seed: tagged("MATTER/SWARM", &[&0u32.to_be_bytes()]),
            arch_id: ARCH_FP1024_H16,
            hparam_id: HP_DEFAULT,
            data_hash: dh,
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        };
        let hp = HParams { steps, ..hparams(HP_DEFAULT).unwrap() };
        let wv = train_explicit(&fd, &mk(fd.hash()), arch_, hp).expect("t");
        let v = rho_on(&wv, &tr, &val);
        let wf = train_explicit(&tr, &mk(tr.hash()), arch_, hp).expect("t");
        let h = spearman_scaled(&predict_all(&wf, &sc), &truth).unwrap_or(0) as f64 / SCORE_SCALE as f64;
        if v > best_v.0 { best_v = (v, steps); }
        if h > best_h.0 { best_h = (h, steps); }
        println!("{steps:>7}  {v:>+14.3}  {h:>+14.3}");
    }
    println!("\nbest sim-split val at {} steps", best_v.1);
    println!("best HOLDOUT       at {} steps", best_h.1);
    println!("{}", if best_v.1 <= 2_000 && best_h.1 <= 2_000 {
        "  -> the split tracks the holdout: usable as a stopping rule"
    } else {
        "  -> still disagrees: this split does not predict generalisation either"
    });
}
