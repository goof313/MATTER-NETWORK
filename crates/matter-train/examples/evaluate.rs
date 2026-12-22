//! Honest evaluation of a back-dated split.
//!
//! A single spearman number proves nothing on its own, so this runs the
//! controls that can show the result is an artefact:
//!
//!   median ensemble   what the chain actually consumes, not the best nano
//!   best-of-N         the cherry-picked number, for comparison
//!   shuffled labels   train on permuted values; real signal must collapse here
//!   bit-count         predict from heavy-atom proxy alone; many QSAR "wins"
//!                     are only recapitulating molecular size
//!
//! usage: evaluate <csv> <cutoff_unix> [nanos]

use matter_core::hash::{hex, tagged, Hash32};
use matter_core::score::{spearman_scaled, SCORE_SCALE};
use matter_core::types::*;
use matter_train::synth::BITS;
use matter_train::*;

static HP: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(HP_DEFAULT);
fn hp_id() -> u16 {
    HP.load(std::sync::atomic::Ordering::Relaxed)
}

fn nano_for(task_id: Hash32, s: [u8; 32], data_hash: Hash32) -> NanoSpec {
    NanoSpec { task_id, seed: s, arch_id: ARCH_FP1024_H16, hparam_id: hp_id(), data_hash, code_version: matter_core::types::TRAINER_CODE_VERSION }
}

fn pct(rho: i64) -> f64 {
    rho as f64 / SCORE_SCALE as f64
}

/// Per-row median across every nano's prediction — the swarm's own aggregator.
fn median_of(preds: &[Vec<i32>], i: usize) -> i32 {
    let mut col: Vec<i32> = preds.iter().map(|p| p[i]).collect();
    col.sort_unstable();
    col[(col.len() - 1) / 2]
}

/// Spearman on the data the nano was trained on. High here with low on the
/// holdout is overfitting; low in both means the model never fit at all. The
/// two diagnoses need opposite fixes, so this is the number to look at first.
fn train_fit(train_set: &Dataset, n: u32, tag: &str) -> i64 {
    let truth: Vec<i32> = train_set.rows.iter().map(|r| r.value).collect();
    let mut preds = Vec::new();
    for k in 0..n {
        let spec = nano_for(
            tagged("MATTER/EVAL", &[tag.as_bytes()]),
            tagged("MATTER/SWARM", &[&k.to_be_bytes()]),
            train_set.hash(),
        );
        let w = train(train_set, &spec, ARCH_FP1024_H16, hp_id()).expect("train");
        preds.push(predict_all(&w, train_set));
    }
    let ens: Vec<i32> = (0..train_set.rows.len()).map(|i| median_of(&preds, i)).collect();
    spearman_scaled(&ens, &truth).unwrap_or(0)
}

fn swarm(train_set: &Dataset, scored: &Dataset, truth: &[i32], n: u32, tag: &str) -> (i64, i64, Vec<i64>) {
    let mut preds = Vec::new();
    let mut each = Vec::new();
    for k in 0..n {
        let spec = nano_for(
            tagged("MATTER/EVAL", &[tag.as_bytes()]),
            tagged("MATTER/SWARM", &[&k.to_be_bytes()]),
            train_set.hash(),
        );
        let w = train(train_set, &spec, ARCH_FP1024_H16, hp_id()).expect("train");
        let p = predict_all(&w, scored);
        each.push(spearman_scaled(&p, truth).unwrap_or(0));
        preds.push(p);
    }
    let ens: Vec<i32> = (0..scored.rows.len()).map(|i| median_of(&preds, i)).collect();
    let ensemble = spearman_scaled(&ens, truth).unwrap_or(0);
    let best = *each.iter().max().unwrap_or(&0);
    (ensemble, best, each)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        return eprintln!("usage: evaluate <csv> <cutoff_unix> [nanos]");
    }
    let n: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);
    if let Some(id) = a.get(4).and_then(|s| s.parse::<u16>().ok()) {
        HP.store(id, std::sync::atomic::Ordering::Relaxed);
    }
    let text = std::fs::read_to_string(&a[1]).expect("read csv");
    let all = Dataset::from_csv(&text, BITS).expect("parse csv");
    let cutoff: u64 = a[2].parse().expect("cutoff");
    let (tr, sc) = all.back_dated_split(cutoff);
    let truth: Vec<i32> = sc.rows.iter().map(|r| r.value).collect();

    println!("{} rows: {} train (pre-cutoff), {} scored (post-cutoff)", all.rows.len(), tr.rows.len(), sc.rows.len());
    println!("dataset hash {}\n", hex(&all.hash()));

    // --- the real run -----------------------------------------------------
    let (ens, best, each) = swarm(&tr, &sc, &truth, n, "real");
    let mean = each.iter().sum::<i64>() / each.len() as i64;
    println!("REAL DATA, {n} nanos, hparam_id {}", hp_id());
    println!("  single nano    mean {:+.3}   best {:+.3}   worst {:+.3}",
             pct(mean), pct(best), pct(*each.iter().min().unwrap()));
    println!("  median ensemble     {:+.3}   <- what the chain consumes", pct(ens));

    let fit = train_fit(&tr, n, "real");
    println!("  fit on training data {:+.3}   <- is it even learning?", pct(fit));

    // --- control 1: shuffled labels ---------------------------------------
    // Same structures, same split, values permuted within the training set.
    // Any pipeline bug that leaks the answer survives this; real signal does not.
    let mut shuffled = tr.clone();
    let mut state = 0x243f_6a88_85a3_08d3u64;
    for i in (1..shuffled.rows.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state % (i as u64 + 1)) as usize;
        let (vi, vj) = (shuffled.rows[i].value, shuffled.rows[j].value);
        shuffled.rows[i].value = vj;
        shuffled.rows[j].value = vi;
    }
    let (sens, sbest, _) = swarm(&shuffled, &sc, &truth, n, "shuffled");
    println!("\nCONTROL: labels shuffled in training");
    println!("  median ensemble     {:+.3}   best {:+.3}", pct(sens), pct(sbest));
    println!("  (must sit near zero, or the split leaks)");

    // --- control 2: molecular size ----------------------------------------
    // Set bits in a Morgan fingerprint track heavy-atom count closely. If this
    // scores as well as the swarm, the swarm learned size and nothing else.
    let size: Vec<i32> = sc.rows.iter().map(|r| r.bits.len() as i32).collect();
    let srho = spearman_scaled(&size, &truth).unwrap_or(0);
    println!("\nCONTROL: fingerprint bit-count alone (molecular size proxy)");
    println!("  spearman            {:+.3}", pct(srho));

    println!("\nVERDICT");
    let margin = pct(ens) - pct(sens).abs().max(pct(srho).abs());
    if pct(ens) < 0.05 {
        println!("  no usable signal: the ensemble is at chance.");
    } else if margin < 0.05 {
        println!("  NOT established: the ensemble does not clear its own controls.");
    } else {
        println!("  signal present: ensemble {:+.3} vs best control {:+.3}", pct(ens), pct(sens).abs().max(pct(srho).abs()));
        println!("  margin {:+.3}", margin);
    }
}
