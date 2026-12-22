//! How does holdout accuracy move with training length?
//!
//! If the model is overfitting, holdout accuracy rises, peaks and then falls
//! while training accuracy keeps climbing. The peak is where an early stop
//! belongs.

use matter_core::hash::tagged;
use matter_core::score::{spearman_scaled, SCORE_SCALE};
use matter_core::types::*;
use matter_train::synth::BITS;
use matter_train::*;

fn median_of(preds: &[Vec<i32>], i: usize) -> i32 {
    let mut col: Vec<i32> = preds.iter().map(|p| p[i]).collect();
    col.sort_unstable();
    col[(col.len() - 1) / 2]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).expect("csv");
    let all = Dataset::from_csv(&text, BITS).expect("parse");
    let cutoff: u64 = a[2].parse().unwrap();
    let (tr, sc) = all.back_dated_split(cutoff);
    let truth: Vec<i32> = sc.rows.iter().map(|r| r.value).collect();
    let tr_truth: Vec<i32> = tr.rows.iter().map(|r| r.value).collect();
    let arch_ = arch(ARCH_FP1024_H16).unwrap();
    let n_nanos = 8u32;

    println!("{} train rows, {} holdout rows", tr.rows.len(), sc.rows.len());
    println!("{:>8}  {:>10}  {:>10}  {:>8}", "steps", "train", "holdout", "gap");

    for steps in [250u32, 500, 1_000, 2_000, 4_000, 8_000, 16_000, 24_000, 48_000] {
        let hp = HParams { steps, ..hparams(HP_DEFAULT).unwrap() };
        let mut ph = Vec::new();
        let mut pt = Vec::new();
        for k in 0..n_nanos {
            let spec = NanoSpec {
                task_id: tagged("MATTER/EVAL", &[b"sweep"]),
                seed: tagged("MATTER/SWARM", &[&k.to_be_bytes()]),
                arch_id: ARCH_FP1024_H16,
                hparam_id: HP_DEFAULT,
                data_hash: tr.hash(),
                code_version: matter_core::types::TRAINER_CODE_VERSION,
            };
            let w = train_explicit(&tr, &spec, arch_, hp).expect("train");
            ph.push(predict_all(&w, &sc));
            pt.push(predict_all(&w, &tr));
        }
        let eh: Vec<i32> = (0..sc.rows.len()).map(|i| median_of(&ph, i)).collect();
        let et: Vec<i32> = (0..tr.rows.len()).map(|i| median_of(&pt, i)).collect();
        let h = spearman_scaled(&eh, &truth).unwrap_or(0) as f64 / SCORE_SCALE as f64;
        let t = spearman_scaled(&et, &tr_truth).unwrap_or(0) as f64 / SCORE_SCALE as f64;
        println!("{steps:>8}  {t:>+10.3}  {h:>+10.3}  {:>+8.3}", t - h);
    }
}
