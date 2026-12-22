//! Which validation split predicts real generalisation?
//!
//! A random slice of the training rows measures how well the model does on
//! compounds much like the ones it saw. The real task is different: score
//! chemistry published later. If those two disagree, stopping on a random split
//! optimises the wrong thing, and the stopping rule has to be back-dated too.

use matter_core::hash::tagged;
use matter_core::score::{spearman_scaled, SCORE_SCALE};
use matter_core::types::*;
use matter_train::prng::Stream;
use matter_train::synth::BITS;
use matter_train::*;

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
    let (tr, sc) = all.back_dated_split(cutoff);
    let truth: Vec<i32> = sc.rows.iter().map(|r| r.value).collect();
    let arch_ = arch(ARCH_FP1024_H16).unwrap();
    let n = tr.rows.len();

    // (a) random quarter
    let mut st = Stream::new("MATTER/VALSPLIT", &[7u8; 32]);
    let mut perm: Vec<u32> = (0..n as u32).collect();
    st.shuffle(&mut perm);
    let n_val = n / 4;
    let rnd_val: Vec<u32> = perm[..n_val].to_vec();
    let rnd_fit: Vec<u32> = perm[n_val..].to_vec();

    // (b) the latest quarter by publication date — a cutoff inside the cutoff
    let mut by_date: Vec<u32> = (0..n as u32).collect();
    by_date.sort_by_key(|&i| tr.rows[i as usize].published_unix);
    let tmp_val: Vec<u32> = by_date[n - n_val..].to_vec();
    let tmp_fit: Vec<u32> = by_date[..n - n_val].to_vec();

    let sub = |idx: &[u32]| Dataset {
        n_bits: BITS,
        rows: idx.iter().map(|&i| tr.rows[i as usize].clone()).collect(),
    };
    let (rf, tf) = (sub(&rnd_fit), sub(&tmp_fit));

    println!("{n} train rows, {} holdout rows, {n_val} held for validation\n", sc.rows.len());
    println!("{:>7}  {:>12}  {:>12}  {:>12}", "steps", "random-val", "dated-val", "HOLDOUT rho");
    println!("{:>7}  {:>12}  {:>12}  {:>12}", "", "(rank, high=good)", "(rank, high=good)", "(high=good)");

    let mut best_rnd = (f64::MIN, 0u32);
    let mut best_tmp = (f64::MIN, 0u32);
    let mut best_rho = (f64::MIN, 0u32);

    for steps in [250u32, 500, 1_000, 1_500, 2_000, 3_000, 4_000, 8_000, 16_000, 24_000] {
        let mk = |dh| NanoSpec {
            task_id: tagged("MATTER/EVAL", &[b"vs"]),
            seed: tagged("MATTER/SWARM", &[&0u32.to_be_bytes()]),
            arch_id: ARCH_FP1024_H16,
            hparam_id: HP_DEFAULT,
            data_hash: dh,
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        };
        let hp = HParams { steps, ..hparams(HP_DEFAULT).unwrap() };

        let wr = train_explicit(&rf, &mk(rf.hash()), arch_, hp).expect("t");
        let er = rho_on(&wr, &tr, &rnd_val);

        let wt = train_explicit(&tf, &mk(tf.hash()), arch_, hp).expect("t");
        let et = rho_on(&wt, &tr, &tmp_val);

        // holdout measured from a model trained on everything, as a miner would
        let wf = train_explicit(&tr, &mk(tr.hash()), arch_, hp).expect("t");
        let rho = spearman_scaled(&predict_all(&wf, &sc), &truth).unwrap_or(0) as f64 / SCORE_SCALE as f64;

        if er > best_rnd.0 { best_rnd = (er, steps); }
        if et > best_tmp.0 { best_tmp = (et, steps); }
        if rho > best_rho.0 { best_rho = (rho, steps); }

        println!("{steps:>7}  {er:>+12.3}  {et:>+12.3}  {rho:>+12.3}");
    }
    println!("\nbest random-val at {} steps", best_rnd.1);
    println!("best dated-val  at {} steps", best_tmp.1);
    println!("best HOLDOUT    at {} steps  <- the one a stopping rule must find", best_rho.1);
}
