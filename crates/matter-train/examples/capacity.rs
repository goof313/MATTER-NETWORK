//! Does the architecture have too many parameters for the data?
//!
//! 1024 inputs by 16 hidden units is 16,384 weights. After analogue series are
//! collapsed, a single-target assay table holds a few hundred independent
//! compounds. This sweeps hidden width against training length to find what the
//! data can actually support.

use matter_core::hash::tagged;
use matter_core::score::{spearman_scaled, SCORE_SCALE};
use matter_core::types::*;
use matter_train::synth::BITS;
use matter_train::*;

fn median_of(p: &[Vec<i32>], i: usize) -> i32 {
    let mut c: Vec<i32> = p.iter().map(|x| x[i]).collect();
    c.sort_unstable();
    c[(c.len() - 1) / 2]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).expect("csv");
    let all = Dataset::from_csv(&text, BITS).expect("parse");
    let cutoff: u64 = a[2].parse().unwrap();
    let (tr, sc) = all.back_dated_split(cutoff);
    let truth: Vec<i32> = sc.rows.iter().map(|r| r.value).collect();

    // the free baseline every model has to beat
    let size: Vec<i32> = sc.rows.iter().map(|r| r.bits.len() as i32).collect();
    let base = spearman_scaled(&size, &truth).unwrap_or(0) as f64 / SCORE_SCALE as f64;
    println!("{} train / {} holdout rows", tr.rows.len(), sc.rows.len());
    println!("baseline to beat (fingerprint bit count): {base:+.3}\n");

    let steps_list = [250u32, 500, 1_000, 2_000, 4_000];
    print!("{:>8} {:>9}", "hidden", "params");
    for s in steps_list { print!("{:>9}", s); }
    println!("{:>9}", "best");

    let mut overall = (f64::MIN, 0u32, 0u32);
    for hidden in [1u32, 2, 4, 8, 16, 32] {
        let a_ = Arch { n_in: BITS, n_hidden: hidden };
        if shared_bytes(a_) > 48 << 10 { continue; }
        print!("{:>8} {:>9}", hidden, BITS * hidden);
        let mut best = f64::MIN;
        for steps in steps_list {
            let hp = HParams { steps, ..hparams(HP_DEFAULT).unwrap() };
            let mut preds = Vec::new();
            for k in 0..8u32 {
                let spec = NanoSpec {
                    task_id: tagged("MATTER/EVAL", &[b"cap"]),
                    seed: tagged("MATTER/SWARM", &[&k.to_be_bytes()]),
                    arch_id: ARCH_FP1024_H16,
                    hparam_id: HP_DEFAULT,
                    data_hash: tr.hash(),
                    code_version: matter_core::types::TRAINER_CODE_VERSION,
                };
                let w = train_explicit(&tr, &spec, a_, hp).expect("train");
                preds.push(predict_all(&w, &sc));
            }
            let ens: Vec<i32> = (0..sc.rows.len()).map(|i| median_of(&preds, i)).collect();
            let rho = spearman_scaled(&ens, &truth).unwrap_or(0) as f64 / SCORE_SCALE as f64;
            if rho > best { best = rho; }
            if rho > overall.0 { overall = (rho, hidden, steps); }
            print!("{rho:>+9.3}");
        }
        println!("{best:>+9.3}");
    }
    println!("\nbest overall {:+.3} at hidden={} steps={}", overall.0, overall.1, overall.2);
    println!("baseline      {base:+.3}");
    println!("{}", if overall.0 > base { "  -> beats molecular size" } else { "  -> still loses to molecular size" });
}
