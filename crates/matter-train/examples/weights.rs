//! Diagnostic: do the weights actually learn, or do they ratchet?
use matter_core::hash::tagged;
use matter_core::types::*;
use matter_train::synth::BITS;
use matter_train::*;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).expect("csv");
    let all = Dataset::from_csv(&text, BITS).expect("parse");
    let cutoff: u64 = a[2].parse().unwrap();
    let (tr, _sc) = all.back_dated_split(cutoff);

    let spec = NanoSpec {
        task_id: tagged("MATTER/EVAL", &[b"diag"]),
        seed: tagged("MATTER/SWARM", &[&0u32.to_be_bytes()]),
        arch_id: ARCH_FP1024_H16,
        hparam_id: HP_DEFAULT,
        data_hash: tr.hash(),
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };
    let w = train(&tr, &spec, ARCH_FP1024_H16, HP_DEFAULT).expect("train");

    let n = w.w1.len();
    let pos = w.w1.iter().filter(|&&x| x > 0).count();
    let neg = w.w1.iter().filter(|&&x| x < 0).count();
    let zero = n - pos - neg;
    let satur = w.w1.iter().filter(|&&x| x == i16::MAX || x == i16::MIN).count();
    let sum: i64 = w.w1.iter().map(|&x| x as i64).sum();
    let maxv = w.w1.iter().copied().max().unwrap();
    let minv = w.w1.iter().copied().min().unwrap();

    println!("layer-1 weights: {n} total");
    println!("  positive {pos} ({:.1}%)   negative {neg} ({:.1}%)   zero {zero}",
             pos as f64 * 100.0 / n as f64, neg as f64 * 100.0 / n as f64);
    println!("  saturated at int16 limit: {satur}");
    println!("  min {minv}  max {maxv}  mean {:+.1}", sum as f64 / n as f64);
    println!("  (init_range was +/-{}, so anything far outside that has drifted)", (1 << 16) / 64);
    println!("\nw2: {:?}", &w.w2[..w.w2.len().min(16)]);
    println!("b2: {}", w.b2);
}
