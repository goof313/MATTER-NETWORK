//! Which training length reproduces a given weights hash.
//!
//! The selftest's nanos on 292 rows: for each candidate pass-2 length, train the
//! way pass 2 does (init from the seed, every row, no validation) and print the
//! hash. Whichever length matches a hash tells you what produced it.
use matter_core::hash::{hex, tagged};
use matter_core::types::*;
use matter_train::*;

fn main() {
    let cutoff = 1_767_225_600u64;
    let (data, _) = synth::dataset(tagged("MATTER/VECTOR", &[b"demo"]), 400, cutoff).back_dated_split(cutoff);
    let real = hparams(HP_EARLY_STOP).unwrap();
    println!("rows {}  eval_every {}  ceiling {}", data.rows.len(), real.eval_every, resolved_steps(&real, data.rows.len()));
    for k in 0u32..4 {
        let spec = NanoSpec {
            task_id: [0u8; 32],
            seed: tagged("MATTER/SWARM", &[&k.to_be_bytes()]),
            arch_id: ARCH_FP1024_H16,
            hparam_id: HP_EARLY_STOP,
            data_hash: data.hash(),
            code_version: TRAINER_CODE_VERSION,
        };
        let full = train(&data, &spec, ARCH_FP1024_H16, HP_EARLY_STOP).unwrap();
        println!("\nnano {k}: reference {}", hex(&full.hash()));
        let mut l = real.eval_every;
        while l <= resolved_steps(&real, data.rows.len()) {
            // Pass 2 exactly: no validation, every row, this many steps.
            let hp = HParams { steps: l, val_shift: 0, eval_every: 0, ..real };
            let w = train_explicit(&data, &spec, arch(ARCH_FP1024_H16).unwrap(), hp).unwrap();
            let mark = if w.hash() == full.hash() { "  <= reference" } else { "" };
            println!("  len {l:>6}  {}{}", hex(&w.hash()), mark);
            l += real.eval_every;
        }
    }
}
