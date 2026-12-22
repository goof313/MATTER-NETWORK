//! What the consensus schedule costs per nano, against the fixed-length one.
//!
//! The validated schedule is two passes plus the evaluations between them, so
//! it is far dearer, and on a small dataset most of that is waste: its ceiling
//! is a fixed 256,000 steps, which is five epochs over the pooled cancer panel
//! and two hundred and fifty over the idle set. Early stopping still picks the
//! best validated point either way, so this is cost and not error — but a
//! ceiling expressed in epochs rather than steps would spend a fraction of it.
//! That is a consensus change and wants its own check on real hardware, so it
//! is written down here rather than done quietly.

use std::time::Instant;
use matter_core::hash::tagged;
use matter_core::types::*;
use matter_train::*;
fn main() {
    let idle = synth::idle();
    println!("idle dataset: {} rows", idle.rows.len());
    for (label, id) in [("fixed-length", HP_DEFAULT), ("validated (consensus)", HP_CONSENSUS)] {
        let spec = NanoSpec {
            task_id: [0u8; 32],
            seed: tagged("MATTER/TEST", &[b"t"]),
            arch_id: ARCH_FP1024_H16,
            hparam_id: id,
            data_hash: idle.hash(),
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        };
        let t = Instant::now();
        let _ = train(&idle, &spec, ARCH_FP1024_H16, id).expect("trains");
        let d = t.elapsed();
        println!("{label:24} {:?} per nano  -> {:.1} nanos/s on one core", d, 1.0 / d.as_secs_f64());
    }
}
