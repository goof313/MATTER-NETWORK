//! What the consensus schedule costs per nano, against the fixed-length one.
//!
//! The validated schedule is two passes plus the evaluations between them, so it
//! is dearer by construction. It used to be dearer than that: with a ceiling of
//! a fixed 256,000 steps it cost 695 ms per nano here against 39 ms, because
//! 256,000 steps is five epochs over the pooled cancer panel but two hundred and
//! fifty over this one. Early stopping picked the right length inside it either
//! way, so the extra was waste rather than error — waste paid on every nano of
//! every block.
//!
//! With the ceiling measured in epochs (`ceiling_for`) it is about 86 ms here,
//! and the gap to the fixed-length schedule is a factor of two rather than
//! eighteen. The panel is unaffected: its ceiling works out to 235,955 steps, so
//! the schedule measured at 0.317 is the same schedule.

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
