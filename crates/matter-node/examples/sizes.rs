//! Capacity planning: measure what a node actually stores, from the real types.
//!
//!   cargo run --release -p matter-node --example sizes

use matter_core::codec::Canonical;
use matter_core::hash::tagged;
use matter_core::keys::SecretKey;
use matter_core::types::*;
use matter_core::{params, BlockHeader, Tx, TxBody, TxKind};
use matter_train::{train, ARCH_FP1024_H16, HP_DEFAULT};

fn main() {
    let sk = SecretKey::from_seed([7u8; 32]);
    let spec = NanoSpec {
        task_id: [1u8; 32],
        seed: [2u8; 32],
        arch_id: ARCH_FP1024_H16,
        hparam_id: HP_DEFAULT,
        data_hash: [3u8; 32],
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };

    let header = BlockHeader {
        version: 1,
        prev: [0u8; 32],
        height: 1,
        time_unix: 0,
        epoch: 0,
        task_id: [1u8; 32],
        miner: sk.address(),
        nonce: 0,
        nano: spec,
        weights_hash: [4u8; 32],
        tx_root: [5u8; 32],
        swarm_root: [6u8; 32],
        target: [7u8; 32],
    };

    let transfer = Tx::sign(
        TxBody { nonce: 0, from: sk.public(), fee: 0, kind: TxKind::Transfer { to: sk.address(), amount: 1 } },
        &sk,
    );

    // A finding's bulk is its predictions: one i32 per scored row.
    let preds_1k: Vec<i32> = vec![0; 1_000];
    let finding = Finding { nano: spec, miner: sk.address(), predictions: preds_1k, weights_hash: [8u8; 32] };
    let submit = Tx::sign(
        TxBody { nonce: 0, from: sk.public(), fee: 0, kind: TxKind::SubmitNano(Box::new(finding.clone())) },
        &sk,
    );

    let page = BookPage {
        task_id: [1u8; 32],
        finding_id: finding.id(),
        target_id: [9u8; 32],
        score: 0,
        label: Label::Raw,
        accepted_block: 0,
    };

    // Trained weights, which the node does NOT store: it keeps the 104-byte spec
    // and retrains on demand, because the spec is the nano.
    let data = matter_train::synth::dataset(tagged("SIZES", &[b"v1"]), 64, 0);
    let mut tspec = spec;
    tspec.data_hash = data.hash();
    let w = train(&data, &tspec, ARCH_FP1024_H16, HP_DEFAULT).expect("train");

    let hdr = header.encode().len();
    let xfer = transfer.encode().len();
    let sub = submit.encode().len();
    let pg = page.encode().len();
    let sp = NanoSpec::WIRE_LEN;
    let wt = w.encode().len();

    println!("one-off sizes");
    println!("  block header                {hdr:>9} B");
    println!("  transfer tx                 {xfer:>9} B   (ML-DSA-65: 1952 B key + 3309 B signature)");
    println!("  submit-nano tx, 1k preds    {sub:>9} B");
    println!("  book page                   {pg:>9} B");
    println!("  nano spec (stored)          {sp:>9} B");
    println!("  trained weights (not stored){wt:>9} B   retrained from the spec in ~38 ms");

    let per_day = 86_400 / params::BLOCK_SECONDS;
    let per_year = per_day * 365;
    println!("\nchain growth per year ({per_day} blocks/day, {per_year} blocks/year)");

    let row = |label: &str, bytes_per_block: u64| {
        let y = bytes_per_block * per_year;
        println!(
            "  {label:<34} {:>7.1} GB/yr   {:>6.1} MB/day",
            y as f64 / 1e9,
            (bytes_per_block * per_day) as f64 / 1e6
        );
    };
    row("headers only", hdr as u64);
    row("+ 10 transfers/block", hdr as u64 + 10 * xfer as u64);
    row("+ 100 transfers/block", hdr as u64 + 100 * xfer as u64);
    row("+ a full swarm (7000 specs)", hdr as u64 + params::MAX_SWARM_PER_BLOCK as u64 * sp as u64);
    row("full swarm + 100 transfers", hdr as u64 + params::MAX_SWARM_PER_BLOCK as u64 * sp as u64 + 100 * xfer as u64);

    // Submissions are bounded by the epoch, not the block.
    let subs = 10_000u64;
    println!("\nper epoch ({} blocks, {} submissions assumed)", params::EPOCH_BLOCKS, subs);
    println!("  submissions                 {:>9.1} MB", (subs * sub as u64) as f64 / 1e6);
    println!("  book pages                  {:>9.1} MB", (subs * pg as u64) as f64 / 1e6);
    println!("  epochs per year             {:>9}", per_year / params::EPOCH_BLOCKS);
    println!(
        "  submissions + book per year {:>9.1} GB",
        (per_year / params::EPOCH_BLOCKS * subs * (sub + pg) as u64) as f64 / 1e9
    );
}
