//! Prints the canonical test vectors. Any other implementation of Matter must
//! reproduce every line of `tests/vectors.txt` exactly.
//!
//!   cargo run --release --bin matter-vectors

use matter_core::block::{next_difficulty, pot_seed, target_from_difficulty};
use matter_core::codec::Canonical;
use matter_core::hash::{hex, tagged};
use matter_core::keys::SecretKey;
use matter_core::params;
use matter_core::score::{payouts, rank_findings, spearman_scaled, topk_enrichment, Scored};
use matter_core::types::*;

fn seed(tag: &str) -> [u8; 32] {
    tagged("MATTER/VECTOR", &[tag.as_bytes()])
}

fn main() {
    println!("# Matter Network canonical vectors v1");

    // Accounts
    for who in ["alice", "bob"] {
        let sk = SecretKey::from_seed(seed(who));
        let pk = sk.public();
        let sig = sk.sign(b"matter");
        println!("key {who} pubkey_hash {}", hex(&tagged("MATTER/VECPK", &[&pk.bytes])));
        println!("key {who} address {}", sk.address());
        println!("key {who} sig_hash {}", hex(&tagged("MATTER/VECSIG", &[&sig.bytes])));
    }

    // Target and task
    let target = Target {
        name: "KRAS G12C".into(),
        class: TargetClass::Oncology,
        sequence_hash: seed("kras-seq"),
        external_ref: "UniProt:P01116".into(),
    };
    println!("target id {}", hex(&target.id()));

    let task = Task {
        epoch: 1,
        target_id: target.id(),
        dataset_hash: seed("kras-data"),
        scored_hash: seed("kras-scored"),
        dataset_url: "https://matter.example/datasets/kras-g12c-v1".into(),
        holdout: Holdout::BackDated { cutoff_unix: 1_767_225_600, scored_commitment: seed("holdout") },
        scoring_rule: RULE_SPEARMAN_TOPK,
        topk: 10,
        baseline: 150_000,
        caps: NanoCaps::default(),
        reward_pool: 1_000 * params::QUANTA_PER_MATTER,
        proposer: SecretKey::from_seed(seed("proposer")).address(),
        open_block: 360,
    };
    println!("task id {}", hex(&task.id()));

    // Nano and finding
    let nano = NanoSpec {
        task_id: task.id(),
        seed: seed("nano-0"),
        arch_id: 1,
        hparam_id: 7,
        data_hash: task.dataset_hash,
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };
    println!("nano id {} wire_len {}", hex(&nano.id()), NanoSpec::WIRE_LEN);

    let finding = Finding {
        nano,
        miner: SecretKey::from_seed(seed("alice")).address(),
        predictions: (0..16i32).map(|i| (i * 37 % 16) * 1000).collect(),
        weights_hash: seed("weights-0"),
    };
    println!("finding id {}", hex(&finding.id()));
    println!("finding claim_key {}", hex(&finding.claim_key()));

    // Scoring
    let truth: Vec<i32> = (0..16).collect();
    let perfect: Vec<i32> = truth.clone();
    let inverted: Vec<i32> = truth.iter().rev().copied().collect();
    let noisy: Vec<i32> = truth.iter().map(|x| (x * 7 + 3) % 16).collect();
    for (name, p) in [("perfect", &perfect), ("inverted", &inverted), ("noisy", &noisy)] {
        println!(
            "score {name} spearman {} topk4 {}",
            spearman_scaled(p, &truth).unwrap(),
            topk_enrichment(p, &truth, 4)
        );
    }

    let ranked = rank_findings(
        (0u8..4)
            .map(|i| Scored {
                finding_id: tagged("MATTER/VECF", &[&[i]]),
                primary: 500_000 - i as i64 * 1000,
                secondary: 3,
            })
            .collect(),
    );
    let (pay, roll) = payouts(1_000_000, &ranked, 400_000);
    println!("payouts {pay:?} rollover {roll}");

    // Proof of training
    let miner = SecretKey::from_seed(seed("alice")).address();
    let prev = seed("prev-block");
    for nonce in [0u64, 1, 4_294_967_296] {
        println!("pot seed nonce {nonce} {}", hex(&pot_seed(&prev, &miner, nonce, &task.id())));
    }
    for d in [1u64, 1_000, 1_000_000, 1u64 << 40] {
        println!("target difficulty {d} {}", hex(&target_from_difficulty(d)));
    }
    let steady: Vec<(u64, u64)> = (0..90).map(|_| (60u64, 1_000_000u64)).collect();
    let fast: Vec<(u64, u64)> = (0..90).map(|_| (30u64, 1_000_000u64)).collect();
    let slow: Vec<(u64, u64)> = (0..90).map(|_| (120u64, 1_000_000u64)).collect();
    println!("difficulty steady {}", next_difficulty(&steady));
    println!("difficulty fast {}", next_difficulty(&fast));
    println!("difficulty slow {}", next_difficulty(&slow));

    // Emission
    for h in [0u64, 1, 525_600, params::HALF_LIFE_BLOCKS, params::HALF_LIFE_BLOCKS * 8] {
        let e = params::block_emission(h);
        let (m, t) = params::split(e);
        println!("emission height {h} total {e} miner {m} task {t}");
    }
}
