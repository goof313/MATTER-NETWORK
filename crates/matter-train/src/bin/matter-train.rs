//! matter-train — the nano trainer, and the Phase 2 proof that Proof of
//! Training actually holds.
//!
//!   matter-train demo      end to end: swarm, scoring, payouts, cheat detection
//!   matter-train bench     time one nano against the 60 s CPU bound
//!   matter-train mine      a proof-of-training loop at low difficulty
//!   matter-train vectors   canonical values a GPU implementation must match
//!   matter-train real <csv> <cutoff_unix> [nanos]   run it on a real assay table

use std::time::Instant;

use matter_core::block::{check_pot, meets_target, pot_seed, target_from_difficulty, BlockHeader};
use matter_core::codec::Canonical;
use matter_core::hash::{hex, tagged, Hash32};
use matter_core::keys::{Address, SecretKey};
use matter_core::score::{payouts, rank_findings, spearman_scaled, topk_enrichment, Scored, SCORE_SCALE};
use matter_core::types::*;
use matter_train::*;

fn seed(tag: &str) -> [u8; 32] {
    tagged("MATTER/VECTOR", &[tag.as_bytes()])
}

use matter_train::synth::{dataset as synth_dataset, BITS};

fn demo_task(train: &Dataset, scored: &Dataset, cutoff: u64, proposer: Address) -> Task {
    Task {
        epoch: 1,
        target_id: seed("target"),
        dataset_hash: train.hash(),
        scored_hash: scored.hash(),
        dataset_url: "https://matter.example/datasets/demo-v1".into(),
        holdout: Holdout::BackDated { cutoff_unix: cutoff, scored_commitment: seed("holdout") },
        scoring_rule: RULE_SPEARMAN_TOPK,
        topk: 20,
        baseline: 50_000,
        caps: NanoCaps::default(),
        reward_pool: 1_000 * matter_core::params::QUANTA_PER_MATTER,
        proposer,
        open_block: 360,
    }
}

fn nano_for(task_id: Hash32, s: [u8; 32], data_hash: Hash32) -> NanoSpec {
    NanoSpec { task_id, seed: s, arch_id: ARCH_FP1024_H16, hparam_id: HP_DEFAULT, data_hash, code_version: matter_core::types::TRAINER_CODE_VERSION }
}

// ---------------------------------------------------------------- demo

fn demo() {
    let cutoff = 1_767_225_600u64;
    let all = synth_dataset(seed("demo"), 3_000, cutoff);
    let (train_set, scored_set) = all.back_dated_split(cutoff);
    println!("Back-dated split at the task cutoff");
    println!("  train  {} rows published before the cutoff", train_set.rows.len());
    println!("  scored {} rows published after it — unreachable during training\n", scored_set.rows.len());

    let proposer = SecretKey::from_seed(seed("proposer")).address();
    let task = demo_task(&train_set, &scored_set, cutoff, proposer);
    let truth: Vec<i32> = scored_set.rows.iter().map(|r| r.value).collect();

    // A swarm: one nano per seed, exactly as a miner's GPU would produce them.
    println!("Training a swarm (this is what a GPU does thousands of times per block)");
    let t0 = Instant::now();
    let mut findings = Vec::new();
    for k in 0..8u32 {
        let spec = nano_for(task.id(), tagged("MATTER/SWARM", &[&k.to_be_bytes()]), train_set.hash());
        let t = Instant::now();
        let w = train(&train_set, &spec, ARCH_FP1024_H16, HP_DEFAULT).expect("train");
        let preds = predict_all(&w, &scored_set);
        let rho = spearman_scaled(&preds, &truth).unwrap();
        let enr = topk_enrichment(&preds, &truth, task.topk as usize);
        println!(
            "  nano {k}: spearman {:>8}  top-20 hits {:>2}/20  weights {}  {:.1?}",
            rho,
            enr,
            &hex(&w.hash())[..12],
            t.elapsed()
        );
        let f = Finding {
            nano: spec,
            miner: SecretKey::from_seed(seed("alice")).address(),
            predictions: preds,
            weights_hash: w.hash(),
        };
        findings.push((f, rho, enr));
    }
    println!("  swarm of 8 trained in {:.1?}\n", t0.elapsed());

    // Scoring and payout, exactly as every node computes it.
    let ranked = rank_findings(
        findings.iter().map(|(f, rho, enr)| Scored { finding_id: f.id(), primary: *rho, secondary: *enr }).collect(),
    );
    let (pay, roll) = payouts(task.reward_pool, &ranked, task.baseline);
    println!("Epoch scoring — every node reaches this same ranking");
    for (i, s) in ranked.iter().enumerate().take(4) {
        println!(
            "  #{}  spearman {:>8}  paid {:>6}.{:02} MATTER",
            i + 1,
            s.primary,
            pay[i] / matter_core::params::QUANTA_PER_MATTER,
            (pay[i] % matter_core::params::QUANTA_PER_MATTER) / 1_000_000
        );
    }
    println!("  rollover to next epoch: {} MATTER\n", roll / matter_core::params::QUANTA_PER_MATTER);

    // 1. Determinism — the property the whole consensus rests on.
    let spec = nano_for(task.id(), seed("repeat"), train_set.hash());
    let a = train(&train_set, &spec, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    let b = train(&train_set, &spec, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    println!(
        "Determinism: re-training the same spec gives {}",
        if a == b { "identical weights" } else { "DIFFERENT WEIGHTS" }
    );

    // 2. Contamination — a miner who secretly trains on the answers is caught by
    //    the honest re-run, with no judgement involved.
    let mut cheat_data = train_set.clone();
    cheat_data.rows.extend(scored_set.rows.iter().cloned());
    let cheat_spec = nano_for(task.id(), seed("cheat"), train_set.hash()); // declares the honest data
    let cheat_w = {
        // The cheat trains on the scored rows while declaring it did not, so the
        // hash check has to be bypassed the way a dishonest miner would.
        let mut s = cheat_spec;
        s.data_hash = cheat_data.hash();
        train(&cheat_data, &s, ARCH_FP1024_H16, HP_DEFAULT).unwrap()
    };
    let honest_rerun = train(&train_set, &cheat_spec, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    let cheat_preds = predict_all(&cheat_w, &scored_set);
    println!(
        "Contamination: the cheat scores {} (vs {} honest best) — and is caught: declared-data re-run gives {}",
        spearman_scaled(&cheat_preds, &truth).unwrap(),
        ranked[0].primary,
        if honest_rerun.hash() == cheat_w.hash() { "a MATCH (bad)" } else { "a different weights hash" }
    );

    // 3. Size and the CPU bound.
    println!(
        "\nNano: {} parameters, {} KB of weights, {} bytes of spec",
        a.params(),
        a.encode().len() / 1024,
        NanoSpec::WIRE_LEN
    );
}

// ---------------------------------------------------------------- bench

fn bench() {
    let cutoff = 1_767_225_600u64;
    let (train_set, _) = synth_dataset(seed("demo"), 3_000, cutoff).back_dated_split(cutoff);
    let spec = nano_for(seed("task"), seed("bench"), train_set.hash());
    let t = Instant::now();
    let w = train(&train_set, &spec, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    let dt = t.elapsed();
    println!("one nano: {:.2?} on this CPU, single-threaded", dt);
    println!("cap is 60 s, so this is {:.0}x inside the bound", 60.0 / dt.as_secs_f64());
    println!("weights hash {}", hex(&w.hash()));
    let t = Instant::now();
    let n = 2000;
    let bits = &train_set.rows[0].bits;
    for _ in 0..n {
        std::hint::black_box(w.predict(bits));
    }
    println!(
        "inference: {:.1} us per molecule — what a released nano costs a node",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
}

// ---------------------------------------------------------------- mine

fn mine(difficulty: u64) {
    let cutoff = 1_767_225_600u64;
    let (train_set, _) = synth_dataset(seed("demo"), 1_000, cutoff).back_dated_split(cutoff);
    let task_id = seed("task");
    let miner = SecretKey::from_seed(seed("alice")).address();
    let prev = seed("prev-block");
    let target = target_from_difficulty(difficulty);
    println!("Proof of Training at difficulty {difficulty}");
    println!("target {}\n", hex(&target));

    let t = Instant::now();
    for nonce in 0u64.. {
        let s = pot_seed(&prev, &miner, nonce, &task_id);
        let spec = nano_for(task_id, s, train_set.hash());
        let w = train(&train_set, &spec, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
        let wh = w.hash();
        if meets_target(&wh, &target) {
            let elapsed = t.elapsed();
            println!("block found after {} trainings in {:.1?}", nonce + 1, elapsed);
            println!("  weights hash {}", hex(&wh));
            let header = BlockHeader {
                version: 1,
                prev,
                height: 1,
                time_unix: cutoff,
                epoch: 1,
                task_id,
                miner,
                nonce,
                nano: spec,
                weights_hash: wh,
                tx_root: seed("txs"),
                swarm_root: seed("swarm"),
                target,
            };
            // Verification: one training, not thousands.
            let v = Instant::now();
            let recomputed = train(&train_set, &header.nano, ARCH_FP1024_H16, HP_DEFAULT).unwrap().hash();
            let ok = check_pot(&header, &recomputed, &target);
            println!("  verified in {:.1?} with one re-training: {:?}", v.elapsed(), ok);
            println!("  found/verify work ratio: {}x", nonce + 1);
            return;
        }
        if nonce > 20_000 {
            println!("gave up after 20,000 trainings — lower the difficulty");
            return;
        }
    }
}

// ---------------------------------------------------------------- vectors

fn vectors() {
    println!("# Matter nano training vectors v{}", matter_core::types::TRAINER_CODE_VERSION);
    let cutoff = 1_767_225_600u64;
    let all = synth_dataset(seed("demo"), 500, cutoff);
    println!("dataset hash {}", hex(&all.hash()));
    let (tr, sc) = all.back_dated_split(cutoff);
    println!("split train {} scored {}", tr.rows.len(), sc.rows.len());
    println!("train hash {}", hex(&tr.hash()));
    for k in 0..3u32 {
        let spec = nano_for(seed("task"), tagged("MATTER/SWARM", &[&k.to_be_bytes()]), tr.hash());
        let w = train(&tr, &spec, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
        let preds = predict_all(&w, &sc);
        let truth: Vec<i32> = sc.rows.iter().map(|r| r.value).collect();
        println!(
            "nano {k} weights {} params {} spearman {} top20 {}",
            hex(&w.hash()),
            w.params(),
            spearman_scaled(&preds, &truth).unwrap(),
            topk_enrichment(&preds, &truth, 20)
        );
    }
    println!("score_scale {SCORE_SCALE}");
}

/// Run the same epoch against a real assay table.
/// CSV: `id,bits_hex,value_q16,published_unix` (see `Dataset::from_csv`).
fn real(path: &str, cutoff: u64, n_nanos: u32) {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => return eprintln!("cannot read {path}: {e}"),
    };
    let all = match Dataset::from_csv(&text, BITS) {
        Ok(d) => d,
        Err(e) => return eprintln!("{path} is not a valid assay table: {e:?}"),
    };
    let (tr, sc) = all.back_dated_split(cutoff);
    println!("{path}: {} rows, {} before the cutoff, {} after", all.rows.len(), tr.rows.len(), sc.rows.len());
    if tr.rows.is_empty() || sc.rows.len() < 2 {
        return eprintln!("need rows on both sides of the cutoff to score anything");
    }
    println!("dataset hash {}", hex(&all.hash()));
    let truth: Vec<i32> = sc.rows.iter().map(|r| r.value).collect();
    let mut best = i64::MIN;
    for k in 0..n_nanos {
        let spec = nano_for(seed("task"), tagged("MATTER/SWARM", &[&k.to_be_bytes()]), tr.hash());
        let t = Instant::now();
        let w = train(&tr, &spec, ARCH_FP1024_H16, HP_DEFAULT).expect("train");
        let preds = predict_all(&w, &sc);
        let rho = spearman_scaled(&preds, &truth).unwrap_or(0);
        best = best.max(rho);
        println!(
            "  nano {k}: spearman {rho:>8}  top-20 {:>2}/20  {:.1?}",
            topk_enrichment(&preds, &truth, 20),
            t.elapsed()
        );
    }
    println!(
        "best spearman {best} ({:.3} correlation on data published after the cutoff)",
        best as f64 / SCORE_SCALE as f64
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("demo") => demo(),
        Some("bench") => bench(),
        Some("mine") => mine(args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64)),
        Some("vectors") => vectors(),
        Some("real") => match (args.get(1), args.get(2).and_then(|s| s.parse().ok())) {
            (Some(p), Some(c)) => real(p, c, args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8)),
            _ => eprintln!("usage: matter-train real <csv> <cutoff_unix> [nanos]"),
        },
        _ => eprintln!("usage: matter-train demo|bench|mine [difficulty]|vectors|real <csv> <cutoff_unix> [nanos]"),
    }
}
