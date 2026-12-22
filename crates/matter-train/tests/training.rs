//! The properties Proof of Training depends on. If any of these fails, the
//! consensus mechanism does not work.

use matter_core::hash::tagged;
use matter_core::types::NanoSpec;
use matter_train::prng::Stream;
use matter_train::*;

const BITS: u32 = 1024;

fn seed(tag: &str) -> [u8; 32] {
    tagged("MATTER/VECTOR", &[tag.as_bytes()])
}

/// A small but genuinely learnable table: some bits raise the value, some lower it.
fn dataset(tag: &str, n: usize, cutoff: u64) -> Dataset {
    let mut rng = Stream::new("MATTER/TEST", &seed(tag));
    let truth: Vec<(u32, i32)> = (0..30).map(|_| (rng.below(BITS), rng.centered(ONE / 2))).collect();
    let rows = (0..n)
        .map(|k| {
            let mut bits: Vec<u32> = (0..40).map(|_| rng.below(BITS)).collect();
            bits.sort_unstable();
            bits.dedup();
            let mut v: i64 = 0;
            for (b, w) in &truth {
                if bits.binary_search(b).is_ok() {
                    v += *w as i64;
                }
            }
            v += rng.centered(ONE / 16) as i64;
            Row { bits, value: v as i32, published_unix: cutoff - 1000 + k as u64 }
        })
        .collect();
    Dataset { n_bits: BITS, rows }
}

fn spec_for(data: &Dataset, s: &str) -> NanoSpec {
    NanoSpec {
        task_id: seed("task"),
        seed: seed(s),
        arch_id: ARCH_FP1024_H16,
        hparam_id: HP_DEFAULT,
        data_hash: data.hash(),
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    }
}

// ---------------------------------------------------------------- determinism

#[test]
fn training_is_bit_identical_when_repeated() {
    let d = dataset("det", 300, 1_000_000);
    let spec = spec_for(&d, "a");
    let first = train(&d, &spec, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    for _ in 0..3 {
        let again = train(&d, &spec, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
        assert_eq!(first, again, "training must be reproducible or the chain splits");
        assert_eq!(first.hash(), again.hash());
    }
}

#[test]
fn a_different_seed_gives_a_different_nano() {
    let d = dataset("det", 300, 1_000_000);
    let a = train(&d, &spec_for(&d, "a"), ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    let b = train(&d, &spec_for(&d, "b"), ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    assert_ne!(a.hash(), b.hash(), "the seed must actually drive the result");
    // The weights hash must look like a fresh draw, or difficulty means nothing.
    assert_ne!(a.hash()[..4], b.hash()[..4]);
}

#[test]
fn weights_encoding_is_canonical() {
    let d = dataset("det", 200, 1_000_000);
    let w = train(&d, &spec_for(&d, "a"), ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    assert_eq!(w.encode(), w.clone().encode());
    assert_eq!(w.encode().len(), 8 + w.w1.len() * 2 + (w.b1.len() + w.w2.len() + 1) * 4);
    // The layer must stay inside a GPU's shared memory, or mining cards with weak
    // random memory access are crippled — that is the point of the int16 layout.
    assert!(matter_train::shared_bytes(w.arch) <= 48 << 10, "weights must fit in 48 KB of shared memory");
    // One changed weight changes the proof.
    let mut t = w.clone();
    t.w1[1234] = t.w1[1234].wrapping_add(1);
    assert_ne!(w.hash(), t.hash());
}

// ---------------------------------------------------------------- it learns

#[test]
fn a_nano_actually_learns_the_relationship() {
    let cutoff = 1_000_000u64;
    let d = dataset("learn", 600, cutoff);
    let (tr, sc) = (d.clone(), dataset("learn-holdout", 200, cutoff + 1));
    // The holdout shares the same truth only if drawn from the same generator,
    // so score in-distribution here and leave the hard case to the demo.
    let w = train(&tr, &spec_for(&tr, "a"), ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    let preds = predict_all(&w, &tr);
    let truth: Vec<i32> = tr.rows.iter().map(|r| r.value).collect();
    let rho = matter_core::spearman_scaled(&preds, &truth).unwrap();
    assert!(rho > 500_000, "a trained nano should correlate well with what it learned: {rho}");
    // An untrained nano should not.
    let a = arch(ARCH_FP1024_H16).unwrap();
    let blank = Weights {
        arch: a,
        w1: vec![0; a.n_in as usize * a.n_hidden as usize],
        b1: vec![0; a.n_hidden as usize],
        w2: vec![0; a.n_hidden as usize],
        b2: 0,
    };
    assert_eq!(blank.predict(&tr.rows[0].bits), 0);
    assert_eq!(predict_all(&blank, &sc).iter().filter(|&&p| p != 0).count(), 0);
}

#[test]
fn prediction_does_not_depend_on_call_order() {
    let d = dataset("pure", 100, 1_000_000);
    let w = train(&d, &spec_for(&d, "a"), ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    let forward: Vec<i32> = d.rows.iter().map(|r| w.predict(&r.bits)).collect();
    let backward: Vec<i32> = d.rows.iter().rev().map(|r| w.predict(&r.bits)).collect();
    assert_eq!(forward, backward.into_iter().rev().collect::<Vec<_>>());
}

// ---------------------------------------------------------------- cheating

#[test]
fn training_on_the_answers_is_caught_by_the_rerun() {
    let cutoff = 1_000_000u64;
    let honest = dataset("cheat", 400, cutoff);
    let mut contaminated = honest.clone();
    contaminated.rows.extend(dataset("cheat-extra", 100, cutoff + 10).rows);

    // The cheat declares the honest data but trains on more.
    let declared = spec_for(&honest, "x");
    let mut actual = declared;
    actual.data_hash = contaminated.hash();
    let cheat = train(&contaminated, &actual, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    let rerun = train(&honest, &declared, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
    assert_ne!(cheat.hash(), rerun.hash(), "contamination must be detectable");

    // And a nano cannot even be trained against data it did not declare.
    assert_eq!(train(&contaminated, &declared, ARCH_FP1024_H16, HP_DEFAULT), Err(TrainErr::DataHashMismatch));
}

#[test]
fn bad_input_is_refused_rather_than_guessed_at() {
    let d = dataset("bad", 50, 1_000_000);

    // A spec names its own architecture and schedule, so asking for different
    // ones is a contradiction rather than an instruction. Training either way
    // returns weights that are not this nano's, which is worse than an error:
    // it is a wrong answer given confidently. This exact mismatch sent five
    // working GPUs a FAIL from SWARMTR's self-test.
    let mut other = spec_for(&d, "a");
    other.hparam_id = HP_EARLY_STOP;
    assert_eq!(train(&d, &other, ARCH_FP1024_H16, HP_DEFAULT), Err(TrainErr::SpecMismatch));
    let mut other = spec_for(&d, "a");
    other.arch_id = 999;
    assert_eq!(train(&d, &other, ARCH_FP1024_H16, HP_DEFAULT), Err(TrainErr::SpecMismatch));

    // An architecture or schedule nobody implements is still refused, when the
    // spec and the arguments agree about it.
    let mut unknown = spec_for(&d, "a");
    unknown.arch_id = 999;
    assert_eq!(train(&d, &unknown, 999, HP_DEFAULT), Err(TrainErr::UnknownArch));
    let mut unknown = spec_for(&d, "a");
    unknown.hparam_id = 999;
    assert_eq!(train(&d, &unknown, ARCH_FP1024_H16, 999), Err(TrainErr::UnknownHParams));
    let empty = Dataset { n_bits: BITS, rows: vec![] };
    let mut spec = spec_for(&d, "a");
    spec.data_hash = empty.hash();
    assert_eq!(train(&empty, &spec, ARCH_FP1024_H16, HP_DEFAULT), Err(TrainErr::EmptyDataset));
    // A fingerprint bit outside the architecture's input range.
    let mut wide = d.clone();
    wide.rows[0].bits.push(BITS + 5);
    let mut spec = spec_for(&d, "a");
    spec.data_hash = wide.hash();
    assert_eq!(train(&wide, &spec, ARCH_FP1024_H16, HP_DEFAULT), Err(TrainErr::BitOutOfRange));
}

// ---------------------------------------------------------------- data handling

#[test]
fn back_dated_split_puts_the_answers_out_of_reach() {
    // Rows are published at (base - 1000 + k), so this cutoff falls mid-table.
    let d = dataset("split", 400, 1_000_000);
    let cutoff = 999_200u64;
    let (tr, sc) = d.back_dated_split(cutoff);
    assert_eq!(tr.rows.len() + sc.rows.len(), d.rows.len(), "no row may be lost or duplicated");
    assert!(!tr.rows.is_empty() && !sc.rows.is_empty(), "the cutoff must actually split the table");
    assert!(tr.rows.iter().all(|r| r.published_unix < cutoff), "training may not see the cutoff or later");
    assert!(sc.rows.iter().all(|r| r.published_unix >= cutoff), "the scored set is strictly after it");
    // Order is preserved, so every node gets the same two halves.
    assert_eq!(tr.rows.first(), d.rows.first());
    assert_ne!(tr.hash(), d.hash());
}

#[test]
fn dataset_hash_covers_every_field() {
    let d = dataset("hash", 20, 1_000_000);
    for mutate in [0, 1, 2] {
        let mut m = d.clone();
        match mutate {
            0 => m.rows[3].value += 1,
            1 => m.rows[3].published_unix += 1,
            _ => m.rows[3].bits.push(999),
        }
        assert_ne!(d.hash(), m.hash(), "mutation {mutate} must change the dataset hash");
    }
}

#[test]
fn csv_loading_round_trips_a_fingerprint() {
    // 0x80 sets bit 0; 0x01 in the fourth byte sets bit 31.
    let csv = "id,bits_hex,value_q16,published_unix\n1,80000001,491520,1700000000\n2,40000002,327680,1800000000\n";
    let d = Dataset::from_csv(csv, BITS).unwrap();
    assert_eq!(d.rows.len(), 2);
    assert_eq!(d.rows[0].bits, vec![0, 31]);
    assert_eq!(d.rows[1].bits, vec![1, 30]);
    assert_eq!(d.rows[0].value, 491_520);
    assert_eq!(d.rows[0].published_unix, 1_700_000_000);
    assert_eq!(Dataset::from_csv("id,value\n1,2\n", BITS), Err(LoadErr::BadHeader));
    assert_eq!(Dataset::from_csv("id,bits_hex,value_q16,published_unix\n1,80\n", BITS), Err(LoadErr::BadRow(0)));
    assert_eq!(Dataset::from_csv("id,bits_hex,value_q16,published_unix\n", BITS), Err(LoadErr::NoRows));
}

// ---------------------------------------------------------------- randomness

#[test]
fn the_stream_is_deterministic_and_unbiased() {
    let mut a = Stream::new("MATTER/TEST", &seed("s"));
    let mut b = Stream::new("MATTER/TEST", &seed("s"));
    let mut c = Stream::new("MATTER/TEST", &seed("t"));
    assert_eq!((0..100).map(|_| a.next_u32()).collect::<Vec<_>>(), (0..100).map(|_| b.next_u32()).collect::<Vec<_>>());
    assert_ne!(a.next_u32(), c.next_u32());

    // below(n) stays in range and covers it.
    let mut s = Stream::new("MATTER/TEST", &seed("u"));
    let mut seen = [0u32; 7];
    for _ in 0..7_000 {
        let v = s.below(7);
        assert!(v < 7);
        seen[v as usize] += 1;
    }
    assert!(seen.iter().all(|&c| c > 700), "every value should appear roughly equally: {seen:?}");

    // shuffle is a permutation, and the same one every time.
    let mut v: Vec<u32> = (0..50).collect();
    let mut w = v.clone();
    Stream::new("MATTER/ORDER", &seed("p")).shuffle(&mut v);
    Stream::new("MATTER/ORDER", &seed("p")).shuffle(&mut w);
    assert_eq!(v, w);
    let mut sorted = v.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..50).collect::<Vec<_>>(), "shuffle must not lose or duplicate anything");
    assert_ne!(v, sorted, "and it must actually shuffle");
}

// ---------------------------------------------------------------- vectors

#[test]
fn canonical_vectors_still_hold() {
    // Regenerate with: cargo run --release --bin matter-train vectors
    let want = include_str!("vectors.txt");
    let got = std::process::Command::new(env!("CARGO_BIN_EXE_matter-train")).arg("vectors").output().expect("run");
    assert!(got.status.success());
    assert_eq!(String::from_utf8_lossy(&got.stdout), want, "trained weights changed");
}

#[test]
fn a_dataset_published_as_csv_comes_back_identical() {
    // A node that posts a task publishes its data; every other node reloads it
    // and must get the same dataset, because the chain commits to its hash.
    let d = matter_train::synth::dataset([7u8; 32], 300, 999_200);
    let back = matter_train::Dataset::from_csv(&d.to_csv(), matter_train::synth::BITS).expect("reloads");
    assert_eq!(back.hash(), d.hash(), "the reloaded dataset hashes the same");
    assert_eq!(back.rows.len(), d.rows.len());
    assert_eq!(back.rows[0].bits, d.rows[0].bits, "and the bits survive the hex round trip");
}

#[test]
fn the_idle_dataset_is_the_same_on_every_node() {
    // No file, no fetch: two nodes must generate byte-identical data, or they
    // would disagree about every block mined between tasks.
    let a = matter_train::synth::idle();
    let b = matter_train::synth::idle();
    assert_eq!(a.hash(), b.hash());
    assert_eq!(a.rows.len(), matter_train::synth::IDLE_ROWS);
    // And a block mined on it must verify: train twice, get the same weights.
    let spec = matter_core::types::NanoSpec {
        task_id: [0u8; 32],
        seed: [5u8; 32],
        arch_id: matter_train::ARCH_FP1024_H16,
        hparam_id: matter_train::HP_DEFAULT,
        data_hash: a.hash(),
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };
    let w1 = matter_train::train(&a, &spec, matter_train::ARCH_FP1024_H16, matter_train::HP_DEFAULT).unwrap();
    let w2 = matter_train::train(&b, &spec, matter_train::ARCH_FP1024_H16, matter_train::HP_DEFAULT).unwrap();
    assert_eq!(w1.hash(), w2.hash(), "the same idle data trains to the same weights");
}
