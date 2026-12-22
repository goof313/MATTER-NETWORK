use matter_core::block::{check_pot, next_difficulty, pot_seed, target_from_difficulty, BlockErr, BlockHeader};
use matter_core::challenge::{required_stake, settle, Outcome, Rerun};
use matter_core::codec::{Canonical, DecErr};
use matter_core::hash::Hash32;
use matter_core::hash::{hex, tagged};
use matter_core::keys::{Address, KeyErr, SecretKey};
use matter_core::params;
use matter_core::safety::{payout_is_admissible, task_is_admissible, SafetyErr};
use matter_core::score::*;
use matter_core::types::*;

fn seed(tag: &str) -> [u8; 32] {
    tagged("MATTER/VECTOR", &[tag.as_bytes()])
}

fn demo_target() -> Target {
    Target {
        name: "KRAS G12C".into(),
        class: TargetClass::Oncology,
        sequence_hash: seed("kras-seq"),
        external_ref: "UniProt:P01116".into(),
    }
}

fn demo_task(target: &Target) -> Task {
    Task {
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
    }
}

// ---------------------------------------------------------------- accounts

#[test]
fn signatures_verify_and_are_deterministic() {
    let sk = SecretKey::from_seed(seed("alice"));
    let pk = sk.public();
    let sig = sk.sign(b"pay bob 10");
    assert_eq!(pk.bytes.len(), matter_core::keys::PUBKEY_LEN);
    assert_eq!(sig.bytes.len(), matter_core::keys::SIG_LEN);
    assert_eq!(pk.verify(b"pay bob 10", &sig), Ok(()));
    // Deterministic: signing twice gives identical bytes, so nodes agree byte for byte.
    assert_eq!(sk.sign(b"pay bob 10"), sig);
    // Wrong message, tampered signature, and another key all fail.
    assert_eq!(pk.verify(b"pay bob 11", &sig), Err(KeyErr::BadSignature));
    let mut bad = sig.clone();
    bad.bytes[100] ^= 1;
    assert_eq!(pk.verify(b"pay bob 10", &bad), Err(KeyErr::BadSignature));
    let other = SecretKey::from_seed(seed("bob"));
    assert_eq!(other.public().verify(b"pay bob 10", &sig), Err(KeyErr::BadSignature));
}

#[test]
fn key_is_recoverable_from_its_seed_alone() {
    let s = seed("alice");
    assert_eq!(SecretKey::from_seed(s).address(), SecretKey::from_seed(s).address());
    assert_ne!(SecretKey::from_seed(s).address(), SecretKey::from_seed(seed("bob")).address());
}

#[test]
fn addresses_round_trip_and_reject_typos() {
    let a = SecretKey::from_seed(seed("alice")).address();
    let text = a.to_text();
    assert!(text.starts_with("matter1"));
    assert_eq!(Address::parse(&text), Ok(a));
    // The checksum catches a single changed character.
    let mut t: Vec<char> = text.chars().collect();
    let i = t.len() - 5;
    t[i] = if t[i] == 'q' { 'p' } else { 'q' };
    assert_eq!(Address::parse(&t.into_iter().collect::<String>()), Err(KeyErr::BadAddress));
    assert_eq!(Address::parse("not-an-address"), Err(KeyErr::BadAddress));
    // The address hides the public key.
    let pk = SecretKey::from_seed(seed("alice")).public();
    assert!(!text.contains(&hex(&pk.bytes[..8])));
}

// ---------------------------------------------------------------- encoding

#[test]
fn encoding_is_canonical_and_round_trips() {
    let t = demo_target();
    assert_eq!(Target::decode(&t.encode()), Ok(t.clone()));
    // One encoding only: same value, same bytes, same id.
    assert_eq!(t.encode(), t.clone().encode());
    let mut t2 = t.clone();
    t2.name = "KRAS G12D".into();
    assert_ne!(t.id(), t2.id());
    // Trailing bytes are rejected rather than ignored.
    let mut b = t.encode();
    b.push(0);
    assert_eq!(Target::decode(&b), Err(DecErr::Trailing));
    assert_eq!(Target::decode(&[]), Err(DecErr::Short));
}

#[test]
fn ids_are_domain_separated() {
    // Two types whose bytes could coincide must never share an id.
    let n = NanoSpec {
        task_id: seed("t"),
        seed: seed("s"),
        arch_id: 1,
        hparam_id: 1,
        data_hash: seed("d"),
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };
    assert_ne!(n.id(), tagged("MATTER/TASK", &[&n.encode()]));
    assert_eq!(n.encode().len(), NanoSpec::WIRE_LEN);
}

#[test]
fn a_swarm_of_nanos_is_small() {
    // 7,000 nanos per epoch must cost kilobytes, not gigabytes.
    const { assert!(7_000 * NanoSpec::WIRE_LEN < 1_000_000, "swarm must stay under 1 MB") };
}

// ---------------------------------------------------------------- nano claims

#[test]
fn a_nano_is_claimed_by_its_seed() {
    let target = demo_target();
    let task = demo_task(&target);
    let mk = |s: [u8; 32], miner: Address| Finding {
        nano: NanoSpec {
            task_id: task.id(),
            seed: s,
            arch_id: 1,
            hparam_id: 7,
            data_hash: task.dataset_hash,
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        },
        miner,
        predictions: vec![1, 2, 3, 4],
        weights_hash: seed("w"),
    };
    let alice = SecretKey::from_seed(seed("alice")).address();
    let bob = SecretKey::from_seed(seed("bob")).address();
    let a = mk(seed("nano-0"), alice);

    // The claim is the seed, not the miner: a thief re-submitting someone's seed
    // collides with the original and is rejected. This is why no commit-reveal
    // phase is needed.
    assert_eq!(a.claim_key(), mk(seed("nano-0"), bob).claim_key());
    assert_ne!(a.claim_key(), mk(seed("nano-1"), alice).claim_key());

    // The same seed under a different task is a different claim.
    let mut other = a.clone();
    other.nano.task_id = seed("other-task");
    assert_ne!(a.claim_key(), other.claim_key());

    // Predictions are bound into the finding's id, so swapping in a rival's
    // numbers changes the record and the re-run exposes it.
    let mut forged = a.clone();
    forged.predictions = vec![9, 9, 9, 9];
    assert_ne!(a.id(), forged.id());
}

// ---------------------------------------------------------------- proof of training

fn demo_header(task_id: Hash32, miner: Address, nonce: u64, prev: Hash32, w: Hash32, target: Hash32) -> BlockHeader {
    BlockHeader {
        version: 1,
        prev,
        height: 7,
        time_unix: 1_767_225_600,
        epoch: 1,
        task_id,
        miner,
        nonce,
        nano: NanoSpec {
            task_id,
            seed: pot_seed(&prev, &miner, nonce, &task_id),
            arch_id: 1,
            hparam_id: 0,
            data_hash: seed("kras-data"),
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        },
        weights_hash: w,
        tx_root: seed("txs"),
        swarm_root: seed("swarm"),
        target,
    }
}

#[test]
fn pot_seed_is_bound_to_the_previous_block_and_the_miner() {
    let (task, prev) = (seed("task"), seed("prev"));
    let alice = SecretKey::from_seed(seed("alice")).address();
    let bob = SecretKey::from_seed(seed("bob")).address();
    let base = pot_seed(&prev, &alice, 0, &task);
    // Every input changes the seed, so nothing can be pre-computed and two
    // miners never duplicate each other's attempts.
    assert_ne!(base, pot_seed(&seed("prev2"), &alice, 0, &task));
    assert_ne!(base, pot_seed(&prev, &bob, 0, &task));
    assert_ne!(base, pot_seed(&prev, &alice, 1, &task));
    assert_ne!(base, pot_seed(&prev, &alice, 0, &seed("task2")));
    assert_eq!(base, pot_seed(&prev, &alice, 0, &task));
}

#[test]
fn block_is_valid_only_if_its_nano_really_was_trained() {
    let task = seed("task");
    let prev = seed("prev");
    let alice = SecretKey::from_seed(seed("alice")).address();
    let easy = target_from_difficulty(1);
    let w = seed("weights");
    let h = demo_header(task, alice, 3, prev, w, easy);

    // The honest case: the verifier re-trained the nano and got the same weights.
    assert_eq!(check_pot(&h, &w, &easy), Ok(()));

    // Claiming weights you did not produce fails as soon as anyone re-trains.
    assert_eq!(check_pot(&h, &seed("other"), &easy), Err(BlockErr::WeightsMismatch));

    // A seed the miner chose freely, rather than the one the chain forces.
    let mut free = h.clone();
    free.nano.seed = seed("my-favourite-seed");
    assert_eq!(check_pot(&free, &w, &easy), Err(BlockErr::SeedNotBound));

    // Training against a different task than the block claims.
    let mut wrong = h.clone();
    wrong.nano.task_id = seed("task2");
    assert_eq!(check_pot(&wrong, &w, &easy), Err(BlockErr::WrongTask));

    // Setting your own easy target.
    let hard = target_from_difficulty(1 << 32);
    assert_eq!(check_pot(&h, &w, &hard), Err(BlockErr::WrongTarget));

    // Honest target, but the weights did not land under it.
    let h2 = demo_header(task, alice, 3, prev, [0xff; 32], hard);
    let mut h2 = h2.clone();
    h2.target = hard;
    assert_eq!(check_pot(&h2, &[0xff; 32], &hard), Err(BlockErr::AboveTarget));
}

#[test]
fn difficulty_target_conversion_is_monotone() {
    assert_eq!(target_from_difficulty(1), [0xff; 32]);
    // Harder difficulty means a smaller target, always.
    let mut prev = target_from_difficulty(1);
    for d in [2u64, 10, 1_000, 1_000_000, 1 << 32, 1 << 40] {
        let t = target_from_difficulty(d);
        assert!(t < prev, "target must shrink as difficulty rises (d={d})");
        prev = t;
    }
    // Difficulty 2^40 leaves exactly 40 leading zero bits.
    assert_eq!(&target_from_difficulty(1 << 40)[..5], &[0u8; 5]);
    assert_eq!(target_from_difficulty(0), target_from_difficulty(1), "zero is clamped, not a panic");
}

#[test]
fn difficulty_tracks_how_fast_blocks_arrive() {
    let at = |solve: u64| -> Vec<(u64, u64)> { (0..90).map(|_| (solve, 1_000_000u64)).collect() };
    assert_eq!(next_difficulty(&at(60)), 1_000_000, "on target: unchanged");
    assert_eq!(next_difficulty(&at(30)), 2_000_000, "twice as fast: twice as hard");
    assert_eq!(next_difficulty(&at(120)), 500_000, "half as fast: half as hard");
    assert_eq!(next_difficulty(&[]), 1, "no history is not a panic");

    // A lying timestamp is clamped, so one bad block cannot crash the difficulty.
    let mut liar = at(60);
    liar[89] = (10_000_000, 1_000_000);
    let moved = next_difficulty(&liar);
    assert!(moved > 100_000, "one false timestamp must not collapse difficulty: {moved}");
}

// ---------------------------------------------------------------- scoring

#[test]
fn spearman_endpoints_and_determinism() {
    let truth: Vec<i32> = (0..32).collect();
    let inverted: Vec<i32> = truth.iter().rev().copied().collect();
    assert_eq!(spearman_scaled(&truth, &truth), Some(SCORE_SCALE));
    assert_eq!(spearman_scaled(&inverted, &truth), Some(-SCORE_SCALE));
    // Order of the input must not change the answer, and repeats must agree.
    let noisy: Vec<i32> = truth.iter().map(|x| (x * 7 + 3) % 32).collect();
    let a = spearman_scaled(&noisy, &truth).unwrap();
    for _ in 0..8 {
        assert_eq!(spearman_scaled(&noisy, &truth), Some(a));
    }
    assert!((-SCORE_SCALE..=SCORE_SCALE).contains(&a));
    // Degenerate input is refused, not guessed at.
    assert_eq!(spearman_scaled(&[1], &[1]), None);
    assert_eq!(spearman_scaled(&[1, 2], &[1]), None);
}

#[test]
fn ties_get_averaged_ranks() {
    // Every value identical: all ranks equal.
    let flat = vec![5i32; 8];
    assert_eq!(ranks_doubled(&flat), vec![9i64; 8]);
    // Correlating a flat column with itself is 0/0, and it used to be reported
    // as a perfect 1.0. That cannot stand: it would mean a nano emitting a
    // single constant scored perfectly whenever the scored column happened to
    // be constant as well. With no rank variance there is nothing to correlate,
    // so there is no score, and a finding with no score is paid nothing.
    assert_eq!(spearman_scaled(&flat, &flat), None);
    // A column that does vary still correlates with itself perfectly.
    assert_eq!(spearman_scaled(&[1, 2, 3, 4], &[1, 2, 3, 4]), Some(SCORE_SCALE));
    // One tied pair at the bottom: ranks 1 and 2 average to 1.5, doubled = 3.
    assert_eq!(ranks_doubled(&[1, 1, 2]), vec![3, 3, 6]);
}

#[test]
fn topk_enrichment_counts_overlap() {
    let truth: Vec<i32> = (0..10).collect();
    assert_eq!(topk_enrichment(&truth, &truth, 3), 3);
    let inverted: Vec<i32> = truth.iter().rev().copied().collect();
    assert_eq!(topk_enrichment(&inverted, &truth, 3), 0);
    assert_eq!(topk_enrichment(&truth, &truth, 0), 0);
    // k larger than the data is clamped, not a panic.
    assert_eq!(topk_enrichment(&truth, &truth, 99), 10);
}

#[test]
fn ranking_is_a_total_order() {
    let mk = |i: u8, p: i64, s: u32| Scored { finding_id: tagged("MATTER/VECF", &[&[i]]), primary: p, secondary: s };
    // Two findings identical on both scores must still order identically everywhere.
    let a = mk(1, 100, 5);
    let b = mk(2, 100, 5);
    let one = rank_findings(vec![a, b]);
    let two = rank_findings(vec![b, a]);
    assert_eq!(one, two, "ranking must not depend on input order");
    assert!(one[0].finding_id < one[1].finding_id);
    // Primary beats secondary.
    let ranked = rank_findings(vec![mk(3, 10, 99), mk(4, 20, 0)]);
    assert_eq!(ranked[0].primary, 20);
}

#[test]
fn payouts_respect_the_baseline_and_conserve_the_pool() {
    let mk = |i: u8, p: i64| Scored { finding_id: tagged("MATTER/VECF", &[&[i]]), primary: p, secondary: 0 };
    let ranked = rank_findings((0..12).map(|i| mk(i, 900_000 - i as i64 * 100_000)).collect());
    let pool = 1_000_000u64;
    let (pay, roll) = payouts(pool, &ranked, 150_000);
    assert_eq!(pay.iter().sum::<u64>() + roll, pool, "nothing may be created or lost");
    // Only findings at or above the baseline are paid, and only the top ten.
    for (i, s) in ranked.iter().enumerate() {
        if s.primary < 150_000 || i >= PAYOUT_BPS.len() {
            assert_eq!(pay[i], 0);
        } else {
            assert!(pay[i] > 0);
        }
    }
    // Nobody above the baseline: the whole pool rolls over.
    let (pay2, roll2) = payouts(pool, &ranked, 10_000_000);
    assert_eq!(roll2, pool);
    assert!(pay2.iter().all(|&x| x == 0));
}

// ---------------------------------------------------------------- safety

#[test]
fn safety_rules_are_consensus() {
    let target = demo_target();
    let task = demo_task(&target);
    assert_eq!(task_is_admissible(&task, &target), Ok(()));

    // A task pointing at a target the chain does not hold is invalid.
    let mut other = target.clone();
    other.name = "something else".into();
    assert_eq!(task_is_admissible(&task, &other), Err(SafetyErr::UnknownTarget));

    // Excluded purposes are refused however they are dressed up.
    for bad in ["H5N1 gain of function", "Botulinum toxin potency", "vaccine escape variant"] {
        let mut t = target.clone();
        t.name = bad.into();
        let mut task = demo_task(&t);
        task.target_id = t.id();
        assert_eq!(task_is_admissible(&task, &t), Err(SafetyErr::ExcludedPurpose), "{bad}");
    }
    // Case and spacing variants are caught too.
    let mut t = target.clone();
    t.name = "GAIN-OF-FUNCTION study".into();
    assert_eq!(matter_core::safety::target_is_admissible(&t), Err(SafetyErr::ExcludedPurpose));

    // A proposer may not be paid from their own task.
    let miner = SecretKey::from_seed(seed("alice")).address();
    assert_eq!(payout_is_admissible(&task, &miner), Ok(()));
    assert_eq!(payout_is_admissible(&task, &task.proposer), Err(SafetyErr::ProposerIsMiner));
}

// ---------------------------------------------------------------- challenges

#[test]
fn challenges_settle_by_arithmetic() {
    let w = seed("weights");
    let score = 400_000;
    let payout = 1_000u64;
    let stake = required_stake(payout);
    assert_eq!(stake, payout, "a frivolous challenge must cost what a false finding gained");

    // Reproduces exactly: the challenger loses the stake to the miner.
    let good = Rerun { weights_hash: w, score };
    assert_eq!(settle(w, score, &good, stake, payout), Outcome::ChallengeFailed { to_miner: stake });

    // Different weights, or the same weights with a different score: struck.
    let bad_w = Rerun { weights_hash: seed("other"), score };
    assert_eq!(
        settle(w, score, &bad_w, stake, payout),
        Outcome::FindingStruck { to_challenger: stake, clawback: payout }
    );
    let bad_s = Rerun { weights_hash: w, score: score + 1 };
    assert_eq!(
        settle(w, score, &bad_s, stake, payout),
        Outcome::FindingStruck { to_challenger: stake, clawback: payout }
    );
}

// ---------------------------------------------------------------- emission

#[test]
fn emission_decays_smoothly_to_a_tail() {
    assert_eq!(params::block_emission(0), params::INITIAL_BLOCK_EMISSION);
    // Smooth, never a cliff: no single block drops the reward noticeably.
    let mut prev = params::block_emission(0);
    for h in (0..params::HALF_LIFE_BLOCKS * 2).step_by(997) {
        let e = params::block_emission(h);
        assert!(e <= prev, "emission must never rise");
        prev = e;
    }
    // Halved after one half-life, and never below the tail.
    let half = params::block_emission(params::HALF_LIFE_BLOCKS);
    assert_eq!(half, params::INITIAL_BLOCK_EMISSION / 2);
    assert!(params::block_emission(u64::MAX / 2) >= params::TAIL_BLOCK_EMISSION);

    // The split is exact: nothing is created or lost between miner and science.
    for h in [0, 1, 10_000, params::HALF_LIFE_BLOCKS] {
        let e = params::block_emission(h);
        let (m, t) = params::split(e);
        assert_eq!(m + t, e);
        assert!(t > m, "most of every block goes to the science");
    }
}

#[test]
fn epoch_phases_are_ordered() {
    let (submit, epoch) = (params::SUBMIT_END, params::EPOCH_BLOCKS);
    assert!(submit < epoch, "scoring must happen inside the epoch");
    assert_eq!(epoch * params::BLOCK_SECONDS, 6 * 3600, "an epoch is six hours");
    // A block's swarm must stay small enough to record every one of them.
    let (cap, wire) = (params::MAX_SWARM_PER_BLOCK, NanoSpec::WIRE_LEN);
    assert!(cap * wire < 1_000_000, "a full swarm stays under a megabyte: {} bytes", cap * wire);
}

// ---------------------------------------------------------------- vectors

#[test]
fn canonical_vectors_still_hold() {
    // Regenerate with: cargo run --release --bin matter-vectors
    let want = include_str!("vectors.txt");
    let got = std::process::Command::new(env!("CARGO_BIN_EXE_matter-vectors")).output().expect("run matter-vectors");
    assert!(got.status.success());
    assert_eq!(String::from_utf8_lossy(&got.stdout), want, "consensus values changed");
}

#[test]
fn difficulty_cannot_be_put_out_of_reach_by_one_block() {
    use matter_core::block::{next_difficulty, MAX_STEP, MIN_DIFFICULTY};

    // A new network: blocks found instantly, one after another. Each retarget
    // may raise the difficulty, but never by more than the step bound — the
    // failure this guards is a chain that mines a few blocks and then stalls
    // because nothing can meet the target any more.
    let mut d = MIN_DIFFICULTY;
    let mut history: Vec<(u64, u64)> = Vec::new();
    for _ in 0..40 {
        history.push((0, d));
        if history.len() > 90 {
            history.remove(0);
        }
        let next = next_difficulty(&history);
        assert!(next <= d.saturating_mul(MAX_STEP as u64), "a single block raised difficulty {d} -> {next}");
        d = next;
    }

    // And it comes back down when blocks go slow, so a chain that has run away
    // recovers instead of being abandoned.
    let high = d;
    for _ in 0..40 {
        history.push((6 * 60, d));
        if history.len() > 90 {
            history.remove(0);
        }
        d = next_difficulty(&history);
    }
    assert!(d < high, "difficulty falls again when blocks are slow: {high} -> {d}");

    // Steady blocks at the target spacing hold it roughly level.
    let steady: Vec<(u64, u64)> = (0..90).map(|_| (60, 1_000)).collect();
    let next = next_difficulty(&steady);
    assert!((900..=1_100).contains(&next), "on-schedule blocks hold difficulty near 1000, got {next}");
}

#[test]
fn a_new_wallet_can_be_made_on_this_machine() {
    // Guards a portability bug that shipped: the entropy came from reading
    // /dev/urandom by hand, which does not exist on Windows, so the wallet
    // could not be created there at all. This runs on every platform CI builds.
    use matter_core::wallet::Wallet;
    let a = Wallet::create().expect("this machine must have a source of randomness");
    let b = Wallet::create().expect("twice");
    assert_ne!(a.entropy(), b.entropy(), "two wallets must not come out the same");
    assert_eq!(a.words().len(), 24);
    assert_ne!(a.address(), b.address());
}

/// A nano that predicts the same number for every compound must earn nothing.
///
/// The d-squared form of Spearman is only valid when neither side has ties.
/// Given a constant prediction every predicted rank is the mean rank, and the
/// arithmetic collapsed to exactly half of SCORE_SCALE. A model that had learnt
/// nothing scored 0.500, while a swarm genuinely ranking real held-out compounds
/// scored about 0.243. Findings are paid in score order, so emitting a constant
/// was not merely permitted, it paid twice as well as doing the work — and a
/// long enough training run arrives there on its own.
#[test]
fn a_constant_prediction_earns_nothing() {
    use matter_core::score::{payouts, rank_findings, spearman_scaled, Scored, SCORE_SCALE};

    let n = 400usize;
    let truth: Vec<i32> = (0..n as i32).map(|i| i * 37 % 991).collect();

    // No rank variance at all: nothing to correlate against.
    assert_eq!(spearman_scaled(&vec![7i32; n], &truth), None, "a flat prediction has no correlation");

    // Nearly flat is not a loophole either: two values carry almost no ordering.
    let two: Vec<i32> = (0..n).map(|i| (i % 2) as i32).collect();
    let two_score = spearman_scaled(&two, &truth).unwrap_or(0);
    assert!(
        two_score.abs() < SCORE_SCALE / 20,
        "a two-valued prediction should score near zero, got {two_score}"
    );

    // A weak but real model — the sort of score the pooled panel actually
    // reaches — must beat both of them.
    let weak: Vec<i32> =
        truth.iter().enumerate().map(|(i, &t)| t / 4 + ((i as i32 * 619) % 700) - 350).collect();
    let weak_score = spearman_scaled(&weak, &truth).expect("a real prediction scores");
    assert!(weak_score > two_score, "real ranking {weak_score} must beat noise {two_score}");

    // And through the payout path: a flat finding is ranked last and paid zero.
    let ranked = rank_findings(vec![
        Scored { finding_id: [1u8; 32], primary: spearman_scaled(&vec![7i32; n], &truth).unwrap_or(i64::MIN), secondary: 0 },
        Scored { finding_id: [2u8; 32], primary: weak_score, secondary: 0 },
    ]);
    assert_eq!(ranked[0].finding_id, [2u8; 32], "the real model must rank first");
    let (pay, _) = payouts(1_000_000, &ranked, 10_000);
    assert_eq!(pay[1], 0, "the flat finding must be paid nothing");
    assert!(pay[0] > 0, "the real one must be paid");
}
