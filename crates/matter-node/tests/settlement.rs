//! Challenges, settled by a node that is actually running.
//!
//! These go through `NodeChain::accept_own`, not `apply_block`. That distinction
//! is the whole point of the file. `settle_with` had a passing unit test and was
//! never called anywhere outside it, so on a live network a challenge took the
//! challenger's stake, recorded itself, and sat there: the finding was never
//! re-run, the stake never came back, and a miner that invented its predictions
//! kept the payout. The arithmetic was right and unreachable.
//!
//! The other tests in this crate drive `apply_block` through their own `push`
//! helper, which reimplements the node's apply path rather than using it, so
//! nothing wired into `NodeChain` appears in them at all. That is how this
//! stayed hidden behind a green suite, and why these tests use the real thing.

use matter_core::block::pot_seed;
use matter_core::codec::Canonical;
use matter_core::hash::{tagged, Hash32};
use matter_core::keys::{Address, SecretKey};
use matter_core::types::{BookPage, Finding, Holdout, Label, NanoCaps, NanoSpec, Task, RULE_SPEARMAN_TOPK};
use matter_core::{params, target_from_difficulty, Block, BlockHeader, TargetClass};
use matter_node::chain::required_difficulty;
use matter_node::{genesis, Datasets, MemKv, NodeChain, Reason, State};
use matter_train::{train, Dataset, ARCH_FP1024_H16, HP_CONSENSUS};

const NOW: u64 = 1_767_225_600;

fn seed(t: &str) -> Hash32 {
    tagged("SETTLE/TEST", &[t.as_bytes()])
}

fn key(t: &str) -> SecretKey {
    SecretKey::from_seed(seed(t))
}

fn target_rec() -> matter_core::types::Target {
    matter_core::types::Target {
        name: "KRAS G12C".into(),
        class: TargetClass::Oncology,
        sequence_hash: seed("seq"),
        external_ref: "UniProt:P01116".into(),
    }
}

/// Two real datasets: the rows a nano trains on, and the rows it is scored on.
/// Both must be present for a verdict, because a re-run trains on the first and
/// predicts over the second.
fn datasets() -> (Dataset, Dataset) {
    (
        matter_train::synth::dataset(seed("train"), 64, NOW),
        matter_train::synth::dataset(seed("scored"), 24, NOW),
    )
}

fn task_for(train_ds: &Dataset, scored: &Dataset, proposer: Address) -> Task {
    Task {
        epoch: 0,
        target_id: target_rec().id(),
        dataset_hash: train_ds.hash(),
        scored_hash: scored.hash(),
        dataset_url: "https://matter.example/d".into(),
        holdout: Holdout::BackDated { cutoff_unix: NOW, scored_commitment: seed("commit") },
        scoring_rule: RULE_SPEARMAN_TOPK,
        topk: 4,
        baseline: 0,
        caps: NanoCaps::default(),
        reward_pool: 0,
        proposer,
        open_block: 0,
    }
}

/// A node holding both datasets, with a task and a paid finding already on the
/// book. The epoch machinery is covered elsewhere; what is seeded here is only
/// the situation a challenge starts from.
fn node_with(finding: &Finding, paid: u64) -> (NodeChain<MemKv>, Task) {
    let (train_ds, scored) = datasets();
    let auth = key("authority");
    let mut kv = MemKv::default();
    let task = task_for(&train_ds, &scored, auth.address());
    {
        let mut st = State::new(&mut kv);
        genesis(&mut st, &auth.address());
        st.put_target(&target_rec());
        st.put_task(&task);
        st.put_nano(0, finding);
        st.set_payout(&finding.id(), paid);
        st.put_page(&BookPage {
            task_id: task.id(),
            finding_id: finding.id(),
            target_id: task.target_id,
            score: 1,
            label: Label::Raw,
            accepted_block: 1,
        });
        st.credit(&finding.miner, paid, 0, Reason::Genesis);
    }
    let dir = std::env::temp_dir().join(format!("msettle-{}-{}", std::process::id(), finding.id()[0]));
    let mut ds = Datasets::new(dir, matter_train::synth::BITS);
    ds.insert(train_ds);
    ds.insert(scored);
    (NodeChain::new(kv, ds).expect("genesis"), task)
}

/// One block on the tip, applied the way a node applies its own.
fn mine(chain: &mut NodeChain<MemKv>, miner: &Address, txs: Vec<matter_core::Tx>) -> Result<(), matter_node::ChainErr> {
    let (prev, height) = chain.state().tip().unwrap_or(([0u8; 32], 0));
    let height = height + 1;
    let task_id = chain.state().task(height / params::EPOCH_BLOCKS).map(|t| t.id()).unwrap_or([0u8; 32]);
    let difficulty = required_difficulty(&chain.state(), height);
    let nonce = 7u64;
    let weights_hash = tagged("MATTER/TESTW", &[&height.to_be_bytes()]);
    let header = BlockHeader {
        version: 1,
        prev,
        height,
        time_unix: NOW + height * 60,
        epoch: height / params::EPOCH_BLOCKS,
        task_id,
        miner: *miner,
        nonce,
        nano: NanoSpec {
            task_id,
            seed: pot_seed(&prev, miner, nonce, &task_id),
            arch_id: 1,
            hparam_id: 1,
            data_hash: seed("train"),
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        },
        weights_hash,
        tx_root: matter_core::tx_root(&txs),
        swarm_root: matter_core::swarm_root(&[]),
        target: target_from_difficulty(difficulty),
    };
    chain.accept_own(&Block { header, txs, swarm: vec![] }, &weights_hash)
}

/// A finding whose predictions really were produced by training its nano.
fn genuine(miner: Address) -> Finding {
    let (train_ds, scored) = datasets();
    let nano = NanoSpec {
        task_id: [0u8; 32],
        seed: seed("genuine-nano"),
        arch_id: ARCH_FP1024_H16,
        hparam_id: HP_CONSENSUS,
        data_hash: train_ds.hash(),
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };
    let w = train(&train_ds, &nano, ARCH_FP1024_H16, HP_CONSENSUS).expect("trains");
    Finding {
        predictions: scored.rows.iter().map(|r| w.predict(&r.bits)).collect(),
        weights_hash: w.hash(),
        nano,
        miner,
    }
}

/// The same nano, with predictions nobody trained for. This is the fraud the
/// challenge exists to catch: `SubmitNano` checks the declared task and dataset
/// and takes the numbers on trust.
fn fabricated(miner: Address) -> Finding {
    let mut f = genuine(miner);
    f.predictions = f.predictions.iter().map(|p| p.wrapping_add(1_000)).collect();
    f
}

fn tx_paid(sk: &SecretKey, nonce: u64, kind: matter_core::TxKind) -> matter_core::Tx {
    let probe = matter_core::Tx::sign(
        matter_core::TxBody { nonce, from: sk.public(), fee: 0, kind: kind.clone() },
        sk,
    );
    let fee = params::min_fee_for(probe.encode().len());
    matter_core::Tx::sign(matter_core::TxBody { nonce, from: sk.public(), fee, kind }, sk)
}

const PAID: u64 = 1_000_000;

/// Stake against a finding and run the chain forward until the chain settles it.
/// Returns the challenger's balance before the challenge, and the fee it paid to
/// send it — a stake is not a fee, and both come out of the same pocket.
fn challenge_and_run(chain: &mut NodeChain<MemKv>, f: &Finding, challenger: &SecretKey) -> (u64, u64) {
    let miner = key("blockminer").address();
    chain.state().credit(&challenger.address(), PAID + 10_000_000, 0, Reason::Genesis);
    let before = chain.state().account(&challenger.address()).balance;

    let c = tx_paid(challenger, 0, matter_core::TxKind::Challenge { finding_id: f.id(), stake: PAID });
    let fee = c.body.fee;
    mine(chain, &miner, vec![c]).expect("the challenge is accepted");
    assert!(chain.state().challenge(&f.id()).is_some(), "the challenge was recorded");

    // Not settled in the block that carried it, nor before the delay elapses.
    for _ in 0..params::SETTLE_BLOCKS - 1 {
        mine(chain, &miner, vec![]).expect("block");
    }
    assert!(chain.state().challenge(&f.id()).is_some(), "nothing settles before the delay elapses");

    mine(chain, &miner, vec![]).expect("the block that settles it");
    assert!(chain.state().challenge(&f.id()).is_none(), "the challenge was settled, not left to rot");
    (before, fee)
}

/// The fraud case. A finding whose predictions nobody trained for is struck from
/// the book, its payout clawed back, and the challenger made whole.
#[test]
fn a_fabricated_finding_is_struck_when_the_rerun_disagrees() {
    let cheat = key("cheat");
    let f = fabricated(cheat.address());
    let (mut chain, _task) = node_with(&f, PAID);
    let challenger = key("challenger");

    assert_eq!(chain.state().payout(&f.id()), PAID);
    let miner_before = chain.state().account(&cheat.address()).balance;

    let (before, fee) = challenge_and_run(&mut chain, &f, &challenger);

    assert!(chain.state().page(&f.id()).is_none(), "a finding that does not reproduce leaves the book");
    assert_eq!(chain.state().payout(&f.id()), 0, "its payout is struck too");
    assert_eq!(
        chain.state().account(&cheat.address()).balance,
        miner_before - PAID,
        "the payout is taken back from the miner that invented it"
    );
    // The stake returns along with the clawed-back payout; the only thing the
    // challenger is out is the fee for sending the transaction.
    let after = chain.state().account(&challenger.address()).balance;
    assert!(after > before, "catching a fabrication must pay: {before} -> {after}");
    assert_eq!(after, before + PAID - fee, "stake back, plus the payout it recovered, less the fee");
}

/// The honest case. A finding that re-runs correctly stands, and the challenger
/// pays for having doubted it — which is what stops challenges being free.
#[test]
fn a_genuine_finding_stands_and_the_challenger_pays_for_it() {
    let honest = key("honest");
    let f = genuine(honest.address());
    let (mut chain, _task) = node_with(&f, PAID);
    let challenger = key("challenger");
    let miner_before = chain.state().account(&honest.address()).balance;

    let (before, fee) = challenge_and_run(&mut chain, &f, &challenger);

    assert!(chain.state().page(&f.id()).is_some(), "a finding that reproduces keeps its page");
    assert_eq!(chain.state().payout(&f.id()), PAID, "and keeps what it was paid");
    assert_eq!(
        chain.state().account(&honest.address()).balance,
        miner_before + PAID,
        "the stake goes to the miner that was doubted"
    );
    let after = chain.state().account(&challenger.address()).balance;
    assert_eq!(after, before - PAID - fee, "the challenger forfeits the stake and the fee");
}

/// A node that cannot re-run a finding coming due must not apply the block.
///
/// Settling silently without the data, or skipping the settlement, would put
/// this node's state at odds with every peer that did settle — a fork nobody
/// would notice until the chains had already parted.
#[test]
fn a_node_without_the_data_refuses_the_block_rather_than_forking() {
    let cheat = key("cheat");
    let f = fabricated(cheat.address());
    let (mut chain, task) = node_with(&f, PAID);
    let challenger = key("challenger");
    let miner = key("blockminer").address();
    chain.state().credit(&challenger.address(), PAID + 10_000_000, 0, Reason::Genesis);

    let c = tx_paid(&challenger, 0, matter_core::TxKind::Challenge { finding_id: f.id(), stake: PAID });
    mine(&mut chain, &miner, vec![c]).expect("the challenge is accepted");

    // Lose the scored rows: the re-run needs them to check the predictions.
    chain.datasets_mut().forget(&task.scored_hash);

    for _ in 0..params::SETTLE_BLOCKS - 1 {
        mine(&mut chain, &miner, vec![]).expect("blocks before the delay elapses still apply");
    }
    let height = chain.state().height();
    let r = mine(&mut chain, &miner, vec![]);
    assert!(
        matches!(r, Err(matter_node::ChainErr::CannotSettle(_))),
        "a settlement it cannot compute must stop the block, got {r:?}"
    );
    assert_eq!(chain.state().height(), height, "and the block leaves nothing behind");
    assert!(chain.state().challenge(&f.id()).is_some(), "the challenge is still outstanding");
}

// ------------------------------------------------------------- joining fast
//
// These go through `ChainView::accept_block`, the path a block arrives on from a
// peer. `accept_own` skips it — it is for a block this node just mined and has
// therefore already trained — so a test driving `accept_own` would exercise none
// of the checks below. That distinction is exactly the one that hid three
// unreachable paths earlier today, so it is worth being explicit about.

use matter_p2p::chain::{ChainView, Reject};

/// A peer's block on the tip, trained honestly.
fn offer(chain: &mut NodeChain<MemKv>, miner: &Address) -> Result<(), Reject> {
    let b = build(chain, miner);
    chain.accept_block(b)
}

/// The same block, before it is offered, so a test can know its id or spoil it.
fn build(chain: &mut NodeChain<MemKv>, miner: &Address) -> Block {
    let (prev, height) = chain.state().tip().unwrap_or(([0u8; 32], 0));
    let height = height + 1;
    let task_id = chain.state().task(height / params::EPOCH_BLOCKS).map(|t| t.id()).unwrap_or([0u8; 32]);
    let difficulty = required_difficulty(&chain.state(), height);
    let nonce = 7u64;
    let nano = NanoSpec {
        task_id,
        seed: pot_seed(&prev, miner, nonce, &task_id),
        arch_id: ARCH_FP1024_H16,
        hparam_id: HP_CONSENSUS,
        data_hash: datasets().0.hash(),
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };
    // Trained for real, so the only thing a checkpoint changes is whether the
    // node bothers to check it.
    let w = train(&datasets().0, &nano, ARCH_FP1024_H16, HP_CONSENSUS).expect("trains");
    let header = BlockHeader {
        version: 1,
        prev,
        height,
        time_unix: NOW + height * 60,
        epoch: height / params::EPOCH_BLOCKS,
        task_id,
        miner: *miner,
        nonce,
        nano,
        weights_hash: w.hash(),
        tx_root: matter_core::tx_root(&[]),
        swarm_root: matter_core::swarm_root(&[]),
        target: target_from_difficulty(difficulty),
    };
    Block { header, txs: vec![], swarm: vec![] }
}

/// Below a trusted checkpoint, a block is applied without retraining.
///
/// This is what makes joining practical. Otherwise every block from genesis is
/// retrained, and the node must hold every dataset any task ever used to do it.
/// Here the data is thrown away entirely, which a full verifier cannot survive.
#[test]
fn below_a_checkpoint_a_block_needs_neither_training_nor_its_data() {
    let f = genuine(key("honest").address());
    let (mut chain, _task) = node_with(&f, PAID);
    let miner = key("blockminer").address();
    let (_, h) = chain.state().tip().unwrap_or(([0u8; 32], 0));

    // Keep a copy to rebuild from, then take the data away.
    let train_ds = datasets().0;
    chain.datasets_mut().forget(&train_ds.hash());
    assert!(
        matches!(offer(&mut chain, &miner), Err(Reject::Orphan)),
        "a full verifier cannot check a block whose data it does not hold"
    );
    assert_eq!(chain.state().height(), h);

    chain.set_assume_valid(Some(([0u8; 32], h + 100)));
    offer(&mut chain, &miner).expect("below the checkpoint, neither training nor data is needed");
    assert_eq!(chain.state().height(), h + 1);
}

/// A checkpoint says which history, not merely how far.
///
/// Skipping the training is a bargain about work, never about which chain this
/// is. If the block at the checkpoint height is not the one named, the honest
/// response is to refuse to advance rather than keep a history the operator
/// never asked for — otherwise "trust this block" would quietly mean "trust
/// whatever a peer sends up to this height".
#[test]
fn a_checkpoint_refuses_a_history_it_does_not_name() {
    let f = genuine(key("honest").address());
    let (mut chain, _task) = node_with(&f, PAID);
    let miner = key("blockminer").address();
    let (_, h) = chain.state().tip().unwrap_or(([0u8; 32], 0));

    chain.set_assume_valid(Some((seed("some other block"), h + 1)));
    let r = offer(&mut chain, &miner);
    assert!(
        matches!(&r, Err(Reject::Invalid(why)) if why.contains("assumed-valid")),
        "a different block at the checkpoint height must stop the sync, got {r:?}"
    );
    assert_eq!(chain.state().height(), h, "and nothing is kept");
}

/// A block *at* the checkpoint height is verified, not assumed.
///
/// The boundary is the whole of it. An off-by-one here — `<=` where `<` belongs
/// — would hand the checkpoint block itself to the trusted prefix, so the one
/// block whose id is being relied on to confirm every skipped ancestor would
/// never be checked. The id is named correctly here, so only the boundary is
/// under test: without the data it must still be refused.
#[test]
fn the_checkpoint_block_itself_is_verified() {
    let f = genuine(key("honest").address());
    let (mut chain, _task) = node_with(&f, PAID);
    let miner = key("blockminer").address();
    let (_, h) = chain.state().tip().unwrap_or(([0u8; 32], 0));

    // Name this very block, at its own height, so the id check passes and only
    // the boundary decides.
    let b = build(&mut chain, &miner);
    assert_eq!(b.header.height, h + 1);
    chain.set_assume_valid(Some((b.id(), h + 1)));
    chain.datasets_mut().forget(&datasets().0.hash());
    let r = chain.accept_block(b);
    assert!(
        matches!(r, Err(Reject::Orphan)),
        "the block the checkpoint names must itself be verified, got {r:?}"
    );
    assert_eq!(chain.state().height(), h, "so nothing is applied without the data");
}

/// Above the checkpoint, training is still checked.
#[test]
fn above_the_checkpoint_training_is_still_checked() {
    let f = genuine(key("honest").address());
    let (mut chain, _task) = node_with(&f, PAID);
    let miner = key("blockminer").address();
    let (_, h) = chain.state().tip().unwrap_or(([0u8; 32], 0));

    chain.set_assume_valid(Some(([0u8; 32], h)));
    chain.datasets_mut().forget(&datasets().0.hash());
    assert!(
        matches!(offer(&mut chain, &miner), Err(Reject::Orphan)),
        "above the checkpoint the block is verified, not assumed"
    );
    assert_eq!(chain.state().height(), h);
}

/// A checkpoint skips the training and nothing else.
///
/// The cheap checks cost a comparison each and rule out a block that could not
/// be real whatever retraining produced. Skipping them along with the training
/// would let a peer fill a trusting node's chain with headers that fail on their
/// own terms — claimed weights that do not meet the claimed target — which is
/// cheaper to send than to store.
#[test]
fn a_trusted_prefix_still_refuses_a_self_refuting_block() {
    let f = genuine(key("honest").address());
    let (mut chain, _task) = node_with(&f, PAID);
    let miner = key("blockminer").address();
    let (_, h) = chain.state().tip().unwrap_or(([0u8; 32], 0));
    chain.set_assume_valid(Some(([0u8; 32], h + 100)));

    // Weights that do not meet the block's own target.
    let mut b = build(&mut chain, &miner);
    b.header.target = [0u8; 32];
    let r = chain.accept_block(b);
    assert!(
        matches!(&r, Err(Reject::Invalid(why)) if why.contains("do not meet")),
        "a self-refuting block must be refused below a checkpoint too, got {r:?}"
    );

    // And a seed that is not the one this position forces.
    let mut b2 = build(&mut chain, &miner);
    b2.header.nano.seed = seed("not this position");
    let r2 = chain.accept_block(b2);
    assert!(
        matches!(&r2, Err(Reject::Invalid(why)) if why.contains("seed")),
        "a nano trained for another slot must be refused too, got {r2:?}"
    );
    assert_eq!(chain.state().height(), h, "and nothing is kept");
}
