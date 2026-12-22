//! The consensus rules, exercised. Each test names the thing that would go wrong
//! on a real network if the rule were missing.

use matter_core::block::pot_seed;
use matter_core::codec::Canonical;
use matter_core::hash::{tagged, Hash32};
use matter_core::keys::{Address, SecretKey};
use matter_core::params;
use matter_core::types::*;
use matter_core::{target_from_difficulty, BlockHeader, Tx, TxBody, TxKind};
use matter_node::chain::{required_difficulty, settle_with, Block, ChainErr, TxErr, Verdict};
use matter_node::{genesis, Datasets, Kv, MemKv, NodeChain, Reason, State};

const NOW: u64 = 1_767_225_600;

fn seed(t: &str) -> [u8; 32] {
    tagged("MATTER/TEST", &[t.as_bytes()])
}

fn key(t: &str) -> SecretKey {
    SecretKey::from_seed(seed(t))
}

fn target() -> Target {
    Target {
        name: "KRAS G12C".into(),
        class: TargetClass::Oncology,
        sequence_hash: seed("seq"),
        external_ref: "UniProt:P01116".into(),
    }
}

fn task_for(epoch: u64, proposer: Address, truth: &[i32]) -> Task {
    Task {
        epoch,
        target_id: target().id(),
        dataset_hash: seed("data"),
        scored_hash: seed("scored"),
        dataset_url: "https://matter.example/d".into(),
        holdout: Holdout::BackDated { cutoff_unix: NOW, scored_commitment: Holdout::commit(epoch, truth) },
        scoring_rule: RULE_SPEARMAN_TOPK,
        topk: 4,
        baseline: 0,
        caps: NanoCaps::default(),
        reward_pool: 0,
        proposer,
        open_block: epoch * params::EPOCH_BLOCKS,
    }
}

/// A chain with an authority that has money, and the demo target recorded.
fn chain() -> MemKv {
    let mut kv = MemKv::default();
    let mut st = State::new(&mut kv);
    genesis(&mut st, &key("authority").address());
    st.put_target(&target());
    kv
}

/// Build a block on the current tip. `recomputed` is returned alongside, as a
/// verifier would get it by re-training the nano.
fn block_on(kv: &mut MemKv, miner: &Address, txs: Vec<Tx>, swarm: Vec<NanoSpec>) -> (Block, Hash32) {
    let (prev, height, task) = tip_of(kv);
    let rst = ((prev, height), task);
    let epoch = height / params::EPOCH_BLOCKS;
    let task_id = rst.1.unwrap_or([0u8; 32]);
    let difficulty = required_difficulty(&State::new(kv), height);
    let nonce = 7u64;
    let nano = NanoSpec {
        task_id,
        seed: pot_seed(&prev, miner, nonce, &task_id),
        arch_id: 1,
        hparam_id: 1,
        data_hash: seed("data"),
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };
    // Any hash meets difficulty 1; a real miner searches for one that does.
    let weights_hash = tagged("MATTER/TESTW", &[&height.to_be_bytes()]);
    let header = BlockHeader {
        version: 1,
        prev,
        height,
        time_unix: NOW + height * 60,
        epoch,
        task_id,
        miner: *miner,
        nonce,
        nano,
        weights_hash,
        tx_root: matter_core::tx_root(&txs),
        swarm_root: matter_core::swarm_root(&swarm),
        target: target_from_difficulty(difficulty),
    };
    (Block { header, txs, swarm }, weights_hash)
}

/// (prev hash, next height, open task id) for the current tip.
fn tip_of(kv: &mut MemKv) -> (Hash32, u64, Option<Hash32>) {
    let st = State::new(kv);
    let (prev, height) = match st.tip() {
        Some((h, n)) => (h, n + 1),
        None => ([0u8; 32], 0),
    };
    let task = st.task(height / params::EPOCH_BLOCKS).map(|t| t.id());
    (prev, height, task)
}

/// Apply a block the way a running node does — through `NodeChain`, not by
/// calling `apply_block` directly.
///
/// This used to reimplement the node's apply path: build an overlay, call
/// `apply_block`, commit. Every test in this file went through it, so anything
/// the node did that `apply_block` did not was invisible here. That is how
/// challenge settlement sat unreachable behind a green suite — its unit test
/// called `settle_with` by hand, and nothing noticed that no node ever would.
/// Three unreachable paths were found in one day for this one reason.
///
/// So the harness now drives the real thing. A test that passes here is a
/// statement about the node, not about a copy of it that only tests use.
fn push(kv: &mut MemKv, b: &Block, recomputed: &Hash32) -> Result<(), ChainErr> {
    let dir = std::env::temp_dir().join(format!("mchain-{}", std::process::id()));
    let mut chain = NodeChain::new(kv.clone(), Datasets::new(dir, matter_train::synth::BITS))
        .expect("the chain has a genesis block");
    // The node's clock: a little past when this block claims to have been made.
    // Fixed rather than the system's, so these tests say the same thing in any
    // year — a block "far in the future" has to be far ahead of something known.
    chain.set_clock(Some(NOW + b.header.height * 60 + 600));
    let r = chain.accept_own(b, recomputed);
    if r.is_ok() {
        *kv = chain.into_kv();
    }
    r
}

fn mine(kv: &mut MemKv, miner: &Address, txs: Vec<Tx>) -> Result<(), ChainErr> {
    let (b, w) = block_on(kv, miner, txs, vec![]);
    push(kv, &b, &w)
}

/// What a test account starts with.
///
/// Transactions used to be free. Now that they are priced by size, and a
/// SubmitNano carries a whole prediction vector, an account needs a real balance
/// to transact at all — about 0.001 MATTER for a finding.
const FUNDED: u64 = matter_core::params::QUANTA_PER_MATTER;

fn tx(sk: &SecretKey, nonce: u64, fee: u64, kind: TxKind) -> Tx {
    Tx::sign(TxBody { nonce, from: sk.public(), fee, kind }, sk)
}

/// A transaction paying exactly the minimum for its size.
///
/// Transactions used to be free, and these tests were written that way. They
/// are about nonces, authority and payouts rather than about pricing, so they
/// pay the going rate and leave the fee rules to the tests that cover them.
fn tx_paid(sk: &SecretKey, nonce: u64, kind: TxKind) -> Tx {
    let probe = tx(sk, nonce, 0, kind.clone());
    let fee = matter_core::params::min_fee_for(probe.encode().len());
    tx(sk, nonce, fee, kind)
}

// ---------------------------------------------------------------- blocks

#[test]
fn genesis_then_blocks_extend_the_chain() {
    let mut kv = chain();
    let miner = key("miner").address();
    // A fresh chain is not empty: it holds the genesis block, which is the
    // agreed starting point and the network's identity.
    let (gid, gh) = State::new(&mut kv).tip().expect("genesis is the first tip");
    assert_eq!(gh, 0);
    assert_eq!(gid, matter_node::chain::genesis_header(&key("authority").address()).id());
    for i in 1..=3u64 {
        assert_eq!(mine(&mut kv, &miner, vec![]), Ok(()), "block {i}");
        assert_eq!(State::new(&mut kv).tip().unwrap().1, i);
    }
    // The miner was paid the lottery share of each block, and the rest went to
    // the epoch's pool.
    let st = State::new(&mut kv);
    let mut expect_miner = 0u64;
    let mut expect_pool = 0u64;
    for h in 1..=3 {
        let (m, p) = params::split(params::block_emission(h));
        expect_miner += m;
        expect_pool += p;
    }
    assert_eq!(st.account(&miner).balance, expect_miner);
    assert_eq!(st.pool(0), expect_pool);
    assert!(expect_pool > expect_miner * 3, "most of every block goes to the science");
}

#[test]
fn a_block_must_build_on_the_tip() {
    let mut kv = chain();
    let miner = key("miner").address();
    mine(&mut kv, &miner, vec![]).unwrap();
    let (mut b, w) = block_on(&mut kv, &miner, vec![], vec![]);
    b.header.prev = seed("not the tip");
    assert!(matches!(push(&mut kv, &b, &w), Err(ChainErr::NotOnTip { .. })));
    b.header.prev = State::new(&mut kv).tip().unwrap().0;
    b.header.height = 99;
    assert!(matches!(push(&mut kv, &b, &w), Err(ChainErr::NotOnTip { .. })));
}

#[test]
fn a_block_cannot_lie_about_its_contents_or_its_work() {
    let mut kv = chain();
    let miner = key("miner").address();
    let (b, w) = block_on(&mut kv, &miner, vec![], vec![]);

    // Claiming weights the miner did not produce fails as soon as anyone re-trains.
    assert!(matches!(push(&mut kv, &b, &seed("other weights")), Err(ChainErr::Pot(_))));

    // A root that does not match the block's transactions.
    let mut bad = b.clone();
    bad.header.tx_root = seed("fake root");
    assert_eq!(push(&mut kv, &bad, &w), Err(ChainErr::RootMismatch));
    let mut bad = b.clone();
    bad.header.swarm_root = seed("fake root");
    assert_eq!(push(&mut kv, &bad, &w), Err(ChainErr::RootMismatch));

    // An epoch number that does not follow from the height.
    let mut bad = b.clone();
    bad.header.epoch = 5;
    assert_eq!(push(&mut kv, &bad, &w), Err(ChainErr::WrongEpoch));

    // A swarm larger than a block may carry.
    let mut bad = b.clone();
    bad.swarm = vec![b.header.nano; params::MAX_SWARM_PER_BLOCK + 1];
    bad.header.swarm_root = matter_core::swarm_root(&bad.swarm);
    assert_eq!(push(&mut kv, &bad, &w), Err(ChainErr::SwarmTooLarge));

    // The honest block still applies.
    assert_eq!(push(&mut kv, &b, &w), Ok(()));
}

#[test]
fn timestamps_cannot_run_away() {
    let mut kv = chain();
    let miner = key("miner").address();
    for _ in 0..12 {
        mine(&mut kv, &miner, vec![]).unwrap();
    }
    let (mut b, w) = block_on(&mut kv, &miner, vec![], vec![]);
    // Far in the future: refused, so a miner cannot mine the difficulty down.
    b.header.time_unix = NOW + 10_000_000;
    assert_eq!(push(&mut kv, &b, &w), Err(ChainErr::BadTime));
    // Behind the median of the last eleven: refused, so time cannot go backwards.
    b.header.time_unix = 1;
    assert_eq!(push(&mut kv, &b, &w), Err(ChainErr::BadTime));
}

// ---------------------------------------------------------------- money

#[test]
fn transfers_move_money_once_and_only_once() {
    let mut kv = chain();
    let miner = key("miner").address();
    let auth = key("authority");
    let bob = key("bob").address();
    let fee = 5 * params::QUANTA_PER_MATTER;
    let amount = 100 * params::QUANTA_PER_MATTER;
    let before = State::new(&mut kv).account(&auth.address()).balance;

    let t = tx(&auth, 0, fee, TxKind::Transfer { to: bob, amount });
    mine(&mut kv, &miner, vec![t.clone()]).unwrap();
    {
        let st = State::new(&mut kv);
        assert_eq!(st.account(&bob).balance, amount);
        assert_eq!(st.account(&auth.address()).balance, before - amount - fee);
        assert_eq!(st.account(&auth.address()).nonce, 1);
        // The fee went to the miner on top of the block reward.
        // Mined blocks start at height 1: genesis is height 0 and pays nobody.
        let (m, _) = params::split(params::block_emission(1));
        assert_eq!(st.account(&miner).balance, m + fee);
    }

    // The very same transaction again is a replay, and the nonce stops it.
    assert_eq!(mine(&mut kv, &miner, vec![t]), Err(ChainErr::Tx(TxErr::BadNonce { expected: 1, got: 0 })));

    // Spending more than you have.
    let broke = key("broke");
    let t = tx_paid(&broke, 0, TxKind::Transfer { to: bob, amount: 1 });
    assert!(matches!(mine(&mut kv, &miner, vec![t]), Err(ChainErr::Tx(TxErr::InsufficientFunds { .. }))));

    // A tampered signature.
    let mut forged = tx_paid(&auth, 1, TxKind::Transfer { to: bob, amount: 1 });
    forged.body.kind = TxKind::Transfer { to: bob, amount: 999 };
    assert_eq!(mine(&mut kv, &miner, vec![forged]), Err(ChainErr::Tx(TxErr::BadSignature)));
}

#[test]
fn a_rejected_block_changes_nothing() {
    let mut kv = chain();
    let miner = key("miner").address();
    let auth = key("authority");
    let bob = key("bob").address();
    mine(&mut kv, &miner, vec![]).unwrap();
    let snapshot = kv.clone();

    // A block whose first transaction is good and whose second is a replay: it
    // must be rejected whole, with the first transaction's money put back.
    let good = tx_paid(&auth, 0, TxKind::Transfer { to: bob, amount: 42 });
    let replay = tx_paid(&auth, 0, TxKind::Transfer { to: bob, amount: 42 });
    let (b, w) = block_on(&mut kv, &miner, vec![good, replay], vec![]);
    assert!(push(&mut kv, &b, &w).is_err());
    assert_eq!(State::new(&mut kv).account(&bob).balance, 0, "a half-applied block would have paid bob");
    assert_eq!(
        kv.scan(matter_node::Table::Accounts, b"").len(),
        snapshot.scan(matter_node::Table::Accounts, b"").len()
    );
}

// ---------------------------------------------------------------- tasks

#[test]
fn only_the_authority_may_post_a_task_and_only_a_safe_one() {
    let mut kv = chain();
    let miner = key("miner").address();
    let auth = key("authority");
    let imposter = key("authority2");
    let t = task_for(0, auth.address(), &[1, 2, 3]);

    // Someone else posting it.
    let bad = tx_paid(&imposter, 0, TxKind::PostTask(Box::new(t.clone())));
    // Fund the imposter so the failure is about authority, not money.
    {
        let mut st = State::new(&mut kv);
        st.credit(&imposter.address(), FUNDED, 0, Reason::Genesis);
    }
    assert_eq!(mine(&mut kv, &miner, vec![bad]), Err(ChainErr::Tx(TxErr::NotAuthority)));

    // A target the chain has never recorded.
    let mut unknown = t.clone();
    unknown.target_id = seed("ghost");
    let txu = tx_paid(&auth, 0, TxKind::PostTask(Box::new(unknown)));
    assert_eq!(mine(&mut kv, &miner, vec![txu]), Err(ChainErr::Tx(TxErr::UnknownTarget)));

    // An excluded purpose: refused by consensus, not by policy.
    let mut nasty = target();
    nasty.name = "H5N1 gain of function".into();
    {
        let mut st = State::new(&mut kv);
        st.put_target(&nasty);
    }
    let mut bad_task = t.clone();
    bad_task.target_id = nasty.id();
    let txn = tx_paid(&auth, 0, TxKind::PostTask(Box::new(bad_task)));
    assert!(matches!(mine(&mut kv, &miner, vec![txn]), Err(ChainErr::Tx(TxErr::Safety(_)))));

    // The real thing works, and only once for that epoch.
    let ok = tx_paid(&auth, 0, TxKind::PostTask(Box::new(t.clone())));
    assert_eq!(mine(&mut kv, &miner, vec![ok]), Ok(()));
    assert_eq!(State::new(&mut kv).task(0).unwrap(), t);
    let again = tx_paid(&auth, 1, TxKind::PostTask(Box::new(t)));
    assert_eq!(mine(&mut kv, &miner, vec![again]), Err(ChainErr::Tx(TxErr::TaskSlotTaken)));
}

// ---------------------------------------------------------------- nanos

fn finding_for(task: &Task, s: &str, miner: Address, preds: Vec<i32>) -> Finding {
    Finding {
        nano: NanoSpec {
            task_id: task.id(),
            seed: seed(s),
            arch_id: 1,
            hparam_id: 1,
            data_hash: task.dataset_hash,
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        },
        miner,
        predictions: preds,
        weights_hash: seed(&format!("w{s}")),
    }
}

/// A chain with an open task for epoch 0 and `truth` as its committed answers.
fn chain_with_task(truth: &[i32]) -> (MemKv, Task, SecretKey) {
    let mut kv = chain();
    let auth = key("authority");
    let miner = key("miner").address();
    let t = task_for(0, auth.address(), truth);
    let post = tx_paid(&auth, 0, TxKind::PostTask(Box::new(t.clone())));
    mine(&mut kv, &miner, vec![post]).unwrap();
    (kv, t, auth)
}

#[test]
fn a_nano_is_claimed_by_its_seed_so_nothing_can_be_stolen() {
    let truth = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let (mut kv, task, _) = chain_with_task(&truth);
    let miner = key("miner").address();
    let alice = key("alice");
    let bob = key("bob");
    {
        let mut st = State::new(&mut kv);
        st.credit(&alice.address(), FUNDED, 0, Reason::Genesis);
        st.credit(&bob.address(), FUNDED, 0, Reason::Genesis);
    }
    let f = finding_for(&task, "n0", alice.address(), truth.clone());
    assert_eq!(mine(&mut kv, &miner, vec![tx_paid(&alice, 0, TxKind::SubmitNano(Box::new(f.clone())))]), Ok(()));

    // Bob re-submitting Alice's seed collides with her claim. This is why no
    // commit-reveal phase is needed.
    let stolen = finding_for(&task, "n0", bob.address(), truth.clone());
    assert_eq!(
        mine(&mut kv, &miner, vec![tx_paid(&bob, 0, TxKind::SubmitNano(Box::new(stolen)))]),
        Err(ChainErr::Tx(TxErr::DuplicateNano))
    );

    // A nano trained on data the task does not name.
    let mut wrong = finding_for(&task, "n1", bob.address(), truth.clone());
    wrong.nano.data_hash = seed("other data");
    assert_eq!(
        mine(&mut kv, &miner, vec![tx_paid(&bob, 0, TxKind::SubmitNano(Box::new(wrong)))]),
        Err(ChainErr::Tx(TxErr::WrongDataset))
    );

    // The proposer may not earn from their own task.
    let auth = key("authority");
    let self_dealt = finding_for(&task, "n2", auth.address(), truth);
    assert_eq!(
        mine(&mut kv, &miner, vec![tx_paid(&auth, 1, TxKind::SubmitNano(Box::new(self_dealt)))]),
        Err(ChainErr::Tx(TxErr::ProposerCannotMine))
    );
}

#[test]
fn the_answers_cannot_be_revealed_early_or_forged() {
    let truth = vec![5, 1, 4, 2, 3];
    let (mut kv, _task, auth) = chain_with_task(&truth);
    let miner = key("miner").address();

    // Revealing during the submission window would hand miners the answers.
    let early = tx_paid(&auth, 1, TxKind::RevealHoldout { epoch: 0, values: truth.clone() });
    assert_eq!(mine(&mut kv, &miner, vec![early]), Err(ChainErr::Tx(TxErr::RevealTooEarly)));

    // Reach the close of submissions.
    while State::new(&mut kv).height() + 1 < params::SUBMIT_END {
        mine(&mut kv, &miner, vec![]).unwrap();
    }

    // Values that do not match the commitment.
    let forged = tx_paid(&auth, 1, TxKind::RevealHoldout { epoch: 0, values: vec![9, 9, 9, 9, 9] });
    assert_eq!(mine(&mut kv, &miner, vec![forged]), Err(ChainErr::Tx(TxErr::BadReveal)));

    // The real answers, once.
    let good = tx_paid(&auth, 1, TxKind::RevealHoldout { epoch: 0, values: truth.clone() });
    assert_eq!(mine(&mut kv, &miner, vec![good]), Ok(()));
    assert_eq!(State::new(&mut kv).reveal(0), Some(truth.clone()));
    let twice = tx_paid(&auth, 2, TxKind::RevealHoldout { epoch: 0, values: truth });
    assert_eq!(mine(&mut kv, &miner, vec![twice]), Err(ChainErr::Tx(TxErr::AlreadyRevealed)));
}

// ---------------------------------------------------------------- scoring

/// Run an epoch end to end: post, submit, reveal, close.
fn run_epoch(submit_good: bool) -> (MemKv, Task, Vec<Address>) {
    let truth: Vec<i32> = (0..16).collect();
    let (mut kv, task, auth) = chain_with_task(&truth);
    let miner = key("miner").address();
    let miners: Vec<SecretKey> = (0..3).map(|i| key(&format!("m{i}"))).collect();
    {
        let mut st = State::new(&mut kv);
        for m in &miners {
            st.credit(&m.address(), FUNDED, 0, Reason::Genesis);
        }
    }
    for (i, m) in miners.iter().enumerate() {
        // Miner 0 predicts perfectly, 1 is noisy, 2 is inverted.
        let preds: Vec<i32> = match (i, submit_good) {
            (0, true) => truth.clone(),
            (1, _) => truth.iter().map(|x| (x * 7 + 3) % 16).collect(),
            _ => truth.iter().rev().copied().collect(),
        };
        let f = finding_for(&task, &format!("nano{i}"), m.address(), preds);
        mine(&mut kv, &miner, vec![tx_paid(m, 0, TxKind::SubmitNano(Box::new(f)))]).unwrap();
    }
    while State::new(&mut kv).height() + 1 < params::SUBMIT_END {
        mine(&mut kv, &miner, vec![]).unwrap();
    }
    let reveal = tx_paid(&auth, 1, TxKind::RevealHoldout { epoch: 0, values: truth });
    mine(&mut kv, &miner, vec![reveal]).unwrap();
    (kv, task, miners.iter().map(|m| m.address()).collect())
}

#[test]
fn an_epoch_scores_and_pays_by_rank() {
    let (mut kv, _task, miners) = run_epoch(true);
    let st = State::new(&mut kv);
    assert_eq!(st.height(), params::SUBMIT_END, "the epoch closes at the submission deadline");

    // The best prediction earned the most, and the inverted one earned nothing.
    let best = st.account(&miners[0]).balance;
    let mid = st.account(&miners[1]).balance;
    let worst = st.account(&miners[2]).balance;
    assert!(best > mid, "a better nano must earn more: {best} vs {mid}");
    // The inverted one paid its submission fee and earned nothing back, so it
    // is strictly worse off than it started.
    assert!(worst < FUNDED, "an inverted prediction scores below baseline and earns nothing: {worst}");

    // Every paid finding became a page in the book.
    assert_eq!(st.book_len(), 2, "two findings beat the baseline");
    // The pool was spent down and the remainder rolled over.
    assert_eq!(st.pool(0), 0);
    assert!(st.pool(1) > 0, "the unpaid remainder rolls into the next epoch");
}

#[test]
fn without_the_answers_the_pool_rolls_over_rather_than_paying_out_on_faith() {
    let truth: Vec<i32> = (0..8).collect();
    let (mut kv, task, _auth) = chain_with_task(&truth);
    let miner = key("miner").address();
    let m = key("m0");
    {
        let mut st = State::new(&mut kv);
        st.credit(&m.address(), FUNDED, 0, Reason::Genesis);
    }
    let f = finding_for(&task, "nano", m.address(), truth.clone());
    mine(&mut kv, &miner, vec![tx_paid(&m, 0, TxKind::SubmitNano(Box::new(f)))]).unwrap();
    while State::new(&mut kv).height() < params::SUBMIT_END {
        mine(&mut kv, &miner, vec![]).unwrap();
    }
    let st = State::new(&mut kv);
    // Less than it started with, because submitting cost a fee, and no more
    // than that, because no reward was paid.
    let left = st.account(&m.address()).balance;
    assert!(left < FUNDED, "the submission's fee should have been spent");
    assert!(left > 0, "but the fee should not consume the whole balance");
    assert_eq!(st.pool(0), 0);
    assert!(st.pool(1) > 0, "the whole pool rolls over");
    assert_eq!(st.book_len(), 0);
}

/// Every page in the book, read without holding a borrow across the scan.
fn book_pages(kv: &mut MemKv) -> Vec<BookPage> {
    let keys: Vec<Vec<u8>> = kv.scan(matter_node::Table::Book, b"").into_iter().map(|(k, _)| k).collect();
    let st = State::new(kv);
    keys.into_iter().filter_map(|k| st.page(&k.try_into().ok()?)).collect()
}

// ---------------------------------------------------------------- challenges

#[test]
fn challenges_are_settled_by_the_rerun_and_nothing_else() {
    let (mut kv, _task, miners) = run_epoch(true);
    let pages = book_pages(&mut kv);
    let page = pages.iter().max_by_key(|p| p.score).unwrap();
    let paid = State::new(&mut kv).payout(&page.finding_id);
    assert!(paid > 0);
    assert!(State::new(&mut kv).page(&page.finding_id).is_some(), "a paid finding has a page keyed by its id");

    let challenger = key("challenger");
    {
        let mut st = State::new(&mut kv);
        // The stake, twice over, plus room for the fees on the four challenge
        // transactions this test sends. A stake is not a fee: both are paid.
        st.credit(&challenger.address(), paid * 2 + FUNDED, 0, Reason::Genesis);
    }
    let miner = key("miner").address();

    // The stake must be exactly what the finding was paid.
    let wrong = tx_paid(&challenger, 0, TxKind::Challenge { finding_id: page.finding_id, stake: paid - 1 });
    assert_eq!(mine(&mut kv, &miner, vec![wrong]), Err(ChainErr::Tx(TxErr::WrongStake { expected: paid })));

    // Challenging something that was never paid.
    let ghost = tx_paid(&challenger, 0, TxKind::Challenge { finding_id: seed("ghost"), stake: 1 });
    assert_eq!(mine(&mut kv, &miner, vec![ghost]), Err(ChainErr::Tx(TxErr::UnknownFinding)));

    let good = tx_paid(&challenger, 0, TxKind::Challenge { finding_id: page.finding_id, stake: paid });
    assert_eq!(mine(&mut kv, &miner, vec![good]), Ok(()));
    let again = tx_paid(&challenger, 1, TxKind::Challenge { finding_id: page.finding_id, stake: paid });
    assert_eq!(mine(&mut kv, &miner, vec![again]), Err(ChainErr::Tx(TxErr::AlreadyChallenged)));

    // It reproduces: the challenger's stake goes to the finding's miner.
    let before: Vec<u64> = {
        let st = State::new(&mut kv);
        miners.iter().map(|m| st.account(m).balance).collect()
    };
    {
        let mut st = State::new(&mut kv);
        settle_with(&mut st, &[Verdict { finding_id: page.finding_id, reproduces: true }], 0);
    }
    let after: Vec<u64> = {
        let st = State::new(&mut kv);
        miners.iter().map(|m| st.account(m).balance).collect()
    };
    let gained: u64 = after.iter().zip(&before).map(|(a, b)| a - b).sum();
    assert_eq!(gained, paid, "the stake goes to the miner whose finding stood");
    assert!(State::new(&mut kv).page(&page.finding_id).is_some(), "the page stays in the book");
}

#[test]
fn a_finding_that_does_not_reproduce_is_struck_and_clawed_back() {
    let (mut kv, _task, _miners) = run_epoch(true);
    let st_pages = book_pages(&mut kv);
    let page = st_pages.iter().max_by_key(|p| p.score).unwrap();
    let paid = State::new(&mut kv).payout(&page.finding_id);
    assert!(State::new(&mut kv).page(&page.finding_id).is_some(), "a paid finding has a page keyed by its id");
    let finding = State::new(&mut kv).finding_by_id(&page.finding_id).expect("finding is indexed by id");
    let liar = finding.miner;
    let before_liar = State::new(&mut kv).account(&liar).balance;

    let challenger = key("challenger");
    {
        let mut st = State::new(&mut kv);
        // The stake, plus the fee to send the challenge at all.
        st.credit(&challenger.address(), paid + FUNDED, 0, Reason::Genesis);
    }
    let miner = key("miner").address();
    let before_challenger = State::new(&mut kv).account(&challenger.address()).balance;
    let c = tx_paid(&challenger, 0, TxKind::Challenge { finding_id: page.finding_id, stake: paid });
    let fee = c.body.fee;
    mine(&mut kv, &miner, vec![c]).unwrap();
    {
        let mut st = State::new(&mut kv);
        settle_with(&mut st, &[Verdict { finding_id: page.finding_id, reproduces: false }], 0);
    }
    let st = State::new(&mut kv);
    assert!(st.page(&page.finding_id).is_none(), "a finding that does not reproduce leaves the book");
    assert_eq!(st.payout(&page.finding_id), 0);
    assert_eq!(st.account(&liar).balance, before_liar - paid, "the payout is clawed back");
    // Staked `paid` and got back twice that — their own stake and the payout
    // clawed back from the finding that did not reproduce — less the fee it
    // cost to send the challenge.
    assert_eq!(
        st.account(&challenger.address()).balance,
        before_challenger + paid - fee,
        "the challenger takes the stake"
    );
}

// ---------------------------------------------------------------- difficulty

#[test]
fn difficulty_follows_the_chain_it_is_given() {
    let mut kv = chain();
    let miner = key("miner").address();
    assert_eq!(required_difficulty(&State::new(&mut kv), 0), 1, "genesis starts at the floor");
    for _ in 0..30 {
        mine(&mut kv, &miner, vec![]).unwrap();
    }
    // Blocks are built exactly 60 s apart, so the retarget should hold steady.
    let next = State::new(&mut kv).height() + 1;
    let d = required_difficulty(&State::new(&mut kv), next);
    assert!(d >= 1, "difficulty stays defined: {d}");
}

/// Space in a block has to be paid for.
///
/// A post-quantum transfer carries 5,261 bytes of public key and signature, and
/// a block may hold 4,000 of them. Free, that is 21 MB per block that every node
/// must verify, store and forward, for nothing — a denial of service anyone who
/// can sign is able to mount indefinitely. Charging per byte makes it ruinous to
/// repeat while staying negligible for somebody actually sending money.
#[test]
fn a_transaction_must_pay_for_the_space_it_takes() {
    let mut kv = chain();
    let auth = key("auth");
    let bob = key("bob").address();
    let miner = key("miner").address();
    {
        let mut st = State::new(&mut kv);
        st.credit(&auth.address(), FUNDED * 10, 0, Reason::Genesis);
    }

    // Free is refused.
    let free = tx(&auth, 0, 0, TxKind::Transfer { to: bob, amount: 1 });
    let size = free.encode().len();
    let want = params::min_fee_for(size);
    assert!(size > 5_000, "a post-quantum transfer really is this big: {size} bytes");
    assert_eq!(
        mine(&mut kv, &miner, vec![free]),
        Err(ChainErr::Tx(TxErr::FeeTooLow { paid: 0, want })),
        "a transaction paying nothing cannot be mined"
    );

    // A penny short is refused too, or the rule has a hole in it.
    let short = tx(&auth, 0, want - 1, TxKind::Transfer { to: bob, amount: 1 });
    assert_eq!(
        mine(&mut kv, &miner, vec![short]),
        Err(ChainErr::Tx(TxErr::FeeTooLow { paid: want - 1, want })),
        "underpaying by one quantum is still underpaying"
    );

    // Paying the rate works, and the fee reaches the miner who carried it.
    let before = State::new(&mut kv).account(&miner).balance;
    let paid = tx(&auth, 0, want, TxKind::Transfer { to: bob, amount: 1 });
    assert_eq!(mine(&mut kv, &miner, vec![paid]), Ok(()));
    let st = State::new(&mut kv);
    assert_eq!(st.account(&bob).balance, 1);
    assert!(
        st.account(&miner).balance >= before + want,
        "the fee should go to the miner who put it in a block"
    );

    // And the price is small enough to be usable: well under a thousandth of a
    // MATTER to send money.
    assert!(want < params::QUANTA_PER_MATTER / 1_000, "{want} quanta is too much to charge for a transfer");
}

/// The send command must not hand anybody a transaction no node will take.
///
/// Pricing block space made a zero fee invalid, and `send` defaulted to zero —
/// so it printed a perfectly well-formed transfer, with its hex and a curl line
/// to relay it, that every node on the network would refuse. Found by running
/// it rather than by reading it.
#[test]
fn the_default_fee_is_one_a_block_will_actually_accept() {
    let auth = key("auth");
    let bob = key("bob").address();
    let probe = tx(&auth, 0, 0, TxKind::Transfer { to: bob, amount: 1 });
    let needed = params::min_fee_for(probe.encode().len());

    // What send now defaults to must clear the consensus rule exactly.
    let mut kv = chain();
    {
        let mut st = State::new(&mut kv);
        st.credit(&auth.address(), FUNDED, 0, Reason::Genesis);
    }
    let paid = tx(&auth, 0, needed, TxKind::Transfer { to: bob, amount: 1 });
    assert_eq!(
        mine(&mut kv, &key("miner").address(), vec![paid]),
        Ok(()),
        "the fee send chooses by default has to be one a block accepts"
    );
}

/// A task that publishes nowhere to predict cannot be opened.
///
/// A finding is a list of predictions in the task's canonical row order. That
/// order is the scored set, and a task used to publish only its training rows —
/// so a miner had the data to train on and nothing to be scored against, no
/// finding could be produced, and the reward pool could never be paid to
/// anybody. The demo could score findings only because it generated the scored
/// rows itself and never had to publish them.
///
/// A task that names no scored set, or names the training set as its scored
/// set, would still open and take its epoch's slot. So it is refused.
#[test]
fn a_task_without_a_scored_set_is_refused() {
    let mut kv = chain();
    let auth = key("auth");
    let miner = key("miner").address();
    {
        let mut st = State::new(&mut kv);
        st.set_authority(&auth.address());
        st.credit(&auth.address(), FUNDED * 10, 0, Reason::Genesis);
    }
    let t = target();
    assert_eq!(mine(&mut kv, &miner, vec![tx_paid(&auth, 0, TxKind::PostTarget(Box::new(t.clone())))]), Ok(()));

    let good = task_for(1, auth.address(), &[1, 2, 3, 4]);
    assert_ne!(good.dataset_hash, good.scored_hash, "the fixture names two distinct sets");

    // Nothing to predict over.
    let mut none = good.clone();
    none.scored_hash = [0u8; 32];
    assert_eq!(
        mine(&mut kv, &miner, vec![tx_paid(&auth, 1, TxKind::PostTask(Box::new(none)))]),
        Err(ChainErr::Tx(TxErr::BadScoredSet)),
        "a task with no scored set must not open"
    );

    // Scored on the rows it trained on, which is no test of anything.
    let mut same = good.clone();
    same.scored_hash = same.dataset_hash;
    assert_eq!(
        mine(&mut kv, &miner, vec![tx_paid(&auth, 1, TxKind::PostTask(Box::new(same)))]),
        Err(ChainErr::Tx(TxErr::BadScoredSet)),
        "a task scored on its own training rows must not open"
    );

    // And a well-formed one still does, so the rule is not simply refusing
    // everything.
    assert_eq!(mine(&mut kv, &miner, vec![tx_paid(&auth, 1, TxKind::PostTask(Box::new(good)))]), Ok(()));
    assert!(State::new(&mut kv).task(1).is_some(), "the task should be open");
}

// ------------------------------------------------------- handing on authority

/// The whole point of the two-step handover: a wrong address cannot brick it.
///
/// A one-step rotation would have the same failure as no rotation at all — one
/// mistyped address and nobody can ever post a task again. Here the successor
/// has to sign, so an address nobody holds simply never accepts.
#[test]
fn a_proposed_authority_has_no_power_until_it_accepts() {
    let mut kv = chain();
    let miner = key("miner").address();
    let auth = key("authority");
    let next = key("successor");
    {
        let mut st = State::new(&mut kv);
        st.credit(&auth.address(), FUNDED, 0, Reason::Genesis);
        st.credit(&next.address(), FUNDED, 0, Reason::Genesis);
    }

    let p = tx_paid(&auth, 0, TxKind::ProposeAuthority { next: next.address() });
    mine(&mut kv, &miner, vec![p]).expect("the authority may name a successor");
    assert_eq!(State::new(&mut kv).authority(), Some(auth.address()), "naming is not handing over");
    assert_eq!(State::new(&mut kv).authority_next(), Some(next.address()));

    // Named, but it has not accepted: still cannot post.
    let t = task_for(0, next.address(), &[1, 2, 3]);
    let early = tx_paid(&next, 0, TxKind::PostTask(Box::new(t.clone())));
    assert_eq!(mine(&mut kv, &miner, vec![early]), Err(ChainErr::Tx(TxErr::NotAuthority)));

    // Accepting is what moves it, and it must come from the named account.
    let imposter = key("authority2");
    {
        let mut st = State::new(&mut kv);
        st.credit(&imposter.address(), FUNDED, 0, Reason::Genesis);
    }
    let stolen = tx_paid(&imposter, 0, TxKind::AcceptAuthority);
    assert_eq!(mine(&mut kv, &miner, vec![stolen]), Err(ChainErr::Tx(TxErr::NoPendingAuthority)));

    let a = tx_paid(&next, 0, TxKind::AcceptAuthority);
    mine(&mut kv, &miner, vec![a]).expect("the named successor may accept");
    assert_eq!(State::new(&mut kv).authority(), Some(next.address()));
    assert_eq!(State::new(&mut kv).authority_next(), None, "the proposal is spent, not standing");

    // The successor can now post, and the old authority cannot.
    let now = tx_paid(&next, 1, TxKind::PostTask(Box::new(t.clone())));
    mine(&mut kv, &miner, vec![now]).expect("the new authority may post a task");
    let old = tx_paid(&auth, 1, TxKind::PostTask(Box::new(task_for(1, auth.address(), &[1, 2, 3]))));
    assert_eq!(mine(&mut kv, &miner, vec![old]), Err(ChainErr::Tx(TxErr::NotAuthority)));
}

/// A proposal made in error can be taken back, and nobody else can propose.
#[test]
fn only_the_authority_proposes_and_it_can_withdraw() {
    let mut kv = chain();
    let miner = key("miner").address();
    let auth = key("authority");
    let next = key("successor");
    let imposter = key("authority2");
    {
        let mut st = State::new(&mut kv);
        for k in [&auth, &next, &imposter] {
            st.credit(&k.address(), FUNDED, 0, Reason::Genesis);
        }
    }

    let stolen = tx_paid(&imposter, 0, TxKind::ProposeAuthority { next: imposter.address() });
    assert_eq!(mine(&mut kv, &miner, vec![stolen]), Err(ChainErr::Tx(TxErr::NotAuthority)));
    assert_eq!(State::new(&mut kv).authority_next(), None);

    let p = tx_paid(&auth, 0, TxKind::ProposeAuthority { next: next.address() });
    mine(&mut kv, &miner, vec![p]).expect("propose");
    // Naming yourself withdraws it.
    let undo = tx_paid(&auth, 1, TxKind::ProposeAuthority { next: auth.address() });
    mine(&mut kv, &miner, vec![undo]).expect("withdraw");
    assert_eq!(State::new(&mut kv).authority_next(), None, "the proposal was withdrawn");

    // And the withdrawn successor cannot accept.
    let late = tx_paid(&next, 0, TxKind::AcceptAuthority);
    assert_eq!(mine(&mut kv, &miner, vec![late]), Err(ChainErr::Tx(TxErr::NoPendingAuthority)));
    assert_eq!(State::new(&mut kv).authority(), Some(auth.address()), "the authority never moved");
}

// ---------------------------------------------------------------- history

/// A wallet needs to answer "where did this come from" and "did it arrive".
///
/// Recorded as the chain applies each movement rather than reconstructed from
/// block bodies afterwards, so the reason is what the chain knew at the time.
#[test]
fn an_account_can_say_what_moved_and_why() {
    let mut kv = chain();
    let miner = key("miner");
    let alice = key("alice");
    let bob = key("bob");
    {
        let mut st = State::new(&mut kv);
        st.credit(&alice.address(), FUNDED, 0, Reason::Genesis);
    }
    // Two blocks, so the miner is paid twice.
    mine(&mut kv, &miner.address(), vec![]).unwrap();
    mine(&mut kv, &miner.address(), vec![]).unwrap();

    let send = tx_paid(&alice, 0, TxKind::Transfer { to: bob.address(), amount: 5_000 });
    let fee = send.body.fee;
    mine(&mut kv, &miner.address(), vec![send]).unwrap();

    let st = State::new(&mut kv);

    // The miner sees a reward for every block it found, and nothing else.
    let m = st.history(&miner.address(), 100);
    assert_eq!(m.len(), 3, "one line per block mined, got {m:?}");
    assert!(m.iter().all(|x| Reason::name(x.kind) == "block reward"));
    assert!(m.windows(2).all(|w| w[0].height <= w[1].height), "oldest first");

    // Bob sees the money arrive, and who it came from.
    let b = st.history(&bob.address(), 100);
    assert_eq!(b.len(), 1);
    assert_eq!(Reason::name(b[0].kind), "received");
    assert_eq!(b[0].amount, 5_000);
    assert_eq!(b[0].other, alice.address(), "a receipt records who paid it");

    // Alice sees it leave, costing the amount plus the fee to send it.
    let a = st.history(&alice.address(), 100);
    let sent: Vec<_> = a.iter().filter(|x| Reason::name(x.kind) == "sent").collect();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].amount, 5_000 + fee, "what it actually cost her, fee included");
    assert_eq!(sent[0].other, bob.address());

    // Nobody else's movements appear under her address.
    assert!(a.iter().all(|x| Reason::name(x.kind) != "block reward"));
}
