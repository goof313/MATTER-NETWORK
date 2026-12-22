//! The state machine: what the chain accepts, and what it does about it.
//!
//! Everything here is a fixed rule applied to data already on the chain. There
//! is no role that can approve or reject by judgement, and no step that depends
//! on a party being online or honest. The two expensive checks — re-training a
//! block's nano, and re-running a challenged one — are handed in by the caller,
//! because the node does them with a GPU or a CPU outside the state machine;
//! everything else is arithmetic.

use matter_core::block::{check_pot, next_difficulty, BlockErr, Difficulty};
use matter_core::codec::Canonical;
use matter_core::hash::{tagged, Hash32};
use matter_core::keys::Address;
use matter_core::params;
use matter_core::safety::{payout_is_admissible, target_is_admissible, task_is_admissible, SafetyErr};
use matter_core::score::{payouts, rank_findings, spearman_scaled, topk_enrichment, Scored};
use matter_core::types::{BookPage, Finding, Holdout, Label, NanoSpec, RULE_SPEARMAN_TOPK};
use matter_core::{block, target_from_difficulty, BlockHeader, Tx, TxKind};

use crate::kv::Kv;
use crate::state::{Account, Reason, State};

/// Blocks averaged by the retarget rule.
const LWMA_WINDOW: u64 = block::LWMA_WINDOW as u64;
/// A block's timestamp may not be further ahead of the node's clock than this.
pub const MAX_FUTURE_SECONDS: u64 = 2 * 3600;
/// Blocks after a challenge is posted before the chain settles it.
pub const CHALLENGE_SETTLE_DELAY: u64 = 10;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ChainErr {
    /// A challenge came due and this node could not re-run the finding, so it
    /// cannot know what the rest of the network will settle. Applying the block
    /// anyway would fork it off quietly, which is worse than falling behind.
    CannotSettle(&'static str),
    /// The block does not build on this node's tip.
    NotOnTip {
        expected_prev: Hash32,
        expected_height: u64,
    },
    /// The header's epoch does not follow from its height.
    WrongEpoch,
    /// Timestamp goes backwards, or is too far in the future to be honest.
    BadTime,
    /// The transaction or swarm root does not match the block's contents.
    RootMismatch,
    /// More nano specs than a block may carry.
    SwarmTooLarge,
    /// The proof of training does not hold.
    Pot(BlockErr),
    /// The block claims a task that is not the open one for its epoch.
    WrongTask,
    Tx(TxErr),
    /// A reorganisation could not be carried out, and the chain was left where
    /// it was. The usual causes are a missing block body on the other branch, a
    /// missing undo record, or a fork deeper than a node will follow.
    CannotReorganize(&'static str),
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TxErr {
    /// The task's training and scored sets are the same, or one is absent.
    /// Either way no finding could be produced for it.
    BadScoredSet,
    /// Does not pay for the space it takes up.
    FeeTooLow {
        paid: u64,
        want: u64,
    },
    /// Larger than any transaction is allowed to be.
    TooLarge {
        size: usize,
        max: usize,
    },
    BadSignature,
    /// Nonce is not the account's next one: a replay, or out of order.
    BadNonce {
        expected: u64,
        got: u64,
    },
    InsufficientFunds {
        need: u64,
        have: u64,
    },
    /// Nobody has been named as the next authority, so there is nothing to
    /// accept. Also returned when the accepting account is not the one named.
    NoPendingAuthority,
    /// Only the task authority may post tasks.
    NotAuthority,
    /// A task already exists for that epoch, or the epoch has passed.
    TaskSlotTaken,
    UnknownTask,
    UnknownTarget,
    Safety(SafetyErr),
    /// The submission window for this epoch has closed.
    SubmissionsClosed,
    /// This nano's seed has already been submitted for this task.
    DuplicateNano,
    /// The nano was trained against other data than the task names.
    WrongDataset,
    /// A proposer may not earn from their own task.
    ProposerCannotMine,
    /// The revealed values do not match the task's commitment.
    BadReveal,
    AlreadyRevealed,
    /// Reveal arrived before submissions closed, which would leak the answers.
    RevealTooEarly,
    UnknownFinding,
    /// A challenge must stake exactly what the finding was paid.
    WrongStake {
        expected: u64,
    },
    AlreadyChallenged,
    ChallengeWindowClosed,
    /// Scoring rule the chain does not implement.
    UnknownRule,
}

impl From<TxErr> for ChainErr {
    fn from(e: TxErr) -> Self {
        ChainErr::Tx(e)
    }
}

pub use matter_core::Block;

/// The difficulty this chain requires at `height`, by LWMA over the last window.
pub fn required_difficulty<K: Kv>(st: &State<K>, height: u64) -> Difficulty {
    if height == 0 {
        return block::MIN_DIFFICULTY;
    }
    let start = height.saturating_sub(LWMA_WINDOW);
    let mut recent = Vec::new();
    for h in start..height {
        let (Some(cur), Some(prev)) = (st.header_at(h), st.header_at(h.saturating_sub(1))) else {
            continue;
        };
        if h == 0 {
            continue;
        }
        let solve = cur.time_unix.saturating_sub(prev.time_unix);
        let d = difficulty_of(&cur);
        recent.push((solve, d));
    }
    if recent.is_empty() {
        return block::MIN_DIFFICULTY;
    }
    next_difficulty(&recent)
}

/// Recover the difficulty a header was mined at from its target.
fn difficulty_of(h: &BlockHeader) -> Difficulty {
    // target = floor((2^256-1)/d), so d ~= (2^256-1)/target. Comparing against
    // the table is exact and avoids 256-bit division.
    let mut lo: u64 = 1;
    let mut hi: u64 = u64::MAX;
    while lo < hi {
        let mid = lo + (hi - lo) / 2 + 1;
        if target_from_difficulty(mid) >= h.target {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Median of the last 11 block times, which a new block must exceed. One miner
/// with a wrong clock cannot drag the chain's notion of time.
pub fn median_past_time<K: Kv>(st: &State<K>, height: u64) -> u64 {
    let mut times: Vec<u64> =
        (height.saturating_sub(11)..height).filter_map(|h| st.header_at(h)).map(|h| h.time_unix).collect();
    if times.is_empty() {
        return 0;
    }
    times.sort_unstable();
    times[times.len() / 2]
}

/// Validate and apply a block. `recomputed_weights_hash` is what the caller got
/// by re-training the header's nano itself — the one expensive step, and it
/// costs one training where the miner performed thousands.
pub fn apply_block<K: Kv>(
    st: &mut State<K>,
    b: &Block,
    recomputed_weights_hash: &Hash32,
    now_unix: u64,
) -> Result<(), ChainErr> {
    let h = &b.header;
    let (tip, height) = st.tip().unwrap_or(([0u8; 32], 0));
    let expected_height = if st.tip().is_some() { height + 1 } else { 0 };
    if h.prev != tip || h.height != expected_height {
        return Err(ChainErr::NotOnTip { expected_prev: tip, expected_height });
    }
    if h.epoch != h.height / params::EPOCH_BLOCKS {
        return Err(ChainErr::WrongEpoch);
    }
    if h.time_unix > now_unix + MAX_FUTURE_SECONDS || (h.height > 0 && h.time_unix <= median_past_time(st, h.height)) {
        return Err(ChainErr::BadTime);
    }
    if b.swarm.len() > params::MAX_SWARM_PER_BLOCK {
        return Err(ChainErr::SwarmTooLarge);
    }
    if matter_core::tx_root(&b.txs) != h.tx_root || matter_core::swarm_root(&b.swarm) != h.swarm_root {
        return Err(ChainErr::RootMismatch);
    }
    let target = target_from_difficulty(required_difficulty(st, h.height));
    check_pot(h, recomputed_weights_hash, &target).map_err(ChainErr::Pot)?;

    // The block must be trained against the epoch's open task, if there is one.
    match st.task(h.epoch) {
        Some(t) if t.id() == h.task_id => {}
        None if h.task_id == [0u8; 32] => {}
        _ => return Err(ChainErr::WrongTask),
    }

    // Transactions, in order. Fees go to the miner.
    let mut fees: u64 = 0;
    for tx in &b.txs {
        fees = fees.saturating_add(apply_tx(st, tx, h)?);
    }

    // Emission: the lottery share to the miner, the rest to the epoch's pool.
    let emission = params::block_emission(h.height);
    let (to_miner, to_pool) = params::split(emission);
    st.credit(&h.miner, to_miner.saturating_add(fees), h.height, Reason::BlockReward);
    st.add_pool(h.epoch, to_pool);

    // The miner's swarm joins the epoch's record.
    st.put_header(h);
    st.set_tip(&h.id(), h.height);

    if h.height % params::EPOCH_BLOCKS == params::SUBMIT_END {
        close_epoch(st, h.epoch, h.height);
    }
    Ok(())
}

/// Apply one transaction, returning its fee.
pub(crate) fn apply_tx<K: Kv>(st: &mut State<K>, tx: &Tx, h: &BlockHeader) -> Result<u64, TxErr> {
    tx.verify().map_err(|_| TxErr::BadSignature)?;

    // Price and size, before anything else is read.
    //
    // A post-quantum transfer is about 5.3 KB, so 4,000 of them fill a block
    // with 21 MB that every node must store and forward. Free, that is a
    // denial of service anyone can mount; and checking it only at mempool
    // admission would be no defence, because a miner can put its own cheap
    // transactions straight into a block.
    let size = tx.encode().len();
    if size > params::MAX_TX_BYTES {
        return Err(TxErr::TooLarge { size, max: params::MAX_TX_BYTES });
    }
    let want = params::min_fee_for(size);
    if tx.body.fee < want {
        return Err(TxErr::FeeTooLow { paid: tx.body.fee, want });
    }
    let from = tx.sender();
    let acc = st.account(&from);
    if tx.body.nonce != acc.nonce {
        return Err(TxErr::BadNonce { expected: acc.nonce, got: tx.body.nonce });
    }

    // Everything the transaction spends, checked once before anything moves.
    let extra = match &tx.body.kind {
        TxKind::Transfer { amount, .. } => *amount,
        TxKind::Challenge { stake, .. } => *stake,
        _ => 0,
    };
    let need = tx.body.fee.saturating_add(extra);
    if acc.balance < need {
        return Err(TxErr::InsufficientFunds { need, have: acc.balance });
    }
    st.set_account(&from, Account { balance: acc.balance - need, nonce: acc.nonce + 1 });
    // The spending side, recorded here because `credit` only sees money arrive.
    // A transfer names who it went to; everything else is just what it cost.
    st.note(
        &from,
        h.height,
        match &tx.body.kind {
            TxKind::Transfer { to, .. } => Reason::TransferOut(*to),
            _ => Reason::Spent,
        },
        need,
    );

    match &tx.body.kind {
        TxKind::Transfer { to, amount } => st.credit(to, *amount, h.height, Reason::TransferIn(from)),

        // Handing the authority on. The proposal costs the current authority a
        // fee and changes nothing by itself; the acceptance is what moves it.
        //
        // The successor pays its own acceptance fee, so it must hold a little
        // MATTER before the handover can finish — fund it first. That is not an
        // accident of the fee rule but the point of it: an account that cannot
        // pay for a transaction cannot sign one either, and the whole purpose
        // here is to prove the successor's key works before power rests on it.
        TxKind::ProposeAuthority { next } => {
            if st.authority() != Some(from) {
                return Err(TxErr::NotAuthority);
            }
            if next.0 == [0u8; 32] {
                return Err(TxErr::NoPendingAuthority);
            }
            // Naming yourself withdraws a standing proposal, so a proposal made
            // in error can be taken back without waiting for it to be accepted.
            if *next == from {
                st.clear_authority_next();
            } else {
                st.set_authority_next(next);
            }
        }

        TxKind::AcceptAuthority => {
            // Only the named account, and only while the naming stands. A
            // proposal replaced by a later one is gone, not queued.
            if st.authority_next() != Some(from) {
                return Err(TxErr::NoPendingAuthority);
            }
            st.set_authority(&from);
            st.clear_authority_next();
        }

        TxKind::PostTarget(t) => {
            if st.authority() != Some(from) {
                return Err(TxErr::NotAuthority);
            }
            target_is_admissible(t).map_err(TxErr::Safety)?;
            st.put_target(t);
        }

        TxKind::PostTask(t) => {
            if st.authority() != Some(from) {
                return Err(TxErr::NotAuthority);
            }
            if t.scoring_rule != RULE_SPEARMAN_TOPK {
                return Err(TxErr::UnknownRule);
            }
            if t.epoch < h.epoch || st.task(t.epoch).is_some() {
                return Err(TxErr::TaskSlotTaken);
            }
            // A task must name two distinct sets: the rows a nano trains on,
            // and the rows it is scored on. Without the second one a miner has
            // nothing to predict over and no finding can be produced at all, so
            // a task missing it would open, take its epoch's slot, and pay out
            // nothing to anybody.
            if t.scored_hash == t.dataset_hash || t.scored_hash == [0u8; 32] || t.dataset_hash == [0u8; 32] {
                return Err(TxErr::BadScoredSet);
            }
            let target = st.target(&t.target_id).ok_or(TxErr::UnknownTarget)?;
            task_is_admissible(t, &target).map_err(TxErr::Safety)?;
            st.put_task(t);
        }

        TxKind::SubmitNano(f) => {
            let epoch = h.epoch;
            let task = st.task(epoch).ok_or(TxErr::UnknownTask)?;
            if h.height % params::EPOCH_BLOCKS >= params::SUBMIT_END {
                return Err(TxErr::SubmissionsClosed);
            }
            if f.nano.task_id != task.id() {
                return Err(TxErr::UnknownTask);
            }
            if f.nano.data_hash != task.dataset_hash {
                return Err(TxErr::WrongDataset);
            }
            if st.nano_claimed(&f.claim_key()) {
                return Err(TxErr::DuplicateNano);
            }
            payout_is_admissible(&task, &f.miner).map_err(|_| TxErr::ProposerCannotMine)?;
            st.put_nano(epoch, f);
        }

        TxKind::RevealHoldout { epoch, values } => {
            let task = st.task(*epoch).ok_or(TxErr::UnknownTask)?;
            // Revealing before submissions close would hand the answers to miners.
            if h.height < *epoch * params::EPOCH_BLOCKS + params::SUBMIT_END {
                return Err(TxErr::RevealTooEarly);
            }
            if st.reveal(*epoch).is_some() {
                return Err(TxErr::AlreadyRevealed);
            }
            if Holdout::commit(*epoch, values) != task.holdout.commitment() {
                return Err(TxErr::BadReveal);
            }
            st.put_reveal(*epoch, values);
        }

        TxKind::Challenge { finding_id, stake } => {
            let paid = st.payout(finding_id);
            if paid == 0 {
                return Err(TxErr::UnknownFinding);
            }
            if *stake != paid {
                return Err(TxErr::WrongStake { expected: paid });
            }
            if st.challenge(finding_id).is_some() {
                return Err(TxErr::AlreadyChallenged);
            }
            if let Some(p) = st.page(finding_id) {
                if h.height > p.accepted_block + params::CHALLENGE_BLOCKS {
                    return Err(TxErr::ChallengeWindowClosed);
                }
            }
            st.put_challenge(finding_id, &from, *stake, h.height);
        }
    }
    Ok(tx.body.fee)
}

/// Score an epoch's submissions and pay its pool. Called at `SUBMIT_END`.
///
/// Without a reveal there is nothing to score against, so the pool rolls to the
/// next epoch rather than being paid out on faith.
pub fn close_epoch<K: Kv>(st: &mut State<K>, epoch: u64, height: u64) {
    let pool = st.pool(epoch);
    let Some(task) = st.task(epoch) else {
        st.add_pool(epoch + 1, pool);
        st.set_pool(epoch, 0);
        return;
    };
    let Some(truth) = st.reveal(epoch) else {
        st.add_pool(epoch + 1, pool);
        st.set_pool(epoch, 0);
        return;
    };

    // Only submissions that predicted the right number of rows can be scored.
    let findings: Vec<Finding> =
        st.epoch_nanos(epoch).into_iter().filter(|f| f.predictions.len() == truth.len()).collect();
    let scored: Vec<Scored> = findings
        .iter()
        .map(|f| Scored {
            finding_id: f.id(),
            primary: spearman_scaled(&f.predictions, &truth).unwrap_or(i64::MIN),
            secondary: topk_enrichment(&f.predictions, &truth, task.topk as usize),
        })
        .collect();
    let ranked = rank_findings(scored);
    let (pay, rollover) = payouts(pool, &ranked, task.baseline);

    for (i, s) in ranked.iter().enumerate() {
        if pay[i] == 0 {
            continue;
        }
        let Some(f) = findings.iter().find(|f| f.id() == s.finding_id) else { continue };
        st.credit(&f.miner, pay[i], height, Reason::TaskPayout);
        st.set_payout(&s.finding_id, pay[i]);
        st.put_page(&BookPage {
            task_id: task.id(),
            finding_id: s.finding_id,
            target_id: task.target_id,
            score: s.primary,
            label: Label::Raw,
            accepted_block: height,
        });
    }
    st.set_pool(epoch, 0);
    st.add_pool(epoch + 1, rollover);
}

/// What a node got by re-running a challenged nano from its declared data.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Verdict {
    pub finding_id: Hash32,
    pub reproduces: bool,
}

/// Settle challenges whose delay has elapsed. The caller supplies the re-run
/// results; the chain only does the arithmetic.
pub fn settle_with<K: Kv>(st: &mut State<K>, verdicts: &[Verdict], height: u64) {
    for v in verdicts {
        let Some((challenger, stake, _)) = st.challenge(&v.finding_id) else { continue };
        let paid = st.payout(&v.finding_id);
        if v.reproduces {
            // The finding stands: the challenger's stake goes to its miner.
            if let Some(f) = st.finding_by_id(&v.finding_id) {
                st.credit(&f.miner, stake, height, Reason::ChallengeWon);
            }
        } else {
            // It does not reproduce: struck from the book, payout clawed back,
            // and the challenger takes the stake back along with it.
            st.strike_page(&v.finding_id);
            st.set_payout(&v.finding_id, 0);
            st.credit(&challenger, stake.saturating_add(paid), height, Reason::ChallengeWon);
            if let Some(f) = st.finding_by_id(&v.finding_id) {
                let mut acc = st.account(&f.miner);
                acc.balance = acc.balance.saturating_sub(paid);
                st.set_account(&f.miner, acc);
                st.note(&f.miner, height, Reason::ChallengeLost, paid);
            }
        }
        st.clear_challenge(&v.finding_id);
    }
}

/// Genesis: an empty chain with a task authority.
///
/// Mainnet genesis has **no premine**: `faucet` exists so a test chain can fund
/// the accounts it needs, and is zero everywhere else.
/// The instant the chain starts, fixed so every node builds the same genesis.
pub const GENESIS_TIME: u64 = 1_767_225_600;

/// The genesis block's header: a pure function of the chain's parameters, so
/// every node computes the same one byte for byte. Its id is the network's
/// identity — two nodes that disagree about it are on different chains and
/// cannot complete a handshake.
///
/// Genesis is the one block not found by training. It carries no work and is
/// never passed through `apply_block`; it is the agreed starting point that
/// makes every later block checkable.
pub fn genesis_header(authority: &Address) -> BlockHeader {
    BlockHeader {
        version: 1,
        prev: [0u8; 32],
        height: 0,
        time_unix: GENESIS_TIME,
        epoch: 0,
        task_id: [0u8; 32],
        miner: *authority,
        nonce: 0,
        nano: NanoSpec {
            task_id: [0u8; 32],
            // The faucet is bound into the genesis id, so two nodes that
            // disagree about the starting balances are on different chains and
            // find that out at the handshake rather than at block 1.
            seed: tagged("MATTER/GENESIS", &[&authority.0, &params::GENESIS_FAUCET.to_be_bytes()]),
            arch_id: matter_train::ARCH_FP1024_H16,
            hparam_id: matter_train::HP_CONSENSUS,
            data_hash: [0u8; 32],
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        },
        weights_hash: tagged("MATTER/GENESIS/W", &[&authority.0]),
        tx_root: matter_core::tx_root(&[]),
        swarm_root: matter_core::swarm_root(&[]),
        target: [0xffu8; 32],
    }
}

/// Write the genesis block and the chain's starting state.
///
/// Every node computes this identically from the authority address alone: the
/// header, the authority, and the starting balance. There is no per-node choice
/// here, because a chain whose nodes disagree about genesis is two chains.
pub fn genesis<K: Kv>(st: &mut State<K>, authority: &Address) -> Hash32 {
    st.set_authority(authority);
    if params::GENESIS_FAUCET > 0 {
        st.credit(authority, params::GENESIS_FAUCET, 0, Reason::Genesis);
    }
    let h = genesis_header(authority);
    let id = h.id();
    st.put_header(&h);
    st.put_body(&id, &Block { header: h, txs: vec![], swarm: vec![] }.encode());
    st.set_tip(&id, 0);
    // Genesis is where cumulative work starts. Without this every branch
    // comparison walks back to a block with no recorded work and gives up, so
    // fork choice would never fire.
    st.set_work(&id, 0);
    id
}
