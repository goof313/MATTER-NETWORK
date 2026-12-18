//! Challenge settlement: arithmetic, not judgement.
//!
//! Anyone may stake against a finding. Nodes re-run the nano from the data the
//! finding itself declared, and compare. There is no appeal, because there is
//! no judge.

use crate::hash::Hash32;

/// What a node gets by re-running a challenged finding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rerun {
    pub weights_hash: Hash32,
    pub score: i64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    /// The finding did not reproduce: it is struck from the book, its payout is
    /// clawed back, and the challenger takes the stake.
    FindingStruck { to_challenger: u64, clawback: u64 },
    /// The finding reproduced: the challenger's stake goes to the miner.
    ChallengeFailed { to_miner: u64 },
}

/// Settle a challenge. `claimed` is what the finding published; `rerun` is what
/// the node computed from the finding's own declared data.
pub fn settle(claimed_weights: Hash32, claimed_score: i64, rerun: &Rerun, stake: u64, payout: u64) -> Outcome {
    let reproduced = rerun.weights_hash == claimed_weights && rerun.score == claimed_score;
    if reproduced {
        Outcome::ChallengeFailed { to_miner: stake }
    } else {
        Outcome::FindingStruck { to_challenger: stake, clawback: payout }
    }
}

/// Stake required to challenge: equal to what the finding was paid, so a
/// frivolous challenge costs exactly what a false finding gained.
pub fn required_stake(payout: u64) -> u64 {
    payout
}
