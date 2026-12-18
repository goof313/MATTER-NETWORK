//! # matter-core
//!
//! The rules of the Matter Network that every participant must compute
//! identically: keys and addresses, canonical encoding, the task and finding
//! types, integer scoring, safety admissibility, and challenge settlement.
//!
//! Matter has no validators. Everything the chain decides is decided here, by
//! arithmetic that any node can repeat, so this crate is the whole of the
//! network's judgement. Two rules follow from that and are enforced throughout:
//!
//! * **No floating point in consensus.** A float's last bit can differ between
//!   machines; a ranking that differs between machines is a chain split.
//! * **Canonical bytes.** Every value has exactly one encoding, and its
//!   identifier is a domain-tagged hash of those bytes.
//!
//! See `SPEC.md` in the repository root for the design these types implement.

pub mod challenge;
pub mod codec;
pub mod hash;
pub mod keys;
pub mod safety;
pub mod score;
pub mod types;

pub use codec::Canonical;
pub use hash::{hex, tagged, Hash32};
pub use keys::{Address, PublicKey, SecretKey, Signature};
pub use score::{rank_findings, spearman_scaled, Scored, SCORE_SCALE};
pub use types::{BookPage, Commitment, Finding, Holdout, Label, NanoSpec, Target, TargetClass, Task};

/// Chain parameters fixed at genesis. See SPEC.md §5.
pub mod params {
    /// Seconds between chain blocks.
    pub const BLOCK_SECONDS: u64 = 60;
    /// Blocks in one task epoch (6 hours).
    pub const EPOCH_BLOCKS: u64 = 360;
    /// Training phase ends this many blocks into the epoch.
    pub const TRAIN_END: u64 = 300;
    /// Reveal phase ends here; scoring happens at this block.
    pub const REVEAL_END: u64 = 330;
    /// Smallest unit of MATTER; 1 MATTER = 1e8 quanta.
    pub const QUANTA_PER_MATTER: u64 = 100_000_000;
    /// Initial emission per block, in quanta (50 MATTER).
    pub const INITIAL_BLOCK_EMISSION: u64 = 50 * QUANTA_PER_MATTER;
    /// Permanent tail emission per block (1 MATTER), so mining never stops paying.
    pub const TAIL_BLOCK_EMISSION: u64 = QUANTA_PER_MATTER;
    /// Emission half-life in blocks (4 years).
    pub const HALF_LIFE_BLOCKS: u64 = 4 * 365 * 24 * 60;
    /// Share of each block's emission paid to the block miner, in basis points.
    pub const MINER_SHARE_BPS: u64 = 2000;
    /// Share flowing into the task reward pool, in basis points.
    pub const TASK_SHARE_BPS: u64 = 8000;
    /// Blocks a finding can be challenged for (30 days).
    pub const CHALLENGE_BLOCKS: u64 = 30 * 24 * 60;

    const _: () = assert!(MINER_SHARE_BPS + TASK_SHARE_BPS == 10_000);
    const _: () = assert!(TRAIN_END < REVEAL_END && REVEAL_END < EPOCH_BLOCKS);

    /// Emission at a given height: a smooth halving, never a cliff, plus the tail.
    pub fn block_emission(height: u64) -> u64 {
        let decayed = INITIAL_BLOCK_EMISSION >> (height / HALF_LIFE_BLOCKS).min(63);
        // Linear interpolation inside the current half-life keeps the curve smooth.
        let next = decayed / 2;
        let into = height % HALF_LIFE_BLOCKS;
        let step = (decayed - next) as u128 * into as u128 / HALF_LIFE_BLOCKS as u128;
        (decayed - step as u64).max(TAIL_BLOCK_EMISSION)
    }

    /// (to the block miner, to this epoch's task pool).
    pub fn split(emission: u64) -> (u64, u64) {
        let miner = (emission as u128 * MINER_SHARE_BPS as u128 / 10_000) as u64;
        (miner, emission - miner)
    }
}
