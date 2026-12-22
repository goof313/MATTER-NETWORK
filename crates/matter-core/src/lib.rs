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
//! Consensus is **Proof of Training**: a block is a nano whose trained weights
//! hash below the target. The same determinism that lets a node re-score a
//! finding is what lets it re-train a block's nano and check the proof.
//!
//! See `SPEC.md` in the repository root for the design these types implement.

pub mod block;
pub mod challenge;
pub mod codec;
pub mod hash;
pub mod keys;
pub mod safety;
pub mod score;
pub mod tx;
pub mod types;
pub mod wallet;

pub use block::{check_pot, next_difficulty, pot_seed, target_from_difficulty, Block, BlockHeader, Difficulty};
pub use codec::Canonical;
pub use hash::{hex, tagged, Hash32};
pub use keys::{Address, PublicKey, SecretKey, Signature};
pub use score::{rank_findings, spearman_scaled, Scored, SCORE_SCALE};
pub use tx::{merkle_root, swarm_root, tx_root, Tx, TxBody, TxKind};
pub use types::{BookPage, Finding, Holdout, Label, NanoSpec, Target, TargetClass, Task};
pub use wallet::{Wallet, WalletErr};

/// Chain parameters fixed at genesis. See SPEC.md §5.
pub mod params {
    /// Seconds between chain blocks.
    pub const BLOCK_SECONDS: u64 = 60;
    /// Blocks in one task epoch (6 hours).
    pub const EPOCH_BLOCKS: u64 = 360;
    /// Nanos are accepted into the epoch up to this block; scoring happens here.
    pub const SUBMIT_END: u64 = 330;
    /// The most nano specs one block may carry as its swarm.
    pub const MAX_SWARM_PER_BLOCK: usize = 7_000;
    /// The most transactions one block may carry. Each costs 5,261 bytes of
    /// post-quantum key and signature, so this is a bandwidth bound as much as
    /// a compute one.
    pub const MAX_TXS_PER_BLOCK: usize = 4_000;
    /// Credited to the chain's authority at genesis, so it can post targets and
    /// tasks and fund the first miners. This is part of the genesis definition
    /// and therefore the same on every node: a node that used a different figure
    /// would compute a different genesis id and could not connect. Mainnet sets
    /// it to zero — there is no premine.
    pub const GENESIS_FAUCET: u64 = 1_000_000 * QUANTA_PER_MATTER;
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
    /// Blocks between a challenge being recorded and the chain settling it.
    ///
    /// Settling means every node re-runs the challenged nano for itself, so
    /// every node needs the task's data first. This delay is the window to
    /// fetch it: a node that still lacks the data when settlement comes due
    /// cannot apply the block at all, which is correct but costs it the tip.
    /// An hour is long enough to pull a dataset over the peer protocol.
    pub const SETTLE_BLOCKS: u64 = 60;

    /// The least a transaction must pay per byte it occupies, in quanta.
    ///
    /// Post-quantum signatures make a transaction expensive to carry: an ML-DSA-65
    /// public key and signature are 5,261 bytes between them, so one transfer is
    /// about twenty times the size of a conventional one. Without a price per
    /// byte a sender can fill a block with 4,000 of them for nothing, and every
    /// node on the network stores and forwards 21 MB on their behalf. At this
    /// rate a transfer costs about 0.0005 MATTER, which is nothing to a person
    /// sending money and ruinous to anyone sending millions.
    ///
    /// This is a consensus rule and not merely a mempool policy. A node that
    /// only refused cheap transactions at admission would still accept a block
    /// full of them from a miner who did not, which is exactly the case that
    /// matters: the attacker and the miner can be the same person.
    pub const MIN_FEE_PER_BYTE: u64 = 10;

    /// The least any transaction must pay, whatever its size.
    pub const MIN_FEE: u64 = 1_000;

    /// The most a transaction may occupy. A block carries at most
    /// `MAX_TXS_PER_BLOCK` of them, so this also bounds a block.
    pub const MAX_TX_BYTES: usize = 64 * 1024;

    /// The least fee a transaction of this size may pay.
    pub fn min_fee_for(size: usize) -> u64 {
        MIN_FEE.max(size as u64 * MIN_FEE_PER_BYTE)
    }

    const _: () = assert!(MINER_SHARE_BPS + TASK_SHARE_BPS == 10_000);
    const _: () = assert!(SUBMIT_END < EPOCH_BLOCKS);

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
