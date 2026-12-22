//! Proof of Training: the block layer.
//!
//! A block is found by training a nano whose seed is bound to the previous
//! block, and whose trained weights happen to hash below the current target.
//! Finding one takes thousands of trainings; proving it took exactly one, which
//! is why any node on an ordinary CPU can check the whole chain.

use crate::codec::{Canonical, Dec, DecErr, Enc};
use crate::hash::{tagged, Hash32};
use crate::keys::Address;
use crate::types::NanoSpec;

/// The hash of a trained nano's weights — the thing that must fall under target.
pub fn weights_hash(weights: &[u8]) -> Hash32 {
    tagged("MATTER/WEIGHTS", &[weights])
}

/// The seed a miner must train from. Bound to the previous block, so no work can
/// be carried over when a new block arrives, and bound to the miner, so two
/// miners never duplicate each other's attempts.
pub fn pot_seed(prev: &Hash32, miner: &Address, nonce: u64, task_id: &Hash32) -> [u8; 32] {
    tagged("MATTER/POT", &[prev, &miner.0, &nonce.to_be_bytes(), task_id])
}

/// Big-endian 256-bit comparison: `hash <= target`.
pub fn meets_target(hash: &Hash32, target: &Hash32) -> bool {
    hash <= target
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BlockHeader {
    pub version: u16,
    pub prev: Hash32,
    pub height: u64,
    pub time_unix: u64,
    pub epoch: u64,
    /// The task this block trained against.
    pub task_id: Hash32,
    pub miner: Address,
    pub nonce: u64,
    /// The winning nano. Its seed must equal `pot_seed(..)`.
    pub nano: NanoSpec,
    /// Hash of that nano's trained weights: the proof of work.
    pub weights_hash: Hash32,
    /// Merkle root of this block's transactions.
    pub tx_root: Hash32,
    /// Merkle root of the swarm specs this block carries.
    pub swarm_root: Hash32,
    /// Difficulty target this block had to beat.
    pub target: Hash32,
}

impl Canonical for BlockHeader {
    const TAG: &'static str = "MATTER/BLOCK";
    fn encode_into(&self, e: &mut Enc) {
        e.u16(self.version).fixed(&self.prev).u64(self.height).u64(self.time_unix).u64(self.epoch);
        e.fixed(&self.task_id).fixed(&self.miner.0).u64(self.nonce);
        self.nano.encode_into(e);
        e.fixed(&self.weights_hash).fixed(&self.tx_root).fixed(&self.swarm_root).fixed(&self.target);
    }
}

impl BlockHeader {
    pub fn decode(b: &[u8]) -> Result<Self, DecErr> {
        let mut d = Dec::new(b);
        let h = Self::decode_from(&mut d)?;
        d.end()?;
        Ok(h)
    }

    pub fn decode_from(d: &mut Dec) -> Result<Self, DecErr> {
        Ok(BlockHeader {
            version: d.u16()?,
            prev: d.hash32()?,
            height: d.u64()?,
            time_unix: d.u64()?,
            epoch: d.u64()?,
            task_id: d.hash32()?,
            miner: Address(d.hash32()?),
            nonce: d.u64()?,
            nano: NanoSpec::decode_from(d)?,
            weights_hash: d.hash32()?,
            tx_root: d.hash32()?,
            swarm_root: d.hash32()?,
            target: d.hash32()?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockErr {
    /// The nano's seed is not the one this block's position forces.
    SeedNotBound,
    /// The nano was trained against a different task than the block claims.
    WrongTask,
    /// Re-training produced different weights: the proof is forged or corrupt.
    WeightsMismatch,
    /// The weights hash does not meet the difficulty target.
    AboveTarget,
    /// The target does not match what the chain's retarget rule requires.
    WrongTarget,
    /// The nano was trained by a version of the trainer this node cannot
    /// reproduce, so its weights hash can never be expected to match.
    UnknownCodeVersion,
}

/// Check a block's proof of training. `recomputed` is the weights hash a verifier
/// got by re-training the header's nano itself — the one expensive step, and it
/// costs one nano, not the thousands the miner performed.
pub fn check_pot(h: &BlockHeader, recomputed: &Hash32, required_target: &Hash32) -> Result<(), BlockErr> {
    if h.nano.seed != pot_seed(&h.prev, &h.miner, h.nonce, &h.task_id) {
        return Err(BlockErr::SeedNotBound);
    }
    if h.nano.task_id != h.task_id {
        return Err(BlockErr::WrongTask);
    }
    // Checked before the weights, so an upgrade mismatch reads as an upgrade
    // mismatch rather than as a forged proof.
    if h.nano.code_version != crate::types::TRAINER_CODE_VERSION {
        return Err(BlockErr::UnknownCodeVersion);
    }
    if &h.target != required_target {
        return Err(BlockErr::WrongTarget);
    }
    if recomputed != &h.weights_hash {
        return Err(BlockErr::WeightsMismatch);
    }
    if !meets_target(&h.weights_hash, &h.target) {
        return Err(BlockErr::AboveTarget);
    }
    Ok(())
}

// ---------------------------------------------------------------- difficulty

/// Difficulty is the expected number of nano trainings per block. It is the
/// network's security measured in science performed.
pub type Difficulty = u64;

pub const MIN_DIFFICULTY: Difficulty = 1;
/// Blocks averaged by the retarget rule.
pub const LWMA_WINDOW: usize = 90;
/// Seconds between blocks the retarget aims for.
pub const TARGET_SPACING: u64 = 60;

/// `floor((2^256 - 1) / difficulty)` as 32 big-endian bytes.
pub fn target_from_difficulty(d: Difficulty) -> Hash32 {
    let d = d.max(MIN_DIFFICULTY) as u128;
    let mut q = [0u64; 4];
    let mut rem: u128 = 0;
    for (i, slot) in q.iter_mut().enumerate() {
        let _ = i;
        let cur = (rem << 64) | u64::MAX as u128;
        *slot = (cur / d) as u64;
        rem = cur % d;
    }
    let mut out = [0u8; 32];
    for (i, limb) in q.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&limb.to_be_bytes());
    }
    out
}

/// LWMA-1 retarget (the rule Monero-family chains use): recent blocks weigh more,
/// so the chain recovers quickly when hash — here, training — comes or goes.
///
/// `recent` is the most recent `LWMA_WINDOW` blocks as (solve_seconds, difficulty),
/// oldest first. Solve times are clamped so one lying timestamp cannot move the
/// difficulty far.
pub fn next_difficulty(recent: &[(u64, Difficulty)]) -> Difficulty {
    if recent.is_empty() {
        return MIN_DIFFICULTY;
    }
    let n = recent.len() as u128;
    let max_solve = 6 * TARGET_SPACING;
    let mut weighted: u128 = 0;
    let mut sum_d: u128 = 0;
    for (i, (solve, d)) in recent.iter().enumerate() {
        let s = (*solve).clamp(1, max_solve) as u128;
        weighted += s * (i as u128 + 1);
        sum_d += (*d).max(MIN_DIFFICULTY) as u128;
    }
    // next = avg_difficulty * (N(N+1)/2 * T) / Σ(solve_i * i)
    let avg_d = sum_d / n;
    let ideal = n * (n + 1) / 2 * TARGET_SPACING as u128;
    let next = avg_d.saturating_mul(ideal) / weighted.max(1);

    // Bound how far one block may move the difficulty.
    //
    // Without this, a burst of instant blocks — which is exactly what the first
    // minutes of a new network look like — multiplies the difficulty by the
    // whole spacing ratio each time, and within a handful of blocks nobody can
    // mine at all. A fresh chain that mines six blocks and then stops is not a
    // theoretical worry: it happened. The window still lets difficulty travel
    // far, just not in one step.
    let prev = recent[recent.len() - 1].1.max(MIN_DIFFICULTY) as u128;
    let ceiling = prev.saturating_mul(MAX_STEP);
    let floor = (prev / MAX_STEP).max(MIN_DIFFICULTY as u128);
    next.clamp(floor, ceiling).clamp(MIN_DIFFICULTY as u128, u64::MAX as u128) as u64
}

/// The most one block may multiply or divide the difficulty. Four per block
/// still reaches a thousandfold in five blocks, so the chain finds its level
/// quickly, but no single block can put it out of reach.
pub const MAX_STEP: u128 = 4;

// ---------------------------------------------------------------- the block

/// A block: its header, the transactions it carries, and the swarm of nano
/// specs the miner trained on the way to finding it. The header commits to both
/// by root, so a body can be checked against a header received on its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub header: BlockHeader,
    pub txs: Vec<crate::tx::Tx>,
    /// Up to `MAX_SWARM_PER_BLOCK` nano specs the miner trained while searching.
    pub swarm: Vec<crate::types::NanoSpec>,
}

impl Block {
    pub fn id(&self) -> Hash32 {
        self.header.id()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut e = Enc::new();
        e.fixed(&self.header.encode());
        e.u32(self.txs.len() as u32);
        for t in &self.txs {
            e.bytes(&t.encode());
        }
        e.u32(self.swarm.len() as u32);
        for s in &self.swarm {
            e.fixed(&s.encode());
        }
        e.finish()
    }

    /// Decode a block. Counts are checked against the consensus caps before
    /// anything is allocated, so a peer cannot ask for a huge allocation by
    /// claiming a large count.
    pub fn decode(b: &[u8]) -> Result<Self, DecErr> {
        let mut d = Dec::new(b);
        let header = BlockHeader::decode_from(&mut d)?;
        let n = d.u32()? as usize;
        if n > crate::params::MAX_TXS_PER_BLOCK {
            return Err(DecErr::Bad);
        }
        let mut txs = Vec::with_capacity(n);
        for _ in 0..n {
            txs.push(crate::tx::Tx::decode(&d.bytes()?)?);
        }
        let m = d.u32()? as usize;
        if m > crate::params::MAX_SWARM_PER_BLOCK {
            return Err(DecErr::Bad);
        }
        let mut swarm = Vec::with_capacity(m);
        for _ in 0..m {
            swarm.push(crate::types::NanoSpec::decode_from(&mut d)?);
        }
        d.end()?;
        Ok(Block { header, txs, swarm })
    }
}


/// How much work a target represents: how many trainings, on average, a miner
/// must perform for one weights hash to land at or below it.
///
/// This is what branches are compared by. Height cannot do it — two chains of
/// the same length can hold very different amounts of training, and a miner who
/// can lower difficulty can always produce a longer chain of easier blocks.
/// Work can only be accumulated by spending it.
///
/// `2^256 / (target + 1)`, computed as `2^255 / (target/2 + 1)` to stay inside
/// 256 bits, then returned as a u128 so cumulative work over a long chain does
/// not overflow. Saturates rather than wrapping: a wrap would read as a chain
/// with almost no work behind it.
pub fn work_from_target(target: &Hash32) -> u128 {
    // The top 128 bits are enough to rank targets: difficulty never gets near
    // the precision below that, and every node truncates identically.
    let hi = u128::from_be_bytes(target[..16].try_into().expect("16 bytes"));
    if hi == 0 {
        return u128::MAX;
    }
    u128::MAX / hi
}
