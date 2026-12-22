//! The things the chain records: targets, tasks, nanos, findings, book pages.

use crate::codec::{Canonical, Dec, DecErr, Enc};
use crate::hash::Hash32;
use crate::keys::Address;

/// What kind of human disease a target belongs to. The set is consensus: a task
/// naming anything outside it is invalid (see `safety`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum TargetClass {
    Oncology = 1,
    Neurology = 2,
    /// Infectious disease, host-directed targets only.
    InfectiousHostDirected = 3,
    Metabolic = 4,
    RareDisease = 5,
}

impl TargetClass {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            1 => Self::Oncology,
            2 => Self::Neurology,
            3 => Self::InfectiousHostDirected,
            4 => Self::Metabolic,
            5 => Self::RareDisease,
            _ => return None,
        })
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Target {
    pub name: String,
    pub class: TargetClass,
    /// Hash of the canonical sequence/structure record.
    pub sequence_hash: Hash32,
    /// Public identifier, e.g. a UniProt accession.
    pub external_ref: String,
}

impl Canonical for Target {
    const TAG: &'static str = "MATTER/TARGET";
    fn encode_into(&self, e: &mut Enc) {
        e.str(&self.name).u8(self.class as u8).fixed(&self.sequence_hash).str(&self.external_ref);
    }
}

impl Target {
    pub fn decode(b: &[u8]) -> Result<Self, DecErr> {
        let mut d = Dec::new(b);
        let t = Self::decode_from(&mut d)?;
        d.end()?;
        Ok(t)
    }

    pub fn decode_from(d: &mut Dec) -> Result<Self, DecErr> {
        let name = d.str()?;
        let class = TargetClass::from_u8(d.u8()?).ok_or(DecErr::Bad)?;
        let sequence_hash = d.hash32()?;
        let external_ref = d.str()?;
        Ok(Target { name, class, sequence_hash, external_ref })
    }
}

/// How the scored set is kept out of reach of training.
///
/// Both kinds commit to the scored values up front. The values themselves reach
/// the chain in a `RevealHoldout` transaction once submissions close, and every
/// node checks them against this commitment — so scoring never depends on any
/// party being online or honest, only on arithmetic.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Holdout {
    /// Scored on results published after `cutoff_unix`; training data is
    /// everything before it. The answers already exist in the world, so nobody —
    /// the proposer included — can forge them, and the cutoff lets anyone audit
    /// that the scored rows really postdate it.
    BackDated { cutoff_unix: u64, scored_commitment: Hash32 },
    /// Proposer withholds rows and publishes their hash. Allowed, but the
    /// proposer may not earn in this task.
    Sealed { commitment: Hash32 },
}

impl Holdout {
    /// What the revealed values must hash to.
    pub fn commitment(&self) -> Hash32 {
        match self {
            Holdout::BackDated { scored_commitment, .. } => *scored_commitment,
            Holdout::Sealed { commitment } => *commitment,
        }
    }

    /// The commitment a set of scored values produces.
    pub fn commit(epoch: u64, values: &[i32]) -> Hash32 {
        let mut b = Vec::with_capacity(values.len() * 4 + 8);
        b.extend_from_slice(&epoch.to_be_bytes());
        for v in values {
            b.extend_from_slice(&v.to_be_bytes());
        }
        crate::hash::tagged("MATTER/HOLDOUT", &[&b])
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NanoCaps {
    pub max_params: u32,
    pub max_weight_bytes: u32,
    pub max_train_bytes: u32,
    /// Re-training one nano must fit in this many seconds on the reference CPU,
    /// which is what lets every node verify without special hardware.
    pub cpu_seconds: u32,
}

impl Default for NanoCaps {
    fn default() -> Self {
        NanoCaps { max_params: 2_000_000, max_weight_bytes: 8 << 20, max_train_bytes: 100 << 20, cpu_seconds: 60 }
    }
}

/// Scoring rule id. 1 = Spearman primary with top-k enrichment secondary.
pub const RULE_SPEARMAN_TOPK: u16 = 1;

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Task {
    pub epoch: u64,
    pub target_id: Hash32,
    /// The rows a nano trains on: everything published before the cutoff.
    pub dataset_hash: Hash32,
    /// The rows a nano is scored on, with their values withheld.
    ///
    /// A finding is a list of predictions "in the task's canonical row order",
    /// and this is that order. Without it a miner has the training rows and
    /// nothing to predict over, so no finding can be produced and the task
    /// rewards cannot be earned at all — which was the state of things: a task
    /// published only its training data, and the demo could score findings only
    /// because it had generated the scored rows itself.
    ///
    /// The values in this set are zero. The real ones are committed to in
    /// `holdout` and published afterwards in a `RevealHoldout`, so the inputs
    /// can be handed out freely while the answers stay out of reach until
    /// submissions close.
    pub scored_hash: Hash32,
    pub dataset_url: String,
    pub holdout: Holdout,
    pub scoring_rule: u16,
    pub topk: u32,
    /// A finding must reach this score to be paid at all.
    pub baseline: i64,
    pub caps: NanoCaps,
    pub reward_pool: u64,
    pub proposer: Address,
    pub open_block: u64,
}

impl Canonical for Task {
    const TAG: &'static str = "MATTER/TASK";
    fn encode_into(&self, e: &mut Enc) {
        e.u64(self.epoch).fixed(&self.target_id).fixed(&self.dataset_hash).fixed(&self.scored_hash).str(&self.dataset_url);
        match self.holdout {
            Holdout::BackDated { cutoff_unix, scored_commitment } => {
                e.u8(1).u64(cutoff_unix).fixed(&scored_commitment);
            }
            Holdout::Sealed { commitment } => {
                e.u8(2).fixed(&commitment);
            }
        }
        e.u16(self.scoring_rule).u32(self.topk).i64(self.baseline);
        e.u32(self.caps.max_params)
            .u32(self.caps.max_weight_bytes)
            .u32(self.caps.max_train_bytes)
            .u32(self.caps.cpu_seconds);
        e.u64(self.reward_pool).fixed(&self.proposer.0).u64(self.open_block);
    }
}

impl Task {
    pub fn decode(b: &[u8]) -> Result<Self, DecErr> {
        let mut d = Dec::new(b);
        let t = Self::decode_from(&mut d)?;
        d.end()?;
        Ok(t)
    }

    pub fn decode_from(d: &mut Dec) -> Result<Self, DecErr> {
        Ok(Task {
            epoch: d.u64()?,
            target_id: d.hash32()?,
            dataset_hash: d.hash32()?,
            scored_hash: d.hash32()?,
            dataset_url: d.str()?,
            holdout: match d.u8()? {
                1 => Holdout::BackDated { cutoff_unix: d.u64()?, scored_commitment: d.hash32()? },
                2 => Holdout::Sealed { commitment: d.hash32()? },
                _ => return Err(DecErr::Bad),
            },
            scoring_rule: d.u16()?,
            topk: d.u32()?,
            baseline: d.i64()?,
            caps: NanoCaps {
                max_params: d.u32()?,
                max_weight_bytes: d.u32()?,
                max_train_bytes: d.u32()?,
                cpu_seconds: d.u32()?,
            },
            reward_pool: d.u64()?,
            proposer: Address(d.hash32()?),
            open_block: d.u64()?,
        })
    }
}

/// Version of the training code a nano's weights were produced by.
///
/// Verification re-trains the nano and compares weight hashes, so two nodes
/// running different trainer arithmetic disagree on every block. Carrying the
/// version lets a verifier say so plainly instead of reporting the mismatch as
/// a forged proof.
///
/// 1: the original fixed-length schedule.
/// 2: symmetric gradient rounding. Version 1 divided gradients with an
///    arithmetic shift, which rounds toward negative infinity and so discarded
///    sub-quantum positive gradients while applying negative ones in full. The
///    whole weight matrix ratcheted one way and the model collapsed onto
///    counting set bits in its input.
pub const TRAINER_CODE_VERSION: u32 = 2;

/// A nano is defined by its seed, not its weights: 72 bytes that anyone can
/// re-run to recover the model bit for bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NanoSpec {
    pub task_id: Hash32,
    pub seed: [u8; 32],
    pub arch_id: u16,
    pub hparam_id: u16,
    /// Hash of the exact training rows used. The contamination check re-runs
    /// against *this* data and compares weights.
    pub data_hash: Hash32,
    pub code_version: u32,
}

impl Canonical for NanoSpec {
    const TAG: &'static str = "MATTER/NANO";
    fn encode_into(&self, e: &mut Enc) {
        e.fixed(&self.task_id)
            .fixed(&self.seed)
            .u16(self.arch_id)
            .u16(self.hparam_id)
            .fixed(&self.data_hash)
            .u32(self.code_version);
    }
}

impl NanoSpec {
    pub fn decode_from(d: &mut Dec) -> Result<Self, DecErr> {
        Ok(NanoSpec {
            task_id: d.hash32()?,
            seed: d.take32()?,
            arch_id: d.u16()?,
            hparam_id: d.u16()?,
            data_hash: d.hash32()?,
            code_version: d.u32()?,
        })
    }

    /// Wire size of a nano, which is what makes a 7,000-strong swarm cheap to record.
    pub const WIRE_LEN: usize = 32 + 32 + 2 + 2 + 32 + 4;
}

/// What a miner publishes in the reveal phase.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Finding {
    pub nano: NanoSpec,
    pub miner: Address,
    /// Fixed-point predictions, in the task's canonical row order.
    pub predictions: Vec<i32>,
    /// Hash of the trained int8 weights.
    pub weights_hash: Hash32,
}

impl Canonical for Finding {
    const TAG: &'static str = "MATTER/FINDING";
    fn encode_into(&self, e: &mut Enc) {
        self.nano.encode_into(e);
        e.fixed(&self.miner.0).i32s(&self.predictions).fixed(&self.weights_hash);
    }
}

impl Finding {
    pub fn decode_from(d: &mut Dec) -> Result<Self, DecErr> {
        Ok(Finding {
            nano: NanoSpec::decode_from(d)?,
            miner: Address(d.hash32()?),
            predictions: d.i32s()?,
            weights_hash: d.hash32()?,
        })
    }

    pub fn decode(b: &[u8]) -> Result<Self, DecErr> {
        let mut d = Dec::new(b);
        let f = Self::decode_from(&mut d)?;
        d.end()?;
        Ok(f)
    }

    /// A nano is identified by its seed within a task, and the chain rejects a
    /// second submission of the same one. That is why findings need no
    /// commit-reveal: there is nothing to steal. Copying a rival's predictions
    /// under your own seed is caught by the re-run, and re-using their seed is
    /// caught here.
    pub fn claim_key(&self) -> Hash32 {
        crate::hash::tagged("MATTER/CLAIM", &[&self.nano.task_id, &self.nano.seed])
    }
}

/// How much a finding has been confirmed. The first three are computed by every
/// node with no human input; only the last needs a signature from outside.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Label {
    Raw = 1,
    CrossChecked = 2,
    IndependentlyMatched = 3,
    LabConfirmed = 4,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BookPage {
    pub task_id: Hash32,
    pub finding_id: Hash32,
    pub target_id: Hash32,
    pub score: i64,
    pub label: Label,
    pub accepted_block: u64,
}

impl BookPage {
    pub fn decode(b: &[u8]) -> Result<Self, DecErr> {
        let mut d = Dec::new(b);
        let p = BookPage {
            task_id: d.hash32()?,
            finding_id: d.hash32()?,
            target_id: d.hash32()?,
            score: d.i64()?,
            label: match d.u8()? {
                1 => Label::Raw,
                2 => Label::CrossChecked,
                3 => Label::IndependentlyMatched,
                4 => Label::LabConfirmed,
                _ => return Err(DecErr::Bad),
            },
            accepted_block: d.u64()?,
        };
        d.end()?;
        Ok(p)
    }
}

impl Canonical for BookPage {
    const TAG: &'static str = "MATTER/PAGE";
    fn encode_into(&self, e: &mut Enc) {
        e.fixed(&self.task_id)
            .fixed(&self.finding_id)
            .fixed(&self.target_id)
            .i64(self.score)
            .u8(self.label as u8)
            .u64(self.accepted_block);
    }
}
