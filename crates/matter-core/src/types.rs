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
        let name = d.str()?;
        let class = TargetClass::from_u8(d.u8()?).ok_or(DecErr::Bad)?;
        let sequence_hash = d.hash32()?;
        let external_ref = d.str()?;
        d.end()?;
        Ok(Target { name, class, sequence_hash, external_ref })
    }
}

/// How the scored set is kept out of reach of training.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Holdout {
    /// Scored on results published after `cutoff_unix`; training data is
    /// everything before it. Nobody can forge results the world already holds.
    BackDated { cutoff_unix: u64 },
    /// Proposer withholds rows and publishes their hash. Allowed, but the
    /// proposer may not earn in this task.
    Sealed { commitment: Hash32 },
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
    pub dataset_hash: Hash32,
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
        e.u64(self.epoch).fixed(&self.target_id).fixed(&self.dataset_hash).str(&self.dataset_url);
        match self.holdout {
            Holdout::BackDated { cutoff_unix } => {
                e.u8(1).u64(cutoff_unix);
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
    /// Revealed in the reveal phase; makes the commitment hiding.
    pub salt: [u8; 32],
}

impl Canonical for Finding {
    const TAG: &'static str = "MATTER/FINDING";
    fn encode_into(&self, e: &mut Enc) {
        self.nano.encode_into(e);
        e.fixed(&self.miner.0).i32s(&self.predictions).fixed(&self.weights_hash).fixed(&self.salt);
    }
}

impl Finding {
    /// What the miner publishes during training: binding but hiding, so nobody
    /// can copy a rival's answers before the reveal.
    pub fn commitment(&self) -> Hash32 {
        crate::hash::tagged("MATTER/COMMIT", &[&self.encode()])
    }

    /// True if this finding opens the given commitment.
    pub fn opens(&self, commitment: &Hash32) -> bool {
        &self.commitment() == commitment
    }
}

/// What a commitment looks like on chain during the training phase.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Commitment {
    pub task_id: Hash32,
    pub miner: Address,
    pub commitment: Hash32,
}

impl Canonical for Commitment {
    const TAG: &'static str = "MATTER/COMMITMENT";
    fn encode_into(&self, e: &mut Enc) {
        e.fixed(&self.task_id).fixed(&self.miner.0).fixed(&self.commitment);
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
