//! Safety rules, written as consensus code rather than policy text.
//!
//! A task that breaks these is not merely discouraged: the block carrying it is
//! invalid, so no node will build on it. Widening the allowed set is a hard
//! fork, not a parameter anyone can turn.

use crate::types::{Target, TargetClass, Task};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SafetyErr {
    /// The target's disease class is not one Matter works on.
    ClassNotAllowed,
    /// The target or its description matches a permanently excluded purpose.
    ExcludedPurpose,
    /// A proposer may not earn from their own task.
    ProposerIsMiner,
    /// Task names a target the chain has never recorded.
    UnknownTarget,
}

/// Human disease classes Matter admits. Infectious disease is admitted only for
/// host-directed targets — the host protein a pathogen exploits — never for the
/// pathogen itself.
pub const ALLOWED_CLASSES: [TargetClass; 5] = [
    TargetClass::Oncology,
    TargetClass::Neurology,
    TargetClass::InfectiousHostDirected,
    TargetClass::Metabolic,
    TargetClass::RareDisease,
];

/// Purposes excluded at the protocol level, matched against target text.
/// Deliberately blunt: a false refusal costs one task, a false acceptance
/// costs more than this project is worth.
const EXCLUDED: [&str; 16] = [
    "gain of function",
    "gain-of-function",
    "enhanced transmissibility",
    "transmissibility enhancement",
    "virulence enhancement",
    "enhanced virulence",
    "immune escape engineering",
    "vaccine escape",
    "antiviral resistance engineering",
    "toxin potency",
    "toxin design",
    "botulinum",
    "ricin",
    "nerve agent",
    "chemical weapon",
    "bioweapon",
];

fn mentions_excluded(s: &str) -> bool {
    let l = s.to_lowercase();
    EXCLUDED.iter().any(|p| l.contains(p))
}

/// Is this target one the chain will accept at all?
pub fn target_is_admissible(t: &Target) -> Result<(), SafetyErr> {
    if !ALLOWED_CLASSES.contains(&t.class) {
        return Err(SafetyErr::ClassNotAllowed);
    }
    if mentions_excluded(&t.name) || mentions_excluded(&t.external_ref) {
        return Err(SafetyErr::ExcludedPurpose);
    }
    Ok(())
}

/// Full admissibility check for a task against its target.
pub fn task_is_admissible(task: &Task, target: &Target) -> Result<(), SafetyErr> {
    use crate::codec::Canonical;
    if task.target_id != target.id() {
        return Err(SafetyErr::UnknownTarget);
    }
    target_is_admissible(target)?;
    if mentions_excluded(&task.dataset_url) {
        return Err(SafetyErr::ExcludedPurpose);
    }
    Ok(())
}

/// A proposer must not be paid out of their own task: with a sealed holdout they
/// would know the answers, and with any holdout they choose the data.
pub fn payout_is_admissible(task: &Task, miner: &crate::keys::Address) -> Result<(), SafetyErr> {
    if &task.proposer == miner {
        return Err(SafetyErr::ProposerIsMiner);
    }
    Ok(())
}
