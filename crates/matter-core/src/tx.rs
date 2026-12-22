//! Transactions.
//!
//! Four things can be asked of the chain: move MATTER, post a task, submit a
//! trained nano, or challenge one. Every one is signed with ML-DSA-65 and
//! carries a per-account nonce, so a transaction cannot be replayed and two
//! nodes applying the same block reach the same state.
//!
//! Validity is a fixed rule, never a judgement: that is the line [`crate`]
//! draws between what nanos may do (carry, route, serve) and what only the rules
//! may do (decide).

use crate::codec::{Canonical, Dec, DecErr, Enc};
use crate::hash::Hash32;
use crate::keys::{Address, KeyErr, PublicKey, Signature};
use crate::types::{Finding, Target, Task};

/// What a transaction asks the chain to do.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TxKind {
    /// Move MATTER from the signer to `to`.
    Transfer {
        to: Address,
        amount: u64,
    },
    /// Open a task for an epoch. Only the task authority may do this.
    /// Put a target on the chain. A task names a target by id, so the target
    /// must itself be on the chain or nobody else could check the task.
    PostTarget(Box<Target>),
    PostTask(Box<Task>),
    /// Submit a trained nano for the open task.
    SubmitNano(Box<Finding>),
    /// Stake against a finding. Settled by re-running it, never by a vote.
    Challenge {
        finding_id: Hash32,
        stake: u64,
    },
    /// Publish an epoch's scored values once submissions close. Checked against
    /// the task's commitment, so anyone may post it and nobody can forge it.
    RevealHoldout {
        epoch: u64,
        values: Vec<i32>,
    },
    /// Name the account that may take over as task authority. Only the current
    /// authority may do this, and it does not take effect until that account
    /// accepts with `AcceptAuthority`.
    ///
    /// Two steps, not one, and the reason is the failure this whole pair exists
    /// to prevent. The authority was set at genesis and could never be changed,
    /// so losing that key meant no task could ever be posted again. A one-step
    /// handover would reintroduce exactly that: one mistyped address and the
    /// authority lands on an account nobody holds, permanently. Requiring the
    /// successor to sign makes a wrong address harmless — nobody can accept it,
    /// the current authority keeps working, and it can be proposed again.
    ///
    /// Naming the current authority cancels a pending proposal.
    ProposeAuthority {
        next: Address,
    },
    /// Take over as task authority. Valid only from the account a standing
    /// `ProposeAuthority` named, which is how the handover proves the successor's
    /// key exists and can sign.
    AcceptAuthority,
}

impl TxKind {
    fn tag(&self) -> u8 {
        match self {
            TxKind::Transfer { .. } => 1,
            TxKind::PostTask(_) => 2,
            TxKind::PostTarget(_) => 6,
            TxKind::SubmitNano(_) => 3,
            TxKind::Challenge { .. } => 4,
            TxKind::RevealHoldout { .. } => 5,
            TxKind::ProposeAuthority { .. } => 7,
            TxKind::AcceptAuthority => 8,
        }
    }
}

/// The signed part of a transaction: everything except the signature.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TxBody {
    /// Must equal the signer's current account nonce.
    pub nonce: u64,
    pub from: PublicKey,
    /// Paid to whoever mines the block that includes this.
    pub fee: u64,
    pub kind: TxKind,
}

impl Canonical for TxBody {
    const TAG: &'static str = "MATTER/TXBODY";
    fn encode_into(&self, e: &mut Enc) {
        e.u64(self.nonce).u8(self.from.scheme).bytes(&self.from.bytes).u64(self.fee).u8(self.kind.tag());
        match &self.kind {
            TxKind::Transfer { to, amount } => {
                e.fixed(&to.0).u64(*amount);
            }
            TxKind::PostTask(t) => t.encode_into(e),
            TxKind::PostTarget(t) => t.encode_into(e),
            TxKind::SubmitNano(f) => f.encode_into(e),
            TxKind::Challenge { finding_id, stake } => {
                e.fixed(finding_id).u64(*stake);
            }
            TxKind::RevealHoldout { epoch, values } => {
                e.u64(*epoch).i32s(values);
            }
            TxKind::ProposeAuthority { next } => {
                e.fixed(&next.0);
            }
            TxKind::AcceptAuthority => {}
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Tx {
    pub body: TxBody,
    pub sig: Signature,
}

impl Canonical for Tx {
    const TAG: &'static str = "MATTER/TX";
    fn encode_into(&self, e: &mut Enc) {
        self.body.encode_into(e);
        e.u8(self.sig.scheme).bytes(&self.sig.bytes);
    }
}

impl Tx {
    pub fn sign(body: TxBody, sk: &crate::keys::SecretKey) -> Tx {
        let sig = sk.sign(&body.encode());
        Tx { body, sig }
    }

    pub fn sender(&self) -> Address {
        self.body.from.address()
    }

    /// Check the signature. This says nothing about whether the chain will
    /// accept it — see `matter-node`'s state machine for that.
    pub fn verify(&self) -> Result<(), KeyErr> {
        self.body.from.verify(&self.body.encode(), &self.sig)
    }

    /// Witness bytes, which a node may prune once the block is final.
    pub fn witness_len(&self) -> usize {
        self.sig.bytes.len() + self.body.from.bytes.len()
    }
}

/// Merkle root of a block's transactions, in order. An empty list hashes to the
/// tagged empty root rather than zero, so an empty block still commits to being
/// empty.
pub fn tx_root(txs: &[Tx]) -> Hash32 {
    merkle_root("MATTER/TXROOT", &txs.iter().map(|t| t.id()).collect::<Vec<_>>())
}

/// Merkle root of a block's swarm specs, in order.
pub fn swarm_root(specs: &[crate::types::NanoSpec]) -> Hash32 {
    merkle_root("MATTER/SWARMROOT", &specs.iter().map(|s| s.id()).collect::<Vec<_>>())
}

/// A plain binary Merkle tree. An odd node at a level is carried up rather than
/// duplicated, which avoids the duplicate-leaf ambiguity Bitcoin has.
pub fn merkle_root(tag: &'static str, leaves: &[Hash32]) -> Hash32 {
    if leaves.is_empty() {
        return crate::hash::tagged(tag, &[b"empty"]);
    }
    let mut level: Vec<Hash32> = leaves.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i + 1 < level.len() {
            next.push(crate::hash::tagged(tag, &[&level[i], &level[i + 1]]));
            i += 2;
        }
        if i < level.len() {
            next.push(level[i]);
        }
        level = next;
    }
    level[0]
}

// ---------------------------------------------------------------- decoding

impl Tx {
    pub fn decode(b: &[u8]) -> Result<Tx, DecErr> {
        let mut d = Dec::new(b);
        let nonce = d.u64()?;
        let from = PublicKey { scheme: d.u8()?, bytes: d.bytes()? };
        let fee = d.u64()?;
        let kind = match d.u8()? {
            1 => TxKind::Transfer { to: Address(d.hash32()?), amount: d.u64()? },
            2 => TxKind::PostTask(Box::new(Task::decode_from(&mut d)?)),
            6 => TxKind::PostTarget(Box::new(Target::decode_from(&mut d)?)),
            3 => TxKind::SubmitNano(Box::new(Finding::decode_from(&mut d)?)),
            4 => TxKind::Challenge { finding_id: d.hash32()?, stake: d.u64()? },
            5 => TxKind::RevealHoldout { epoch: d.u64()?, values: d.i32s()? },
            7 => TxKind::ProposeAuthority { next: Address(d.hash32()?) },
            8 => TxKind::AcceptAuthority,
            _ => return Err(DecErr::Bad),
        };
        let sig = Signature { scheme: d.u8()?, bytes: d.bytes()? };
        d.end()?;
        Ok(Tx { body: TxBody { nonce, from, fee, kind }, sig })
    }
}
