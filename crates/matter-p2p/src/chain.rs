//! What the network layer needs from a chain, and nothing more.
//!
//! The p2p crate knows no storage and no state machine: it is handed something
//! that can answer these questions. That keeps consensus out of the networking
//! code, and lets the whole gossip layer be tested against a toy chain before
//! it ever touches the real one.

use matter_core::hash::Hash32;
use matter_core::{Block, BlockHeader, Tx};

/// Why a block or transaction was turned away. The distinction matters: a peer
/// that sends something invalid is misbehaving and loses reputation, while a
/// block that merely arrived out of order is normal and costs nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reject {
    /// Already have it.
    Known,
    /// Does not connect to anything known yet — ask for the gap, do not punish.
    Orphan,
    /// Broke a rule. The sender is at fault.
    Invalid(String),
}

pub trait ChainView: Send + 'static {
    /// The genesis id, used as the network identifier in the handshake.
    fn genesis(&self) -> Hash32;
    fn tip(&self) -> (Hash32, u64);
    fn has_block(&self, id: &Hash32) -> bool;
    fn header_at(&self, height: u64) -> Option<BlockHeader>;
    fn block(&self, id: &Hash32) -> Option<Block>;
    fn has_tx(&self, id: &Hash32) -> bool;
    fn tx(&self, id: &Hash32) -> Option<Tx>;
    fn accept_block(&mut self, b: Block) -> Result<(), Reject>;
    fn accept_tx(&mut self, t: Tx) -> Result<(), Reject>;

    /// The raw bytes of a dataset this node holds, for serving to a peer.
    ///
    /// Datasets are named by the hash of their contents, so serving one to
    /// anybody who asks gives nothing away and cannot be abused to poison them:
    /// the asker checks what arrives against the name it asked for.
    fn dataset_raw(&mut self, _hash: &Hash32) -> Option<Vec<u8>> {
        None
    }

    /// Keep a dataset received from a peer, if the bytes are the ones asked
    /// for. Returns false when they are not, and the sender is penalised.
    fn dataset_store(&mut self, _hash: &Hash32, _bytes: &[u8]) -> bool {
        false
    }

    /// The dataset the epoch's open task needs and this node does not have.
    ///
    /// A block mined during an open task's epoch must be trained on that task's
    /// data, so a node without it can neither mine nor verify anyone else's
    /// blocks and simply drops off the chain until the epoch ends.
    fn missing_dataset(&mut self) -> Option<Hash32> {
        None
    }
}
