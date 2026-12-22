//! # matter-node
//!
//! The chain: state, storage, and the rules that decide what Matter accepts.
//!
//! The rules live in [`chain`] and are written against [`kv::Kv`], so the same
//! code runs over an in-memory map in tests and over redb on a real node. Two
//! checks are handed in from outside rather than computed here — re-training a
//! block's nano, and re-running a challenged one — because a node does those
//! with hardware, and keeping them out leaves the state machine pure arithmetic
//! that any node can repeat.

pub mod chain;
pub mod kv;
pub mod net;
pub mod rpc;
pub mod state;
pub mod store;
pub mod swarm;

pub use chain::{apply_block, close_epoch, genesis, settle_with, Block, ChainErr, TxErr, Verdict};
pub use kv::{apply_writes, Kv, MemKv, Overlay, Table};
pub use net::{Datasets, MiningWork, NodeChain};
pub use state::{Account, Movement, Reason, State};
pub use store::DiskKv;
pub use swarm::{Assessment, Candidate, Swarm};
