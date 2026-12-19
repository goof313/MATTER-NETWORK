//! Matter's peer-to-peer layer.
//!
//! There is no seed server. A node finds the network by any of four routes, and
//! once it has met one peer it learns the rest from that peer: an address given
//! on the command line, the peers it met last run, a beacon on the local
//! network, and peer exchange. Nothing in here contacts a service run by
//! anybody, which is the point — a network with a seed server has an owner.

pub mod chain;
pub mod discover;
pub mod peers;
pub mod service;
pub mod wire;

pub use chain::ChainView;
pub use peers::{AddrBook, PeerInfo};
pub use service::{Config, Service};
pub use wire::{Hello, Inv, Msg, PROTOCOL_VERSION};
