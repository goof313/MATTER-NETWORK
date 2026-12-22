//! The wire protocol.
//!
//! Every frame is a big-endian u32 length, a one-byte kind, then the payload,
//! encoded with the same canonical codec the chain uses. Lengths and counts are
//! checked against caps before anything is allocated, so a peer cannot make a
//! node reserve gigabytes by claiming a large count — the first rule of talking
//! to strangers.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use matter_core::codec::{Canonical, Dec, DecErr, Enc};
use matter_core::hash::Hash32;
use matter_core::{Block, BlockHeader, Tx};

/// Bumped only for a breaking change; peers below `MIN_VERSION` are dropped.
pub const PROTOCOL_VERSION: u16 = 1;
pub const MIN_VERSION: u16 = 1;

/// A block with a full swarm and a full transaction set is about 22 MB, so the
/// frame cap sits above that and nowhere near memory exhaustion.
pub const MAX_FRAME: usize = 32 << 20;

/// Caps on how many items one message may carry.
pub const MAX_INV: usize = 2_000;
pub const MAX_HEADERS: usize = 2_000;
pub const MAX_PEERS_PER_MSG: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hello {
    pub version: u16,
    /// The genesis block's id. A node on another chain cannot complete a
    /// handshake, so there is no way to be quietly fed the wrong history.
    pub network: Hash32,
    /// Random per process, so a node recognises and drops a dial to itself.
    pub nonce: u64,
    pub height: u64,
    pub tip: Hash32,
    /// The port this node accepts connections on, so it can be gossiped on.
    /// Zero means "do not share my address" — a node behind NAT that cannot
    /// accept inbound connections.
    pub listen_port: u16,
    pub agent: String,
}

/// An announcement: "I have this, ask if you want it."
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Inv {
    Block(Hash32),
    Tx(Hash32),
}

impl Inv {
    fn kind(&self) -> u8 {
        match self {
            Inv::Block(_) => 1,
            Inv::Tx(_) => 2,
        }
    }
    pub fn id(&self) -> Hash32 {
        match self {
            Inv::Block(h) | Inv::Tx(h) => *h,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Msg {
    Hello(Hello),
    HelloAck(Hello),
    Ping(u64),
    Pong(u64),
    GetPeers,
    Peers(Vec<SocketAddr>),
    /// Announce ids. Bodies are never flooded; a peer asks for what it lacks.
    Inv(Vec<Inv>),
    GetData(Vec<Inv>),
    Block(Box<Block>),
    Tx(Box<Tx>),
    GetHeaders {
        from_height: u64,
        count: u16,
    },
    Headers(Vec<BlockHeader>),
    /// Asked for something this node does not have, so the asker stops waiting.
    NotFound(Vec<Inv>),
    /// Ask a peer for one chunk of a dataset, by the hash of the whole thing.
    ///
    /// A block mined during a task's epoch must be trained on that task's data,
    /// so a node that cannot get the data can neither mine nor check anyone
    /// else's blocks. Tasks carried a URL that nothing fetched, which meant in
    /// practice that only whoever already had the file could work a task, and a
    /// URL that stopped answering would have stalled every node at once.
    ///
    /// Datasets are named by the hash of their contents, so they can be fetched
    /// from anyone: a peer either sends bytes that hash to the name asked for,
    /// or what it sends is discarded. Nothing else about the peer matters.
    GetDataset {
        hash: Hash32,
        chunk: u32,
    },
    /// One chunk of a dataset, with how many there are in total.
    DatasetChunk {
        hash: Hash32,
        chunk: u32,
        chunks: u32,
        bytes: Vec<u8>,
    },
}

/// Bytes of a dataset carried in one message.
///
/// Small enough that a peer cannot be made to buffer much for a request that is
/// never completed, and large enough that a sizeable dataset does not take
/// thousands of round trips.
pub const DATASET_CHUNK: usize = 1 << 20;

/// The most chunks a dataset may be split into, which bounds how large one can
/// be at 4 GiB and bounds what a peer will try to assemble.
pub const MAX_DATASET_CHUNKS: u32 = 4096;

const K_HELLO: u8 = 1;
const K_HELLO_ACK: u8 = 2;
const K_PING: u8 = 3;
const K_PONG: u8 = 4;
const K_GET_PEERS: u8 = 5;
const K_PEERS: u8 = 6;
const K_INV: u8 = 7;
const K_GET_DATA: u8 = 8;
const K_BLOCK: u8 = 9;
const K_TX: u8 = 10;
const K_GET_HEADERS: u8 = 11;
const K_HEADERS: u8 = 12;
const K_NOT_FOUND: u8 = 13;
const K_GET_DATASET: u8 = 14;
const K_DATASET_CHUNK: u8 = 15;

fn enc_hello(e: &mut Enc, h: &Hello) {
    e.u16(h.version).fixed(&h.network).u64(h.nonce).u64(h.height).fixed(&h.tip).u16(h.listen_port).str(&h.agent);
}

fn dec_hello(d: &mut Dec) -> Result<Hello, DecErr> {
    let h = Hello {
        version: d.u16()?,
        network: d.hash32()?,
        nonce: d.u64()?,
        height: d.u64()?,
        tip: d.hash32()?,
        listen_port: d.u16()?,
        agent: d.str()?,
    };
    // A peer does not get to set an unbounded agent string.
    if h.agent.len() > 64 {
        return Err(DecErr::Bad);
    }
    Ok(h)
}

fn enc_addr(e: &mut Enc, a: &SocketAddr) {
    match a.ip() {
        IpAddr::V4(v4) => {
            e.u8(4).fixed(&v4.octets());
        }
        IpAddr::V6(v6) => {
            e.u8(6).fixed(&v6.octets());
        }
    }
    e.u16(a.port());
}

fn dec_addr(d: &mut Dec) -> Result<SocketAddr, DecErr> {
    let ip = match d.u8()? {
        4 => {
            let mut o = [0u8; 4];
            o.copy_from_slice(&d.bytes_n(4)?);
            IpAddr::V4(Ipv4Addr::from(o))
        }
        6 => {
            let mut o = [0u8; 16];
            o.copy_from_slice(&d.bytes_n(16)?);
            IpAddr::V6(Ipv6Addr::from(o))
        }
        _ => return Err(DecErr::Bad),
    };
    Ok(SocketAddr::new(ip, d.u16()?))
}

fn enc_invs(e: &mut Enc, v: &[Inv]) {
    e.u32(v.len() as u32);
    for i in v {
        e.u8(i.kind()).fixed(&i.id());
    }
}

fn dec_invs(d: &mut Dec) -> Result<Vec<Inv>, DecErr> {
    let n = d.u32()? as usize;
    if n > MAX_INV {
        return Err(DecErr::Bad);
    }
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let k = d.u8()?;
        let h = d.hash32()?;
        v.push(match k {
            1 => Inv::Block(h),
            2 => Inv::Tx(h),
            _ => return Err(DecErr::Bad),
        });
    }
    Ok(v)
}

impl Msg {
    pub fn kind(&self) -> u8 {
        match self {
            Msg::Hello(_) => K_HELLO,
            Msg::HelloAck(_) => K_HELLO_ACK,
            Msg::Ping(_) => K_PING,
            Msg::Pong(_) => K_PONG,
            Msg::GetPeers => K_GET_PEERS,
            Msg::Peers(_) => K_PEERS,
            Msg::Inv(_) => K_INV,
            Msg::GetData(_) => K_GET_DATA,
            Msg::Block(_) => K_BLOCK,
            Msg::Tx(_) => K_TX,
            Msg::GetHeaders { .. } => K_GET_HEADERS,
            Msg::Headers(_) => K_HEADERS,
            Msg::NotFound(_) => K_NOT_FOUND,
            Msg::GetDataset { .. } => K_GET_DATASET,
            Msg::DatasetChunk { .. } => K_DATASET_CHUNK,
        }
    }

    /// A short name for logs and peer-misbehaviour reports.
    pub fn name(&self) -> &'static str {
        match self {
            Msg::Hello(_) => "hello",
            Msg::HelloAck(_) => "hello-ack",
            Msg::Ping(_) => "ping",
            Msg::Pong(_) => "pong",
            Msg::GetPeers => "get-peers",
            Msg::Peers(_) => "peers",
            Msg::Inv(_) => "inv",
            Msg::GetData(_) => "get-data",
            Msg::Block(_) => "block",
            Msg::Tx(_) => "tx",
            Msg::GetHeaders { .. } => "get-headers",
            Msg::Headers(_) => "headers",
            Msg::NotFound(_) => "not-found",
            Msg::GetDataset { .. } => "get-dataset",
            Msg::DatasetChunk { .. } => "dataset-chunk",
        }
    }

    pub fn payload(&self) -> Vec<u8> {
        let mut e = Enc::new();
        match self {
            Msg::Hello(h) | Msg::HelloAck(h) => enc_hello(&mut e, h),
            Msg::Ping(n) | Msg::Pong(n) => {
                e.u64(*n);
            }
            Msg::GetPeers => {}
            Msg::Peers(v) => {
                e.u32(v.len() as u32);
                for a in v {
                    enc_addr(&mut e, a);
                }
            }
            Msg::Inv(v) | Msg::GetData(v) | Msg::NotFound(v) => enc_invs(&mut e, v),
            Msg::Block(b) => {
                e.fixed(&b.encode());
            }
            Msg::Tx(t) => {
                e.fixed(&t.encode());
            }
            Msg::GetHeaders { from_height, count } => {
                e.u64(*from_height).u16(*count);
            }
            Msg::Headers(v) => {
                e.u32(v.len() as u32);
                for h in v {
                    e.bytes(&h.encode());
                }
            }
            Msg::GetDataset { hash, chunk } => {
                e.fixed(hash).u32(*chunk);
            }
            Msg::DatasetChunk { hash, chunk, chunks, bytes } => {
                e.fixed(hash).u32(*chunk).u32(*chunks).bytes(bytes);
            }
        }
        e.finish()
    }

    /// The whole frame: length, kind, payload.
    pub fn frame(&self) -> Vec<u8> {
        let p = self.payload();
        let mut out = Vec::with_capacity(p.len() + 5);
        out.extend_from_slice(&((p.len() as u32) + 1).to_be_bytes());
        out.push(self.kind());
        out.extend_from_slice(&p);
        out
    }

    pub fn decode(kind: u8, p: &[u8]) -> Result<Msg, DecErr> {
        let mut d = Dec::new(p);
        let m = match kind {
            K_HELLO => Msg::Hello(dec_hello(&mut d)?),
            K_HELLO_ACK => Msg::HelloAck(dec_hello(&mut d)?),
            K_PING => Msg::Ping(d.u64()?),
            K_PONG => Msg::Pong(d.u64()?),
            K_GET_PEERS => Msg::GetPeers,
            K_PEERS => {
                let n = d.u32()? as usize;
                if n > MAX_PEERS_PER_MSG {
                    return Err(DecErr::Bad);
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(dec_addr(&mut d)?);
                }
                Msg::Peers(v)
            }
            K_INV => Msg::Inv(dec_invs(&mut d)?),
            K_GET_DATA => Msg::GetData(dec_invs(&mut d)?),
            K_NOT_FOUND => Msg::NotFound(dec_invs(&mut d)?),
            K_BLOCK => return Ok(Msg::Block(Box::new(Block::decode(p)?))),
            K_TX => return Ok(Msg::Tx(Box::new(Tx::decode(p)?))),
            K_GET_HEADERS => Msg::GetHeaders { from_height: d.u64()?, count: d.u16()? },
            K_HEADERS => {
                let n = d.u32()? as usize;
                if n > MAX_HEADERS {
                    return Err(DecErr::Bad);
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(BlockHeader::decode(&d.bytes()?)?);
                }
                Msg::Headers(v)
            }
            K_GET_DATASET => Msg::GetDataset { hash: d.hash32()?, chunk: d.u32()? },
            K_DATASET_CHUNK => {
                let hash = d.hash32()?;
                let chunk = d.u32()?;
                let chunks = d.u32()?;
                // Checked before the bytes are taken, so a peer cannot describe
                // a dataset larger than anything will ever be asked to hold.
                if chunks == 0 || chunks > MAX_DATASET_CHUNKS || chunk >= chunks {
                    return Err(DecErr::Bad);
                }
                let bytes = d.bytes()?;
                if bytes.len() > DATASET_CHUNK {
                    return Err(DecErr::Bad);
                }
                Msg::DatasetChunk { hash, chunk, chunks, bytes }
            }
            _ => return Err(DecErr::Bad),
        };
        d.end()?;
        Ok(m)
    }
}
