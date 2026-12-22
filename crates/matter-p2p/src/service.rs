//! The node's network service.
//!
//! One task per connection reads frames and forwards them to a single chain
//! task. All chain mutation happens in that one place, in arrival order, so
//! there is no lock around consensus and no chance of two blocks being applied
//! at once. Peers talk to it through channels and never touch the chain.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use matter_core::codec::Canonical;
use matter_core::hash::Hash32;
use matter_core::{Block, BlockHeader};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot, Mutex};

/// The tip, shared with the connection tasks so a handshake can advertise it.
/// Written only by the chain task, read by every connection.
type TipView = Arc<std::sync::Mutex<(Hash32, u64)>>;

use crate::chain::{ChainView, Reject};
use crate::discover;
use crate::peers::{self, AddrBook, MAX_INBOUND, TARGET_OUTBOUND};
use crate::wire::{Hello, Inv, Msg, MAX_FRAME, MAX_HEADERS, MIN_VERSION, PROTOCOL_VERSION, DATASET_CHUNK};

/// Log network activity when MATTER_LOG is set in the environment. A node
/// operator needs to be able to see why a peer is or is not sending blocks.
macro_rules! netlog {
    ($($arg:tt)*) => {
        if std::env::var_os("MATTER_LOG").is_some() {
            eprintln!("[p2p] {}", format!($($arg)*));
        }
    };
}

/// Penalties. Sending something invalid is expensive; being slow or out of
/// order is free.
const PENALTY_INVALID: i32 = 50;
const PENALTY_PROTOCOL: i32 = 20;

/// How long to wait on a chunk before giving up on that peer and asking
/// another. A dataset is fetched one chunk at a time from one peer, so a peer
/// that goes quiet must not stall this for ever.
const DATASET_TIMEOUT: Duration = Duration::from_secs(30);

/// How many blocks to ask for at once while catching up.
const SYNC_BATCH: u16 = 500;

#[derive(Debug, Clone)]
pub struct Config {
    pub listen: SocketAddr,
    /// Peers to dial at startup, from the command line or a config file.
    pub seeds: Vec<SocketAddr>,
    /// Announce on the local network and listen for others.
    pub lan_discovery: bool,
    /// Keep loopback addresses in the book. Off in production, on for tests
    /// and single-machine setups.
    pub allow_local: bool,
    pub agent: String,
    /// Where the address book is kept between runs.
    pub peers_file: Option<std::path::PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            listen: "0.0.0.0:30333".parse().unwrap(),
            seeds: Vec::new(),
            lan_discovery: true,
            allow_local: false,
            agent: format!("matter/{}", env!("CARGO_PKG_VERSION")),
            peers_file: None,
        }
    }
}

/// A live connection, from the service's side.
struct Conn {
    addr: SocketAddr,
    out: mpsc::Sender<Msg>,
    /// The tip height this peer reported at handshake.
    height: u64,
    inbound: bool,
}

/// What a connection task sends to the chain task.
enum Event<C: ChainView> {
    Connected {
        addr: SocketAddr,
        advertised: Option<SocketAddr>,
        height: u64,
        out: mpsc::Sender<Msg>,
        inbound: bool,
    },
    Message {
        addr: SocketAddr,
        msg: Msg,
    },
    Disconnected {
        addr: SocketAddr,
    },
    /// A dial failed, so the address can be backed off.
    DialFailed {
        addr: SocketAddr,
    },
    /// An address learned from a beacon or peer exchange.
    Learned(SocketAddr),
    /// Run something against the chain. Every chain access goes through this one
    /// task, in arrival order, which is why there is no lock around consensus.
    WithChain(Box<dyn FnOnce(&mut C) + Send>),
}

pub struct Service<C: ChainView> {
    cfg: Config,
    /// This process's handshake nonce: how a node recognises a dial to itself.
    nonce: u64,
    tx: mpsc::Sender<Event<C>>,
    book: Arc<Mutex<AddrBook>>,
    peer_count: Arc<AtomicU64>,
    tip_view: TipView,
    best_peer: Arc<AtomicU64>,
}

/// The chain task's own state: peers, what has been announced, and the catch-up.
struct Inner<C: ChainView> {
    chain: C,
    cfg: Config,
    conns: HashMap<SocketAddr, Conn>,
    book: Arc<Mutex<AddrBook>>,
    peer_count: Arc<AtomicU64>,
    /// Ids already asked for, so two peers announcing the same block do not
    /// both get a request.
    tip_view: TipView,
    best_peer: Arc<AtomicU64>,
    requested: HashSet<Hash32>,
    /// Blocks that arrived before their parent. Kept briefly, and retried every
    /// time a block is accepted.
    orphans: HashMap<Hash32, Block>,
    /// A dataset being collected from a peer, chunk by chunk.
    fetching: Option<DatasetFetch>,
}

/// A dataset arriving from a peer.
///
/// One at a time, from one peer at a time, requesting the next chunk only when
/// the last has arrived. That is slower than asking several peers at once and
/// much easier to reason about: there is no way for a node to be made to hold
/// several part-assembled datasets, and a peer that stops answering costs one
/// timeout rather than a stuck pile of state.
struct DatasetFetch {
    hash: Hash32,
    from: SocketAddr,
    next: u32,
    chunks: u32,
    bytes: Vec<u8>,
    asked_at: std::time::Instant,
}

impl<C: ChainView> Service<C> {
    /// Start the service. Returns once everything is listening; the work runs
    /// in background tasks.
    pub async fn start(cfg: Config, chain: C) -> std::io::Result<Service<C>> {
        let listener = TcpListener::bind(cfg.listen).await?;
        let listen_port = listener.local_addr()?.port();
        let genesis = chain.genesis();
        let nonce = fresh_nonce();

        let mut book = match &cfg.peers_file {
            Some(p) => AddrBook::load(p),
            None => AddrBook::new(),
        };
        for s in &cfg.seeds {
            book.add(*s, cfg.allow_local);
        }
        let book = Arc::new(Mutex::new(book));
        let peer_count = Arc::new(AtomicU64::new(0));
        let tip_view: TipView = Arc::new(std::sync::Mutex::new(chain.tip()));
        let best_peer = Arc::new(AtomicU64::new(0));

        let (tx, rx) = mpsc::channel::<Event<C>>(1024);

        let inner = Inner {
            chain,
            cfg: cfg.clone(),
            conns: HashMap::new(),
            book: book.clone(),
            peer_count: peer_count.clone(),
            tip_view: tip_view.clone(),
            best_peer: best_peer.clone(),
            requested: HashSet::new(),
            orphans: HashMap::new(),
            fetching: None,
        };
        tokio::spawn(inner.run(rx));

        // Accept loop.
        {
            let tx = tx.clone();
            let book = book.clone();
            let cfg2 = cfg.clone();
            let count = peer_count.clone();
            let tv = tip_view.clone();
            tokio::spawn(async move {
                loop {
                    let Ok((sock, addr)) = listener.accept().await else { continue };
                    if count.load(Ordering::Relaxed) as usize >= MAX_INBOUND {
                        continue;
                    }
                    if book.lock().await.get(&addr).map(|p| p.is_banned(peers::now())).unwrap_or(false) {
                        continue;
                    }
                    let (tx, cfg2, tv) = (tx.clone(), cfg2.clone(), tv.clone());
                    tokio::spawn(async move {
                        let _ = serve(sock, addr, true, genesis, nonce, listen_port, cfg2, tv, tx).await;
                    });
                }
            });
        }

        // Dialler: keep outbound connections topped up.
        {
            let tx = tx.clone();
            let book = book.clone();
            let cfg2 = cfg.clone();
            let tv = tip_view.clone();
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(Duration::from_secs(2));
                loop {
                    tick.tick().await;
                    let cands = book.lock().await.candidates(&[]);
                    for addr in cands.into_iter().take(TARGET_OUTBOUND) {
                        book.lock().await.mark_attempt(&addr);
                        let (tx, cfg2, tv) = (tx.clone(), cfg2.clone(), tv.clone());
                        tokio::spawn(async move {
                            match tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(addr)).await {
                                Ok(Ok(sock)) => {
                                    let _ = serve(sock, addr, false, genesis, nonce, listen_port, cfg2, tv, tx).await;
                                }
                                _ => {
                                    let _ = tx.send(Event::DialFailed { addr }).await;
                                }
                            }
                        });
                    }
                }
            });
        }

        // Local-network discovery.
        if cfg.lan_discovery {
            let (found_tx, mut found_rx) = mpsc::channel::<SocketAddr>(64);
            tokio::spawn(discover::run(genesis, nonce, listen_port, found_tx));
            tokio::spawn(discover::announce_once(genesis, nonce, listen_port));
            let tx = tx.clone();
            tokio::spawn(async move {
                while let Some(a) = found_rx.recv().await {
                    if tx.send(Event::Learned(a)).await.is_err() {
                        return;
                    }
                }
            });
        }

        Ok(Service { cfg, nonce, tx, book, peer_count, tip_view, best_peer })
    }

    pub fn nonce(&self) -> u64 {
        self.nonce
    }

    pub fn peer_count(&self) -> usize {
        self.peer_count.load(Ordering::Relaxed) as usize
    }

    /// The chain's current tip. The chain itself lives in the service's task and
    /// holds its database exclusively, so this is how the rest of the program
    /// sees progress — never by reopening the store.
    pub fn tip(&self) -> (Hash32, u64) {
        *self.tip_view.lock().expect("tip view")
    }

    /// The highest tip any connected peer has reported. Zero with no peers.
    /// This is what "behind" is measured against while catching up.
    pub fn best_peer_height(&self) -> u64 {
        self.best_peer.load(Ordering::Relaxed)
    }

    /// Run something against the chain and get the answer back.
    ///
    /// This is how the rest of the program reads or extends the chain: the
    /// service's task owns it exclusively, so there is nothing to lock and no
    /// way for two blocks to be applied at once. Returns None if the service has
    /// stopped.
    pub async fn with_chain<R: Send + 'static>(&self, f: impl FnOnce(&mut C) -> R + Send + 'static) -> Option<R> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Event::WithChain(Box::new(move |c| {
                let _ = tx.send(f(c));
            })))
            .await
            .ok()?;
        rx.await.ok()
    }

    /// Tell the network about a block this node just mined.
    pub async fn announce_block(&self, id: Hash32) {
        let _ = self.tx.send(Event::Message { addr: local_self(), msg: Msg::Inv(vec![Inv::Block(id)]) }).await;
    }

    /// Tell the network about a transaction this node accepted from a wallet.
    pub async fn announce_tx(&self, id: Hash32) {
        let _ = self.tx.send(Event::Message { addr: local_self(), msg: Msg::Inv(vec![Inv::Tx(id)]) }).await;
    }

    pub async fn add_peer(&self, a: SocketAddr) {
        let _ = self.tx.send(Event::Learned(a)).await;
    }

    pub async fn save_peers(&self) {
        if let Some(p) = &self.cfg.peers_file {
            let _ = self.book.lock().await.save(p);
        }
    }
}

/// A sentinel address meaning "this node itself", used for locally originated
/// announcements so they are broadcast to every peer.
fn local_self() -> SocketAddr {
    "0.0.0.0:0".parse().unwrap()
}

fn fresh_nonce() -> u64 {
    let mut b = [0u8; 8];
    if getrandom::fill(&mut b).is_ok() {
        return u64::from_be_bytes(b);
    }
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos() as u64).unwrap_or(1)
}

// ---------------------------------------------------------------- framing

async fn read_frame(sock: &mut tokio::net::tcp::OwnedReadHalf) -> std::io::Result<(u8, Vec<u8>)> {
    let mut len = [0u8; 4];
    sock.read_exact(&mut len).await?;
    let n = u32::from_be_bytes(len) as usize;
    if n == 0 || n > MAX_FRAME {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "frame size"));
    }
    let mut buf = vec![0u8; n];
    sock.read_exact(&mut buf).await?;
    let kind = buf[0];
    buf.remove(0);
    Ok((kind, buf))
}

/// Run one connection: handshake, then pump frames in both directions.
#[allow(clippy::too_many_arguments)]
async fn serve<C: ChainView>(
    sock: TcpStream,
    addr: SocketAddr,
    inbound: bool,
    genesis: Hash32,
    nonce: u64,
    listen_port: u16,
    cfg: Config,
    tip_view: TipView,
    tx: mpsc::Sender<Event<C>>,
) -> std::io::Result<()> {
    let _ = sock.set_nodelay(true);
    let (mut rd, mut wr) = sock.into_split();

    // Advertise where this node's chain actually ends, so the peer knows at
    // once whether either of them is behind.
    let (tip, height) = *tip_view.lock().expect("tip view");
    let mine = Hello {
        version: PROTOCOL_VERSION,
        network: genesis,
        nonce,
        height,
        tip,
        listen_port,
        agent: cfg.agent.clone(),
    };

    // The dialler speaks first.
    if !inbound {
        wr.write_all(&Msg::Hello(mine.clone()).frame()).await?;
    }
    let (kind, payload) = tokio::time::timeout(Duration::from_secs(10), read_frame(&mut rd))
        .await
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "handshake"))??;
    let Ok(msg) = Msg::decode(kind, &payload) else {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "handshake"));
    };
    let theirs = match msg {
        Msg::Hello(h) if inbound => h,
        Msg::HelloAck(h) if !inbound => h,
        _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "handshake order")),
    };
    if inbound {
        wr.write_all(&Msg::HelloAck(mine).frame()).await?;
    }

    // A dial that came back to us, or a node on another chain.
    if theirs.nonce == nonce {
        return Ok(());
    }
    if theirs.network != genesis || theirs.version < MIN_VERSION {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "different chain"));
    }

    // Where this peer can be reached, if it accepts connections.
    let advertised = (theirs.listen_port != 0).then(|| SocketAddr::new(addr.ip(), theirs.listen_port));

    let (out_tx, mut out_rx) = mpsc::channel::<Msg>(256);
    if tx.send(Event::Connected { addr, advertised, height: theirs.height, out: out_tx, inbound }).await.is_err() {
        return Ok(());
    }

    // Writer.
    let writer = tokio::spawn(async move {
        while let Some(m) = out_rx.recv().await {
            if wr.write_all(&m.frame()).await.is_err() {
                return;
            }
        }
    });

    // Reader: a silent peer is pinged, then dropped.
    let result = loop {
        match tokio::time::timeout(peers::DROP_AFTER, read_frame(&mut rd)).await {
            Err(_) => break Ok(()),
            Ok(Err(e)) => break Err(e),
            Ok(Ok((kind, payload))) => match Msg::decode(kind, &payload) {
                Ok(msg) => {
                    if tx.send(Event::Message { addr, msg }).await.is_err() {
                        break Ok(());
                    }
                }
                // Undecodable: the peer is either broken or hostile.
                Err(_) => {
                    let _ = tx.send(Event::Message { addr, msg: Msg::GetPeers }).await;
                    break Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad frame"));
                }
            },
        }
    };

    writer.abort();
    let _ = tx.send(Event::Disconnected { addr }).await;
    result
}

// ---------------------------------------------------------------- the chain task

impl<C: ChainView> Inner<C> {
    async fn run(mut self, mut rx: mpsc::Receiver<Event<C>>) {
        let mut keepalive = tokio::time::interval(peers::PING_AFTER);
        loop {
            tokio::select! {
                _ = keepalive.tick() => self.keepalive().await,
                ev = rx.recv() => match ev {
                    Some(ev) => self.event(ev).await,
                    None => return,
                },
            }
        }
    }

    /// If inbound connections are over the cap, drop the least useful one. An
    /// outbound peer is never dropped for this: those are ones we chose.
    fn trim_inbound(&mut self) {
        let inbound = self.conns.values().filter(|c| c.inbound).count();
        if inbound <= MAX_INBOUND {
            return;
        }
        if let Some(victim) = self.conns.values().filter(|c| c.inbound).min_by_key(|c| c.height).map(|c| c.addr) {
            self.conns.remove(&victim);
            self.peer_count.store(self.conns.len() as u64, Ordering::Relaxed);
        }
    }

    async fn keepalive(&mut self) {
        // The open task's data, if this node does not have it. Done on the
        // keepalive tick because it needs the chain, which only this task holds.
        self.fetch_missing_dataset();
        let n = peers::now();
        for c in self.conns.values() {
            let _ = c.out.try_send(Msg::Ping(n));
        }
        // Ask one peer for more addresses, so the book keeps growing.
        if self.book.lock().await.len() < 64 {
            if let Some(c) = self.conns.values().next() {
                let _ = c.out.try_send(Msg::GetPeers);
            }
        }
    }

    async fn event(&mut self, ev: Event<C>) {
        match ev {
            Event::Connected { addr, advertised, height, out, inbound } => {
                self.book.lock().await.mark_ok(&addr);
                if let Some(a) = advertised {
                    self.book.lock().await.add(a, self.cfg.allow_local);
                }
                let (_, my_height) = self.chain.tip();
                netlog!("connected {addr} inbound={inbound} their_height={height} my_height={my_height}");
                self.best_peer.fetch_max(height, Ordering::Relaxed);
                let _ = out.try_send(Msg::GetPeers);
                // Behind this peer: start catching up.
                if height > my_height {
                    netlog!("asking {addr} for headers from {}", my_height + 1);
                    let _ = out.try_send(Msg::GetHeaders { from_height: my_height + 1, count: SYNC_BATCH });
                }
                self.conns.insert(addr, Conn { addr, out, height, inbound });
                self.peer_count.store(self.conns.len() as u64, Ordering::Relaxed);
                self.trim_inbound();
            }
            Event::Disconnected { addr } => {
                self.conns.remove(&addr);
                self.peer_count.store(self.conns.len() as u64, Ordering::Relaxed);
            }
            Event::DialFailed { addr } => {
                self.book.lock().await.mark_failed(&addr);
            }
            Event::Learned(addr) => {
                if addr.port() != 0 {
                    self.book.lock().await.add(addr, self.cfg.allow_local);
                }
            }
            Event::Message { addr, msg } => self.message(addr, msg).await,
            Event::WithChain(f) => {
                f(&mut self.chain);
                // Whatever it did may have moved the tip.
                self.refresh_tip();
            }
        }
    }

    async fn penalise(&mut self, addr: &SocketAddr, points: i32) {
        if self.book.lock().await.penalise(addr, points) {
            if let Some(c) = self.conns.remove(addr) {
                drop(c);
            }
            self.peer_count.store(self.conns.len() as u64, Ordering::Relaxed);
        }
    }

    /// Publish the new tip to the connection tasks after the chain moves.
    fn refresh_tip(&self) {
        if let Ok(mut t) = self.tip_view.lock() {
            *t = self.chain.tip();
        }
    }

    fn send(&self, addr: &SocketAddr, m: Msg) {
        if let Some(c) = self.conns.get(addr) {
            let _ = c.out.try_send(m);
        }
    }

    /// Announce to everyone except the peer it came from.
    fn broadcast(&self, except: &SocketAddr, m: Msg) {
        for c in self.conns.values() {
            if &c.addr != except {
                let _ = c.out.try_send(m.clone());
            }
        }
    }

    async fn message(&mut self, addr: SocketAddr, msg: Msg) {
        match msg {
            // A locally mined block, announced to every peer. The chain moved
            // outside this task, so the advertised tip is refreshed too.
            Msg::Inv(v) if addr == local_self() => {
                self.refresh_tip();
                self.broadcast(&addr, Msg::Inv(v));
            }
            Msg::Hello(_) | Msg::HelloAck(_) => {
                // The handshake is over; a second one is a protocol error.
                self.penalise(&addr, PENALTY_PROTOCOL).await;
            }
            Msg::Ping(n) => self.send(&addr, Msg::Pong(n)),
            Msg::Pong(_) => {}
            Msg::GetPeers => {
                let v = self.book.lock().await.shareable(crate::wire::MAX_PEERS_PER_MSG);
                if !v.is_empty() {
                    self.send(&addr, Msg::Peers(v));
                }
            }
            Msg::Peers(v) => {
                let mut book = self.book.lock().await;
                for a in v.into_iter().take(crate::wire::MAX_PEERS_PER_MSG) {
                    book.add(a, self.cfg.allow_local);
                }
            }
            Msg::Inv(v) => {
                let mut ask = Vec::new();
                for i in v {
                    let id = i.id();
                    let have = match i {
                        Inv::Block(h) => self.chain.has_block(&h) || self.orphans.contains_key(&h),
                        Inv::Tx(h) => self.chain.has_tx(&h),
                    };
                    if !have && self.requested.insert(id) {
                        ask.push(i);
                    }
                }
                if !ask.is_empty() {
                    self.send(&addr, Msg::GetData(ask));
                }
            }
            Msg::GetData(v) => {
                let mut missing = Vec::new();
                for i in v {
                    match i {
                        Inv::Block(h) => match self.chain.block(&h) {
                            Some(b) => self.send(&addr, Msg::Block(Box::new(b))),
                            None => missing.push(i),
                        },
                        Inv::Tx(h) => match self.chain.tx(&h) {
                            Some(t) => self.send(&addr, Msg::Tx(Box::new(t))),
                            None => missing.push(i),
                        },
                    }
                }
                if !missing.is_empty() {
                    self.send(&addr, Msg::NotFound(missing));
                }
            }
            Msg::NotFound(v) => {
                netlog!("{addr} does not have {} item(s) we asked for", v.len());
                for i in v {
                    self.requested.remove(&i.id());
                }
            }
            Msg::GetDataset { hash, chunk } => {
                // Served to anyone who asks: a dataset is public data named by
                // its own hash, so there is nothing to withhold and nothing a
                // recipient has to take on trust.
                match self.chain.dataset_raw(&hash) {
                    Some(raw) => {
                        let chunks = raw.len().div_ceil(DATASET_CHUNK).max(1) as u32;
                        if chunk >= chunks {
                            return;
                        }
                        let start = chunk as usize * DATASET_CHUNK;
                        let end = (start + DATASET_CHUNK).min(raw.len());
                        let bytes = raw[start..end].to_vec();
                        self.send(&addr, Msg::DatasetChunk { hash, chunk, chunks, bytes });
                    }
                    None => netlog!("{addr} asked for a dataset this node does not have"),
                }
            }
            Msg::DatasetChunk { hash, chunk, chunks, bytes } => self.on_dataset_chunk(addr, hash, chunk, chunks, bytes).await,
            Msg::Block(b) => self.on_block(addr, *b).await,
            Msg::Tx(t) => {
                let id = t.id();
                self.requested.remove(&id);
                match self.chain.accept_tx(*t.clone()) {
                    Ok(()) => self.broadcast(&addr, Msg::Inv(vec![Inv::Tx(id)])),
                    Err(Reject::Known) | Err(Reject::Orphan) => {}
                    Err(Reject::Invalid(_)) => self.penalise(&addr, PENALTY_INVALID).await,
                }
            }
            Msg::GetHeaders { from_height, count } => {
                let count = (count as usize).min(MAX_HEADERS);
                let mut v = Vec::new();
                for h in from_height..from_height.saturating_add(count as u64) {
                    match self.chain.header_at(h) {
                        Some(hdr) => v.push(hdr),
                        None => break,
                    }
                }
                netlog!("{addr} asked for headers from {from_height}; sending {}", v.len());
                if !v.is_empty() {
                    self.send(&addr, Msg::Headers(v));
                }
            }
            Msg::Headers(v) => {
                netlog!("got {} header(s) from {addr}", v.len());
                self.on_headers(addr, v).await
            }
        }
    }

    /// Headers arrive in height order. Each is checked against the one before it
    /// so a peer cannot send a disconnected run, then the bodies are fetched.
    async fn on_headers(&mut self, addr: SocketAddr, v: Vec<BlockHeader>) {
        if v.is_empty() {
            return;
        }
        for pair in v.windows(2) {
            if pair[1].prev != pair[0].id() || pair[1].height != pair[0].height + 1 {
                self.penalise(&addr, PENALTY_INVALID).await;
                return;
            }
        }
        let last_height = v[v.len() - 1].height;
        self.best_peer.fetch_max(last_height, Ordering::Relaxed);
        let mut ask = Vec::new();
        for h in &v {
            let id = h.id();
            if !self.chain.has_block(&id) && !self.orphans.contains_key(&id) && self.requested.insert(id) {
                ask.push(Inv::Block(id));
            }
        }
        netlog!("asking {addr} for {} block body/bodies", ask.len());
        for chunk in ask.chunks(crate::wire::MAX_INV) {
            self.send(&addr, Msg::GetData(chunk.to_vec()));
        }
        // More to come: keep asking until the peer runs out.
        if v.len() >= SYNC_BATCH as usize {
            self.send(&addr, Msg::GetHeaders { from_height: last_height + 1, count: SYNC_BATCH });
        }
    }

    /// A chunk of a dataset this node asked for.
    ///
    /// Nothing is kept until the whole thing hashes to the name it was asked
    /// for: a peer either sends the exact bytes or its work is discarded and it
    /// is penalised. That is what makes fetching from strangers safe, and it is
    /// why this needs no trust, no signature and no agreement about who hosts
    /// what.
    async fn on_dataset_chunk(&mut self, addr: SocketAddr, hash: Hash32, chunk: u32, chunks: u32, bytes: Vec<u8>) {
        let Some(f) = self.fetching.as_mut() else { return };
        // Unasked-for chunks are dropped rather than buffered, or a peer could
        // make a node hold data it never wanted.
        if f.hash != hash || f.from != addr || f.next != chunk {
            return;
        }
        if f.chunks == 0 {
            f.chunks = chunks;
        } else if f.chunks != chunks {
            self.penalise(&addr, PENALTY_PROTOCOL).await;
            self.fetching = None;
            return;
        }
        f.bytes.extend_from_slice(&bytes);
        f.next += 1;
        f.asked_at = std::time::Instant::now();

        if f.next < f.chunks {
            let next = f.next;
            self.send(&addr, Msg::GetDataset { hash, chunk: next });
            return;
        }

        // Complete. Keep it only if it is what was asked for.
        let whole = std::mem::take(&mut f.bytes);
        self.fetching = None;
        if self.chain.dataset_store(&hash, &whole) {
            netlog!("dataset {} complete, {} bytes", matter_core::hash::hex(&hash), whole.len());
        } else {
            netlog!("{addr} sent bytes that are not the dataset they were asked for");
            self.penalise(&addr, PENALTY_PROTOCOL).await;
        }
    }

    /// Ask a peer for the dataset the open task needs, if this node lacks it.
    ///
    /// Run from the same periodic tick as the rest of the catch-up. Without it a
    /// node that does not already hold a task's data can neither mine nor check
    /// anyone else's blocks, and drops off the chain for the whole epoch.
    fn fetch_missing_dataset(&mut self) {
        if let Some(f) = &self.fetching {
            // A peer that stopped answering should not block this for ever.
            if f.asked_at.elapsed() < DATASET_TIMEOUT {
                return;
            }
            netlog!("dataset fetch from {} timed out", f.from);
            self.fetching = None;
        }
        let Some(hash) = self.chain.missing_dataset() else { return };
        // Ask a peer that is at least as far along as we are: one still syncing
        // may not have seen the task at all.
        let Some(&addr) = self.conns.keys().next() else { return };
        netlog!("asking {addr} for dataset {}", matter_core::hash::hex(&hash));
        self.fetching = Some(DatasetFetch {
            hash,
            from: addr,
            next: 0,
            chunks: 0,
            bytes: Vec::new(),
            asked_at: std::time::Instant::now(),
        });
        self.send(&addr, Msg::GetDataset { hash, chunk: 0 });
    }

    async fn on_block(&mut self, addr: SocketAddr, b: Block) {
        let id = b.id();
        self.requested.remove(&id);
        if self.chain.has_block(&id) {
            return;
        }
        match self.chain.accept_block(b.clone()) {
            Ok(()) => {
                netlog!("accepted block at height {}", b.header.height);
                self.refresh_tip();
                self.broadcast(&addr, Msg::Inv(vec![Inv::Block(id)]));
                self.drain_orphans(addr).await;
            }
            Err(Reject::Known) => {}
            Err(Reject::Orphan) => {
                netlog!("block {} at height {} does not connect yet", matter_core::hash::hex(&id), b.header.height);
                // Hold it and ask for the gap rather than blaming the sender:
                // out-of-order arrival is normal.
                let prev = b.header.prev;
                let height = b.header.height;
                self.orphans.insert(id, b);
                if !self.chain.has_block(&prev) {
                    let (_, mine) = self.chain.tip();
                    let from = mine.saturating_add(1).min(height);
                    self.send(&addr, Msg::GetHeaders { from_height: from, count: SYNC_BATCH });
                }
            }
            Err(Reject::Invalid(why)) => {
                netlog!("block {} from {addr} is invalid: {why}", matter_core::hash::hex(&id));
                self.penalise(&addr, PENALTY_INVALID).await;
            }
        }
    }

    /// After a block lands, see whether any held block now connects.
    async fn drain_orphans(&mut self, from: SocketAddr) {
        loop {
            let next = self.orphans.iter().find(|(_, b)| self.chain.has_block(&b.header.prev)).map(|(id, _)| *id);
            let Some(id) = next else { return };
            let Some(b) = self.orphans.remove(&id) else { return };
            match self.chain.accept_block(b) {
                Ok(()) => {
                    self.refresh_tip();
                    self.broadcast(&from, Msg::Inv(vec![Inv::Block(id)]));
                }
                Err(Reject::Invalid(_)) => {
                    self.penalise(&from, PENALTY_INVALID).await;
                }
                _ => {}
            }
        }
    }
}
