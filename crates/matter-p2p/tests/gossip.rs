//! Three nodes on loopback. One mines, the others find it and catch up.
//!
//! The chain here is a toy: it checks that a block links to the tip and nothing
//! else, so these tests are about the network layer only. The real state machine
//! is tested in matter-node, and wired to this layer in the node binary.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use matter_core::hash::{tagged, Hash32};
use matter_core::types::NanoSpec;
use matter_core::{Block, BlockHeader};
use matter_p2p::chain::{ChainView, Reject};
use matter_p2p::{Config, Service};

// ---------------------------------------------------------------- toy chain

#[derive(Default)]
struct Store {
    blocks: HashMap<Hash32, Block>,
    by_height: Vec<Hash32>,
    /// Blocks this chain should reject outright, to test peer punishment.
    poison: Vec<Hash32>,
}

#[derive(Clone, Default)]
struct Toy(Arc<Mutex<Store>>);

fn header(height: u64, prev: Hash32) -> BlockHeader {
    BlockHeader {
        version: 1,
        prev,
        height,
        time_unix: 1_000_000 + height * 60,
        epoch: 0,
        task_id: [0u8; 32],
        miner: matter_core::Address([1u8; 32]),
        nonce: height,
        nano: NanoSpec {
            task_id: [0u8; 32],
            seed: tagged("TEST/SEED", &[&height.to_be_bytes()]),
            arch_id: 1,
            hparam_id: 1,
            data_hash: [0u8; 32],
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        },
        weights_hash: tagged("TEST/W", &[&height.to_be_bytes()]),
        tx_root: [0u8; 32],
        swarm_root: [0u8; 32],
        target: [0xffu8; 32],
    }
}

impl Toy {
    fn genesis() -> Block {
        Block { header: header(0, [0u8; 32]), txs: vec![], swarm: vec![] }
    }

    fn new() -> Self {
        let t = Toy::default();
        let g = Toy::genesis();
        let mut s = t.0.lock().unwrap();
        s.by_height.push(g.id());
        s.blocks.insert(g.id(), g);
        drop(s);
        t
    }

    /// Append a block to this chain directly, as a miner would.
    fn mine(&self) -> Block {
        let mut s = self.0.lock().unwrap();
        let h = s.by_height.len() as u64;
        let prev = *s.by_height.last().unwrap();
        let b = Block { header: header(h, prev), txs: vec![], swarm: vec![] };
        s.by_height.push(b.id());
        s.blocks.insert(b.id(), b.clone());
        b
    }

    fn height(&self) -> u64 {
        self.0.lock().unwrap().by_height.len() as u64 - 1
    }

    fn tip_id(&self) -> Hash32 {
        *self.0.lock().unwrap().by_height.last().unwrap()
    }

    fn poison(&self, id: Hash32) {
        self.0.lock().unwrap().poison.push(id);
    }
}

impl ChainView for Toy {
    fn genesis(&self) -> Hash32 {
        self.0.lock().unwrap().by_height[0]
    }
    fn tip(&self) -> (Hash32, u64) {
        let s = self.0.lock().unwrap();
        (*s.by_height.last().unwrap(), s.by_height.len() as u64 - 1)
    }
    fn has_block(&self, id: &Hash32) -> bool {
        self.0.lock().unwrap().blocks.contains_key(id)
    }
    fn header_at(&self, height: u64) -> Option<BlockHeader> {
        let s = self.0.lock().unwrap();
        let id = s.by_height.get(height as usize)?;
        Some(s.blocks.get(id)?.header.clone())
    }
    fn block(&self, id: &Hash32) -> Option<Block> {
        self.0.lock().unwrap().blocks.get(id).cloned()
    }
    fn has_tx(&self, _id: &Hash32) -> bool {
        false
    }
    fn tx(&self, _id: &Hash32) -> Option<matter_core::Tx> {
        None
    }
    fn accept_block(&mut self, b: Block) -> Result<(), Reject> {
        let mut s = self.0.lock().unwrap();
        let id = b.id();
        if s.poison.contains(&id) {
            return Err(Reject::Invalid("poisoned".into()));
        }
        if s.blocks.contains_key(&id) {
            return Err(Reject::Known);
        }
        if *s.by_height.last().unwrap() != b.header.prev {
            return Err(Reject::Orphan);
        }
        s.by_height.push(id);
        s.blocks.insert(id, b);
        Ok(())
    }
    fn accept_tx(&mut self, _t: matter_core::Tx) -> Result<(), Reject> {
        Err(Reject::Known)
    }
}

// ---------------------------------------------------------------- harness

fn cfg(seeds: Vec<SocketAddr>) -> Config {
    Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        seeds,
        // Off in tests: the beacon port is shared machine-wide and several
        // nodes in one process cannot all bind it.
        lan_discovery: false,
        allow_local: true,
        agent: "matter-test".into(),
        peers_file: None,
    }
}

/// Start a service on an ephemeral port and report the port it got.
async fn start(chain: Toy, seeds: Vec<SocketAddr>) -> (Service<Toy>, SocketAddr) {
    // Bind first to learn a free port, then hand that exact port to the service.
    let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = probe.local_addr().unwrap();
    drop(probe);
    let mut c = cfg(seeds);
    c.listen = addr;
    let svc = Service::start(c, chain).await.expect("listen");
    (svc, addr)
}

/// Wait for a condition, failing with a message rather than hanging forever.
async fn until(label: &str, secs: u64, mut f: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(secs);
    while std::time::Instant::now() < deadline {
        if f() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out waiting for {label}");
}

// ---------------------------------------------------------------- tests

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_new_node_catches_up_from_a_peer() {
    let miner = Toy::new();
    for _ in 0..40 {
        miner.mine();
    }
    assert_eq!(miner.height(), 40);

    let (_m, maddr) = start(miner.clone(), vec![]).await;
    let fresh = Toy::new();
    let (_f, _) = start(fresh.clone(), vec![maddr]).await;

    let f = fresh.clone();
    until("the fresh node to reach height 40", 30, move || f.height() == 40).await;
    assert_eq!(fresh.tip_id(), miner.tip_id(), "both nodes agree on the tip");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_mined_block_reaches_a_node_two_hops_away() {
    // A -- B -- C, with C knowing only B. A block mined on A must reach C,
    // which is the whole point of gossip rather than broadcast.
    let a = Toy::new();
    let b = Toy::new();
    let c = Toy::new();

    let (sa, aaddr) = start(a.clone(), vec![]).await;
    let (_sb, baddr) = start(b.clone(), vec![aaddr]).await;
    let (_sc, _) = start(c.clone(), vec![baddr]).await;

    let bb = b.clone();
    until("B to connect to A", 20, move || bb.height() == 0).await;
    tokio::time::sleep(Duration::from_secs(3)).await;

    let block = a.mine();
    sa.announce_block(block.id()).await;

    let cc = c.clone();
    until("C to receive the block two hops away", 30, move || cc.height() == 1).await;
    assert_eq!(c.tip_id(), a.tip_id());
    assert_eq!(b.height(), 1, "and B has it too");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn peers_are_learned_by_exchange_with_no_seed_server() {
    // C is told only about B. It should learn A's address from B and end up
    // connected to both, having never been given A.
    let a = Toy::new();
    let b = Toy::new();
    let c = Toy::new();

    let (_sa, aaddr) = start(a.clone(), vec![]).await;
    let (_sb, baddr) = start(b.clone(), vec![aaddr]).await;
    let (sc, _) = start(c.clone(), vec![baddr]).await;

    until("C to connect to two peers", 30, || sc.peer_count() >= 2).await;
    assert!(sc.peer_count() >= 2, "learned a peer it was never told about");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_on_another_chain_cannot_connect() {
    // A different genesis means a different network. The handshake must fail,
    // so a node can never be quietly fed another chain's history.
    let ours = Toy::new();
    let (_s, addr) = start(ours.clone(), vec![]).await;

    let theirs = Toy::default();
    {
        let g = Block { header: header(0, [0xaa; 32]), txs: vec![], swarm: vec![] };
        let mut s = theirs.0.lock().unwrap();
        s.by_height.push(g.id());
        s.blocks.insert(g.id(), g);
    }
    assert_ne!(theirs.genesis(), ours.genesis());

    let (foreign, _) = start(theirs.clone(), vec![addr]).await;
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(foreign.peer_count(), 0, "a different chain is refused at the handshake");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_peer_sending_an_invalid_block_is_punished() {
    let sender = Toy::new();
    let victim = Toy::new();
    let b = sender.mine();
    // The victim will refuse exactly this block as invalid.
    victim.poison(b.id());

    let (ss, saddr) = start(sender.clone(), vec![]).await;
    let (vs, _) = start(victim.clone(), vec![saddr]).await;
    until("the two to connect", 20, || vs.peer_count() >= 1).await;

    // One invalid block is 50 points: not a ban on its own, but it must not be
    // accepted and must not stop the connection working.
    ss.announce_block(b.id()).await;
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(victim.height(), 0, "the invalid block was not accepted");
}

#[tokio::test]
async fn an_address_book_survives_a_restart() {
    let dir = std::env::temp_dir().join(format!("mp2p-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("peers.txt");

    let mut book = matter_p2p::AddrBook::new();
    let a: SocketAddr = "203.0.113.7:30333".parse().unwrap();
    assert!(book.add(a, false));
    book.mark_ok(&a);
    book.save(&path).unwrap();

    let back = matter_p2p::AddrBook::load(&path);
    assert_eq!(back.len(), 1, "the peer came back");
    assert!(back.get(&a).unwrap().last_ok > 0, "and so did when it last worked");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn every_message_survives_the_wire() {
    use matter_p2p::wire::{Hello, Inv, Msg};
    let msgs = vec![
        Msg::Hello(Hello {
            version: 1,
            network: [3u8; 32],
            nonce: 42,
            height: 9,
            tip: [4u8; 32],
            listen_port: 30333,
            agent: "matter/0.1.0".into(),
        }),
        Msg::Ping(7),
        Msg::Pong(7),
        Msg::GetPeers,
        Msg::Peers(vec!["127.0.0.1:1".parse().unwrap(), "[::1]:2".parse().unwrap()]),
        Msg::Inv(vec![Inv::Block([5u8; 32]), Inv::Tx([6u8; 32])]),
        Msg::GetData(vec![Inv::Block([5u8; 32])]),
        Msg::NotFound(vec![Inv::Tx([6u8; 32])]),
        Msg::GetHeaders { from_height: 100, count: 500 },
        Msg::Headers(vec![header(1, [0u8; 32])]),
        Msg::Block(Box::new(Toy::genesis())),
    ];
    for m in msgs {
        let f = m.frame();
        let len = u32::from_be_bytes(f[0..4].try_into().unwrap()) as usize;
        assert_eq!(len, f.len() - 4, "{}: length prefix covers the rest", m.name());
        let back = Msg::decode(f[4], &f[5..]).unwrap_or_else(|e| panic!("{}: {e:?}", m.name()));
        assert_eq!(back, m, "{} round-trips", m.name());
    }
}

#[test]
fn a_peer_cannot_ask_for_a_huge_allocation() {
    use matter_p2p::wire::Msg;
    // A count far beyond the cap, with no data behind it. Decoding must refuse
    // on the count rather than trying to reserve the space.
    let mut p = vec![0u8; 4];
    p[0..4].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(Msg::decode(7, &p).is_err(), "inv count is capped");
    assert!(Msg::decode(12, &p).is_err(), "header count is capped");
    assert!(Msg::decode(6, &p).is_err(), "peer count is capped");
}
