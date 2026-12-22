//! Two real nodes, the real state machine, real TCP.
//!
//! The gossip tests in matter-p2p use a toy chain to test the network layer.
//! This one is the other half: a node that has never seen the chain learns it
//! from a peer and verifies every block by retraining its nano, which is the
//! claim Proof of Training rests on.

use std::net::SocketAddr;
use std::time::Duration;

use matter_core::block::pot_seed;

use matter_core::hash::{tagged, Hash32};
use matter_core::keys::SecretKey;
use matter_core::types::NanoSpec;
use matter_core::{params, target_from_difficulty, Block, BlockHeader};
use matter_node::chain::required_difficulty;
use matter_node::{genesis, Datasets, DiskKv, NodeChain, State};
use matter_p2p::{ChainView, Config, Service};
use matter_train::{train, Dataset, ARCH_FP1024_H16, HP_DEFAULT};

const NOW: u64 = 1_767_225_600;

fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("mnet-{}-{}-{}", std::process::id(), tag, NOW));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A chain with a genesis block and a dataset both nodes can see.
fn make_chain(dir: &std::path::Path, data: &Dataset, authority: &SecretKey) -> NodeChain<DiskKv> {
    let mut kv = DiskKv::open(&dir.join("chain.matterdb")).unwrap();
    {
        let mut st = State::new(&mut kv);
        genesis(&mut st, &authority.address());
    }
    let mut ds = Datasets::new(dir.join("datasets"), matter_train::synth::BITS);
    ds.insert(data.clone());
    NodeChain::new(kv, ds).expect("genesis")
}

/// Mine one real block onto `chain`: train nanos until one's weights hash beats
/// the target, exactly as the miner does.
fn mine(chain: &mut NodeChain<DiskKv>, data: &Dataset, miner: &SecretKey, height: u64, prev: Hash32) -> Block {
    // A fresh chain sits at the difficulty floor; the companion test below
    // checks that assumption rather than leaving it implied.
    let target = target_from_difficulty(1);
    for nonce in 0u64..200_000 {
        let spec = NanoSpec {
            task_id: [0u8; 32],
            seed: pot_seed(&prev, &miner.address(), nonce, &[0u8; 32]),
            arch_id: ARCH_FP1024_H16,
            hparam_id: HP_DEFAULT,
            data_hash: data.hash(),
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        };
        let w = train(data, &spec, ARCH_FP1024_H16, HP_DEFAULT).unwrap();
        let wh = w.hash();
        if !matter_core::block::meets_target(&wh, &target) {
            continue;
        }
        let header = BlockHeader {
            version: 1,
            prev,
            height,
            time_unix: NOW + height * 60,
            epoch: height / params::EPOCH_BLOCKS,
            task_id: [0u8; 32],
            miner: miner.address(),
            nonce,
            nano: spec,
            weights_hash: wh,
            tx_root: matter_core::tx_root(&[]),
            swarm_root: matter_core::swarm_root(&[]),
            target,
        };
        let b = Block { header, txs: vec![], swarm: vec![] };
        chain.accept_own(&b, &wh).expect("own block applies");
        return b;
    }
    panic!("no block found");
}

async fn free_addr() -> SocketAddr {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a = l.local_addr().unwrap();
    drop(l);
    a
}

fn cfg(listen: SocketAddr, seeds: Vec<SocketAddr>) -> Config {
    Config { listen, seeds, lan_discovery: false, allow_local: true, agent: "matter-test".into(), peers_file: None }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fresh_node_learns_the_chain_and_verifies_every_block() {
    let data = matter_train::synth::dataset(tagged("NET/TEST", &[b"v1"]), 400, NOW);
    let authority = SecretKey::from_seed([1u8; 32]);
    let miner = SecretKey::from_seed([2u8; 32]);

    let dir_a = tmp("a");
    let dir_b = tmp("b");
    let mut a = make_chain(&dir_a, &data, &authority);
    let b = make_chain(&dir_b, &data, &authority);
    assert_eq!(a.genesis(), b.genesis(), "same genesis, so the same network");

    // Five real blocks on A.
    let mut prev = a.genesis();
    for h in 1..=5u64 {
        let blk = mine(&mut a, &data, &miner, h, prev);
        prev = blk.id();
    }
    assert_eq!(ChainView::tip(&a).1, 5);
    let want = ChainView::tip(&a);

    let addr_a = free_addr().await;
    let addr_b = free_addr().await;
    let _sa = Service::start(cfg(addr_a, vec![]), a).await.unwrap();
    let sb = Service::start(cfg(addr_b, vec![addr_a]), b).await.unwrap();

    // B must retrain all five nanos to accept them, so give it room. Progress is
    // read through the service: it holds the database exclusively.
    let deadline = std::time::Instant::now() + Duration::from_secs(90);
    let mut got = sb.tip();
    while std::time::Instant::now() < deadline {
        got = sb.tip();
        if got.1 == 5 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert_eq!(got, want, "B reached A's tip by verifying every block itself");

    std::fs::remove_dir_all(&dir_a).ok();
    std::fs::remove_dir_all(&dir_b).ok();
}

#[test]
fn difficulty_is_read_from_the_chain_not_assumed() {
    // Guards the miner's assumption in these tests: a fresh chain starts at the
    // floor, so a target built from difficulty 1 is the right one to mine at.
    let dir = tmp("d");
    let mut kv = DiskKv::open(&dir.join("chain.matterdb")).unwrap();
    let sk = SecretKey::from_seed([3u8; 32]);
    {
        let mut st = State::new(&mut kv);
        genesis(&mut st, &sk.address());
    }
    assert_eq!(required_difficulty(&State::new(&mut kv), 1), 1);
    std::fs::remove_dir_all(&dir).ok();
}
