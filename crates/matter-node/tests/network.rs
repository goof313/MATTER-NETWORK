//! Two real nodes, the real state machine, real TCP.
//!
//! The gossip tests in matter-p2p use a toy chain to test the network layer.
//! This one is the other half: a node that has never seen the chain learns it
//! from a peer and verifies every block by retraining its nano, which is the
//! claim Proof of Training rests on.

use std::net::SocketAddr;
use std::time::Duration;

use matter_core::block::pot_seed;
use matter_core::codec::Canonical;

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
    mine_with(chain, data, miner, height, prev, vec![])
}

fn mine_with(
    chain: &mut NodeChain<DiskKv>,
    data: &Dataset,
    miner: &SecretKey,
    height: u64,
    prev: Hash32,
    txs: Vec<matter_core::Tx>,
) -> Block {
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
            tx_root: matter_core::tx_root(&txs),
            swarm_root: matter_core::swarm_root(&[]),
            target,
        };
        let b = Block { header, txs, swarm: vec![] };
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


/// The chain has to be able to move money, and for a long while it could not.
///
/// Transactions were admitted to the mempool and gossiped to every peer, but
/// the mining loop built each block with an empty transaction list, so nothing
/// ever left the mempool and no balance ever changed. Every test passed
/// throughout, because each one handed its transactions to `apply_block`
/// directly and so never asked a miner to choose any. This one goes through
/// the path a wallet actually uses: submit, then mine, then read the balance.
#[test]
fn a_submitted_transfer_is_picked_up_by_a_miner_and_confirms() {
    let dir = tmp("confirm");
    let data = matter_train::synth::dataset([3u8; 32], 300, NOW + 86_400);
    let authority = SecretKey::from_seed(tagged("MATTER/TEST", &[b"authority"]));
    let bob = SecretKey::from_seed(tagged("MATTER/TEST", &[b"bob"]));
    let mut chain = make_chain(&dir, &data, &authority);

    let funded = chain.state().account(&authority.address()).balance;
    assert!(funded > 0, "the genesis faucet should have funded the authority");

    let amount = funded / 4;
    // Transactions are priced by the space they take: a post-quantum transfer
    // is about 5.3 KB, so it pays for 5.3 KB.
    let body = |fee| matter_core::TxBody {
        nonce: 0,
        from: authority.public(),
        fee,
        kind: matter_core::TxKind::Transfer { to: bob.address(), amount },
    };
    let probe = matter_core::Tx::sign(body(0), &authority);
    let fee = matter_core::params::min_fee_for(probe.encode().len());
    let t = matter_core::Tx::sign(body(fee), &authority);
    let tx_id = t.id();

    // 1. the wallet submits it
    matter_p2p::ChainView::accept_tx(&mut chain, t).expect("the transfer is admitted");
    assert_eq!(chain.mempool().len(), 1, "it should be waiting in the mempool");

    // 2. a miner chooses what to put in the next block
    let chosen = chain.select_txs(1, 0);
    assert_eq!(chosen.len(), 1, "a miner must pick the waiting transfer up");
    assert_eq!(chosen[0].id(), tx_id);

    // 3. and mines it
    let (prev, _) = matter_p2p::ChainView::tip(&chain);
    mine_with(&mut chain, &data, &authority, 1, prev, chosen);

    // 4. the money has moved, and the transaction is no longer pending
    let bal = chain.state().account(&bob.address()).balance;
    let pending = chain.mempool().len();
    assert_eq!(bal, amount, "bob should have been paid by the confirmed block");
    assert!(fee > 0, "and the transfer paid for the space it took");
    assert_eq!(pending, 0, "a confirmed transaction must leave the mempool");
}

/// Two miners finding a block at the same moment must not split the network.
///
/// `accept_block` used to refuse anything that did not build on the tip, which
/// meant each half of the network kept its own block, refused the other's for
/// ever, and the chain stopped being one chain. There was no fork choice at all:
/// no cumulative work, no way to store a competing branch, and no way to undo a
/// block once applied.
#[test]
fn a_heavier_branch_wins_and_the_chain_reorganises() {
    let dir = tmp("reorg");
    let data = matter_train::synth::dataset([5u8; 32], 300, NOW + 86_400);
    let authority = SecretKey::from_seed(tagged("MATTER/TEST", &[b"auth"]));
    let rival = SecretKey::from_seed(tagged("MATTER/TEST", &[b"rival"]));
    let mut chain = make_chain(&dir, &data, &authority);
    let (root, _) = matter_p2p::ChainView::tip(&chain);

    // Our own block at height 1.
    let ours = mine(&mut chain, &data, &authority, 1, root);
    let (tip, height) = matter_p2p::ChainView::tip(&chain);
    assert_eq!(height, 1);
    assert_eq!(tip, ours.id());

    // A rival block at the same height, on the same parent. Built on a separate
    // chain at the same state, so it is a genuine competitor rather than a
    // block this node has already seen.
    let rival_dir = tmp("reorg-rival");
    // Same authority, so the same genesis: the branches must share a root to
    // be branches of one chain at all.
    let mut rival_chain = make_chain(&rival_dir, &data, &authority);
    let theirs_1 = mine(&mut rival_chain, &data, &rival, 1, root);
    let theirs_2 = mine(&mut rival_chain, &data, &rival, 2, theirs_1.id());

    // Their first block ties on work, so nothing should move: switching on a tie
    // would make the network flap between equal branches.
    matter_p2p::ChainView::accept_block(&mut chain, theirs_1.clone()).expect("a competing block is kept, not refused");
    let (tip, height) = matter_p2p::ChainView::tip(&chain);
    assert_eq!(tip, ours.id(), "an equal-work branch must not displace ours");
    assert_eq!(height, 1);
    assert!(matter_p2p::ChainView::has_block(&chain, &theirs_1.id()), "but it must be kept for later");

    // Their second block makes their branch heavier, and now we must switch.
    matter_p2p::ChainView::accept_block(&mut chain, theirs_2.clone()).expect("the heavier branch applies");
    let (tip, height) = matter_p2p::ChainView::tip(&chain);
    assert_eq!(height, 2, "the chain should have followed the heavier branch");
    assert_eq!(tip, theirs_2.id());

    // The block we mined is no longer canonical, but it is still here: it may
    // become canonical again.
    assert!(matter_p2p::ChainView::has_block(&chain, &ours.id()));
    let canonical_1 = chain.state().header_at(1).expect("height 1 is filled");
    assert_eq!(canonical_1.id(), theirs_1.id(), "height 1 must now name their block, not ours");

    // And the rolled-back block's miner must no longer hold its reward.
    let ours_reward = chain.state().account(&authority.address()).balance;
    let theirs_reward = chain.state().account(&rival.address()).balance;
    assert!(theirs_reward > 0, "the new branch's miner should have been paid");
    assert_eq!(
        ours_reward,
        matter_core::params::GENESIS_FAUCET,
        "the undone block's reward must have been taken back, leaving only the faucet"
    );

    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&rival_dir).ok();
}

/// A node that does not have a task's dataset must be able to get it.
///
/// A block mined during an open task's epoch has to be trained on that task's
/// data, so a node without it can neither mine nor check anybody else's blocks:
/// it drops off the chain until the epoch ends. Nothing distributed the data
/// either — a task carried a URL that nothing ever fetched, so in practice only
/// whoever already had the file on disk could work a task at all, and a URL that
/// stopped answering would have stalled every node at once.
///
/// Datasets are named by the hash of their contents, which is what lets one be
/// fetched from a stranger: the bytes either hash to the name asked for or they
/// are thrown away and the sender is penalised.
#[test]
fn a_dataset_can_be_served_and_stored_by_its_hash() {
    let dir = tmp("dsfetch");
    let authority = SecretKey::from_seed(tagged("MATTER/TEST", &[b"auth"]));
    let idle = matter_train::synth::idle();

    // A node that holds a dataset on disk can serve its exact bytes.
    let server_dir = dir.join("server");
    std::fs::create_dir_all(server_dir.join("datasets")).unwrap();
    let task_data = matter_train::synth::dataset([42u8; 32], 500, 0);
    let csv = task_data.to_csv();
    let h = task_data.hash();
    std::fs::write(server_dir.join("datasets").join(format!("{}.csv", matter_core::hash::hex(&h))), &csv).unwrap();
    let mut server = make_chain(&server_dir, &idle, &authority);

    let raw = matter_p2p::ChainView::dataset_raw(&mut server, &h).expect("a held dataset can be served");
    assert_eq!(raw, csv.as_bytes(), "the exact bytes, not a re-encoding of the parsed form");

    // A node without it starts out unable to use it.
    let client_dir = dir.join("client");
    std::fs::create_dir_all(&client_dir).unwrap();
    let mut client = make_chain(&client_dir, &idle, &authority);
    assert!(
        matter_p2p::ChainView::dataset_raw(&mut client, &h).is_none(),
        "the second node should not have it yet"
    );

    // Given the right bytes it keeps them, and can then serve them on.
    assert!(matter_p2p::ChainView::dataset_store(&mut client, &h, &raw), "the correct bytes are accepted");
    assert_eq!(
        matter_p2p::ChainView::dataset_raw(&mut client, &h).as_deref(),
        Some(csv.as_bytes()),
        "and are available afterwards"
    );

    // Bytes that are not what was asked for are refused, whatever they are.
    // This is the whole of the security argument for fetching from strangers:
    // a peer cannot substitute different data, because the name is the hash.
    let other = matter_train::synth::dataset([43u8; 32], 500, 0).to_csv();
    std::fs::create_dir_all(dir.join("third")).unwrap();
    let mut third = make_chain(&dir.join("third"), &idle, &authority);
    assert!(
        !matter_p2p::ChainView::dataset_store(&mut third, &h, other.as_bytes()),
        "a different dataset must not be accepted under this hash"
    );
    assert!(
        !matter_p2p::ChainView::dataset_store(&mut third, &h, b"not a dataset at all"),
        "nor must rubbish"
    );
    assert!(
        matter_p2p::ChainView::dataset_raw(&mut third, &h).is_none(),
        "and nothing is left behind by a rejected transfer"
    );

    std::fs::remove_dir_all(&dir).ok();
}
