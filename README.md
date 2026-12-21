# Matter Network

GPU miners train swarms of small models ("nanos") against one disease target at a
time. Models that survive automated criticism become **findings**, recorded
permanently as pages in **the book**. Miners are paid in **MATTER**.

Matter runs on its own chain. Not Midnight, not Solana, not an L2.
Every transaction is signed with ML-DSA-65, so the chain is quantum-resistant
from genesis.

**Status: Phase 1.** This repo holds the specification and `matter-core`, the
library that defines every rule the network agrees on. There is no live network,
no token, no sale, no premine.

Read [SPEC.md](SPEC.md) for the full design.

## The whole thing in one page

**GPUs train. Training is mining. Trained nanos are the block. CPUs run the node.**

Each epoch the chain names one disease target. A miner's GPU trains a **nano** —
a small model — from a seed derived from the previous block, so nothing can be
pre-computed. Training is deterministic, so the trained weights are a fixed but
unpredictable result: you cannot know them without doing the work. If the hash of
those weights falls under the current target, that is a block, and **the trained
nano is the proof of work**. Any node checks it by re-training that one nano on a
CPU in under a minute — thousands of trainings to find, one to prove.

Once a block confirms, its nanos are **released into the node**, where they stop
being lottery tickets and become the network's workers: attacking the target,
carrying transactions, and moving data. The swarm is not a product of the
network. It *is* the network.

No hash puzzle, no validators, no permission. Anyone runs a node on their own
machine, and every decision the chain makes — who scored highest, which findings
are real, who gets paid — is arithmetic that every node repeats. Three design
choices make that possible:

1. **A nano is its seed, not its weights.** 72 bytes describe a model completely;
   anyone can re-run the seed and get the same model back. A 7,000-nano swarm
   costs half a megabyte to record instead of 70 gigabytes.
2. **Nanos train in fixed-point integers.** No floating point anywhere, so the
   result is identical on every machine, and small enough that any node can
   re-train one on a CPU in under a minute. That is what removes the need for
   anyone to be trusted.
3. **The scored data is unreachable during training.** The answers are either
   published after the task's cutoff date, or sealed. A miner who cheats by
   training on them produces a model the honest re-run cannot reproduce, and the
   mismatch is provable.

Nothing here burns electricity on a puzzle whose only product is heat. Difficulty
is the number of nano trainings the network performs per block, so the chain's
security is denominated in science done.

## What's here

```
SPEC.md                  the design
crates/matter-train/     the nano trainer — integer-only, identical on every machine
  src/lib.rs             fixed-point training, dataset handling, CSV loader
  src/prng.rs            seed-derived randomness
  src/bin/matter-train.rs  demo, bench, mine, real-data run
crates/matter-core/      the rules, as code
  src/keys.rs            ML-DSA-65 keys, deterministic signatures, matter1 addresses
  src/codec.rs           canonical encoding — one value, one byte string, one id
  src/hash.rs            domain-tagged SHAKE256
  src/types.rs           targets, tasks, nanos, findings, book pages
  src/block.rs           proof of training: seed binding, block checks, difficulty
  src/score.rs           integer-only Spearman, top-k enrichment, ranking, payouts
  src/safety.rs          admissibility rules, enforced as consensus
  src/challenge.rs       challenge settlement
  tests/vectors.txt      canonical values any other implementation must reproduce
```

## Build and test

```
cargo test --release
cargo run --release --bin matter-train demo     # the whole mechanism, end to end
cargo run --release --bin matter-train bench    # one nano against the 60 s CPU bound
cargo run --release --bin matter-train mine 64  # proof of training at low difficulty
```

`demo` trains a swarm against a back-dated split, scores and pays it exactly as a
node would, then proves the two properties the consensus rests on: re-training a
spec reproduces it bit for bit, and a miner who secretly trains on the answers is
caught because the honest re-run of their declared data gives different weights.

To run it on a real assay table:

```
cargo run --release --bin matter-train real assays.csv 1767225600 8
```

CSV is `id,bits_hex,value_q16,published_unix`. Fingerprints are produced
off-chain by a pinned tool and the dataset hash covers them, so **no node needs a
chemistry toolkit to verify a finding** and consensus never depends on one.

## Measured so far

| | |
|---|---|
| One nano trained | **38 ms** on one CPU core — 1,560× inside the 60 s verification bound |
| Nano size | 16,417 parameters, **32 KB** of weights, a **104-byte** spec |
| Inference | 0.6 µs per molecule, which is what a released nano costs a node |
| Determinism | bit-identical across repeats **and across optimisation levels** |
| Learns | Spearman ≈ 0.84 on rows published after the cutoff, with chemistry drift |
| GPU | every card in a 6-GPU rig trains **bit-identically to the reference** |
| Find vs verify | thousands of trainings to find a block, one to check it |

## Roadmap

| Phase | Deliverable | |
|---|---|---|
| 1 | Spec + `matter-core` | **done** |
| 2 | `matter-train`: the deterministic fixed-point nano trainer | **done (CPU reference)** |
| 2b | GPU kernel matching the reference bit for bit — **done**, verified on Ampere and Turing | |
| 2c | Real assay data | next |
| 3 | `matter-node`: chain, storage, P2P, epochs, the book, the swarm runtime, light RPC | **done** |
| 4 | GPU mining in [SWARMTR](https://github.com/goof313/SWARMTR), 3-step install, HiveOS | **done** |
| 5 | Website dashboard and book reader on live node data; [wallet app](https://github.com/goof313/MATTER-WALLET) | **done** |
| 6 | Public testnet, outside review of the crypto and the scoring rules, mainnet | |

Findings on Matter are computational predictions. They are not treatments, and
the book says so on every page.

## Running a node

```
cargo build --release
./target/release/matter-node init   ~/.matter
./target/release/matter-node run    ~/.matter --mine
./target/release/matter-node status ~/.matter
```

Three steps: create it, run it, check on it.

`init` creates the chain and a wallet, and prints 24 recovery words. Those words
are the wallet — write them down. `matter-node restore <dir>` rebuilds the
wallet from them on any machine; it asks for the words at a prompt rather than
on the command line, because a shell keeps a history.

`run` joins the network and stays in sync. With `--mine` it also mines: it
trains nanos on the open task's dataset until one's weights hash beats the
target, and announces each block it finds. With no task open it trains on the
idle dataset, which every node generates identically from fixed parameters, so
the chain keeps producing verifiable blocks between epochs instead of stalling.

`demo` runs a whole epoch on one machine: it posts a target and a task over a
back-dated split, mines, submits a swarm, reveals the answers and pays out by
rank. `status` prints the tip, the open task, the difficulty, the pool, the book
and your balance.

## Joining a network

A node finds the network by four routes, and no seed server is involved in any
of them:

1. a peer address given with `--peer`
2. the peers it met last run, remembered in `peers.txt`
3. a beacon on the local network, so two machines on the same LAN find each
   other in seconds with no configuration
4. peer exchange — once any one peer is reached, the rest are learned from it

```
# start a new network
matter-node init ~/.matter
matter-node run  ~/.matter

# join one: use that network's authority address, which its own init printed
matter-node init ~/.matter --authority matter1...
matter-node run  ~/.matter --peer 203.0.113.7:30333
```

The genesis block is a pure function of the authority address, and its id is the
network's identity. Two nodes that disagree about it cannot complete a
handshake, so there is no way to be quietly fed another chain's history — you
find out at the first connection rather than at the first bad block.

Set `MATTER_LOG=1` to see what the network layer is doing.

## The swarm

Mining trains a nano. Confirming its block releases that nano into the node,
where it joins every other released nano and goes to work on the open target.
That is the point of the chain: the work that secures it is the work.

```
matter-node swarm ~/.matter --candidates 200
```

```
Target      no open task (idle work)
Nanos       17 released by 17 block(s)
Candidates  50

  rank  candidate      score     spread   voters
     1         16      12640       4105       17
     2         33      10979       4348       17
     3         39      10090       4030       17
```

A single nano is a small model with a view. Thousands of them, trained from
different seeds on the same data, are an ensemble — and the ensemble is
aggregated by **median**, not mean, so a minority of nonsense cannot move it.
Four extreme votes out of nine shift the median not at all, while one liar
drags a mean by ten thousandfold.

`score` is the swarm's median view in Q16; `spread` is how far apart its members
are. A tight spread on a high score is the swarm agreeing that something is
worth a look.

A running node does this continuously, so its view firms up as blocks confirm:

```
Swarm: 18 nano(s) judged 200 candidates — best is #110 at 25468 (spread 4709)
Swarm: 23 nano(s) judged 200 candidates — best is #110 at 26446 (spread 4709)
```

Every step is integer and deterministic, so two nodes holding the same released
nanos and the same candidates produce the same ranking down to the order of
ties. Nanos whose weights are not held are retrained from their 104-byte specs,
so the cache is a speed-up and never part of the answer — a node with a cache
too small to hold anything reaches identical verdicts, just slower.

### What a node does with a block it receives

It retrains the nano. A block claims that training one particular nano produced
weights hashing below the target; the only way to check that is to train it
again and compare, which takes about 38 ms however many attempts the miner
needed. A block whose dataset this node does not hold cannot be checked, so it
is held rather than accepted, and the sender is not blamed for it.
