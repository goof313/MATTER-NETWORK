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
cargo run --release --bin matter-vectors
```

## Roadmap

| Phase | Deliverable | |
|---|---|---|
| 1 | Spec + `matter-core` | **done** |
| 2 | `matter-train`: the deterministic fixed-point nano trainer; back-dated binding test on one GPU | next |
| 3 | `matter-node`: chain, storage, P2P, epochs, the book, the swarm runtime, light RPC | |
| 4 | Matter mining in LIFEminer, 3-step install, HiveOS | |
| 5 | Website dashboard and book reader on live node data; wallet app | |
| 6 | Public testnet, outside review of the crypto and the scoring rules, mainnet |

Findings on Matter are computational predictions. They are not treatments, and
the book says so on every page.
