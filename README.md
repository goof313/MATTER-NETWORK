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

## The idea in one paragraph

Matter has **no validators**. There is no role that can approve or reject a
finding by judgement. Every decision the chain makes — who scored highest, which
findings are real, who gets paid — is arithmetic that every node repeats from
data already on the chain. Three design choices make that possible:

1. **A nano is its seed, not its weights.** 72 bytes describe a model completely;
   anyone can re-run the seed and get the same model back. A 7,000-nano swarm
   costs half a megabyte to record instead of 70 gigabytes.
2. **Nanos train in fixed-point integers.** No floating point anywhere, so the
   result is identical on every machine, and small enough that any node can
   re-train one on a CPU in under a minute. That is what removes the need for
   anyone to be trusted.
3. **The scored data is unreachable during training.** Models are committed
   before the answers exist — either because the answers were published after
   the task's cutoff date, or because they were sealed. A miner who cheats by
   training on the answers produces a model that the honest re-run cannot
   reproduce, and the mismatch is provable.

## What's here

```
SPEC.md                  the design
crates/matter-core/      the rules, as code
  src/keys.rs            ML-DSA-65 keys, deterministic signatures, matter1 addresses
  src/codec.rs           canonical encoding — one value, one byte string, one id
  src/hash.rs            domain-tagged SHAKE256
  src/types.rs           targets, tasks, nanos, findings, commitments, book pages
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
| 2 | Back-dated binding test: real nanos on one GPU, proving the scoring and re-run rules hold on real data | next |
| 3 | `matter-node`: RandomX blocks, state, P2P, task epochs, the book, light RPC | |
| 4 | Matter mining in LIFEminer: CPU blocks + GPU nano swarm, 3-step install, HiveOS | |
| 5 | Website dashboard and book reader on live node data; wallet app | |
| 6 | Public testnet, outside review of the crypto and the scoring rules, mainnet |

Findings on Matter are computational predictions. They are not treatments, and
the book says so on every page.
