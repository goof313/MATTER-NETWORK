# Matter Network — Specification v0.2 (draft)

| | |
|---|---|
| Network | **Matter Network** |
| Coin | **MATTER** |
| Consensus | **Proof of Training** — the work is the science |
| Node | **matter-node** — chain, library, and the swarm runtime. Runs on CPU. |
| Miner | **SWARMTR** — trains nanos on GPUs. Training is mining. |
| Signatures | ML-DSA-65 (NIST FIPS 204), quantum-resistant from genesis |
| Settlement | Matter's own chain. Not Midnight, not Solana, not an L2. |

Status: specification and `matter-core`. Nothing is live. No token, no sale,
no premine. Where this document and the code disagree, the code in
`crates/matter-core` wins until the document is corrected.

---

## 1. The whole thing in one page

**GPUs train. Training is mining. Trained nanos are the block. CPUs run the node.**

1. Each epoch, the chain names one disease target and the data to train on.
2. A miner's GPU trains a **nano** — a small model — from a seed it cannot
   choose freely, because the seed is derived from the previous block.
3. Training is deterministic fixed-point arithmetic, so the trained weights are a
   fixed but unpredictable result. You cannot know them without doing the work.
4. If the hash of those weights falls under the current target, that is a block.
   **The trained nano is the proof of work.**
5. Any node checks the block by re-training that one nano on a CPU in under a
   minute. Expensive to find, cheap to verify.
6. Once the block confirms, its nanos are **released into the node**, where they
   stop being lottery tickets and become the network's workers: attacking the
   target, carrying transactions, and moving data.

No hash puzzle. No validators. No permission. Anyone runs a node on their own
machine, and every judgement the chain makes is arithmetic that every node repeats.

## 2. Design goals

1. **The work is the point.** Nothing burns electricity on a puzzle whose only
   product is heat. Every GPU-second trains a model against a disease.
2. **No validators, no permission.** No role exists that can approve or reject a
   finding by judgement.
3. **Everyone can verify everything.** A node on an ordinary PC can re-check any
   block or finding in the network's history.
4. **Decentralized by construction.** Anyone installs a node in three steps.
   No central server any part of the network depends on.
5. **Quantum-resistant from genesis.** ML-DSA-65 on every transaction.
6. **Honest labels.** The chain can prove a model scored well. It cannot prove a
   cure. The book says which is which.

## 3. Nanos

A **nano** is one small model trained on the current target's data.

The rule that makes everything else work: **a nano is defined by its seed, not
its weights.**

```
NanoSpec { task_id, seed[32], arch_id, hparam_id, data_hash, code_version }   // 104 bytes
```

Anyone holding the task data can re-run the spec and recover the model bit for
bit. A 7,000-strong swarm costs well under a megabyte to record.

For "bit for bit" to hold on every machine, nano training is **fixed-point
integer arithmetic** — int8 weights, int32 accumulators, a fixed reduction order,
no floating point in the training loop. Consequences, all of them wanted:

- **Reproducible everywhere** — identical on an RTX 5090, a CMP 30HX, or a CPU.
  Without this, proof of training is impossible: two honest nodes would disagree.
- **CPU-verifiable** — a nano must re-train on the reference CPU profile in
  **≤ 60 s**. That bound is what removes the need for validators.
- **Integer-friendly** — mining cards with throttled float hardware are strong at
  this, not weak.

**The shape is set by GPU shared memory, deliberately.** `arch_id = 1` is a
1024-bit fingerprint into 16 hidden units, with the input layer stored as int16:
**32 KB in total**, the largest layer that fits in shared memory on every card
from the GTX 10 series up. With the weights resident there, a miner's inner loop
never touches global memory. That matters more than it sounds: measured on real
hardware, holding the weights in global memory made a CMP 30HX **7.5x slower**
than an RTX A400 despite having 3.7x the cores, because random global access is
the one thing those cards are bad at.

The fingerprint stays wide because that is where the chemistry is — folding 1024
bits to 512 cost a third of the accuracy, while cutting hidden units from 64 to
16 cost 2.7%. int16 costs nothing: trained weights peak near 0.11, well inside
the ±0.5 that Q16 allows.

Caps: ≤ 2 M parameters, ≤ 8 MB of weights, ≤ 100 MB of training data.

**The work is standardized so the lottery is fair.** Architecture, hyperparameters
and step count are fixed by the task. The seed varies only the initialization and
the data order. Nobody can win blocks faster by training a degenerate model,
because every attempt is the same amount of work.

## 4. Proof of Training

### 4.1 Finding a block

```
seed        = SHAKE256("MATTER/POT" ‖ prev_block_hash ‖ miner_address ‖ nonce ‖ task_id)[32]
weights     = train(task_data, seed, arch, hparams)        # deterministic, fixed-point
weights_hash= SHAKE256("MATTER/WEIGHTS" ‖ weights)[32]
block found if weights_hash ≤ target
```

Binding the seed to `prev_block_hash` means nothing can be pre-computed: every
new block invalidates all work in progress, exactly as in classical mining.

### 4.2 Checking a block

A verifier re-derives the seed, re-trains that one nano, and checks the weights
hash and the target. One nano, ≤ 60 s of CPU, no GPU required. Finding a block
takes thousands of trainings; proving it took one.

### 4.3 Difficulty

The target retargets every block by **LWMA** over the last 90 blocks, aiming at
60-second blocks. Difficulty is the number of trainings the network must perform
per block, so the chain's security is denominated in science done.

### 4.4 Why the losing nanos are not waste

A miner trains thousands of nanos per block and only one wins. The rest are not
discarded: the miner keeps the best of them and attaches up to **7,000 nano specs**
to the block as the epoch's swarm. The lottery therefore funds a massive
seed-and-hyperparameter search, and what gets recorded is the best of it.

## 5. Blocks and epochs

| | Period | Holds |
|---|---|---|
| **Block** | 60 s | the winning nano (the proof), transactions, the miner's swarm, the block reward |
| **Epoch** | 360 blocks (6 h) | one target, one dataset, one scoring, one payout |

A target stays fixed for a whole epoch so that miners can download its data once
and train against it for hours.

## 6. The epoch, step by step

| Blocks | Phase | What happens |
|---|---|---|
| 0 | **Open** | The chain names the target, the dataset and its hash. Everyone fetches the same data. |
| 0–330 | **Train** | Every block carries its winner's nanos. Each nano is recorded with its seed, its predictions and its weights hash. |
| 330 | **Score** | The held-out answers become available. Every node scores every submitted nano with the same integer formula and reaches the same ranking. |
| 331 | **Pay** | The epoch pool is paid out by rank. |
| 331 → | **Release** | Scored nanos enter the node's active set and begin working. |
| +30 days | **Challenge** | Anyone may challenge any nano by stake. |

**No commit-reveal is needed, and that is a consequence of the design rather than
an omission.** Nanos are public the moment their block confirms, but copying one
is pointless: a nano is bound to its seed, a duplicate seed is rejected on sight,
and predictions that do not match a re-run of the claimed seed are provably
forged. There is nothing worth stealing.

**The scored set cannot be reached during training.** Two allowed kinds:

- **Back-dated (preferred).** Training data is everything published before the
  task's cutoff; the scored set is experimental results published after it. The
  answers already exist in the world, so nobody — the proposer included — can
  forge them, and no model trained before the cutoff can have seen them.
- **Sealed split.** The proposer withholds rows and publishes only their hash.
  Allowed, but the proposer may not earn in that task.

**The contamination check needs no judgement.** A nano declares the data it
trained on. Any node re-runs it against exactly that declared data and compares
weights. A miner who secretly trained on the answers produces a model the honest
re-run cannot reproduce, and the mismatch is arithmetic.

## 7. Scoring

Integer-only, so every node on every architecture reaches the identical number.
Floating point is banned from consensus scoring.

- Predictions are int32 fixed-point.
- Primary: **Spearman rank correlation in integer arithmetic**, scaled to 1e6.
- Secondary: **top-k enrichment** — how many of the true top-k the model found.
- Total order: primary, then secondary, then nano id. Identical on every node.

Epoch pool by rank: **40 / 20 / 12 / 8 / 5 / 5 / 4 / 3 / 2 / 1 %** to the top ten.
A nano below the task's baseline is paid nothing, and the remainder rolls over.

## 8. What the released nanos do

Once scored and released, a nano lives in every node's active set and runs on CPU.
This is the swarm, and it is not a product of the network — it *is* the network.

- **Targets.** Nanos score candidate molecules against the epoch's target and
  against every earlier target still open. Results accumulate into findings.
- **Transactions.** Nanos carry and relay transactions across the network.
- **Data transfers.** Nanos learn routes: remembered, private per hop, forgotten
  when unused, repaired after a failure.

**One hard limit.** Nanos move and serve; they never decide. Whether a transaction
is valid — signature, balance, no double-spend — is a fixed rule every node
computes identically. If a model decided validity, two honest nodes could reach
different answers and the chain would split. Judgement stays in the rules.

## 9. Challenges

Anyone may challenge a nano within 30 days by staking what it was paid.

Nodes re-run the nano from its own declared data and recompute the score.

- Does not reproduce → struck from the book, payout clawed back, challenger takes
  the stake.
- Reproduces → the challenger's stake goes to the miner.

No appeal, because there is no judge.

## 10. The book

Every surviving finding becomes a permanent page: target, nano spec, score,
predictions, the block it was accepted in, and a label.

| Label | Earned by |
|---|---|
| **raw** | scored above baseline and survived the challenge window |
| **cross-checked** | an independent nano from a different miner agrees within tolerance |
| **independently-matched** | matches a published experimental result dated after the cutoff |
| **lab-confirmed** | a registered lab signs an attestation naming this page |

The first three are computed by nodes with no human input. A lab attestation
changes a label and nothing else: it cannot create, delete or reorder a finding.

Pages are permanent records, not tradable assets.

## 11. Safety (consensus rules, not policy text)

- A task may only name a target in an admitted disease class. A block carrying a
  task outside it is **invalid**.
- Admitted: oncology, neurology, infectious disease as **host-directed targets
  only**, metabolic and rare disease.
- Permanently excluded at the protocol level: making a pathogen more
  transmissible, more virulent or harder to treat; toxin potency; evasion of
  vaccines, diagnostics or therapeutics; chemical weapons precursors. Widening
  this is a hard fork, not a setting.
- Every finding is screened before it can become a page.
- The book states that findings are computational predictions, not treatments.

## 12. Accounts

- **Signatures:** ML-DSA-65 (FIPS 204). Public key 1,952 B, signature 3,309 B,
  deterministic so two nodes building one transaction agree byte for byte.
- **Addresses:** `SHAKE256("MATTER/ADDR" ‖ scheme ‖ pubkey)[32]`, shown with a
  checksum and the `matter1` prefix. The public key appears only when you spend.
- **Scheme byte** on every key and signature, so SLH-DSA can be added later
  without a fork.
- Signatures live in a prunable witness section; block limits count weight.

### A note on the name

Two unrelated ERC-20 tokens already trade as `MATTER` and `MTR`. That affects
listings and search, not the protocol: an exchange may ask for a distinct trading
symbol one day. The coin is MATTER.

## 13. Emission

Fair launch: no premine, no founder allocation, no sale.

- Start at **50 MATTER/block**, decaying smoothly with a four-year half-life — a
  continuous curve, never a cliff — plus a permanent tail of **1 MATTER/block**.
- **20%** to the miner who found the block (the lottery).
- **80%** into the epoch's pool, paid by score (the quality).

Total emission ≈ 150 M MATTER plus tail.

## 14. The node

One program. It is large on purpose, and that is a deliberate trade: Matter keeps
its science rather than pruning it.

| Layer | Contents | Growth |
|---|---|---|
| **Chain** | blocks, balances, nano records, scores, payouts, book pages | ~1 GB/yr |
| **Library** | targets, datasets, surviving weights, full swarm specs | ~15 GB/yr |
| **Swarm runtime** | the released nanos, running on CPU | bounded by the active set |

Three profiles: **light** (headers and the book — phones, the website), **full**
(chain plus current library, the default), **archive** (everything, forever).

Peers are found by a gossip protocol seeded from a list that ships with the
binary and from peers already known. No node depends on a server anyone owns.

## 15. Easy setup

**Node, Windows and Linux:** download → extract → run. Finds peers, opens its
port by UPnP where allowed, creates a wallet on first run (24 seed words shown
once), prints plain-language sync progress.

**Mining:** SWARMTR — download → extract → run and paste your address.
HiveOS gets a single custom-miner `.tar.gz`.

Carried over from earlier work in this project: the three-step installer, the
first-run wizard, HiveOS packaging, the GPU self-test (`--selftest`), the
instruction probe (`--probe`) and the local stats API.

## 16. Roadmap

| Phase | Deliverable | |
|---|---|---|
| **1** | Spec + `matter-core`: keys, encoding, types, integer scoring, safety, challenges, proof-of-training block rules | this repo |
| **2** | `matter-train`: the deterministic fixed-point nano trainer — CPU reference **done** | |
| **2b** | GPU kernel matching the reference bit for bit — **done**, verified on Ampere and Turing | |
| **2c** | The back-dated test on real assay data | next |
| **3** | `matter-node`: chain, storage, P2P, epochs, the book, the swarm runtime, light RPC — **done** |
| **4** | GPU mining in **SWARMTR**, 3-step install, HiveOS — **done** |
| **5** | Website dashboard and book reader on live node data; wallet app — **done** |
| **6** | Public testnet, outside review of the crypto and the scoring rules, mainnet |
