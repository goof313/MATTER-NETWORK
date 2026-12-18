# Matter Network — Specification v0.1 (draft)

| | |
|---|---|
| Network | **Matter Network** |
| Coin | **MATTER** |
| Node | **matter-node** — one program, holds the chain and the library |
| Miner | **LIFEminer** — CPU mines blocks, GPU trains nanos |
| Signatures | ML-DSA-65 (NIST FIPS 204), quantum-resistant |
| Settlement | Matter's own chain. **Not** Midnight, not Solana, not an L2. |

Status: design + core library. Nothing is live. No token, no sale, no premine.
Where this document and the code disagree, the code in `crates/matter-core` wins
until the document is corrected.

---

## 1. What it is

GPU miners train swarms of small models ("nanos") against one disease target at a
time. Models that survive automated criticism become **findings**, recorded
permanently as pages in **the book**. Miners are paid in MATTER for findings that
score well on data the model has never seen.

Nothing about a finding is decided by a person, a committee or a validator set.
Every judgement the chain makes is a rule that **every node computes identically
from data already on the chain**. That constraint drives the whole design.

## 2. Design goals

1. **No validators, no permission.** Anyone can mine, anyone can run a node, and
   no role exists that can approve or reject a finding by judgement.
2. **Everything verifiable by everyone.** A node on an ordinary PC can re-check
   any finding in the network's history, from the chain alone.
3. **GPUs train; CPUs secure.** Block production must not compete with the useful
   work for GPU time.
4. **Quantum-resistant from genesis.** ML-DSA-65 on every transaction.
5. **Honest labels.** The chain can prove a model scored well. It cannot prove a
   cure. The book says which is which.

## 3. Roles

| Role | What it does | Permission needed |
|---|---|---|
| **Block miner** | CPU-mines chain blocks | none |
| **Nano miner** | GPU-trains the swarm, submits findings | none |
| **Challenger** | stakes MATTER that a finding is false; settled by re-run | none |
| **Node** | applies the same deterministic rules to everything | none |
| **Task proposer** | posts the disease target and its data | genesis key at launch, governance later |
| **Lab** | signs an off-chain experimental result (attestation only) | registered key |

A proposer may not earn from their own task. A lab attestation upgrades a book
label and nothing else: it cannot create, delete or reorder a finding.

## 4. Two clocks

A disease task takes hours. A payments chain needs steady blocks. So Matter runs
two clocks:

| | Period | Carries |
|---|---|---|
| **Chain block** | 60 s | transfers, commitments, reveals, challenges, block reward |
| **Task epoch** | 360 blocks (6 h) | one target, one swarm, one scoring, one payout |

## 5. Block consensus

Blocks are mined with **RandomX** — the CPU proof of work Monero uses — at 60 s
targets, LWMA difficulty retargeting every block, heaviest chain wins.

RandomX is chosen *because* it is CPU-only. GPU hashing would compete with nano
training for exactly the hardware the network wants pointed at the science. A rig
mines blocks on its CPU and trains nanos on its GPUs at the same time, and neither
starves the other.

Emission per block (parameters settable before launch, fixed at genesis):

- Start at **50 MATTER/block**, decaying smoothly with a 4-year half-life (no cliff
  halvings), plus a permanent tail of **1 MATTER/block** so mining never stops paying.
- **20%** to the block miner (chain security).
- **80%** into the current task epoch's reward pool (the science).
- No premine, no founder allocation, no sale. Total emission ≈ 150 M MATTER plus tail.

## 6. Nanos

A **nano** is one small model trained on the current task's data.

The design rule that makes everything else work: **a nano is defined by its seed,
not by its weights.**

```
NanoSpec { task_id, seed[32], arch_id, hparam_id, data_hash[32], code_version }
```

That is 72 bytes. Anyone with the task data can re-run the spec and get the model
back, bit for bit. 7,000 nanos per epoch cost 500 KB of seeds, not 70 GB of weights.

For "bit for bit" to hold on every machine, nano training is **fixed-point integer
arithmetic** (int8 weights, int32 accumulators, a fixed reduction order, no
floating point anywhere in the training loop). Consequences, all of them wanted:

- **Reproducible everywhere** — same result on an RTX 5090, a CMP 30HX, or a CPU.
- **CPU-verifiable** — a nano must re-train on the reference CPU profile in
  **≤ 60 s**. Any node can therefore check any nano, which is what removes the
  need for validators.
- **Integer-friendly on GPUs** — mining-only cards with throttled float hardware
  (CMP series) are strong at this, not weak.

Nano size is capped so the CPU bound holds: ≤ 2 M parameters, ≤ 8 MB of int8
weights, training set ≤ 100 MB.

## 7. A task epoch, step by step

A task is posted with: target id, dataset URL + hash, **cutoff date**, held-out set
commitment, scoring rule id, nano caps, reward pool.

| Blocks | Phase | What happens |
|---|---|---|
| 0 | **Open** | Task recorded on chain. Everyone can fetch the same data. |
| 0–300 | **Train** | Miners train swarms. They submit **commitments only**: `SHAKE256(finding ‖ salt)`. Nobody can copy anyone. |
| 300–330 | **Reveal** | Miners publish the finding itself: NanoSpec, predictions on the scored set, weights hash. A commitment not revealed is forfeit. |
| 330 | **Score** | The held-out answers are revealed. Every node scores every revealed finding with the same integer formula and gets the same ranking. |
| 331 | **Pay** | The pool is paid out by rank. |
| +30 days | **Challenge** | Anyone may challenge any finding. |

**Why the holdout can't be gamed.** Two allowed kinds:

- **Back-dated (preferred).** Training data is everything published before the
  task's cutoff date; the scored set is experimental results published *after* it.
  The answers already exist in the world, so nobody — the proposer included —
  can forge them, and no model trained before the cutoff can have seen them.
  This is the "back-dated binding-prediction test" the project starts from.
- **Sealed split.** The proposer withholds rows and publishes only their hash.
  Allowed, but the proposer is barred from earning in that task.

**The contamination check needs no judgement.** A finding declares the data it was
trained on (`data_hash`). Any node re-runs the NanoSpec against *exactly that
declared data* and compares the weights hash. A miner who secretly trained on the
scored rows produces a model that the honest re-run cannot reproduce — and the
mismatch is arithmetic, not opinion.

## 8. Scoring

Integer-only, so that every node on every architecture gets the identical number.
Floating point is banned from consensus scoring.

- Predictions are submitted as int32 fixed-point.
- The primary rule is **Spearman rank correlation in integer arithmetic**, scaled
  by 1e6: `rho_scaled = 1e6 − (6e6 · Σd²) / (n(n²−1))`, with ties given averaged
  ranks ×2 to stay integral.
- Secondary rule: **top-k enrichment** — how many of the true top-k the model put
  in its own top-k.
- Ranking is by primary score, ties broken by secondary, then by commitment hash
  (so the order is total and identical everywhere).

Payout for an epoch's pool, by rank: **40 / 20 / 12 / 8 / 5 / 5 / 4 / 3 / 2 / 1 %**
to the top ten, and a finding must beat the task's stated baseline to be paid at
all. Unpaid remainder rolls into the next epoch.

## 9. Challenges

Anyone may challenge a revealed finding within 30 days by posting a stake equal to
the finding's payout.

The chain settles it by rule: nodes re-run the NanoSpec from the declared data and
recompute the score.

- Finding does not reproduce → it is struck from the book, its payout is clawed
  back, and the challenger takes the stake.
- Finding reproduces → the challenger's stake goes to the finding's miner.

There is no appeal, because there is no judge.

## 10. The book

Every surviving finding becomes a permanent page: target, nano spec, score,
predictions, the block it was accepted in, and a label.

| Label | Earned by |
|---|---|
| **raw** | scored above baseline and survived the challenge window |
| **cross-checked** | an independent finding in a later task, from a different miner, agrees within tolerance |
| **independently-matched** | matches a published experimental result dated after the task's cutoff |
| **lab-confirmed** | a registered lab signs an attestation naming this page |

The first three are computed by nodes with no human input. Only **lab-confirmed**
involves a signature from outside, and it changes a label and nothing else.

Pages are permanent records, not tradable assets.

## 11. Safety (consensus rules, not policy text)

- Tasks may only name targets on the **approved target list**, which is part of
  consensus. A block containing a task outside it is invalid.
- The list admits human disease targets — oncology, neurology, infectious disease
  as host-directed targets, metabolic and rare disease.
- Permanently excluded, at the protocol level: anything whose purpose is to make a
  pathogen more transmissible, more virulent or harder to treat; toxin potency;
  evasion of vaccines, diagnostics or therapeutics; and chemical weapons precursors.
  Changing this list is a hard fork, not a parameter.
- Every finding is screened against the exclusion rules before it can become a page.
- The book states that findings are computational predictions, not treatments.

## 11a. A note on the ticker

Two unrelated ERC-20 tokens already trade as `MATTER` (AntiMatter) and `MTR`
(MatterChain). That affects listings and search, not the protocol: exchanges may
ask for a distinct symbol. The name stays MATTER; if a trading symbol is ever
needed, it is a label, not a consensus value.

## 12. Accounts

- **Signatures:** ML-DSA-65 (FIPS 204). Public key 1,952 B, signature 3,309 B.
- **Addresses:** `SHAKE256("MATTER/ADDR" ‖ scheme ‖ pubkey)[32]`, shown with a
  checksum and the `matter1` prefix. The public key only appears when you spend.
- **Scheme byte** on every output, so a second signature scheme (SLH-DSA) can be
  added later without a fork.
- Signatures are **deterministic** (`sign_deterministic`), so two nodes building the
  same transaction get the same bytes.
- Big signatures live in a prunable witness section; block limits count weight, not
  raw bytes.

## 13. What the node holds

One program, two layers.

| Layer | Contents | Size | Pruning |
|---|---|---|---|
| **Chain** | blocks, balances, task records, commitments, scores, payouts, book pages | ~1 GB/yr | never pruned |
| **Library** | targets, datasets, surviving nano weights, full swarm seed lists | ~15 GB/yr | depth is the operator's choice |

Three node profiles: **light** (chain headers + book, for phones and the website),
**full** (chain + current library, the default), **archive** (everything, forever).

Losing nanos are reducible to their 72-byte specs and may be dropped after a year;
they stay reproducible from their seeds.

## 14. Easy setup

The same three-step rule the project has used throughout.

**Node, Windows and Linux:** download → extract → run. Finds peers from built-in
seeds, opens its port by UPnP where allowed, creates a wallet on first run (24 seed
words shown once), prints plain-language sync progress.

**Miner, Windows and Linux:** LIFEminer — download → extract → run and paste your address.
**HiveOS:** one `matter-<version>.tar.gz` custom miner package.

Carried over from earlier work in this project: the three-step installer, the
first-run wizard, HiveOS packaging, the GPU self-test (`--selftest`), the
instruction probe (`--probe`) and the local stats API.

## 15. Roadmap

| Phase | Deliverable |
|---|---|
| **1** | Spec + `matter-core`: keys, addresses, canonical encoding, task/nano/finding types, integer scoring, challenge rules **← this repo** |
| **2** | Back-dated binding test: train real nanos on one card, prove the scoring and re-run rules hold on real data |
| **3** | `matter-node`: RandomX blocks, state, P2P, mempool, task epochs, the book, light RPC |
| **4** | Matter mining in **LIFEminer**: CPU RandomX blocks + GPU nano swarm, 3-step install, HiveOS |
| **5** | Website dashboard and book reader on live node data; wallet app |
| **6** | Public testnet, outside review of the crypto and the scoring rules, mainnet |
