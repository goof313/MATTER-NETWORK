# Oncology kinase panel

The dataset behind Matter Network's first real task: measured binding
affinities for 15 cancer drug targets, pulled from ChEMBL, split at a date so a
model can be scored on compounds published after everything it trained on.

Until this directory existed, the panel and the code that built it lived only in
a scratch directory on one machine. It is the only real science the network has,
so it belongs in the repository.

## What a task needs, and why the split is by date

A task names two sets of rows. The training set is everything published before
the cutoff; the scored set is everything after it, published with its values
zeroed. The answers are committed to in the task and revealed only once
submissions close.

The point of splitting on a date rather than at random is that it cannot be
gamed and it can be audited. The cutoff is on the chain, the compounds and their
publication dates are in ChEMBL, and anyone can check afterwards that the scored
rows really did postdate the cutoff. A random split proves nothing: the proposer
picks it, and nobody can tell a fair draw from a convenient one.

## The panel

15 targets across four cancers, chosen because each has enough pre-cutoff
chemistry to train on:

| Cancer      | Targets |
|-------------|---------|
| lung        | EGFR, ALK, MET |
| intestinal  | BRAF, PI3Kα, VEGFR2 |
| breast      | ERα, HER2, aromatase, PARP1 |
| lymph node  | BTK, BCL2, SYK, PI3Kδ, JAK1 |

Four more were surveyed and dropped for too little early chemistry: KRAS, ROS1,
CDK4, EZH2. `panel.json` records the survey, including the row counts that
decided it.

At a 2017 cutoff the panel is **91,051 rows: 47,191 before, 43,860 after**.

Each target is centred on its own pre-cutoff median before pooling. Different
assays sit at different absolute levels, and without centring a model mostly
learns which protein a measurement came from rather than what makes a compound
potent. Deduplication is per target: the same compound tested against EGFR and
against BTK is two real measurements, not a duplicate.

## Rebuilding it

Needs `rdkit` (`pip install rdkit`), which produces the 1024-bit Morgan
fingerprints the trainer expects.

```
python pull_panel.py          # fetch the 14 non-EGFR targets from ChEMBL
python pull.py                # fetch EGFR
python survey.py              # row counts per target per candidate cutoff
python pool.py 2017           # centre, deduplicate, pool -> pooled_2017.csv
```

Then post it with `matter-node post-task <dir> pooled_2017.csv --name ... --cutoff ...`,
which splits it at the cutoff, writes both dataset files under the node's
`datasets/` directory, and prints the two transactions to relay.

`pooled_2017.csv.gz` here is the exact file used for the first task. Keep it:
the task commits to a hash of those precise bytes, so a rebuild that differs by
one row will not match.

As published, that file splits to:

```
training rows  0c462b923d3b4a8408b91c12aea183ef7007e5b86fc1907b7d1bcd1bb708443f
scored rows    c6850b2bd216fcb961939c2ab0f26dbef64dca31b64fd2b7a2b7726a49fdacb7
```

## What the model actually achieves

Measured on the back-dated holdout, against two controls: a baseline that simply
counts set fingerprint bits, and the same pipeline on shuffled labels.

| Configuration                  | Holdout ρ | Bit-count baseline | Shuffled |
|--------------------------------|-----------|--------------------|----------|
| EGFR alone                     | +0.100    | +0.360             | —        |
| Pooled panel, fixed schedule   | +0.280    | +0.208             | —        |
| **Pooled panel, consensus schedule** | **+0.317** | +0.208        | −0.016   |

Read that honestly. On the pooled panel the trained nano beats the baseline, and
the shuffled control sits at zero, so the signal is real rather than an artefact
of the scoring. But **on any single target it loses to counting bits** — the
EGFR row above is not a footnote, it is the typical single-target result. The
margin on the panel is +0.317 against +0.208, which is a real but thin lead.

Why single targets fail is understood: Tanimoto clustering puts only 261 of
2,648 EGFR compounds in distinct structural families, so a 1024×16 network has
roughly 60 parameters per independent example and memorises instead of
generalising. Train fit reaches 0.906 while the holdout sits at 0.068. Pooling
helps because it multiplies independent examples, not because it changes the
architecture.

So the network does real work, and it does not yet do impressive work. Anyone
presenting this as a solved problem is overstating it.

## Known gaps

- **No ChEMBL release is pinned.** These scripts hit the live API, and ChEMBL is
  updated several times a year, so a rebuild months from now may not reproduce
  `pooled_2017.csv` byte for byte. That is why the file is kept here. A future
  version should record the release in the output.
- The scored set's answers exist publicly in ChEMBL, so the holdout is secret
  only in the sense that the chain has not published which rows it scores or in
  what order until the reveal. It resists a careless miner, not a determined
  one. A task whose answers are not yet in the world would be stronger.
