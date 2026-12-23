//! # matter-train
//!
//! The nano trainer: **integer arithmetic only, identical on every machine**.
//!
//! Proof of Training rests entirely on this. A block is a nano whose trained
//! weights hash below the target, and a verifier checks it by re-training that
//! nano itself. If training were even slightly machine-dependent — a float's
//! last bit, a different reduction order, a thread race — two honest nodes would
//! disagree and the chain would split. So:
//!
//! * no floating point anywhere, not even in the loss;
//! * every sum is accumulated in a fixed order over a fixed index range;
//! * every random choice comes from the nano's seed through [`prng::Stream`];
//! * no parallelism inside one nano's training (parallelism goes *across* nanos,
//!   where it cannot change any result).
//!
//! Values are fixed-point Q16: the stored integer is the real value times 65536.
//!
//! ## Why the shape is what it is
//!
//! The input-to-hidden weights are **int16 and 32 KB in total**, which is not an
//! arbitrary choice: it is the largest layer that fits in a GPU's shared memory
//! on every card from the GTX 10 series up. With the weights resident there, a
//! miner's training loop never touches global memory, and cards with weak random
//! memory access — mining cards especially — stop being crippled by it.
//! Measured on real hardware, keeping them in global memory made a CMP 30HX
//! 7.5x slower than an RTX A400 despite having 3.7x the cores.
//!
//! The width of the fingerprint is what carries the chemistry: folding 1024 bits
//! down to 512 cost a third of the accuracy, while cutting hidden units from 64
//! to 16 cost 2.7%. So the input stays wide and the hidden layer is narrow.
//! int16 loses nothing either: trained weights peak around 0.11, well inside the
//! +-0.5 that Q16 allows.
//!
//! ## What the chain consumes
//!
//! Nanos train on **molecular fingerprints, not SMILES**. Turning a molecule
//! into a fingerprint happens off-chain with a pinned tool, and the dataset hash
//! covers the fingerprints — so no node needs a chemistry toolkit to verify
//! anything, and consensus never depends on one.

pub mod prng;
pub mod synth;

use matter_core::hash::{tagged, Hash32};
use matter_core::types::NanoSpec;
use prng::Stream;

/// One fixed-point unit: the integer 65536 represents 1.0.
pub const ONE: i32 = 1 << 16;
const SHIFT: u32 = 16;

/// Error clipping, so one wild sample cannot blow the weights up.
const MAX_ERR: i64 = 4 * ONE as i64;

/// Input-to-hidden weights are int16, so the layer fits in GPU shared memory.
pub type W1 = i16;

// ---------------------------------------------------------------- data

/// A training row: a sparse fingerprint and a measured value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// Indices of the set bits, ascending. Fingerprints are sparse, so a nano's
    /// first layer is a sum of selected weights rather than a full dot product.
    pub bits: Vec<u32>,
    /// Measured affinity in Q16 (for example pIC50 × 65536).
    pub value: i32,
    /// When this measurement was published. The back-dated split uses it to put
    /// the scored rows strictly after the task's cutoff.
    pub published_unix: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dataset {
    pub n_bits: u32,
    pub rows: Vec<Row>,
}

impl Dataset {
    /// Hash of the dataset's canonical bytes. A nano declares this, and the
    /// contamination check re-trains against exactly it.
    pub fn hash(&self) -> Hash32 {
        let mut buf = Vec::with_capacity(self.rows.len() * 24);
        buf.extend_from_slice(&self.n_bits.to_be_bytes());
        buf.extend_from_slice(&(self.rows.len() as u32).to_be_bytes());
        for r in &self.rows {
            buf.extend_from_slice(&(r.bits.len() as u32).to_be_bytes());
            for b in &r.bits {
                buf.extend_from_slice(&b.to_be_bytes());
            }
            buf.extend_from_slice(&r.value.to_be_bytes());
            buf.extend_from_slice(&r.published_unix.to_be_bytes());
        }
        tagged("MATTER/DATASET", &[&buf])
    }

    /// Split by publication date: everything before `cutoff` may be trained on,
    /// everything at or after it is the scored set. Order is preserved, so both
    /// halves are the same on every machine.
    pub fn back_dated_split(&self, cutoff: u64) -> (Dataset, Dataset) {
        let mut train = Dataset { n_bits: self.n_bits, rows: Vec::new() };
        let mut scored = Dataset { n_bits: self.n_bits, rows: Vec::new() };
        for r in &self.rows {
            if r.published_unix < cutoff { &mut train } else { &mut scored }.rows.push(r.clone());
        }
        (train, scored)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadErr {
    BadHeader,
    BadRow(usize),
    NoRows,
}

impl Dataset {
    /// Load a real assay table.
    ///
    /// CSV, one header line, then `id,bits_hex,value_q16,published_unix`:
    /// `bits_hex` is the fingerprint as hex (bit 0 is the top bit of the first
    /// byte), `value_q16` is the measurement times 65536 (so pIC50 7.5 is
    /// 491520), `published_unix` is when it was published.
    ///
    /// Fingerprints are produced off-chain by a pinned tool and the dataset hash
    /// covers them, so no node needs a chemistry toolkit to verify a finding.
    /// Write the dataset in the same CSV form `from_csv` reads, so a node that
    /// posts a task can publish exactly the data the chain commits to. Round
    /// trips bit for bit: the hash of the reloaded dataset is the same.
    /// The same rows with their values removed.
    ///
    /// This is what a task publishes for its scored set. A finding is a list of
    /// predictions in the task's canonical row order, so miners need those rows
    /// and must not have their answers: the values are committed to in the task
    /// and revealed only after submissions close. Zeroing rather than dropping
    /// the column keeps the row order, which is the thing the predictions and
    /// the revealed values are both aligned to.
    pub fn without_values(&self) -> Dataset {
        Dataset {
            n_bits: self.n_bits,
            rows: self.rows.iter().map(|r| Row { value: 0, ..r.clone() }).collect(),
        }
    }

    pub fn to_csv(&self) -> String {
        let bytes = self.n_bits.div_ceil(8) as usize;
        let mut out = String::from("id,bits_hex,value_q16,published_unix\n");
        for (i, r) in self.rows.iter().enumerate() {
            let mut buf = vec![0u8; bytes];
            for &b in &r.bits {
                buf[(b / 8) as usize] |= 0x80 >> (b % 8);
            }
            let hex: String = buf.iter().map(|b| format!("{b:02x}")).collect();
            out.push_str(&format!("{i},{hex},{},{}\n", r.value, r.published_unix));
        }
        out
    }

    pub fn from_csv(text: &str, n_bits: u32) -> Result<Dataset, LoadErr> {
        let mut rows = Vec::new();
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header = lines.next().ok_or(LoadErr::BadHeader)?;
        if !header.to_lowercase().contains("bits_hex") {
            return Err(LoadErr::BadHeader);
        }
        for (n, line) in lines.enumerate() {
            let f: Vec<&str> = line.split(',').map(|x| x.trim()).collect();
            if f.len() < 4 {
                return Err(LoadErr::BadRow(n));
            }
            let mut bits = Vec::new();
            let (pairs, rest) = f[1].as_bytes().as_chunks::<2>();
            if !rest.is_empty() {
                return Err(LoadErr::BadRow(n));
            }
            for (byte_i, pair) in pairs.iter().enumerate() {
                let b = u8::from_str_radix(core::str::from_utf8(pair.as_slice()).map_err(|_| LoadErr::BadRow(n))?, 16)
                    .map_err(|_| LoadErr::BadRow(n))?;
                for k in 0..8u32 {
                    if b & (0x80 >> k) != 0 {
                        let idx = byte_i as u32 * 8 + k;
                        if idx >= n_bits {
                            return Err(LoadErr::BadRow(n));
                        }
                        bits.push(idx);
                    }
                }
            }
            rows.push(Row {
                bits,
                value: f[2].parse().map_err(|_| LoadErr::BadRow(n))?,
                published_unix: f[3].parse().map_err(|_| LoadErr::BadRow(n))?,
            });
        }
        if rows.is_empty() {
            return Err(LoadErr::NoRows);
        }
        Ok(Dataset { n_bits, rows })
    }
}

// ---------------------------------------------------------------- architecture

/// Architecture, fixed by `arch_id` in the nano spec. Miners cannot vary it:
/// every attempt must be the same amount of work for the lottery to be fair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arch {
    pub n_in: u32,
    pub n_hidden: u32,
}

/// Hyperparameters, fixed by `hparam_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HParams {
    /// Samples visited. Training is online: one sample, one update. With
    /// `val_shift` set this is a ceiling, not a target: the schedule stops at
    /// whatever length validated best.
    pub steps: u32,
    /// Weight update is `grad >> lr_shift`.
    pub lr_shift: u32,
    /// Initial weights are uniform in `-init_range..=init_range` (Q16).
    pub init_range: i32,
    /// Hold `1/2^val_shift` of the rows out of the first pass to choose a
    /// stopping point. 0 disables early stopping and trains the full `steps`.
    ///
    /// The slice is drawn at random, which is known to be too weak: see
    /// `HP_EARLY_STOP`. A split that separates analogues is what this wants.
    ///
    /// This exists because the architecture can memorise its training set: 1024
    /// inputs by 16 hidden units is 16,384 weights, and a real assay table runs
    /// to a few thousand rows. Measured on EGFR, training the full 24,000 steps
    /// reached 0.906 rank correlation on the rows it had seen and 0.068 on rows
    /// published after the cutoff, while stopping near 1,000 steps scored 0.217
    /// on those same unseen rows. A fixed step count therefore makes every
    /// honest miner submit a memorised model, so the stopping point has to be
    /// part of the work rather than a constant.
    pub val_shift: u32,
    /// How often the first pass measures validation error. Ignored when
    /// `val_shift` is 0.
    pub eval_every: u32,
    /// Every `decay_every` steps, shrink all weights by `w >> decay_shift`.
    /// 0 disables decay. Rarely-seen input bits otherwise keep whatever value
    /// memorised them.
    pub decay_shift: u32,
    pub decay_every: u32,
}

/// `arch_id = 1`: a 1024-bit fingerprint into 16 hidden units into one value.
/// 32 KB of int16 weights, which is what makes it shared-memory resident.
pub const ARCH_FP1024_H16: u16 = 1;
/// `hparam_id = 1`: the original fixed-length schedule. Overfits real data.
pub const HP_DEFAULT: u16 = 1;
/// `hparam_id = 3`: validated early stopping plus weight decay.
pub const HP_EARLY_STOP: u16 = 3;

/// The schedule the chain mines and verifies with.
///
/// One name, because this value has to be identical in the work a node hands
/// out, the loop a miner runs, and the retraining a verifier does — and it was
/// previously written out as a literal in a dozen places across the node, the
/// RPC and the miner. A copy of a consensus value in every file is a copy that
/// can disagree with the others, and one of them did: SWARMTR's self-test
/// trained the fixed-length schedule while claiming the validated one, and
/// reported six working GPUs as broken.
///
/// It is `HP_EARLY_STOP` because `HP_DEFAULT` does not produce models worth
/// mining. Measured on fifteen pooled cancer targets, the fixed-length schedule
/// reaches 0.071 rank correlation on compounds published after the cutoff while
/// ranking by molecular size alone reaches 0.208; the validated schedule reaches
/// 0.317. A network running the fixed-length schedule would mine, confirm and
/// pay correctly while producing nothing of scientific value, which is the one
/// thing it exists to do.
///
/// It costs roughly twenty times as much work per nano — two passes plus the
/// evaluations between them. Measured on the idle dataset, 39 ms against 695 ms.
/// Difficulty absorbs that, and fewer useful nanos beat many useless ones.
///
/// The ceiling scales with the data: see `ceiling_for`.
pub const HP_CONSENSUS: u16 = HP_EARLY_STOP;

/// Epochs over the data that the validated schedule's ceiling allows.
pub const CEILING_EPOCHS: usize = 5;
/// The fewest steps the ceiling ever allows, however small the dataset.
///
/// A small table peaks early — on EGFR's 2,648 rows the holdout peaks near a
/// thousand steps — but "early" is measured in steps, not epochs, so a pure
/// epoch count would starve a small dataset of the headroom early stopping needs
/// to find that peak. This floor keeps it well clear of one.
pub const CEILING_MIN: u32 = 24_000;
/// The most the ceiling ever allows.
///
/// Past roughly 384,000 steps the weights saturate and predictions collapse to a
/// single value, so the ceiling has to stay below that whatever the data: a
/// ceiling above the collapse point gives early stopping nothing to stop before.
pub const CEILING_MAX: u32 = 256_000;

/// How long the validated schedule may train on a dataset of `rows` rows.
///
/// A fixed step count means different things on different data. At 256,000 it
/// was about five epochs over the pooled cancer panel and two hundred and fifty
/// over the idle set — the same number standing for "barely enough" in one case
/// and "two orders of magnitude more than needed" in the other. Early stopping
/// found the right length inside it either way, so this was expense rather than
/// error, but it was expense paid on every nano of every block.
///
/// Measured in epochs instead, the ceiling means the same thing everywhere, and
/// is clamped at both ends for the reasons on the two constants above. On the
/// panel's 47,191 rows it comes to 235,955, so the schedule that was measured at
/// 0.317 is essentially unchanged; on the idle set's 1,024 it comes to the floor
/// of 24,000 rather than 256,000.
///
/// Deterministic, as it must be: the row count comes from a dataset the task
/// commits to by hash, so every node computes the same ceiling for the same
/// nano. A miner cannot choose a shorter one.
pub fn ceiling_for(rows: usize) -> u32 {
    let want = (CEILING_EPOCHS.saturating_mul(rows)).min(u32::MAX as usize) as u32;
    want.clamp(CEILING_MIN, CEILING_MAX)
}

/// How long a schedule actually trains on a dataset of `rows` rows.
///
/// The single definition, used by the reference trainer and by the miner when it
/// builds a GPU job. Two copies of a consensus value is two copies that can
/// disagree, and one already did: SWARMTR's self-test once trained the
/// fixed-length schedule while claiming the validated one and reported six
/// working GPUs as broken. A resolved step count has exactly that shape, so it
/// gets one home.
///
/// The fixed-length schedule is left alone — it has no validation pass and no
/// early stopping, so its step count is the length trained rather than a ceiling,
/// and old specs that declare it must stay reproducible.
pub fn resolved_steps(hp: &HParams, rows: usize) -> u32 {
    if hp.val_shift == 0 {
        hp.steps
    } else {
        ceiling_for(rows).min(hp.steps)
    }
}

pub fn arch(id: u16) -> Option<Arch> {
    match id {
        ARCH_FP1024_H16 => Some(Arch { n_in: 1024, n_hidden: 16 }),
        // 64 KB of weights: shared-memory resident only from sm_75 up, so this
        // one is held back until the network can require newer cards.
        2 => Some(Arch { n_in: 1024, n_hidden: 32 }),
        _ => None,
    }
}

/// Bytes of GPU shared memory an architecture needs: int16 weights, plus the
/// biases, the second layer and one hidden vector as int32.
pub fn shared_bytes(a: Arch) -> usize {
    a.n_in as usize * a.n_hidden as usize * 2 + a.n_hidden as usize * 12
}

pub fn hparams(id: u16) -> Option<HParams> {
    match id {
        // Legacy: a fixed-length schedule with no validation. Kept so old
        // specs stay reproducible; it overfits real assay data badly.
        HP_DEFAULT => Some(HParams {
            steps: 24_000,
            lr_shift: 9,
            init_range: ONE / 64,
            val_shift: 0,
            eval_every: 0,
            decay_shift: 0,
            decay_every: 0,
        }),
        2 => Some(HParams {
            steps: 60_000,
            lr_shift: 10,
            init_range: ONE / 64,
            val_shift: 0,
            eval_every: 0,
            decay_shift: 0,
            decay_every: 0,
        }),
        // Early stopping on held-out rank correlation, plus weight decay.
        //
        // This is the schedule that works, and what a task should use — but
        // only for a task that pools many targets, and the kernel cannot run it
        // yet (see below).
        //
        // On a pooled panel of fifteen cancer targets, 47,191 compounds
        // published before 2017 scored against 43,860 published after, the
        // swarm reaches 0.317 rank correlation where ranking by molecular size
        // alone reaches 0.208, with shuffled labels at -0.016. It also beats a
        // hand-tuned fixed 96,000 steps, which scores 0.280: validation picks a
        // different length for each nano, and that disagreement is where the
        // ensemble's advantage comes from.
        //
        // On one target it does not work and cannot be made to. EGFR alone
        // scores 0.100 against a 0.360 size baseline, because a single assay
        // table is mostly analogue series: at a 55% Tanimoto cut only 261 of
        // 2,648 EGFR compounds are independent, so the architecture carries
        // about sixty parameters per independent example. Pooling targets is
        // not tuning, it is what makes the task learnable at all.
        //
        // The stopping rule counts ordered pairs rather than computing the
        // exact rank correlation, because the exact one cannot be computed
        // where the work happens: it needs a sort and 128-bit arithmetic with an
        // integer square root, per nano per evaluation, for thousands of nanos
        // whose weights never leave shared memory. Counting pairs needs a
        // comparison. Measured on the pooled panel that costs about 0.02 of
        // correlation — 0.298 against 0.317 — and the pair count barely matters
        // between 512 and 8,192, so the gap is the metric and not the sample.
        //
        // Two things must still follow before this can be the default. The CUDA
        // kernel implements the fixed-length loop only, so it cannot yet
        // reproduce a two-pass validated schedule and would disagree with this
        // reference on every block. And the validation split is drawn at random,
        // which works here only because a slice of a pooled panel contains
        // chemistry from other targets; on a narrow task it would leak through
        // analogues again.
        HP_EARLY_STOP => Some(HParams {
            // A ceiling, not a target. It has to sit well above the best
            // schedule or early stopping cannot reach it: at 24,000 this
            // schedule scored 0.240 on the pooled cancer panel while a fixed
            // 96,000 scored 0.280, purely because it could not train that long.
            // It also has to sit above the point where the model falls apart,
            // so that stopping has something to stop before: past roughly
            // 384,000 steps the weights saturate and predictions collapse to a
            // single value.
            steps: 256_000,
            lr_shift: 9,
            init_range: ONE / 64,
            val_shift: 2,
            eval_every: 4_000,
            decay_shift: 7,
            decay_every: 500,
        }),
        _ => None,
    }
}

// ---------------------------------------------------------------- weights

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weights {
    pub arch: Arch,
    /// Input to hidden, row-major: `w1[i * n_hidden + j]`, int16 so the layer is
    /// 32 KB and lives in shared memory on the GPU.
    pub w1: Vec<W1>,
    pub b1: Vec<i32>,
    pub w2: Vec<i32>,
    pub b2: i32,
}

impl Weights {
    pub fn params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1
    }

    /// Canonical bytes: big-endian, in a fixed order, so the hash of a trained
    /// nano is the same everywhere.
    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(self.w1.len() * 2 + (self.b1.len() + self.w2.len() + 1) * 4 + 8);
        b.extend_from_slice(&self.arch.n_in.to_be_bytes());
        b.extend_from_slice(&self.arch.n_hidden.to_be_bytes());
        for v in &self.w1 {
            b.extend_from_slice(&v.to_be_bytes());
        }
        for v in self.b1.iter().chain(&self.w2).chain(core::iter::once(&self.b2)) {
            b.extend_from_slice(&v.to_be_bytes());
        }
        b
    }

    /// The proof of work: `SHAKE256("MATTER/WEIGHTS" ‖ weights)`.
    pub fn hash(&self) -> Hash32 {
        matter_core::block::weights_hash(&self.encode())
    }

    /// Predicted value in Q16.
    pub fn predict(&self, bits: &[u32]) -> i32 {
        let h = self.n_hidden();
        let mut acc: i64 = self.b2 as i64;
        for j in 0..h {
            let hv = self.hidden(bits, j);
            acc += (self.w2[j] as i64 * hv as i64) >> SHIFT;
        }
        acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32
    }

    fn n_hidden(&self) -> usize {
        self.arch.n_hidden as usize
    }

    /// One hidden unit, post-ReLU. Summed over set bits in ascending order —
    /// that fixed order is what a GPU implementation must also use.
    pub fn hidden(&self, bits: &[u32], j: usize) -> i32 {
        let h = self.n_hidden();
        let mut acc: i64 = self.b1[j] as i64;
        for &i in bits {
            acc += self.w1[i as usize * h + j] as i64;
        }
        acc.clamp(0, i32::MAX as i64) as i32
    }
}

// ---------------------------------------------------------------- training

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainErr {
    /// The spec names a different architecture or schedule from the one asked
    /// for. Training either way would produce weights that are not this nano's.
    SpecMismatch,
    UnknownArch,
    UnknownHParams,
    DataHashMismatch,
    EmptyDataset,
    BitOutOfRange,
}

/// Train one nano. Deterministic: the same spec and the same data give the same
/// weights, bit for bit, on any machine.
///
/// `data` must be exactly the data the spec declares — the caller checks the
/// hash, which is what makes the contamination check work.
pub fn train(data: &Dataset, spec: &NanoSpec, arch_id: u16, hparam_id: u16) -> Result<Weights, TrainErr> {
    // A nano's spec is its identity, and it already names its architecture and
    // schedule. Taking them as arguments as well means a caller can ask for a
    // nano to be trained by parameters other than the ones it declares, and the
    // old behaviour was to ignore the spec and do as the arguments said — which
    // returns weights that do not belong to that nano, confidently and with no
    // error at all.
    //
    // That cost a round trip on real mining hardware. SWARMTR's self-test built
    // a spec naming the validated schedule and then passed the fixed-length one
    // here, so the "reference" trained a different model from the GPU and five
    // perfectly good cards were reported as disagreeing with it. A contradiction
    // between a spec and its arguments is now an error.
    if spec.arch_id != arch_id || spec.hparam_id != hparam_id {
        return Err(TrainErr::SpecMismatch);
    }
    let a = arch(arch_id).ok_or(TrainErr::UnknownArch)?;
    let hp = hparams(hparam_id).ok_or(TrainErr::UnknownHParams)?;
    train_explicit(data, spec, a, hp)
}

/// Train with an architecture given directly rather than by id. Consensus always
/// goes through [`train`]; this exists for experiments on new shapes.
///
// Indices are written out rather than iterated: the exact order of every sum and
// every update is a consensus rule, and it should be obvious in the source which
// order that is. Iterator sugar would hide it.
#[allow(clippy::needless_range_loop)]
/// What each stage of the validated schedule produced.
///
/// A weights hash tells you two implementations disagree. It does not tell you
/// where, and "somewhere in twenty-four thousand steps" is not a starting point.
/// This records the stages a GPU can be checked against one at a time: the split
/// it drew, the pairs it judges on, every score it gave, and the length it chose.
/// The first stage that differs is the bug.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct Trace {
    /// Rows held out of the first pass.
    pub n_val: u32,
    /// Pairs the stopping rule judges on.
    pub n_pairs: u32,
    /// `(steps so far, concordance)` at every evaluation, in order.
    pub evals: Vec<(u32, i64)>,
    /// The length pass two was run for.
    pub best_steps: u32,
    /// Weights at the end of pass one, before pass two restarts.
    pub pass1_hash: Hash32,
}

/// Train, and record what each stage produced. Identical arithmetic to
/// `train_explicit`; the trace is written alongside and changes nothing.
pub fn train_traced(data: &Dataset, spec: &NanoSpec, a: Arch, hp: HParams) -> Result<(Weights, Trace), TrainErr> {
    let mut t = Trace::default();
    let w = train_inner(data, spec, a, hp, Some(&mut t))?;
    Ok((w, t))
}

pub fn train_explicit(data: &Dataset, spec: &NanoSpec, a: Arch, hp: HParams) -> Result<Weights, TrainErr> {
    train_inner(data, spec, a, hp, None)
}

fn train_inner(
    data: &Dataset,
    spec: &NanoSpec,
    a: Arch,
    hp: HParams,
    mut trace: Option<&mut Trace>,
) -> Result<Weights, TrainErr> {
    if data.rows.is_empty() {
        return Err(TrainErr::EmptyDataset);
    }
    if data.hash() != spec.data_hash {
        return Err(TrainErr::DataHashMismatch);
    }
    if data.rows.iter().any(|r| r.bits.iter().any(|&b| b >= a.n_in)) {
        return Err(TrainErr::BitOutOfRange);
    }
    debug_assert!(shared_bytes(a) <= 48 << 10, "an architecture must fit in GPU shared memory");

    let n = data.rows.len();

    // No validation slice: the original fixed-length schedule, unchanged.
    if hp.val_shift == 0 {
        let mut w = init_weights(spec, a, &hp);
        let idx: Vec<u32> = (0..n as u32).collect();
        run_span(data, &idx, &mut w, &hp, spec, hp.steps, None);
        return Ok(w);
    }

    // Split the rows: `1/2^val_shift` of them judge the stopping point and are
    // kept out of the first pass entirely. The permutation comes from the nano
    // seed, so every node reproduces the same split and two nanos on the same
    // task split differently — which is where ensemble diversity comes from.
    let mut split = Stream::new("MATTER/VALSPLIT", &spec.seed);
    let mut perm: Vec<u32> = (0..n as u32).collect();
    split.shuffle(&mut perm);
    let n_val = (n >> hp.val_shift).max(1);
    if n <= n_val + 1 {
        return Err(TrainErr::EmptyDataset);
    }
    let (val, fit) = perm.split_at(n_val);
    if let Some(t) = trace.as_mut() {
        t.n_val = n_val as u32;
    }

    // Pass 1: train on `fit`, and every `eval_every` steps ask `val` how the
    // model does on rows it has never seen. Remember the length that answered
    // best. Nothing is snapshotted — holding a second copy of the weights would
    // double the 32 KB layer and push the nano out of GPU shared memory, so the
    // pass records a step count and not a model.
    let mut probe = init_weights(spec, a, &hp);
    let mut best_score = i64::MIN;
    let mut best_steps = hp.eval_every.max(1);
    let pairs = val_pairs(data, val, &spec.seed, VAL_PAIRS);
    if let Some(t) = trace.as_mut() {
        t.n_pairs = pairs.len() as u32;
    }
    // The ceiling is the dataset's, not the schedule's: `hp.steps` is the cap
    // this resolves against rather than the length actually trained.
    let ceiling = resolved_steps(&hp, n);
    run_span(
        data,
        fit,
        &mut probe,
        &hp,
        spec,
        ceiling,
        Some(Watch {
            pairs: &pairs,
            data,
            best_score: &mut best_score,
            best_steps: &mut best_steps,
            evals: trace.as_mut().map(|t| &mut t.evals),
        }),
    );

    // Pass 2: start again from the same seed and train on every row, including
    // the validation slice, for exactly the length that validated best. Costs
    // one more pass; a nano is ~40 ms against a 60 s block, so that is affordable
    // and it keeps the final model fitted on all the data.
    if let Some(t) = trace.as_mut() {
        t.best_steps = best_steps;
        t.pass1_hash = probe.hash();
    }
    let mut w = init_weights(spec, a, &hp);
    let all: Vec<u32> = (0..n as u32).collect();
    run_span(data, &all, &mut w, &hp, spec, best_steps, None);
    Ok(w)
}

/// Initial weights for a spec. Identical for the same seed, which is what lets
/// the second pass restart from exactly where the first one did.
fn init_weights(spec: &NanoSpec, a: Arch, hp: &HParams) -> Weights {
    let h = a.n_hidden as usize;
    let mut init = Stream::new("MATTER/INIT", &spec.seed);
    Weights {
        arch: a,
        w1: (0..a.n_in as usize * h).map(|_| init.centered(hp.init_range) as W1).collect(),
        b1: (0..h).map(|_| init.centered(hp.init_range)).collect(),
        w2: (0..h).map(|_| init.centered(hp.init_range)).collect(),
        b2: 0,
    }
}

/// Pairs of validation rows whose scored values differ, chosen from the seed.
///
/// This is the stopping metric's whole input, and it is fixed before training
/// starts so every evaluation is measured against exactly the same question.
///
/// Pairs with equal values are skipped at selection: they say nothing about
/// ordering, and leaving them in would dilute the signal with rows that cannot
/// be got right or wrong.
/// How many validation pairs the stopping rule judges on.
///
/// Each pair costs two predictions, so this is also the cost of an evaluation:
/// 2,048 pairs against a validation slice of twelve thousand rows is a sixth of
/// the work of scoring the slice outright, and needs no sort.
pub const VAL_PAIRS: usize = 2_048;

/// What the first pass watches while it trains.
struct Watch<'a> {
    pairs: &'a [(u32, u32)],
    data: &'a Dataset,
    best_score: &'a mut i64,
    best_steps: &'a mut u32,
    /// Every evaluation, recorded, when something is tracing. Consensus does not
    /// read this; it exists so a GPU can be compared stage by stage against the
    /// reference instead of only at the final hash, which says nothing about
    /// where two implementations parted company.
    evals: Option<&'a mut Vec<(u32, i64)>>,
}

fn val_pairs(data: &Dataset, idx: &[u32], seed: &[u8; 32], want: usize) -> Vec<(u32, u32)> {
    if idx.len() < 2 {
        return Vec::new();
    }
    let mut st = Stream::new("MATTER/VALPAIRS", seed);
    let mut out = Vec::with_capacity(want);
    // Bounded attempts: a column that is almost all ties would otherwise spin.
    for _ in 0..want * 4 {
        if out.len() >= want {
            break;
        }
        let a = idx[st.below(idx.len() as u32) as usize];
        let b = idx[st.below(idx.len() as u32) as usize];
        if a == b {
            continue;
        }
        if data.rows[a as usize].value == data.rows[b as usize].value {
            continue;
        }
        out.push((a, b));
    }
    out
}

/// How many of those pairs the model puts in the right order, as concordant
/// minus discordant.
///
/// This is Kendall's tau over a fixed sample, and it exists because the exact
/// rank correlation cannot be computed where the work actually happens. The
/// reference sorts the validation slice and finishes in 128-bit arithmetic with
/// an integer square root; on a GPU that is a sort and a wide-integer routine
/// per nano per evaluation, for thousands of nanos at once, and the whole point
/// of the architecture is that a nano's weights stay in shared memory and never
/// leave. Counting ordered pairs needs no sort, no wide arithmetic and no square
/// root — just a comparison — and it only predicts the rows the pairs name,
/// rather than the entire slice.
///
/// It measures ordering directly, which is what matters: absolute error on
/// held-out rows falls for as long as training continues, while the ability to
/// rank peaks early and then collapses, so a stopping rule built on error picks
/// the worst available model.
fn val_concordance(w: &Weights, data: &Dataset, pairs: &[(u32, u32)]) -> Option<i64> {
    if pairs.is_empty() {
        return None;
    }
    let mut net: i64 = 0;
    for &(a, b) in pairs {
        let ra = &data.rows[a as usize];
        let rb = &data.rows[b as usize];
        let dp = w.predict(&ra.bits) as i64 - w.predict(&rb.bits) as i64;
        let dt = ra.value as i64 - rb.value as i64;
        // A prediction that ties says nothing, and must not count as correct:
        // a model that predicts one constant would otherwise score perfectly.
        if dp == 0 {
            continue;
        }
        if (dp > 0) == (dt > 0) {
            net += 1;
        } else {
            net -= 1;
        }
    }
    Some(net)
}

/// Train `w` for `steps` samples drawn from `idx`.
///
/// With `watch` set, every `eval_every` steps the weights are scored against a
/// held-out slice and the best-scoring length is recorded.
//
// Indices are written out rather than iterated: the exact order of every sum and
// every update is a consensus rule, and it should be obvious in the source which
// order that is. Iterator sugar would hide it.
#[allow(clippy::needless_range_loop)]
fn run_span(
    data: &Dataset,
    idx: &[u32],
    w: &mut Weights,
    hp: &HParams,
    spec: &NanoSpec,
    steps: u32,
    mut watch: Option<Watch>,
) {
    if idx.is_empty() {
        return;
    }
    let h = w.arch.n_hidden as usize;
    // Visit order: a reshuffled permutation per pass, from the seed.
    let mut order: Vec<u32> = (0..idx.len() as u32).collect();
    let mut shuf = Stream::new("MATTER/ORDER", &spec.seed);
    shuf.shuffle(&mut order);

    let mut hv = vec![0i32; h];
    for step in 0..steps as usize {
        let pos = step % idx.len();
        if pos == 0 && step > 0 {
            shuf.shuffle(&mut order);
        }
        let row = &data.rows[idx[order[pos] as usize] as usize];

        // Forward.
        let mut y: i64 = w.b2 as i64;
        for j in 0..h {
            hv[j] = w.hidden(&row.bits, j);
            y += (w.w2[j] as i64 * hv[j] as i64) >> SHIFT;
        }

        // Error, clipped.
        let e = (y - row.value as i64).clamp(-MAX_ERR, MAX_ERR);
        if e != 0 {
            // Backward and update, in one pass, in index order.
            for j in 0..h {
                let g2 = shr_round(e * hv[j] as i64, SHIFT);
                w.w2[j] = sub_shift(w.w2[j], g2, hp.lr_shift);
                if hv[j] > 0 {
                    let dh = shr_round(e * w.w2[j] as i64, SHIFT);
                    if dh != 0 {
                        for &i in &row.bits {
                            let k = i as usize * h + j;
                            w.w1[k] = sub_shift_w1(w.w1[k], dh, hp.lr_shift);
                        }
                        w.b1[j] = sub_shift(w.b1[j], dh, hp.lr_shift);
                    }
                }
            }
            w.b2 = sub_shift(w.b2, e, hp.lr_shift);
        }

        // Decay pulls every weight toward zero by a fixed fraction. A bit seen
        // once keeps whatever value fitted that one row unless something pulls
        // it back; this is that something.
        if hp.decay_shift > 0 && hp.decay_every > 0 && (step + 1) % hp.decay_every as usize == 0 {
            for k in 0..w.w1.len() {
                let d = shr_round(w.w1[k] as i64, hp.decay_shift);
                w.w1[k] = (w.w1[k] as i64 - d) as W1;
            }
            for j in 0..h {
                w.w2[j] = (w.w2[j] as i64 - shr_round(w.w2[j] as i64, hp.decay_shift)) as i32;
            }
        }

        if let Some(wa) = watch.as_mut() {
            if hp.eval_every > 0 && (step + 1) % hp.eval_every as usize == 0 {
                if let Some(score) = val_concordance(w, wa.data, wa.pairs) {
                    if let Some(ev) = wa.evals.as_mut() {
                        ev.push((step as u32 + 1, score));
                    }
                    if score > *wa.best_score {
                        *wa.best_score = score;
                        *wa.best_steps = step as u32 + 1;
                    }
                }
            }
        }
    }
}

/// Divide by `2^shift`, rounding to nearest, symmetrically about zero.
///
/// A plain arithmetic `>>` rounds toward negative infinity, which is NOT safe
/// here even though it is deterministic. It is asymmetric: with `shift = 9`, a
/// gradient of `+1` shifts to `0` and moves nothing, while `-1` shifts to `-1`
/// and moves the weight by a full unit. Every sub-quantum negative gradient
/// therefore nudges its weight one way and every positive one is discarded, so
/// across millions of updates the whole weight matrix ratchets in one
/// direction. A nano trained that way stops responding to its labels and its
/// output collapses onto the number of set bits in the input — measured on real
/// assay data as a 64/36 split in weight sign and a mean of +716 against an
/// initial mean of zero.
///
/// Rounding to nearest with a sign-symmetric rule removes the bias and stays
/// exact integer arithmetic, so every node still computes bit-identical
/// weights.
#[inline]
fn shr_round(v: i64, shift: u32) -> i64 {
    if shift == 0 {
        return v;
    }
    let half = 1i64 << (shift - 1);
    if v >= 0 {
        (v.saturating_add(half)) >> shift
    } else {
        -((half.saturating_sub(v)) >> shift)
    }
}

/// `v - g/2^shift`, rounded symmetrically and saturating.
#[inline]
fn sub_shift(v: i32, g: i64, shift: u32) -> i32 {
    (v as i64).saturating_sub(shr_round(g, shift)).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// The same, clamped to int16. Trained weights sit far inside this range, so the
/// clamp is a guard rather than a limit — but it must saturate identically
/// everywhere, not wrap.
#[inline]
fn sub_shift_w1(v: W1, g: i64, shift: u32) -> W1 {
    (v as i64).saturating_sub(shr_round(g, shift)).clamp(W1::MIN as i64, W1::MAX as i64) as W1
}

/// Predictions for a scored set, in row order — what a finding publishes.
pub fn predict_all(w: &Weights, scored: &Dataset) -> Vec<i32> {
    scored.rows.iter().map(|r| w.predict(&r.bits)).collect()
}

#[cfg(test)]
mod rounding {
    use super::*;

    #[test]
    fn gradient_rounding_is_symmetric_about_zero() {
        // The bug this guards: a plain arithmetic `>>` rounds toward negative
        // infinity, so `+1 >> 9` is 0 and moves nothing while `-1 >> 9` is -1
        // and moves a weight a whole unit. Sub-quantum gradients then only ever
        // push one way.
        for shift in 1..=16u32 {
            let q = 1i64 << shift;
            for mag in [0, 1, 2, q / 4, q / 2 - 1, q / 2, q - 1, q, q + 1, 3 * q, 1 << 30] {
                assert_eq!(
                    shr_round(mag, shift),
                    -shr_round(-mag, shift),
                    "shr_round({mag}, {shift}) is not the mirror of its negation"
                );
            }
            // A plain shift fails exactly this case; round-to-nearest must not.
            assert_eq!(shr_round(1, shift), -shr_round(-1, shift));
        }
    }

    #[test]
    fn rounding_is_to_nearest_not_toward_zero() {
        // Half a quantum and above must move a weight, or small but real
        // gradients are silently discarded and the model stops learning from
        // them.
        assert_eq!(shr_round(1 << 8, 9), 1, "half a quantum should round up");
        assert_eq!(shr_round(-(1 << 8), 9), -1, "and the same downward");
        assert_eq!(shr_round((1 << 8) - 1, 9), 0, "just under half stays put");
    }

    #[test]
    fn training_does_not_ratchet_weights_one_way() {
        // The symptom the asymmetry produced, caught directly: on data centred
        // about zero an unbiased learner ends with roughly as many positive
        // weights as negative. With the arithmetic shift this came out at 64/36
        // with a mean of +716 against an initial mean of zero, and the nano's
        // output collapsed onto the number of set bits in its input.
        let cutoff = 1_767_225_600u64;
        let all = synth::dataset(matter_core::hash::tagged("MATTER/TEST", &[b"ratchet"]), 1_500, cutoff);
        let (train_set, _) = all.back_dated_split(cutoff);
        let spec = NanoSpec {
            task_id: matter_core::hash::tagged("MATTER/TEST", &[b"task"]),
            seed: matter_core::hash::tagged("MATTER/TEST", &[b"seed"]),
            arch_id: ARCH_FP1024_H16,
            hparam_id: HP_DEFAULT,
            data_hash: train_set.hash(),
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        };
        let w = train(&train_set, &spec, ARCH_FP1024_H16, HP_DEFAULT).expect("trains");

        let pos = w.w1.iter().filter(|&&x| x > 0).count();
        let total = w.w1.len();
        let share = pos as f64 / total as f64;
        assert!(
            (0.42..=0.58).contains(&share),
            "weight signs are lopsided ({pos}/{total} positive): the update is biased"
        );

        let mean = w.w1.iter().map(|&x| x as i64).sum::<i64>() / total as i64;
        assert!(
            mean.abs() < 200,
            "weights drifted to a mean of {mean}; an unbiased update stays near zero"
        );
    }
}

#[cfg(test)]
mod stopping {
    use super::*;

    fn tiny() -> Dataset {
        synth::dataset(matter_core::hash::tagged("MATTER/TEST", &[b"stop"]), 400, 0)
    }

    #[test]
    fn a_constant_prediction_scores_nothing() {
        // The stopping rule must not reward a model that says the same thing
        // about every compound. Scored on predictions alone, ties have to count
        // as neither right nor wrong: counting them as correct would make the
        // degenerate model look perfect and the rule would stop there.
        let data = tiny();
        let idx: Vec<u32> = (0..data.rows.len() as u32).collect();
        let pairs = val_pairs(&data, &idx, &[3u8; 32], 256);
        assert!(pairs.len() > 100, "there should be plenty of unequal pairs");

        let spec = NanoSpec {
            task_id: [0u8; 32],
            seed: [4u8; 32],
            arch_id: ARCH_FP1024_H16,
            hparam_id: HP_DEFAULT,
            data_hash: data.hash(),
            code_version: matter_core::types::TRAINER_CODE_VERSION,
        };
        // Weights of all zero predict the same value for every input.
        let mut w = train_explicit(
            &data,
            &spec,
            arch(ARCH_FP1024_H16).unwrap(),
            HParams { steps: 0, init_range: 0, ..hparams(HP_DEFAULT).unwrap() },
        )
        .expect("initialises");
        w.w1.iter_mut().for_each(|x| *x = 0);
        w.w2.iter_mut().for_each(|x| *x = 0);
        w.b1.iter_mut().for_each(|x| *x = 0);
        w.b2 = 0;
        assert_eq!(val_concordance(&w, &data, &pairs), Some(0), "a flat model orders nothing");
    }

    #[test]
    fn pairs_never_compare_equal_values() {
        // A pair whose scored values match cannot be got right or wrong, so
        // including it would only dilute the measurement.
        let data = tiny();
        let idx: Vec<u32> = (0..data.rows.len() as u32).collect();
        for (a, b) in val_pairs(&data, &idx, &[7u8; 32], 512) {
            assert_ne!(a, b);
            assert_ne!(data.rows[a as usize].value, data.rows[b as usize].value);
        }
    }

    #[test]
    fn the_same_seed_always_picks_the_same_pairs() {
        // The pairs are part of what every node must reproduce: two nodes that
        // sampled differently would stop at different steps and compute
        // different weights for the same nano.
        let data = tiny();
        let idx: Vec<u32> = (0..data.rows.len() as u32).collect();
        let a = val_pairs(&data, &idx, &[11u8; 32], 300);
        let b = val_pairs(&data, &idx, &[11u8; 32], 300);
        let c = val_pairs(&data, &idx, &[12u8; 32], 300);
        assert_eq!(a, b, "the same seed must give the same pairs");
        assert_ne!(a, c, "a different seed should give different pairs");
    }
}


#[cfg(test)]
mod ceiling_tests {
    use super::*;

    /// The ceiling has to mean the same thing on any dataset, and stay inside
    /// the bounds that make early stopping work at all.
    #[test]
    fn the_ceiling_scales_with_the_data_and_stays_in_bounds() {
        // Small data gets the floor, not five epochs of it: the optimum is a
        // step count, so a tiny table still needs room to reach it.
        assert_eq!(ceiling_for(1_024), CEILING_MIN, "the idle dataset");
        assert_eq!(ceiling_for(2_648), CEILING_MIN, "EGFR alone");
        // The panel lands between the bounds, which is the case the measured
        // 0.317 was taken on.
        let panel = ceiling_for(47_191);
        assert_eq!(panel, 235_955);
        assert!(panel > CEILING_MIN && panel < CEILING_MAX);
        // Nothing reaches the point where the weights saturate, whatever it is
        // handed — including a row count that would overflow the multiply.
        assert_eq!(ceiling_for(200_000), CEILING_MAX);
        assert_eq!(ceiling_for(usize::MAX), CEILING_MAX, "no overflow, no wrap to a tiny ceiling");
        for rows in [0, 1, 7, 999, 1_000_000] {
            let c = ceiling_for(rows);
            assert!((CEILING_MIN..=CEILING_MAX).contains(&c), "{rows} rows gave {c}");
        }
    }

    /// Consensus depends on this: two nodes with the same dataset must resolve
    /// the same ceiling, or they train different nanos and disagree on a block.
    #[test]
    fn the_ceiling_is_a_function_of_the_row_count_alone() {
        for rows in [1_024, 2_648, 47_191] {
            assert_eq!(ceiling_for(rows), ceiling_for(rows));
        }
        // And it is monotonic, so more data never means a shorter ceiling.
        let mut last = 0;
        for rows in [0, 1_000, 5_000, 20_000, 50_000, 60_000] {
            let c = ceiling_for(rows);
            assert!(c >= last, "{rows} rows gave {c} after {last}");
            last = c;
        }
    }
}
