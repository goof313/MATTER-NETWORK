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
    /// Samples visited. Training is online: one sample, one update.
    pub steps: u32,
    /// Weight update is `grad >> lr_shift`.
    pub lr_shift: u32,
    /// Initial weights are uniform in `-init_range..=init_range` (Q16).
    pub init_range: i32,
}

/// `arch_id = 1`: a 1024-bit fingerprint into 16 hidden units into one value.
/// 32 KB of int16 weights, which is what makes it shared-memory resident.
pub const ARCH_FP1024_H16: u16 = 1;
/// `hparam_id = 1`: the default schedule.
pub const HP_DEFAULT: u16 = 1;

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
        HP_DEFAULT => Some(HParams { steps: 24_000, lr_shift: 9, init_range: ONE / 64 }),
        2 => Some(HParams { steps: 60_000, lr_shift: 10, init_range: ONE / 64 }),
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
pub fn train_explicit(data: &Dataset, spec: &NanoSpec, a: Arch, hp: HParams) -> Result<Weights, TrainErr> {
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

    let h = a.n_hidden as usize;
    let mut init = Stream::new("MATTER/INIT", &spec.seed);
    let mut w = Weights {
        arch: a,
        w1: (0..a.n_in as usize * h).map(|_| init.centered(hp.init_range) as W1).collect(),
        b1: (0..h).map(|_| init.centered(hp.init_range)).collect(),
        w2: (0..h).map(|_| init.centered(hp.init_range)).collect(),
        b2: 0,
    };

    // Visit order: a reshuffled permutation per pass, from the seed.
    let n = data.rows.len() as u32;
    let mut order: Vec<u32> = (0..n).collect();
    let mut shuf = Stream::new("MATTER/ORDER", &spec.seed);
    shuf.shuffle(&mut order);

    let mut hv = vec![0i32; h];
    for step in 0..hp.steps as usize {
        let pos = step % n as usize;
        if pos == 0 && step > 0 {
            shuf.shuffle(&mut order);
        }
        let row = &data.rows[order[pos] as usize];

        // Forward.
        let mut y: i64 = w.b2 as i64;
        for j in 0..h {
            hv[j] = w.hidden(&row.bits, j);
            y += (w.w2[j] as i64 * hv[j] as i64) >> SHIFT;
        }

        // Error, clipped.
        let e = (y - row.value as i64).clamp(-MAX_ERR, MAX_ERR);
        if e == 0 {
            continue;
        }

        // Backward and update, in one pass, in index order.
        for j in 0..h {
            let g2 = (e * hv[j] as i64) >> SHIFT;
            w.w2[j] = sub_shift(w.w2[j], g2, hp.lr_shift);
            if hv[j] > 0 {
                let dh = (e * w.w2[j] as i64) >> SHIFT;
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
    Ok(w)
}

/// `v - (g >> shift)`, saturating. Arithmetic shift rounds toward negative
/// infinity, which is fine as long as it does so identically everywhere.
#[inline]
fn sub_shift(v: i32, g: i64, shift: u32) -> i32 {
    (v as i64).saturating_sub(g >> shift).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// The same, clamped to int16. Trained weights sit far inside this range, so the
/// clamp is a guard rather than a limit — but it must saturate identically
/// everywhere, not wrap.
#[inline]
fn sub_shift_w1(v: W1, g: i64, shift: u32) -> W1 {
    (v as i64).saturating_sub(g >> shift).clamp(W1::MIN as i64, W1::MAX as i64) as W1
}

/// Predictions for a scored set, in row order — what a finding publishes.
pub fn predict_all(w: &Weights, scored: &Dataset) -> Vec<i32> {
    scored.rows.iter().map(|r| w.predict(&r.bits)).collect()
}
