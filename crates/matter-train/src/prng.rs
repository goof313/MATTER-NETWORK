//! Deterministic randomness. Every random choice in training — weight
//! initialisation and the order samples are visited — comes from here, seeded by
//! the nano's seed, so two machines make the same choices.

use matter_core::hash::tagged;

/// A SHAKE256-derived stream. Cheap, portable, and identical everywhere.
pub struct Stream {
    block: [u8; 32],
    counter: u64,
    pos: usize,
    tag: &'static str,
    seed: [u8; 32],
}

impl Stream {
    pub fn new(tag: &'static str, seed: &[u8; 32]) -> Self {
        let mut s = Stream { block: [0; 32], counter: 0, pos: 32, tag, seed: *seed };
        s.refill();
        s
    }

    fn refill(&mut self) {
        self.block = tagged(self.tag, &[&self.seed, &self.counter.to_be_bytes()]);
        self.counter += 1;
        self.pos = 0;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.pos + 4 > 32 {
            self.refill();
        }
        let v = u32::from_be_bytes(self.block[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }

    /// Uniform in `0..n`, by rejection so the result has no modulo bias — bias
    /// would be harmless statistically but must still be identical everywhere.
    pub fn below(&mut self, n: u32) -> u32 {
        assert!(n > 0);
        let limit = u32::MAX - (u32::MAX % n) - (n - 1);
        loop {
            let v = self.next_u32();
            if v <= limit {
                return v % n;
            }
        }
    }

    /// Symmetric integer in `-range..=range`.
    pub fn centered(&mut self, range: i32) -> i32 {
        self.below(range as u32 * 2 + 1) as i32 - range
    }

    /// Fisher-Yates, in a fixed order.
    pub fn shuffle(&mut self, v: &mut [u32]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i as u32 + 1) as usize;
            v.swap(i, j);
        }
    }
}
