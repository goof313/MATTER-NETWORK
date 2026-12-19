//! Canonical encoding. Consensus requires that two nodes encoding the same value
//! produce the same bytes, so everything is fixed-width big-endian or
//! length-prefixed, and nothing is optional or reordered.

use crate::hash::{tagged, Hash32};

#[derive(Default, Debug, Clone)]
pub struct Enc(pub Vec<u8>);

impl Enc {
    pub fn new() -> Self {
        Enc(Vec::new())
    }
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.0.push(v);
        self
    }
    pub fn u16(&mut self, v: u16) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    pub fn i32(&mut self, v: i32) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    pub fn i64(&mut self, v: i64) -> &mut Self {
        self.0.extend_from_slice(&v.to_be_bytes());
        self
    }
    pub fn fixed(&mut self, v: &[u8]) -> &mut Self {
        self.0.extend_from_slice(v);
        self
    }
    /// Length-prefixed bytes (u32 big-endian length).
    pub fn bytes(&mut self, v: &[u8]) -> &mut Self {
        self.u32(v.len() as u32);
        self.0.extend_from_slice(v);
        self
    }
    pub fn str(&mut self, v: &str) -> &mut Self {
        self.bytes(v.as_bytes())
    }
    pub fn i32s(&mut self, v: &[i32]) -> &mut Self {
        self.u32(v.len() as u32);
        for x in v {
            self.0.extend_from_slice(&x.to_be_bytes());
        }
        self
    }
    pub fn finish(&self) -> Vec<u8> {
        self.0.clone()
    }
}

#[derive(Debug)]
pub struct Dec<'a> {
    b: &'a [u8],
    pos: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum DecErr {
    Short,
    Trailing,
    Bad,
}

impl<'a> Dec<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Dec { b, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], DecErr> {
        let end = self.pos.checked_add(n).ok_or(DecErr::Short)?;
        if end > self.b.len() {
            return Err(DecErr::Short);
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    pub fn u8(&mut self) -> Result<u8, DecErr> {
        Ok(self.take(1)?[0])
    }
    pub fn u32(&mut self) -> Result<u32, DecErr> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn u64(&mut self) -> Result<u64, DecErr> {
        Ok(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn i32(&mut self) -> Result<i32, DecErr> {
        Ok(i32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn i64(&mut self) -> Result<i64, DecErr> {
        Ok(i64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn hash32(&mut self) -> Result<Hash32, DecErr> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    pub fn take32(&mut self) -> Result<[u8; 32], DecErr> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    pub fn u16(&mut self) -> Result<u16, DecErr> {
        Ok(u16::from_be_bytes(self.take(2)?.try_into().unwrap()))
    }
    /// Exactly `n` bytes, with no length prefix.
    pub fn bytes_n(&mut self, n: usize) -> Result<Vec<u8>, DecErr> {
        Ok(self.take(n)?.to_vec())
    }
    pub fn bytes(&mut self) -> Result<Vec<u8>, DecErr> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    pub fn str(&mut self) -> Result<String, DecErr> {
        String::from_utf8(self.bytes()?).map_err(|_| DecErr::Bad)
    }
    pub fn i32s(&mut self) -> Result<Vec<i32>, DecErr> {
        let n = self.u32()? as usize;
        let mut v = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            v.push(self.i32()?);
        }
        Ok(v)
    }
    pub fn end(self) -> Result<(), DecErr> {
        if self.pos == self.b.len() {
            Ok(())
        } else {
            Err(DecErr::Trailing)
        }
    }
}

/// Anything the chain identifies by hash.
pub trait Canonical {
    /// Domain tag used for this type's id.
    const TAG: &'static str;
    fn encode_into(&self, e: &mut Enc);

    fn encode(&self) -> Vec<u8> {
        let mut e = Enc::new();
        self.encode_into(&mut e);
        e.finish()
    }
    /// The value's identifier: a tagged hash of its canonical bytes.
    fn id(&self) -> Hash32 {
        tagged(Self::TAG, &[&self.encode()])
    }
}
