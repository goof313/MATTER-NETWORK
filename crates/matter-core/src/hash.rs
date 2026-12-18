//! Domain-tagged SHAKE256. Every hash in Matter carries a tag so that a value
//! hashed in one role can never collide with the same bytes in another.

use sha3::digest::{ExtendableOutput, Update, XofReader};
use sha3::Shake256;

pub type Hash32 = [u8; 32];

pub fn shake256(parts: &[&[u8]], out: &mut [u8]) {
    let mut h = Shake256::default();
    for p in parts {
        h.update(p);
    }
    h.finalize_xof().read(out);
}

/// `SHAKE256(tag ‖ 0x00 ‖ parts…)[32]`. The separator keeps a tag that is a
/// prefix of another tag from producing the same stream.
pub fn tagged(tag: &str, parts: &[&[u8]]) -> Hash32 {
    let mut h = Shake256::default();
    h.update(tag.as_bytes());
    h.update(&[0u8]);
    for p in parts {
        h.update(p);
    }
    let mut out = [0u8; 32];
    h.finalize_xof().read(&mut out);
    out
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub fn unhex(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()).collect()
}

pub fn unhex32(s: &str) -> Option<Hash32> {
    let v = unhex(s)?;
    v.try_into().ok()
}
