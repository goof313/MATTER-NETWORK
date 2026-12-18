//! Accounts: ML-DSA-65 keys, deterministic signatures, and `mtr1` addresses.
//!
//! The scheme byte on every key and signature lets a second scheme (SLH-DSA) be
//! added later without a hard fork.

use crate::hash::{tagged, Hash32};
use ml_dsa::{MlDsa65, Signature as MlSig, SigningKey, VerifyingKey};

/// ML-DSA-65 (NIST FIPS 204), the scheme every account uses today.
pub const SCHEME_ML_DSA_65: u8 = 1;
/// Reserved for SLH-DSA (FIPS 205); not yet implemented.
pub const SCHEME_SLH_DSA: u8 = 2;

pub const PUBKEY_LEN: usize = 1952;
pub const SIG_LEN: usize = 3309;

/// Signing context, mixed into every signature so a Matter signature can never
/// be replayed as a signature for another protocol.
const CTX: &[u8] = b"MATTER/v1";

const ADDR_HRP: &str = "matter1";
/// Crockford base32: no i, l, o or u, so addresses can't be misread.
const B32: &[u8; 32] = b"0123456789abcdefghjkmnpqrstvwxyz";

#[derive(Debug, PartialEq, Eq)]
pub enum KeyErr {
    BadScheme,
    BadLength,
    BadSignature,
    BadAddress,
}

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct PublicKey {
    pub scheme: u8,
    pub bytes: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Signature {
    pub scheme: u8,
    pub bytes: Vec<u8>,
}

/// A 32-byte account identifier. The public key stays hidden until the account
/// first spends.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default)]
pub struct Address(pub Hash32);

pub struct SecretKey {
    seed: [u8; 32],
    sk: SigningKey<MlDsa65>,
}

impl SecretKey {
    /// Derive a key from 32 bytes of entropy. The seed is the whole secret:
    /// back it up and nothing else is needed.
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let sk = SigningKey::<MlDsa65>::from_seed(&seed.into());
        SecretKey { seed, sk }
    }

    pub fn seed(&self) -> [u8; 32] {
        self.seed
    }

    pub fn public(&self) -> PublicKey {
        PublicKey { scheme: SCHEME_ML_DSA_65, bytes: self.sk.expanded_key().verifying_key().encode().to_vec() }
    }

    pub fn address(&self) -> Address {
        self.public().address()
    }

    /// Deterministic signature: the same key and message always give the same
    /// bytes, so two nodes building one transaction agree byte for byte.
    pub fn sign(&self, msg: &[u8]) -> Signature {
        let sig = self.sk.expanded_key().sign_deterministic(msg, CTX).expect("ml-dsa signing");
        Signature { scheme: SCHEME_ML_DSA_65, bytes: sig.encode().to_vec() }
    }
}

impl PublicKey {
    pub fn address(&self) -> Address {
        Address(tagged("MATTER/ADDR", &[&[self.scheme], &self.bytes]))
    }

    pub fn verify(&self, msg: &[u8], sig: &Signature) -> Result<(), KeyErr> {
        if self.scheme != SCHEME_ML_DSA_65 || sig.scheme != SCHEME_ML_DSA_65 {
            return Err(KeyErr::BadScheme);
        }
        if self.bytes.len() != PUBKEY_LEN || sig.bytes.len() != SIG_LEN {
            return Err(KeyErr::BadLength);
        }
        let enc_vk = self.bytes.as_slice().try_into().map_err(|_| KeyErr::BadLength)?;
        let vk = VerifyingKey::<MlDsa65>::decode(&enc_vk);
        let enc_sig = sig.bytes.as_slice().try_into().map_err(|_| KeyErr::BadLength)?;
        let s = MlSig::<MlDsa65>::decode(&enc_sig).ok_or(KeyErr::BadSignature)?;
        if vk.verify_with_context(msg, CTX, &s) {
            Ok(())
        } else {
            Err(KeyErr::BadSignature)
        }
    }
}

fn b32_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len() * 8 / 5 + 1);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &b in data {
        acc = (acc << 8) | b as u32;
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(B32[((acc >> bits) & 31) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(B32[((acc << (5 - bits)) & 31) as usize] as char);
    }
    out
}

fn b32_decode(s: &str) -> Option<Vec<u8>> {
    let (mut acc, mut bits) = (0u32, 0u32);
    let mut out = Vec::with_capacity(s.len() * 5 / 8);
    for c in s.chars() {
        let v = B32.iter().position(|&x| x as char == c)? as u32;
        acc = (acc << 5) | v;
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

impl Address {
    /// `matter1` + base32(32-byte id ‖ 4-byte checksum).
    pub fn to_text(&self) -> String {
        let chk = tagged("MATTER/ADDRCHK", &[&self.0]);
        let mut raw = self.0.to_vec();
        raw.extend_from_slice(&chk[..4]);
        format!("{ADDR_HRP}{}", b32_encode(&raw))
    }

    pub fn parse(s: &str) -> Result<Address, KeyErr> {
        let body = s.strip_prefix(ADDR_HRP).ok_or(KeyErr::BadAddress)?;
        let raw = b32_decode(body).ok_or(KeyErr::BadAddress)?;
        if raw.len() < 36 {
            return Err(KeyErr::BadAddress);
        }
        let id: Hash32 = raw[..32].try_into().unwrap();
        let chk = tagged("MATTER/ADDRCHK", &[&id]);
        if raw[32..36] != chk[..4] {
            return Err(KeyErr::BadAddress);
        }
        Ok(Address(id))
    }
}

impl core::fmt::Display for Address {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.to_text())
    }
}
