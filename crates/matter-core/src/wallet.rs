//! Wallets: a recovery phrase, and the key it unlocks.
//!
//! The whole of a Matter wallet is 32 bytes of entropy. Written down, those 32
//! bytes are 24 words from the standard English list, with a checksum so a
//! mistyped word is caught rather than silently producing somebody else's empty
//! account. Nothing here is consensus: the chain only ever sees the public key
//! and the address.

use bip39::{Language, Mnemonic};

use crate::hash::tagged;
use crate::keys::SecretKey;

/// Words in a Matter recovery phrase. 24 words carries 256 bits of entropy;
/// twelve would carry 128, which is enough today but not worth the saving on
/// something written once and kept for years.
pub const PHRASE_WORDS: usize = 24;
const ENTROPY_BYTES: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WalletErr {
    /// Not 24 words.
    WrongLength(usize),
    /// A word is not in the list — usually a typo, and the message says which.
    UnknownWord(String),
    /// Every word is real but the phrase as a whole does not check out, so at
    /// least one is in the wrong place or from a different phrase.
    BadChecksum,
    NoRandomness,
}

impl std::fmt::Display for WalletErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WalletErr::WrongLength(n) => write!(f, "a recovery phrase is {PHRASE_WORDS} words; this one has {n}"),
            WalletErr::UnknownWord(w) => write!(f, "\"{w}\" is not one of the recovery words — check the spelling"),
            WalletErr::BadChecksum => {
                write!(f, "those are all real words, but not in that order — check for a swapped or wrong word")
            }
            WalletErr::NoRandomness => write!(f, "no source of randomness on this machine"),
        }
    }
}

/// A wallet: the entropy, the phrase that writes it down, and the signing key.
///
/// Deliberately not `Debug`-printable in full: a wallet that can be logged by
/// accident is a wallet that will be.
pub struct Wallet {
    entropy: [u8; ENTROPY_BYTES],
    mnemonic: Mnemonic,
}

impl std::fmt::Debug for Wallet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Wallet({})", self.address())
    }
}

impl Wallet {
    /// A new wallet from system randomness.
    ///
    /// Through `getrandom`, which asks each platform for its own: `getrandom`
    /// on Linux, `getentropy` on macOS, `BCryptGenRandom` on Windows. Reading
    /// /dev/urandom by hand works on two of those three and fails on the one
    /// most people use.
    pub fn create() -> Result<Wallet, WalletErr> {
        let mut entropy = [0u8; ENTROPY_BYTES];
        getrandom::fill(&mut entropy).map_err(|_| WalletErr::NoRandomness)?;
        Ok(Wallet::from_entropy(entropy))
    }

    pub fn from_entropy(entropy: [u8; ENTROPY_BYTES]) -> Wallet {
        let mnemonic = Mnemonic::from_entropy_in(Language::English, &entropy).expect("32 bytes is a valid length");
        Wallet { entropy, mnemonic }
    }

    /// Rebuild a wallet from a written-down phrase. Case and extra spaces do not
    /// matter; word order does.
    pub fn from_phrase(text: &str) -> Result<Wallet, WalletErr> {
        let words: Vec<String> = text.split_whitespace().map(|w| w.trim().to_lowercase()).collect();
        if words.len() != PHRASE_WORDS {
            return Err(WalletErr::WrongLength(words.len()));
        }
        // Report the offending word rather than a bare parse failure: "bad
        // mnemonic" tells somebody holding a piece of paper nothing useful.
        let list = Language::English.word_list();
        if let Some(bad) = words.iter().find(|w| !list.contains(&w.as_str())) {
            return Err(WalletErr::UnknownWord(bad.clone()));
        }
        let joined = words.join(" ");
        let mnemonic = Mnemonic::parse_in(Language::English, &joined).map_err(|_| WalletErr::BadChecksum)?;
        let (bytes, len) = mnemonic.to_entropy_array();
        if len != ENTROPY_BYTES {
            return Err(WalletErr::WrongLength(words.len()));
        }
        let mut entropy = [0u8; ENTROPY_BYTES];
        entropy.copy_from_slice(&bytes[..ENTROPY_BYTES]);
        Ok(Wallet { entropy, mnemonic })
    }

    /// The words to write down. This is the only thing worth backing up.
    pub fn phrase(&self) -> String {
        self.mnemonic.words().collect::<Vec<_>>().join(" ")
    }

    pub fn words(&self) -> Vec<String> {
        self.mnemonic.words().map(|w| w.to_string()).collect()
    }

    pub fn entropy(&self) -> [u8; ENTROPY_BYTES] {
        self.entropy
    }

    /// The signing key. Domain-separated from the entropy so the same words
    /// could later derive other keys without any of them revealing another.
    pub fn secret_key(&self) -> SecretKey {
        SecretKey::from_seed(tagged("MATTER/WALLET/v1", &[&self.entropy]))
    }

    pub fn address(&self) -> crate::keys::Address {
        self.secret_key().address()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_phrase_round_trips_to_the_same_key() {
        let w = Wallet::from_entropy([7u8; 32]);
        assert_eq!(w.words().len(), PHRASE_WORDS);
        let back = Wallet::from_phrase(&w.phrase()).expect("reads back");
        assert_eq!(back.entropy(), w.entropy());
        assert_eq!(back.address(), w.address(), "the same words give the same account");
    }

    #[test]
    fn untidy_writing_is_forgiven_but_wrong_words_are_not() {
        let w = Wallet::from_entropy([3u8; 32]);
        let messy = format!("  {}  ", w.phrase().to_uppercase().replace(' ', "   "));
        assert_eq!(Wallet::from_phrase(&messy).unwrap().address(), w.address(), "case and spacing do not matter");

        let mut words = w.words();
        words[5] = "notaword".into();
        match Wallet::from_phrase(&words.join(" ")) {
            Err(WalletErr::UnknownWord(bad)) => assert_eq!(bad, "notaword", "and it says which word"),
            other => panic!("expected the bad word to be named, got {other:?}"),
        }
    }

    #[test]
    fn a_swapped_word_is_caught_by_the_checksum() {
        // Every word is real, but the phrase is not the one that was written
        // down. Without a checksum this would silently open an empty account.
        let w = Wallet::from_entropy([11u8; 32]);
        let mut words = w.words();
        words.swap(0, 1);
        if words == w.words() {
            return; // the first two words happened to be identical
        }
        assert_eq!(Wallet::from_phrase(&words.join(" ")).unwrap_err(), WalletErr::BadChecksum);
    }

    #[test]
    fn a_short_phrase_says_so_plainly() {
        let e = Wallet::from_phrase("abandon abandon abandon").unwrap_err();
        assert_eq!(e, WalletErr::WrongLength(3));
        assert!(e.to_string().contains("24 words"), "the message tells the reader what is expected: {e}");
    }
}
