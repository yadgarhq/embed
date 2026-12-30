//! The D17 compute cache (E3, ADR-1661): one vector per (model, kind, text),
//! in the shared Valkey, through the D19 library.
//!
//! **THE LIBRARY OWNS EVERYTHING VALKEY.** `yadgar-cache` holds the hop (TLS,
//! the client leaf, the password), the key construction, the TTL on every
//! write, the per-call bound, the fault rule and the warning cadence. This
//! file names only what is `embed`'s: the namespace, the key parts and the
//! payload. No Valkey client code lives in this crate (E3).
//!
//! **THE KEY IS CONTENT-ADDRESSED.** Its parts are the model's checkpoint
//! SHA-256 (the manifest digest `EMBED_MODEL_SHA256` names), the kind as a
//! fixed ASCII word (`query` or `document`: the kind picks the model's
//! prefix, so the two give different vectors), and the text, hashed by the
//! library to `yc1:embed:vector:<64 hex>`. A new model is a new digest, so it
//! never reads an entry an old model wrote (ADR-1661: "a model change never
//! serves a stale entry"), and no text reaches Valkey in clear.
//!
//! **A CHART-VALUE OVERRIDE IS ONE MORE PART** (O-R10 (h)). A prefix or
//! sequence-limit override changes the vectors and not the digest, so while
//! one is in effect its canonical form (`ModelInfo::overrides`) follows the
//! digest. With none, the key is the three parts above, unchanged: a pod
//! with no override shares its entries with every other such pod, and a roll
//! that adds or changes an override never reads the old pods' entries.
//!
//! **A FAULT COMPUTES.** Every lookup that is not a hit, a fault included, is
//! a miss to the caller, and a write that fails is dropped (ADR-1661: "A cache
//! failure degrades to computing the result. It never fails the request.").
//!
//! **THE PAYLOAD IS THE VECTOR'S BITS.** The dimension as a big-endian `u32`,
//! then each `f32` the model gave, big-endian, then one byte for
//! `truncated`. A hit is bit-identical to the vector it replaces, so the same
//! request gives the same answer whether it was served from the cache or
//! computed. A stored value of any other shape, or of another dimension than
//! the loaded model's, is a miss, and the computed vector overwrites it.

use std::path::Path;
use std::time::Instant;

use yadgar_cache::{
    Bound, Cache, CacheSettings, ConfigError, Key, KeyBuilder, Kind as KeyKind, Lookup, Namespace,
    ValkeyConfig, WriteTicket,
};

use crate::infer::{Embedded, Kind};

/// The namespace of every key and metric (`yadgar_embed_cache_*`).
pub const NAMESPACE: &str = "embed";
/// The kind of every key: one vector.
pub const KIND: &str = "vector";
/// The prefix of the four `EMBED_CACHE_*` variables.
pub const PREFIX: &str = "EMBED";

/// The payload's bytes around the values: the dimension and `truncated`.
const FRAME_LEN: usize = 5;

fn names() -> (Namespace, KeyKind) {
    // Both are literals the library's charset admits; the unit tests below
    // build them, so a bad literal fails a test before it could fail a boot.
    let ns = Namespace::new(NAMESPACE).unwrap_or_else(|e| panic!("{NAMESPACE}: {e}"));
    let kind = KeyKind::new(KIND).unwrap_or_else(|e| panic!("{KIND}: {e}"));
    (ns, kind)
}

/// The kind as the key part: a fixed ASCII word, never the proto's number.
pub fn kind_part(kind: Kind) -> &'static [u8] {
    match kind {
        Kind::Query => b"query",
        Kind::Document => b"document",
    }
}

/// `embed`'s vector cache.
#[derive(Debug)]
pub struct VectorCache {
    cache: Cache,
    ns: Namespace,
    kind: KeyKind,
    /// The hop as configured; `None` when the cache is disabled, which has
    /// no hop and read no file.
    valkey: Option<ValkeyConfig>,
    /// The largest payload the library writes; `None` when disabled.
    max_entry_bytes: Option<usize>,
}

impl VectorCache {
    /// From the process environment: `EMBED_CACHE_*`, and the Valkey hop's
    /// variables when the cache is enabled. Needs a Tokio runtime.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(&|name| std::env::var(name).ok())
    }

    /// [`VectorCache::from_env`] over any lookup. All four `EMBED_CACHE_*`
    /// variables are required, the cache disabled or not (ADR-0569). A
    /// disabled cache reads no Valkey variable and never dials. A
    /// configuration mistake refuses the boot, naming the variable.
    pub fn from_lookup(lookup: &impl Fn(&str) -> Option<String>) -> Result<Self, ConfigError> {
        let settings = CacheSettings::from_lookup(PREFIX, lookup)?;
        if !settings.enabled() {
            return Ok(Self::disabled());
        }
        let valkey = ValkeyConfig::from_lookup(lookup)?;
        let (ns, kind) = names();
        let max_entry_bytes = Some(settings.max_entry_bytes());
        Ok(Self {
            cache: Cache::new(ns.clone(), settings, valkey.clone()),
            ns,
            kind,
            valkey: Some(valkey),
            max_entry_bytes,
        })
    }

    /// A cache that serves nothing and stores nothing: every text computes.
    pub fn disabled() -> Self {
        let (ns, kind) = names();
        Self {
            cache: Cache::disabled(ns.clone()),
            ns,
            kind,
            valkey: None,
            max_entry_bytes: None,
        }
    }

    /// Whether the cache is enabled.
    pub fn enabled(&self) -> bool {
        self.valkey.is_some()
    }

    /// Whether one vector of `dimension` values fits the entry cap. The
    /// library drops a payload over `EMBED_CACHE_MAX_ENTRY_BYTES` and counts
    /// it `too_large`, so an enabled cache too small for the loaded model
    /// would drop every write without a word: boot refuses it instead,
    /// naming the variable. A disabled cache checks nothing.
    pub fn check_dimension(&self, dimension: usize) -> Result<(), String> {
        let Some(cap) = self.max_entry_bytes else {
            return Ok(());
        };
        let needed = payload_len(dimension);
        if needed <= cap {
            return Ok(());
        }
        Err(format!(
            "EMBED_CACHE_MAX_ENTRY_BYTES: is {cap}, and one vector of the loaded model \
             ({dimension} dimensions) is {needed} bytes, so every write would be dropped. \
             Raise cache.maxEntryBytes to at least {needed}, or disable the cache."
        ))
    }

    /// The key of one text: the checkpoint digest, the O-R10 (h) overrides
    /// when any is in effect (`ModelInfo::overrides`), the kind, the text.
    pub fn key(&self, digest: &str, overrides: Option<&str>, kind: Kind, text: &str) -> Key {
        let mut key = KeyBuilder::new(&self.ns, &self.kind).part(digest.as_bytes());
        if let Some(overrides) = overrides {
            key = key.part(overrides.as_bytes());
        }
        key.part(kind_part(kind)).part(text.as_bytes()).finish()
    }

    /// One read for all `keys`, bounded by the configured timeout and, when
    /// the caller sent one, by `deadline`, whichever comes first. `None` is
    /// anything but a hit: a miss, a fault, a disabled cache, or a stored
    /// value that is not a payload of `dimension` this file wrote.
    pub async fn lookup(
        &self,
        keys: &[Key],
        dimension: usize,
        deadline: Option<Instant>,
    ) -> Vec<Option<Embedded>> {
        let bound = deadline.map_or(Bound::Timeout, Bound::Until);
        self.cache
            .get_many(keys, bound)
            .await
            .into_iter()
            .map(|lookup| match lookup {
                Lookup::Hit(bytes) => decode(&bytes, dimension),
                _ => None,
            })
            .collect()
    }

    /// Stores computed vectors, on a spawned task. The caller does not wait:
    /// dropping the ticket leaves the write running, and a failed write is
    /// counted and dropped by the library.
    pub fn store(&self, entries: Vec<(Key, &Embedded)>) -> WriteTicket {
        self.cache.put_many(
            entries
                .into_iter()
                .map(|(key, embedded)| (key, encode(embedded)))
                .collect(),
        )
    }

    /// Resolves while the cache holds a connection. For tests and logs; gate
    /// nothing on it. Never resolves for a disabled cache.
    pub async fn ready(&self) {
        self.cache.ready().await;
    }

    /// Every file the library read at boot for the hop: the CA, the client
    /// certificate, the client key, the password. Empty when disabled.
    pub fn watched_files(&self) -> Vec<&Path> {
        self.valkey
            .as_ref()
            .map(ValkeyConfig::watched_files)
            .unwrap_or_default()
    }

    /// The client leaf `embed` presents to Valkey, when the hop is over TLS
    /// with one. `rotate::watch_set` reports it as the certificate presented.
    pub fn client_certificate(&self) -> Option<&Path> {
        self.valkey
            .as_ref()
            .and_then(ValkeyConfig::tls)
            .and_then(|tls| tls.client_certificate())
    }
}

/// The length of the payload of one vector of `dimension` values.
pub fn payload_len(dimension: usize) -> usize {
    FRAME_LEN + 4 * dimension
}

/// The payload of one vector.
pub fn encode(embedded: &Embedded) -> Vec<u8> {
    let dimension = u32::try_from(embedded.values.len()).unwrap_or(u32::MAX);
    let mut bytes = Vec::with_capacity(payload_len(embedded.values.len()));
    bytes.extend_from_slice(&dimension.to_be_bytes());
    for value in &embedded.values {
        bytes.extend_from_slice(&value.to_be_bytes());
    }
    bytes.push(u8::from(embedded.truncated));
    bytes
}

/// A payload back to a vector of `dimension` values; `None` for anything
/// [`encode`] cannot have written for that dimension, which the caller then
/// computes and overwrites.
pub fn decode(bytes: &[u8], dimension: usize) -> Option<Embedded> {
    let (head, rest) = bytes.split_first_chunk::<4>()?;
    if usize::try_from(u32::from_be_bytes(*head)).ok()? != dimension {
        return None;
    }
    let (flag, values) = rest.split_last()?;
    if values.len() != dimension.checked_mul(4)? {
        return None;
    }
    let truncated = match flag {
        0 => false,
        1 => true,
        _ => return None,
    };
    let values = values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_be_bytes(*c))
        .collect();
    Some(Embedded { values, truncated })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        }
    }

    const DISABLED: [(&str, &str); 4] = [
        ("EMBED_CACHE_ENABLED", "0"),
        ("EMBED_CACHE_TTL_SECONDS", "3600"),
        ("EMBED_CACHE_MAX_ENTRY_BYTES", "4096"),
        ("EMBED_CACHE_TIMEOUT_MS", "25"),
    ];

    fn vector(values: &[f32], truncated: bool) -> Embedded {
        Embedded {
            values: values.to_vec(),
            truncated,
        }
    }

    #[test]
    fn a_payload_round_trips_bit_for_bit() {
        for embedded in [
            vector(&[-0.25, 0.5, 0.0, -0.0], false),
            vector(&[f32::from_bits(0x3f80_0001), f32::MIN_POSITIVE], true),
        ] {
            let back = decode(&encode(&embedded), embedded.values.len()).expect("decodes");
            let bits = |e: &Embedded| e.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&back), bits(&embedded));
            assert_eq!(back.truncated, embedded.truncated);
        }
    }

    /// The format is pinned: `tests/cache.rs` seeds entries with it from
    /// outside the crate, so a change here is a change there.
    #[test]
    fn the_payload_is_the_dimension_the_big_endian_values_then_the_truncated_byte() {
        let bytes = encode(&vector(&[1.0, -2.0], true));
        assert_eq!(
            bytes,
            [0, 0, 0, 2, 0x3f, 0x80, 0, 0, 0xc0, 0x00, 0, 0, 0x01]
        );
    }

    #[test]
    fn a_value_this_file_did_not_write_for_the_dimension_is_not_a_hit() {
        let good = encode(&vector(&[1.0, -2.0], false));
        assert!(decode(&good, 2).is_some(), "the control decodes");
        assert!(decode(&good, 3).is_none(), "another dimension");
        assert!(decode(&[], 2).is_none());
        assert!(decode(&good[..good.len() - 1], 2).is_none(), "no flag byte");
        assert!(decode(&good[..good.len() - 2], 2).is_none(), "short");
        let mut long = good.clone();
        long.insert(4, 0);
        assert!(decode(&long, 2).is_none(), "a stray byte");
        let mut flag = good.clone();
        *flag.last_mut().expect("flag") = 2;
        assert!(decode(&flag, 2).is_none(), "a flag that is not 0 or 1");
        let mut header = good;
        header[3] = 3;
        assert!(decode(&header, 2).is_none(), "a header that lies");
    }

    #[test]
    fn each_part_of_the_key_changes_it() {
        let cache = VectorCache::disabled();
        let base = cache.key("aa", None, Kind::Query, "t");
        assert_eq!(base, cache.key("aa", None, Kind::Query, "t"));
        assert_ne!(base, cache.key("bb", None, Kind::Query, "t"), "the digest");
        assert_ne!(base, cache.key("aa", None, Kind::Document, "t"), "the kind");
        assert_ne!(base, cache.key("aa", None, Kind::Query, "T"), "the text");
        assert!(base.as_str().starts_with("yc1:embed:vector:"), "{base}");
        let overridden = cache.key("aa", Some("o"), Kind::Query, "t");
        assert_ne!(base, overridden, "an override");
        assert_ne!(
            overridden,
            cache.key("aa", Some("p"), Kind::Query, "t"),
            "another override"
        );
    }

    /// O-R10 (h): AN OVERRIDE IS ONE MORE PART, AFTER THE DIGEST, and only
    /// when one is in effect; with none the key is the plan's three parts.
    #[test]
    fn an_override_in_effect_is_a_key_part_after_the_digest() {
        let (ns, kind) = names();
        let expected = KeyBuilder::new(&ns, &kind)
            .part(b"aa")
            .part(b"o")
            .part(b"query")
            .part(b"t")
            .finish();
        assert_eq!(
            VectorCache::disabled().key("aa", Some("o"), Kind::Query, "t"),
            expected
        );
    }

    /// The key is the plan's, built here from the library alone: the parts in
    /// order, the kind as its ASCII word.
    #[test]
    fn the_key_is_the_digest_the_kind_word_and_the_text() {
        let (ns, kind) = names();
        for (k, word) in [(Kind::Query, "query"), (Kind::Document, "document")] {
            let expected = KeyBuilder::new(&ns, &kind)
                .part(b"aa")
                .part(word.as_bytes())
                .part(b"t")
                .finish();
            assert_eq!(
                VectorCache::disabled().key("aa", None, k, "t"),
                expected,
                "{word}"
            );
        }
    }

    #[tokio::test]
    async fn a_disabled_cache_needs_all_four_variables_and_no_hop() {
        let cache = VectorCache::from_lookup(&vars(&DISABLED)).expect("disabled parses");
        assert!(!cache.enabled());
        assert!(cache.watched_files().is_empty());
        assert!(cache.client_certificate().is_none());
        for missing in DISABLED.map(|(k, _)| k) {
            let rest: Vec<(&str, &str)> = DISABLED
                .into_iter()
                .filter(|(k, _)| *k != missing)
                .collect();
            let err = VectorCache::from_lookup(&vars(&rest)).expect_err(missing);
            assert_eq!(err.variable(), missing);
        }
    }

    /// AN ENTRY THE CAP WOULD DROP REFUSES THE BOOT. A vector of `dimension`
    /// values is `4 * dimension + 5` bytes; an enabled cache whose
    /// `maxEntryBytes` is below that would drop every write. A disabled cache
    /// checks nothing.
    #[tokio::test]
    async fn an_enabled_cache_refuses_a_dimension_its_entry_cap_cannot_hold() {
        assert_eq!(payload_len(32), encode(&vector(&[0.0; 32], false)).len());
        let mut enabled = DISABLED.to_vec();
        enabled[0] = ("EMBED_CACHE_ENABLED", "1");
        enabled.extend([
            ("YADGAR_VALKEY_ADDR", "127.0.0.1:1"),
            ("VALKEY_TLS_ENABLED", "0"),
        ]);
        for (cap, ok) in [("133", true), ("132", false)] {
            enabled[2] = ("EMBED_CACHE_MAX_ENTRY_BYTES", cap);
            let cache = VectorCache::from_lookup(&vars(&enabled)).expect("enabled parses");
            let checked = cache.check_dimension(32);
            assert_eq!(checked.is_ok(), ok, "cap {cap}: {checked:?}");
            if let Err(why) = checked {
                assert!(why.starts_with("EMBED_CACHE_MAX_ENTRY_BYTES: "), "{why}");
            }
        }
        assert!(VectorCache::disabled().check_dimension(100_000).is_ok());
    }

    #[tokio::test]
    async fn an_enabled_cache_refuses_a_missing_hop_by_name() {
        let mut enabled = DISABLED;
        enabled[0] = ("EMBED_CACHE_ENABLED", "1");
        let err = VectorCache::from_lookup(&vars(&enabled)).expect_err("no hop configured");
        assert_eq!(err.variable(), "YADGAR_VALKEY_ADDR");
    }
}
