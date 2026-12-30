//! The model's files, read once, and their manifest digest (ADR-1658's
//! digest half, kept by ADR-1820).
//!
//! **EVERY FILE THE LOADER READS IS READ HERE, AND ONLY HERE.** The adapters
//! parse the bytes this module returns and never open a path themselves, so
//! the digest covers exactly what the model was built from: a file the loader
//! read but the digest skipped cannot exist.
//!
//! THE MANIFEST, as the plan defines it (Design, Rank): one line
//! `<sha256 of the file>  <path relative to the model directory>` per file,
//! sorted by path, joined with `\n` (no newline after the last), and the
//! digest is the SHA-256 of that text in lowercase hex. It is the
//! `checkpoint_sha256` the responses carry while no O-R10 (h) override is in
//! effect (`model::checkpoint`), and the D17 `model_checkpoint_hash`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::LoadError;

/// The files the loader reads, relative to the model directory, sorted.
pub const MANIFEST_FILES: [&str; 4] = [
    "1_Pooling/config.json",
    "config.json",
    "model.safetensors",
    "tokenizer.json",
];

/// The files the loader reads WHEN PRESENT, relative to the model directory
/// (E2, O-R10 (g)): the sentence-transformers `prompts` (the query and
/// document prefixes) and `max_seq_length` (the sequence limit). A model card
/// that states neither ships neither, and then has no prefix and the encoder's
/// own limit. A file the loader reads is in the digest, so each is a manifest
/// line exactly when it exists: a prompt added under the old digest is
/// refused like any other change.
pub const OPTIONAL_FILES: [&str; 2] = [
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
];

/// The bytes of every manifest file, by relative path.
pub struct ModelFiles {
    dir: PathBuf,
    bytes: BTreeMap<&'static str, Vec<u8>>,
}

impl ModelFiles {
    /// Read every manifest file under `dir`, refusing a missing directory or
    /// file by its path.
    pub fn read(dir: &Path) -> Result<Self, LoadError> {
        match std::fs::metadata(dir) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => {
                return Err(LoadError::Directory {
                    dir: dir.to_path_buf(),
                    reason: "it is not a directory".to_string(),
                })
            }
            Err(e) => {
                return Err(LoadError::Directory {
                    dir: dir.to_path_buf(),
                    reason: e.to_string(),
                })
            }
        }
        let mut bytes = BTreeMap::new();
        for name in MANIFEST_FILES {
            let path = dir.join(name);
            // ADR-0523-UNWATCHED: the model is an OCI artifact pulled by digest onto a read-only volume before the process starts (ADR-1820); it cannot change under a running pod, and a new model is a new rollout.
            let read = std::fs::read(&path);
            let content = read.map_err(|e| LoadError::File {
                path: path.clone(),
                reason: e.to_string(),
            })?;
            bytes.insert(name, content);
        }
        for name in OPTIONAL_FILES {
            let path = dir.join(name);
            // ADR-0523-UNWATCHED: the model is an OCI artifact pulled by digest onto a read-only volume before the process starts (ADR-1820); it cannot change under a running pod, and a new model is a new rollout.
            match std::fs::read(&path) {
                Ok(content) => {
                    bytes.insert(name, content);
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(LoadError::File {
                        path,
                        reason: e.to_string(),
                    })
                }
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            bytes,
        })
    }

    /// The directory the files were read from.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The bytes of `name`, one of [`MANIFEST_FILES`].
    pub fn get(&self, name: &str) -> &[u8] {
        self.bytes.get(name).map_or(&[], Vec::as_slice)
    }

    /// The bytes of `name`, one of [`OPTIONAL_FILES`], if the model ships it.
    pub fn optional(&self, name: &str) -> Option<&[u8]> {
        self.bytes.get(name).map(Vec::as_slice)
    }

    /// Take the bytes of `name` out, for a parser that wants them owned.
    pub fn take(&mut self, name: &str) -> Vec<u8> {
        self.bytes.remove(name).unwrap_or_default()
    }

    /// The path of `name` under the model directory, for a refusal.
    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// The manifest digest of the files as read.
    pub fn digest(&self) -> String {
        let lines: Vec<String> = self
            .bytes
            .iter()
            .map(|(name, bytes)| format!("{}  {name}", hex(&Sha256::digest(bytes))))
            .collect();
        hex(&Sha256::digest(lines.join("\n").as_bytes()))
    }
}

/// Lowercase hex.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_manifest_files_are_sorted_as_the_digest_sorts_them() {
        let mut sorted = MANIFEST_FILES;
        sorted.sort_unstable();
        assert_eq!(sorted, MANIFEST_FILES);
    }

    #[test]
    fn no_optional_file_is_also_required() {
        for name in OPTIONAL_FILES {
            assert!(!MANIFEST_FILES.contains(&name), "{name}");
        }
    }

    #[test]
    fn hex_is_lowercase_and_two_digits_a_byte() {
        assert_eq!(hex(&[0x00, 0x0f, 0xab]), "000fab");
    }
}
