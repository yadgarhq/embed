//! `examples/parity.rs` compares on the tiny encoder (E2, ADR-1659).
//!
//! **THIS PROVES THE COMPARATOR ONLY.** The reference vectors here are the tiny
//! model's own, so a passing row says the example embeds, compares and exits
//! as it should; it says nothing about the real model. Real-model parity is
//! the manual run against R0's candle vectors.
//!
//! `cargo test` builds every example before it runs the tests, so the binary
//! sits under the profile directory above this test's own, in `examples/`. A
//! missing binary FAILS the case, never skips it.

mod support;

use std::path::{Path, PathBuf};
use std::process::Command;

use yadgar_embed::infer::{Inference, Kind};
use yadgar_embed::model::Family;

use support::{load_dir, test_model_dir, Scratch, BERT};

const TEXTS: [&str; 5] = [
    "how does the borrow checker work",
    "the python global interpreter lock",
    "a memory is stored without a vector",
    "recall fuses lexical and vector scores",
    "embed",
];

/// The built example, `<profile>/examples/parity`: the nearest directory
/// above this test binary that holds it. The test binary sits in
/// `<profile>/deps` under the classic layout and deeper under cargo's build
/// directory, so the walk finds the profile either way.
fn example() -> PathBuf {
    let me = std::env::current_exe().expect("the test binary has a path");
    me.ancestors()
        .map(|dir| dir.join("examples").join("parity"))
        .find(|path| path.is_file())
        .unwrap_or_else(|| {
            panic!(
                "no examples/parity above {}: `cargo test` builds the examples, so the \
                 example failed to build or the target directory moved",
                me.display()
            )
        })
}

/// The reference file: one row per text, with the vector given.
fn reference(rows: &[(&str, Vec<f32>)]) -> Scratch {
    let scratch = Scratch::empty();
    let lines: Vec<String> = rows
        .iter()
        .map(|(text, vector)| serde_json::json!({"text": text, "vector": vector}).to_string())
        .collect();
    scratch.write("reference.jsonl", &(lines.join("\n") + "\n"));
    scratch
}

fn run(reference: &Path) -> (bool, String) {
    let dir = test_model_dir(BERT);
    let output = Command::new(example())
        .env_clear()
        .env("EMBED_PARITY_MODEL_DIR", &dir)
        .env("EMBED_PARITY_MODEL_FAMILY", "bert")
        .env("EMBED_PARITY_REFERENCE", reference)
        .env("EMBED_INFERENCE_BATCH_SIZE", "8")
        .env("EMBED_INFERENCE_THREADS", "2")
        .output()
        .expect("the example starts");
    let text = String::from_utf8_lossy(&output.stdout).to_string()
        + &String::from_utf8_lossy(&output.stderr);
    (output.status.success(), text)
}

#[test]
fn the_example_passes_matching_vectors_and_names_the_row_that_does_not_match() {
    let engine = Inference::new(load_dir(&test_model_dir(BERT), Family::Bert), 8);
    let texts: Vec<String> = TEXTS.iter().map(|t| t.to_string()).collect();
    let vectors = yadgar_embed::infer::Embedder::embed(&engine, Kind::Document, &texts)
        .expect("the tiny encoder embeds");
    let mut rows: Vec<(&str, Vec<f32>)> = TEXTS
        .iter()
        .zip(vectors)
        .map(|(t, e)| (*t, e.values))
        .collect();

    let good = reference(&rows);
    let (ok, output) = run(&good.0.join("reference.jsonl"));
    assert!(ok, "matching vectors pass: {output}");
    assert!(
        output.contains("VmHWM"),
        "the run measures memory: {output}"
    );

    // Row 3, with its first value moved far enough to bring its cosine below
    // 0.9999 and no further: the comparator, not a gross mismatch, is tested.
    rows[3].1[0] += 0.05;
    let bad = reference(&rows);
    let (ok, output) = run(&bad.0.join("reference.jsonl"));
    assert!(!ok, "a changed vector fails: {output}");
    let failures: Vec<&str> = output
        .lines()
        .filter(|l| l.contains("is not above"))
        .collect();
    assert_eq!(failures.len(), 1, "{output}");
    assert!(
        failures[0].starts_with("row 3 ") && failures[0].contains(TEXTS[3]),
        "names that row: {output}"
    );
}
