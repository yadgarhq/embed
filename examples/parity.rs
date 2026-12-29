//! Parity with a reference: the manual check before each model change and
//! each release (ADR-1659, O-R7 (c); recall plan E2).
//!
//! ```text
//! EMBED_PARITY_MODEL_DIR=<the pulled artifact of the model the chart names>
//! EMBED_PARITY_MODEL_FAMILY=<bert|modernbert>
//! EMBED_PARITY_REFERENCE=<file of (text, vector) rows: R0's candle vectors>
//! EMBED_INFERENCE_BATCH_SIZE=8 EMBED_INFERENCE_THREADS=<the chart's>
//! cargo run --release --example parity
//! ```
//!
//! The reference file holds one JSON object per line, `{"text": "...",
//! "vector": [...]}`. Each text is embedded as a DOCUMENT, and each cosine
//! similarity with its reference vector must be ABOVE 0.9999. The example
//! exits 0 when every row passes, and non-zero naming each row that does not.
//!
//! The same run then measures the peak memory the D68 `embed` row takes
//! (P10, #1341): `VmHWM` is reset past load, 64 texts at the model's sequence
//! limit are embedded at the batch size given, and `VmHWM` is printed.
//!
//! **NOT A CRITERION ON THE REAL MODEL IN CI.** `tests/parity_example.rs` runs
//! this binary on the tiny random-weight encoder, which proves the comparator
//! only. Real-model parity is this run, by hand, its output pasted in the PR.

use std::process::ExitCode;

use yadgar_embed::infer::{Embedder, Inference, Kind};
use yadgar_embed::model::{self, ModelFiles, Settings};

/// The cosine every row must pass.
const THRESHOLD: f64 = 0.9999;

/// The texts of the memory measurement: the request limit.
const MEMORY_TEXTS: usize = 64;

fn required(name: &str) -> Result<String, String> {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() => Ok(value),
        _ => Err(format!(
            "{name} is not set; see the header of examples/parity.rs"
        )),
    }
}

/// One reference row.
#[derive(serde::Deserialize)]
struct Row {
    text: String,
    vector: Vec<f32>,
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

/// The engine for the model the environment names, checked against its own
/// manifest digest, and the threads to run it on.
fn engine() -> Result<(Inference, usize), String> {
    let dir = required("EMBED_PARITY_MODEL_DIR")?;
    let family = required("EMBED_PARITY_MODEL_FAMILY")?;
    let batch = required("EMBED_INFERENCE_BATCH_SIZE")?;
    let threads = required("EMBED_INFERENCE_THREADS")?;
    let digest = ModelFiles::read(std::path::Path::new(&dir))
        .map_err(|e| e.to_string())?
        .digest();
    println!("model directory {dir}, manifest digest {digest}");
    let lookup = |key: &str| -> Option<String> {
        Some(match key {
            "EMBED_MODEL_DIR" => dir.clone(),
            "EMBED_MODEL_FAMILY" => family.clone(),
            "EMBED_MODEL_SHA256" => digest.clone(),
            "EMBED_INFERENCE_BATCH_SIZE" => batch.clone(),
            "EMBED_INFERENCE_THREADS" => threads.clone(),
            "EMBED_MODEL_ID" | "EMBED_MODEL_REVISION" => "parity".to_string(),
            "EMBED_INFERENCE_CONCURRENCY" => "1".to_string(),
            _ => return None,
        })
    };
    let settings = Settings::from_lookup(lookup).map_err(|e| e.to_string())?;
    let model = model::load(&settings).map_err(|e| e.to_string())?;
    Ok((Inference::new(model, settings.batch_size), settings.threads))
}

/// Every row's cosine; the failures, each naming its row.
fn compare(engine: &Inference, rows: &[Row]) -> Result<Vec<String>, String> {
    let texts: Vec<String> = rows.iter().map(|r| r.text.clone()).collect();
    let vectors = engine
        .embed(Kind::Document, &texts)
        .map_err(|e| e.to_string())?;
    let mut failures = Vec::new();
    for (i, (row, got)) in rows.iter().zip(&vectors).enumerate() {
        let c = if row.vector.len() == got.values.len() {
            cosine(&row.vector, &got.values)
        } else {
            f64::NAN
        };
        println!("row {i} ({:?}): cosine {c:.9}", row.text);
        if c.is_nan() || c <= THRESHOLD {
            failures.push(format!(
                "row {i} ({:?}): cosine {c:.9} is not above {THRESHOLD}",
                row.text
            ));
        }
    }
    Ok(failures)
}

/// `VmHWM` from `/proc/self/status`, as its line.
fn high_water_mark() -> String {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM"))
                .map(str::to_string)
        })
        .unwrap_or_else(|| "VmHWM unavailable".to_string())
}

/// The peak memory of 64 texts at the sequence limit, past load.
fn measure(engine: &Inference) -> Result<(), String> {
    println!("after load: {}", high_water_mark());
    if let Err(e) = std::fs::write("/proc/self/clear_refs", "5") {
        println!("VmHWM could not be reset ({e}); the peak below includes load");
    }
    let long = vec!["word"; engine.max_tokens() * 2].join(" ");
    let texts = vec![long; MEMORY_TEXTS];
    let started = std::time::Instant::now();
    engine
        .embed(Kind::Document, &texts)
        .map_err(|e| e.to_string())?;
    println!(
        "{MEMORY_TEXTS} texts at the sequence limit ({} tokens) in {:?}: {}",
        engine.max_tokens(),
        started.elapsed(),
        high_water_mark()
    );
    Ok(())
}

fn run() -> Result<Vec<String>, String> {
    let (engine, threads) = engine()?;
    let reference = required("EMBED_PARITY_REFERENCE")?;
    let text = std::fs::read_to_string(&reference).map_err(|e| format!("{reference}: {e}"))?;
    let rows: Vec<Row> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| serde_json::from_str(l).map_err(|e| format!("{reference} row {i}: {e}")))
        .collect::<Result<_, _>>()?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    pool.install(|| {
        let failures = compare(&engine, &rows)?;
        measure(&engine)?;
        Ok(failures)
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(failures) if failures.is_empty() => {
            println!("every row is above {THRESHOLD}");
            ExitCode::SUCCESS
        }
        Ok(failures) => {
            for failure in failures {
                eprintln!("{failure}");
            }
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}
