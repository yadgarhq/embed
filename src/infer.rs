//! Inference: texts in, L2-normalised vectors out, in request order (E2).
//!
//! **SUB-BATCHES OF AT MOST `EMBED_INFERENCE_BATCH_SIZE` TEXTS (#1341)**, run
//! one after the other, each padded to its OWN longest text. The peak memory
//! then follows the sub-batch size, not the request's text count (up to 64).
//!
//! Each text gets its kind's prefix (the model's own prompts, O-R10 (g)), is
//! tokenized and truncated at the model's sequence limit, and is marked when
//! the limit cut it. The encoder's token vectors are pooled as the model's
//! pooling module states, then L2-normalised, so cosine similarity is a dot
//! product.
//!
//! Everything here BLOCKS: it runs on the pool's threads (`pool.rs`), never on
//! a tokio worker.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use candle_core::{DType, Device, IndexOp, Tensor};

use crate::model::{Encoder, Model, ModelInfo, Pooling};

/// What a text is: the kind picks the prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Query,
    Document,
}

/// One text's vector, and whether the sequence limit cut the text.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedded {
    pub values: Vec<f32>,
    pub truncated: bool,
}

/// Why inference failed. The tiny and real models never produce one on valid
/// input; a tensor error here is a defect, answered INTERNAL.
#[derive(Debug, thiserror::Error)]
#[error("inference failed: {0}")]
pub struct InferError(pub String);

/// What the service embeds with. [`Inference`] is the one implementation
/// `main` builds; the trait is the seam a test uses to hold a permit for a
/// measured time.
pub trait Embedder: Send + Sync + 'static {
    /// The model the vectors come from, as boot loaded it.
    fn info(&self) -> &ModelInfo;
    /// One vector per text, in order. Blocks.
    fn embed(&self, kind: Kind, texts: &[String]) -> Result<Vec<Embedded>, InferError>;
}

/// The loaded model and the sub-batch size, with a count of the forward
/// passes run and the largest one, which `tests/embed.rs` reads.
#[derive(Debug)]
pub struct Inference {
    model: Model,
    batch_size: usize,
    passes: AtomicU64,
    largest: AtomicUsize,
}

impl Inference {
    pub fn new(model: Model, batch_size: usize) -> Self {
        Self {
            model,
            batch_size,
            passes: AtomicU64::new(0),
            largest: AtomicUsize::new(0),
        }
    }

    /// The forward passes run so far.
    pub fn passes(&self) -> u64 {
        self.passes.load(Ordering::SeqCst)
    }

    /// The most texts any one forward pass has held.
    pub fn largest_pass(&self) -> usize {
        self.largest.load(Ordering::SeqCst)
    }

    /// The model's sequence limit in tokens.
    pub fn max_tokens(&self) -> usize {
        self.model.max_tokens()
    }
}

impl Embedder for Inference {
    fn info(&self) -> &ModelInfo {
        self.model.info()
    }

    fn embed(&self, kind: Kind, texts: &[String]) -> Result<Vec<Embedded>, InferError> {
        let prompts = self.model.prompts();
        let prefix = match kind {
            Kind::Query => &prompts.query,
            Kind::Document => &prompts.document,
        };
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.batch_size) {
            out.extend(self.pass(prefix, batch)?);
        }
        Ok(out)
    }
}

/// A tensor or tokenizer error, as an [`InferError`].
fn fail(e: impl std::fmt::Display) -> InferError {
    InferError(e.to_string())
}

impl Inference {
    /// One forward pass over `batch`, padded to its own longest text.
    fn pass(&self, prefix: &str, batch: &[String]) -> Result<Vec<Embedded>, InferError> {
        self.passes.fetch_add(1, Ordering::SeqCst);
        self.largest.fetch_max(batch.len(), Ordering::SeqCst);

        let mut ids = Vec::with_capacity(batch.len());
        let mut truncated = Vec::with_capacity(batch.len());
        for text in batch {
            let encoding = self
                .model
                .tokenizer()
                .encode(format!("{prefix}{text}"), true)
                .map_err(fail)?;
            truncated.push(!encoding.get_overflowing().is_empty());
            ids.push(encoding.get_ids().to_vec());
        }
        let width = ids.iter().map(Vec::len).max().unwrap_or(0);
        let rows = ids.len();
        let mut flat_ids = Vec::with_capacity(rows * width);
        let mut flat_mask = Vec::with_capacity(rows * width);
        for row in &ids {
            flat_ids.extend(row.iter().copied());
            flat_ids.extend(std::iter::repeat_n(self.model.pad_id(), width - row.len()));
            flat_mask.extend(std::iter::repeat_n(1u32, row.len()));
            flat_mask.extend(std::iter::repeat_n(0u32, width - row.len()));
        }
        let device = Device::Cpu;
        let input = Tensor::from_vec(flat_ids, (rows, width), &device).map_err(fail)?;
        let mask = Tensor::from_vec(flat_mask, (rows, width), &device).map_err(fail)?;

        let hidden = match self.model.encoder() {
            Encoder::Bert(bert) => {
                let types = input.zeros_like().map_err(fail)?;
                bert.forward(&input, &types, Some(&mask)).map_err(fail)?
            }
            Encoder::ModernBert(modern) => modern.forward(&input, &mask).map_err(fail)?,
        };
        let pooled = pool(&hidden, &mask, self.model.pooling()).map_err(fail)?;
        let pooled: Vec<Vec<f32>> = pooled.to_vec2().map_err(fail)?;
        Ok(pooled
            .into_iter()
            .zip(truncated)
            .map(|(values, truncated)| Embedded {
                values: normalised(values),
                truncated,
            })
            .collect())
    }
}

/// One vector per text from the token vectors `hidden` (`[texts, tokens,
/// width]`): the mean over the tokens the mask keeps, or the first token's.
fn pool(hidden: &Tensor, mask: &Tensor, pooling: Pooling) -> candle_core::Result<Tensor> {
    let hidden = hidden.to_dtype(DType::F32)?;
    match pooling {
        Pooling::Cls => hidden.i((.., 0))?.contiguous(),
        Pooling::Mean => {
            let mask = mask.to_dtype(DType::F32)?.unsqueeze(2)?;
            let summed = hidden.broadcast_mul(&mask)?.sum(1)?;
            let counts = mask.sum(1)?;
            summed.broadcast_div(&counts)
        }
    }
}

/// `values` scaled to unit L2 norm, the norm summed in f64. A zero vector
/// stays zero rather than becoming NaN.
fn normalised(values: Vec<f32>) -> Vec<f32> {
    let norm = values
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 {
        return values;
    }
    values
        .into_iter()
        .map(|v| (f64::from(v) / norm) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::normalised;

    #[test]
    fn a_vector_is_scaled_to_unit_length() {
        let v = normalised(vec![3.0, 4.0]);
        assert_eq!(v, vec![0.6, 0.8]);
    }

    #[test]
    fn a_zero_vector_stays_zero() {
        assert_eq!(normalised(vec![0.0, 0.0]), vec![0.0, 0.0]);
    }
}
