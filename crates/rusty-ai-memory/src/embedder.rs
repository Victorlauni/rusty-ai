use crate::error::MemoryError;

pub const DEFAULT_HASH_DIM: usize = 256;

/// Strictly CPU-only embedding interface (0 GB VRAM).
///
/// The trait is intentionally simple so an optional local CPU ONNX backend
/// (e.g., `nomic-embed-text-v1.5`) can be plugged in behind a Cargo feature
/// without affecting offline `rustc 1.84.1` default builds.
pub trait Embedder: Send + Sync {
    fn name(&self) -> &str;
    fn dim(&self) -> usize;
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MemoryError>;

    fn embed_one(&self, text: &str) -> Result<Vec<f32>, MemoryError> {
        let mut batch = self.embed_batch(&[text.to_owned()])?;
        batch
            .pop()
            .ok_or_else(|| MemoryError::InvalidArgument("embed_batch returned empty result".to_owned()))
    }
}

/// Fast, pure-Rust, zero-download deterministic semantic-hash / n-gram embedder.
/// Combines lowercase word unigrams, word bigrams, and character 3-grams into
/// L2-normalized unit vectors on CPU.
#[derive(Debug, Clone)]
pub struct HashEmbedder {
    dim: usize,
}

impl Default for HashEmbedder {
    fn default() -> Self {
        Self::new(DEFAULT_HASH_DIM)
    }
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        assert!(dim > 0, "embedding dimension must be > 0");
        Self { dim }
    }

    fn embed_text(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dim];
        let tokens = tokenize_ascii_and_unicode(text);
        if tokens.is_empty() {
            return vec;
        }

        for tok in &tokens {
            add_feature(&mut vec, "u:", tok, 1.0);
            let chars: Vec<char> = tok.chars().collect();
            if chars.len() >= 4 {
                for window in chars.windows(3) {
                    let gram: String = window.iter().collect();
                    add_feature(&mut vec, "c3:", &gram, 0.35);
                }
            }
        }

        for pair in tokens.windows(2) {
            let bigram = format!("{}_{}", pair[0], pair[1]);
            add_feature(&mut vec, "b:", &bigram, 0.75);
        }

        l2_normalize(&mut vec);
        vec
    }
}

impl Embedder for HashEmbedder {
    fn name(&self) -> &str {
        "hash-ngram-v1"
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MemoryError> {
        Ok(texts.iter().map(|t| self.embed_text(t)).collect())
    }
}

fn tokenize_ascii_and_unicode(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn fnv1a_splitmix64(prefix: &str, token: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in prefix.bytes().chain(token.bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    // splitmix64 finalizer for uniform bucket + sign distribution.
    h = h.wrapping_add(0x9e3779b97f4a7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d049bb133111eb);
    h ^ (h >> 31)
}

fn add_feature(vec: &mut [f32], prefix: &str, feature: &str, weight: f32) {
    let h = fnv1a_splitmix64(prefix, feature);
    let idx = (h as usize) % vec.len();
    let sign = if ((h >> 63) & 1) == 0 { 1.0 } else { -1.0 };
    vec[idx] += sign * weight;
}

fn l2_normalize(vec: &mut [f32]) {
    let norm_sq: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let norm = norm_sq.sqrt();
    if norm > 0.0 {
        let inv = (1.0 / norm) as f32;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

pub fn encode_f32_le(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_embedder_is_deterministic_normalized_and_semantically_sensitive() {
        let emb = HashEmbedder::default();
        assert_eq!(emb.name(), "hash-ngram-v1");
        assert_eq!(emb.dim(), DEFAULT_HASH_DIM);

        let v1 = emb.embed_one("RTX 4070 Ti VRAM budget").unwrap();
        let v2 = emb.embed_one("RTX 4070 Ti VRAM budget").unwrap();
        let related = emb.embed_one("GPU VRAM memory budgeting").unwrap();
        let unrelated = emb.embed_one("blueberry pancake syrup recipe").unwrap();

        assert_eq!(v1, v2);
        let norm: f64 = v1.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");

        let sim_rel = cosine_similarity(&v1, &related);
        let sim_unrel = cosine_similarity(&v1, &unrelated);
        assert!(
            sim_rel > sim_unrel,
            "expected related similarity ({sim_rel}) > unrelated ({sim_unrel})"
        );
    }

    #[test]
    fn f32_blob_roundtrip_preserves_values() {
        let orig = vec![0.0f32, -1.25, 0.5, 42.0];
        let encoded = encode_f32_le(&orig);
        let decoded = decode_f32_le(&encoded);
        assert_eq!(orig, decoded);
    }
}
