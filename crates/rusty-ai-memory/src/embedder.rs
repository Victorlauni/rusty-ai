use crate::error::MemoryError;
use rusty_ai_core::config::{display_path, resolve_relative, strip_verbatim_prefix, EnvStore};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

pub const DEFAULT_HASH_DIM: usize = 256;
pub const DEFAULT_ONNX_DIM: usize = 768;
pub const DEFAULT_ONNX_MAX_LENGTH: usize = 512;
pub const ONNX_EMBEDDER_NAME: &str = "onnx-nomic-embed-text-v1.5";
pub const HASH_EMBEDDER_NAME: &str = "hash-ngram-v1";

/// Strictly CPU-only embedding interface (0 GB VRAM).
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

    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MemoryError> {
        self.embed_batch(texts)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>, MemoryError> {
        self.embed_one(text)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbedderKind {
    #[default]
    Hash,
    Onnx,
    Auto,
}

impl EmbedderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hash => "hash",
            Self::Onnx => "onnx",
            Self::Auto => "auto",
        }
    }
}

impl fmt::Display for EmbedderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EmbedderKind {
    type Err = MemoryError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hash" | "hash-ngram" | "hash-ngram-v1" | "offline" => Ok(Self::Hash),
            "onnx" | "nomic" | "nomic-embed-text-v1.5" | "onnx-nomic-embed-text-v1.5" => {
                Ok(Self::Onnx)
            }
            "auto" => Ok(Self::Auto),
            other => Err(MemoryError::InvalidArgument(format!(
                "invalid embedder backend '{other}' (expected 'hash', 'onnx', or 'auto')"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnnxEmbedderConfig {
    pub model_dir: Option<PathBuf>,
    pub model_path: Option<PathBuf>,
    pub tokenizer_path: Option<PathBuf>,
    pub ort_dylib_path: Option<PathBuf>,
    pub max_length: usize,
    pub target_dim: Option<usize>,
}

impl Default for OnnxEmbedderConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            model_path: None,
            tokenizer_path: None,
            ort_dylib_path: None,
            max_length: DEFAULT_ONNX_MAX_LENGTH,
            target_dim: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EmbedderSelection {
    pub kind: EmbedderKind,
    pub offline: bool,
    pub onnx: OnnxEmbedderConfig,
}

pub fn is_onnx_embed_compiled() -> bool {
    cfg!(feature = "onnx-embed")
}

/// Structured diagnostic describing CPU-only ONNX auto-discovery vs. `HashEmbedder` fallback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedderProbe {
    pub requested_backend: EmbedderKind,
    pub active_kind: EmbedderKind,
    pub active_name: String,
    pub active_dim: usize,
    pub onnx_feature_compiled: bool,
    pub onnx_assets_ready: bool,
    pub fallback_to_hash: bool,
    pub model_path: Option<String>,
    pub tokenizer_path: Option<String>,
    pub ort_dylib_path: Option<String>,
    pub searched_model_dirs: Vec<String>,
    pub searched_ort_paths: Vec<String>,
    pub missing_components: Vec<String>,
    pub diagnostic: String,
}

/// Resolve embedder configuration from CLI flags and `EnvStore`.
/// `--offline` always forces the pure-Rust zero-download `HashEmbedder`.
/// When unspecified, selects `EmbedderKind::Auto` to use local CPU ONNX if present
/// (and compiled with `--features onnx-embed`), otherwise falls back cleanly to `HashEmbedder`.
pub fn resolve_embedder_selection(
    cli_embedder: Option<EmbedderKind>,
    offline: bool,
    onnx_model_dir: Option<PathBuf>,
    ort_dylib: Option<PathBuf>,
    env: &EnvStore,
) -> Result<EmbedderSelection, MemoryError> {
    let kind = if offline {
        EmbedderKind::Hash
    } else if let Some(k) = cli_embedder {
        k
    } else if let Some(raw) = env.get_prefixed("EMBEDDER") {
        EmbedderKind::from_str(&raw)?
    } else {
        EmbedderKind::Auto
    };

    let model_dir = onnx_model_dir
        .or_else(|| env.get_prefixed("EMBED_MODEL_DIR").map(PathBuf::from))
        .or_else(|| env.get_prefixed("ONNX_MODEL_DIR").map(PathBuf::from));
    let model_path = env.get_prefixed("ONNX_MODEL_PATH").map(PathBuf::from);
    let tokenizer_path = env.get_prefixed("ONNX_TOKENIZER_PATH").map(PathBuf::from);
    let ort_dylib_path = ort_dylib
        .or_else(|| env.get_prefixed("ORT_DYLIB_PATH").map(PathBuf::from));
    let max_length = env
        .get_prefixed("ONNX_MAX_LENGTH")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_ONNX_MAX_LENGTH);
    let target_dim = env
        .get_prefixed("ONNX_DIM")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0);

    Ok(EmbedderSelection {
        kind,
        offline,
        onnx: OnnxEmbedderConfig {
            model_dir,
            model_path,
            tokenizer_path,
            ort_dylib_path,
            max_length,
            target_dim,
        },
    })
}

fn standard_workspace_model_dirs(workspace_root: Option<&Path>) -> Vec<PathBuf> {
    let Some(root) = workspace_root else {
        return Vec::new();
    };
    vec![
        root.join(".tools").join("onnx"),
        root.join("agent")
            .join("data")
            .join("models")
            .join("nomic-embed-text-v1.5"),
        root.join(".tools")
            .join("models")
            .join("nomic-embed-text-v1.5"),
    ]
}

fn resolve_configured_path(raw: &Path, workspace_root: Option<&Path>) -> PathBuf {
    if raw.is_absolute() {
        return strip_verbatim_prefix(raw);
    }
    let Some(raw_str) = raw.to_str() else {
        return raw.to_path_buf();
    };
    if let Some(root) = workspace_root {
        let from_agent = resolve_relative(raw_str, &root.join("agent"));
        if from_agent.exists() {
            return strip_verbatim_prefix(&from_agent);
        }
        let from_root = resolve_relative(raw_str, root);
        if from_root.exists() {
            return strip_verbatim_prefix(&from_root);
        }
        return strip_verbatim_prefix(&from_root);
    }
    raw.to_path_buf()
}

fn find_model_in_dir(dir: &Path) -> Option<PathBuf> {
    [
        dir.join("onnx").join("model.onnx"),
        dir.join("model.onnx"),
        dir.join("onnx").join("model_quantized.onnx"),
        dir.join("model_quantized.onnx"),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

fn find_tokenizer_near(dir: &Path) -> Option<PathBuf> {
    [
        dir.join("tokenizer.json"),
        dir.join("onnx").join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

struct DiscoveredOnnxAssets {
    model_path: Option<PathBuf>,
    tokenizer_path: Option<PathBuf>,
    ort_dylib_path: Option<PathBuf>,
    searched_model_dirs: Vec<PathBuf>,
    searched_ort_paths: Vec<PathBuf>,
}

fn discover_onnx_assets(
    workspace_root: Option<&Path>,
    cfg: &OnnxEmbedderConfig,
    search_system_path: bool,
) -> DiscoveredOnnxAssets {
    let std_dirs: Vec<PathBuf> = standard_workspace_model_dirs(workspace_root)
        .into_iter()
        .map(|d| strip_verbatim_prefix(&d))
        .collect();

    let searched_model_dirs: Vec<PathBuf> = if let Some(dir) = &cfg.model_dir {
        // Explicit model_dir is authoritative: never fall back to or mix with standard workspace dirs.
        vec![resolve_configured_path(dir, workspace_root)]
    } else {
        std_dirs.clone()
    };

    let model_path = if let Some(explicit_model) = cfg.model_path.as_deref() {
        let resolved = resolve_configured_path(explicit_model, workspace_root);
        resolved.is_file().then(|| strip_verbatim_prefix(&resolved))
    } else {
        searched_model_dirs
            .iter()
            .find_map(|d| find_model_in_dir(d))
            .map(|p| strip_verbatim_prefix(&p))
    };

    let tokenizer_path = if let Some(explicit_tok) = cfg.tokenizer_path.as_deref() {
        let resolved = resolve_configured_path(explicit_tok, workspace_root);
        resolved.is_file().then(|| strip_verbatim_prefix(&resolved))
    } else {
        model_path
            .as_deref()
            .and_then(|mp| {
                mp.parent()
                    .map(|p| p.join("tokenizer.json"))
                    .filter(|p| p.is_file())
                    .or_else(|| {
                        mp.parent()
                            .and_then(Path::parent)
                            .map(|p| p.join("tokenizer.json"))
                            .filter(|p| p.is_file())
                    })
            })
            .or_else(|| searched_model_dirs.iter().find_map(|d| find_tokenizer_near(d)))
            .map(|p| strip_verbatim_prefix(&p))
    };

    let fname = ort_dylib_filename();
    let mut searched_ort_paths = Vec::new();
    let mut push_ort = |cand: PathBuf| {
        let clean = strip_verbatim_prefix(&cand);
        if !searched_ort_paths.contains(&clean) {
            searched_ort_paths.push(clean);
        }
    };

    let explicit_ort = cfg
        .ort_dylib_path
        .as_deref()
        .map(|p| resolve_configured_path(p, workspace_root));
    let ort_dylib_path = if let Some(p) = explicit_ort {
        push_ort(p.clone());
        p.is_file().then_some(p)
    } else {
        if search_system_path {
            if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
                let trimmed = env_path.trim();
                if !trimmed.is_empty() {
                    push_ort(PathBuf::from(trimmed));
                }
            }
        }
        for dir in &searched_model_dirs {
            push_ort(dir.join(fname));
            push_ort(dir.join("lib").join(fname));
        }
        for dir in &std_dirs {
            push_ort(dir.join(fname));
            push_ort(dir.join("lib").join(fname));
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                push_ort(parent.join(fname));
            }
        }

        let mut found = searched_ort_paths.iter().find(|p| p.is_file()).cloned();
        if found.is_none() && search_system_path {
            found = resolve_ort_dylib(None).map(|p| strip_verbatim_prefix(&p));
        }
        found
    };

    DiscoveredOnnxAssets {
        model_path,
        tokenizer_path,
        ort_dylib_path,
        searched_model_dirs,
        searched_ort_paths,
    }
}

/// Probe CPU-only ONNX auto-discovery state without downloading anything.
pub fn probe_embedder(
    workspace_root: Option<&Path>,
    selection: &EmbedderSelection,
) -> EmbedderProbe {
    probe_embedder_with_opts(workspace_root, selection, true)
}

pub fn probe_embedder_with_opts(
    workspace_root: Option<&Path>,
    selection: &EmbedderSelection,
    search_system_path: bool,
) -> EmbedderProbe {
    let onnx_feature_compiled = is_onnx_embed_compiled();
    let DiscoveredOnnxAssets {
        model_path,
        tokenizer_path,
        ort_dylib_path,
        searched_model_dirs,
        searched_ort_paths,
    } = discover_onnx_assets(workspace_root, &selection.onnx, search_system_path);

    let mut missing_components = Vec::new();
    if model_path.is_none() {
        missing_components.push("model.onnx (or onnx/model_quantized.onnx)".to_owned());
    }
    if tokenizer_path.is_none() {
        missing_components.push("tokenizer.json".to_owned());
    }
    if ort_dylib_path.is_none() {
        missing_components.push(ort_dylib_filename().to_owned());
    }

    let onnx_assets_ready = missing_components.is_empty();
    let requested_effective = if selection.offline {
        EmbedderKind::Hash
    } else {
        selection.kind
    };
    let use_onnx = requested_effective != EmbedderKind::Hash
        && onnx_feature_compiled
        && onnx_assets_ready;
    let fallback_to_hash = requested_effective == EmbedderKind::Auto && !use_onnx;
    let (active_kind, active_name, active_dim) = if use_onnx {
        (
            EmbedderKind::Onnx,
            ONNX_EMBEDDER_NAME.to_owned(),
            selection.onnx.target_dim.unwrap_or(DEFAULT_ONNX_DIM),
        )
    } else {
        (
            EmbedderKind::Hash,
            HASH_EMBEDDER_NAME.to_owned(),
            DEFAULT_HASH_DIM,
        )
    };

    let searched_dirs_disp: Vec<String> = searched_model_dirs
        .iter()
        .map(|p| display_path(p))
        .collect();
    let searched_ort_disp: Vec<String> = searched_ort_paths
        .iter()
        .map(|p| display_path(p))
        .collect();

    let diagnostic = if selection.offline || requested_effective == EmbedderKind::Hash {
        "HashEmbedder selected (offline pure-Rust CPU fallback; 0 downloads, 0 GB VRAM)".to_owned()
    } else if use_onnx {
        "ONNX CPU embedder ready (onnx-embed compiled + local model/tokenizer/ORT detected; 0 GB VRAM)".to_owned()
    } else if !onnx_feature_compiled {
        if onnx_assets_ready {
            "local ONNX assets detected, but binary was built without --features onnx-embed; falling back to HashEmbedder".to_owned()
        } else {
            format!(
                "onnx-embed feature not compiled and missing [{}] (checked {}); falling back to HashEmbedder",
                missing_components.join(", "),
                if searched_dirs_disp.is_empty() {
                    "no workspace dirs".to_owned()
                } else {
                    searched_dirs_disp.join(", ")
                }
            )
        }
    } else {
        format!(
            "onnx-embed compiled, missing [{}] (checked {}); falling back to HashEmbedder (no auto-download)",
            missing_components.join(", "),
            if searched_dirs_disp.is_empty() {
                "no workspace dirs".to_owned()
            } else {
                searched_dirs_disp.join(", ")
            }
        )
    };

    EmbedderProbe {
        requested_backend: requested_effective,
        active_kind,
        active_name,
        active_dim,
        onnx_feature_compiled,
        onnx_assets_ready,
        fallback_to_hash,
        model_path: model_path.as_deref().map(display_path),
        tokenizer_path: tokenizer_path.as_deref().map(display_path),
        ort_dylib_path: ort_dylib_path.as_deref().map(display_path),
        searched_model_dirs: searched_dirs_disp,
        searched_ort_paths: searched_ort_disp,
        missing_components,
        diagnostic,
    }
}

pub fn build_embedder(selection: &EmbedderSelection) -> Result<Arc<dyn Embedder>, MemoryError> {
    build_embedder_auto(None, selection).map(|(emb, _)| emb)
}

/// Build an embedder with workspace auto-discovery.
/// `Hash`/`--offline` always uses `HashEmbedder`; `Onnx` fails strictly if unavailable;
/// `Auto` selects CPU-only `OnnxEmbedder` when compiled and assets exist, otherwise
/// falls back cleanly to `HashEmbedder` with a structured diagnostic.
pub fn build_embedder_auto(
    workspace_root: Option<&Path>,
    selection: &EmbedderSelection,
) -> Result<(Arc<dyn Embedder>, EmbedderProbe), MemoryError> {
    let mut probe = probe_embedder(workspace_root, selection);
    if selection.offline || selection.kind == EmbedderKind::Hash {
        let emb: Arc<dyn Embedder> = Arc::new(HashEmbedder::default());
        probe.active_kind = EmbedderKind::Hash;
        probe.active_name = emb.name().to_owned();
        probe.active_dim = emb.dim();
        return Ok((emb, probe));
    }

    let discovered = discover_onnx_assets(workspace_root, &selection.onnx, true);
    let resolved_cfg = OnnxEmbedderConfig {
        model_dir: selection.onnx.model_dir.clone(),
        model_path: discovered.model_path.or_else(|| selection.onnx.model_path.clone()),
        tokenizer_path: discovered
            .tokenizer_path
            .or_else(|| selection.onnx.tokenizer_path.clone()),
        ort_dylib_path: discovered
            .ort_dylib_path
            .or_else(|| selection.onnx.ort_dylib_path.clone()),
        max_length: selection.onnx.max_length,
        target_dim: selection.onnx.target_dim,
    };

    if selection.kind == EmbedderKind::Onnx {
        #[cfg(feature = "onnx-embed")]
        {
            let emb: Arc<dyn Embedder> = Arc::new(OnnxEmbedder::load(&resolved_cfg)?);
            probe.active_kind = EmbedderKind::Onnx;
            probe.active_name = emb.name().to_owned();
            probe.active_dim = emb.dim();
            probe.fallback_to_hash = false;
            return Ok((emb, probe));
        }
        #[cfg(not(feature = "onnx-embed"))]
        {
            let _ = resolved_cfg;
            return Err(MemoryError::Embedder(
                "onnx-embed Cargo feature is not enabled; rebuild with --features onnx-embed or select --embedder hash".to_owned(),
            ));
        }
    }

    // EmbedderKind::Auto: prefer CPU ONNX when compiled + ready, otherwise fallback to HashEmbedder.
    #[cfg(feature = "onnx-embed")]
    {
        if probe.onnx_assets_ready {
            match OnnxEmbedder::load(&resolved_cfg) {
                Ok(onnx) => {
                    let emb: Arc<dyn Embedder> = Arc::new(onnx);
                    probe.active_kind = EmbedderKind::Onnx;
                    probe.active_name = emb.name().to_owned();
                    probe.active_dim = emb.dim();
                    probe.fallback_to_hash = false;
                    return Ok((emb, probe));
                }
                Err(err) => {
                    probe.diagnostic = format!(
                        "ONNX auto-discovery found assets but failed to load ({err}); falling back to HashEmbedder"
                    );
                }
            }
        }
    }
    #[cfg(not(feature = "onnx-embed"))]
    {
        let _ = resolved_cfg;
    }

    let emb: Arc<dyn Embedder> = Arc::new(HashEmbedder::default());
    probe.active_kind = EmbedderKind::Hash;
    probe.active_name = emb.name().to_owned();
    probe.active_dim = emb.dim();
    probe.fallback_to_hash = true;
    Ok((emb, probe))
}

/// Apply nomic-embed-text-v1.5 task prefix if not already present.
pub fn apply_nomic_prefix(text: &str, prefix: &str) -> String {
    let trimmed = text.trim_start();
    if trimmed.starts_with("search_document:") || trimmed.starts_with("search_query:") {
        text.to_owned()
    } else {
        format!("{prefix}{text}")
    }
}

/// Attention-masked mean pooling over `[batch, seq_len, hidden]` row-major logits
/// followed by optional Matryoshka dimension slicing and L2 normalization.
pub fn mean_pool_and_normalize(
    logits: &[f32],
    batch: usize,
    seq_len: usize,
    hidden: usize,
    attention_mask: &[i64],
    target_dim: Option<usize>,
) -> Result<Vec<Vec<f32>>, MemoryError> {
    let expected = batch
        .checked_mul(seq_len)
        .and_then(|n| n.checked_mul(hidden))
        .ok_or_else(|| MemoryError::Embedder("embedding tensor shape overflow".to_owned()))?;
    if logits.len() != expected {
        return Err(MemoryError::Embedder(format!(
            "embedding tensor length mismatch: got {}, expected {} for [{batch}, {seq_len}, {hidden}]",
            logits.len(),
            expected
        )));
    }
    let mask_expected = batch * seq_len;
    if attention_mask.len() != mask_expected {
        return Err(MemoryError::Embedder(format!(
            "attention mask length mismatch: got {}, expected {mask_expected}",
            attention_mask.len()
        )));
    }
    let out_dim = target_dim.unwrap_or(hidden).min(hidden);
    if out_dim == 0 {
        return Err(MemoryError::Embedder(
            "target embedding dimension must be > 0".to_owned(),
        ));
    }

    let mut out = Vec::with_capacity(batch);
    for b in 0..batch {
        let mut pooled = vec![0.0f32; out_dim];
        let mut weight_sum = 0.0f64;
        for t in 0..seq_len {
            let m = attention_mask[b * seq_len + t];
            if m <= 0 {
                continue;
            }
            let w = m as f64;
            weight_sum += w;
            let offset = (b * seq_len + t) * hidden;
            for d in 0..out_dim {
                pooled[d] += (logits[offset + d] as f64 * w) as f32;
            }
        }
        if weight_sum > 0.0 {
            let inv = (1.0 / weight_sum) as f32;
            for v in &mut pooled {
                *v *= inv;
            }
        }
        l2_normalize(&mut pooled);
        out.push(pooled);
    }
    Ok(out)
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
        HASH_EMBEDDER_NAME
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MemoryError> {
        Ok(texts.iter().map(|t| self.embed_text(t)).collect())
    }
}

/// Optional CPU-only ONNX `nomic-embed-text-v1.5` backend (0 GB VRAM).
///
/// Uses `ort` with `load-dynamic` (no build-time binary downloads) and strictly
/// registers `CPUExecutionProvider` with zero GPU features enabled.
#[cfg(feature = "onnx-embed")]
pub struct OnnxEmbedder {
    session: std::sync::Mutex<ort::session::Session>,
    tokenizer: tokenizers::Tokenizer,
    has_token_type_ids: bool,
    dim: usize,
    target_dim: Option<usize>,
    max_length: usize,
}

#[cfg(feature = "onnx-embed")]
impl OnnxEmbedder {
    pub fn resolve_files(cfg: &OnnxEmbedderConfig) -> Result<(PathBuf, PathBuf, PathBuf), MemoryError> {
        let model_path = cfg
            .model_path
            .clone()
            .or_else(|| cfg.model_dir.as_deref().and_then(find_model_in_dir))
            .ok_or_else(|| {
                MemoryError::Embedder(
                    "ONNX model file not found; set RUSTY_AI_ONNX_MODEL_PATH or --onnx-model-dir containing model.onnx (no weights are auto-downloaded)".to_owned(),
                )
            })?;
        if !model_path.is_file() {
            return Err(MemoryError::Embedder(format!(
                "ONNX model file does not exist: {}",
                model_path.display()
            )));
        }

        let tokenizer_path = cfg
            .tokenizer_path
            .clone()
            .or_else(|| cfg.model_dir.as_deref().and_then(find_tokenizer_near))
            .or_else(|| {
                model_path
                    .parent()
                    .map(|p| p.join("tokenizer.json"))
                    .filter(|p| p.is_file())
            })
            .or_else(|| {
                model_path
                    .parent()
                    .and_then(Path::parent)
                    .map(|p| p.join("tokenizer.json"))
                    .filter(|p| p.is_file())
            })
            .ok_or_else(|| {
                MemoryError::Embedder(
                    "tokenizer.json not found; set RUSTY_AI_ONNX_TOKENIZER_PATH or place tokenizer.json in --onnx-model-dir".to_owned(),
                )
            })?;
        if !tokenizer_path.is_file() {
            return Err(MemoryError::Embedder(format!(
                "tokenizer.json does not exist: {}",
                tokenizer_path.display()
            )));
        }

        let dylib_path = resolve_ort_dylib(cfg.ort_dylib_path.as_deref()).ok_or_else(|| {
            let expected = ort_dylib_filename();
            MemoryError::Embedder(format!(
                "ONNX Runtime shared library '{expected}' not found; set --ort-dylib or ORT_DYLIB_PATH (or use --embedder hash / --offline)"
            ))
        })?;

        Ok((model_path, tokenizer_path, dylib_path))
    }

    pub fn load(cfg: &OnnxEmbedderConfig) -> Result<Self, MemoryError> {
        use ort::execution_providers::CPUExecutionProvider;
        use ort::session::Session;
        use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

        // Pre-validate every file BEFORE touching ort::init_from / ort::api() so
        // missing dylibs return a clean error instead of panicking inside ort.
        let (model_path, tokenizer_path, dylib_path) = Self::resolve_files(cfg)?;

        let mut tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            MemoryError::Embedder(format!(
                "failed to load tokenizer '{}': {e}",
                tokenizer_path.display()
            ))
        })?;
        let max_length = cfg.max_length.max(8);
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length,
                ..Default::default()
            }))
            .map_err(|e| MemoryError::Embedder(format!("failed to configure truncation: {e}")))?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..Default::default()
        }));

        let dylib_str = dylib_path
            .to_str()
            .ok_or_else(|| {
                MemoryError::Embedder(format!(
                    "non-UTF-8 ORT dylib path: {}",
                    dylib_path.display()
                ))
            })?
            .to_owned();

        let _ = ort::init_from(dylib_str)
            .with_execution_providers([CPUExecutionProvider::default().build()])
            .commit()
            .map_err(|e| MemoryError::Embedder(format!("failed to initialize CPU ORT env: {e}")))?;

        let session = Session::builder()
            .map_err(|e| MemoryError::Embedder(format!("ORT session builder error: {e}")))?
            .with_no_environment_execution_providers()
            .map_err(|e| MemoryError::Embedder(format!("ORT EP reset error: {e}")))?
            .with_execution_providers([CPUExecutionProvider::default().build()])
            .map_err(|e| MemoryError::Embedder(format!("ORT CPU EP error: {e}")))?
            .commit_from_file(&model_path)
            .map_err(|e| {
                MemoryError::Embedder(format!(
                    "failed to load ONNX model '{}': {e}",
                    model_path.display()
                ))
            })?;

        let has_token_type_ids = session
            .inputs
            .iter()
            .any(|inp| inp.name == "token_type_ids");
        let dim = cfg.target_dim.unwrap_or(DEFAULT_ONNX_DIM);
        if dim == 0 {
            return Err(MemoryError::Embedder(
                "target embedding dimension must be > 0".to_owned(),
            ));
        }

        Ok(Self {
            session: std::sync::Mutex::new(session),
            tokenizer,
            has_token_type_ids,
            dim,
            target_dim: cfg.target_dim,
            max_length,
        })
    }

    fn run_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MemoryError> {
        use ort::session::SessionInputValue;
        use ort::value::Tensor;
        use std::borrow::Cow;

        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let inputs_ref: Vec<&str> = texts.iter().map(String::as_str).collect();
        let encodings = self
            .tokenizer
            .encode_batch(inputs_ref, true)
            .map_err(|e| MemoryError::Embedder(format!("tokenization failed: {e}")))?;

        let batch = encodings.len();
        let seq_len = encodings.iter().map(|e| e.get_ids().len()).max().unwrap_or(0);
        if seq_len == 0 {
            return Ok(vec![vec![0.0f32; self.dim]; batch]);
        }
        let seq_len = seq_len.min(self.max_length);

        let mut input_ids = Vec::with_capacity(batch * seq_len);
        let mut attention_mask = Vec::with_capacity(batch * seq_len);
        let mut token_type_ids = Vec::with_capacity(batch * seq_len);

        for enc in &encodings {
            let ids = enc.get_ids();
            let mask = enc.get_attention_mask();
            let types = enc.get_type_ids();
            for i in 0..seq_len {
                input_ids.push(ids.get(i).copied().unwrap_or(0) as i64);
                attention_mask.push(mask.get(i).copied().unwrap_or(0) as i64);
                token_type_ids.push(types.get(i).copied().unwrap_or(0) as i64);
            }
        }

        let ids_tensor = Tensor::<i64>::from_array(([batch, seq_len], input_ids))
            .map_err(|e| MemoryError::Embedder(format!("input_ids tensor error: {e}")))?;
        let mask_tensor = Tensor::<i64>::from_array(([batch, seq_len], attention_mask.clone()))
            .map_err(|e| MemoryError::Embedder(format!("attention_mask tensor error: {e}")))?;

        let mut feed: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(3);
        feed.push((Cow::Borrowed("input_ids"), SessionInputValue::from(ids_tensor)));
        feed.push((Cow::Borrowed("attention_mask"), SessionInputValue::from(mask_tensor)));
        if self.has_token_type_ids {
            let type_tensor = Tensor::<i64>::from_array(([batch, seq_len], token_type_ids))
                .map_err(|e| MemoryError::Embedder(format!("token_type_ids tensor error: {e}")))?;
            feed.push((Cow::Borrowed("token_type_ids"), SessionInputValue::from(type_tensor)));
        }

        let mut guard = self
            .session
            .lock()
            .map_err(|_| MemoryError::Embedder("ONNX session mutex poisoned".to_owned()))?;
        let outputs = guard
            .run(feed)
            .map_err(|e| MemoryError::Embedder(format!("ONNX inference failed: {e}")))?;
        if outputs.len() == 0 {
            return Err(MemoryError::Embedder(
                "ONNX session produced zero outputs".to_owned(),
            ));
        }

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| MemoryError::Embedder(format!("ONNX output extraction failed: {e}")))?;
        let dims: Vec<i64> = shape.iter().copied().collect();

        match dims.as_slice() {
            [b, s, h] if *b >= 0 && *s >= 0 && *h > 0 => {
                mean_pool_and_normalize(
                    data,
                    *b as usize,
                    *s as usize,
                    *h as usize,
                    &attention_mask,
                    self.target_dim,
                )
            }
            [b, h] if *b >= 0 && *h > 0 => {
                let b_usize = *b as usize;
                let h_usize = *h as usize;
                let out_dim = self.target_dim.unwrap_or(h_usize).min(h_usize);
                let mut result = Vec::with_capacity(b_usize);
                for row in 0..b_usize {
                    let start = row * h_usize;
                    let mut v = data[start..start + out_dim].to_vec();
                    l2_normalize(&mut v);
                    result.push(v);
                }
                Ok(result)
            }
            other => Err(MemoryError::Embedder(format!(
                "unsupported ONNX output rank/shape: {other:?}"
            ))),
        }
    }
}

#[cfg(feature = "onnx-embed")]
impl Embedder for OnnxEmbedder {
    fn name(&self) -> &str {
        ONNX_EMBEDDER_NAME
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MemoryError> {
        self.run_batch(texts)
    }

    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MemoryError> {
        let prefixed: Vec<String> = texts
            .iter()
            .map(|t| apply_nomic_prefix(t, "search_document: "))
            .collect();
        self.run_batch(&prefixed)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>, MemoryError> {
        let prefixed = apply_nomic_prefix(text, "search_query: ");
        let mut out = self.run_batch(&[prefixed])?;
        out.pop()
            .ok_or_else(|| MemoryError::Embedder("ONNX embed_query returned empty batch".to_owned()))
    }
}

fn ort_dylib_filename() -> &'static str {
    if cfg!(target_os = "windows") {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

fn is_windows_system32_ort_path(path: &Path, windir: Option<&str>) -> bool {
    let cleaned = strip_verbatim_prefix(path)
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    let root = windir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(r"C:\Windows")
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_ascii_lowercase();
    cleaned == format!("{root}/system32/onnxruntime.dll")
}

fn is_windows_system32_ort(path: &Path) -> bool {
    let windir = std::env::var("WINDIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("SystemRoot")
                .ok()
                .filter(|s| !s.trim().is_empty())
        });
    is_windows_system32_ort_path(path, windir.as_deref())
}

fn resolve_ort_dylib(explicit: Option<&Path>) -> Option<PathBuf> {
    let fname = ort_dylib_filename();
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        return None;
    }
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path.trim());
        if !env_path.trim().is_empty() && p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let beside = parent.join(fname);
            if beside.is_file() {
                return Some(beside);
            }
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(fname);
            if cfg!(target_os = "windows") && is_windows_system32_ort(&cand) {
                continue;
            }
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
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

pub(crate) fn l2_normalize(vec: &mut [f32]) {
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
        assert_eq!(emb.name(), HASH_EMBEDDER_NAME);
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

    #[test]
    fn resolve_selection_honors_offline_and_env() {
        let env = EnvStore::from_str_content("RUSTY_AI_EMBEDDER=onnx\nRUSTY_AI_ONNX_DIM=512\n");
        let sel_env = resolve_embedder_selection(None, false, None, None, &env).unwrap();
        assert_eq!(sel_env.kind, EmbedderKind::Onnx);
        assert_eq!(sel_env.onnx.target_dim, Some(512));

        let sel_offline = resolve_embedder_selection(Some(EmbedderKind::Onnx), true, None, None, &env).unwrap();
        assert_eq!(sel_offline.kind, EmbedderKind::Hash);
        let emb = build_embedder(&sel_offline).unwrap();
        assert_eq!(emb.name(), HASH_EMBEDDER_NAME);
    }

    #[test]
    fn nomic_prefix_and_mean_pool_math() {
        assert_eq!(
            apply_nomic_prefix("VRAM budget", "search_document: "),
            "search_document: VRAM budget"
        );
        assert_eq!(
            apply_nomic_prefix("search_query: already prefixed", "search_document: "),
            "search_query: already prefixed"
        );

        // Batch=1, seq=2, hidden=4, second token masked out.
        let logits = vec![3.0, 4.0, 0.0, 9.0, 100.0, 100.0, 100.0, 100.0];
        let mask = vec![1i64, 0i64];
        let pooled = mean_pool_and_normalize(&logits, 1, 2, 4, &mask, Some(2)).unwrap();
        assert_eq!(pooled.len(), 1);
        assert_eq!(pooled[0].len(), 2);
        assert!((pooled[0][0] - 0.6).abs() < 1e-5);
        assert!((pooled[0][1] - 0.8).abs() < 1e-5);
    }

    #[cfg(not(feature = "onnx-embed"))]
    #[test]
    fn onnx_request_without_feature_returns_clear_error() {
        assert!(!is_onnx_embed_compiled());
        let sel = EmbedderSelection {
            kind: EmbedderKind::Onnx,
            offline: false,
            onnx: OnnxEmbedderConfig::default(),
        };
        let err = build_embedder(&sel).err().expect("must fail without feature");
        assert!(err.to_string().contains("onnx-embed"));
    }

    #[cfg(feature = "onnx-embed")]
    #[test]
    fn onnx_embed_missing_files_return_error_without_panicking() {
        use tempfile::TempDir;
        assert!(is_onnx_embed_compiled());
        let tmp = TempDir::new().unwrap();
        let sel = EmbedderSelection {
            kind: EmbedderKind::Onnx,
            offline: false,
            onnx: OnnxEmbedderConfig {
                model_dir: Some(tmp.path().to_path_buf()),
                model_path: None,
                tokenizer_path: None,
                ort_dylib_path: Some(tmp.path().join("missing-ort.dll")),
                max_length: 128,
                target_dim: None,
            },
        };
        let err = build_embedder(&sel).err().expect("missing model must return Err");
        assert!(matches!(err, MemoryError::Embedder(_)));

        // Even with stub model + tokenizer present, missing dylib returns Err cleanly (no panic).
        let model = tmp.path().join("model.onnx");
        let tok = tmp.path().join("tokenizer.json");
        std::fs::write(&model, b"not-a-model").unwrap();
        std::fs::write(&tok, b"{}").unwrap();
        let sel2 = EmbedderSelection {
            kind: EmbedderKind::Onnx,
            offline: false,
            onnx: OnnxEmbedderConfig {
                model_dir: Some(tmp.path().to_path_buf()),
                model_path: Some(model),
                tokenizer_path: Some(tok),
                ort_dylib_path: Some(tmp.path().join("missing-ort.dll")),
                max_length: 128,
                target_dim: None,
            },
        };
        let err2 = build_embedder(&sel2).err().expect("missing dylib must return Err");
        assert!(err2.to_string().contains("onnxruntime") || err2.to_string().contains("not found"));
    }

    #[test]
    fn resolve_selection_defaults_to_auto_and_reads_embed_model_dir() {
        let empty = EnvStore::default();
        let sel_default = resolve_embedder_selection(None, false, None, None, &empty).unwrap();
        assert_eq!(sel_default.kind, EmbedderKind::Auto);

        let env = EnvStore::from_str_content(
            "RUSTY_AI_EMBED_MODEL_DIR=/tmp/nomic\nORT_DYLIB_PATH=/tmp/libonnxruntime.so\n",
        );
        let sel = resolve_embedder_selection(None, false, None, None, &env).unwrap();
        assert_eq!(sel.kind, EmbedderKind::Auto);
        assert_eq!(sel.onnx.model_dir, Some(PathBuf::from("/tmp/nomic")));
        assert_eq!(
            sel.onnx.ort_dylib_path,
            Some(PathBuf::from("/tmp/libonnxruntime.so"))
        );
    }

    #[test]
    fn auto_discovery_probes_standard_workspace_dirs_and_falls_back_cleanly() {
        use tempfile::TempDir;

        let ws = TempDir::new().unwrap();
        let auto_sel = EmbedderSelection {
            kind: EmbedderKind::Auto,
            offline: false,
            onnx: OnnxEmbedderConfig::default(),
        };

        // 1. Missing assets produce structured diagnostic and fall back to HashEmbedder.
        let p_missing = probe_embedder_with_opts(Some(ws.path()), &auto_sel, false);
        assert!(!p_missing.onnx_assets_ready);
        assert!(p_missing.fallback_to_hash);
        assert_eq!(p_missing.active_name, HASH_EMBEDDER_NAME);
        assert_eq!(p_missing.missing_components.len(), 3);
        assert!(p_missing.searched_model_dirs.iter().any(|d| d.contains(".tools")));
        assert!(p_missing.searched_model_dirs.iter().all(|d| !d.contains(r"\\?\")));

        // 2. Place stub assets in standard location <root>/.tools/onnx/ and detect all 3 cleanly.
        let tools_onnx = ws.path().join(".tools").join("onnx");
        std::fs::create_dir_all(&tools_onnx).unwrap();
        std::fs::write(tools_onnx.join("model.onnx"), b"stub").unwrap();
        std::fs::write(tools_onnx.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(tools_onnx.join(ort_dylib_filename()), b"stub-dll").unwrap();

        let p_found = probe_embedder_with_opts(Some(ws.path()), &auto_sel, false);
        assert!(p_found.onnx_assets_ready);
        assert!(p_found.missing_components.is_empty());
        assert!(p_found.model_path.as_deref().unwrap().contains("model.onnx"));
        assert!(p_found.tokenizer_path.as_deref().unwrap().contains("tokenizer.json"));
        assert!(p_found
            .ort_dylib_path
            .as_deref()
            .unwrap()
            .contains(ort_dylib_filename()));
        assert!(!p_found.model_path.unwrap().contains(r"\\?\"));

        // 3. Also detect agent/data/models/nomic-embed-text-v1.5/ layout.
        let ws2 = TempDir::new().unwrap();
        let data_model = ws2
            .path()
            .join("agent")
            .join("data")
            .join("models")
            .join("nomic-embed-text-v1.5");
        std::fs::create_dir_all(data_model.join("onnx")).unwrap();
        std::fs::write(data_model.join("onnx").join("model_quantized.onnx"), b"stub").unwrap();
        std::fs::write(data_model.join("tokenizer.json"), b"{}").unwrap();
        let p_data = probe_embedder_with_opts(Some(ws2.path()), &auto_sel, false);
        assert!(p_data.model_path.is_some());
        assert!(p_data.tokenizer_path.is_some());
        assert!(p_data.ort_dylib_path.is_none());

        // 4. build_embedder_auto gracefully returns HashEmbedder when assets are missing.
        let (emb, probe) = build_embedder_auto(Some(ws.path()), &EmbedderSelection {
            kind: EmbedderKind::Auto,
            offline: true,
            onnx: OnnxEmbedderConfig::default(),
        })
        .unwrap();
        assert_eq!(emb.name(), HASH_EMBEDDER_NAME);
        assert_eq!(probe.active_kind, EmbedderKind::Hash);
    }

    #[test]
    fn explicit_model_dir_does_not_fallback_or_mix_with_standard_workspace_dirs() {
        use tempfile::TempDir;

        let ws = TempDir::new().unwrap();
        let tools_onnx = ws.path().join(".tools").join("onnx");
        std::fs::create_dir_all(&tools_onnx).unwrap();
        std::fs::write(tools_onnx.join("model.onnx"), b"std-model").unwrap();
        std::fs::write(tools_onnx.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(tools_onnx.join(ort_dylib_filename()), b"std-dll").unwrap();

        // Empty explicit model_dir must NOT pick up .tools/onnx model/tokenizer.
        let empty_dir = TempDir::new().unwrap();
        let empty_sel = EmbedderSelection {
            kind: EmbedderKind::Auto,
            offline: false,
            onnx: OnnxEmbedderConfig {
                model_dir: Some(empty_dir.path().to_path_buf()),
                ..OnnxEmbedderConfig::default()
            },
        };
        let p_empty = probe_embedder_with_opts(Some(ws.path()), &empty_sel, false);
        assert!(!p_empty.onnx_assets_ready);
        assert!(p_empty.model_path.is_none());
        assert!(p_empty.tokenizer_path.is_none());
        assert_eq!(p_empty.searched_model_dirs.len(), 1);
        assert!(p_empty.ort_dylib_path.is_some());

        // Partial explicit model_dir (model_quantized.onnx only) must NOT borrow .tools/onnx tokenizer.json.
        let partial_dir = TempDir::new().unwrap();
        std::fs::write(partial_dir.path().join("model_quantized.onnx"), b"quant").unwrap();
        let partial_sel = EmbedderSelection {
            kind: EmbedderKind::Auto,
            offline: false,
            onnx: OnnxEmbedderConfig {
                model_dir: Some(partial_dir.path().to_path_buf()),
                ..OnnxEmbedderConfig::default()
            },
        };
        let p_partial = probe_embedder_with_opts(Some(ws.path()), &partial_sel, false);
        assert!(!p_partial.onnx_assets_ready);
        assert!(p_partial
            .model_path
            .as_deref()
            .unwrap()
            .contains("model_quantized.onnx"));
        assert!(p_partial.tokenizer_path.is_none());
    }

    #[cfg(feature = "onnx-embed")]
    #[test]
    fn onnx_resolve_files_accepts_root_model_quantized_onnx() {
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let model = dir.path().join("model_quantized.onnx");
        let tok = dir.path().join("tokenizer.json");
        let dll = dir.path().join(ort_dylib_filename());
        std::fs::write(&model, b"q").unwrap();
        std::fs::write(&tok, b"{}").unwrap();
        std::fs::write(&dll, b"d").unwrap();

        let (got_model, got_tok, got_dll) = OnnxEmbedder::resolve_files(&OnnxEmbedderConfig {
            model_dir: Some(dir.path().to_path_buf()),
            ort_dylib_path: Some(dll.clone()),
            ..OnnxEmbedderConfig::default()
        })
        .unwrap();
        assert_eq!(got_model, model);
        assert_eq!(got_tok, tok);
        assert_eq!(got_dll, dll);
    }

    #[test]
    fn is_windows_system32_ort_path_matches_case_insensitively_and_skips_local_tools() {
        assert!(is_windows_system32_ort_path(
            Path::new(r"C:\Windows\System32\onnxruntime.dll"),
            Some(r"C:\Windows")
        ));
        assert!(is_windows_system32_ort_path(
            Path::new("c:/windows/system32/ONNXRUNTIME.DLL"),
            Some(r"C:\Windows")
        ));
        assert!(is_windows_system32_ort_path(
            Path::new(r"\\?\C:\Windows\System32\onnxruntime.dll"),
            Some(r"C:\Windows")
        ));
        assert!(!is_windows_system32_ort_path(
            Path::new(r"D:\Dev\suiai\.tools\onnx\onnxruntime.dll"),
            Some(r"C:\Windows")
        ));
    }
}
