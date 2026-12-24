use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const DEFAULT_WARN_FREE_VRAM_MIB: u64 = 9000;
pub const DEFAULT_MIN_FREE_VRAM_MIB: u64 = 8200;

fn default_warn_free_vram_mib() -> u64 {
    DEFAULT_WARN_FREE_VRAM_MIB
}

fn default_min_free_vram_mib() -> u64 {
    DEFAULT_MIN_FREE_VRAM_MIB
}

#[derive(Debug, Error)]
pub enum ReleaseError {
    #[error("failed to read release manifest or artifact '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse release manifest YAML: {0}")]
    Yaml(#[from] serde_yaml::Error),
    #[error("invalid release manifest: {0}")]
    Validation(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramTier {
    Ok,
    Warn,
    BelowMin,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseManifest {
    pub schema_version: u32,
    pub release_id: String,
    pub status: String,
    pub inference: InferenceConfig,
    pub adapter: AdapterConfig,
    pub prompts: PromptsConfig,
    #[serde(default)]
    pub skills: Vec<PinnedFile>,
    pub memory: MemoryConfig,
    #[serde(default)]
    pub datasets: Option<DatasetsConfig>,
    #[serde(default)]
    pub eval_gate: Option<EvalGateConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceConfig {
    pub runtime: String,
    pub host: String,
    pub port: u16,
    pub model_alias: String,
    pub base_model_repo: String,
    pub base_model_path: String,
    pub base_model_sha256: String,
    pub vram_budget_mib: u64,
    #[serde(default = "default_warn_free_vram_mib")]
    pub warn_free_vram_mib: u64,
    #[serde(default = "default_min_free_vram_mib")]
    pub min_free_vram_mib: u64,
    pub ctx_size: u32,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub flash_attn: String,
    pub n_gpu_layers: i32,
    #[serde(default)]
    pub jinja: bool,
    #[serde(default)]
    pub no_mmap: bool,
}

impl InferenceConfig {
    pub fn effective_warn_vram_mib(&self) -> u64 {
        self.warn_free_vram_mib.max(self.min_free_vram_mib)
    }

    pub fn evaluate_vram(&self, free_mib: u64) -> VramTier {
        let effective_warn = self.effective_warn_vram_mib();
        if free_mib >= effective_warn {
            VramTier::Ok
        } else if free_mib >= self.min_free_vram_mib {
            VramTier::Warn
        } else {
            VramTier::BelowMin
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterConfig {
    pub enabled: bool,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    pub scale: f64,
    #[serde(default)]
    pub training_run_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptsConfig {
    pub system_prompt_path: String,
    pub system_prompt_sha256: String,
    pub reflection_prompt_path: String,
    pub reflection_prompt_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinnedFile {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConfig {
    pub repo_path: String,
    pub git_object_format: String,
    pub commit_sha: String,
    pub embed_model: String,
    pub embed_device: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetsConfig {
    pub sft_dvc: String,
    pub dpo_dvc: String,
    pub dvc_remote: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalGateConfig {
    pub suite: String,
    pub min_pass_rate: f64,
    #[serde(default)]
    pub last_run_id: Option<String>,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HashVerification {
    pub path: PathBuf,
    pub expected_sha256: String,
    pub actual_sha256: String,
    pub size_bytes: u64,
    pub matched: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactCheck {
    pub name: String,
    pub path: PathBuf,
    pub exists: bool,
    pub expected_sha256: Option<String>,
    pub actual_sha256: Option<String>,
    pub size_bytes: Option<u64>,
    pub status: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactVerificationReport {
    pub ok: bool,
    pub checks: Vec<ArtifactCheck>,
}

impl ReleaseManifest {
    pub fn load(path: &Path) -> Result<Self, ReleaseError> {
        let content = fs::read_to_string(path).map_err(|source| ReleaseError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_yaml_str(&content)
    }

    pub fn from_yaml_str(content: &str) -> Result<Self, ReleaseError> {
        let manifest: Self = serde_yaml::from_str(content)?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<(), ReleaseError> {
        if self.schema_version < 1 {
            return Err(ReleaseError::Validation(format!(
                "schema_version must be >= 1, got {}",
                self.schema_version
            )));
        }
        if self.release_id.trim().is_empty() {
            return Err(ReleaseError::Validation(
                "release_id must not be empty".to_owned(),
            ));
        }
        if self.inference.base_model_path.trim().is_empty() {
            return Err(ReleaseError::Validation(
                "inference.base_model_path must not be empty".to_owned(),
            ));
        }
        if !is_valid_sha256_hex(&self.inference.base_model_sha256) {
            return Err(ReleaseError::Validation(
                "inference.base_model_sha256 must be a 64-character hex digest".to_owned(),
            ));
        }
        if self.adapter.enabled {
            let path = self.adapter.path.as_deref().unwrap_or("").trim();
            if path.is_empty() {
                return Err(ReleaseError::Validation(
                    "adapter.path is required when adapter.enabled is true".to_owned(),
                ));
            }
            let sha = self.adapter.sha256.as_deref().unwrap_or("");
            if !is_valid_sha256_hex(sha) {
                return Err(ReleaseError::Validation(
                    "adapter.sha256 must be a 64-character hex digest when adapter.enabled is true"
                        .to_owned(),
                ));
            }
        } else if let Some(sha) = self.adapter.sha256.as_deref().filter(|s| !s.is_empty()) {
            if !is_valid_sha256_hex(sha) {
                return Err(ReleaseError::Validation(
                    "adapter.sha256 must be a 64-character hex digest if provided".to_owned(),
                ));
            }
        }
        Ok(())
    }

    pub fn verify_artifacts(&self, agent_dir: &Path, skip_hash: bool) -> ArtifactVerificationReport {
        let mut checks = Vec::new();
        let mut all_ok = true;

        let base_path = resolve_artifact_path(agent_dir, &self.inference.base_model_path);
        let base_check = verify_single_artifact(
            "base_model",
            &base_path,
            Some(&self.inference.base_model_sha256),
            skip_hash,
        );
        if base_check.status == "fail" {
            all_ok = false;
        }
        checks.push(base_check);

        if self.adapter.enabled || self.adapter.path.as_deref().is_some_and(|p| !p.trim().is_empty()) {
            let adapter_rel = self.adapter.path.as_deref().unwrap_or("");
            let adapter_path = resolve_artifact_path(agent_dir, adapter_rel);
            let adapter_check = verify_single_artifact(
                "adapter",
                &adapter_path,
                self.adapter.sha256.as_deref(),
                skip_hash,
            );
            if adapter_check.status == "fail" {
                all_ok = false;
            }
            checks.push(adapter_check);
        }

        ArtifactVerificationReport { ok: all_ok, checks }
    }
}

fn resolve_artifact_path(agent_dir: &Path, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw.trim());
    if p.is_absolute() {
        p
    } else {
        agent_dir.join(p)
    }
}

fn verify_single_artifact(
    name: &str,
    path: &Path,
    expected_sha: Option<&str>,
    skip_hash: bool,
) -> ArtifactCheck {
    if !path.is_file() {
        return ArtifactCheck {
            name: name.to_owned(),
            path: path.to_path_buf(),
            exists: false,
            expected_sha256: expected_sha.map(str::to_ascii_lowercase),
            actual_sha256: None,
            size_bytes: None,
            status: "fail".to_owned(),
            detail: "artifact file missing".to_owned(),
        };
    }

    let size_meta = fs::metadata(path).map(|m| m.len()).ok();
    if skip_hash {
        return ArtifactCheck {
            name: name.to_owned(),
            path: path.to_path_buf(),
            exists: true,
            expected_sha256: expected_sha.map(str::to_ascii_lowercase),
            actual_sha256: None,
            size_bytes: size_meta,
            status: "ok".to_owned(),
            detail: "exists (SHA-256 skipped)".to_owned(),
        };
    }

    let Some(expected) = expected_sha.filter(|s| !s.is_empty()) else {
        return match sha256_file(path) {
            Ok((actual, size_bytes)) => ArtifactCheck {
                name: name.to_owned(),
                path: path.to_path_buf(),
                exists: true,
                expected_sha256: None,
                actual_sha256: Some(actual),
                size_bytes: Some(size_bytes),
                status: "warn".to_owned(),
                detail: "no expected SHA-256 pinned".to_owned(),
            },
            Err(err) => ArtifactCheck {
                name: name.to_owned(),
                path: path.to_path_buf(),
                exists: true,
                expected_sha256: None,
                actual_sha256: None,
                size_bytes: size_meta,
                status: "fail".to_owned(),
                detail: err.to_string(),
            },
        };
    };

    match verify_file_sha256(path, expected) {
        Ok(res) if res.matched => ArtifactCheck {
            name: name.to_owned(),
            path: res.path,
            exists: true,
            expected_sha256: Some(res.expected_sha256),
            actual_sha256: Some(res.actual_sha256),
            size_bytes: Some(res.size_bytes),
            status: "ok".to_owned(),
            detail: format!("SHA-256 verified ({} bytes)", res.size_bytes),
        },
        Ok(res) => ArtifactCheck {
            name: name.to_owned(),
            path: res.path,
            exists: true,
            expected_sha256: Some(res.expected_sha256.clone()),
            actual_sha256: Some(res.actual_sha256.clone()),
            size_bytes: Some(res.size_bytes),
            status: "fail".to_owned(),
            detail: format!(
                "SHA-256 mismatch (expected {}, got {})",
                res.expected_sha256, res.actual_sha256
            ),
        },
        Err(err) => ArtifactCheck {
            name: name.to_owned(),
            path: path.to_path_buf(),
            exists: true,
            expected_sha256: Some(expected.to_ascii_lowercase()),
            actual_sha256: None,
            size_bytes: size_meta,
            status: "fail".to_owned(),
            detail: err.to_string(),
        },
    }
}

pub fn is_valid_sha256_hex(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn sha256_file(path: &Path) -> Result<(String, u64), ReleaseError> {
    let mut file = File::open(path).map_err(|source| ReleaseError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total: u64 = 0;
    loop {
        let read = file.read(&mut buf).map_err(|source| ReleaseError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
        total += read as u64;
    }
    Ok((hex::encode(hasher.finalize()), total))
}

pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<HashVerification, ReleaseError> {
    let (actual_sha256, size_bytes) = sha256_file(path)?;
    let expected_norm = expected_hex.trim().to_ascii_lowercase();
    let matched = actual_sha256 == expected_norm;
    Ok(HashVerification {
        path: path.to_path_buf(),
        expected_sha256: expected_norm,
        actual_sha256,
        size_bytes,
        matched,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn loads_and_validates_live_agent_release_yaml() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../agent-release.yaml");
        let manifest = ReleaseManifest::load(&manifest_path).expect("live manifest must parse");
        manifest.validate().expect("live manifest must validate");
        assert_eq!(manifest.schema_version, 1);
        assert_eq!(manifest.inference.model_alias, "Qwen3.5-9B-Q5_K_M");
        assert_eq!(manifest.inference.warn_free_vram_mib, DEFAULT_WARN_FREE_VRAM_MIB);
        // Live YAML currently sets min_free_vram_mib: 9000.
        assert_eq!(manifest.inference.min_free_vram_mib, 9000);
        assert_eq!(manifest.skills.len(), 3);
    }

    #[test]
    fn default_two_tier_vram_thresholds_and_evaluation() {
        let yaml = r#"
schema_version: 1
release_id: "test"
status: "dev"
inference:
  runtime: "llama-server"
  host: "127.0.0.1"
  port: 8080
  model_alias: "m"
  base_model_repo: "r"
  base_model_path: "models/m.gguf"
  base_model_sha256: "0000000000000000000000000000000000000000000000000000000000000000"
  vram_budget_mib: 10000
  ctx_size: 4096
  cache_type_k: "q8_0"
  cache_type_v: "q8_0"
  flash_attn: "on"
  n_gpu_layers: 999
adapter:
  enabled: false
  scale: 1.0
prompts:
  system_prompt_path: "a"
  system_prompt_sha256: "0000000000000000000000000000000000000000000000000000000000000000"
  reflection_prompt_path: "b"
  reflection_prompt_sha256: "0000000000000000000000000000000000000000000000000000000000000000"
memory:
  repo_path: "../memory"
  git_object_format: "sha256"
  commit_sha: "0000000000000000000000000000000000000000000000000000000000000000"
  embed_model: "e"
  embed_device: "cpu"
"#;
        let manifest = ReleaseManifest::from_yaml_str(yaml).unwrap();
        manifest.validate().unwrap();
        assert_eq!(manifest.inference.warn_free_vram_mib, 9000);
        assert_eq!(manifest.inference.min_free_vram_mib, 8200);
        assert_eq!(manifest.inference.evaluate_vram(9500), VramTier::Ok);
        assert_eq!(manifest.inference.evaluate_vram(9000), VramTier::Ok);
        assert_eq!(manifest.inference.evaluate_vram(8600), VramTier::Warn);
        assert_eq!(manifest.inference.evaluate_vram(8200), VramTier::Warn);
        assert_eq!(manifest.inference.evaluate_vram(8199), VramTier::BelowMin);
    }

    #[test]
    fn streaming_sha256_matches_and_detects_mismatch() {
        let temp = TempDir::new().unwrap();
        let file = temp.path().join("blob.bin");
        fs::write(&file, b"hello rusty-ai").unwrap();
        let (digest, size) = sha256_file(&file).unwrap();
        assert_eq!(size, 14);
        assert!(verify_file_sha256(&file, &digest.to_ascii_uppercase())
            .unwrap()
            .matched);
        assert!(!verify_file_sha256(&file, &"f".repeat(64)).unwrap().matched);
    }
}
