use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("could not auto-detect rusty-ai workspace root (set RUSTY_AI_ROOT or run inside workspace)")]
    WorkspaceRootNotFound,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Wrapper for values loaded from `.env` so secret material is never printed
/// by `Debug` or `Display`.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretValue(String);

impl SecretValue {
    pub fn new(value: String) -> Self {
        Self(value)
    }

    /// Expose the raw value strictly for non-secret config path extraction.
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for SecretValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

impl fmt::Display for SecretValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

/// Key-value loader for `.env` with `RUSTY_AI_*` -> `SUIAI_*` -> unprefixed fallback.
/// `Debug` prints only key names, never values.
#[derive(Clone, Default)]
pub struct EnvStore {
    file_values: BTreeMap<String, SecretValue>,
    file_exists: bool,
}

impl fmt::Debug for EnvStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys: Vec<&str> = self.file_values.keys().map(String::as_str).collect();
        f.debug_struct("EnvStore")
            .field("file_exists", &self.file_exists)
            .field("keys", &keys)
            .finish()
    }
}

impl EnvStore {
    pub fn load(env_path: &Path) -> Result<Self, ConfigError> {
        if !env_path.is_file() {
            return Ok(Self {
                file_values: BTreeMap::new(),
                file_exists: false,
            });
        }
        let content = fs::read_to_string(env_path)?;
        let mut store = Self::from_str_content(&content);
        store.file_exists = true;
        Ok(store)
    }

    pub fn from_str_content(content: &str) -> Self {
        let mut file_values = BTreeMap::new();
        for raw_line in content.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let line = trimmed.strip_prefix("export ").map(str::trim).unwrap_or(trimmed);
            let Some((raw_key, raw_val)) = line.split_once('=') else {
                continue;
            };
            let key = raw_key.trim();
            if !is_valid_env_key(key) {
                continue;
            }
            let mut val = raw_val.trim();
            if val.len() >= 2
                && ((val.starts_with('"') && val.ends_with('"'))
                    || (val.starts_with('\'') && val.ends_with('\'')))
            {
                val = &val[1..val.len() - 1];
            }
            file_values.insert(key.to_owned(), SecretValue::new(val.to_owned()));
        }
        Self {
            file_values,
            file_exists: false,
        }
    }

    pub fn env_file_exists(&self) -> bool {
        self.file_exists
    }

    pub fn keys(&self) -> Vec<&str> {
        self.file_values.keys().map(String::as_str).collect()
    }

    pub fn get_raw(&self, key: &str) -> Option<String> {
        if let Ok(val) = std::env::var(key) {
            if !val.is_empty() {
                return Some(val);
            }
        }
        self.file_values
            .get(key)
            .map(SecretValue::expose)
            .filter(|v| !v.is_empty())
            .map(str::to_owned)
    }

    pub fn get_prefixed(&self, base: &str) -> Option<String> {
        let primary = format!("RUSTY_AI_{base}");
        let legacy = format!("SUIAI_{base}");
        self.get_raw(&primary)
            .or_else(|| self.get_raw(&legacy))
            .or_else(|| self.get_raw(base))
    }

    pub fn get_prefixed_with_proc_env(
        &self,
        base: &str,
        proc_env: &BTreeMap<String, String>,
    ) -> Option<String> {
        let candidates = [
            format!("RUSTY_AI_{base}"),
            format!("SUIAI_{base}"),
            base.to_owned(),
        ];
        for key in &candidates {
            if let Some(val) = proc_env.get(key).filter(|v| !v.is_empty()) {
                return Some(val.clone());
            }
            if let Some(val) = self
                .file_values
                .get(key)
                .map(SecretValue::expose)
                .filter(|v| !v.is_empty())
            {
                return Some(val.to_owned());
            }
        }
        None
    }

    pub fn get_with_fallback(&self, primary: &str, legacy: &str) -> Option<String> {
        self.get_raw(primary).or_else(|| self.get_raw(legacy))
    }
}

fn is_valid_env_key(key: &str) -> bool {
    let mut chars = key.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspacePaths {
    pub workspace_root: PathBuf,
    pub agent_dir: PathBuf,
    pub memory_dir: PathBuf,
    pub tools_llama_dir: PathBuf,
    pub data_dir: PathBuf,
    pub state_db: PathBuf,
    pub memory_index_db: PathBuf,
    pub runtime_json: PathBuf,
    pub crash_brake_json: PathBuf,
    pub release_manifest: PathBuf,
    pub env_file: PathBuf,
    pub pre_commit_hook: PathBuf,
}

impl WorkspacePaths {
    pub fn resolve(override_root: Option<&Path>) -> Result<Self, ConfigError> {
        let rusty_root = std::env::var("RUSTY_AI_ROOT").ok();
        let suiai_root = std::env::var("SUIAI_ROOT").ok();
        let cwd = std::env::current_dir()?;
        if let Ok(paths) = Self::resolve_with_inputs(
            override_root,
            rusty_root.as_deref(),
            suiai_root.as_deref(),
            &cwd,
        ) {
            return Ok(paths);
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                return Self::resolve_with_inputs(
                    override_root,
                    rusty_root.as_deref(),
                    suiai_root.as_deref(),
                    parent,
                );
            }
        }
        Err(ConfigError::WorkspaceRootNotFound)
    }

    /// Pure resolution helper (no process environment mutation needed in tests).
    pub fn resolve_with_inputs(
        override_root: Option<&Path>,
        rusty_root: Option<&str>,
        suiai_root: Option<&str>,
        start_dir: &Path,
    ) -> Result<Self, ConfigError> {
        let explicit = override_root
            .map(PathBuf::from)
            .or_else(|| non_empty_path(rusty_root))
            .or_else(|| non_empty_path(suiai_root));

        if let Some(root) = explicit {
            return Ok(Self::from_candidate_root(&root));
        }

        for ancestor in start_dir.ancestors() {
            if ancestor.join("agent").join("agent-release.yaml").is_file() {
                return Ok(Self::from_workspace_and_agent(
                    ancestor.to_path_buf(),
                    ancestor.join("agent"),
                ));
            }
            if ancestor.join("agent-release.yaml").is_file() {
                let ws = ancestor
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| ancestor.to_path_buf());
                return Ok(Self::from_workspace_and_agent(ws, ancestor.to_path_buf()));
            }
        }

        Err(ConfigError::WorkspaceRootNotFound)
    }

    fn from_candidate_root(root: &Path) -> Self {
        let resolved = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        if resolved.join("agent").join("agent-release.yaml").is_file() {
            Self::from_workspace_and_agent(resolved.clone(), resolved.join("agent"))
        } else if resolved.join("agent-release.yaml").is_file() {
            let ws = resolved
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| resolved.clone());
            Self::from_workspace_and_agent(ws, resolved)
        } else {
            Self::from_workspace_and_agent(resolved.clone(), resolved.join("agent"))
        }
    }

    fn from_workspace_and_agent(workspace_root: PathBuf, agent_dir: PathBuf) -> Self {
        let memory_dir = workspace_root.join("memory");
        let tools_llama_dir = workspace_root.join(".tools").join("llama.cpp");
        let data_dir = agent_dir.join("data");
        let state_db = data_dir.join("state.db");
        let memory_index_db = data_dir.join("memory-index.db");
        let runtime_json = data_dir.join("runtime.json");
        let crash_brake_json = data_dir.join("crash-brake.json");
        let release_manifest = agent_dir.join("agent-release.yaml");
        let env_file = agent_dir.join(".env");
        let pre_commit_hook = agent_dir.join(".githooks").join("pre-commit");
        Self {
            workspace_root,
            agent_dir,
            memory_dir,
            tools_llama_dir,
            data_dir,
            state_db,
            memory_index_db,
            runtime_json,
            crash_brake_json,
            release_manifest,
            env_file,
            pre_commit_hook,
        }
    }

    /// Apply optional path overrides from `EnvStore` (`MEMORY_REPO_PATH`, `MEMORY_INDEX_DB`).
    pub fn with_env(mut self, env: &EnvStore) -> Self {
        if let Some(mem_raw) = env.get_prefixed("MEMORY_REPO_PATH") {
            let candidate = resolve_relative(&mem_raw, &self.agent_dir);
            self.memory_dir = candidate;
        }
        if let Some(idx_raw) = env.get_prefixed("MEMORY_INDEX_DB") {
            let candidate = resolve_relative(&idx_raw, &self.agent_dir);
            self.memory_index_db = candidate;
        }
        self
    }

    pub fn llama_server_binary_name() -> &'static str {
        if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        }
    }

    pub fn strata_binary_name() -> &'static str {
        if cfg!(windows) {
            "strata.exe"
        } else {
            "strata"
        }
    }

    pub fn find_llama_server(&self, env: &EnvStore) -> Option<PathBuf> {
        if let Some(raw_bin) = env.get_prefixed("LLAMA_SERVER_BIN") {
            let path = resolve_relative(&raw_bin, &self.agent_dir);
            if path.is_file() {
                return Some(path);
            }
        }
        let local_tool = self.tools_llama_dir.join(Self::llama_server_binary_name());
        if local_tool.is_file() {
            return Some(local_tool);
        }
        which::which("llama-server").ok()
    }

    pub fn find_strata(&self, env: &EnvStore) -> Option<PathBuf> {
        let mut fallback_candidates = Vec::new();
        if cfg!(windows) {
            if let Some(local_app_data) = env.get_raw("LOCALAPPDATA") {
                let strata_root = PathBuf::from(local_app_data).join("Strata");
                fallback_candidates.push(
                    strata_root
                        .join("terminal")
                        .join("current")
                        .join("bin")
                        .join("strata.cmd"),
                );
                fallback_candidates.push(strata_root.join(Self::strata_binary_name()));
            }
            if let Some(user_profile) = env.get_raw("USERPROFILE") {
                fallback_candidates.push(
                    PathBuf::from(user_profile)
                        .join(".local")
                        .join("bin")
                        .join(Self::strata_binary_name()),
                );
            }
        }
        self.find_strata_with_fallbacks(env, &fallback_candidates)
    }

    pub fn find_strata_with_fallbacks(
        &self,
        env: &EnvStore,
        fallback_candidates: &[PathBuf],
    ) -> Option<PathBuf> {
        self.find_strata_with_lookup(env, || which::which("strata").ok(), fallback_candidates)
    }

    fn find_strata_with_lookup(
        &self,
        env: &EnvStore,
        lookup_on_path: impl FnOnce() -> Option<PathBuf>,
        fallback_candidates: &[PathBuf],
    ) -> Option<PathBuf> {
        if let Some(raw_bin) = env.get_prefixed("STRATA_BIN") {
            let path = resolve_relative(&raw_bin, &self.agent_dir);
            if path.is_file() {
                return Some(path);
            }
        }
        if let Some(found) = lookup_on_path() {
            return Some(found);
        }
        for candidate in fallback_candidates {
            if candidate.is_file() {
                return Some(candidate.canonicalize().unwrap_or_else(|_| candidate.clone()));
            }
        }
        None
    }

    pub fn find_inference_binary(
        &self,
        backend: crate::release::InferenceBackend,
        env: &EnvStore,
    ) -> Option<PathBuf> {
        match backend {
            crate::release::InferenceBackend::LlamaServer => self.find_llama_server(env),
            crate::release::InferenceBackend::Strata => self.find_strata(env),
            crate::release::InferenceBackend::External => None,
        }
    }
}

fn non_empty_path(raw: Option<&str>) -> Option<PathBuf> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

pub fn resolve_relative(raw: &str, base: &Path) -> PathBuf {
    let path = PathBuf::from(raw.trim());
    let joined = if path.is_absolute() {
        path
    } else {
        base.join(path)
    };
    joined.canonicalize().unwrap_or(joined)
}

/// Strip Windows verbatim path prefixes (`\\?\` and `\\?\UNC\`) for clean display.
pub fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    if let Some(s) = path.to_str() {
        if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{unc}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path.to_path_buf()
}

/// Format a path for CLI/JSON display without Windows verbatim `\\?\` prefixes.
pub fn display_path(path: &Path) -> String {
    strip_verbatim_prefix(path).display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn env_store_redacts_values_and_parses_lines() {
        let fake_val = ["super", "secret", "value"].join("-");
        let raw = format!(
            "# comment\n\nexport RUSTY_AI_TOKEN=\"{fake_val}\"\nSUIAI_TOKEN='legacy'\nEMPTY=\nINVALID-KEY=1\n"
        );
        let store = EnvStore::from_str_content(&raw);
        let dbg = format!("{store:?}");
        assert!(!dbg.contains(&fake_val), "Debug leaked secret value: {dbg}");
        assert!(!dbg.contains("legacy"), "Debug leaked legacy value: {dbg}");
        assert!(dbg.contains("RUSTY_AI_TOKEN"));
        assert!(dbg.contains("SUIAI_TOKEN"));
        assert_eq!(store.keys(), vec!["EMPTY", "RUSTY_AI_TOKEN", "SUIAI_TOKEN"]);

        let sv = SecretValue::new(fake_val.clone());
        assert_eq!(format!("{sv:?}"), "<redacted>");
        assert_eq!(format!("{sv}"), "<redacted>");
        assert_eq!(sv.expose(), fake_val);
    }

    #[test]
    fn env_store_prefers_rusty_ai_then_suiai_then_unprefixed() {
        let store = EnvStore::from_str_content(
            "RUSTY_AI_FOO=from_rusty_file\nSUIAI_FOO=from_suiai_file\nFOO=from_plain_file\nSUIAI_BAR=bar_suiai\nBAZ=baz_plain\n",
        );
        let empty_proc = BTreeMap::new();
        assert_eq!(
            store.get_prefixed_with_proc_env("FOO", &empty_proc).as_deref(),
            Some("from_rusty_file")
        );
        assert_eq!(
            store.get_prefixed_with_proc_env("BAR", &empty_proc).as_deref(),
            Some("bar_suiai")
        );
        assert_eq!(
            store.get_prefixed_with_proc_env("BAZ", &empty_proc).as_deref(),
            Some("baz_plain")
        );

        let mut proc_env = BTreeMap::new();
        proc_env.insert("RUSTY_AI_FOO".to_owned(), "from_rusty_proc".to_owned());
        proc_env.insert("SUIAI_BAR".to_owned(), "from_suiai_proc".to_owned());
        assert_eq!(
            store.get_prefixed_with_proc_env("FOO", &proc_env).as_deref(),
            Some("from_rusty_proc")
        );
        assert_eq!(
            store.get_prefixed_with_proc_env("BAR", &proc_env).as_deref(),
            Some("from_suiai_proc")
        );
    }

    #[test]
    fn workspace_paths_resolution_precedence() {
        let temp = TempDir::new().unwrap();
        let ws = temp.path().join("ws");
        let agent = ws.join("agent");
        let nested = agent.join("crates").join("rusty-ai-core");
        fs::create_dir_all(&nested).unwrap();
        fs::write(agent.join("agent-release.yaml"), "schema_version: 1\n").unwrap();

        // Auto-detect from nested dir inside agent/
        let detected = WorkspacePaths::resolve_with_inputs(None, None, None, &nested).unwrap();
        assert_eq!(detected.workspace_root, ws);
        assert_eq!(detected.agent_dir, agent);
        assert_eq!(detected.memory_dir, ws.join("memory"));
        assert_eq!(detected.state_db, agent.join("data").join("state.db"));
        assert_eq!(detected.memory_index_db, agent.join("data").join("memory-index.db"));
        assert_eq!(detected.runtime_json, agent.join("data").join("runtime.json"));
        assert_eq!(detected.crash_brake_json, agent.join("data").join("crash-brake.json"));
        assert_eq!(
            detected.tools_llama_dir,
            ws.join(".tools").join("llama.cpp")
        );

        // Auto-detect from workspace root
        let from_ws = WorkspacePaths::resolve_with_inputs(None, None, None, &ws).unwrap();
        assert_eq!(from_ws.agent_dir, agent);

        // RUSTY_AI_ROOT wins over SUIAI_ROOT
        let alt_rusty = temp.path().join("rusty");
        let alt_suiai = temp.path().join("suiai");
        fs::create_dir_all(alt_rusty.join("agent")).unwrap();
        fs::write(alt_rusty.join("agent").join("agent-release.yaml"), "").unwrap();
        fs::create_dir_all(alt_suiai.join("agent")).unwrap();
        fs::write(alt_suiai.join("agent").join("agent-release.yaml"), "").unwrap();

        let from_env = WorkspacePaths::resolve_with_inputs(
            None,
            Some(alt_rusty.to_str().unwrap()),
            Some(alt_suiai.to_str().unwrap()),
            &nested,
        )
        .unwrap();
        assert_eq!(
            from_env.workspace_root,
            alt_rusty.canonicalize().unwrap()
        );

        // Explicit SUIAI_ROOT fallback when RUSTY_AI_ROOT is blank
        let from_legacy = WorkspacePaths::resolve_with_inputs(
            None,
            Some("  "),
            Some(alt_suiai.to_str().unwrap()),
            &nested,
        )
        .unwrap();
        assert_eq!(
            from_legacy.workspace_root,
            alt_suiai.canonicalize().unwrap()
        );

        // Pointing directly at agent/ resolves parent as workspace_root
        let from_agent_dir =
            WorkspacePaths::resolve_with_inputs(Some(&agent), None, None, temp.path()).unwrap();
        assert_eq!(from_agent_dir.agent_dir, agent.canonicalize().unwrap());
        assert_eq!(from_agent_dir.workspace_root, ws.canonicalize().unwrap());
    }

    #[test]
    fn find_llama_server_prefers_tools_dir_and_env_override() {
        let temp = TempDir::new().unwrap();
        let ws = temp.path();
        let agent = ws.join("agent");
        let tools_dir = ws.join(".tools").join("llama.cpp");
        fs::create_dir_all(&agent).unwrap();
        fs::create_dir_all(&tools_dir).unwrap();
        fs::write(agent.join("agent-release.yaml"), "").unwrap();
        let bin_path = tools_dir.join(WorkspacePaths::llama_server_binary_name());
        fs::write(&bin_path, b"stub").unwrap();

        let paths = WorkspacePaths::resolve_with_inputs(Some(ws), None, None, ws).unwrap();
        let env = EnvStore::default();
        assert_eq!(
            paths.find_llama_server(&env),
            Some(bin_path.canonicalize().unwrap())
        );

        let custom_bin = temp.path().join("custom-llama-server.exe");
        fs::write(&custom_bin, b"custom").unwrap();
        let override_env = EnvStore::from_str_content(&format!(
            "RUSTY_AI_LLAMA_SERVER_BIN={}\n",
            custom_bin.display()
        ));
        assert_eq!(
            paths.find_llama_server(&override_env),
            Some(custom_bin.canonicalize().unwrap())
        );
    }

    #[test]
    fn find_strata_checks_env_override_and_fallbacks() {
        let temp = TempDir::new().unwrap();
        let ws = temp.path();
        let agent = ws.join("agent");
        fs::create_dir_all(&agent).unwrap();
        fs::write(agent.join("agent-release.yaml"), "").unwrap();

        let paths = WorkspacePaths::resolve_with_inputs(Some(ws), None, None, ws).unwrap();
        let custom_bin = temp.path().join("custom-strata.exe");
        fs::write(&custom_bin, b"strata").unwrap();

        let env_rusty = EnvStore::from_str_content(&format!(
            "RUSTY_AI_STRATA_BIN={}\n",
            custom_bin.display()
        ));
        assert_eq!(
            paths.find_strata(&env_rusty),
            Some(custom_bin.canonicalize().unwrap())
        );
        assert_eq!(
            paths.find_inference_binary(crate::release::InferenceBackend::Strata, &env_rusty),
            Some(custom_bin.canonicalize().unwrap())
        );
        assert_eq!(
            paths.find_inference_binary(crate::release::InferenceBackend::External, &env_rusty),
            None
        );

        let fallback_bin = temp.path().join("local-bin").join("strata.exe");
        fs::create_dir_all(fallback_bin.parent().unwrap()).unwrap();
        fs::write(&fallback_bin, b"strata").unwrap();
        let empty_env = EnvStore::default();
        assert_eq!(
            paths.find_strata_with_lookup(&empty_env, || None, std::slice::from_ref(&fallback_bin)),
            Some(fallback_bin.canonicalize().unwrap())
        );

        let cmd_fallback = temp
            .path()
            .join("Strata")
            .join("terminal")
            .join("current")
            .join("bin")
            .join("strata.cmd");
        fs::create_dir_all(cmd_fallback.parent().unwrap()).unwrap();
        fs::write(&cmd_fallback, b"@echo off\n").unwrap();
        assert_eq!(
            paths.find_strata_with_lookup(&empty_env, || None, &[cmd_fallback.clone(), fallback_bin]),
            Some(cmd_fallback.canonicalize().unwrap())
        );
    }

    #[test]
    fn strip_verbatim_prefix_handles_drive_unc_and_regular_paths() {
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\D:\Dev\suiai\agent")),
            PathBuf::from(r"D:\Dev\suiai\agent")
        );
        assert_eq!(
            display_path(Path::new(r"\\?\UNC\server\share\file.gguf")),
            r"\\server\share\file.gguf"
        );
        assert_eq!(
            display_path(Path::new(r"D:\Dev\suiai\agent")),
            r"D:\Dev\suiai\agent"
        );
        assert_eq!(display_path(Path::new("/home/user/agent")), "/home/user/agent");
    }

    #[test]
    fn with_env_overrides_memory_index_db_with_prefixed_fallback() {
        let temp = TempDir::new().unwrap();
        let ws = temp.path();
        let agent = ws.join("agent");
        fs::create_dir_all(&agent).unwrap();
        fs::write(agent.join("agent-release.yaml"), "").unwrap();

        let base = WorkspacePaths::resolve_with_inputs(Some(ws), None, None, ws).unwrap();
        let env_plain = EnvStore::from_str_content("MEMORY_INDEX_DB=logs/custom.db\n");
        let applied_plain = base.clone().with_env(&env_plain);
        assert_eq!(
            strip_verbatim_prefix(&applied_plain.memory_index_db),
            agent.join("logs").join("custom.db")
        );

        let env_prefixed = EnvStore::from_str_content(
            "RUSTY_AI_MEMORY_INDEX_DB=data/preferred.db\nMEMORY_INDEX_DB=logs/custom.db\n",
        );
        let applied_prefixed = base.with_env(&env_prefixed);
        assert_eq!(
            strip_verbatim_prefix(&applied_prefixed.memory_index_db),
            agent.join("data").join("preferred.db")
        );
    }
}
