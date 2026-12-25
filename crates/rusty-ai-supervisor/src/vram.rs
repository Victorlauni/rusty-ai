use rusty_ai_core::release::{InferenceConfig, VramTier};
use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuVramInfo {
    pub name: String,
    pub total_mib: u64,
    pub used_mib: u64,
    pub free_mib: u64,
    pub driver_version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramStatus {
    Loaded,
    Ok,
    Warn,
    BelowMin,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramStatusSummary {
    pub status: VramStatus,
    pub label: String,
    pub cold_start_tier: Option<VramTier>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramGateOutcome {
    pub free_mib: u64,
    pub warn_threshold_mib: u64,
    pub min_threshold_mib: u64,
    pub tier: VramTier,
    pub allowed: bool,
    pub tight_override_used: bool,
    pub message: String,
}

pub fn parse_nvidia_smi_csv(stdout: &str) -> Option<GpuVramInfo> {
    let first = stdout.lines().map(str::trim).find(|l| !l.is_empty())?;
    let parts: Vec<&str> = first.split(',').map(str::trim).collect();
    if parts.len() < 4 {
        return None;
    }
    let parse_u64 = |s: &str| -> u64 {
        s.chars()
            .filter(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse()
            .unwrap_or(0)
    };
    let driver_version = parts.get(4).copied().unwrap_or("unknown").to_owned();
    Some(GpuVramInfo {
        name: parts[0].to_owned(),
        total_mib: parse_u64(parts[1]),
        used_mib: parse_u64(parts[2]),
        free_mib: parse_u64(parts[3]),
        driver_version,
    })
}

pub fn query_gpu_vram() -> Option<GpuVramInfo> {
    let smi = which::which("nvidia-smi").ok()?;
    let output = Command::new(smi)
        .args([
            "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_nvidia_smi_csv(&String::from_utf8_lossy(&output.stdout))
}

pub fn classify_vram_status(
    gpu: &GpuVramInfo,
    inference: &InferenceConfig,
    inference_running_and_healthy: bool,
) -> VramStatusSummary {
    if inference_running_and_healthy {
        return VramStatusSummary {
            status: VramStatus::Loaded,
            label: "loaded (model active)".to_owned(),
            cold_start_tier: None,
        };
    }
    let tier = inference.evaluate_vram(gpu.free_mib);
    let (status, label) = match tier {
        VramTier::Ok => (VramStatus::Ok, "ok (cold-start ready)"),
        VramTier::Warn => (VramStatus::Warn, "warn (cold-start tight)"),
        VramTier::BelowMin => (VramStatus::BelowMin, "below_min (cold-start blocked)"),
    };
    VramStatusSummary {
        status,
        label: label.to_owned(),
        cold_start_tier: Some(tier),
    }
}

pub fn evaluate_vram_gate(
    free_mib: u64,
    inference: &InferenceConfig,
    allow_tight_vram: bool,
) -> VramGateOutcome {
    let warn_threshold_mib = inference.effective_warn_vram_mib();
    let min_threshold_mib = inference.min_free_vram_mib;
    let tier = inference.evaluate_vram(free_mib);
    match tier {
        VramTier::Ok => VramGateOutcome {
            free_mib,
            warn_threshold_mib,
            min_threshold_mib,
            tier,
            allowed: true,
            tight_override_used: false,
            message: format!(
                "VRAM OK: {free_mib} MiB free (warn>={warn_threshold_mib}, min>={min_threshold_mib})"
            ),
        },
        VramTier::Warn => VramGateOutcome {
            free_mib,
            warn_threshold_mib,
            min_threshold_mib,
            tier,
            allowed: true,
            tight_override_used: false,
            message: format!(
                "WARNING: VRAM tight: {free_mib} MiB free is between min {min_threshold_mib} MiB and warn {warn_threshold_mib} MiB; proceeding"
            ),
        },
        VramTier::BelowMin => {
            if allow_tight_vram {
                VramGateOutcome {
                    free_mib,
                    warn_threshold_mib,
                    min_threshold_mib,
                    tier,
                    allowed: true,
                    tight_override_used: true,
                    message: format!(
                        "WARNING: VRAM {free_mib} MiB is below min {min_threshold_mib} MiB; proceeding due to --allow-tight-vram"
                    ),
                }
            } else {
                VramGateOutcome {
                    free_mib,
                    warn_threshold_mib,
                    min_threshold_mib,
                    tier,
                    allowed: false,
                    tight_override_used: false,
                    message: format!(
                        "VRAM gate refused launch: {free_mib} MiB free < min {min_threshold_mib} MiB (pass --allow-tight-vram to override)"
                    ),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_inference(warn: u64, min: u64) -> InferenceConfig {
        InferenceConfig {
            runtime: "llama-server".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 8080,
            model_alias: "m".to_owned(),
            base_model_repo: "r".to_owned(),
            base_model_path: "models/m.gguf".to_owned(),
            base_model_sha256: "0".repeat(64),
            vram_budget_mib: 10500,
            warn_free_vram_mib: warn,
            min_free_vram_mib: min,
            ctx_size: 16384,
            cache_type_k: "q8_0".to_owned(),
            cache_type_v: "q8_0".to_owned(),
            flash_attn: "on".to_owned(),
            n_gpu_layers: 999,
            jinja: true,
            no_mmap: true,
        }
    }

    #[test]
    fn parses_nvidia_smi_csv() {
        let info = parse_nvidia_smi_csv("NVIDIA GeForce RTX 4070 Ti, 12282, 2475, 9520, 621.47\n")
            .unwrap();
        assert_eq!(info.name, "NVIDIA GeForce RTX 4070 Ti");
        assert_eq!(info.total_mib, 12282);
        assert_eq!(info.used_mib, 2475);
        assert_eq!(info.free_mib, 9520);
        assert_eq!(info.driver_version, "621.47");
        assert!(parse_nvidia_smi_csv("bad").is_none());
    }

    #[test]
    fn evaluates_two_tier_vram_gate() {
        let inf = test_inference(9000, 8200);

        let ok = evaluate_vram_gate(9500, &inf, false);
        assert_eq!(ok.tier, VramTier::Ok);
        assert!(ok.allowed);
        assert!(!ok.tight_override_used);

        let warn = evaluate_vram_gate(8600, &inf, false);
        assert_eq!(warn.tier, VramTier::Warn);
        assert!(warn.allowed);
        assert!(!warn.tight_override_used);

        let blocked = evaluate_vram_gate(8000, &inf, false);
        assert_eq!(blocked.tier, VramTier::BelowMin);
        assert!(!blocked.allowed);
        assert!(!blocked.tight_override_used);

        let overridden = evaluate_vram_gate(8000, &inf, true);
        assert_eq!(overridden.tier, VramTier::BelowMin);
        assert!(overridden.allowed);
        assert!(overridden.tight_override_used);
    }

    #[test]
    fn classifies_vram_status_running_vs_stopped() {
        let inf = test_inference(9000, 8200);
        let low_free_gpu = GpuVramInfo {
            name: "RTX 4070 Ti".to_owned(),
            total_mib: 12282,
            used_mib: 10282,
            free_mib: 2000,
            driver_version: "621.47".to_owned(),
        };

        let active = classify_vram_status(&low_free_gpu, &inf, true);
        assert_eq!(active.status, VramStatus::Loaded);
        assert_eq!(active.label, "loaded (model active)");
        assert_eq!(active.cold_start_tier, None);

        let stopped_low = classify_vram_status(&low_free_gpu, &inf, false);
        assert_eq!(stopped_low.status, VramStatus::BelowMin);
        assert_eq!(stopped_low.cold_start_tier, Some(VramTier::BelowMin));

        let warn_gpu = GpuVramInfo {
            free_mib: 8600,
            used_mib: 3682,
            ..low_free_gpu.clone()
        };
        let stopped_warn = classify_vram_status(&warn_gpu, &inf, false);
        assert_eq!(stopped_warn.status, VramStatus::Warn);
        assert_eq!(stopped_warn.cold_start_tier, Some(VramTier::Warn));

        let ok_gpu = GpuVramInfo {
            free_mib: 9500,
            used_mib: 2782,
            ..low_free_gpu
        };
        let stopped_ok = classify_vram_status(&ok_gpu, &inf, false);
        assert_eq!(stopped_ok.status, VramStatus::Ok);
        assert_eq!(stopped_ok.cold_start_tier, Some(VramTier::Ok));
    }
}
