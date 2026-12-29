use rusty_ai_core::release::{
    InferenceBackend, InferenceConfig, VramTier, HIGH_CTX_QUANT_THRESHOLD,
};
use serde::{Deserialize, Serialize};
use std::process::Command;

/// Ceiling covering 12 GB class GPUs (e.g. RTX 4070 Ti reporting 12,282 MiB).
pub const TWELVE_GB_GPU_CEILING_MIB: u64 = 12_800;
/// Approximate safe usable VRAM on Windows 11 WDDM after desktop overhead (~2.5 GiB).
const WIN11_SAFE_USABLE_VRAM_MIB: u64 = 9_500;
/// Baseline weights (~6,500 MiB Qwen3.5-9B Q5_K_M) + compute/recurrent state (~900 MiB).
const BASE_MODEL_AND_OVERHEAD_MIB: u64 = 7_400;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextGuardrailOutcome {
    pub allowed: bool,
    pub estimated_total_mib: u64,
    pub estimated_kv_mib: u64,
    pub warnings: Vec<String>,
    pub error: Option<String>,
}

fn kv_half_mib_per_1k_tokens(cache_type: &str) -> u64 {
    match cache_type.trim().to_ascii_lowercase().as_str() {
        "f32" | "fp32" => 32,
        "f16" | "fp16" | "bf16" => 16,
        "q8_0" | "q8_1" => 9, // 17 MiB/1k combined across K+V; 9+9 = 18 conservative
        "q5_0" | "q5_1" => 6,
        "q4_0" | "q4_1" => 5, // 9 MiB/1k combined across K+V; 5+5 = 10 conservative
        _ => 16,              // Unknown quant: assume f16 worst-case
    }
}

fn is_full_precision_kv(cache_type: &str) -> bool {
    matches!(
        cache_type.trim().to_ascii_lowercase().as_str(),
        "f16" | "fp16" | "bf16" | "f32" | "fp32"
    )
}

fn is_q8_kv(cache_type: &str) -> bool {
    matches!(
        cache_type.trim().to_ascii_lowercase().as_str(),
        "q8_0" | "q8_1"
    )
}

fn is_known_quantized_kv(cache_type: &str) -> bool {
    matches!(
        cache_type.trim().to_ascii_lowercase().as_str(),
        "q8_0" | "q8_1" | "q5_0" | "q5_1" | "q4_0" | "q4_1"
    )
}

/// Conservative GPU footprint estimate for `Qwen3.5-9B-Q5_K_M` hybrid architecture
/// (weights + fixed recurrent/compute overhead + K/V cache across `--parallel`).
pub fn estimate_gpu_footprint_mib(inference: &InferenceConfig) -> (u64, u64) {
    let k_per_1k = kv_half_mib_per_1k_tokens(&inference.cache_type_k);
    let v_per_1k = kv_half_mib_per_1k_tokens(&inference.cache_type_v);
    let total_per_1k = match (
        inference.cache_type_k.trim().to_ascii_lowercase().as_str(),
        inference.cache_type_v.trim().to_ascii_lowercase().as_str(),
    ) {
        ("q8_0", "q8_0") => 17,
        ("q4_0", "q4_0") => 9,
        _ => k_per_1k + v_per_1k,
    };
    let k_blocks = (inference.ctx_size as u64).div_ceil(1024);
    let slots = inference.parallel.max(1) as u64;
    let kv_mib = k_blocks.saturating_mul(total_per_1k).saturating_mul(slots);
    let total_mib = BASE_MODEL_AND_OVERHEAD_MIB.saturating_add(kv_mib);
    (total_mib, kv_mib)
}

pub fn evaluate_context_vram_guardrails(
    inference: &InferenceConfig,
    total_vram_mib: Option<u64>,
    free_vram_mib: Option<u64>,
) -> ContextGuardrailOutcome {
    evaluate_context_vram_guardrails_for_platform(
        inference,
        total_vram_mib,
        free_vram_mib,
        cfg!(windows),
    )
}

pub fn evaluate_context_vram_guardrails_for_platform(
    inference: &InferenceConfig,
    total_vram_mib: Option<u64>,
    free_vram_mib: Option<u64>,
    is_windows: bool,
) -> ContextGuardrailOutcome {
    if inference.backend().unwrap_or_default() != InferenceBackend::LlamaServer {
        return ContextGuardrailOutcome {
            allowed: true,
            estimated_total_mib: 0,
            estimated_kv_mib: 0,
            warnings: Vec::new(),
            error: None,
        };
    }
    let (estimated_total_mib, estimated_kv_mib) = estimate_gpu_footprint_mib(inference);
    let mut warnings = Vec::new();

    if let Err(err) = inference.validate_context_profile() {
        return ContextGuardrailOutcome {
            allowed: false,
            estimated_total_mib,
            estimated_kv_mib,
            warnings,
            error: Some(err.to_string()),
        };
    }

    let is_12gb_class = total_vram_mib.is_some_and(|t| t <= TWELVE_GB_GPU_CEILING_MIB);
    let tight_win11 = is_windows && estimated_total_mib > WIN11_SAFE_USABLE_VRAM_MIB;
    let exceeds_budget = estimated_total_mib > inference.vram_budget_mib;
    let exceeds_free = free_vram_mib.is_some_and(|free| estimated_total_mib > free);

    if is_12gb_class && inference.ctx_size > HIGH_CTX_QUANT_THRESHOLD {
        let k = inference.cache_type_k.trim();
        let v = inference.cache_type_v.trim();
        if is_full_precision_kv(k) || is_full_precision_kv(v) {
            return ContextGuardrailOutcome {
                allowed: false,
                estimated_total_mib,
                estimated_kv_mib,
                warnings,
                error: Some(format!(
                    "unsafe context profile for <=12 GB GPU ({} MiB total): ctx_size={} with KV cache k={k}/v={v} exceeds safe VRAM budget (est. {estimated_total_mib} MiB; use q4_0 for >{HIGH_CTX_QUANT_THRESHOLD} ctx)",
                    total_vram_mib.unwrap_or_default(),
                    inference.ctx_size
                )),
            };
        }
        if !is_known_quantized_kv(k) || !is_known_quantized_kv(v) {
            return ContextGuardrailOutcome {
                allowed: false,
                estimated_total_mib,
                estimated_kv_mib,
                warnings,
                error: Some(format!(
                    "unsupported KV cache quant for <=12 GB high-context profile: ctx_size={} with k={k}/v={v} (allowed: q4_0, q4_1, q5_0, q5_1, q8_0, q8_1; est. {estimated_total_mib} MiB)",
                    inference.ctx_size
                )),
            };
        }
        if tight_win11 || exceeds_budget || exceeds_free {
            return ContextGuardrailOutcome {
                allowed: false,
                estimated_total_mib,
                estimated_kv_mib,
                warnings,
                error: Some(format!(
                    "unsafe context profile for <=12 GB GPU: ctx_size={} parallel={} with KV cache k={k}/v={v} est. {estimated_total_mib} MiB exceeds safe budget (vram_budget_mib={}, free_mib={free_vram_mib:?}, windows={is_windows}); switch to q4_0, reduce parallel, or lower ctx_size",
                    inference.ctx_size,
                    inference.parallel,
                    inference.vram_budget_mib
                )),
            };
        }
        if is_q8_kv(k) || is_q8_kv(v) {
            warnings.push(format!(
                "ctx_size={} with q8_0 KV is tight on <=12 GB VRAM (est. {estimated_total_mib} MiB)",
                inference.ctx_size
            ));
        } else {
            warnings.push(format!(
                "high-context profile ctx_size={} active (k={k}/v={v}, est. {estimated_total_mib} MiB); active per-step cap remains {}",
                inference.ctx_size,
                inference.effective_active_step_token_cap()
            ));
        }
    } else if is_12gb_class
        && inference.parallel > 1
        && (tight_win11 || exceeds_budget || exceeds_free)
    {
        return ContextGuardrailOutcome {
            allowed: false,
            estimated_total_mib,
            estimated_kv_mib,
            warnings,
            error: Some(format!(
                "unsafe multi-slot context profile for <=12 GB GPU: ctx_size={} parallel={} with KV cache k={}/v={} est. {estimated_total_mib} MiB exceeds safe budget (vram_budget_mib={}, free_mib={free_vram_mib:?}, windows={is_windows}); reduce parallel to 1 or lower ctx_size",
                inference.ctx_size,
                inference.parallel,
                inference.cache_type_k.trim(),
                inference.cache_type_v.trim(),
                inference.vram_budget_mib
            )),
        };
    }

    if is_12gb_class && inference.parallel > 1 && inference.ctx_size > 32_768 {
        warnings.push(format!(
            "parallel={} multiplies KV cache footprint at ctx_size={} (recommend parallel=1 on <=12 GB VRAM)",
            inference.parallel, inference.ctx_size
        ));
    }

    ContextGuardrailOutcome {
        allowed: true,
        estimated_total_mib,
        estimated_kv_mib,
        warnings,
        error: None,
    }
}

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
    if inference.backend().unwrap_or_default() != InferenceBackend::LlamaServer {
        return VramStatusSummary {
            status: VramStatus::Ok,
            label: "unmanaged (backend manages tiering)".to_owned(),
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
            ctx_size: 32768,
            parallel: 1,
            cache_reuse: 256,
            batch_size: 1024,
            ubatch_size: 512,
            metrics: true,
            active_step_token_cap: 16384,
            soft_compact_tokens: 8192,
            hard_reset_tokens: 12288,
            cache_type_k: "q8_0".to_owned(),
            cache_type_v: "q8_0".to_owned(),
            flash_attn: "on".to_owned(),
            n_gpu_layers: 999,
            jinja: true,
            no_mmap: true,
            startup_timeout_secs: None,
            health_path: None,
            upstream_url: None,
            allow_remote_upstream: false,
            send_chat_template_kwargs: None,
            rewrite_model_alias: None,
            strata: None,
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

    #[test]
    fn context_vram_guardrails_reject_unsafe_profiles_and_allow_safe_ones() {
        let mut inf = test_inference(9000, 8200);

        // Default 32k q8_0 on 12 GB RTX 4070 Ti (12,282 MiB, 9,500 MiB free): allowed.
        let ok_32k = evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(9_500), true);
        assert!(ok_32k.allowed, "unexpected error: {:?}", ok_32k.error);
        assert_eq!(ok_32k.estimated_kv_mib, 544);
        assert_eq!(ok_32k.estimated_total_mib, 7_944);

        // 64k q8_0 on 12 GB: allowed.
        inf.ctx_size = 65_536;
        let ok_64k = evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(9_500), true);
        assert!(ok_64k.allowed, "unexpected error: {:?}", ok_64k.error);
        assert_eq!(ok_64k.estimated_kv_mib, 1_088);

        // 128k q4_0 on 12 GB: allowed with warning.
        inf.ctx_size = 131_072;
        inf.cache_type_k = "q4_0".to_owned();
        inf.cache_type_v = "q4_0".to_owned();
        let ok_128k_q4 =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(9_500), true);
        assert!(ok_128k_q4.allowed, "unexpected error: {:?}", ok_128k_q4.error);
        assert_eq!(ok_128k_q4.estimated_kv_mib, 1_152);
        assert!(!ok_128k_q4.warnings.is_empty());

        // 128k f16 on 12 GB: rejected!
        inf.cache_type_k = "f16".to_owned();
        inf.cache_type_v = "f16".to_owned();
        let bad_128k_f16 =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(11_500), false);
        assert!(!bad_128k_f16.allowed);
        assert!(bad_128k_f16.error.as_deref().unwrap_or("").contains("q4_0"));

        // 128k f16 on 24 GB GPU: allowed (rule applies to <=12 GB GPUs).
        let ok_24gb_f16 =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(24_576), Some(22_000), false);
        assert!(ok_24gb_f16.allowed);

        // 128k q8_0 on 12 GB Windows: rejected due to WDDM spill risk (>9,500 MiB).
        inf.cache_type_k = "q8_0".to_owned();
        inf.cache_type_v = "q8_0".to_owned();
        let bad_128k_q8_win =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(9_800), true);
        assert!(!bad_128k_q8_win.allowed);
        assert_eq!(bad_128k_q8_win.estimated_kv_mib, 2_176);

        // 128k q8_0 on 12 GB Linux with plenty of free VRAM (11,200 MiB) & budget (10,500 MiB): allowed w/ warn.
        let ok_128k_q8_linux =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(11_200), false);
        assert!(ok_128k_q8_linux.allowed);
        assert!(!ok_128k_q8_linux.warnings.is_empty());

        // Unknown KV quant strings on <=12 GB high-context profile: rejected.
        inf.ctx_size = 131_072;
        inf.parallel = 1;
        for bad_quant in ["q8", "iq4_nl", "q6_k", "f64"] {
            inf.cache_type_k = bad_quant.to_owned();
            inf.cache_type_v = bad_quant.to_owned();
            let bad = evaluate_context_vram_guardrails_for_platform(
                &inf,
                Some(12_282),
                Some(11_500),
                false,
            );
            assert!(
                !bad.allowed,
                "expected unknown KV quant {bad_quant:?} to be rejected on <=12 GB 128k"
            );
        }

        // Oversized multi-slot q4_0 at 128k (parallel=4 -> 12,008 MiB): rejected.
        inf.ctx_size = 131_072;
        inf.parallel = 4;
        inf.cache_type_k = "q4_0".to_owned();
        inf.cache_type_v = "q4_0".to_owned();
        let bad_128k_q4_p4 =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(11_500), false);
        assert!(!bad_128k_q4_p4.allowed);
        assert_eq!(bad_128k_q4_p4.estimated_total_mib, 12_008);

        // Oversized multi-slot q5_0 at 128k (parallel=2 -> 10,472 MiB): rejected on Win11 (>9,500 MiB).
        inf.ctx_size = 131_072;
        inf.parallel = 2;
        inf.cache_type_k = "q5_0".to_owned();
        inf.cache_type_v = "q5_0".to_owned();
        let bad_128k_q5_p2 =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(11_500), true);
        assert!(!bad_128k_q5_p2.allowed);
        assert_eq!(bad_128k_q5_p2.estimated_total_mib, 10_472);

        // Oversized multi-slot q8_0 at 64k (ctx_size <= 65,536, parallel=4 -> 11,752 MiB): rejected.
        inf.ctx_size = 65_536;
        inf.parallel = 4;
        inf.cache_type_k = "q8_0".to_owned();
        inf.cache_type_v = "q8_0".to_owned();
        let bad_64k_q8_p4 =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(11_500), false);
        assert!(!bad_64k_q8_p4.allowed);
        assert_eq!(bad_64k_q8_p4.estimated_total_mib, 11_752);

        // >128k rejected on any GPU.
        inf.parallel = 1;
        inf.ctx_size = rusty_ai_core::release::MAX_CTX_SIZE + 1;
        inf.cache_type_k = "q4_0".to_owned();
        inf.cache_type_v = "q4_0".to_owned();
        let bad_over_128k =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(24_576), Some(22_000), false);
        assert!(!bad_over_128k.allowed);
    }

    #[test]
    fn strata_and_external_skip_hardcoded_qwen35_vram_guardrails() {
        let mut inf = test_inference(9000, 8200);
        inf.runtime = "strata".to_owned();
        inf.ctx_size = 131_072;
        inf.cache_type_k = "f16".to_owned();
        inf.cache_type_v = "f16".to_owned();
        let strata_res =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(2_000), true);
        assert!(strata_res.allowed);
        assert_eq!(strata_res.estimated_total_mib, 0);
        assert_eq!(strata_res.estimated_kv_mib, 0);
        assert!(strata_res.error.is_none());

        inf.runtime = "external".to_owned();
        let ext_res =
            evaluate_context_vram_guardrails_for_platform(&inf, Some(12_282), Some(500), true);
        assert!(ext_res.allowed);
        assert_eq!(ext_res.estimated_total_mib, 0);

        let low_gpu = GpuVramInfo {
            name: "RTX 4070 Ti".to_owned(),
            total_mib: 12_282,
            used_mib: 11_782,
            free_mib: 500,
            driver_version: "621.47".to_owned(),
        };
        let ext_status = classify_vram_status(&low_gpu, &inf, false);
        assert_eq!(ext_status.status, VramStatus::Ok);
        assert_eq!(ext_status.cold_start_tier, None);
    }
}
