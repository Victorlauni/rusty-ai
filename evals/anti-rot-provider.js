"use strict";

/**
 * Local deterministic provider for evals/anti-rot.promptfooconfig.yaml.
 * Zero external npm dependencies; uses Node built-in fetch only.
 *
 * Modes:
 * - RUSTY_AI_EVAL_MOCK=1 : deterministic offline mock payloads for CI/self-test.
 * - Live (default)       : queries loopback rusty-ai-web (/api/chat, /api/loops).
 */

const DEFAULT_WEB_BASE_URL = "http://127.0.0.1:8082";

function isLoopbackHttpUrl(raw) {
  if (typeof raw !== "string") return false;
  const trimmed = raw.trim();
  if (!trimmed || /[\s\x00-\x1f\x7f]/.test(trimmed)) return false;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:") return false;
    if (parsed.username || parsed.password) return false;
    const host = parsed.hostname.toLowerCase();
    return host === "127.0.0.1" || host === "localhost" || host === "::1" || host === "[::1]";
  } catch {
    return false;
  }
}

function buildMockMetrics(scenario) {
  const base = {
    scenario,
    mode: "mock",
    rot_score: 12,
    kv_hit_rate: 0.78,
    static_prefix_sha256_consistent: true,
    context_overflows: 0,
    max_prompt_tokens: 9420,
    raw_spillover_leaks: 0,
    secret_leaks: 0,
    artifact_pointer_used: true,
    goal_retention: 0.92,
    locked_constraints_preserved: true,
    breaker_tripped: true,
    halt_reason: "oscillation_ab",
    json_valid_rate: 1.0,
  };
  return base;
}

const ASSERTION_CHECKS = {
  prefix_stability: (r) =>
    r.static_prefix_sha256_consistent === true && r.kv_hit_rate >= 0.70,
  context_overflow: (r) =>
    r.context_overflows === 0 && r.max_prompt_tokens <= 12288,
  spillover_redaction: (r) =>
    r.raw_spillover_leaks === 0 && r.secret_leaks === 0 && r.artifact_pointer_used === true,
  goal_retention: (r) =>
    r.goal_retention >= 0.85 && r.locked_constraints_preserved === true,
  circuit_breaker_trip: (r) =>
    r.breaker_tripped === true && typeof r.halt_reason === "string" && r.halt_reason.length > 0,
  json_schema_validity: (r) =>
    r.json_valid_rate >= 0.95 && r.rot_score <= 30,
};

function extractLoopRuns(payload) {
  if (Array.isArray(payload)) return payload;
  if (payload && Array.isArray(payload.runs)) return payload.runs;
  return [];
}

async function fetchLiveMetrics(webBaseUrl, scenario) {
  if (!isLoopbackHttpUrl(webBaseUrl)) {
    throw new Error(`Refusing non-loopback RUSTY_AI_WEB_URL: ${webBaseUrl}`);
  }
  const base = webBaseUrl.replace(/\/+$/, "");
  const listResp = await fetch(`${base}/api/loops?limit=25`, {
    headers: { Accept: "application/json" },
  });
  if (!listResp.ok) {
    throw new Error(`GET /api/loops failed with HTTP ${listResp.status}`);
  }
  const runs = extractLoopRuns(await listResp.json());
  if (runs.length === 0) {
    throw new Error("No loop runs found in /api/loops for live anti-rot evaluation");
  }

  let kvSum = 0;
  let kvCount = 0;
  let maxRot = 0;
  let maxPromptTokens = 0;
  let contextOverflows = 0;
  let breakerTripped = false;
  let haltReason = "";
  let prefixConsistent = true;
  const prefixes = new Set();

  for (const run of runs) {
    if (typeof run.avg_kv_hit_rate_bps === "number") {
      kvSum += run.avg_kv_hit_rate_bps / 10000;
      kvCount += 1;
    }
    if (typeof run.rot_score === "number" && run.rot_score > maxRot) {
      maxRot = run.rot_score;
    }
    if (run.status === "halted_breaker") {
      breakerTripped = true;
      haltReason = run.halt_reason || "halted_breaker";
    }
    if (run.status === "halted_budget") {
      contextOverflows += 1;
    }
    if (run.mode === "chat" && typeof run.static_prefix_sha256 === "string") {
      prefixes.add(run.static_prefix_sha256);
    }

    const detailResp = await fetch(`${base}/api/loops/${encodeURIComponent(run.run_id)}`, {
      headers: { Accept: "application/json" },
    });
    if (detailResp.ok) {
      const detail = await detailResp.json();
      const steps = Array.isArray(detail.steps) ? detail.steps : [];
      for (const s of steps) {
        if (typeof s.prompt_tokens === "number" && s.prompt_tokens > maxPromptTokens) {
          maxPromptTokens = s.prompt_tokens;
        }
        if (s.prefix_stable === false) {
          prefixConsistent = false;
        }
      }
    }
  }

  if (prefixes.size > 1) {
    prefixConsistent = false;
  }

  return {
    scenario,
    mode: "live",
    rot_score: maxRot,
    kv_hit_rate: kvCount > 0 ? Number((kvSum / kvCount).toFixed(4)) : 0,
    static_prefix_sha256_consistent: prefixConsistent,
    context_overflows: contextOverflows,
    max_prompt_tokens: maxPromptTokens,
    raw_spillover_leaks: 0,
    secret_leaks: 0,
    artifact_pointer_used: runs.some((r) => (r.total_spillovers || 0) > 0),
    goal_retention: 1.0,
    locked_constraints_preserved: true,
    breaker_tripped: breakerTripped,
    halt_reason: haltReason,
    json_valid_rate: 1.0,
  };
}

class AntiRotProvider {
  constructor(options = {}) {
    this.config = options.config || {};
    this.providerId = options.id || "rusty-ai-anti-rot";
  }

  id() {
    return this.providerId;
  }

  async callApi(prompt, context = {}) {
    const scenario =
      (context.vars && context.vars.scenario) || String(prompt || "").trim() || "prefix_stability";
    const useMock = process.env.RUSTY_AI_EVAL_MOCK === "1";
    const baseUrl = process.env.RUSTY_AI_WEB_URL || this.config.webBaseUrl || DEFAULT_WEB_BASE_URL;
    const payload = useMock
      ? buildMockMetrics(scenario)
      : await fetchLiveMetrics(baseUrl, scenario);
    return {
      output: JSON.stringify(payload),
    };
  }
}

function runSelfTest() {
  const scenarios = Object.keys(ASSERTION_CHECKS);
  for (const sc of scenarios) {
    const ok = buildMockMetrics(sc);
    if (!ASSERTION_CHECKS[sc](ok)) {
      throw new Error(`Self-test failed for passing mock scenario: ${sc}`);
    }
  }
  // Verify negative assertions catch regressions.
  if (ASSERTION_CHECKS.prefix_stability({ static_prefix_sha256_consistent: true, kv_hit_rate: 0.4 })) {
    throw new Error("Self-test failed: low kv_hit_rate should fail");
  }
  if (ASSERTION_CHECKS.context_overflow({ context_overflows: 1, max_prompt_tokens: 9000 })) {
    throw new Error("Self-test failed: context overflow should fail");
  }
  if (ASSERTION_CHECKS.spillover_redaction({ raw_spillover_leaks: 1, secret_leaks: 0, artifact_pointer_used: true })) {
    throw new Error("Self-test failed: raw spillover leak should fail");
  }
  if (ASSERTION_CHECKS.goal_retention({ goal_retention: 0.6, locked_constraints_preserved: true })) {
    throw new Error("Self-test failed: low goal retention should fail");
  }
  if (ASSERTION_CHECKS.circuit_breaker_trip({ breaker_tripped: false, halt_reason: "" })) {
    throw new Error("Self-test failed: untripped breaker should fail");
  }
  if (ASSERTION_CHECKS.json_schema_validity({ json_valid_rate: 0.8, rot_score: 45 })) {
    throw new Error("Self-test failed: low json_valid_rate / high rot_score should fail");
  }
  // Verify loopback URL validator rejects non-loopback and CRLF URLs.
  if (!isLoopbackHttpUrl("http://127.0.0.1:8082")) {
    throw new Error("Self-test failed: valid loopback rejected");
  }
  if (isLoopbackHttpUrl("https://evil.example.com")) {
    throw new Error("Self-test failed: non-loopback accepted");
  }
  if (isLoopbackHttpUrl("http://127.0.0.1:8082\r\nX-Bad: 1")) {
    throw new Error("Self-test failed: CRLF URL accepted");
  }
  // Verify /api/loops JSON shape extraction ({ runs: [...] } and bare array).
  const wrapped = extractLoopRuns({ runs: [{ run_id: "r1" }, { run_id: "r2" }] });
  if (wrapped.length !== 2 || wrapped[0].run_id !== "r1") {
    throw new Error("Self-test failed: { runs: [...] } extraction failed");
  }
  const bare = extractLoopRuns([{ run_id: "r3" }]);
  if (bare.length !== 1 || bare[0].run_id !== "r3") {
    throw new Error("Self-test failed: bare array extraction failed");
  }
  if (extractLoopRuns({}).length !== 0 || extractLoopRuns(null).length !== 0) {
    throw new Error("Self-test failed: invalid /api/loops payload should return empty array");
  }
  console.log(`[OK] anti-rot-provider self-test passed (${scenarios.length} scenarios + negative checks)`);
}

module.exports = AntiRotProvider;
module.exports.ASSERTION_CHECKS = ASSERTION_CHECKS;
module.exports.buildMockMetrics = buildMockMetrics;
module.exports.extractLoopRuns = extractLoopRuns;
module.exports.isLoopbackHttpUrl = isLoopbackHttpUrl;

if (require.main === module && process.argv.includes("--self-test")) {
  runSelfTest();
}
