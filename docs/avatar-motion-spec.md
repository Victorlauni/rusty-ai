# MCP-Controlled VRM Avatar Motion Layer — Technical Spec & Acceptance Criteria

**Status:** design draft for owner approval (no implementation yet)
**Branch:** `feat/avatar-motion-spec` (worktree branch `Victorlauni/avatar-motion-spec`)
**Source research:** `/home/ubuntu/.orca/bots/rambo/memory/rusty-ai/avatar-motion-research.md` (2026-12-26)
**Interactive UX mockup:** [`docs/mockups/avatar-motion-mockup.html`](mockups/avatar-motion-mockup.html)

This document is the contract for a local, MCP-controlled motion layer that lets Rusty's LLM
brain send **semantic intent** to a 3D VRM 1.0 avatar rendered in the existing Svelte 5 /
Vite Amadeus Console (`web/`). The LLM never sends animation curves, coordinates, or asset
paths. A Rust MCP server validates intent and publishes commands; a browser-side 60 FPS
Motion Arbiter owns all blending, damping, priority, cooldown, look-at, idle/blink, and
lip-sync behaviour.

---

## 1. Scope

### In scope

1. A Rust MCP server (new crate `crates/rusty-ai-avatar`, `rmcp`, stdio + Streamable HTTP via
   axum) exposing five motion tools and one MCP resource, mounted inside `rusty-ai web` at
   `/mcp` and runnable headless via `rusty-ai mcp-avatar`.
2. A same-origin Rust↔browser event bus (SSE downstream, `POST` acknowledgements/telemetry
   upstream) with a versioned, sequenced event envelope.
3. A browser-side, framework-free TypeScript motion domain (`web/src/lib/avatar/`): motion
   arbiter, look-at springs, procedural idle/blink/breathing, viseme/lip-sync timeline, asset
   policy, and wire client. Everything except the thin Three.js rendering adapter is pure and
   unit-testable in Node without WebGL.
4. An imperative three.js + `@pixiv/three-vrm` + `@pixiv/three-vrm-animation` controller
   hosted by a Svelte 5 component (`AvatarStage.svelte`) and a live telemetry inspector
   (`AvatarInspector.svelte`) in the Amadeus Console.
5. A 2D SVG fallback stage so the console still shows a responsive avatar when WebGL or a
   `.vrm` model is unavailable.
6. A self-contained HTML UX mockup for owner approval.

### Out of scope (explicitly deferred)

- Live2D / Cubism rendering, 2D illustration preservation.
- Cloud TTS, lip-sync model downloads, or any non-local network call. The browser bundle,
  VRM/Vrma assets, and Three.js dependencies are local-only and bundled offline.
- Voice input, speech recognition, or audio conversation state.
- LLM prompt/tool-calling integration (system-prompt instructions and proxy tool loop). The
  MCP server is the boundary; wiring the model to call it is a separate slice.
- Multi-user sessions, remote access, accounts, or persistence of avatar state across server
  restarts (desired state is in-memory only).
- Motion-capture import, IK solver, physics tuning for spring bones, or a visual animation
  authoring tool.
- Model fine-tuning, emotion inference from text, or automatic emotion classification.
- Packaged desktop installers / auto-updaters.

### Compatibility with the current tree

| Existing piece | How this design fits |
| --- | --- |
| `Cargo.toml` workspace, edition 2021, Rust 1.84 | Add `crates/rusty-ai-avatar` as a workspace member. |
| `crates/rusty-ai-memory/src/mcp.rs` | Hand-rolled line-delimited JSON-RPC 2.0 stdio server, MCP protocol `2024-11-05`, `content[0].text` + `isError`. New server keeps the same wire shape and result convention, but uses `rmcp` per the research decision (see open decision O2). |
| `crates/rusty-ai-web` | Owns axum router, Host/CSRF middleware, CSP, static file confinement. Gains `/mcp`, `/api/avatar/*` routes backed by `rusty-ai-avatar`; `WebState` carries an `Arc<AvatarHost>`. |
| `crates/rusty-ai-cli` | Adds `rusty-ai mcp-avatar` (stdio) mirroring `rusty-ai mcp-memory`; `rusty-ai web` serves the HTTP MCP endpoint and event bus on the same loopback port. |
| `web/` Svelte 5 + Vite | Adds `AvatarStage.svelte` in the chat pane header and an `Avatar` inspector tab, plus `vitest` for pure motion tests. No new UI framework. |
| `rusty-ai-web::CSP_POLICY` | Documented delta adding `blob:` to `img-src`, `media-src`, and `connect-src` (see §8.2). `script-src 'self'` is preserved. |

---

## 2. Acceptance Criteria

Each criterion is observable, has at least one negative/failure input, and names the exact
gate that proves it. Rust and TypeScript test targets named below are **introduced by the
slice that implements them**; this design slice defines the contract and the commands.
Browser QA steps run against the **built** console served by `rusty-ai web` (after `pnpm --dir web install && pnpm --dir web build`). Vite dev (`pnpm --dir web dev`) is for UI iteration only: it proxies only `/api/*`, not `/mcp` or `/avatar/*`, and does not emit `rusty-ai-web`'s CSP header, so QA-AC1/AC3/AC7/AC8 must use the `rusty-ai web` origin (`http://127.0.0.1:8082`).

| ID | Observable requirement | Negative / failure input | Verification gate |
| --- | --- | --- | --- |
| **AC1** | MCP catalog and `avatar://capabilities` are single-source and identical over stdio and Streamable HTTP: `tools/list` returns exactly the 5 tools with valid JSON Schema; `resources/read avatar://capabilities` parses and matches the catalog (emotions, gestures, targets, visemes, mood postures, limits). Each transport negotiates its declared protocol version (stdio `2024-11-05`; Streamable HTTP `2025-03-26` or newer, since Streamable HTTP does not exist in `2024-11-05`). | `resources/read` of an unknown URI returns MCP error; `tools/call` of an unknown tool returns a structured tool error, not a panic or 500; malformed arguments envelope returns `CallToolResult.isError`, not an HTTP 500. | `cargo test -p rusty-ai-avatar --test mcp_contract` (tests `ac1_tools_list_matches_catalog_and_schema`, `ac1_capabilities_resource_matches_tool_contract`, `ac1_unknown_resource_and_unknown_tool_fail_cleanly`, `ac1_stdio_and_http_catalog_parity`); QA-AC1 below. |
| **AC2** | Validation is deterministic and side-effect free: valid calls are normalized (defaults applied, types checked, bounds enforced); invalid names/ranges/types return `CallToolResult` with `isError: true` and a JSON error envelope; valid-but-throttled calls return `isError: false` with `accepted: false` and `retry_after_ms`; cooldown/rate-limit results are deterministic under an injected clock. | Unknown gesture (`"backflip"`), unknown emotion, intensity `1.5`, hold `0`/`999`, bad `utterance_id`, 2001-byte text (and 2000-byte boundary accepted), secret-like text matching real `rusty_ai_core::secrets::scan_text_strict` rules (synthetic fixtures: 19/20-char `sk-` boundary, 23/24-char generic high-signal value, private-key header), extra unknown field, non-object arguments (`[]`), and >20 calls/sec rate burst are each rejected or throttled with the documented code. | `cargo test -p rusty-ai-avatar --test validation` (tests `ac2_valid_calls_are_accepted_and_normalized`, `ac2_invalid_gesture_returns_call_tool_result_error`, `ac2_invalid_bounds_and_fields_rejected`, `ac2_speak_rejects_oversize_and_secret_like_text`, `ac2_cooldown_and_rate_limit_are_deterministic`); QA-AC2. |
| **AC3** | The Rust↔browser bus delivers versioned, monotonically sequenced events over same-origin SSE. `seq` advances only for stored bus events (`avatar_command` / `avatar_error`); snapshots and pings do not advance `seq` or enter the 64-event ring. Each accepted non-interrupting tool call emits exactly one `avatar_command` with a stable `call_id`; interrupting `speak` emits `speech.cancel` then `speech.speak` under the same `call_id`, each with its own `seq`, **only when an utterance is actually active** (with no active utterance, `interrupt:true` emits only `speech.speak`). Connecting clients receive replay of ring events after `Last-Event-ID` followed by an `avatar_snapshot` (`last_seq`, `gap`), then live events; browser `POST /api/avatar/ack` round-trips and updates server telemetry; rejected calls never emit commands. | Cross-origin `POST /api/avatar/ack`, non-loopback `Host` header, oversized body, invalid/negative `Last-Event-ID`, malformed/unknown-field ack JSON are rejected with 4xx and no state mutation; duplicate ack for an old `seq` does not move state backwards; ping/snapshot traffic never evicts a command from the ring; a replayed event with `seq <= snapshot.last_seq` is not re-applied twice; a snapshot with `gap:true` (server restart/fresh bus, e.g. `last_seq=0` while `Last-Event-ID` was high) resets the client cursor so the new `seq=1` event is accepted, not dropped as a stale duplicate. | `cargo test -p rusty-ai-avatar --test event_bus` (tests `ac3_sse_envelope_is_versioned_and_ordered`, `ac3_snapshot_replay_and_ack_roundtrip`, `ac3_pings_and_snapshots_do_not_advance_seq_or_evict_ring`, `ac3_rejects_cross_origin_and_bad_ack`); `cargo test -p rusty-ai-web --test avatar_routes` (test `ac3_routes_enforce_host_csrf_and_body_limits`); QA-AC3. |
| **AC4** | The pure TS `MotionArbiter` implements frame-rate-independent damping (`1 - e^{-k·dt}`), default intensity `0.7`, asymmetric emotion damping (attack `k=8`, release `k=5`), independent channels (emotion, gesture, look-at, speech, idle), priority preemption/suppression, and cooldown enforcement, producing identical results for the same step sequence on any frame partition. | Lower-priority gesture (`priority: 20`) while a `priority: 80` gesture is active is suppressed with `reason: "lower_priority"`; intensity `1.5` passed directly to the arbiter clamps to `1.0` (defense-in-depth; the MCP server rejects it first under AC2); `dt` of `0`, negative, NaN, or `> 0.1` is clamped safely; cooldown re-request is suppressed with `retry_after_ms`; stale/expired gesture never re-fires. | `pnpm --dir web run test -- src/lib/avatar/arbiter.test.ts` (tests `ac4_damping_is_frame_rate_independent`, `ac4_priority_preemption_and_suppression`, `ac4_cooldown_and_default_intensity`, `ac4_invalid_dt_and_bounds_are_safe`). |
| **AC5** | Look-at and procedural life feel human: gaze uses eye-first saccades followed by a ~5× softer head spring (analytic critically damped step, frame-partition tolerant), respects yaw/pitch limits, returns to camera after `duration_sec`, and blinks/breathing/micro-sway are stochastic but deterministic under a seed. The blink scheduler uses a rolling 60 s budget clamped to 8–20 blinks/min. | Each procedural function tolerates `dt = 0`, negative, NaN, and a `1 s` frame spike without NaN/Infinity or unbounded jump; look-at with expired duration or unknown target falls back to `camera` with no snap; seeded blink count stays inside the configured 8–20/min band in every 60 s window under the bounded scheduler; 30 FPS vs 60 FPS partitions agree within epsilon. | `pnpm --dir web run test -- src/lib/avatar/look-at.test.ts src/lib/avatar/procedural.test.ts` (tests `ac5_eye_leads_head_with_softer_spring`, `ac5_look_at_expiry_and_bounds`, `ac5_spring_is_frame_partition_tolerant`, `ac5_seeded_blinks_and_breathing`, `ac5_bad_dt_and_bad_target_are_safe`). |
| **AC6** | `speak` drives viseme weights (`aa/ih/ou/ee/oh`) from a timeline and never starts audio without a user gesture. Tool admission reports `audio: {requires_user_gesture: true, mode: "unknown"}`; the browser ack reports flat `audio: "muted_until_user_gesture"` (or `"playing"` / `"unavailable"`). `interrupt: true` cancels active speech and gestures with priority `< 90`; `interrupt: false` while speaking returns `accepted:false, reason:"utterance_active"`. Timeline expiration releases mouth/override flags cleanly; silent-viseme fallback works when audio is locked or unavailable. | Calling `speak` with empty/oversize text or secret-like text fails validation; `speak` without prior user gesture produces zero `AudioContext` activity and acks `muted_until_user_gesture`; a second non-interrupting `speak` is refused; a lower-priority gesture (e.g. 50) is cancelled by interrupting speech while a priority-100 gesture survives; stale timeline frames produce no mouth weights. | `pnpm --dir web run test -- src/lib/avatar/lip-sync.test.ts` (tests `ac6_viseme_timeline_and_interrupt`, `ac6_audio_requires_user_gesture`, `ac6_interrupt_cancels_lower_priority_gestures`, `ac6_stale_and_invalid_timeline_are_safe`); QA-AC6. |
| **AC7** | The Svelte stage integrates cleanly: `AvatarStage.svelte` mounts the imperative Three.js controller inside the existing chat pane, renders on a WebGL2 canvas, honours cleanup on unmount, loads assets only from local `/avatar/` paths served by the explicit confined `GET /avatar/*path` route, makes zero external network requests, and the web server keeps strict Host/CSRF/CSP with the documented CSP delta. | Remote/traversal asset URLs (`https://…`, `//…`, `../`, `data:` model URLs), forged cross-origin requests, `/avatar/../index.html` and unknown-extension asset paths, a `.vrm` larger than the 16 MiB cap (`413 file_too_large`), or an inline/remote script CSP violation are rejected/visible; unmounting the stage cancels rAF and disposes renderer/VRM resources (no console errors). | `pnpm --dir web run test -- src/lib/avatar/asset-policy.test.ts` (tests `ac7_only_local_avatar_assets_allowed`, `ac7_remote_and_traversal_urls_rejected`); `cargo test -p rusty-ai-web --test avatar_routes` (test `ac7_security_headers_and_static_allowlist`); `pnpm --dir web check`; QA-AC7. |
| **AC8** | Degradation and packaging: the stage falls back to the 2D SVG avatar when WebGL2 is unavailable, no `.vrm` is present, or the VRM fails to load; controls and the MCP call log remain usable; `rusty-ai web` serves the built console with `pnpm --dir web build`; all gates in §10 pass from a clean checkout. | Corrupt or missing `placeholder.vrm`, WebGL disabled/context-loss, SSE bus offline/unavailable, and malformed SSE frame each show a non-blocking status banner and keep the rest of the console functional; no unhandled promise rejection or stuck loading state. | `cargo test -p rusty-ai-avatar --test headless_e2e` (test `ac8_headless_mcp_to_stub_client_without_gpu`) + `pnpm --dir web run test` + `pnpm --dir web build` + QA-AC8. |

### Browser QA steps (manual, owner or reviewer)

- **QA-AC1:** Start `rusty-ai web --bind 127.0.0.1:8082` with a built `web/dist`; open
  `http://127.0.0.1:8082/`. In the Avatar inspector click **Read capabilities**; confirm the
  rendered lists equal the mockup/spec catalog. From a shell call
  `curl -sS -X POST http://127.0.0.1:8082/mcp -H 'content-type: application/json' -H 'accept: application/json, text/event-stream' -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'`
  and confirm the same 5 tool names. Request `avatar://nope` and confirm an error, not a crash.
- **QA-AC2:** In the mockup/console use the negative buttons (`unknown emotion`,
  `unknown gesture`, `intensity 1.5`, rapid repeat). Confirm `CallToolResult.isError` appears
  in the log, no `avatar_command` bus event is emitted for rejected calls, and rapid repeats
  show `accepted:false / cooldown_active` with a decreasing `retry_after_ms`.
- **QA-AC3:** Open the console with DevTools Network → EventStream; confirm replay frames
  (`id: <seq>`) precede the `avatar_snapshot` (`last_seq`, `gap`), live `avatar_command`
  events carry increasing `seq` and `id`, and `avatar_ping` frames have no `id`/do not
  advance `seq`. Trigger a gesture with two tabs open and confirm both receive it; verify
  `POST /api/avatar/ack` returns 204 and the inspector's last ack updates. Reconnect with a
  stale `Last-Event-ID` and confirm missed ring events replay in order before the snapshot.
  Send an ack with `Origin: http://evil.example` via `curl` and confirm `403 csrf_rejected`;
  send an ack with an extra field and confirm `400 invalid_ack`.
- **QA-AC4:** Call `play_gesture celebrate` with priority 80, then immediately call
  `play_gesture nod` with priority 20. Confirm the inspector shows `celebrate` active at
  priority 80, the `nod` tool result is `accepted: true` with its bus `seq`, and the browser
  ack/log chip is `ack suppressed / lower_priority` (no `nod` playback starts); then call
  `nod` with priority 90 and confirm preemption. Repeat an emotion within its cooldown and
  confirm the cooldown meter moves while the displayed intensity eases (not jumps) toward
  0.7.
- **QA-AC5:** Call `look_at left` with `duration_sec: 2`; confirm eyes move first and the head
  follows softly, then both return to camera after ~2 s. Observe at least 3 natural blinks in
  60 s and subtle breathing/sway with the stage idle (no fixed metronome blinking). Call
  `look_at` with an invalid target and confirm a tool error and no gaze snap.
- **QA-AC6:** Before clicking **Enable audio**, call `speak`; confirm mouth/viseme animation
  runs silently and the log/ack shows `audio: muted_until_user_gesture` (tool admission
  returns `audio.mode: "unknown"`). Click **Enable audio** (user gesture), call `speak`
  again; confirm audible low-volume output and moving visemes, with ack `audio: playing`.
  Call `speak` with `interrupt: false` while still speaking; confirm
  `accepted:false / utterance_active`. Start a priority-50 gesture, then call `speak` with
  `interrupt: true`; confirm the first speech and that gesture stop immediately (a
  priority-100 gesture survives).
- **QA-AC7:** DevTools Network shows only same-origin requests (`/`, `/assets/*`,
  `/avatar/*`, `/api/avatar/events`, `/api/avatar/ack`) — zero external hosts. Load the VRM
  from `GET /avatar/placeholder.vrm` (200) and confirm `/avatar/../index.html` and
  `/avatar/evil.txt` are rejected. Try an asset URL `https://example.com/x.vrm` through the
  asset policy test/console error path; confirm rejection. Check the built document response
  header equals the pinned CSP policy with `script-src 'self'` and no `unsafe-inline`
  script allowance.
- **QA-AC8:** Open the console, then rename/remove `web/dist/avatar/placeholder.vrm` and
  reload: the 2D SVG fallback avatar appears with a visible "3D asset unavailable — 2D
  fallback" banner and controls still log calls. Disable WebGL (or use a browser flag) and
  reload: same non-blocking fallback. Stop `rusty-ai web` while the page is open: the stage
  shows "bus disconnected — reconnecting" and the console itself stays usable.

---

## 3. Slice Plan

Slices are independently verifiable and ordered by dependency. No slice may merge
implementation for a later slice.

| Slice | Outcome | Depends on | Exit gate |
| --- | --- | --- | --- |
| **S1 — MCP server, catalog, capabilities, bus, headless tests** | New `crates/rusty-ai-avatar` crate with catalog/capabilities, pure validation + admission (fake clock), SSE/ack event bus, rmcp tools over stdio and Streamable HTTP (per-transport protocol negotiation). Mount `/mcp`, `GET /api/avatar/events`, `POST /api/avatar/ack`, `GET /api/avatar/capabilities` in `rusty-ai-web`; add the explicit confined `GET /avatar/*path` static route + `.vrm`/`.vrma` MIME allowlist in `static_files.rs`; add `rusty-ai mcp-avatar` stdio subcommand (offline/headless-only). No browser/UI work beyond serving the bus. | Workspace only (plus `rmcp` dependency decision O2). | AC1, AC2, AC3 pass headlessly. `cargo test -p rusty-ai-avatar` and `cargo test -p rusty-ai-web --test avatar_routes` green; `cargo clippy --workspace --all-targets -- -D warnings` clean. |
| **S2 — Svelte/Three VRM stage + motion arbiter** | `web/src/lib/avatar/` pure modules (`catalog.ts`, `arbiter.ts`, `look-at.ts`, `procedural.ts`, `wire.ts`, `asset-policy.ts`), imperative `three/avatar-controller.ts` using three + `@pixiv/three-vrm` + `@pixiv/three-vrm-animation`, `AvatarStage.svelte` in the chat pane, `AvatarInspector.svelte` tab with call log/capabilities/telemetry, 2D SVG fallback. Widen `InspectorTab` in `app.svelte.ts`, add the render branch in `App.svelte` (the current fallback `{:else}` renders `TracesTab`), add `vitest` + `"test": "vitest run"` to `web/package.json`. | S1 wire/capability contract and `/avatar/*` route (can start against §6/§7 fixtures and the mockup; final integration needs S1 routes). | AC4, AC5, AC7 (JS + stage integration) pass; `pnpm --dir web check`, `pnpm --dir web build`, motion unit tests green. |
| **S3 — Lip-sync & audio** | Viseme timeline generator/consumer in `lip-sync.ts`, `speak` handling in the controller, "Enable audio" user-gesture unlock, optional TTS audio timeline adapter, silent-viseme fallback, interrupt handling, mouth override flags. | S2 (stage/controller) and S1 `speak` command payload. | AC6 passes (unit tests + QA-AC6). Audio never starts before a gesture. |
| **S4 — Packaging, fallback QA, asset provenance** | Finalize `placeholder.vrm`/`.vrma` asset inclusion or local-only absence, `web/public/avatar/ASSETS.md` provenance, degradation banners, CSP final check, asset URL/static-route QA, full QA checklist, release docs. | S1, S2, S3. | AC7 final + AC8 pass; full gate list in §10 green; mockup and implemented UX match. |

Suggested branch/worktree split for implementation: S1 in its own branch; S2+S3 may share a
UI branch if reviewed as two commits/slices; S4 last. Do not merge S1..S4 into `main` without
owner sign-off on open decisions.

---

## 4. Architecture & Module Boundaries

### 4.1 New crate vs inside `rusty-ai-web`

**Decision (recommended):** add a new workspace crate `crates/rusty-ai-avatar` (package
`rusty-ai-avatar`). `rusty-ai-web` depends on it and mounts its axum router; `rusty-ai-cli`
depends on it for the stdio binary path.

Reasons:

- The motion contract (catalog, validation, priority/cooldown policy, wire envelope) is domain
  logic independent of the web app's DB, proxy client, memory, and SSE chat routes. Keeping it
  in its own crate makes headless CI tests fast and GPU/browser-free, and prevents UI work from
  reaching into web state.
- `rusty-ai-avatar` can be tested with `cargo test -p rusty-ai-avatar` and reused by a future
  non-web host without dragging in `rusty-ai-web`'s dependencies.
- `rusty-ai-web` stays the single HTTP origin: same loopback bind, Host/CSRF middleware,
  security headers, and static serving. Mounting the MCP router there avoids a second port,
  CORS, or a second security model.

Alternative rejected: implementing tools directly inside `rusty-ai-web` routes. It would
couple pure tool/cooldown tests to `WebState`/SQLite/proxy setup and make `rusty-ai-web` grow
a second responsibility. (`rmcp` gluing could still be split into `mcp.rs` if the crate is
deferred — see open decision O1.)

### 4.2 Module layout

```
crates/rusty-ai-avatar/
  Cargo.toml
  src/
    lib.rs            // public exports + router(hooks) wiring
    catalog.rs        // static supported emotions/gestures/visemes/targets/limits + capabilities JSON
    validate.rs       // pure intent validation & normalization from serde_json::Value
    admission.rs      // Clock trait, cooldowns, rate limit, priority defaults, desired-state cache
    bus.rs            // AvatarBus: broadcast + bounded ring (64), SSE frame encoding, subscriber count
    service.rs        // AvatarService: tool dispatch -> validate -> admit -> emit -> result envelope
    mcp.rs            // rmcp tool/resource registration; stdio runner; Streamable HTTP router
    routes.rs         // axum: GET /api/avatar/events, POST /api/avatar/ack, GET /api/avatar/capabilities
    error.rs          // AvatarError codes -> CallToolResult / API errors
  tests/
    mcp_contract.rs
    validation.rs
    event_bus.rs
    headless_e2e.rs
    fixtures/capabilities.json  // golden capabilities payload (byte-identical to TS fixture)

crates/rusty-ai-web/src/
  state.rs            // WebState gains avatar: Arc<AvatarHost> (bus + service)
  routes/mod.rs       // nests /mcp, /api/avatar and GET /avatar/*path behind existing middleware stack
  security.rs         // CSP_POLICY delta (§8.2)
  static_files.rs     // content-type allowlist for .vrm/.vrma + explicit confined handle_avatar_asset (S1)

crates/rusty-ai-cli/src/
  main.rs             // Commands::McpAvatar -> avatar_cmd::run_mcp
  avatar_cmd.rs       // stdio runner wiring AvatarService to rmcp

web/src/
  lib/avatar/
    catalog.ts        // typed mirror generated/copied from catalog contract (capabilities version)
    wire.ts           // SSE envelope types, parser, dedupe, ack poster, reconnect
    arbiter.ts        // pure motion state machine (channels, blending, priorities, cooldowns)
    look-at.ts        // eye-first saccade + softer head spring + limits
    procedural.ts     // seeded blink scheduler, breathing, micro-sway, VOR hooks
    lip-sync.ts       // viseme timeline from text/TTS phonemes, mouth override weights
    asset-policy.ts   // local-only asset URL validator
    audio.ts          // AudioContext unlock + TTS/fallback playback
    avatar.svelte.ts  // connection/log/capabilities/telemetry rune store for the UI
    three/
      avatar-controller.ts // imperative Three.js controller: scene, loader, mixer, update order, render
      vrm-stage.ts         // VRM load + expression manager + override flags + fallback hooks
  components/
    AvatarStage.svelte     // canvas host, 2D SVG fallback, status chips, gesture/audio unlock
    AvatarInspector.svelte // call log, capabilities resource panel, live inspector strip
  lib/types.ts        // avatar wire/capability types
  App.svelte          // mounts stage in chat pane + Avatar inspector tab
```

Dependency direction:

```
rusty-ai-cli ──> rusty-ai-avatar ──> rusty-ai-core (secret scan, text limits)
      │                 ▲
      └──> rusty-ai-web ┘ (mounts routes; owns loopback/CSRF/CSP/static serving)
Svelte components ──> lib/avatar/three controller (only place importing three/three-vrm)
Svelte components ──> lib/avatar/{wire,arbiter,look-at,procedural,lip-sync,asset-policy} (pure)
```

Rules:

- `crates/rusty-ai-avatar` never references `rusty-ai-web` (no circular dependency).
- `web/src/lib/avatar/*.ts` domain modules never import `three` or touch DOM APIs (except
  `audio.ts` and `wire.ts`, which receive injected browser interfaces and are skipped or
  faked in Node tests). `three/avatar-controller.ts` is the only file importing
  `three`, `@pixiv/three-vrm`, and `@pixiv/three-vrm-animation`.
- The catalog is authored once in Rust (`catalog.rs`) and serialized into the capabilities
  resource. A single golden JSON (`crates/rusty-ai-avatar/tests/fixtures/capabilities.json`) is
  asserted byte-identical by the Rust test; `web/src/lib/avatar/catalog.test.ts` parses the
  same fixture (copied verbatim to `web/src/lib/avatar/catalog.golden.json`; the test asserts
  the two files are byte-identical via Node `fs`) and fails on any diff. This avoids
  hand-maintained drift while keeping the browser free of a runtime fetch for the base UI.
- The Svelte layer holds no motion math: it wires `wire.ts` events into `arbiter.ts` and
  renders snapshots; the controller calls the pure modules and renders.

### 4.3 How the tool server connects to `rusty-ai-web` and the UI

```
LLM / MCP client (stdio child or HTTP)
        │  JSON-RPC 2.0 (rmcp): tools/call, resources/read
        ▼
rusty-ai-avatar :: AvatarService
  validate.rs → admission.rs (cooldowns, rate limit, desired state)
        │  emit AvatarCommand (single bus, monotonic seq)
        ▼
AvatarBus (tokio::sync::broadcast + 64-event ring, subscriber count, ack state)
        │  SSE GET /api/avatar/events      ▲ POST /api/avatar/ack
        ▼                                  │ {seq, call_id, status, reason}
rusty-ai-web (axum, loopback, Host/CSRF, security headers)
        │  same-origin HTTP
        ▼
Browser: wire.ts → AvatarStage.svelte → three controller + arbiter
        │
        └─ ack/telemetry back to server (last ack shown in inspector/tests)
```

- `rusty-ai-web::WebState` owns one `Arc<AvatarHost>` created at startup (no SQLite, no GPU).
  `build_router` merges the avatar routes into the existing router **before** the
  `DefaultBodyLimit`, `host_and_csrf_middleware`, and `security_headers_middleware` layers so
  `/mcp` and `/api/avatar/*` inherit the same protection. `/mcp` uses a dedicated body limit
  (256 KiB, same as `MAX_BODY_BYTES`).
- `rusty-ai web` exposes everything on one loopback port: `/` console, `/api/*` chat/state,
  `/mcp` Streamable HTTP MCP, `/api/avatar/events` SSE, `/api/avatar/ack`, and the confined
  `/avatar/*path` asset route.
- **Transport reachability:** only the HTTP `/mcp` endpoint on `rusty-ai web` shares the
  in-process `AvatarBus` with the browser at `/api/avatar/events`, so it is the path for a
  live UI. `rusty-ai mcp-avatar` over stdio is a separate offline/headless process with its
  own bus (`delivered.subscribers: 0`; desired state cached in that process only); it is for
  child MCP clients, tests, and headless use, not for driving the running console. If a child
  MCP host needs the live UI, configure it to use the HTTP endpoint
  `http://127.0.0.1:8082/mcp` (stdio→web forwarding is out of scope; see O9).
- **Asset route:** the existing `static_files::handle_fallback` only serves single-segment
  root files (it rejects any path containing `/`), and `routes/mod.rs` only mounts
  `/assets/*path`. `/avatar/placeholder.vrm` therefore needs an explicit confined
  `GET /avatar/*path` handler (reusing `static_files::serve` with `avatar/<path>`, canonical
  confinement, `MAX_STATIC_FILE_BYTES`, `no-cache`, and content types limited to `.vrm` and
  `.vrma`). No separate `avatar_assets_dir` is needed; files live in `web/public/avatar/` →
  `web/dist/avatar/`.

### 4.4 Headless CI without GPU/browser

- `rusty-ai-avatar` has no `wgpu`, `web-sys`, or browser dependency. Its `AvatarService` takes
  `clock: Arc<dyn Clock>` and `bus: Arc<AvatarBus>` via constructor injection.
- Unit/integration tests call the rmcp service handlers (or send line-delimited JSON-RPC
  through in-memory `tokio::io::duplex` for stdio) and assert on `CallToolResult` JSON and
  `AvatarBus` events. No network, no rendering.
- `tests/event_bus.rs` starts an ephemeral `127.0.0.1:0` axum server (same pattern as
  `crates/rusty-ai-web/tests/web_api.rs`), subscribes with `reqwest` to the SSE stream, reads
  frames, posts acks, and asserts ordering/replay/security. A fake browser subscriber is just
  an HTTP client reading SSE; it exercises both stdio and HTTP MCP against a second fake
  subscriber where relevant. For the real UI path, the parity test compares `tools/list` and
  `resources/read` over a real HTTP `/mcp` router instance against the stdio transport.
- `tests/headless_e2e.rs` drives stdio MCP → fake subscriber → ack, proving the end-to-end
  semantic path on a minimal stub client with no GPU and no JavaScript.
- Browser-only behaviour (three.js scene, WebGL fallback, audio unlock) is covered by pure TS
  domain tests plus the QA checklist; if a headless browser is added later, it belongs to S4
  and is not required for AC1–AC6.

---

## 5. MCP Contract

### 5.1 Transport & protocol

- **Protocol versions are negotiated per transport** because Streamable HTTP did not exist
  in `2024-11-05`:
  - stdio (`rusty-ai mcp-avatar`) advertises `2024-11-05` to match the existing
    `rusty-ai-memory` stdio server and current local client expectations.
  - Streamable HTTP (`POST /mcp` on `rusty-ai web`) uses `2025-03-26` (or a newer version
    negotiated by `rmcp` if the client offers one). The pinned `rmcp` version must support
    Streamable HTTP and both versions; record the resolved version in `Cargo.toml` and O2.
  - AC1's parity test compares catalog/capabilities payloads across transports, not the
    `protocolVersion` string; it separately asserts each transport negotiates its declared
    version.
- **stdio:** `rusty-ai mcp-avatar`, line-delimited JSON-RPC 2.0 on stdin/stdout, logs only to
  stderr. This process is offline/headless-only and is not connected to the running console
  (see §4.3 transport reachability).
- **Streamable HTTP:** `POST /mcp` on the existing loopback web origin, implemented with
  `rmcp`'s Streamable HTTP service mounted as an axum service. GET/DELETE for the stream are
  supported if `rmcp` provides them; binding stays loopback-only by default and is subject to
  the same Host checks as the rest of `rusty-ai-web`. Session state is in-memory and
  single-client friendly; HTTP clients may omit session headers (stateless tolerance). This
  endpoint shares `AvatarHost` with the browser SSE stream and is the path for a live UI.
- All tool results use MCP `CallToolResult`: `content: [{type:"text", text:"<pretty JSON>"}]`
  and `isError: true|false`. JSON-RPC protocol errors are reserved for malformed JSON-RPC
  frames and unknown methods. Unknown tool names and invalid tool arguments are tool results
  with `isError: true` (matching existing memory tools' convention; see AC1 negative).
  Register rmcp handlers with raw `serde_json::Value` arguments and run `validate.rs` before
  any typed deserialization (or explicitly wrap schema errors) so malformed/non-object
  `arguments` (`[]`, `"x"`, unknown fields) yield our `invalid_params` tool-result envelope,
  not a JSON-RPC `-32602` response; only malformed JSON-RPC frames yield protocol errors.
- Resources: `resources/list` returns `avatar://capabilities`;
  `resources/read` returns `mimeType: "application/json"` with the payload in §5.4.
- Every tool call gets a server-generated `call_id` (UUID v4), even when rejected, so the log
  and bus correlate. Rejected calls never emit bus commands.

### 5.2 Tool definitions (exact schemas)

All schemas use `additionalProperties: false`; missing required fields or wrong JSON types are
`invalid_params` tool errors. Numbers accept integers or floats; booleans are not numbers.
Arguments are validated from the raw JSON value (see §5.1) so malformed JSON-RPC frames and
invalid tool arguments are distinguishable.

#### `express_emotion`

```json
{
  "name": "express_emotion",
  "description": "Set the avatar's facial emotion with a target intensity and hold time. Semantic intent only; the client blends, damps and enforces override flags.",
  "inputSchema": {
    "type": "object",
    "additionalProperties": false,
    "required": ["emotion"],
    "properties": {
      "emotion": {
        "type": "string",
        "enum": ["neutral", "happy", "angry", "sad", "relaxed", "surprised"],
        "description": "VRM 1.0 standard expression emotion."
      },
      "intensity": {
        "type": "number",
        "minimum": 0.0,
        "maximum": 1.0,
        "default": 0.7,
        "description": "Target expression intensity; default 0.7. Values outside 0.0..=1.0 are validation errors."
      },
      "hold_sec": {
        "type": "number",
        "minimum": 0.2,
        "maximum": 30.0,
        "default": 3.0,
        "description": "How long to hold the target before releasing toward baseline."
      }
    }
  }
}
```

- Effective priority: `30`. Channel: `emotion`.
- Attack coefficient `k=8`, release `k=5` (client-side, frame-rate independent).
- Cooldown per emotion (server admission): `neutral 500ms`, `relaxed 800ms`, `happy 800ms`,
  `surprised 800ms`, `sad 1000ms`, `angry 1000ms`.
- `neutral` is valid and eases other expressions toward 0 (with intensity still required in
  range; default 0.7 is accepted but neutral weight is 0).
- Does not cancel an active gesture or look-at; `speak` with `emotion_hint` can temporarily
  override at priority `35` (client resolves, see §7.3).

#### `play_gesture`

```json
{
  "name": "play_gesture",
  "description": "Play a semantic body gesture clip. The client picks a non-repeating variant, blends it over idle, and enforces priority and cooldown.",
  "inputSchema": {
    "type": "object",
    "additionalProperties": false,
    "required": ["gesture"],
    "properties": {
      "gesture": {
        "type": "string",
        "enum": ["nod", "shake_head", "wave", "shrug", "think", "present", "thumbs_up", "celebrate"],
        "description": "Gesture clip family from avatar://capabilities."
      },
      "priority": {
        "type": "integer",
        "minimum": 1,
        "maximum": 100,
        "default": 50,
        "description": "Requested gesture priority; higher preempts lower. Browser arbiter resolves conflicts."
      }
    }
  }
}
```

- Effective channel: `gesture`; default priority `50`. Allowed range `1..=100`.
- Full-body gestures (`wave`, `shrug`, `think`, `present`, `thumbs_up`, `celebrate`) can
  preempt lower/equal priority gestures; head-only gestures (`nod`, `shake_head`) use the same
  channel but have lower default impact (priority still caller-controlled).
- Cooldowns per gesture family (server admission): `nod 2000ms`, `shake_head 2000ms`,
  `shrug 2500ms`, `think 3000ms`, `present 2500ms`, `thumbs_up 2500ms`, `wave 4000ms`,
  `celebrate 4000ms`.
- Variants: each family has 2 authored variants in the client (`variant_count: 2` in
  capabilities); the client chooses a variant different from the last played one and avoids
  immediate repetition; MCP never names a clip file.
- Unknown gesture → `CallToolResult.isError = true`, error code `unsupported_gesture`, with
  `allowed` list. (Explicitly required by the research decision.)
- Priority suppression is decided by the browser arbiter and reported via ack/log, not a tool
  error: `accepted: true` at admission, then client ack may be `suppressed`/`lower_priority`.
  (Server admission only checks cooldown/rate limit.)

#### `look_at`

```json
{
  "name": "look_at",
  "description": "Direct gaze toward a semantic target for a duration, then return to the default camera.",
  "inputSchema": {
    "type": "object",
    "additionalProperties": false,
    "required": ["target"],
    "properties": {
      "target": {
        "type": "string",
        "enum": ["camera", "left", "right", "up", "down"],
        "description": "Semantic target relative to the viewer: camera (default straight ahead), left/right/up/down."
      },
      "duration_sec": {
        "type": "number",
        "minimum": 0.2,
        "maximum": 30.0,
        "default": 2.0,
        "description": "Hold duration before easing back to camera."
      }
    }
  }
}
```

- Effective priority: `20`. Channel: `gaze`. Does not suppress expressions or gestures.
- Target map (degrees): `camera {yaw:0,pitch:0}`, `left {-28,0}`, `right {+28,0}`,
  `up {0,+18}`, `down {0,-18}`. Viewer-relative; client applies eye-first saccade and softer
  head follow with limits (yaw ±35°, pitch ±20°).
- On expiry (or `idle` call), target returns to `camera`; the release is damped, never a snap.
- Unknown target → `unsupported_look_target`. Duration out of range → `duration_out_of_range`.

#### `speak`

```json
{
  "name": "speak",
  "description": "Make the avatar speak a short utterance (viseme/lip-sync timeline and optional local audio). Never starts audio before a browser user gesture.",
  "inputSchema": {
    "type": "object",
    "additionalProperties": false,
    "required": ["utterance_id", "text"],
    "properties": {
      "utterance_id": {
        "type": "string",
        "pattern": "^[A-Za-z0-9._:-]{1,64}$",
        "description": "Caller-supplied id for dedupe/correlation (1-64 chars, letters, digits, . _ : -)."
      },
      "text": {
        "type": "string",
        "minLength": 1,
        "maxLength": 2000,
        "description": "Utterance text. Schema maxLength 2000 code points is a coarse guard; the server authoritatively enforces <= 2000 UTF-8 bytes and rejects NUL/control characters."
      },
      "interrupt": {
        "type": "boolean",
        "default": false,
        "description": "If true, cancel active speech and lower-priority gestures before starting."
      },
      "emotion_hint": {
        "type": "string",
        "enum": ["neutral", "happy", "angry", "sad", "relaxed", "surprised"],
        "description": "Optional temporary facial emotion while speaking."
      }
    }
  }
}
```

- Effective priority: `40`; with `interrupt: true` the client immediately cancels active speech
  and gestures below priority `90` and starts at effective priority `90` for interruption
  ordering (mouth channel remains `40`).
- Validation: `utterance_id` pattern/length; `text` non-empty after trim, ≤ 2000 UTF-8 bytes
  (2000 accepted, 2001 rejected), no NUL/control chars, and passed through
  `rusty_ai_core::secrets::scan_text_strict` — any finding → `CallToolResult.error` code
  `secret_detected`. The scanner is the real core scanner, not a mock approximation: tests
  use synthetic non-credential fixtures built at runtime (e.g. `api_key = ` + a 24-char
  synthetic value; `sk-` + 20 chars; `sk-` + 19 chars as the non-matching boundary;
  `-----BEGIN … PRIVATE KEY-----` header) and never real secrets. Boundary cases: 19/20-char
  `sk-` suffix, 23/24-char generic high-signal value, 2000/2001 UTF-8 bytes (including
  multibyte text). The rejected text is never emitted on the bus, never echoed in the error
  body, and never written to server logs (log only the rule id). Error codes:
  `invalid_utterance_id`, `invalid_params`, `text_too_long`, `empty_text`, `secret_detected`.
- Semantics:
  - If another utterance is active and `interrupt == false` → non-error result
    `accepted:false, reason:"utterance_active", active_utterance_id:"..."`. The server
    tracks the active utterance window from the emitted `estimated_ms` (plus a 150 ms grace)
    and clears it on `interrupt`, `idle`, or expiry, so busy detection works headlessly with
    no browser subscriber.
  - If `interrupt == true` **and an utterance is currently active**, the bus emits a stored
    `speech.cancel` (carrying the active utterance's `utterance_id`, reason `"interrupt"`)
    followed by a stored `speech.speak` event under the same `call_id`, each with its own
    `seq`; the browser acks each. If no utterance is active, only `speech.speak` is emitted
    (one event), even when `interrupt == true`. Gestures with priority `< 90` are cancelled;
    gestures with priority `>= 90` survive.
  - Server emits a deterministic viseme timeline (`visemes[]`, §7.2), truncated so its end
    stays within `estimated_ms` (max 8000 ms). If a local TTS adapter is available in S3 it
    may attach an audio source/timeline; otherwise the browser uses the text-timeline
    fallback (`three-vrm-lip-sync`/phoneme heuristic) and plays silently until audio is
    unlocked.
  - The tool result reports `audio: { "requires_user_gesture": true, "mode": "unknown" }` at
    admission; the browser ack reports flat `audio: "muted_until_user_gesture"` / `"playing"` /
    `"unavailable"`. The tool never claims audio played.
- Cooldown: none for speech itself; rate limit applies.

#### `idle`

```json
{
  "name": "idle",
  "description": "Set the baseline idle mood posture and clear transient gestures/expressions and look-at overrides.",
  "inputSchema": {
    "type": "object",
    "additionalProperties": false,
    "required": ["mood_posture"],
    "properties": {
      "mood_posture": {
        "type": "string",
        "enum": ["neutral", "relaxed", "attentive", "curious", "tired", "playful"],
        "description": "Baseline body/face posture for idle life."
      }
    }
  }
}
```

- Effective priority: `10`. Channel: `idle` baseline.
- Cancels active gesture and transient emotion target (eases back to neutral baseline at
  release `k=5`), resets look-at to `camera`, cancels speech unless it has effective priority
  `90` (interrupt speech is allowed to finish).
- Unknown posture → `unsupported_mood_posture`.
- Not subject to cooldown; repeated calls simply update baseline.

### 5.3 Validation, result and error envelopes

Validation order: JSON shape/unknown fields → required fields/types → enum membership → numeric
bounds/int ranges → string limits/UTF-8/pattern/control chars → secret scan → rate limit →
cooldown admission. The first failure returns immediately; no side effects occur before
admission succeeds.

**Success (tool result `isError: false`):**

```json
{
  "ok": true,
  "accepted": true,
  "call_id": "f6f0b3a0-4e1a-4d3e-9b0a-9f8e7d6c5b4a",
  "tool": "play_gesture",
  "scheduled": {
    "gesture": "wave",
    "priority": 50,
    "variant_count": 2,
    "cooldown_ms": 4000
  },
  "cooldown": { "until_ms": 1767225604000, "remaining_ms": 0 },
  "delivered": { "subscribers": 1, "bus_seq": 41, "bus_seqs": [41] }
}
```

`delivered.subscribers` is the count at emit time. `delivered.bus_seq` is the last emitted
bus `seq` (and `delivered.bus_seqs` is the ordered list of stored event seqs — one entry for
normal calls and for interrupting `speak` when no utterance was active; two
`[cancel_seq, speak_seq]` only when interrupting an active utterance). Both are `null` for
non-error results with `accepted:false` (nothing emitted).

**Valid but refused by admission (`isError: false`):**

```json
{
  "ok": true,
  "accepted": false,
  "reason": "cooldown_active",
  "call_id": "…",
  "tool": "play_gesture",
  "retry_after_ms": 1320,
  "cooldown": { "until_ms": 1767225604000, "remaining_ms": 1320 }
}
```

Other `reason` values: `utterance_active`, `rate_limited` (with `retry_after_ms`).

**Invalid tool call (`CallToolResult.isError = true`):**

```json
{
  "ok": false,
  "call_id": "…",
  "tool": "play_gesture",
  "error": {
    "code": "unsupported_gesture",
    "message": "unsupported gesture 'backflip'",
    "field": "gesture",
    "allowed": ["nod", "shake_head", "wave", "shrug", "think", "present", "thumbs_up", "celebrate"]
  }
}
```

Error code table (all produce `isError: true` with HTTP/JSON-RPC success wrapper):

| Code | Trigger |
| --- | --- |
| `invalid_params` | Missing/wrong-type/unknown field, malformed arguments object, non-object arguments |
| `unsupported_emotion` | `express_emotion.emotion` not in enum (also `emotion_hint`) |
| `unsupported_gesture` | `play_gesture.gesture` not in enum |
| `unsupported_look_target` | `look_at.target` not in enum |
| `unsupported_mood_posture` | `idle.mood_posture` not in enum |
| `intensity_out_of_range` | `intensity` outside `[0.0, 1.0]` or non-finite |
| `duration_out_of_range` | `hold_sec` / `duration_sec` outside bounds or non-finite |
| `priority_out_of_range` | `priority` not integer in `1..=100` |
| `invalid_utterance_id` | Pattern/length violation |
| `empty_text` / `text_too_long` | `text` trim-empty or > 2000 UTF-8 bytes |
| `secret_detected` | `rusty_ai_core::secrets::scan_text_strict` finding in `speak.text` or `utterance_id` |
| `unknown_tool` | Unknown tool name (tool result error, not protocol error) |

Rate limit: token bucket of `20` calls/sec with burst `20`; overflow returns
`accepted:false, reason:"rate_limited"`, `retry_after_ms` deterministic under fake clock in
tests. (Documented as an anti-flood guard; normal LLM use is far below it.)

### 5.4 `avatar://capabilities` resource payload

`resources/read` returns:

```json
{
  "schema_version": 1,
  "catalog_version": "2026-12-26.1",
  "protocol": {
    "stdio": "2024-11-05",
    "http_streamable": "2025-03-26",
    "bus": "sse-v1",
    "envelope_version": 1
  },
  "model": {
    "format": "vrm",
    "spec": "1.0",
    "rig": ["humanoid"],
    "default_asset": "/avatar/placeholder.vrm",
    "fallback": "svg-2d",
    "local_only": true,
    "allowed_asset_prefix": "/avatar/"
  },
  "expressions": {
    "emotions": ["neutral", "happy", "angry", "sad", "relaxed", "surprised"],
    "default_intensity": 0.7,
    "intensity_range": [0.0, 1.0],
    "hold_sec_range": [0.2, 30.0],
    "default_hold_sec": 3.0,
    "priority": 30,
    "attack_k": 8.0,
    "release_k": 5.0,
    "cooldown_ms": {
      "neutral": 500, "happy": 800, "surprised": 800,
      "relaxed": 800, "sad": 1000, "angry": 1000
    },
    "override_flags": { "happy": "none", "angry": "none", "sad": "none", "relaxed": "none", "surprised": "block_blink" }
  },
  "gestures": {
    "clips": ["nod", "shake_head", "wave", "shrug", "think", "present", "thumbs_up", "celebrate"],
    "variants_per_clip": 2,
    "priority_range": [1, 100],
    "default_priority": 50,
    "cooldown_ms": {
      "nod": 2000, "shake_head": 2000, "shrug": 2500, "think": 3000,
      "present": 2500, "thumbs_up": 2500, "wave": 4000, "celebrate": 4000
    }
  },
  "look_at": {
    "targets": ["camera", "left", "right", "up", "down"],
    "default_target": "camera",
    "duration_sec_range": [0.2, 30.0],
    "default_duration_sec": 2.0,
    "target_degrees": {
      "camera": { "yaw": 0, "pitch": 0 },
      "left": { "yaw": -28, "pitch": 0 },
      "right": { "yaw": 28, "pitch": 0 },
      "up": { "yaw": 0, "pitch": 18 },
      "down": { "yaw": 0, "pitch": -18 }
    },
    "yaw_limit_deg": 35,
    "pitch_limit_deg": 20,
    "priority": 20
  },
  "speak": {
    "visemes": ["aa", "ih", "ou", "ee", "oh"],
    "max_utterance_id_bytes": 64,
    "max_text_bytes": 2000,
    "priority": 40,
    "interrupt_priority": 90,
    "audio_requires_user_gesture": true,
    "lipsync_modes": ["tts_phoneme_timeline", "three-vrm-lip-sync"],
    "default_lipsync_mode": "three-vrm-lip-sync"
  },
  "idle": {
    "mood_postures": ["neutral", "relaxed", "attentive", "curious", "tired", "playful"],
    "priority": 10,
    "blink_per_min_range": [8, 20],
    "breath_hz": 0.18,
    "saccade_rate_per_sec": [0.3, 1.2]
  },
  "brain": {
    "emotion_default_intensity": 0.7,
    "preferred_emotions_for_speech": ["happy", "relaxed", "neutral"]
  },
  "limits": {
    "tool_calls_per_sec": 20,
    "bus_ring_events": 64,
    "max_ack_bytes": 4096,
    "max_static_model_bytes": 16777216
  },
  "defaults": { "idle_mood_posture": "neutral", "look_at_target": "camera", "emotion": "neutral" }
}
```

The capabilities payload is the single source of truth for valid enums, bounds, cooldowns,
priority defaults, and UI hints. `catalog_version` changes whenever any value changes; the TS
catalog fixture test must be updated in the same commit.

### 5.5 Cooldown & priority behaviour summary

| Channel | Default priority | Cooldown authority | Preemption rule |
| --- | --- | --- | --- |
| `idle` baseline | 10 | none | Always sets baseline; clears transient emotion/gesture/look-at; does not cancel interrupting speech (priority 90). |
| `gaze` (look_at) | 20 | none (duration is hold) | Independent of body; newer look-at replaces target and resets hold; expiry returns to camera. |
| `emotion` (express_emotion) | 30 | Rust admission (per emotion) | Same channel: newest accepted expression cross-fades over 250 ms; `speak` emotion hint uses priority 35 while utterance is active, then releases to baseline/previous expression. |
| `speech` (speak) | 40 (90 on interrupt) | Rust busy check (`utterance_active`, estimated_ms window; cleared on interrupt/idle) | `interrupt:true` cancels previous speech + gestures < 90 immediately (40 ms fade), then starts; non-interrupt while active is refused. |
| `gesture` (play_gesture) | 50 caller 1..100 | Rust admission (per gesture family) | Browser arbiter: incoming `priority >= active.priority` preempts; lower priority is suppressed with ack `suppressed/lower_priority` (no queueing of long gestures; a gesture with < 150 ms remaining may finish first but still does not start the lower one). Equal priority preempts. |
| `visemes` | (driven by speech) | client timeline | Overrides mouth expression via `overrideMouth=block` while active; released on speech end/interrupt. |

Server admission is authoritative for schema validity, enum bounds, cooldown `retry_after_ms`,
and rate limits. The browser arbiter is authoritative for final priority resolution,
preemption of an already-running gesture, blending, and per-frame application, and reports the
outcome path so headless tests can assert both halves. Both use the same cooldown values from
the catalog; clock skew between server admission and browser playback is tolerated because the
browser also refuses to restart a clip before its local cooldown elapsed and acks `cooldown`.

A suppressed gesture ack (`suppressed/lower_priority`) is telemetry only: the server already
accepted the call and consumed its admission cooldown, and nothing is rolled back. Gestures
are transient, so the server does not persist a desired gesture state and `avatar_snapshot`
`desired` contains only non-transient `idle`/`emotion`/`look_at`. The browser does not emit a
second command or ack for preemption beyond the single `suppressed` ack for the suppressed
call.

---

## 6. Wire Protocol (Rust ↔ Browser Bus)

**Decision:** SSE (`GET /api/avatar/events`) for server→browser plus `POST /api/avatar/ack`
for browser→server. This reuses the existing Svelte SSE pattern, same-origin Host/CSRF
middleware, and `connect-src 'self' blob:` without adding a WebSocket dependency or `ws:` CSP
directive (open decision O3). A future WebSocket upgrade can be added behind the same envelope version;
nothing in the payloads assumes HTTP.

### 6.1 Envelope

Every SSE `data:` JSON (and every command/ack) uses:

```json
{
  "v": 1,
  "seq": 41,
  "ts_ms": 1767225600123,
  "type": "avatar_command",
  "call_id": "f6f0b3a0-4e1a-4d3e-9b0a-9f8e7d6c5b4a",
  "payload": {}
}
```

| Field | Type | Notes |
| --- | --- | --- |
| `v` | integer | Envelope version, currently `1`; unknown version is ignored with a warning log. |
| `seq` | integer (u64) \| null | Monotonic bus sequence for stored events (`avatar_command` / `avatar_error`) only: starts at 1 and increments once per stored event. `null` for `avatar_snapshot` and `avatar_ping`, which never advance `seq` and never enter the 64-event ring. |
| `ts_ms` | integer | Server wall clock milliseconds (`SystemTime`), for display only; ordering uses `seq`. |
| `type` | string | `avatar_command` \| `avatar_error` (stored, sequenced) and `avatar_snapshot` \| `avatar_ping` (unstored, unsequenced) from server; ack uses `type:"avatar_ack"` client→server. |
| `call_id` | string \| null | UUID of the originating tool call; null for snapshot/ping. All commands emitted for one tool call (e.g. `speech.cancel` + `speech.speak`) share the same `call_id`. |
| `payload` | object | Type-specific (§6.2). |

SSE framing:

- **Stored events** (`avatar_command`, `avatar_error`): `event: <type>\ndata: <compact JSON>\nid: <seq>\n\n`. They enter the 64-event ring and are the only frames that advance `seq`.
- **Snapshot and ping** (`avatar_snapshot`, `avatar_ping`): `event: <type>\ndata: <compact JSON>\n\n` with **no `id:` line** and envelope `seq: null`. They do not advance `seq`, do not enter the ring, and therefore never evict a command.
- **Fresh connect (no `Last-Event-ID`):** server sends `avatar_snapshot` with `last_seq = current head` (0 if empty), `gap: false`; then live events with `seq > last_seq`.
- **Reconnect with `Last-Event-ID: N`:** `N` must be a non-negative u64. Malformed/negative values → `400 invalid_last_event_id` (no stream). Let `head` be the current last stored `seq`, and `oldest` the oldest retained ring `seq`. If `N > head` (e.g. server restarted with a fresh bus), send only a snapshot with `last_seq = head`, `gap: true` (no replay). Otherwise send replay frames for ring entries with `seq > N` in ascending order (each with its `id: <seq>`), then send `avatar_snapshot` with `last_seq = head`, `gap = (N < oldest - 1)` (true when the ring evicted missed events), then resume live events with `seq > head`.
- **Client algorithm:** keep `lastAppliedSeq` (initially the `Last-Event-ID` value or 0). On a stored event: if `seq <= lastAppliedSeq`, ignore as duplicate (no ack); otherwise process, set `lastAppliedSeq = seq`, and ack. On `avatar_snapshot`: reconcile non-transient `desired` state (idle/emotion/look-at) with the snapshot; if `gap` is true or `snapshot.last_seq < lastAppliedSeq` (server restarted/fresh bus), reset `lastAppliedSeq = snapshot.last_seq`; otherwise set `lastAppliedSeq = max(lastAppliedSeq, snapshot.last_seq)`. Replay frames with `seq <= snapshot.last_seq` that arrived before the snapshot were already processed once; snapshot reconciliation updates only non-transient desired state and must not cancel or re-apply a transient gesture/speech already processed. After the snapshot (including a post-restart reset), live frames have `seq > lastAppliedSeq`. Snapshots never synthesise transient gestures or speech.
- Replay of a transient gesture/speech whose `expires_at_ms` (or speech `estimated_ms`) has already passed is acked `expired` and not played; a still-valid replay applies under the normal arbiter/cooldown rules. `gap: true` means older events were evicted and cannot be replayed; only snapshot `desired` reconciliation is possible.
- **Heartbeat:** `avatar_ping` every 15 s with `seq: null` and no `id:`; clients ignore its payload except for liveness.
- **Backpressure:** if a subscriber falls behind the broadcast (lags beyond the ring / per-subscriber queue > 128 frames), the server drops intermediate frames, emits a fresh `avatar_snapshot` with `gap: true`, and resumes from the current head. Bus-level failures that cannot be recovered by a snapshot emit a stored `avatar_error` (code `bus_overflow` / `subscriber_backpressure` / `unknown_kind`).

`avatar_snapshot` payload:

```json
{
  "v": 1,
  "seq": null,
  "ts_ms": 1767225600000,
  "type": "avatar_snapshot",
  "call_id": null,
  "payload": {
    "schema_version": 1,
    "catalog_version": "2026-12-26.1",
    "last_seq": 40,
    "gap": false,
    "subscribers": 1,
    "desired": {
      "idle": { "mood_posture": "neutral" },
      "emotion": { "emotion": "neutral", "intensity": 0.0, "hold_sec": 0 },
      "look_at": { "target": "camera", "duration_sec": 2.0 }
    },
    "cooldowns": {
      "emotions": { "happy": 1767225600800 },
      "gestures": { "wave": 1767225604000 }
    }
  }
}
```

`desired` is the server's latest admitted non-transient state (not the rendered 60 FPS state).
Gestures and speech are transient and appear only as replayable stored events, not in `desired`.

### 6.2 Command payloads

`avatar_command.payload.kind` is one of `motion.express`, `motion.gesture`, `motion.look_at`,
`speech.speak`, `speech.cancel`, `motion.idle`. Each includes `effective_priority` and
`expires_at_ms` where relevant (server clock; browser converts to remaining duration using
its own receipt time and `ts_ms` delta, clamping to `[0, duration]`).

```json
{
  "v": 1, "seq": 41, "ts_ms": 1767225600123, "type": "avatar_command",
  "call_id": "f6f0b3a0-…",
  "payload": {
    "kind": "motion.express",
    "effective_priority": 30,
    "emotion": "happy",
    "intensity": 0.7,
    "hold_ms": 3000,
    "cooldown_ms": 800,
    "expires_at_ms": 1767225603123
  }
}
```

| `kind` | Fields |
| --- | --- |
| `motion.express` | `emotion`, `intensity`, `hold_ms`, `cooldown_ms`, `effective_priority`, `expires_at_ms` |
| `motion.gesture` | `gesture`, `priority` (requested), `effective_priority`, `cooldown_ms`, `variant_count`, `expires_at_ms` |
| `motion.look_at` | `target`, `duration_ms`, `effective_priority`, `expires_at_ms` |
| `speech.speak` | `utterance_id`, `text`, `text_bytes`, `interrupt`, `emotion_hint`, `visemes` (ordered `[{"t_ms":0,"viseme":"ih","weight":0.8}]` relative to speech start, max 512 entries), `estimated_ms`, `effective_priority` (`40` or `90`) |
| `speech.cancel` | `utterance_id`, `reason` (`"interrupt"` \| `"idle"` \| `"superseded"`) |
| `motion.idle` | `mood_posture`, `effective_priority` (`10`), cancels transient channels as described in §5.2 |

`text` is included on the local SSE bus for fallback lipsync/subtitles; it is not persisted by
the server, not included in ack payloads or server logs, and has already passed
validation/secret scanning. Server docs/logs never print `speak.text`; a browser-local
inspector log may display the accepted text for the local user, and rejected secret-like
text is redacted everywhere (never shown in the browser log either). The server's bounded
in-memory ring holds stored events.

`avatar_error` payload (stored + sequenced; only for bus-level problems, not invalid tool
calls, which never reach the bus): `{ "code": "bus_overflow" | "unknown_kind" |
"subscriber_backpressure", "message": "..." }`.

### 6.3 Browser → server ack

`POST /api/avatar/ack` (same-origin, CSRF-protected, JSON body ≤ 4096 bytes):

```json
{
  "v": 1,
  "type": "avatar_ack",
  "seq": 41,
  "call_id": "f6f0b3a0-…",
  "status": "applied",
  "reason": null,
  "applied_at_ms": 1767225600180,
  "audio": "muted_until_user_gesture",
  "render": { "mode": "vrm", "fps": 60 }
}
```

- `status`: `applied` \| `suppressed` \| `rejected` \| `expired` \| `ignored`.
  Reasons: `lower_priority`, `cooldown_active`, `duplicate_seq`, `unsupported_kind`,
  `asset_unavailable`, `webgl_unavailable`.
- `audio` is optional, one of `locked` \| `muted_until_user_gesture` \| `playing` \| `unavailable`.
- **Validation:** exact fields and enums: required `v` (integer `1`), `type` (`"avatar_ack"`),
  `seq` (u64 ≥ 1), `call_id` (`^[A-Za-z0-9._:-]{1,64}$`), `status` (enum), `reason`
  (optional/null or enum string ≤ 120 chars), `applied_at_ms` (integer ≥ 0); optional `audio`
  (enum below); optional `render` (`{mode: "vrm" \| "svg-2d", fps: number 0..240}`).
  `additionalProperties: false`; body ≤ 4096 bytes. Unknown fields, wrong types, invalid enums,
  malformed JSON, missing fields → `400 invalid_ack`; oversized → `413`; cross-origin/bad Host
  → `403 csrf_rejected` / `invalid_host`. Validation failures never mutate stored ack state.
  Each stored event receives its own ack (including both `speech.cancel` and `speech.speak` for
  an interrupting call).
- Server keeps only the last ack per `call_id` (bounded map) + last global ack; an ack with
  `seq` lower than the stored ack for that call never overwrites it (monotonic guard).
  Response: `204 No Content` on success; `400`/`403`/`413` on malformed/cross-origin/oversized
  body. Errors use the existing `ApiError` JSON shape (`{error, code}`).
- Ack is best-effort; tool results never wait on a browser ack (the server has no browser
  dependency). The Avatar inspector polls `GET /api/avatar/status` (optional S2 small helper:
  subscribers, last_seq, last ack, catalog_version; no secrets); the capabilities resource is
  available at `GET /api/avatar/capabilities` for the UI and tests.

---

## 7. Motion Behaviour (Client-Side)

All values below are encoded in `catalog.ts` and the capabilities resource, so tests and the
implemented UI agree.

### 7.1 Motion Arbiter channels and damping

- Channels: `emotion` (face), `gesture` (body), `gaze` (eyes/head), `speech` (mouth/visemes),
  `idle` (baseline posture). Channels compose; only `gesture` resolves against its own active
  priority; `speech` interrupt has global cancel over gestures `< 90`.
- Frame step: `dt = clamp(raw_dt, 0, 0.1)`. Any non-finite/negative `raw_dt` is treated as 0.
- Frame-rate-independent smoothing: `alpha = 1 - exp(-k * dt)`; value += `(target - value) * alpha`.
  Emotion attack `k=8`, release `k=5`. Default intensity `0.7`; intensity clamped `[0,1]`.
- Only the newest accepted command per channel is retained; expiry timers release targets
  toward baseline. Expired gestures are removed and their weight fades over 120 ms.
- Priority: gesture accepts `priority >= active.priority`, else suppresses (reason
  `lower_priority`, ack `suppressed`). Equal priority preempts. A gesture that has < 150 ms
  left may finish without starting a lower-priority one (still suppressed). No long queue.
- Cooldown: browser also enforces local per-family cooldown from receive time; duplicate
  ack/log prevention uses `call_id` + `seq`.
- Determinism: `arbiter.step(dt, intents, nowMs)` is pure with injected time/RNG; stepping
  `[0.016]*60` vs `[0.032]*30` yields identical state within floating-point epsilon.

### 7.2 Look-at, procedural life, expressions, lipsync

- **Look-at:** target angles from capabilities. Eye first-order spring rate `k_eye = 18 s⁻¹`
  (`alpha = 1 - exp(-k_eye·dt)`, partition-invariant); head critically damped spring
  `k_head = 3.6 s⁻¹` (5× softer) applied with the analytic critically damped step
  (`y = x - target; e = exp(-ωdt); y₁ = (y + (v + ωy)·dt)·e; v₁ = ((v + ωy) - ω(y + (v + ωy)·dt))·e`),
  which is partition-invariant for a constant target; yaw limit ±35°, pitch limit ±20°.
  Eye crosses a saccade threshold (`> 2°`) first; head follows; micro-saccades (`0.3–1.2/s`,
  amplitude 0.4–1.2°) and a subtle VOR counter-rotation during head/gesture motion keep it
  alive. Expiry eases target back to camera. Invalid/NaN target falls back to camera.
- **Blink:** seeded stochastic scheduler with a rolling 60 s budget clamped to `8–20
  blinks/min` (next interval in `3.2–7.2 s`; if the rolling window already holds 20 blinks,
  wait until the oldest exits the window), blink duration 120–160 ms, 8% double-blink,
  suppressed while `surprised` hold sets `overrideBlink = block` or during a headless-safe
  forced blink channel. Blink value is a VRM 1.0 `blink` channel weight.
- **Breathing / micro-sway:** breathing ~`0.18 Hz` (chest/spine subtle rotation via spring
  bone or humanoid bone offsets), slow asymmetric sway `0.07–0.13 Hz`, tiny weight shift;
  seeded so tests are deterministic and the visual is not a metronome.
- **Expressions:** VRM 1.0 standard expressions `neutral/happy/angry/sad/relaxed/surprised`
  plus `aa/ih/ou/ee/oh` visemes and blink channels. Override flags per expression:
  - visemes set `overrideMouth = block` while speech timeline is active (mouth belongs to
    speech; emotion mouth shapes are blended only outside speech or at reduced weight);
  - `surprised` hold sets `overrideBlink = block`; other emotions leave blink running;
  - expressions never set `overrideLookAt = block` by default (gaze stays live); look-at
    blocks only when an authored expression explicitly closes eyes.
  After speech/cancel/end, override flags are cleared deterministically (no stuck mouth).
- **Lipsync:** `speak` payload carries a viseme timeline (from TTS phoneme timing if provided,
  otherwise a deterministic syllable heuristic from text; `aa ih ou ee oh`). `lip-sync.ts`
  advances with dt, ignores negative/out-of-order/expired times, releases mouth to zero within
  120 ms after the last segment, and cancels immediately on `speech.cancel`/interrupt.
  Fallback when no TTS phonemes exist: `three-vrm-lip-sync` or the same text-heuristic timeline;
  both use only the five VRM visemes. Audio never starts without the user-gesture unlock
  (§8.3); silent visemes still animate and acks report
  `audio: "muted_until_user_gesture"`.

### 7.3 Update order (per rendered frame)

```
1. AnimationMixer.update(dt)        // idle clip + gesture clip actions
2. arbiter.update(dt)               // channels, priority, cooldowns, expiry, damping
3. lookAt.update(dt)                // saccades, eye spring, softer head spring, VOR
4. applyExpressionsAndLipSync(dt)   // VRM expression weights + override flags + visemes
5. vrm.update(dt)                   // humanoid/look-at application, expression manager, spring bones
6. renderer.render(scene, camera)
```

VRM loading/creation happens once before the loop (lazy dynamic import so the console bundle is
not blocked on Three.js). `requestAnimationFrame` pauses when
`document.visibilityState !== "visible"` or the stage is offscreen, resuming with clamped `dt`.

---

## 8. Web Integration & Security

### 8.1 Where the stage goes in the existing Svelte app

Current `web/src/App.svelte` is a 58/42 split: chat pane (left) + inspector tabs `Mind`,
`Curiosity`, `Diffs`, `Traces` (right). Changes:

- **Left/chat pane (`ChatPane`):** `AvatarStage.svelte` mounts as a fixed-aspect (16:9,
  max-height ~36 vh; collapsible on small screens) hero region at the top of the chat pane,
  above the message list. It contains `<canvas>` (WebGL2), the 2D SVG fallback, a compact
  status chip row (`VRM`/`2D fallback`, `SSE connected`, `audio locked`, `60 fps`), and an
  **Enable audio** button (user-gesture unlock). The chat composer stays untouched.
- **Inspector:** add an `Avatar` tab (`AvatarInspector.svelte`) at the end of the existing tab
  list. This requires explicit edits in three places, not just adding an entry to the `tabs`
  array: (1) widen `InspectorTab` in `web/src/lib/app.svelte.ts` to include `'avatar'`,
  (2) add `{ id: 'avatar', label: 'Avatar' }` to the `tabs` array in `App.svelte` (arrow-key
  navigation then works from the existing `onTabKey`), and (3) add an explicit
  `{:else if app.tab === 'avatar'}<AvatarInspector />` branch before the current fallback
  `{:else}<TracesTab />` (otherwise the new tab would render `TracesTab`). It hosts the live MCP tool call log, the `avatar://capabilities` panel,
  and the inspector strip: current emotion (name + intensity + target/hold), look-at target +
  yaw/pitch, gesture + priority + progress, cooldown timers, speech/viseme/audio state, and
  bus health (`seq`, subscribers, last ack). This mirrors the HTML mockup and is the QA surface
  for AC1–AC8.
- Optionally the stage header shows the last expression/gesture label; the mockup's controls
  are not shipped in production UI (the LLM owns tools). For QA, the Avatar inspector may
  include a collapsed "Dev: send test tool call" panel gated to loopback/dev, or QA calls
  `curl`/MCP directly. **Decision for owner:** keep a small local "Dev tools" drawer in the
  inspector to make QA possible without an MCP client. (Recommended: yes, loopback only.)
- Component boundaries: `AvatarStage.svelte` imports `wire.ts` + lazily imports the controller;
  `AvatarInspector.svelte` imports `catalog.ts`/`wire.ts` store and reads telemetry. A shared
  lightweight rune state module (`lib/avatar/avatar.svelte.ts`) owns connection status, log
  entries, capabilities, and a throttled telemetry snapshot (no motion arrays in Svelte state).
- Cleanup: `onDestroy` closes `EventSource`, aborts in-flight VRM fetch, cancels rAF, calls
  `renderer.dispose()` / disposes geometry/materials/textures and VRM, disconnects
  `ResizeObserver`, closes `AudioContext` if owned by the stage. No globals leaked.

### 8.2 Local-only, asset confinement, CSP impact

- **Local-only:** the server remains loopback-bound by default (`validate_bind_addr`);
  `/mcp` and `/api/avatar/*` sit behind the existing strict Host/CSRF middleware and security
  headers. The browser connects only to its own origin; there is no CORS allowance and no
  configurable remote avatar URL.
- **No external fetch by default:** three.js, `@pixiv/three-vrm`, and
  `@pixiv/three-vrm-animation` are bundled by pnpm/Vite (no CDN, no import maps from network);
  the VRM loader is only invoked with a validated local path. `asset-policy.ts` allows only
  relative paths starting with `/avatar/`, ending in `.vrm` (model) or `.vrma` (clips), with
  no scheme, backslash, `..`, query, fragment, or control characters; rejects `http:`,
  `https:`, `//`, `data:`, `blob:` as asset inputs, absolute filesystem paths, and any
  non-allowlisted extension. MCP tools accept no URL/path parameters at all.
- **Static serving:** add `.vrm` and `.vrma` to `static_files::content_type_for` as
  `model/gltf-binary` and add an explicit confined `GET /avatar/*path` route in `routes/mod.rs`
  calling a new `static_files::handle_avatar_asset` that serves `avatar/<path>` through the
  existing `serve()` (canonical confinement, `MAX_STATIC_FILE_BYTES` 16 MiB cap, `no-cache`).
  `handle_fallback` remains single-segment-only and does not serve `/avatar/*`; the allowlist
  for this route is limited to `.vrm`/`.vrma` (unknown extensions 404; traversal paths 403/404;
  oversize 413). Assets live in `web/public/avatar/` → built into `web/dist/avatar/`.
  `ac7_security_headers_and_static_allowlist` in `avatar_routes.rs` must cover a two-segment
  `/avatar/<file>.vrm` 200, `/avatar/../index.html`, `/avatar/evil.txt`, and the size cap.
- **CSP delta:** current `CSP_POLICY` is
  `default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'`.
  Three.js/VRM embedded textures may be decoded via object URLs, local TTS playback may use a
  blob URL, and `GLTFLoader`/`ImageBitmapLoader` may `fetch(blob:)` for embedded textures, so
  the proposed policy (to be verified against a real VRM under CSP in S2 before pinning) is:
  `default-src 'self'; connect-src 'self' blob:; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self'`.
  - `connect-src 'self' blob:` covers same-origin SSE (`GET /api/avatar/events`), same-origin
    fetch, and blob-URL fetches from local loaders; it does not permit any network origin.
    No WebSocket scheme is added (O3).
  - `script-src 'self'` is unchanged: no inline script, no `unsafe-eval`, no WASM eval. Vite's
    `modulePreload.polyfill` remains disabled.
  - `img-src blob:` / `media-src blob:` cover decoded embedded textures and audio blobs only;
    they do not enable network access. Pin the exact final policy string in
    `CSP_POLICY` and assert equality in `crates/rusty-ai-web/tests/web_api.rs` (today it only
    contains-checks `script-src`), including that script-src never gains `unsafe-inline` /
    `unsafe-eval`.
  - WebGL/`<canvas>` needs no CSP directive; three.js does not require workers (DRACO/KTX2
    loaders are not used). If S2 discovers a required worker, stop and escalate before adding
    `worker-src`.
- **Input trust:** log rendering and inspector updates use DOM text nodes (`textContent`) for
  tool args, errors, capabilities, and log details; never `innerHTML` with tool-supplied text.
  `speak.text` is rendered as text only; no HTML/Markdown rendering in the avatar stage.

### 8.3 Audio user-gesture requirement

- Browsers block audio until a user gesture. The stage creates no `AudioContext` at load time.
  The **Enable audio** button calls `new AudioContext()` + `resume()` inside the click handler
  and records `audioUnlocked = true`; only then may `speak` play TTS/fallback audio.
- Before unlock, `speak` still runs the viseme timeline silently and the browser ack reports
  flat `audio: "muted_until_user_gesture"` (tool admission reports `audio.mode: "unknown"`
  plus `requires_user_gesture: true`). After unlock, a `speak` plays local audio (if an audio
  source/timeline is attached) or stays silent with visemes if no TTS adapter exists; acks
  report `playing` or `unavailable` accordingly. Audio levels are low by default and the
  button doubles as mute/unmute if the owner wants silence.
- TTS source decision is deferred (O5): default S3 ships the timeline/viseme path; a local TTS
  adapter (e.g. synthesized audio + phoneme timing) plugs into `audio.ts` without changing MCP
  schemas or the wire protocol.

### 8.4 Interactive UX mockup

`docs/mockups/avatar-motion-mockup.html` is a single self-contained file (inline CSS/JS,
Canvas 2D placeholder avatar, no network requests, no real VRM/Three). It demonstrates the
proposed UX for owner approval:

- avatar stage with expression, gesture, look-at, speak (with audio-gesture unlock), and idle
  controls each mapped to its MCP tool name and exact params;
- live **MCP tool calls** log showing request args, `CallToolResult` (`ok`/`cooldown`/
  `suppressed`/`isError`), bus `seq`, and expandable raw JSON;
- **`avatar://capabilities`** panel rendered from the same catalog (emotions, gestures,
  visemes, look-at targets, mood postures, limits) with a "Read resource" action;
- live **inspector strip** (current emotion intensity, look-at target + yaw/pitch, gesture
  priority/progress, cooldown timers, speech/audio/viseme state, bus health);
- negative-input buttons (unknown emotion, unknown gesture, unknown look-at target, oversize
  text, secret-like text, low-priority suppression, rapid repeat cooldown) so error UX is
  visible.

Open it by double-clicking the file (`file://`) — it must not require a server or internet.

---

## 9. Assets & Licensing Strategy

- **No `.vrm`/`.vrma` binary is committed in the design slice.** The mockup uses a stylized
  Canvas 2D placeholder and needs no assets.
- **S2/S3/S4 default:** if no owner-approved model exists, the stage runs with the 2D SVG
  fallback and all controls/bus/logs fully functional. This keeps the feature shippable without
  third-party licensing risk.
- **Placeholder VRM:** prefer an in-repo, original low-poly humanoid VRM 1.0 model authored
  for this project (or a truly CC0 model) placed at `web/public/avatar/placeholder.vrm`, with
  a provenance entry in `web/public/avatar/ASSETS.md` (source URL, license, author, date,
  SHA-256, permitted redistribution). Do **not** vendor VRoid sample models or any asset whose
  license restricts redistribution/commercial use without explicit owner approval; verify
  license text before committing. `.vrma` gesture clips likewise must be original, CC0, or
  licensed with attribution, 2 variants per gesture family, and listed with SHA-256 in
  `ASSETS.md`.
- If binaries should stay out of Git (repo already treats large datasets/models via DVC),
  `.vrm`/`.vrma` can be gitignored under `web/public/avatar/` with only `ASSETS.md` and
  `.gitkeep` committed; the stage then uses the 2D fallback until the owner drops a model in
  locally. **Owner decision O4.**
- Every asset request goes through `asset-policy.ts`; a missing/corrupt model triggers the
  fallback banner (AC8) rather than a broken canvas.

---

## 10. Test Seams & Exact Verification Commands

### 10.1 Test seams

| Seam | Location | Why it is testable headlessly |
| --- | --- | --- |
| Catalog/capabilities JSON | `rusty-ai-avatar::catalog` | Pure data + snapshot/equality tests; checked-in golden fixture asserted by both Rust and Vitest (`catalog.test.ts`). |
| Validation | `rusty-ai-avatar::validate::validate_intent(tool, args)` | Pure function over `serde_json::Value`; no I/O, exhaustive invalid cases. |
| Admission/cooldown/rate limit | `rusty-ai-avatar::admission::Admission` with `Clock` trait | Inject `FakeClock`; assert deterministic `retry_after_ms` and no emission for throttled/rejected calls. |
| Bus | `rusty-ai-avatar::bus::AvatarBus` | Bounded broadcast + ring; unit tests for seq/ring/replay; HTTP integration with ephemeral TCP + reqwest SSE. |
| MCP handlers | `rusty-ai-avatar::mcp` + `service` | Call with in-memory stdio (`tokio::io::duplex`/`Cursor`) or real axum `/mcp`; assert `CallToolResult` JSON. |
| Motion arbiter | `web/src/lib/avatar/arbiter.ts` | Pure deterministic step function, no DOM/three. Vitest node. |
| Look-at / procedural / lip-sync | `look-at.ts`, `procedural.ts`, `lip-sync.ts` | Pure math with seeded RNG and injected times. Vitest node. |
| Asset policy / wire parser | `asset-policy.ts`, `wire.ts` | Pure URL validator + SSE frame parser; Vitest node. |
| Three controller | `three/avatar-controller.ts` | Thin adapter; covered by browser QA-AC7/AC8 plus optional Playwright later. No GPU requirement in unit gates. |
| Routes/security | `rusty-ai-web::routes` + existing middleware | Reuse `web_api.rs` ephemeral server pattern; assert Host/CSRF/CSP/body limit. |

### 10.2 Exact commands

Rust (from repo root):

```sh
cargo test -p rusty-ai-avatar --test mcp_contract
cargo test -p rusty-ai-avatar --test validation
cargo test -p rusty-ai-avatar --test event_bus
cargo test -p rusty-ai-avatar --test headless_e2e
cargo test -p rusty-ai-avatar
cargo test -p rusty-ai-web --test avatar_routes
cargo test -p rusty-ai-web --test web_api
cargo test -p rusty-ai-cli --test cli_integration
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

Web (from repo root; `vitest` and `"test": "vitest run"` are added in `web/package.json` by
S2, and `pnpm --dir web install` is required once):

```sh
pnpm --dir web install
pnpm --dir web run test -- src/lib/avatar/catalog.test.ts
pnpm --dir web run test -- src/lib/avatar/arbiter.test.ts
pnpm --dir web run test -- src/lib/avatar/look-at.test.ts src/lib/avatar/procedural.test.ts
pnpm --dir web run test -- src/lib/avatar/lip-sync.test.ts
pnpm --dir web run test -- src/lib/avatar/asset-policy.test.ts
pnpm --dir web run test
pnpm --dir web check
pnpm --dir web build
```

Use `pnpm --dir web run test -- <files>` (not the `pnpm --dir web test` shorthand) so argument
forwarding is unambiguous with pnpm 10 and the newly added `test` script.

Manual end-to-end (after S4):

```sh
pnpm --dir web install
pnpm --dir web build
rusty-ai web --bind 127.0.0.1:8082
# second shell — live UI path (shares AvatarBus with the browser SSE stream):
curl -sS -X POST http://127.0.0.1:8082/mcp \
  -H 'content-type: application/json' -H 'accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
curl -sS http://127.0.0.1:8082/api/avatar/capabilities | head
# headless/offline stdio path (separate in-process bus, no browser subscriber):
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | rusty-ai mcp-avatar
```

Browser QA: follow QA-AC1..QA-AC8 in §2 against the running console, and open
`docs/mockups/avatar-motion-mockup.html` directly to confirm the proposed UX.

Note on current tree: the test targets named for AC1–AC8 do not exist in this design-only
slice; they are the required gates for S1–S4. Existing baseline tests that must remain green:
`cargo test -p rusty-ai-web --test web_api` and `cargo test --workspace`.

---

## 11. Open Decisions for Owner

| # | Decision | Recommendation | Impact if deferred |
| --- | --- | --- | --- |
| **O1** | New crate `crates/rusty-ai-avatar` vs code inside `rusty-ai-web` | New crate (clean domain boundary, fast headless CI, CLI reuse). | S1 module layout; changing later is a move, not a rewrite. |
| **O2** | Adopt `rmcp` vs extend the existing hand-rolled JSON-RPC 2.0 pattern (`rusty-ai-memory`) | Use `rmcp` per research decision, pinned in workspace `Cargo.toml`; verify it supports Streamable HTTP and both negotiated versions (stdio `2024-11-05`, HTTP `2025-03-26`+). Note there is no `rmcp` in `Cargo.lock` yet, so S1 must verify offline/vendor availability. Fallback: same tool/resource contract with the existing minimal JSON-RPC server if `rmcp` cannot be fetched (HTTP transport would still need a newer protocol version). | Blocks S1 start; wire contract unchanged either way. |
| **O3** | SSE + POST ack vs WebSocket for the Rust↔browser bus | SSE + POST ack now (reuses SSE pattern, same-origin, `connect-src 'self' blob:`). | WebSocket would require adding `ws:` CSP directives and a new connection/CSRF path. |
| **O4** | Placeholder `.vrm`/`.vrma` binaries committed or gitignored/local-only | Ship 2D fallback by default; commit only original/CC0 assets with `ASSETS.md` provenance and SHA-256 if binaries are approved; otherwise keep them gitignored and local. | Affects S4 packaging and asset size; stage works without any model. |
| **O5** | TTS/audio source in S3 (silent viseme + timeline only vs local TTS adapter) | Ship silent viseme timeline + user-gesture audio path first; add a local TTS adapter behind `audio.ts` when a local engine is chosen. | S3 scope; MCP/wire schemas unchanged. |
| **O6** | MCP protocol versions per transport | stdio advertises `2024-11-05` for parity with `rusty-ai-memory`; Streamable HTTP advertises `2025-03-26`+ via `rmcp` negotiation. Revisit once the memory MCP server upgrades. | Client handshake compatibility; AC1 asserts both declared versions. |
| **O7** | Keep a loopback-only "Dev: send test tool call" drawer in the Avatar inspector | Yes — small, clearly labelled, makes QA-AC2/QA-AC4 possible without an external MCP client; enabled on loopback, disabled in remote-bind mode. | QA convenience only; not required for MCP functionality. |
| **O8** | Exact gesture set, variants, and cooldown timings (owner/art sign-off) | Accept the 8-gesture/2-variant set and timings in §5 as v1; adjust via `catalog_version` bump. | Motion clip production and cap resource values. |
| **O9** | Should stdio `rusty-ai mcp-avatar` forward to a running `rusty-ai web` bus so a child stdio MCP client can drive the live UI? | No for v1: document `/mcp` (HTTP) as the live-UI endpoint and keep stdio offline/headless-only. Add an env-gated forwarding client later only if a host requires stdio. | If deferred, stdio child MCP hosts cannot drive the browser avatar; they validate/cache locally only. |
