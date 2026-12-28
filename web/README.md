# Amadeus Console (`web/`)

Svelte 5 + Vite + TypeScript frontend for the `rusty-ai web` localhost API. Zero UI frameworks,
zero CDN requests (works fully offline), lean custom CSS with design tokens.

```powershell
pnpm install
pnpm check        # svelte-check + TypeScript
pnpm build        # emits dist/ (served by `rusty-ai web` at /)
pnpm dev          # Vite dev server on 127.0.0.1:5173, proxies /api -> 127.0.0.1:8082
```

`rusty-ai web` serves `web/dist` automatically (override with `--web-dir <path>`). If
`dist/index.html` is missing it falls back to a built-in status page.

Set `RUSTY_AI_API=http://127.0.0.1:18082` to point the dev proxy at a different backend.
## Avatar stage (Slice S2)

`AvatarStage.svelte` mounts an imperative Three.js + `@pixiv/three-vrm` controller in the chat
pane, with a 2D SVG fallback when WebGL2 or the VRM asset is unavailable. The Avatar inspector
tab shows capabilities (`GET /api/avatar/capabilities`), live MCP commands/acks, and a
loopback-only dev drawer that posts real `tools/call` requests to `/mcp`.

- `pnpm test` — Vitest unit tests for the pure motion domain (AC4/AC5/AC7 asset policy, wire).
- Standalone stage route for a future desktop pet / kiosk: open `/?avatar=1` (or `#avatar`).
- `AvatarStage.svelte` is self-contained and can be mounted without the console layout; the wire
  client depends on the `AvatarTransport` interface so a desktop shell can swap EventSource/fetch.
- VRM binary assets are Slice S4; until then the stage exercises the 2D fallback path.
- Slice S3 adds the viseme timeline engine (`lip-sync.ts`: `aa/ih/ou/ee/oh` weights,
  `estimated_ms` + 150 ms grace, interrupt handling, 120 ms mouth release, stale/invalid frame
  safety) and the audio gate (`audio.ts`). Audio stays locked with zero `AudioContext` activity
  until the Stage/Inspector **Enable audio** control is clicked; speech acks report
  `muted_until_user_gesture` before the gesture and `playing`/`unavailable` after. S3 ships the
  silent viseme timeline only (no local TTS engine/network calls); a future local-TTS adapter
  plugs into `AudioAdapter`/`setAvatarAudioAdapter`.
