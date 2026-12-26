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