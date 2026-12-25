# Sandboxed Computer Use Tiers (Dual-Boot Windows 11 + Linux)

Choose the lowest-privilege tier that satisfies the task. Never grant unattended desktop control to untrusted web content.

## Tier 1: Web Automation (`Browser Use` MCP)

- **Use for:** Reading JS-rendered docs, form drafts, web lookups, isolated browser sessions on **Windows or Linux**.
- **Wiring:** Run `rusty-ai render-configs`, then optionally enable `mcp-browser-use` pointed at the loopback trace proxy `http://127.0.0.1:8081/v1`.
- **Safety:** Do not submit payments, change credentials, or bypass anti-bot/CAPTCHA checks. Require human confirmation before irreversible submissions.

## Tier 2: Light Native Desktop (`dsh` Built-in Computer Use)

- **Use for:** Trusted local desktop apps where per-app approval is appropriate.
- **Wiring:** Enable the **Computer use** built-in plugin inside DeepSeek Harness (`cua-mcp` profile).
- **Mandatory Gate:** Keep `DSH_CUA_CONSENT=elicit` in `.env`, `rusty-ai brief --backend dsh`, and generated templates from `rusty-ai schedule render` so every app interaction requires explicit human approval. Never set `DSH_CUA_CONSENT=allow` for general proactive runs.

## Tier 3: Untrusted / Isolated Execution (`NVIDIA NOCA` + Multipass VM)

- **Use for:** Untrusted websites, unknown scripts, or multi-step autonomous desktop experiments.
- **Operator Host:** Run the `noca` Go CLI in **WSL2** (when booted into Windows) or **directly on Linux** (when booted into Linux).
- **Trust Separation:** Keep API credentials out of the VM; run the agent sandbox inside NVIDIA OpenShell; execute desktop/browser/terminal actions inside a disposable Multipass VM (Hyper-V on Windows, KVM/QEMU on Linux).
- **Safety Controls:** Observation-bound clicks, reconcile-instead-of-replay, exact-call approvals, and evidence-gated completion.
