<script lang="ts">
  import { app, clearNotice, runAction, toggleTheme } from '../lib/app.svelte';
  import { energyLevel, titleCase } from '../lib/format';

  const name = $derived(app.mind?.name ?? 'Rusty');
  const mood = $derived(app.mind?.mood ?? '-');
  const energy = $derived(app.mind?.energy ?? '-');
  const pings = $derived(app.pings.length);
  const level = $derived(energyLevel(app.mind?.energy));

  type Orb = 'ok' | 'degraded' | 'offline';
  const orb: Orb = $derived(app.health ? (app.health.status === 'ok' ? 'ok' : 'degraded') : 'offline');
  const orbLabel = $derived(
    orb === 'ok'
      ? 'All systems ready'
      : orb === 'degraded'
        ? 'Degraded - proxy or memory not ready'
        : 'Web server unreachable'
  );

  const proxyOk = $derived(app.health?.proxy_reachable ?? false);
  const memoryOk = $derived(app.health?.memory_dir_present ?? false);
  const embedder = $derived(app.health ? `${app.health.embedder_active} / ${app.health.embedder_dim}d` : 'unknown');
  const busy = $derived(app.action !== null);
</script>

<header class="topbar">
  <div class="brand">
    <span class="orb {orb}" role="img" aria-label={orbLabel} title={orbLabel}></span>
    <div class="brand-text">
      <strong class="title">{name}</strong>
      <span class="muted small">Amadeus Console</span>
    </div>
  </div>

  <div class="pill mood" title="Mood and energy from mind-state.json">
    <span class="mood-text">{titleCase(mood)}</span>
    <span class="dot-sep" aria-hidden="true">&middot;</span>
    <span class="muted">{energy}</span>
    <span
      class="meter"
      role="meter"
      aria-label="Energy level"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={level}
    >
      <span class="meter-fill" style:width="{level}%"></span>
    </span>
  </div>

  <div class="ready" aria-label="Readiness">
    <span class="chip {proxyOk ? 'ok' : 'bad'}" title={app.health?.proxy_url ?? 'proxy status unknown'}>
      <span class="led"></span>Proxy / Model {proxyOk ? 'ready' : 'offline'}
    </span>
    <span class="chip {app.health ? 'ok' : 'bad'}" title="Active embedder">
      <span class="led"></span>Embedder {embedder}
    </span>
    <span class="chip {memoryOk ? 'ok' : 'warn'}" title="memory/ repository">
      <span class="led"></span>Memory {memoryOk ? 'ok' : 'missing'}
    </span>
  </div>

  <div class="spacer"></div>

  {#if pings > 0}
    <span class="ping-badge" role="status" aria-live="polite">
      <span class="ping-dot"></span>{pings} Proactive {pings === 1 ? 'Ping' : 'Pings'}
    </span>
  {/if}

  <button class="btn amber" onclick={() => runAction('explore')} disabled={busy} aria-busy={app.action === 'explore'}>
    {#if app.action === 'explore'}<span class="spinner"></span>Exploring...{:else}Explore Now{/if}
  </button>
  <button class="btn" onclick={() => runAction('heartbeat')} disabled={busy} aria-busy={app.action === 'heartbeat'}>
    {#if app.action === 'heartbeat'}<span class="spinner"></span>Pulsing...{:else}Heartbeat{/if}
  </button>
  <button
    class="btn ghost icon"
    onclick={toggleTheme}
    aria-label={`Switch to ${app.theme === 'dark' ? 'light' : 'dark'} theme`}
    title="Toggle theme"
  >
    {app.theme === 'dark' ? '\u2600' : '\u263E'}
  </button>
</header>

{#if app.notice}
  <div class="notice-wrap">
    <div class="alert {app.notice.kind} notice" role="status" aria-live="polite">
      <span class="grow">{app.notice.text}</span>
      <button class="btn ghost sm" onclick={clearNotice} aria-label="Dismiss message">&times;</button>
    </div>
  </div>
{/if}
{#if !app.health && app.healthError}
  <div class="notice-wrap">
    <div class="alert error notice" role="alert">{app.healthError}</div>
  </div>
{/if}

<style>
  .topbar {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    padding: 10px 14px;
    margin: 12px 12px 12px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand-text {
    display: flex;
    flex-direction: column;
    line-height: 1.15;
  }
  .title {
    font-size: 16px;
    letter-spacing: 0.02em;
  }
  .orb {
    --orb: var(--accent);
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #fde68a 0%, var(--orb) 48%, #3b0764 100%);
    animation: pulse-glow 2.8s ease-in-out infinite;
    flex: none;
  }
  .orb.degraded {
    --orb: var(--amber);
  }
  .orb.offline {
    --orb: var(--danger);
    animation-duration: 1.2s;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 999px;
    background: var(--accent-soft);
    border: 1px solid var(--accent);
  }
  .mood-text {
    color: var(--accent-text);
    font-weight: 700;
  }
  .dot-sep {
    color: var(--muted);
  }
  .meter {
    width: 54px;
    height: 6px;
    border-radius: 99px;
    background: var(--surface-3);
    overflow: hidden;
    margin-left: 4px;
  }
  .meter-fill {
    display: block;
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--amber));
    transition: width 0.4s ease;
  }
  .ready {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .led {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
  }
  .spacer {
    flex: 1 1 0;
  }
  .ping-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 12px;
    border-radius: 999px;
    background: var(--amber-soft);
    border: 1px solid var(--amber);
    color: var(--amber);
    font-weight: 700;
    animation: pulse-glow 1.8s ease-in-out infinite;
    --orb: var(--amber);
  }
  .ping-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--amber);
    animation: blink 1.2s ease-in-out infinite;
  }
  .icon {
    font-size: 16px;
    padding: 4px 10px;
  }
  .notice-wrap {
    padding: 0 12px 10px;
  }
  .notice {
    display: flex;
    align-items: center;
    gap: 8px;
  }
</style>
