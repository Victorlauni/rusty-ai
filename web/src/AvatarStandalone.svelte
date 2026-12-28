<script lang="ts">
  import { onMount } from 'svelte';
  import AvatarStage from './components/AvatarStage.svelte';
  import { app, applyTheme } from './lib/app.svelte';

  onMount(() => {
    applyTheme(app.theme);
  });
</script>

<svelte:head>
  <title>Rusty Avatar - Standalone Stage</title>
</svelte:head>

<main class="standalone-shell">
  <header class="standalone-bar">
    <span class="brand"><span class="orb"></span> Rusty Avatar</span>
    <span class="muted small">standalone stage · same-origin SSE + MCP control plane</span>
    <span class="grow"></span>
    <a class="btn ghost sm" href="/">Open console</a>
  </header>
  <div class="standalone-stage">
    <AvatarStage standalone />
  </div>
  <p class="muted small standalone-hint">
    Standalone mount of <code>AvatarStage.svelte</code>; transport can be swapped for a desktop shell
    by providing another <code>AvatarTransport</code> to <code>AvatarWireClient</code>.
  </p>
</main>

<style>
  .standalone-shell {
    min-height: 100%;
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 14px;
    max-width: 980px;
    margin: 0 auto;
  }
  .standalone-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-weight: 700;
  }
  .orb {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 12px var(--accent);
  }
  .grow {
    flex: 1 1 auto;
  }
  .standalone-stage {
    min-width: 0;
  }
  .standalone-hint {
    margin: 0 2px;
  }
</style>
