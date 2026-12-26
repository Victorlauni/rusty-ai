<script lang="ts">
  import { onMount } from 'svelte';
  import { app, applyTheme, startPolling, type InspectorTab } from './lib/app.svelte';
  import TopBar from './components/TopBar.svelte';
  import PingBanner from './components/PingBanner.svelte';
  import ChatPane from './components/ChatPane.svelte';
  import MindTab from './components/MindTab.svelte';
  import CuriosityTab from './components/CuriosityTab.svelte';
  import DiffsTab from './components/DiffsTab.svelte';
  import TracesTab from './components/TracesTab.svelte';
  import AvatarInspector from './components/AvatarInspector.svelte';

  const tabs: Array<{ id: InspectorTab; label: string }> = [
    { id: 'mind', label: 'Mind' },
    { id: 'curiosity', label: 'Curiosity' },
    { id: 'diffs', label: 'Diffs' },
    { id: 'traces', label: 'Traces' },
    { id: 'avatar', label: 'Avatar' }
  ];

  onMount(() => {
    applyTheme(app.theme);
    return startPolling();
  });

  function onTabKey(e: KeyboardEvent): void {
    const idx = tabs.findIndex((t) => t.id === app.tab);
    if (e.key === 'ArrowRight') app.tab = tabs[(idx + 1) % tabs.length]!.id;
    else if (e.key === 'ArrowLeft') app.tab = tabs[(idx + tabs.length - 1) % tabs.length]!.id;
    else return;
    e.preventDefault();
  }
</script>

<div class="shell">
  <TopBar />
  <PingBanner />

  <div class="mobile-switch" role="tablist" aria-label="Console view">
    <button
      class="seg {app.pane === 'chat' ? 'on' : ''}"
      role="tab"
      aria-selected={app.pane === 'chat'}
      onclick={() => (app.pane = 'chat')}>Chat</button
    >
    <button
      class="seg {app.pane === 'inspector' ? 'on' : ''}"
      role="tab"
      aria-selected={app.pane === 'inspector'}
      onclick={() => (app.pane = 'inspector')}>Mind Inspector</button
    >
  </div>

  <main class="split" data-pane={app.pane}>
    <section class="pane chat-pane" aria-label="Chat with Rusty">
      <ChatPane />
    </section>

    <section class="pane inspector" aria-label="Mind inspector">
      <div class="tabbar" role="tablist" aria-label="Inspector tabs" tabindex="-1" onkeydown={onTabKey}>
        {#each tabs as t (t.id)}
          <button
            class="tab {app.tab === t.id ? 'on' : ''}"
            role="tab"
            id={`tab-${t.id}`}
            aria-selected={app.tab === t.id}
            aria-controls="inspector-panel"
            tabindex={app.tab === t.id ? 0 : -1}
            onclick={() => (app.tab = t.id)}
          >
            {t.label}
          </button>
        {/each}
      </div>
      <div class="panel" id="inspector-panel" role="tabpanel" aria-labelledby={`tab-${app.tab}`}>
        {#if app.tab === 'mind'}
          <MindTab />
        {:else if app.tab === 'curiosity'}
          <CuriosityTab />
        {:else if app.tab === 'diffs'}
          <DiffsTab />
        {:else if app.tab === 'avatar'}
          <AvatarInspector />
        {:else}
          <TracesTab />
        {/if}
      </div>
    </section>
  </main>
</div>

<style>
  .shell {
    height: 100%;
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .split {
    flex: 1 1 auto;
    min-height: 0;
    display: grid;
    grid-template-columns: 58fr 42fr;
    gap: 12px;
    padding: 0 12px 12px;
  }
  .pane {
    min-height: 0;
    min-width: 0;
    display: flex;
    flex-direction: column;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
  }
  .tabbar {
    display: flex;
    gap: 2px;
    padding: 6px 8px 0;
    border-bottom: 1px solid var(--border);
    background: var(--surface-2);
  }
  .tab {
    background: none;
    border: 0;
    border-bottom: 2px solid transparent;
    color: var(--muted);
    padding: 8px 14px;
    cursor: pointer;
    font-weight: 600;
    border-radius: 8px 8px 0 0;
  }
  .tab:hover {
    color: var(--text);
  }
  .tab.on {
    color: var(--accent-text);
    border-bottom-color: var(--accent);
    background: var(--surface);
  }
  .panel {
    flex: 1 1 auto;
    min-height: 0;
    overflow-y: auto;
    padding: 12px;
  }
  .mobile-switch {
    display: none;
  }

  @media (max-width: 900px) {
    .mobile-switch {
      display: flex;
      gap: 6px;
      padding: 0 12px 8px;
    }
    .seg {
      flex: 1;
      padding: 8px;
      border-radius: 10px;
      border: 1px solid var(--border-strong);
      background: var(--surface-2);
      color: var(--text-dim);
      cursor: pointer;
      font-weight: 600;
    }
    .seg.on {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent-text);
    }
    .split {
      grid-template-columns: 1fr;
    }
    .split[data-pane='chat'] .inspector {
      display: none;
    }
    .split[data-pane='inspector'] .chat-pane {
      display: none;
    }
  }
</style>
