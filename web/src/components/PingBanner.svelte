<script lang="ts">
  import { app, dismissPing, pullPingIntoChat } from '../lib/app.svelte';
  import { fmtAgo, titleCase } from '../lib/format';
  import { renderMarkdown } from '../lib/markdown';
  import type { OutboxMessage } from '../lib/types';

  let working = $state<number | null>(null);
  const visible = $derived(app.pings.slice(0, 3));
  const hidden = $derived(Math.max(0, app.pings.length - visible.length));

  async function pull(p: OutboxMessage): Promise<void> {
    working = p.id;
    try {
      await pullPingIntoChat(p);
    } finally {
      working = null;
    }
  }

  async function dismiss(p: OutboxMessage): Promise<void> {
    working = p.id;
    try {
      await dismissPing(p);
    } finally {
      working = null;
    }
  }
</script>

{#if visible.length > 0}
  <section class="calls" aria-label="Amadeus calling">
    {#each visible as p (p.id)}
      <article class="call">
        <div class="head row">
          <span class="ring" aria-hidden="true"></span>
          <strong class="calling">Amadeus Calling</strong>
          <span class="chip warn" title="Why this ping fired">{titleCase(p.trigger_kind)}</span>
          <span class="chip" title="Initiative Gate score (threshold depends on rhythm profile)">
            Initiative score {p.score}
          </span>
          <span class="chip muted-chip" title={p.reason}>{titleCase(p.rhythm_profile)}</span>
          <span class="muted small">{fmtAgo(p.created_at_ms)}</span>
        </div>
        <div class="msg md">{@html renderMarkdown(p.message)}</div>
        <div class="reason muted small"><span class="label inline">Gate reason</span> {p.reason}</div>
        <div class="row actions">
          <button class="btn primary" onclick={() => pull(p)} disabled={working === p.id}>
            {#if working === p.id}<span class="spinner"></span>{/if}Pull into Chat
          </button>
          <button class="btn" onclick={() => dismiss(p)} disabled={working === p.id}>Dismiss</button>
        </div>
      </article>
    {/each}
    {#if hidden > 0}
      <p class="muted small more">+{hidden} more waiting in the outbox</p>
    {/if}
  </section>
{/if}

<style>
  .calls {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 0 12px 12px;
  }
  .call {
    border: 1px solid var(--amber);
    background: linear-gradient(135deg, var(--amber-soft), var(--accent-soft));
    border-radius: 14px;
    padding: 10px 14px;
    box-shadow: 0 0 0 1px var(--amber-soft), var(--glow);
  }
  .head {
    margin-bottom: 4px;
  }
  .calling {
    color: var(--amber);
    letter-spacing: 0.03em;
  }
  .ring {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--amber);
    --orb: var(--amber);
    animation: pulse-glow 1.6s ease-in-out infinite;
  }
  .muted-chip {
    max-width: 180px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .msg {
    font-size: 14.5px;
    margin: 4px 0;
  }
  .reason {
    margin-bottom: 8px;
  }
  .label.inline {
    display: inline;
    margin: 0 4px 0 0;
  }
  .actions {
    gap: 8px;
  }
  .more {
    margin: 0;
    text-align: center;
  }
</style>
