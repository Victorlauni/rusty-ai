<script lang="ts">
  import { untrack } from 'svelte';
  import { getTraces, tagTrace } from '../lib/api';
  import { app, bumpData, errText, notify } from '../lib/app.svelte';
  import { fmtAgo, fmtMs, fmtNum, fmtTime } from '../lib/format';
  import type { TraceSummary, TraceTagKind } from '../lib/types';

  type Filter = 'all' | TraceTagKind;
  const filters: Filter[] = ['all', 'gold', 'edited', 'rejected'];

  let filter = $state<Filter>('all');
  let traces = $state<TraceSummary[]>([]);
  let dbPresent = $state(true);
  let loading = $state(true);
  let error = $state<string | null>(null);
  let busyId = $state<number | null>(null);
  let editing = $state<Record<number, string | undefined>>({});

  async function load(): Promise<void> {
    loading = true;
    try {
      const res = await getTraces(filter === 'all' ? undefined : filter, 40);
      traces = res.traces;
      dbPresent = res.db_present;
      error = null;
    } catch (err) {
      error = errText(err);
    } finally {
      loading = false;
    }
  }

  $effect(() => {
    void filter;
    void app.dataVersion;
    untrack(() => void load());
  });

  async function tag(t: TraceSummary, kind: TraceTagKind, edited?: string): Promise<void> {
    busyId = t.id;
    try {
      await tagTrace(String(t.id), edited ? { tag: kind, edited_response: edited } : { tag: kind });
      editing[t.id] = undefined;
      notify('success', `Trace #${t.id} tagged ${kind}.`, 4000);
      bumpData();
    } catch (err) {
      notify('error', errText(err));
    } finally {
      busyId = null;
    }
  }

  function tagClass(k: TraceTagKind | null): string {
    return k === 'gold' ? 'warn' : k === 'edited' ? 'active' : k === 'rejected' ? 'bad' : '';
  }

  function statusClass(s: string): string {
    return s === 'ok' || s === 'completed' || s === 'success' ? 'ok' : /err|fail|abort|timeout/i.test(s) ? 'bad' : '';
  }
</script>

<div class="stack">
  <div class="row">
    <strong class="grow">Proxy traces</strong>
    <button class="btn ghost sm" onclick={load} disabled={loading}>Refresh</button>
  </div>

  <div class="row" role="group" aria-label="Filter by tag">
    {#each filters as f (f)}
      <button class="chip {filter === f ? 'active' : ''}" onclick={() => (filter = f)} aria-pressed={filter === f}>{f}</button>
    {/each}
  </div>

  {#if error}<div class="alert error" role="alert">{error}</div>{/if}
  {#if !dbPresent && !loading}
    <div class="alert warn small">state.db does not exist yet - traces appear once the proxy has served a chat.</div>
  {/if}

  {#if loading && traces.length === 0}
    <div class="empty"><span class="spinner"></span> Loading traces...</div>
  {:else if traces.length === 0}
    <div class="empty">No {filter === 'all' ? '' : filter} traces yet.</div>
  {:else}
    <ul class="list">
      {#each traces as t (t.id)}
        <li class="card item">
          <div class="row">
            <strong class="mono">#{t.id}</strong>
            <span class="chip {statusClass(t.status)}">{t.status}</span>
            {#if t.latest_tag}<span class="chip {tagClass(t.latest_tag)}">{t.latest_tag}</span>{/if}
            <span class="chip">{t.source}</span>
            {#if t.truncated}<span class="chip warn">truncated</span>{/if}
            <span class="grow"></span>
            <span class="muted small" title={fmtTime(t.created_at_ms)}>{fmtAgo(t.created_at_ms)}</span>
          </div>
          <div class="metrics small muted">
            <span title="Time to first token">TTFT {fmtMs(t.ttft_ms)}</span>
            <span>total {fmtMs(t.total_ms)}</span>
            <span>{fmtNum(t.prompt_tokens)} in / {fmtNum(t.completion_tokens)} out</span>
            {#if t.model}<span class="mono">{t.model}</span>{/if}
            {#if t.free_vram_mib !== null}<span>{fmtNum(t.free_vram_mib)} MiB free</span>{/if}
          </div>
          {#if t.response_preview}
            <div class="preview small">{t.response_preview}{t.preview_truncated ? '...' : ''}</div>
          {/if}
          {#if t.error_text}<div class="alert error small">{t.error_text}</div>{/if}

          <div class="row">
            <button class="btn sm" disabled={busyId === t.id} onclick={() => tag(t, 'gold')}>&#9733; Gold</button>
            <button class="btn sm" disabled={busyId === t.id} onclick={() => (editing[t.id] = t.response_preview ?? '')}>&#9998; Edit</button>
            <button class="btn sm" disabled={busyId === t.id} onclick={() => tag(t, 'rejected')}>&#10005; OOC</button>
          </div>
          {#if editing[t.id] !== undefined}
            <div class="editbox">
              <label class="label" for={`te-${t.id}`}>Corrected reply</label>
              <textarea id={`te-${t.id}`} rows="4" bind:value={editing[t.id]}></textarea>
              <div class="row">
                <button class="btn primary sm" disabled={busyId === t.id || !(editing[t.id] ?? '').trim()} onclick={() => tag(t, 'edited', (editing[t.id] ?? '').trim())}>Save correction</button>
                <button class="btn ghost sm" onclick={() => (editing[t.id] = undefined)}>Cancel</button>
              </div>
            </div>
          {/if}
        </li>
      {/each}
    </ul>
  {/if}
</div>

<style>
  .list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .item {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .metrics {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
  }
  .preview {
    padding: 6px 9px;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    color: var(--text-dim);
    max-height: 120px;
    overflow: auto;
  }
  .editbox {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 8px;
    border: 1px solid var(--accent);
    border-radius: 10px;
  }
</style>
