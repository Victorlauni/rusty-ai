<script lang="ts">
  import { untrack } from 'svelte';
  import {
    addCuriosity,
    dropCuriosity,
    getCuriosity,
    getExplorationJournal,
    getExplorations,
    parkCuriosity
  } from '../lib/api';
  import { app, bumpData, errText, notify, refreshMind, runAction } from '../lib/app.svelte';
  import { fmtAgo, fmtTime, titleCase } from '../lib/format';
  import { renderMarkdown } from '../lib/markdown';
  import type {
    CuriosityDomain,
    CuriosityItem,
    CuriosityStatus,
    ExplorationRun,
    JournalResponse
  } from '../lib/types';

  const filters: Array<CuriosityStatus | 'all'> = ['all', 'queued', 'exploring', 'explored', 'parked', 'dropped'];
  const domains: CuriosityDomain[] = ['owner_notes', 'ai_tech', 'philosophy', 'culture', 'serendipity'];

  let filter = $state<CuriosityStatus | 'all'>('queued');
  let items = $state<CuriosityItem[]>([]);
  let runs = $state<ExplorationRun[]>([]);
  let dbPresent = $state(true);
  let loading = $state(true);
  let error = $state<string | null>(null);
  let busyId = $state<number | null>(null);

  let showForm = $state(false);
  let saving = $state(false);
  let formError = $state<string | null>(null);
  let form = $state({ topic: '', question: '', domain: 'owner_notes' as CuriosityDomain, priority: '', source_url: '' });

  let journal = $state<JournalResponse | null>(null);
  let journalRun = $state<ExplorationRun | null>(null);
  let journalLoading = $state(false);
  let journalError = $state<string | null>(null);

  async function load(): Promise<void> {
    loading = true;
    try {
      const [c, e] = await Promise.all([getCuriosity(filter, 100), getExplorations(15)]);
      items = c.items;
      runs = e.runs;
      dbPresent = c.db_present && e.db_present;
      error = null;
    } catch (err) {
      error = errText(err);
    } finally {
      loading = false;
    }
  }

  // Reload on mount, filter change, and after any global data bump.
  $effect(() => {
    void filter;
    void app.dataVersion;
    untrack(() => void load());
  });

  async function submit(e: Event): Promise<void> {
    e.preventDefault();
    formError = null;
    const topic = form.topic.trim();
    const question = form.question.trim();
    if (!topic || !question) {
      formError = 'Topic and question are both required.';
      return;
    }
    const prioRaw = form.priority.trim();
    let priority: number | undefined;
    if (prioRaw !== '') {
      if (!/^\d+$/.test(prioRaw)) {
        formError = 'Priority must be a whole number between 1 and 100.';
        return;
      }
      const parsed = Number.parseInt(prioRaw, 10);
      if (!Number.isFinite(parsed) || parsed < 1 || parsed > 100) {
        formError = 'Priority must be between 1 and 100.';
        return;
      }
      priority = parsed;
    }
    saving = true;
    try {
      const res = await addCuriosity({
        topic,
        question,
        domain: form.domain,
        ...(priority !== undefined ? { priority } : {}),
        ...(form.source_url.trim() ? { source_url: form.source_url.trim() } : {})
      });
      notify('success', res.deduplicated ? `"${res.item.topic}" was already queued (updated).` : `Added rabbit hole "${res.item.topic}".`, 6000);
      form = { topic: '', question: '', domain: 'owner_notes', priority: '', source_url: '' };
      showForm = false;
      void refreshMind();
      bumpData();
    } catch (err) {
      formError = errText(err);
    } finally {
      saving = false;
    }
  }

  async function setStatus(item: CuriosityItem, kind: 'park' | 'drop'): Promise<void> {
    busyId = item.id;
    try {
      await (kind === 'park' ? parkCuriosity(item.id) : dropCuriosity(item.id));
      void refreshMind();
      bumpData();
    } catch (err) {
      notify('error', errText(err));
    } finally {
      busyId = null;
    }
  }

  async function openJournal(run: ExplorationRun): Promise<void> {
    journalRun = run;
    journal = null;
    journalError = null;
    journalLoading = true;
    try {
      journal = await getExplorationJournal(run.id);
    } catch (err) {
      journalError = errText(err);
    } finally {
      journalLoading = false;
    }
  }

  function closeJournal(): void {
    journalRun = null;
    journal = null;
    journalError = null;
  }

  function noveltyClass(score: number | null): string {
    if (score === null) return '';
    return score >= 70 ? 'ok' : score >= 40 ? 'warn' : '';
  }

  function statusClass(s: string): string {
    return s === 'completed' ? 'ok' : s === 'failed' ? 'bad' : s === 'running' ? 'warn' : '';
  }
</script>

<div class="stack">
  {#if journalRun}
    <div class="card journal">
      <div class="row">
        <strong class="grow">Thought Journal &middot; run #{journalRun.id}</strong>
        <button class="btn sm" onclick={closeJournal}>Back</button>
      </div>
      {#if journalLoading}
        <p class="muted"><span class="spinner"></span> Loading journal...</p>
      {:else if journalError}
        <div class="alert error">{journalError}</div>
      {:else if journal}
        <p class="muted small mono">{journal.journal_rel_path}</p>
        {#if journal.truncated}<div class="alert warn small">Journal truncated at 256 KiB.</div>{/if}
        <div class="md doc">{@html renderMarkdown(journal.content)}</div>
      {/if}
    </div>
  {:else}
    <div class="row">
      <strong class="grow">Rabbit holes</strong>
      <button class="btn ghost sm" onclick={load} disabled={loading}>Refresh</button>
      <button class="btn primary sm" onclick={() => (showForm = !showForm)} aria-expanded={showForm}>
        {showForm ? 'Cancel' : '+ Add Rabbit Hole'}
      </button>
    </div>

    {#if showForm}
      <form class="card form" onsubmit={submit}>
        <div>
          <label class="label" for="cu-topic">Topic</label>
          <input id="cu-topic" type="text" bind:value={form.topic} maxlength="200" placeholder="e.g. Why do octopuses dream?" required />
        </div>
        <div>
          <label class="label" for="cu-question">Question</label>
          <textarea id="cu-question" rows="2" bind:value={form.question} maxlength="1000" placeholder="What do you want Rusty to dig into?" required></textarea>
        </div>
        <div class="grid3">
          <div>
            <label class="label" for="cu-domain">Domain</label>
            <select id="cu-domain" bind:value={form.domain}>
              {#each domains as d (d)}<option value={d}>{titleCase(d)}</option>{/each}
            </select>
          </div>
          <div>
            <label class="label" for="cu-priority">Priority (1-100, optional)</label>
            <input
              id="cu-priority"
              type="text"
              inputmode="numeric"
              pattern="[0-9]*"
              bind:value={form.priority}
              placeholder="default (50)"
            />
          </div>
          <div>
            <label class="label" for="cu-url">Source URL (optional)</label>
            <input id="cu-url" type="url" bind:value={form.source_url} placeholder="https://..." />
          </div>
        </div>
        {#if formError}<div class="alert error small" role="alert">{formError}</div>{/if}
        <div class="row">
          <button class="btn primary" type="submit" disabled={saving}>
            {#if saving}<span class="spinner"></span>{/if}Queue it
          </button>
        </div>
      </form>
    {/if}

    <div class="row" role="group" aria-label="Filter by status">
      {#each filters as f (f)}
        <button class="chip {filter === f ? 'active' : ''}" onclick={() => (filter = f)} aria-pressed={filter === f}>{f}</button>
      {/each}
    </div>

    {#if error}<div class="alert error" role="alert">{error}</div>{/if}
    {#if !dbPresent && !loading}
      <div class="alert warn small">state.db does not exist yet - it is created the first time Rusty explores or you add a rabbit hole.</div>
    {/if}

    {#if loading && items.length === 0}
      <div class="empty"><span class="spinner"></span> Loading...</div>
    {:else if items.length === 0}
      <div class="empty">No {filter === 'all' ? '' : filter} curiosities. Add a rabbit hole to get Rusty digging.</div>
    {:else}
      <ul class="list">
        {#each items as it (it.id)}
          <li class="card item">
            <div class="row">
              <strong class="grow">{it.topic}</strong>
              <span class="chip {it.status === 'queued' ? 'active' : ''}">{it.status}</span>
            </div>
            <div class="small">{it.question}</div>
            <div class="row small muted">
              <span class="chip">{titleCase(it.domain)}</span>
              <span>prio {it.priority}</span>
              <span>&middot; {it.source_kind}</span>
              {#if it.attempts > 0}<span>&middot; {it.attempts} attempt{it.attempts === 1 ? '' : 's'}</span>{/if}
              {#if it.source_url}<span class="url mono" title={it.source_url}>&middot; {it.source_url}</span>{/if}
            </div>
            <div class="row">
              {#if it.status === 'queued' || it.status === 'parked'}
                <button class="btn sm amber" onclick={() => runAction('explore')} disabled={app.action !== null} title="Explore the next queued item now">Explore Now</button>
              {/if}
              {#if it.status !== 'parked' && it.status !== 'dropped'}
                <button class="btn sm" onclick={() => setStatus(it, 'park')} disabled={busyId === it.id}>Park</button>
              {/if}
              {#if it.status !== 'dropped'}
                <button class="btn sm danger" onclick={() => setStatus(it, 'drop')} disabled={busyId === it.id}>Drop</button>
              {/if}
            </div>
          </li>
        {/each}
      </ul>
    {/if}

    <div class="row"><strong class="grow">Recent explorations</strong></div>
    {#if runs.length === 0}
      <div class="empty">No exploration runs yet.</div>
    {:else}
      <ul class="list">
        {#each runs as r (r.id)}
          <li class="card item">
            <div class="row">
              <strong>Run #{r.id}</strong>
              <span class="chip {statusClass(r.status)}">{r.status}</span>
              {#if r.novelty_score !== null}
                <span class="chip {noveltyClass(r.novelty_score)}" title="Novelty score (0-100)">novelty {r.novelty_score}</span>
              {/if}
              {#if r.belief_updated}<span class="chip active">belief updated</span>{/if}
              {#if r.followups_spawned > 0}<span class="chip">+{r.followups_spawned} follow-ups</span>{/if}
              <span class="grow"></span>
              <span class="muted small" title={fmtTime(r.started_at_ms)}>{fmtAgo(r.started_at_ms)}</span>
            </div>
            {#if r.teaser}<div class="small">{r.teaser}</div>{:else if r.thought_summary}<div class="small muted">{r.thought_summary}</div>{/if}
            {#if r.error_text}<div class="alert error small">{r.error_text}</div>{/if}
            {#if r.journal_rel_path}
              <div><button class="btn sm" onclick={() => openJournal(r)}>Open Thought Journal</button></div>
            {/if}
          </li>
        {/each}
      </ul>
    {/if}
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
  .form {
    display: flex;
    flex-direction: column;
    gap: 10px;
    border-color: var(--accent);
  }
  .grid3 {
    display: grid;
    grid-template-columns: 1.2fr 0.7fr 1.5fr;
    gap: 8px;
  }
  @media (max-width: 560px) {
    .grid3 {
      grid-template-columns: 1fr;
    }
  }
  .url {
    max-width: 220px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .doc {
    margin-top: 8px;
  }
</style>
