<script lang="ts">
  import { untrack } from 'svelte';
  import { getDiffs } from '../lib/api';
  import { app, errText } from '../lib/app.svelte';
  import { fmtNum } from '../lib/format';
  import type { GitDiffsReport } from '../lib/types';

  let report = $state<GitDiffsReport | null>(null);
  let loading = $state(true);
  let error = $state<string | null>(null);
  let selected = $state(0);
  let limit = $state(10);

  async function load(): Promise<void> {
    loading = true;
    try {
      report = await getDiffs(limit);
      if (selected >= report.commits.length) selected = 0;
      error = null;
    } catch (err) {
      error = errText(err);
    } finally {
      loading = false;
    }
  }

  $effect(() => {
    void app.dataVersion;
    void limit;
    untrack(() => void load());
  });

  type LineKind = 'add' | 'del' | 'hunk' | 'meta' | 'ctx';
  function classify(line: string): LineKind {
    if (line.startsWith('@@')) return 'hunk';
    if (line.startsWith('+++') || line.startsWith('---') || line.startsWith('diff --git') || line.startsWith('index ') || line.startsWith('new file') || line.startsWith('deleted file') || line.startsWith('similarity') || line.startsWith('rename ')) return 'meta';
    if (line.startsWith('+')) return 'add';
    if (line.startsWith('-')) return 'del';
    return 'ctx';
  }

  const commit = $derived(report?.commits[selected] ?? null);
  const lines = $derived(commit ? commit.patch.split('\n') : []);
</script>

<div class="stack">
  <div class="row">
    <strong class="grow">memory/ timeline <span class="muted small">(read-only)</span></strong>
    <label class="sr-only" for="diff-limit">Commits to load</label>
    <select id="diff-limit" class="limit" bind:value={limit}>
      <option value={5}>5</option>
      <option value={10}>10</option>
      <option value={25}>25</option>
      <option value={50}>50</option>
    </select>
    <button class="btn ghost sm" onclick={load} disabled={loading}>Refresh</button>
  </div>

  {#if error}<div class="alert error" role="alert">{error}</div>{/if}

  {#if loading && !report}
    <div class="empty"><span class="spinner"></span> Reading git history...</div>
  {:else if report}
    {#if !report.memory_dir_present || !report.is_git_repo}
      <div class="alert warn">{report.warnings.join(' ') || 'memory/ is not a Git repository.'}</div>
    {:else}
      <div class="card">
        <div class="row">
          <span class="chip active mono">{report.branch ?? 'detached'}</span>
          <span class="chip {report.dirty ? 'warn' : 'ok'}">{report.dirty ? 'uncommitted changes' : 'clean'}</span>
          <span class="muted small">{fmtNum(report.total_patch_bytes)} bytes of patch{report.truncated ? ' (truncated)' : ''}</span>
        </div>
        {#if report.changed_files.length > 0}
          <details class="dirty">
            <summary class="small">{report.changed_files.length} changed file{report.changed_files.length === 1 ? '' : 's'}</summary>
            <ul class="mono small">{#each report.changed_files as f (f)}<li>{f}</li>{/each}</ul>
          </details>
        {/if}
        {#each report.warnings as w (w)}<div class="small muted">{w}</div>{/each}
      </div>

      {#if report.commits.length === 0}
        <div class="empty">No commits yet.</div>
      {:else}
        <ol class="timeline" aria-label="Commits">
          {#each report.commits as c, i (c.sha)}
            <li>
              <button class="commit {i === selected ? 'on' : ''}" onclick={() => (selected = i)} aria-current={i === selected}>
                <span class="sha mono">{c.short_sha}</span>
                <span class="subject">{c.subject}</span>
                <span class="muted small">{c.author} &middot; {c.date}</span>
              </button>
            </li>
          {/each}
        </ol>

        {#if commit}
          <div class="card patch-card">
            <div class="row">
              <strong class="grow">{commit.subject}</strong>
              <span class="mono small muted" title={commit.sha}>{commit.short_sha}</span>
            </div>
            {#if commit.truncated}<div class="alert warn small">Patch truncated to stay within the size cap.</div>{/if}
            {#if commit.patch.trim() === ''}
              <p class="muted small">No textual changes (empty or binary commit).</p>
            {:else}
              <pre class="patch" aria-label="Unified diff">{#each lines as line, i (i)}<span class="ln {classify(line)}">{line === '' ? ' ' : line}
</span>{/each}</pre>
            {/if}
          </div>
        {/if}
      {/if}
    {/if}
  {/if}
</div>

<style>
  .limit {
    width: auto;
    padding: 3px 8px;
  }
  .timeline {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .commit {
    width: 100%;
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 2px 10px;
    text-align: left;
    padding: 7px 10px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--surface);
    cursor: pointer;
  }
  .commit:hover {
    border-color: var(--accent);
  }
  .commit.on {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  .commit .muted {
    grid-column: 2;
  }
  .sha {
    color: var(--amber);
    font-weight: 700;
  }
  .subject {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .patch {
    margin: 8px 0 0;
    padding: 8px 0;
    max-height: 420px;
    overflow: auto;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 12px;
    line-height: 1.45;
    tab-size: 4;
  }
  .ln {
    display: block;
    padding: 0 10px;
    white-space: pre;
    color: var(--text-dim);
  }
  .ln.add {
    background: var(--add-bg);
    color: var(--add-fg);
  }
  .ln.del {
    background: var(--del-bg);
    color: var(--del-fg);
  }
  .ln.hunk {
    background: var(--hunk-bg);
    color: var(--hunk-fg);
    font-weight: 600;
  }
  .ln.meta {
    color: var(--muted);
  }
  .dirty ul {
    margin: 4px 0 0;
    padding-left: 18px;
  }
</style>
