<script lang="ts">
  import { app, refreshMind } from '../lib/app.svelte';
  import { energyLevel, fmtTime, titleCase } from '../lib/format';
  import { renderMarkdown } from '../lib/markdown';

  const m = $derived(app.mind);
  const level = $derived(energyLevel(m?.energy));
</script>

<div class="stack">
  <div class="row">
    <strong class="grow">Live mind-state</strong>
    <button class="btn ghost sm" onclick={refreshMind}>Refresh</button>
  </div>

  {#if !m}
    {#if app.mindError}
      <div class="alert error" role="alert">{app.mindError}</div>
    {:else}
      <div class="empty"><span class="spinner"></span> Loading mind...</div>
    {/if}
  {:else}
    {#if !m.memory_dir_present}
      <div class="alert warn">The <code>memory/</code> directory was not found - showing defaults.</div>
    {/if}
    {#if m.mind_state_error}
      <div class="alert warn">mind-state.json problem: {m.mind_state_error}</div>
    {/if}

    {#if m.identity_proposal_branches.length > 0}
      <div class="card proposals">
        <div class="row">
          <span class="chip warn">{m.identity_proposal_branches.length} identity proposal {m.identity_proposal_branches.length === 1 ? 'branch' : 'branches'} pending</span>
          <span class="muted small">Review with Git; SOUL/VALUES are never edited directly.</span>
        </div>
        <ul class="branches mono small">
          {#each m.identity_proposal_branches as b (b)}<li>{b}</li>{/each}
        </ul>
      </div>
    {/if}

    <div class="card">
      <div class="grid2">
        <div>
          <span class="label">Mood</span>
          <span class="chip active">{titleCase(m.mood)}</span>
        </div>
        <div>
          <span class="label">Proactive rhythm</span>
          <span class="chip">{titleCase(m.proactive_rhythm)}</span>
        </div>
      </div>
      <div class="energy">
        <span class="label">Energy &middot; {m.energy}</span>
        <div class="bar" role="meter" aria-label="Energy" aria-valuemin={0} aria-valuemax={100} aria-valuenow={level}>
          <div class="fill" style:width="{level}%"></div>
        </div>
      </div>
      <div class="stats">
        <div><strong>{m.pending_pings}</strong><span>pending pings</span></div>
        <div><strong>{m.queued_curiosities}</strong><span>queued rabbit holes</span></div>
        <div><strong>{m.exploration_runs}</strong><span>explorations</span></div>
        <div><strong>{m.belief_count}</strong><span>beliefs</span></div>
        <div><strong>{m.episode_count}</strong><span>episodes</span></div>
      </div>
      <p class="muted small meta">
        Last ping: {m.last_ping_at ?? 'never'} &middot; mind-state updated {m.mind_state.updated_at}
        &middot; embedder {m.active_embedder.active_name} ({m.active_embedder.active_dim}d)
      </p>
    </div>

    <div class="card">
      <span class="label">Active obsessions</span>
      <div class="row">
        {#each m.active_obsessions as o (o)}<span class="chip active">{o}</span>{:else}<span class="muted small">none right now</span>{/each}
      </div>
      <span class="label gap">Running jokes</span>
      <div class="row">
        {#each m.running_jokes as j (j)}<span class="chip">{j}</span>{:else}<span class="muted small">none yet</span>{/each}
      </div>
      <span class="label gap">Recent callbacks</span>
      <div class="row">
        {#each m.recent_callbacks as c (c)}<span class="chip">{c}</span>{:else}<span class="muted small">none yet</span>{/each}
      </div>
      <span class="label gap">Curiosity domains</span>
      <div class="row">
        {#each m.curiosity_domains as d (d)}<span class="chip">{d}</span>{/each}
      </div>
    </div>

    <details class="card" open>
      <summary>Beliefs <span class="muted small">({m.belief_count})</span></summary>
      {#if m.beliefs_present && m.beliefs_text}
        <div class="md doc">{@html renderMarkdown(m.beliefs_text)}</div>
      {:else}
        <p class="muted small">No BELIEFS.md yet - Rusty forms beliefs through exploration.</p>
      {/if}
    </details>

    <details class="card">
      <summary>SOUL.md <span class="chip small">read-only</span></summary>
      {#if m.soul_present && m.soul_preview}
        <pre class="doc plain">{m.soul_preview}</pre>
      {:else}
        <p class="muted small">SOUL.md not found.</p>
      {/if}
    </details>

    <details class="card">
      <summary>VALUES.md <span class="chip small">read-only</span></summary>
      {#if m.values_present && m.values_preview}
        <pre class="doc plain">{m.values_preview}</pre>
      {:else}
        <p class="muted small">VALUES.md not found.</p>
      {/if}
    </details>

    {#if m.recent_episodes.length > 0}
      <details class="card">
        <summary>Recent episodes <span class="muted small">({m.episode_count})</span></summary>
        <ul class="episodes">
          {#each m.recent_episodes as e (e.rel_path + e.heading)}
            <li>
              <code class="path">{e.rel_path}</code>
              {#if e.heading}<strong> {e.heading}</strong>{/if}
              <div class="muted small">{e.excerpt}</div>
            </li>
          {/each}
        </ul>
      </details>
    {/if}

    {#if m.warnings.length > 0 || m.truncated_sections.length > 0}
      <div class="alert warn small">
        {#each m.warnings as w (w)}<div>{w}</div>{/each}
        {#if m.truncated_sections.length > 0}<div>Truncated: {m.truncated_sections.join(', ')}</div>{/if}
      </div>
    {/if}
    <p class="muted small">Snapshot {fmtTime(Date.now())}. Auto-refreshes every 10 s.</p>
  {/if}
</div>

<style>
  .grid2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .energy {
    margin-top: 10px;
  }
  .bar {
    height: 10px;
    border-radius: 99px;
    background: var(--surface-3);
    overflow: hidden;
  }
  .fill {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--amber));
    transition: width 0.4s ease;
  }
  .stats {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(92px, 1fr));
    gap: 8px;
    margin-top: 12px;
  }
  .stats div {
    display: flex;
    flex-direction: column;
    padding: 6px 8px;
    border-radius: 8px;
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .stats strong {
    font-size: 18px;
    color: var(--accent-text);
  }
  .stats span {
    font-size: 11px;
    color: var(--muted);
  }
  .meta {
    margin: 10px 0 0;
  }
  .gap {
    margin-top: 12px;
  }
  details > summary {
    cursor: pointer;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .doc {
    margin: 10px 0 0;
    max-height: 340px;
    overflow: auto;
  }
  .plain {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    color: var(--text-dim);
    font-size: 12.5px;
  }
  .proposals {
    border-color: var(--amber);
    background: var(--amber-soft);
  }
  .branches {
    margin: 8px 0 0;
    padding-left: 18px;
  }
  .episodes {
    list-style: none;
    margin: 8px 0 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .path {
    color: var(--amber);
  }
</style>
