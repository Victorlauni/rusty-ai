<script lang="ts">
  import { tick } from 'svelte';
  import { app, clearChat, retryLast, sendChat, stopChat, tagMessage, traceRef } from '../lib/app.svelte';
  import type { ChatMessage } from '../lib/app.svelte';
  import { fmtScore } from '../lib/format';
  import { renderMarkdown } from '../lib/markdown';
  import type { TraceTagKind } from '../lib/types';
  import AvatarStage from './AvatarStage.svelte';

  let draft = $state('');
  let listEl: HTMLDivElement | undefined = $state();
  let stickToBottom = true;

  // Inline "✎ Edit" correction box state, keyed by message id.
  let editing = $state<Record<string, string | undefined>>({});
  let tagging = $state<Record<string, boolean | undefined>>({});

  const lastId = $derived(app.messages.length ? app.messages[app.messages.length - 1]!.id : null);

  function onScroll(): void {
    if (!listEl) return;
    stickToBottom = listEl.scrollHeight - listEl.scrollTop - listEl.clientHeight < 80;
  }

  // Autoscroll while content streams in, unless the user scrolled up.
  $effect(() => {
    // Track message count and the streaming message's growing content.
    void app.messages.length;
    void app.messages[app.messages.length - 1]?.content;
    if (stickToBottom) {
      void tick().then(() => {
        if (listEl) listEl.scrollTop = listEl.scrollHeight;
      });
    }
  });

  async function submit(): Promise<void> {
    const text = draft;
    if (!text.trim() || app.streaming) return;
    draft = '';
    stickToBottom = true;
    await sendChat(text);
  }

  function onKey(e: KeyboardEvent): void {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      void submit();
    }
  }

  async function quickTag(m: ChatMessage, tag: TraceTagKind): Promise<void> {
    tagging[m.id] = true;
    try {
      await tagMessage(m, tag);
    } finally {
      tagging[m.id] = false;
    }
  }

  function startEdit(m: ChatMessage): void {
    editing[m.id] = m.content;
  }

  async function saveEdit(m: ChatMessage): Promise<void> {
    const corrected = (editing[m.id] ?? '').trim();
    if (!corrected) return;
    tagging[m.id] = true;
    try {
      if (await tagMessage(m, 'edited', corrected)) editing[m.id] = undefined;
    } finally {
      tagging[m.id] = false;
    }
  }

  const tagLabel: Record<TraceTagKind, string> = { gold: '\u2605 Gold', edited: '\u270E Edited', rejected: '\u2715 OOC' };
</script>

<div class="chat">
  <div class="bar row">
    <strong>Chat with {app.mind?.name ?? 'Rusty'}</strong>
    <span class="muted small mono" title="Session id sent with each request">session {app.sessionId.slice(0, 8)}</span>
    <span class="grow"></span>
    <button class="btn ghost sm" onclick={clearChat} disabled={app.messages.length === 0}>New session</button>
  </div>

  <AvatarStage />

  <div class="list" bind:this={listEl} onscroll={onScroll} aria-live="polite" aria-label="Conversation">
    {#if app.messages.length === 0}
      <div class="empty hero">
        <div class="hero-orb" aria-hidden="true"></div>
        <p><strong>Say hi to {app.mind?.name ?? 'Rusty'}.</strong></p>
        <p class="small">
          Replies stream live from the local model with hybrid memory recall. Tag good answers with
          <span class="chip">&#9733; Gold</span>, fix bad ones with <span class="chip">&#9998; Edit</span>, or flag
          <span class="chip">&#10005; OOC</span> to feed the evolution loop.
        </p>
      </div>
    {/if}

    {#each app.messages as m (m.id)}
      <article class="msg {m.role} {m.ping !== null ? 'ping' : ''}">
        <div class="who small">
          {#if m.role === 'user'}
            Victor
          {:else}
            {app.mind?.name ?? 'Rusty'}
            {#if m.ping}
              <span class="chip warn">Amadeus call &middot; {m.ping.trigger.replace(/_/g, ' ')} &middot; score {m.ping.score}</span>
            {/if}
          {/if}
        </div>

        {#if m.role === 'assistant'}
          {#if m.content}
            <div class="bubble md">{@html renderMarkdown(m.content)}{#if m.status === 'streaming'}<span class="caret"></span>{/if}</div>
          {:else if m.status === 'streaming'}
            <div class="bubble"><span class="typing"><i></i><i></i><i></i></span></div>
          {/if}

          {#if m.status === 'aborted'}
            <p class="small muted">Stopped.
              {#if m.id === lastId}<button class="btn ghost sm" onclick={retryLast}>Regenerate</button>{/if}
            </p>
          {/if}

          {#if m.status === 'error'}
            <div class="alert error" role="alert">
              {#if m.offline}
                <strong>Rusty's brain is offline.</strong>
                The local llama-server / proxy (127.0.0.1:8081) did not answer. Start it, then retry.
                <div class="small">{m.error}</div>
              {:else}
                {m.error ?? 'Something went wrong.'}
              {/if}
              {#if m.id === lastId}
                <div><button class="btn sm" onclick={retryLast}>Retry</button></div>
              {/if}
            </div>
          {/if}

          {#if m.recalled.length > 0}
            <details class="recall">
              <summary>Recalled Memories ({m.recalled.length})</summary>
              <ul>
                {#each m.recalled as r, i (i)}
                  <li>
                    <div class="row">
                      <code class="path">{r.rel_path}</code>
                      <span class="chip">{r.kind}</span>
                      <span class="chip" title="Hybrid retrieval score">score {fmtScore(r.score)}</span>
                    </div>
                    {#if r.heading}<div class="small muted">{r.heading}</div>{/if}
                    <pre class="snippet">{r.snippet}</pre>
                  </li>
                {/each}
              </ul>
            </details>
          {/if}

          {#if m.status === 'done' && !m.ping && m.content}
            <div class="tags row">
              {#if traceRef(m)}
                <span class="muted small mono" title="Proxy trace id">trace {traceRef(m)}</span>
                <button class="btn sm {m.tag === 'gold' ? 'picked' : ''}" disabled={tagging[m.id]} onclick={() => quickTag(m, 'gold')} title="Great reply - add to the gold set">&#9733; Gold</button>
                <button class="btn sm {m.tag === 'edited' ? 'picked' : ''}" disabled={tagging[m.id]} onclick={() => startEdit(m)} title="Write a corrected reply">&#9998; Edit</button>
                <button class="btn sm {m.tag === 'rejected' ? 'picked' : ''}" disabled={tagging[m.id]} onclick={() => quickTag(m, 'rejected')} title="Out of character - reject">&#10005; OOC</button>
                {#if m.tag}<span class="chip ok">{tagLabel[m.tag]} saved</span>{/if}
              {/if}
              {#if m.finishReason && m.finishReason !== 'stop'}
                <span class="chip warn" title="finish_reason">{m.finishReason}</span>
              {/if}
            </div>
            {#if editing[m.id] !== undefined}
              <div class="editbox">
                <label class="label" for={`edit-${m.id}`}>Corrected reply (saved as an "edited" trace tag)</label>
                <textarea id={`edit-${m.id}`} rows="4" bind:value={editing[m.id]}></textarea>
                <div class="row">
                  <button class="btn primary sm" disabled={tagging[m.id] || !(editing[m.id] ?? '').trim()} onclick={() => saveEdit(m)}>Save correction</button>
                  <button class="btn ghost sm" onclick={() => (editing[m.id] = undefined)}>Cancel</button>
                </div>
              </div>
            {/if}
            {#if m.tagError}<p class="small err">{m.tagError}</p>{/if}
          {/if}
        {:else}
          <div class="bubble user-bubble">{m.content}</div>
        {/if}
      </article>
    {/each}
  </div>

  <form
    class="composer"
    onsubmit={(e) => {
      e.preventDefault();
      void submit();
    }}
  >
    <label class="sr-only" for="chat-input">Message</label>
    <textarea
      id="chat-input"
      rows="2"
      placeholder="Message {app.mind?.name ?? 'Rusty'}...  (Enter to send, Shift+Enter for a newline)"
      bind:value={draft}
      onkeydown={onKey}
    ></textarea>
    {#if app.streaming}
      <button type="button" class="btn danger" onclick={stopChat}><span class="spinner"></span>Stop</button>
    {:else}
      <button type="submit" class="btn primary" disabled={!draft.trim()}>Send</button>
    {/if}
  </form>
</div>

<style>
  .chat {
    display: flex;
    flex-direction: column;
    min-height: 0;
    height: 100%;
  }
  .bar {
    padding: 8px 14px;
    border-bottom: 1px solid var(--border);
    background: var(--surface-2);
  }
  .list {
    flex: 1 1 auto;
    min-height: 0;
    overflow-y: auto;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .hero {
    margin: auto;
    max-width: 420px;
  }
  .hero-orb {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border-radius: 50%;
    --orb: var(--accent);
    background: radial-gradient(circle at 35% 30%, #fde68a 0%, var(--accent) 50%, #3b0764 100%);
    animation: pulse-glow 3s ease-in-out infinite;
  }
  .msg {
    display: flex;
    flex-direction: column;
    gap: 4px;
    max-width: 92%;
  }
  .msg.user {
    align-self: flex-end;
    align-items: flex-end;
  }
  .msg.assistant {
    align-self: flex-start;
  }
  .who {
    color: var(--muted);
    display: flex;
    gap: 6px;
    align-items: center;
  }
  .bubble {
    padding: 9px 13px;
    border-radius: 14px;
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .msg.ping .bubble {
    border-color: var(--amber);
    background: var(--amber-soft);
  }
  .user-bubble {
    background: var(--accent-soft);
    border-color: var(--accent);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  .caret {
    display: inline-block;
    width: 7px;
    height: 1.05em;
    margin-left: 2px;
    vertical-align: text-bottom;
    background: var(--accent);
    animation: blink 1s steps(2) infinite;
  }
  .typing {
    display: inline-flex;
    gap: 4px;
  }
  .typing i {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--muted);
    animation: blink 1s infinite;
  }
  .typing i:nth-child(2) {
    animation-delay: 0.15s;
  }
  .typing i:nth-child(3) {
    animation-delay: 0.3s;
  }
  .recall {
    font-size: 13px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    padding: 4px 10px;
  }
  .recall summary {
    cursor: pointer;
    color: var(--accent-text);
    font-weight: 600;
  }
  .recall ul {
    list-style: none;
    margin: 6px 0 2px;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .path {
    color: var(--amber);
  }
  .snippet {
    margin: 4px 0 0;
    padding: 6px 8px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    max-height: 160px;
    overflow: auto;
    color: var(--text-dim);
  }
  .tags {
    gap: 6px;
  }
  .btn.picked {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent-text);
  }
  .editbox {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 8px;
    border: 1px solid var(--accent);
    border-radius: 10px;
    background: var(--surface);
    min-width: min(460px, 80vw);
  }
  .err {
    color: var(--danger);
    margin: 0;
  }
  .composer {
    display: flex;
    gap: 8px;
    padding: 10px 12px;
    border-top: 1px solid var(--border);
    background: var(--surface-2);
    align-items: flex-end;
  }
  .composer textarea {
    flex: 1;
    resize: none;
    max-height: 160px;
  }
</style>
