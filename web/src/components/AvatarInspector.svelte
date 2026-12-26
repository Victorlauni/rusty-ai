<script lang="ts">
  import { onMount } from 'svelte';
  import {
    avatar,
    clearAvatarLog,
    enableAvatarAudio,
    isLoopbackHost,
    refreshAvatarCapabilities,
    sendDevToolCall
  } from '../lib/avatar/avatar.svelte';
  import { CAPABILITIES } from '../lib/avatar/catalog';
  import type { Emotion, Gesture, LookTarget, MoodPosture } from '../lib/avatar/catalog';

  type DevTool = 'express_emotion' | 'play_gesture' | 'look_at' | 'speak' | 'idle';

  const tools: Array<{ id: DevTool; label: string }> = [
    { id: 'express_emotion', label: 'express_emotion' },
    { id: 'play_gesture', label: 'play_gesture' },
    { id: 'look_at', label: 'look_at' },
    { id: 'speak', label: 'speak' },
    { id: 'idle', label: 'idle' }
  ];

  let devAllowed = $state(false);
  let tool = $state<DevTool>('express_emotion');
  let sending = $state(false);

  let emotion = $state<Emotion>('happy');
  let intensity = $state(0.7);
  let holdSec = $state(3);
  let gesture = $state<Gesture>('wave');
  let priority = $state(50);
  let lookTarget = $state<LookTarget>('left');
  let durationSec = $state(2);
  let utteranceId = $state('dev-0001');
  let speakText = $state('Hello from the loopback dev drawer.');
  let interrupt = $state(false);
  let emotionHint = $state<'' | Emotion>('');
  let moodPosture = $state<MoodPosture>('curious');

  const caps = $derived(avatar.capabilities);
  const snap = $derived(avatar.telemetry?.arbiter ?? null);
  const log = $derived(avatar.log);
  const audioStatus = $derived(avatar.audioStatus);
  const audioLabel = $derived(
    audioStatus === 'locked' ? 'Enable audio' : audioStatus === 'ready' ? 'Audio enabled' : 'Audio unavailable'
  );
  const audioHint = $derived(
    audioStatus === 'locked'
      ? 'Locked: no AudioContext exists until this button is clicked (user gesture required). Speech acks report muted_until_user_gesture; visemes animate silently.'
      : audioStatus === 'ready'
        ? 'AudioContext unlocked by user gesture. No local TTS adapter is attached yet (silent viseme timeline), so speech acks report unavailable.'
        : 'Web Audio unavailable; visemes still animate silently and speech acks report unavailable.'
  );
  const catalogMismatch = $derived(
    avatar.capabilitiesSource === 'api' && avatar.capabilities.catalog_version !== CAPABILITIES.catalog_version
  );

  onMount(() => {
    devAllowed = isLoopbackHost();
  });

  function logClock(at: number): string {
    return new Date(at).toLocaleTimeString([], { hour12: false });
  }

  function pretty(value: unknown): string {
    try {
      return JSON.stringify(value, null, 2);
    } catch {
      return String(value);
    }
  }

  function activeGestureCooldowns(): Array<{ name: string; until: number }> {
    if (!snap) return [];
    return Object.entries(snap.cooldowns.gestures).map(([name, until]) => ({
      name,
      until: Number(until)
    }));
  }

  async function sendDev(): Promise<void> {
    if (sending) return;
    sending = true;
    try {
      let args: Record<string, unknown>;
      switch (tool) {
        case 'express_emotion':
          args = { emotion, intensity: Number(intensity), hold_sec: Number(holdSec) };
          break;
        case 'play_gesture':
          args = { gesture, priority: Math.round(Number(priority)) };
          break;
        case 'look_at':
          args = { target: lookTarget, duration_sec: Number(durationSec) };
          break;
        case 'speak': {
          args = { utterance_id: utteranceId, text: speakText, interrupt };
          if (emotionHint) args.emotion_hint = emotionHint;
          break;
        }
        case 'idle':
          args = { mood_posture: moodPosture };
          break;
      }
      const ok = await sendDevToolCall(tool, args);
      if (ok && tool === 'speak') {
        const match = /^(.*?)(\d+)$/.exec(utteranceId);
        if (match) {
          utteranceId = `${match[1]}${String(Number(match[2]) + 1).padStart(match[2]!.length, '0')}`;
        }
      }
    } finally {
      sending = false;
    }
  }
</script>

<div class="stack avatar-inspector">
  <div class="row">
    <strong class="grow">Avatar motion</strong>
    <span class="chip">{avatar.status}</span>
    <span class="chip">{avatar.telemetry?.mode ?? 'initializing'}</span>
    {#if avatar.telemetry && avatar.telemetry.mode === 'vrm'}
      <span class="chip">{avatar.telemetry.fps} fps</span>
    {/if}
  </div>

  {#if avatar.telemetry?.banner}
    <div class="alert warn" role="status">{avatar.telemetry.banner}</div>
  {/if}
  {#if avatar.capabilitiesError}
    <div class="alert warn" role="status">
      Capabilities API unavailable ({avatar.capabilitiesError}); using bundled catalog.
    </div>
  {/if}
  {#if catalogMismatch}
    <div class="alert warn" role="status">
      Server catalog {avatar.capabilities.catalog_version} differs from bundled motion engine&apos;s
      {CAPABILITIES.catalog_version}; animation math uses the bundled catalog.
    </div>
  {/if}
  {#if avatar.lastError}
    <div class="alert error" role="status">{avatar.lastError}</div>
  {/if}

  <div class="card">
    <div class="row">
      <span class="label grow">Live state</span>
      <button class="btn ghost sm" type="button" onclick={() => void refreshAvatarCapabilities()}>
        Refresh capabilities
      </button>
    </div>
    {#if snap}
      <div class="state-grid">
        <div>
          <span class="label">Expression</span>
          <span class="chip active">{snap.emotion.name}</span>
          <span class="small muted">
            weight {Math.round(snap.emotion.weight * 100)}% · target {snap.emotion.targetIntensity.toFixed(2)}
            {#if snap.emotion.releasing} · releasing{/if}
          </span>
        </div>
        <div>
          <span class="label">Gesture</span>
          {#if snap.gesture}
            <span class="chip active">{snap.gesture.name}</span>
            <span class="small muted">
              prio {snap.gesture.priority} · {Math.round(snap.gesture.progress * 100)}% · variant {snap.gesture.variant + 1}
            </span>
          {:else}
            <span class="chip">idle</span>
          {/if}
        </div>
        <div>
          <span class="label">Look-at</span>
          <span class="chip active">{snap.lookAt.target}</span>
          <span class="small muted">
            eye yaw {snap.lookAt.eyeYaw.toFixed(1)}° · head yaw {snap.lookAt.headYaw.toFixed(1)}° ·
            pitch {snap.lookAt.headPitch.toFixed(1)}°
          </span>
        </div>
        <div>
          <span class="label">Idle / speech</span>
          <span class="chip">{snap.idle.posture}</span>
          {#if snap.speech.busy}
            <span class="chip warn">speaking {snap.speech.utteranceId ?? '-'}</span>
            <span class="small muted">
              viseme {snap.speech.currentViseme ?? (snap.speech.releasing ? 'releasing' : '-')} · override
              {snap.speech.mouthOverrideActive ? 'on' : 'off'} · {(snap.speech.remainingMs / 1000).toFixed(1)}s
            </span>
          {:else}
            <span class="small muted">speech idle · viseme timeline channel ready</span>
          {/if}
        </div>
      </div>
      {#if activeGestureCooldowns().length > 0}
        <div class="row cooldowns">
          <span class="label">Cooling</span>
          {#each activeGestureCooldowns() as c (c.name)}
            <span class="chip warn">{c.name}</span>
          {/each}
        </div>
      {/if}
    {:else}
      <div class="empty"><span class="spinner"></span> Waiting for avatar telemetry...</div>
    {/if}
  </div>

  <div class="card">
    <div class="row">
      <span class="label grow">Last ack</span>
      <span class="chip">GET/POST /api/avatar/*</span>
    </div>
    {#if avatar.lastAck}
      <div class="row ack-row">
        <span class="chip {avatar.lastAck.status === 'applied' ? 'ok' : 'warn'}">{avatar.lastAck.status}</span>
        <span class="mono small">seq {avatar.lastAck.seq}</span>
        <span class="mono small">call {avatar.lastAck.call_id}</span>
        {#if avatar.lastAck.reason}<span class="chip warn">{avatar.lastAck.reason}</span>{/if}
        {#if avatar.lastAck.audio}<span class="chip">{avatar.lastAck.audio}</span>{/if}
      </div>
    {:else}
      <p class="small muted">No browser ack sent yet.</p>
    {/if}
  </div>

  <div class="card">
    <div class="row">
      <strong class="grow">Audio gate</strong>
      <span class="chip {audioStatus === 'ready' ? 'ok' : audioStatus === 'unavailable' ? 'warn' : ''}">{audioStatus}</span>
    </div>
    <div class="row audio-row">
      <button class="btn primary sm" type="button" onclick={enableAvatarAudio} disabled={audioStatus !== 'locked'}>
        {audioLabel}
      </button>
      <span class="small muted">{audioHint}</span>
    </div>
  </div>

  <div class="card">
    <div class="row">
      <strong class="grow">Capabilities</strong>
      <span class="chip">catalog {caps.catalog_version}</span>
      <span class="chip">{avatar.capabilitiesSource === 'api' ? 'API' : 'bundled'}</span>
    </div>
    <div class="cap-section">
      <span class="label">Emotions</span>
      <div class="chips">
        {#each caps.expressions.emotions as e (e)}
          <span class="chip">{e} <small>{caps.expressions.cooldown_ms[e]}ms</small></span>
        {/each}
      </div>
    </div>
    <div class="cap-section">
      <span class="label">Gestures</span>
      <div class="chips">
        {#each caps.gestures.clips as g (g)}
          <span class="chip">{g} <small>{caps.gestures.cooldown_ms[g]}ms</small></span>
        {/each}
      </div>
    </div>
    <div class="cap-section">
      <span class="label">Look-at targets · Visemes · Mood postures</span>
      <div class="chips">
        {#each caps.look_at.targets as t (t)}<span class="chip">{t}</span>{/each}
        {#each caps.speak.visemes as v (v)}<span class="chip accent">{v}</span>{/each}
        {#each caps.idle.mood_postures as m (m)}<span class="chip">{m}</span>{/each}
      </div>
    </div>
    <p class="small muted">
      Limits: {caps.limits.tool_calls_per_sec} calls/s · ring {caps.limits.bus_ring_events} · events
      · max model {Math.round(caps.limits.max_static_model_bytes / 1048576)} MiB · local-only assets
      <code>{caps.model.allowed_asset_prefix}</code>
    </p>
  </div>

  <div class="card">
    <div class="row">
      <strong class="grow">Live MCP call log</strong>
      <span class="chip">{log.length}</span>
      <button class="btn ghost sm" type="button" onclick={clearAvatarLog} disabled={log.length === 0}>
        Clear
      </button>
    </div>
    {#if log.length === 0}
      <p class="small muted">
        Accepted MCP commands appear here from the SSE bus (with browser ack status); the loopback dev
        drawer also logs tool results and errors.
      </p>
    {:else}
      <div class="log-list">
        {#each log as entry (entry.id)}
          <details class="log-item {entry.status === 'error' ? 'err' : entry.status === 'warn' ? 'warn' : ''}">
            <summary>
              <span class="mono small">{logClock(entry.at)}</span>
              <span class="tag">{entry.source}</span>
              <span class="log-label">{entry.label}</span>
              <span class="chip {entry.status === 'ok' ? 'ok' : entry.status === 'warn' ? 'warn' : 'err'}">
                {entry.status}
              </span>
            </summary>
            <div class="small log-detail">{entry.detail}</div>
            {#if entry.raw !== undefined}
              <pre class="log-raw">{pretty(entry.raw)}</pre>
            {/if}
          </details>
        {/each}
      </div>
    {/if}
  </div>

  <div class="card">
    <div class="row">
      <strong class="grow">Dev: send test tool call</strong>
      <span class="chip">{devAllowed ? 'loopback only' : 'disabled'}</span>
    </div>
    {#if !devAllowed}
      <p class="small muted">The dev tool drawer is only available on loopback hosts.</p>
    {:else}
      <div class="dev-grid">
        <label class="label" for="dev-tool">Tool</label>
        <select id="dev-tool" bind:value={tool}>
          {#each tools as t (t.id)}
            <option value={t.id}>{t.label}</option>
          {/each}
        </select>

        {#if tool === 'express_emotion'}
          <label class="label" for="dev-emotion">Emotion</label>
          <select id="dev-emotion" bind:value={emotion}>
            {#each caps.expressions.emotions as e (e)}<option value={e}>{e}</option>{/each}
          </select>
          <label class="label" for="dev-intensity">intensity <span class="mono">{Number(intensity).toFixed(2)}</span></label>
          <input id="dev-intensity" type="range" min="0" max="1" step="0.05" bind:value={intensity} />
          <label class="label" for="dev-hold">hold_sec</label>
          <input id="dev-hold" type="number" min="0.2" max="30" step="0.1" bind:value={holdSec} />
        {:else if tool === 'play_gesture'}
          <label class="label" for="dev-gesture">Gesture</label>
          <select id="dev-gesture" bind:value={gesture}>
            {#each caps.gestures.clips as g (g)}<option value={g}>{g}</option>{/each}
          </select>
          <label class="label" for="dev-priority">priority <span class="mono">{Math.round(Number(priority))}</span></label>
          <input id="dev-priority" type="range" min="1" max="100" step="1" bind:value={priority} />
        {:else if tool === 'look_at'}
          <label class="label" for="dev-look">Target</label>
          <select id="dev-look" bind:value={lookTarget}>
            {#each caps.look_at.targets as t (t)}<option value={t}>{t}</option>{/each}
          </select>
          <label class="label" for="dev-duration">duration_sec</label>
          <input id="dev-duration" type="number" min="0.2" max="30" step="0.1" bind:value={durationSec} />
        {:else if tool === 'speak'}
          <label class="label" for="dev-utterance">utterance_id</label>
          <input id="dev-utterance" type="text" bind:value={utteranceId} spellcheck="false" />
          <label class="label" for="dev-text">text</label>
          <input id="dev-text" type="text" bind:value={speakText} />
          <label class="label" for="dev-hint">emotion_hint</label>
          <select id="dev-hint" bind:value={emotionHint}>
            <option value="">(none)</option>
            {#each caps.expressions.emotions as e (e)}<option value={e}>{e}</option>{/each}
          </select>
          <label class="check"><input type="checkbox" bind:checked={interrupt} /> interrupt</label>
        {:else if tool === 'idle'}
          <label class="label" for="dev-idle">Mood posture</label>
          <select id="dev-idle" bind:value={moodPosture}>
            {#each caps.idle.mood_postures as m (m)}<option value={m}>{m}</option>{/each}
          </select>
        {/if}
      </div>
      <div class="row dev-actions">
        <button class="btn primary sm" type="button" disabled={sending} onclick={() => void sendDev()}>
          {sending ? 'Sending...' : `Call ${tool}`}
        </button>
        <span class="small muted">POST /mcp · stateless Streamable HTTP · loopback only</span>
      </div>
    {/if}
  </div>
</div>

<style>
  .avatar-inspector {
    gap: 10px;
  }
  .state-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }
  .state-grid > div {
    min-width: 0;
    padding: 6px 8px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface-2);
  }
  .state-grid .small {
    display: block;
    margin-top: 3px;
    overflow-wrap: anywhere;
  }
  .cooldowns {
    margin-top: 8px;
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    margin-top: 4px;
  }
  .chips .chip {
    font-size: 11px;
    padding: 1px 7px;
  }
  .chips small {
    color: var(--muted);
    font-size: 10px;
  }
  .cap-section {
    margin-top: 8px;
  }
  .chip.accent {
    border-color: var(--accent);
    color: var(--accent-text);
    background: var(--accent-soft);
  }
  .chip.ok {
    border-color: var(--ok);
    color: var(--ok);
    background: var(--ok-soft);
  }
  .chip.warn {
    border-color: var(--amber);
    color: var(--amber);
    background: var(--amber-soft);
  }
  .chip.err {
    border-color: var(--danger);
    color: var(--danger);
    background: var(--danger-soft);
  }
  .ack-row {
    gap: 5px;
    flex-wrap: wrap;
    margin-top: 4px;
  }
  .audio-row {
    margin-top: 6px;
    flex-wrap: wrap;
    align-items: flex-start;
  }
  .audio-row .small {
    flex: 1 1 180px;
  }
  .log-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin-top: 6px;
    max-height: 260px;
    overflow-y: auto;
  }
  .log-item {
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface-2);
    padding: 5px 8px;
  }
  .log-item.err {
    border-color: color-mix(in srgb, var(--danger) 45%, var(--border));
  }
  .log-item.warn {
    border-color: color-mix(in srgb, var(--amber) 45%, var(--border));
  }
  .log-item summary {
    display: flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    flex-wrap: wrap;
    list-style: none;
  }
  .log-item summary::-webkit-details-marker {
    display: none;
  }
  .log-label {
    flex: 1 1 120px;
    min-width: 0;
    font-size: 12px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .tag {
    font-size: 10px;
    padding: 1px 5px;
    border-radius: 4px;
    background: var(--surface-3);
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .log-detail {
    margin-top: 4px;
    color: var(--text-dim);
    overflow-wrap: anywhere;
  }
  .log-raw {
    margin: 6px 0 0;
    padding: 7px 9px;
    background: var(--input-bg);
    border: 1px solid var(--border);
    border-radius: 7px;
    font-size: 10.5px;
    max-height: 220px;
    overflow: auto;
    white-space: pre;
  }
  .dev-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 6px 10px;
    align-items: center;
    margin-top: 6px;
  }
  .dev-grid .label {
    margin: 0;
  }
  .check {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--text-dim);
    grid-column: 1 / -1;
  }
  .dev-actions {
    margin-top: 10px;
    flex-wrap: wrap;
  }
  @media (max-width: 520px) {
    .state-grid,
    .dev-grid {
      grid-template-columns: 1fr;
    }
  }
</style>
