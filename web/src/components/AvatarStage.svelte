<script lang="ts">
  import { onMount } from 'svelte';
  import {
    acquireAvatar,
    avatar,
    enableAvatarAudio,
    getAvatarArbiter,
    updateAvatarTelemetry
  } from '../lib/avatar/avatar.svelte';
  import { CAPABILITIES } from '../lib/avatar/catalog';
  import { INITIAL_FALLBACK_POSE } from '../lib/avatar/fallback-pose';
  import { AvatarController } from '../lib/avatar/three/avatar-controller';

  let { standalone = false }: { standalone?: boolean } = $props();

  let canvas: HTMLCanvasElement | undefined = $state();
  let controller: AvatarController | null = null;

  const telemetry = $derived(avatar.telemetry);
  const pose = $derived(telemetry?.pose ?? INITIAL_FALLBACK_POSE);
  const mode = $derived(telemetry?.mode ?? 'initializing');
  const arbiterSnap = $derived(telemetry?.arbiter ?? null);
  const fps = $derived(telemetry?.fps ?? 0);
  const audioStatus = $derived(avatar.audioStatus);
  const audioButtonLabel = $derived(
    audioStatus === 'locked' ? 'Enable audio' : audioStatus === 'ready' ? 'Audio enabled' : 'Audio unavailable'
  );

  const statusBanner = $derived.by(() => {
    if (telemetry?.banner) return telemetry.banner;
    if (avatar.status === 'reconnecting') return 'Avatar bus reconnecting...';
    if (avatar.status === 'offline' && mode === 'svg-2d') return 'Avatar bus offline';
    return null;
  });

  const modeLabel = $derived(
    mode === 'vrm' ? 'VRM 1.0' : mode === 'svg-2d' ? '2D fallback' : 'initializing'
  );

  function mouthPath(smile: number, open: number, widthFactor = 1): string {
    const width = Math.max(0.6, Math.min(1.4, Number.isFinite(widthFactor) ? widthFactor : 1));
    const half = 14 * width;
    const cornerY = 5 - smile * 5;
    if (open < 0.09) {
      return `M ${-half} ${cornerY} Q 0 ${5 + smile * 9} ${half} ${cornerY}`;
    }
    const rx = (11 + Math.abs(smile) * 2) * width;
    const ry = 3 + open * 11;
    return `M ${-rx} 5 A ${rx} ${ry} 0 0 0 ${rx} 5 A ${rx} ${ry} 0 0 0 ${-rx} 5 Z`;
  }

  onMount(() => {
    const release = acquireAvatar();
    const arbiter = getAvatarArbiter();
    if (canvas && arbiter) {
      controller = new AvatarController({
        canvas,
        arbiter,
        capabilities: CAPABILITIES,
        assetPath: CAPABILITIES.model.default_asset,
        onTelemetry: updateAvatarTelemetry
      });
      controller.start();
    }
    return () => {
      controller?.dispose();
      controller = null;
      release();
    };
  });
</script>

<section class="avatar-stage {standalone ? 'standalone' : ''}" aria-label="Avatar stage">
  <div class="stage-wrap">
    <canvas bind:this={canvas} class="stage-canvas {mode === 'vrm' ? 'visible' : ''}"></canvas>

    {#if mode !== 'vrm'}
      <svg
        class="stage-svg"
        viewBox="0 0 360 240"
        role="img"
        aria-label="2D fallback avatar reacting to avatar motion commands"
      >
        <title>Rusty avatar (2D fallback)</title>
        <defs>
          <linearGradient id="avatar-bg" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#0b0f19" />
            <stop offset="70%" stop-color="#111827" />
            <stop offset="100%" stop-color="#0a0d15" />
          </linearGradient>
          <radialGradient id="avatar-halo" cx="50%" cy="42%" r="58%">
            <stop offset="0%" stop-color="rgba(168,85,247,0.28)" />
            <stop offset="55%" stop-color="rgba(99,102,241,0.08)" />
            <stop offset="100%" stop-color="rgba(99,102,241,0)" />
          </radialGradient>
          <linearGradient id="avatar-face" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#f2f6fd" />
            <stop offset="100%" stop-color="#dbe3f1" />
          </linearGradient>
          <linearGradient id="avatar-torso" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#2c3855" />
            <stop offset="100%" stop-color="#161d2e" />
          </linearGradient>
          <radialGradient id="avatar-iris" cx="35%" cy="30%" r="70%">
            <stop offset="0%" stop-color="#e9d5ff" />
            <stop offset="45%" stop-color="#a855f7" />
            <stop offset="100%" stop-color="#4c1d95" />
          </radialGradient>
          <radialGradient id="avatar-core" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="rgba(224,195,255,0.95)" />
            <stop offset="45%" stop-color="rgba(168,85,247,0.55)" />
            <stop offset="100%" stop-color="rgba(168,85,247,0)" />
          </radialGradient>
        </defs>

        <rect x="0" y="0" width="360" height="240" rx="14" fill="url(#avatar-bg)" />
        <rect x="0" y="0" width="360" height="240" rx="14" fill="url(#avatar-halo)" />
        <g opacity="0.12" stroke="#6b7aa6" stroke-width="1">
          {#each [45, 90, 135, 180, 225, 270, 315] as x (x)}
            <line x1={x} y1="0" x2={x} y2="240" />
          {/each}
          {#each [40, 80, 120, 160, 200] as y (y)}
            <line x1="0" y1={y} x2="360" y2={y} />
          {/each}
        </g>
        <ellipse cx="180" cy="224" rx="124" ry="14" fill="rgba(168,85,247,0.16)" />

        <g transform={`translate(0 ${pose.torsoY})`}>
          <!-- torso -->
          <path
            d="M 100 238 C 100 198 114 172 148 162 L 150 146 L 210 146 L 212 162 C 246 172 260 198 260 238 Z"
            fill="url(#avatar-torso)"
            stroke="#3b4a6b"
            stroke-width="2"
          />
          <ellipse cx="128" cy="168" rx="22" ry="14" fill="#23304b" stroke="#3b4a6b" stroke-width="2" transform="rotate(14 128 168)" />
          <ellipse cx="232" cy="168" rx="22" ry="14" fill="#23304b" stroke="#3b4a6b" stroke-width="2" transform="rotate(-14 232 168)" />
          <circle cx="180" cy="198" r="15" fill="#111827" stroke="rgba(168,85,247,0.85)" stroke-width="2" />
          <circle cx="180" cy="198" r="13" fill="url(#avatar-core)" />

          <!-- arms (rest down; rotate outward/up for gestures) -->
          <g transform={`rotate(${pose.armLeftRaise} 128 168)`}>
            <line x1="128" y1="168" x2="116" y2="214" stroke="#26324c" stroke-width="14" stroke-linecap="round" />
            <circle cx="114" cy="217" r="9" fill="#e8eef8" stroke="#9aa8c4" stroke-width="1.5" />
          </g>
          <g transform={`rotate(${-pose.armRightRaise} 232 168)`}>
            <line x1="232" y1="168" x2="244" y2="214" stroke="#26324c" stroke-width="14" stroke-linecap="round" />
            <circle cx="246" cy="217" r="9" fill="#e8eef8" stroke="#9aa8c4" stroke-width="1.5" />
          </g>

          <!-- head -->
          <g transform={`translate(${180 + pose.headX} ${92 + pose.headY}) rotate(${pose.headTiltDeg})`}>
            <!-- ear pods -->
            <circle cx="-64" cy="0" r="11" fill="#26324c" stroke="#3b4a6b" stroke-width="1.5" />
            <circle cx="64" cy="0" r="11" fill="#26324c" stroke="#3b4a6b" stroke-width="1.5" />
            <circle cx="-65" cy="0" r="3.2" fill="rgba(168,85,247,0.8)" />
            <circle cx="65" cy="0" r="3.2" fill="rgba(168,85,247,0.8)" />

            <!-- face -->
            <ellipse cx="0" cy="0" rx="58" ry="64" fill="url(#avatar-face)" stroke="#aebbd4" stroke-width="2" />
            <!-- cap -->
            <path
              d="M -61 -62 C -42 -74 -18 -74 0 -66 C 20 -78 44 -70 61 -52 L 61 -34 C 40 -52 18 -50 2 -56 C -20 -46 -42 -48 -61 -32 Z"
              fill="#2b3550"
            />
            <path d="M -32 -60 Q -8 -68 18 -60" fill="none" stroke="rgba(201,160,255,0.35)" stroke-width="2.5" stroke-linecap="round" />

            <!-- blush -->
            {#if pose.blush > 0.03}
              <circle cx="-38" cy="18" r="10" fill="rgba(255,138,168,0.34)" opacity={pose.blush} />
              <circle cx="38" cy="18" r="10" fill="rgba(255,138,168,0.34)" opacity={pose.blush} />
            {/if}

            <!-- eyes: eye-first pupil offset + blink -->
            {#each [-23, 23] as ex (ex)}
              {#if pose.eyeOpen < 0.16}
                <path
                  d={`M ${ex - 10} -6 Q ${ex} -1 ${ex + 10} -6`}
                  fill="none"
                  stroke="#2a344d"
                  stroke-width="3"
                  stroke-linecap="round"
                />
              {:else}
                <ellipse cx={ex} cy="-6" rx="11" ry={13 * pose.eyeOpen} fill="#ffffff" stroke="rgba(42,52,77,0.25)" stroke-width="1" />
                <clipPath id={`eye-clip-${ex}`}>
                  <ellipse cx={ex} cy="-6" rx="10.5" ry={12.5 * pose.eyeOpen} />
                </clipPath>
                <g clip-path={`url(#eye-clip-${ex})`}>
                  <circle cx={ex + pose.eyeX} cy={-6 + pose.eyeY} r="6" fill="url(#avatar-iris)" />
                  <circle cx={ex + pose.eyeX} cy={-6 + pose.eyeY} r="2.6" fill="#150b24" />
                  <circle cx={ex + pose.eyeX - 2} cy={-6 + pose.eyeY - 2} r="1.5" fill="rgba(255,255,255,0.95)" />
                </g>
              {/if}
            {/each}

            <!-- eyebrows -->
            <g transform={`translate(-23 ${-29 - pose.browUp * 8}) rotate(${pose.browTilt * 24})`}>
              <line x1="-10" y1="0" x2="10" y2="0" stroke="#2a344d" stroke-width="3.2" stroke-linecap="round" />
            </g>
            <g transform={`translate(23 ${-29 - pose.browUp * 8}) rotate(${-pose.browTilt * 24})`}>
              <line x1="-10" y1="0" x2="10" y2="0" stroke="#2a344d" stroke-width="3.2" stroke-linecap="round" />
            </g>

            <!-- nose hint -->
            <path d="M 0 8 Q 3 14 -1 16" fill="none" stroke="rgba(130,145,175,0.55)" stroke-width="1.8" stroke-linecap="round" />

            <!-- mouth -->
            {#if pose.mouthOpen < 0.09}
              <path d={mouthPath(pose.smile, 0, pose.mouthWidthFactor)} fill="none" stroke="#2a344d" stroke-width="3" stroke-linecap="round" />
            {:else}
              <path d={mouthPath(pose.smile, pose.mouthOpen, pose.mouthWidthFactor)} fill="#2a1c3a" stroke="#1a1328" stroke-width="1.5" />
            {/if}
          </g>
        </g>
      </svg>
    {/if}

    <div class="stage-top">
      <span class="badge {mode !== 'vrm' ? 'fallback' : ''}">
        <span class="dot"></span>
        {modeLabel}
      </span>
      {#if arbiterSnap}
        <span class="badge">idle: {arbiterSnap.idle.posture}</span>
      {/if}
    </div>
    <div class="stage-top right">
      <span class="badge" title="SSE bus status">
        <span class="dot {avatar.status === 'connected' ? 'ok' : 'warn'}"></span>
        {avatar.status}
      </span>
      {#if mode === 'vrm'}
        <span class="badge">{fps} fps</span>
      {/if}
      <button
        class="audio-btn {audioStatus}"
        type="button"
        onclick={enableAvatarAudio}
        disabled={audioStatus !== 'locked'}
        title="AudioContext starts only from this explicit user gesture; S3 uses the silent viseme timeline until a local TTS adapter is attached."
      >
        {audioButtonLabel}
      </button>
    </div>
  </div>

  {#if statusBanner}
    <div class="stage-banner" role="status">{statusBanner}</div>
  {/if}

  <div class="state-strip" aria-label="Avatar motion state">
    <div class="state-card">
      <span class="k">Expression</span>
      {#if arbiterSnap}
        <span class="v">
          {arbiterSnap.emotion.name}
          {#if arbiterSnap.emotion.name !== 'neutral'}
            <small>{Math.round(arbiterSnap.emotion.weight * 100)}%</small>
          {/if}
          {#if arbiterSnap.emotion.releasing}<small>releasing</small>{/if}
        </span>
        <div class="meter"><i style:width={`${Math.round(arbiterSnap.emotion.weight * 100)}%`}></i></div>
      {:else}
        <span class="v muted">-</span>
      {/if}
    </div>
    <div class="state-card">
      <span class="k">Gesture</span>
      {#if arbiterSnap?.gesture}
        <span class="v">
          {arbiterSnap.gesture.name}
          <small>prio {arbiterSnap.gesture.priority}</small>
        </span>
        <div class="meter"><i style:width={`${Math.round(arbiterSnap.gesture.progress * 100)}%`}></i></div>
      {:else}
        <span class="v muted">idle</span>
      {/if}
    </div>
    <div class="state-card">
      <span class="k">Look-at</span>
      {#if arbiterSnap}
        <span class="v">
          {arbiterSnap.lookAt.target}
          <small>yaw {arbiterSnap.lookAt.eyeYaw.toFixed(0)}°</small>
        </span>
        <div class="meter">
          <i style:width={`${Math.round((Math.abs(arbiterSnap.lookAt.eyeYaw) / 35) * 100)}%`}></i>
        </div>
      {:else}
        <span class="v muted">-</span>
      {/if}
    </div>
    {#if arbiterSnap?.speech.busy}
      <div class="state-card">
        <span class="k">Speech</span>
        <span class="v">
          {arbiterSnap.speech.utteranceId ?? 'speaking'}
          <small>
            {arbiterSnap.speech.currentViseme
              ? `viseme ${arbiterSnap.speech.currentViseme}`
              : arbiterSnap.speech.releasing
                ? 'releasing'
                : 'closing'}
            · {(arbiterSnap.speech.remainingMs / 1000).toFixed(1)}s
          </small>
        </span>
        <div class="meter">
          <i style:width={`${Math.max(0, Math.min(100, Math.round(arbiterSnap.speech.progress * 100)))}%`}></i>
        </div>
      </div>
    {/if}
  </div>
</section>

<style>
  .avatar-stage {
    display: flex;
    flex-direction: column;
    flex: 0 0 auto;
    min-width: 0;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
  }
  .avatar-stage.standalone {
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
  }
  .stage-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    max-height: 260px;
    min-height: 160px;
    background: #0a0d15;
    overflow: hidden;
  }
  .avatar-stage.standalone .stage-wrap {
    max-height: 62vh;
    min-height: 260px;
  }
  .stage-canvas,
  .stage-svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
  }
  .stage-canvas {
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.18s ease;
  }
  .stage-canvas.visible {
    opacity: 1;
  }
  .stage-top {
    position: absolute;
    top: 8px;
    left: 10px;
    display: flex;
    gap: 5px;
    flex-wrap: wrap;
    pointer-events: none;
    z-index: 2;
  }
  .stage-top.right {
    left: auto;
    right: 10px;
    justify-content: flex-end;
    pointer-events: none;
  }
  .audio-btn {
    pointer-events: auto;
    cursor: pointer;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--text-dim);
    font-size: 11px;
    line-height: 1.5;
    white-space: nowrap;
  }
  .audio-btn.locked {
    border-color: var(--amber);
    color: var(--amber);
    background: var(--amber-soft);
  }
  .audio-btn.ready {
    border-color: var(--ok);
    color: var(--ok);
    background: var(--ok-soft);
  }
  .audio-btn:disabled {
    cursor: default;
    opacity: 0.9;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid rgba(58, 69, 101, 0.75);
    background: rgba(12, 14, 20, 0.72);
    color: var(--text-dim);
    font-size: 11px;
    line-height: 1.5;
    backdrop-filter: blur(4px);
    white-space: nowrap;
  }
  .badge.fallback {
    border-color: var(--amber);
    color: var(--amber);
  }
  .dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--ok);
  }
  .dot.warn {
    background: var(--amber);
  }
  .dot.ok {
    background: var(--ok);
  }
  .stage-banner {
    padding: 5px 12px;
    font-size: 12px;
    color: var(--amber);
    background: var(--amber-soft);
    border-bottom: 1px solid var(--border);
  }
  .state-strip {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    padding: 7px 10px;
    background: var(--surface-2);
  }
  .state-card {
    flex: 1 1 120px;
    min-width: 0;
    padding: 5px 8px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface);
  }
  .state-card .k {
    display: block;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--muted);
  }
  .state-card .v {
    display: block;
    font-size: 12px;
    font-weight: 600;
    color: var(--text);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .state-card .v small {
    font-weight: 500;
    color: var(--muted);
    margin-left: 4px;
    font-size: 10.5px;
  }
  .state-card .v.muted {
    color: var(--muted);
    font-weight: 500;
  }
  .meter {
    height: 3px;
    margin-top: 4px;
    border-radius: 999px;
    background: var(--surface-3);
    overflow: hidden;
  }
  .meter i {
    display: block;
    height: 100%;
    width: 0;
    background: linear-gradient(90deg, var(--accent), var(--accent-text));
    border-radius: 999px;
  }
  @media (max-width: 900px) {
    .stage-wrap {
      max-height: 200px;
    }
  }
</style>
