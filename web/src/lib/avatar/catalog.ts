// Typed mirror of the single-source capabilities catalog (spec §5.4).
// `catalog.golden.json` is byte-identical to crates/rusty-ai-avatar/tests/fixtures/capabilities.json;
// catalog.test.ts enforces that parity.
import golden from './catalog.golden.json';

export type Emotion = 'neutral' | 'happy' | 'angry' | 'sad' | 'relaxed' | 'surprised';
export type Gesture =
  | 'nod'
  | 'shake_head'
  | 'wave'
  | 'shrug'
  | 'think'
  | 'present'
  | 'thumbs_up'
  | 'celebrate';
export type LookTarget = 'camera' | 'left' | 'right' | 'up' | 'down';
export type MoodPosture = 'neutral' | 'relaxed' | 'attentive' | 'curious' | 'tired' | 'playful';
export type Viseme = 'aa' | 'ih' | 'ou' | 'ee' | 'oh';

export interface LookTargetDegrees {
  yaw: number;
  pitch: number;
}

export interface Capabilities {
  schema_version: number;
  catalog_version: string;
  protocol: {
    stdio: string;
    http_streamable: string;
    bus: string;
    envelope_version: number;
  };
  model: {
    format: string;
    spec: string;
    rig: string[];
    default_asset: string;
    fallback: string;
    local_only: boolean;
    allowed_asset_prefix: string;
  };
  expressions: {
    emotions: Emotion[];
    default_intensity: number;
    intensity_range: [number, number];
    hold_sec_range: [number, number];
    default_hold_sec: number;
    priority: number;
    attack_k: number;
    release_k: number;
    cooldown_ms: Record<Emotion, number>;
    override_flags: Record<Exclude<Emotion, 'neutral'>, string>;
  };
  gestures: {
    clips: Gesture[];
    variants_per_clip: number;
    priority_range: [number, number];
    default_priority: number;
    cooldown_ms: Record<Gesture, number>;
  };
  look_at: {
    targets: LookTarget[];
    default_target: LookTarget;
    duration_sec_range: [number, number];
    default_duration_sec: number;
    target_degrees: Record<LookTarget, LookTargetDegrees>;
    yaw_limit_deg: number;
    pitch_limit_deg: number;
    priority: number;
  };
  speak: {
    visemes: Viseme[];
    max_utterance_id_bytes: number;
    max_text_bytes: number;
    priority: number;
    interrupt_priority: number;
    audio_requires_user_gesture: boolean;
    lipsync_modes: string[];
    default_lipsync_mode: string;
  };
  idle: {
    mood_postures: MoodPosture[];
    priority: number;
    blink_per_min_range: [number, number];
    breath_hz: number;
    saccade_rate_per_sec: [number, number];
  };
  brain: {
    emotion_default_intensity: number;
    preferred_emotions_for_speech: Emotion[];
  };
  limits: {
    tool_calls_per_sec: number;
    bus_ring_events: number;
    max_ack_bytes: number;
    max_static_model_bytes: number;
  };
  defaults: {
    idle_mood_posture: MoodPosture;
    look_at_target: LookTarget;
    emotion: Emotion;
  };
}

export const CAPABILITIES = golden as unknown as Capabilities;

export const DEFAULT_INTENSITY = CAPABILITIES.expressions.default_intensity;
export const DEFAULT_HOLD_SEC = CAPABILITIES.expressions.default_hold_sec;
export const DEFAULT_DURATION_SEC = CAPABILITIES.look_at.default_duration_sec;
export const DEFAULT_GESTURE_PRIORITY = CAPABILITIES.gestures.default_priority;

export const PRIORITY = {
  idle: CAPABILITIES.idle.priority,
  lookAt: CAPABILITIES.look_at.priority,
  emotion: CAPABILITIES.expressions.priority,
  speak: CAPABILITIES.speak.priority,
  speakInterrupt: CAPABILITIES.speak.interrupt_priority
} as const;

export const EMOTIONS: readonly Emotion[] = CAPABILITIES.expressions.emotions;
export const GESTURES: readonly Gesture[] = CAPABILITIES.gestures.clips;
export const LOOK_TARGETS: readonly LookTarget[] = CAPABILITIES.look_at.targets;
export const MOOD_POSTURES: readonly MoodPosture[] = CAPABILITIES.idle.mood_postures;
export const VISEMES: readonly Viseme[] = CAPABILITIES.speak.visemes;

/** Client-side gesture clip durations (mirrors crates/rusty-ai-avatar/src/catalog.rs). */
export const GESTURE_DURATION_MS: Record<Gesture, number> = {
  nod: 1100,
  shake_head: 1200,
  wave: 1700,
  shrug: 1400,
  think: 2000,
  present: 1600,
  thumbs_up: 1500,
  celebrate: 1900
};

export function isEmotion(value: unknown): value is Emotion {
  return typeof value === 'string' && (EMOTIONS as readonly string[]).includes(value);
}

export function isGesture(value: unknown): value is Gesture {
  return typeof value === 'string' && (GESTURES as readonly string[]).includes(value);
}

export function isLookTarget(value: unknown): value is LookTarget {
  return typeof value === 'string' && (LOOK_TARGETS as readonly string[]).includes(value);
}

export function isMoodPosture(value: unknown): value is MoodPosture {
  return typeof value === 'string' && (MOOD_POSTURES as readonly string[]).includes(value);
}

export function getEmotionCooldownMs(emotion: Emotion): number {
  return CAPABILITIES.expressions.cooldown_ms[emotion] ?? 0;
}

export function getGestureCooldownMs(gesture: Gesture): number {
  return CAPABILITIES.gestures.cooldown_ms[gesture] ?? 0;
}

export function getLookTargetDegrees(
  target: LookTarget,
  capabilities: Capabilities = CAPABILITIES
): LookTargetDegrees {
  return capabilities.look_at.target_degrees[target] ?? { yaw: 0, pitch: 0 };
}
