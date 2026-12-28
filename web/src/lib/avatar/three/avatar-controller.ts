// Imperative Three.js + three-vrm controller for the avatar stage (S2).
// Update order per frame: AnimationMixer -> arbiter/look-at -> expressions/lipsync -> vrm.update(dt)
// -> renderer.render. Falls back to a pure 2D SVG pose when WebGL2 or the VRM asset is unavailable.
import type { AnimationMixer, Camera, Group, Material, Mesh, Object3D, Scene, WebGLRenderer } from 'three';
import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm';
import { MotionArbiter, type ArbiterSnapshot } from '../arbiter';
import { CAPABILITIES, EMOTIONS, VISEMES, type Capabilities } from '../catalog';
import { validateAvatarAsset } from '../asset-policy';
import { overrideBlinkForFlag } from '../expression-overrides';
import { computeFallbackPose } from '../fallback-pose';
import type { LipSyncSample } from '../lip-sync';
import { clamp, DEG, sanitizeDt, smoothstep } from '../math';
import { ProceduralLife, type ProceduralPose } from '../procedural';
import type { AvatarTelemetry, StageMode } from '../telemetry';

export interface AvatarControllerOptions {
  canvas: HTMLCanvasElement;
  arbiter: MotionArbiter;
  capabilities?: Capabilities;
  assetPath?: string;
  onTelemetry?: (telemetry: AvatarTelemetry) => void;
  now?: () => number;
  seed?: number;
}

interface Backend {
  THREE: typeof import('three');
  renderer: WebGLRenderer;
  scene: Scene;
  camera: Camera;
  group: Group;
  vrm: VRM;
  mixer: AnimationMixer;
  restQuats: Map<BoneName, { quat: import('three').Quaternion; node: Object3D }>;
  tempEuler: import('three').Euler;
  tempQuat: import('three').Quaternion;
  vrmUtils: typeof import('@pixiv/three-vrm')['VRMUtils'];
}

type BoneName =
  | 'hips'
  | 'spine'
  | 'chest'
  | 'upperChest'
  | 'neck'
  | 'head'
  | 'leftEye'
  | 'rightEye'
  | 'leftShoulder'
  | 'rightShoulder'
  | 'leftUpperArm'
  | 'rightUpperArm'
  | 'leftLowerArm'
  | 'rightLowerArm';

const BONE_NAMES: readonly BoneName[] = [
  'hips',
  'spine',
  'chest',
  'upperChest',
  'neck',
  'head',
  'leftEye',
  'rightEye',
  'leftShoulder',
  'rightShoulder',
  'leftUpperArm',
  'rightUpperArm',
  'leftLowerArm',
  'rightLowerArm'
];

const POSTURE_OFFSETS: Record<
  string,
  { spineX: number; headX: number; headZ: number; armRaise: number }
> = {
  neutral: { spineX: 0, headX: 0, headZ: 0, armRaise: 0 },
  relaxed: { spineX: 0.03, headX: 0.04, headZ: 0.02, armRaise: 0 },
  attentive: { spineX: -0.02, headX: -0.02, headZ: 0, armRaise: 0 },
  curious: { spineX: 0, headX: -0.03, headZ: 0.1, armRaise: 0 },
  tired: { spineX: 0.09, headX: 0.12, headZ: 0.03, armRaise: 0 },
  playful: { spineX: 0, headX: -0.02, headZ: -0.08, armRaise: 0 }
};

export function hasWebGL2(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const probe = document.createElement('canvas');
    return Boolean(probe.getContext('webgl2'));
  } catch {
    return false;
  }
}

export class AvatarController {
  private readonly canvas: HTMLCanvasElement;
  private readonly arbiter: MotionArbiter;
  private readonly capabilities: Capabilities;
  private readonly assetPath: string;
  private readonly onTelemetry?: (telemetry: AvatarTelemetry) => void;
  private readonly now: () => number;
  private readonly procedural: ProceduralLife;

  private disposed = false;
  private started = false;
  private mode: StageMode = 'initializing';
  private banner: string | null = null;
  private backend: Backend | null = null;
  private rafId: number | null = null;
  private lastFrameMs = 0;
  private lastTelemetryAt = 0;
  private fps = 0;
  private resizeObserver: ResizeObserver | null = null;
  private lastSnapshot: ArbiterSnapshot | null = null;
  private abortController: AbortController | null = null;

  constructor(options: AvatarControllerOptions) {
    this.canvas = options.canvas;
    this.arbiter = options.arbiter;
    this.capabilities = options.capabilities ?? CAPABILITIES;
    this.assetPath = options.assetPath ?? this.capabilities.model.default_asset;
    this.onTelemetry = options.onTelemetry;
    this.now = options.now ?? (() => Date.now());
    this.procedural = new ProceduralLife({ seed: options.seed, capabilities: this.capabilities });
  }

  start(): void {
    if (this.started || this.disposed) return;
    this.started = true;
    this.emitTelemetry(true);
    this.lastFrameMs = performance.now();
    this.rafId = requestAnimationFrame(this.frame);
    void this.initBackend();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    if (typeof window !== 'undefined') {
      window.removeEventListener('resize', this.resize);
    }
    this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
    this.abortController?.abort();
    this.abortController = null;
    this.disposeBackend();
  }

  private frame = (rafMs: number): void => {
    if (this.disposed) return;
    this.rafId = requestAnimationFrame(this.frame);
    if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
      this.lastFrameMs = rafMs;
      return;
    }
    const rawDt = (rafMs - this.lastFrameMs) / 1000;
    this.lastFrameMs = rafMs;
    const dt = sanitizeDt(rawDt);
    if (rawDt > 0 && Number.isFinite(rawDt)) {
      const inst = Math.min(120, 1 / Math.max(rawDt, 0.001));
      this.fps = this.fps === 0 ? inst : this.fps * 0.9 + inst * 0.1;
    }
    const now = this.now();

    // 1) AnimationMixer (idle/gesture clips when present). Reset normalized bones to the
    // captured rest pose first so mixer tracks are applied as the per-frame base pose.
    if (this.backend) {
      this.resetBonesForMixer(this.backend);
      this.backend.mixer.update(dt);
    }
    // 2) Arbiter + look-at springs + viseme timeline engine.
    this.arbiter.step(dt, now);
    const snapshot = this.arbiter.snapshot(now);
    const lipSample = this.arbiter.lipSync.sample(now);
    this.lastSnapshot = snapshot;
    const blinkBlocked = snapshot.emotion.weights.surprised > 0.3;
    const procedural = this.procedural.step(dt, now, { blinkBlocked });

    if (this.backend) {
      // 3) Apply look-at/gesture/idle bone offsets + emotion expressions + viseme weights.
      this.applyBonesAndExpressions(this.backend, snapshot, procedural, lipSample);
      // 4) VRM update (override flags, look-at, spring bones).
      this.backend.vrm.update(dt);
      // 5) Render.
      this.backend.renderer.render(this.backend.scene, this.backend.camera);
    }

    const pose = computeFallbackPose(snapshot, procedural, lipSample);
    if (now - this.lastTelemetryAt >= 50) {
      this.lastTelemetryAt = now;
      this.onTelemetry?.({
        mode: this.mode,
        banner: this.banner,
        fps: Math.round(this.fps),
        arbiter: snapshot,
        pose
      });
    }
  };

  private emitTelemetry(force = false): void {
    const now = this.now();
    if (!force && now - this.lastTelemetryAt < 50) return;
    this.lastTelemetryAt = now;
    const snapshot = this.lastSnapshot ?? this.arbiter.snapshot(now);
    const proced = this.procedural.step(0, now, {
      blinkBlocked: snapshot.emotion.weights.surprised > 0.3
    });
    const lipSample = this.arbiter.lipSync.sample(now);
    this.onTelemetry?.({
      mode: this.mode,
      banner: this.banner,
      fps: Math.round(this.fps),
      arbiter: snapshot,
      pose: computeFallbackPose(snapshot, proced, lipSample)
    });
  }

  private setFallback(banner: string): void {
    this.disposeBackend();
    this.mode = 'svg-2d';
    this.banner = banner;
    this.emitTelemetry(true);
  }

  private async initBackend(): Promise<void> {
    const asset = validateAvatarAsset(this.assetPath, 'vrm');
    if (!asset.ok) {
      this.setFallback('Invalid 3D asset path - using 2D fallback');
      return;
    }
    if (!hasWebGL2()) {
      this.setFallback('WebGL2 unavailable - using 2D fallback');
      return;
    }

    let renderer: WebGLRenderer | null = null;
    let scene: Scene | null = null;
    let loadedRoot: Object3D | null = null;
    let vrmUtils: typeof import('@pixiv/three-vrm')['VRMUtils'] | null = null;

    try {
      const THREE = await import('three');
      const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
      const { VRMLoaderPlugin, VRMUtils } = await import('@pixiv/three-vrm');
      const { VRMAnimationLoaderPlugin } = await import('@pixiv/three-vrm-animation');
      vrmUtils = VRMUtils;
      if (this.disposed) return;

      renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: true,
        alpha: true,
        powerPreference: 'low-power'
      });
      const createdRenderer = renderer;
      createdRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      createdRenderer.outputColorSpace = THREE.SRGBColorSpace;
      createdRenderer.setClearColor(0x000000, 0);

      scene = new THREE.Scene();
      const createdScene = scene;
      const camera = new THREE.PerspectiveCamera(28, 1, 0.1, 30);
      camera.position.set(0, 1.44, 2.35);
      camera.lookAt(0, 1.28, 0);

      const ambient = new THREE.AmbientLight(0xffffff, 1.5);
      const key = new THREE.DirectionalLight(0xffffff, 2.2);
      key.position.set(1.4, 2.8, 2.4);
      const rim = new THREE.DirectionalLight(0x9d7bff, 1.2);
      rim.position.set(-1.8, 1.8, -1.6);
      const group = new THREE.Group();
      group.add(ambient, key, rim);
      createdScene.add(group);

      const loader = new GLTFLoader();
      loader.register((parser) => new VRMLoaderPlugin(parser));
      loader.register((parser) => new VRMAnimationLoaderPlugin(parser));
      // Fetch with an AbortController so unmount cancels any in-flight VRM download.
      const abortController = new AbortController();
      this.abortController = abortController;
      const response = await fetch(asset.path, { signal: abortController.signal, cache: 'no-store' });
      if (!response.ok) throw new Error(`asset HTTP ${response.status}`);
      const buffer = await response.arrayBuffer();
      this.abortController = null;
      if (this.disposed) {
        createdRenderer.dispose();
        return;
      }
      const basePath = asset.path.slice(0, asset.path.lastIndexOf('/') + 1);
      const gltf = await loader.parseAsync(buffer, basePath);
      loadedRoot = gltf.scene;
      if (this.disposed) {
        VRMUtils.deepDispose(gltf.scene);
        createdRenderer.dispose();
        return;
      }
      const vrm = gltf.userData.vrm as VRM | undefined;
      if (!vrm) {
        throw new Error('asset did not contain a VRM model');
      }
      VRMUtils.removeUnnecessaryVertices(gltf.scene);
      VRMUtils.combineSkeletons(gltf.scene);
      vrm.scene.position.set(0, 0, 0);
      createdScene.add(vrm.scene);

      if (vrm.lookAt) vrm.lookAt.autoUpdate = false;
      const expressionManager = vrm.expressionManager;
      if (expressionManager) {
        // VRM 1.0 override flags: catalog flags (e.g. surprised -> block_blink) configure
        // blink suppression; viseme overrideMouth is toggled per speech in the frame loop.
        for (const [emotion, flag] of Object.entries(
          this.capabilities.expressions.override_flags
        )) {
          const expression = expressionManager.getExpression(emotion);
          if (expression) expression.overrideBlink = overrideBlinkForFlag(flag);
        }
      }

      const mixer = new THREE.AnimationMixer(vrm.scene);
      if (gltf.animations.length > 0) {
        mixer.clipAction(gltf.animations[0]!).play();
      }

      const restQuats = new Map<BoneName, { quat: import('three').Quaternion; node: Object3D }>();
      for (const name of BONE_NAMES) {
        const node = vrm.humanoid.getNormalizedBoneNode(name as VRMHumanBoneName);
        if (node) restQuats.set(name, { quat: node.quaternion.clone(), node });
      }

      this.backend = {
        THREE,
        renderer: createdRenderer,
        scene: createdScene,
        camera,
        group,
        vrm,
        mixer,
        restQuats,
        tempEuler: new THREE.Euler(),
        tempQuat: new THREE.Quaternion(),
        vrmUtils: VRMUtils
      };
      renderer = null;
      scene = null;
      loadedRoot = null;
      this.mode = 'vrm';
      this.banner = null;

      this.canvas.addEventListener('webglcontextlost', this.onContextLost);
      if (typeof window !== 'undefined') {
        window.addEventListener('resize', this.resize);
      }
      if (typeof ResizeObserver !== 'undefined') {
        this.resizeObserver = new ResizeObserver(() => this.resize());
        this.resizeObserver.observe(this.canvas);
      }
      this.resize();
      this.emitTelemetry(true);
    } catch (err) {
      if (loadedRoot) {
        if (vrmUtils) vrmUtils.deepDispose(loadedRoot);
        else disposeObject(loadedRoot);
      }
      if (scene) {
        scene.traverse((object) => disposeObject(object));
        scene.clear();
      }
      renderer?.dispose();
      this.abortController = null;
      if (this.disposed) return;
      onStageWarning('3D avatar unavailable; using 2D fallback', err);
      this.setFallback('3D asset unavailable - using 2D fallback');
    }
  }

  /** Restore normalized humanoid bones to the rest quaternions before mixer tracks apply. */
  private resetBonesForMixer(backend: Backend): void {
    for (const { node, quat } of backend.restQuats.values()) {
      node.quaternion.copy(quat);
    }
  }

  private resize = (): void => {
    const backend = this.backend;
    if (!backend) return;
    const rect = this.canvas.getBoundingClientRect();
    const width = Math.max(160, Math.round(rect.width || this.canvas.clientWidth || 640));
    const height = Math.max(120, Math.round(rect.height || this.canvas.clientHeight || 360));
    backend.renderer.setSize(width, height, false);
    const camera = backend.camera as import('three').PerspectiveCamera;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  };

  private onContextLost = (event: Event): void => {
    event.preventDefault();
    this.setFallback('WebGL context lost - using 2D fallback');
  };

  private applyBonesAndExpressions(
    backend: Backend,
    snapshot: ArbiterSnapshot,
    procedural: ProceduralPose,
    lipSample: LipSyncSample
  ): void {
    const { vrm, restQuats, tempEuler, tempQuat } = backend;
    const offsets = new Map<BoneName, [number, number, number]>();
    const add = (name: BoneName, x: number, y: number, z: number): void => {
      if (!restQuats.has(name)) return;
      const current = offsets.get(name) ?? [0, 0, 0];
      current[0] += x;
      current[1] += y;
      current[2] += z;
      offsets.set(name, current);
    };

    const posture = POSTURE_OFFSETS[snapshot.idle.posture] ?? POSTURE_OFFSETS.neutral;
    const breath = procedural.breath;
    const look = snapshot.lookAt;

    // Idle posture + breathing + asymmetric micro-sway.
    add('spine', posture.spineX * 0.6 + breath * 0.008, 0, procedural.swayRollDeg * DEG * 0.25);
    add('chest', posture.spineX * 0.4 + breath * 0.012, 0, 0);
    add(
      'head',
      posture.headX + procedural.swayRollDeg * DEG * 0.35,
      procedural.swayYawDeg * DEG * 0.4,
      posture.headZ + procedural.swayRollDeg * DEG * 0.2
    );

    // Look-at: eyes lead (larger direct rotation), softer head/neck follow.
    const yaw = clamp(look.headYaw, -35, 35) * DEG;
    const pitch = clamp(look.headPitch, -20, 20) * DEG;
    add('neck', -pitch * 0.4, yaw * 0.4, 0);
    add('head', -pitch * 0.6, yaw * 0.6, 0);
    add(
      'leftEye',
      -clamp(look.eyePitch, -20, 20) * DEG * 0.8,
      clamp(look.eyeYaw, -35, 35) * DEG * 0.55,
      0
    );
    add(
      'rightEye',
      -clamp(look.eyePitch, -20, 20) * DEG * 0.8,
      clamp(look.eyeYaw, -35, 35) * DEG * 0.55,
      0
    );

    // Natural arms-down rest pose offset from VRM 1.0 T-pose (normalized bones: +X char left,
    // +Y up, +Z forward, XYZ Euler: +Z raises left / lowers right; -X swings lowered arms forward;
    // +Y swings right arm forward). Gesture offsets below blend relative to this rest pose.
    const restArmZ = 1.24;
    let leftUpperArmZ = -restArmZ;
    let leftUpperArmX = -0.04;
    let leftUpperArmY = 0;
    let leftLowerArmZ = -0.14;
    let leftLowerArmX = -0.08;
    let leftLowerArmY = 0;
    let rightUpperArmZ = restArmZ;
    let rightUpperArmX = -0.04;
    let rightUpperArmY = 0;
    let rightLowerArmZ = 0.14;
    let rightLowerArmX = -0.08;
    let rightLowerArmY = 0;

    // Gestures (procedural bone overrides; optional .vrma clips can be layered through the mixer).
    const gesture = snapshot.gesture;
    if (gesture) {
      const p = clamp(gesture.progress, 0, 1);
      const env = smoothstep(0, 0.16, p) * (1 - smoothstep(0.84, 1, p));
      const sign = gesture.variant % 2 === 0 ? 1 : -1;
      const lerpTo = (from: number, to: number): number => from + (to - from) * env;
      switch (gesture.name) {
        case 'nod':
          add('head', Math.sin(p * Math.PI * 4) * 0.14 * env, 0, 0);
          break;
        case 'shake_head':
          add('head', 0, Math.sin(p * Math.PI * 4) * 0.22 * env, 0);
          break;
        case 'wave': {
          const osc = Math.sin(p * Math.PI * 6) * 0.22 * env;
          add('rightShoulder', 0, 0, -0.1 * env);
          rightUpperArmZ = lerpTo(rightUpperArmZ, -0.22);
          rightUpperArmX = lerpTo(rightUpperArmX, -0.08);
          rightUpperArmY = lerpTo(rightUpperArmY, 0.15);
          rightLowerArmZ = lerpTo(rightLowerArmZ, -1.25) + osc;
          rightLowerArmX = lerpTo(rightLowerArmX, -0.08);
          rightLowerArmY = lerpTo(rightLowerArmY, 0.15);
          add('head', -0.02 * env, 0, 0.05 * env * sign);
          break;
        }
        case 'shrug':
          add('leftShoulder', 0, 0, 0.18 * env);
          add('rightShoulder', 0, 0, -0.18 * env);
          leftUpperArmZ = lerpTo(leftUpperArmZ, -0.95);
          leftUpperArmX = lerpTo(leftUpperArmX, -0.15);
          leftUpperArmY = lerpTo(leftUpperArmY, -0.2);
          leftLowerArmZ = lerpTo(leftLowerArmZ, 0.35);
          leftLowerArmX = lerpTo(leftLowerArmX, -0.25);
          leftLowerArmY = lerpTo(leftLowerArmY, -0.45);
          rightUpperArmZ = lerpTo(rightUpperArmZ, 0.95);
          rightUpperArmX = lerpTo(rightUpperArmX, -0.15);
          rightUpperArmY = lerpTo(rightUpperArmY, 0.2);
          rightLowerArmZ = lerpTo(rightLowerArmZ, -0.35);
          rightLowerArmX = lerpTo(rightLowerArmX, -0.25);
          rightLowerArmY = lerpTo(rightLowerArmY, 0.45);
          add('head', -0.04 * env, 0, 0.06 * env * sign);
          break;
        case 'think':
          rightUpperArmZ = lerpTo(rightUpperArmZ, 0.85);
          rightUpperArmX = lerpTo(rightUpperArmX, -0.25);
          rightUpperArmY = lerpTo(rightUpperArmY, 0.85);
          rightLowerArmZ = lerpTo(rightLowerArmZ, -1.25);
          rightLowerArmX = lerpTo(rightLowerArmX, -0.15);
          rightLowerArmY = lerpTo(rightLowerArmY, 0.95);
          add('head', 0.05 * env, 0, 0.12 * env * sign);
          break;
        case 'present':
          rightUpperArmZ = lerpTo(rightUpperArmZ, 0.52);
          rightUpperArmX = lerpTo(rightUpperArmX, -0.15);
          rightUpperArmY = lerpTo(rightUpperArmY, 0.45);
          rightLowerArmZ = lerpTo(rightLowerArmZ, -0.35);
          rightLowerArmX = lerpTo(rightLowerArmX, -0.15);
          rightLowerArmY = lerpTo(rightLowerArmY, 0.25);
          add('head', 0, 0.1 * env, -0.03 * env);
          break;
        case 'thumbs_up':
          rightUpperArmZ = lerpTo(rightUpperArmZ, 0.65);
          rightUpperArmX = lerpTo(rightUpperArmX, -0.18);
          rightUpperArmY = lerpTo(rightUpperArmY, 0.8);
          rightLowerArmZ = lerpTo(rightLowerArmZ, -0.95);
          rightLowerArmX = lerpTo(rightLowerArmX, -0.1);
          rightLowerArmY = lerpTo(rightLowerArmY, 0.55);
          add('head', -0.03 * env, 0, 0.04 * env);
          break;
        case 'celebrate':
          leftUpperArmZ = lerpTo(leftUpperArmZ, 0.72);
          rightUpperArmZ = lerpTo(rightUpperArmZ, -0.72);
          leftLowerArmZ = lerpTo(leftLowerArmZ, 0.25);
          rightLowerArmZ = lerpTo(rightLowerArmZ, -0.25);
          add('head', -0.08 * env, 0, 0);
          break;
      }
    }

    add('leftUpperArm', leftUpperArmX, leftUpperArmY, leftUpperArmZ);
    add('leftLowerArm', leftLowerArmX, leftLowerArmY, leftLowerArmZ);
    add('rightUpperArm', rightUpperArmX, rightUpperArmY, rightUpperArmZ);
    add('rightLowerArm', rightLowerArmX, rightLowerArmY, rightLowerArmZ);

    // Apply accumulated offsets on top of the current post-mixer base pose.
    for (const [name, offset] of offsets) {
      const rest = restQuats.get(name);
      if (!rest) continue;
      tempEuler.set(offset[0], offset[1], offset[2], 'XYZ');
      tempQuat.setFromEuler(tempEuler);
      rest.node.quaternion.multiply(tempQuat);
    }

    // 3) Expressions + real viseme timeline weights (S3 silent timeline; no TTS/audio).
    // `resetValues()` every frame guarantees released/stale viseme weights and mouth override
    // flags cannot stick after speech expiry/cancel.
    const manager = vrm.expressionManager;
    if (manager) {
      manager.resetValues();
      const setExpr = (name: string, value: number): void => {
        if (manager.getExpression(name)) manager.setValue(name, value);
      };
      for (const emotion of EMOTIONS) {
        if (emotion === 'neutral') continue;
        setExpr(emotion, clamp(snapshot.emotion.weights[emotion] ?? 0, 0, 1));
      }
      const mouthOverrideActive = lipSample.busy || lipSample.releasing;
      for (const viseme of VISEMES) {
        const expression = manager.getExpression(viseme);
        if (expression) {
          // overrideMouth=block only while speech (including release/grace) is active; cleared
          // on expiry so emotion mouth shapes are no longer suppressed.
          expression.overrideMouth = mouthOverrideActive ? 'block' : 'none';
          manager.setValue(viseme, clamp(lipSample.weights[viseme] ?? 0, 0, 1));
        }
      }
      setExpr('blink', clamp(1 - procedural.blinkOpen, 0, 1));
    }
  }

  private disposeBackend(): void {
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    if (typeof window !== 'undefined') {
      window.removeEventListener('resize', this.resize);
    }
    this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
    const backend = this.backend;
    this.backend = null;
    if (!backend) return;
    try {
      backend.mixer.stopAllAction();
      backend.mixer.uncacheRoot(backend.vrm.scene);
      backend.vrmUtils.deepDispose(backend.vrm.scene);
      backend.scene.clear();
      backend.renderer.dispose();
    } catch (err) {
      onStageWarning('failed to dispose 3D backend cleanly', err);
    }
  }
}

function disposeObject(object: Object3D): void {
  if (!object) return;
  const maybeMesh = object as Mesh;
  if (maybeMesh.geometry && typeof maybeMesh.geometry.dispose === 'function') {
    maybeMesh.geometry.dispose();
  }
  const materials: Material[] = [];
  if (maybeMesh.material) {
    if (Array.isArray(maybeMesh.material)) materials.push(...maybeMesh.material);
    else materials.push(maybeMesh.material);
  }
  for (const material of materials) {
    for (const value of Object.values(material as unknown as Record<string, unknown>)) {
      if (value && typeof value === 'object' && (value as { isTexture?: boolean }).isTexture) {
        (value as { dispose?: () => void }).dispose?.();
      }
    }
    material.dispose?.();
  }
}

function onStageWarning(message: string, err: unknown): void {
  if (typeof console !== 'undefined' && typeof console.warn === 'function') {
    console.warn(`[avatar-stage] ${message}`, err);
  }
}
