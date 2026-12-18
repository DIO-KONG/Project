import './style.css';
import * as THREE from 'three';
import { CameraSE3Controller } from './core/camera_se3.ts';
import { AsyncFramePacer } from './core/ring_buffer.ts';
import { RealtimeWsClient } from './net/ws_client.ts';
import { BackgroundPass } from './render/background_pass.ts';
import { CockpitForegroundPass } from './render/foreground_pass.ts';
import { BackgroundLightSampler } from './render/light_sampler.ts';
import { RadarPass } from './render/radar_pass.ts';
import { HUDController } from './ui/hud.ts';

const queryWs = new URLSearchParams(window.location.search).get('ws');
const envWs = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_WS_URL;
const defaultWsUrl = queryWs || envWs || 'ws://127.0.0.1:30000/v1/realtime_video/generate';

const canvas = document.querySelector<HTMLCanvasElement>('#webgl-canvas')!;
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.autoClear = false;
renderer.setClearColor(0x070b12, 1.0);

const backgroundPass = new BackgroundPass(window.innerWidth, window.innerHeight);
const foregroundPass = new CockpitForegroundPass(window.innerWidth, window.innerHeight);
const radarPass = new RadarPass();
const lightSampler = new BackgroundLightSampler();
// 队列上限从 6 降到 4，减少最坏情况下的 pacing 延迟
const framePacer = new AsyncFramePacer(16, 4);
const cameraCtrl = new CameraSE3Controller();

// 关键：把离屏雷达纹理绑定到驾驶舱中控圆屏 Shader
foregroundPass.setRadarTexture(radarPass.texture);

let latestCollisionRisk = 0.0;
let renderFrameCount = 0;
let renderFpsTimerMs = performance.now();
let measuredRenderFps = 0;
let lastTickMs = performance.now();
let lastControlSendMs = 0;

function triggerReset(): void {
  const now = performance.now();
  latestCollisionRisk = 0.0;
  framePacer.clear();
  radarPass.clear();
  cameraCtrl.resetAll(now);
  wsClient.sendMsgpack({
    type: 'reset',
    event_id: wsClient.nextEventId(),
    reason: 'user_key_r',
  });
}

const hud = new HUDController(defaultWsUrl, {
  onConnectUrl: (url) => {
    hud.clearError();
    framePacer.clear();
    radarPass.clear();
    cameraCtrl.resetAll(performance.now());
    wsClient.connect(url);
  },
  onToggleMode: () => {
    cameraCtrl.mode = cameraCtrl.mode === 'se3_pose' ? 'camera_actions' : 'se3_pose';
    hud.syncToggles(cameraCtrl.mode, backgroundPass.casStrength > 0.01, foregroundPass.visible);
  },
  onToggleCas: () => {
    backgroundPass.casStrength = backgroundPass.casStrength > 0.01 ? 0.0 : 0.65;
    hud.syncToggles(cameraCtrl.mode, backgroundPass.casStrength > 0.01, foregroundPass.visible);
  },
  onToggleCockpit: () => {
    foregroundPass.visible = !foregroundPass.visible;
    hud.syncToggles(cameraCtrl.mode, backgroundPass.casStrength > 0.01, foregroundPass.visible);
  },
  onReset: () => triggerReset(),
});

const wsClient = new RealtimeWsClient(defaultWsUrl, {
  onStatusChange: (status, detail) => hud.setStatus(status, detail),
  onHealth: (health, err) => hud.setHealth(health, err),
  onReady: (msg) => {
    hud.clearError();
    backgroundPass.setVideoResolution(msg.width, msg.height);
    cameraCtrl.startCalibration(performance.now());
  },
  onError: (msg) => {
    hud.showError(msg.code, msg.message);
  },
  onFrame: (msg) => {
    framePacer.enqueueEncoded({
      imageBytes: msg.image_bytes,
      format: msg.format || 'webp',
      frameId: msg.frame_id,
      ackEventId: msg.ack_event_id ?? 0,
      poseC2W: msg.pose_c2w,
      chunkGenMs: msg.telemetry?.chunk_gen_ms ?? 0,
      encodeMs: msg.telemetry?.encode_ms ?? 0,
    });
  },
  onMapUpdate: (msg) => {
    latestCollisionRisk = THREE.MathUtils.clamp(Number(msg.collision_risk ?? 0), 0, 1);
    radarPass.ingestMapUpdate(msg);
    hud.updateMapTelemetry(msg);
  },
  onGameState: (_msg) => {
    // Reserved for Member C closed-loop HUD fields
  },
});

function sendControlNow(nowMs: number): void {
  if (!wsClient.isOpen) return;
  const pkt = cameraCtrl.buildEventMessage(() => wsClient.nextEventId(), nowMs);
  if (pkt) {
    wsClient.sendMsgpack(pkt);
    lastControlSendMs = nowMs;
  }
}

canvas.addEventListener('click', () => {
  if (document.pointerLockElement !== canvas) {
    canvas.requestPointerLock();
  }
});

document.addEventListener('pointerlockchange', () => {
  hud.setPointerLocked(document.pointerLockElement === canvas);
});

document.addEventListener('mousemove', (ev) => {
  if (document.pointerLockElement !== canvas) return;
  cameraCtrl.accumulateMouse(ev.movementX, ev.movementY, performance.now());
});

window.addEventListener('blur', () => {
  cameraCtrl.clearInputs();
});

window.addEventListener('keydown', (ev) => {
  if (document.activeElement instanceof HTMLInputElement) return;
  const key = ev.key.toUpperCase();

  if (key === 'M') {
    cameraCtrl.mode = cameraCtrl.mode === 'se3_pose' ? 'camera_actions' : 'se3_pose';
    hud.syncToggles(cameraCtrl.mode, backgroundPass.casStrength > 0.01, foregroundPass.visible);
    return;
  }
  if (key === 'C') {
    backgroundPass.casStrength = backgroundPass.casStrength > 0.01 ? 0.0 : 0.65;
    hud.syncToggles(cameraCtrl.mode, backgroundPass.casStrength > 0.01, foregroundPass.visible);
    return;
  }
  if (key === 'F') {
    foregroundPass.visible = !foregroundPass.visible;
    hud.syncToggles(cameraCtrl.mode, backgroundPass.casStrength > 0.01, foregroundPass.visible);
    return;
  }
  if (key === 'R') {
    triggerReset();
    return;
  }

  if (cameraCtrl.handleKeyDown(key)) {
    sendControlNow(performance.now());
  }
});

window.addEventListener('keyup', (ev) => {
  if (document.activeElement instanceof HTMLInputElement) return;
  const key = ev.key.toUpperCase();
  if (cameraCtrl.handleKeyUp(key)) {
    sendControlNow(performance.now());
  }
});

window.addEventListener('resize', () => {
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setSize(w, h);
  backgroundPass.setViewportSize(w, h);
  foregroundPass.setViewportSize(w, h);
});

hud.syncToggles(cameraCtrl.mode, true, true);
wsClient.connect(defaultWsUrl);

function animate(nowMs: number): void {
  requestAnimationFrame(animate);
  const dtSec = Math.min((nowMs - lastTickMs) / 1000, 0.1);
  lastTickMs = nowMs;

  renderFrameCount += 1;
  if (nowMs - renderFpsTimerMs >= 1000) {
    measuredRenderFps = renderFrameCount;
    renderFrameCount = 0;
    renderFpsTimerMs = nowMs;
  }

  const paced = framePacer.step(nowMs, backgroundPass.texture);
  if (paced.swapped) {
    cameraCtrl.syncFromServerPoseIfNeeded(nowMs, paced.poseC2W);
    lightSampler.sampleIfDue(paced.bitmap, 4);
  }

  cameraCtrl.step(dtSec, nowMs);
  const isMoving =
    cameraCtrl.activeKeys.size > 0 ||
    Math.abs(cameraCtrl.motionRates.dyaw) > 1e-3 ||
    Math.abs(cameraCtrl.motionRates.dpitch) > 1e-3;
  if ((isMoving || cameraCtrl.isDirty) && nowMs - lastControlSendMs >= 95) {
    sendControlNow(nowMs);
  }

  const deltaR = cameraCtrl.computeResidualRotation(paced.ackEventId, paced.poseC2W, nowMs);
  backgroundPass.update({
    deltaR,
    hasFrame: paced.bitmap !== null,
    collisionRisk: latestCollisionRisk,
    timeSec: nowMs * 0.001,
  });

  if (foregroundPass.visible) {
    foregroundPass.update({
      dtSec,
      timeSec: nowMs * 0.001,
      motion: cameraCtrl.motionRates,
      collisionRisk: latestCollisionRisk,
      lights: lightSampler,
    });
  }

  // 先把 3D 雷达渲染到离屏 RenderTarget，再画主场景，这样中控屏能采样到最新一帧
  radarPass.renderToTarget(renderer, dtSec);

  renderer.setRenderTarget(null);
  renderer.setViewport(0, 0, window.innerWidth, window.innerHeight);
  renderer.clear();
  renderer.render(backgroundPass.scene, backgroundPass.camera);
  if (foregroundPass.visible) {
    renderer.clearDepth();
    renderer.render(foregroundPass.scene, foregroundPass.camera);
  }

  hud.updateTick({
    nowMs,
    renderFps: measuredRenderFps,
    neuralFps: framePacer.neuralFps,
    chunkGenMs: framePacer.chunkGenMs,
    bufferDepth: framePacer.bufferDepth,
    bufferCap: framePacer.capacity,
    ackEventId: paced.ackEventId,
    ackRttMs: cameraCtrl.ackRttMs,
    calibratingRemainSec: cameraCtrl.calibrationRemainingSeconds(nowMs),
    activeKeys: cameraCtrl.activeKeys,
  });
}

requestAnimationFrame(animate);