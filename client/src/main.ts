import './style.css';
import * as THREE from 'three';
import { encode, decode } from '@msgpack/msgpack';

// ==========================================
// 1. 初始化基础场景与相机
// ==========================================
const canvas = document.querySelector<HTMLCanvasElement>('#webgl-canvas')!;
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);

const sceneBG = new THREE.Scene();
const orthoCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

const sceneFG = new THREE.Scene();
// 新协议建议 vFOV ≈ 58.7° 以匹配背景透视
const perspCamera = new THREE.PerspectiveCamera(58.7, window.innerWidth / window.innerHeight, 0.1, 100);

// ==========================================
// 2. 背景层 + 单应性延迟隐藏 H = K ΔR K^-1
// ==========================================
const streamTexture = new THREE.Texture();
streamTexture.flipY = false;
streamTexture.wrapS = THREE.ClampToEdgeWrapping;
streamTexture.wrapT = THREE.ClampToEdgeWrapping;

const bgMaterial = new THREE.ShaderMaterial({
  uniforms: {
    uTexture: { value: streamTexture },
    uHomography: { value: new THREE.Matrix3() },
    uScale: { value: 1.12 },
    uHasFrame: { value: 0.0 }
  },
  vertexShader: `
    uniform mat3 uHomography;
    uniform float uScale;
    varying vec2 vUv;
    void main() {
      vec3 p = uHomography * vec3(position.xy * uScale, 1.0);
      vec2 ndc = p.xy / p.z;
      vUv = vec2(uv.x, 1.0 - uv.y);
      gl_Position = vec4(ndc, 0.0, 1.0);
    }
  `,
  fragmentShader: `
    uniform sampler2D uTexture;
    uniform float uHasFrame;
    varying vec2 vUv;
    void main() {
      vec3 col = vec3(0.8, 0.0, 0.0);
      if (uHasFrame > 0.5) {
        col = texture2D(uTexture, vUv).rgb;
      }
      gl_FragColor = vec4(col, 1.0);
    }
  `
});
const backgroundMesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), bgMaterial);
sceneBG.add(backgroundMesh);

function computeHomography(yaw: number, pitch: number, f: number): THREE.Matrix3 {
  const cy = Math.cos(-yaw), sy = Math.sin(-yaw);
  const cp = Math.cos(-pitch), sp = Math.sin(-pitch);
  const R00 = cy, R01 = sy * sp, R02 = sy * cp;
  const R10 = 0,  R11 = cp,      R12 = -sp;
  const R20 = -sy, R21 = cy * sp, R22 = cy * cp;
  const H = new THREE.Matrix3();
  H.set(
    R00, R01, R02 * f,
    R10, R11, R12 * f,
    R20 / f, R21 / f, R22
  );
  return H;
}

// ==========================================
// 3. 3D 前景（法杖占位）
// ==========================================
sceneFG.add(new THREE.AmbientLight(0xffffff, 0.6));
const pointLight = new THREE.PointLight(0x00ffff, 2, 10);
pointLight.position.set(0.4, -0.1, -0.8);
sceneFG.add(pointLight);

const wandGroup = new THREE.Group();
const stick = new THREE.Mesh(
  new THREE.CylinderGeometry(0.02, 0.03, 1.2, 16),
  new THREE.MeshStandardMaterial({ color: 0x4a2e15, roughness: 0.8 })
);
stick.position.set(0, -0.2, 0);
wandGroup.add(stick);

const crystal = new THREE.Mesh(
  new THREE.OctahedronGeometry(0.12, 0),
  new THREE.MeshStandardMaterial({ color: 0x00ffff, emissive: 0x0088ff, emissiveIntensity: 1.5 })
);
crystal.position.set(0, 0.35, 0);
wandGroup.add(crystal);

wandGroup.position.set(0.45, -0.45, -1.2);
wandGroup.rotation.set(0, -0.5, 0.3);
sceneFG.add(wandGroup);

const baseWandPos = wandGroup.position.clone();
const baseWandRot = wandGroup.rotation.clone();
let currentSway = 0;

// ==========================================
// 4. 3D 点云雷达
// ==========================================
const sceneRadar = new THREE.Scene();
const radarCamera = new THREE.PerspectiveCamera(60, 1, 0.1, 100);
radarCamera.position.set(0, 25, 0);
radarCamera.lookAt(0, 0, 0);

const radarGeometry = new THREE.BufferGeometry();
const positions = new Float32Array(4096 * 3);
const colors = new Float32Array(4096 * 3);
radarGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
radarGeometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
sceneRadar.add(new THREE.Points(
  radarGeometry,
  new THREE.PointsMaterial({ size: 0.25, vertexColors: true })
));

const radarRing = new THREE.Mesh(
  new THREE.RingGeometry(8, 8.2, 64),
  new THREE.MeshBasicMaterial({ color: 0x00ff00, side: THREE.DoubleSide, transparent: true, opacity: 0.3 })
);
radarRing.rotation.x = -Math.PI / 2;
sceneRadar.add(radarRing);

const frustumGeo = new THREE.ConeGeometry(0.7, 1.8, 4);
frustumGeo.rotateX(Math.PI / 2);
frustumGeo.translate(0, 0, 0.9);
const cameraFrustum = new THREE.Mesh(
  frustumGeo,
  new THREE.MeshBasicMaterial({ color: 0x00ffff, wireframe: true })
);
sceneRadar.add(cameraFrustum);

let collisionRisk = 0;
const radarSize = 200;
const radarX = 20;
const radarY = 20;

// ==========================================
// 5. GLSL 后处理
// ==========================================
const renderTarget = new THREE.WebGLRenderTarget(window.innerWidth, window.innerHeight);
const postScene = new THREE.Scene();
const postCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const postMaterial = new THREE.ShaderMaterial({
  uniforms: {
    tDiffuse: { value: renderTarget.texture },
    uIntensity: { value: 0.0 },
    uTime: { value: 0.0 }
  },
  vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=vec4(position,1.0); }`,
  fragmentShader: `
    uniform sampler2D tDiffuse;
    uniform float uIntensity;
    uniform float uTime;
    varying vec2 vUv;
    void main() {
      float dist = distance(vUv, vec2(0.5));
      float vignette = smoothstep(0.2, 0.8, dist);
      vec2 dir = normalize(vUv - vec2(0.5));
      float offset = uIntensity * 0.02;
      float r = texture2D(tDiffuse, vUv + dir * offset).r;
      float g = texture2D(tDiffuse, vUv).g;
      float b = texture2D(tDiffuse, vUv - dir * offset).b;
      vec3 color = vec3(r, g, b);
      vec3 hurtColor = vec3(0.8, 0.0, 0.0);
      color = mix(color, hurtColor, vignette * uIntensity);
      float pulse = sin(uTime * 10.0) * 0.1 + 0.9;
      if (uIntensity > 0.5) color *= pulse;
      gl_FragColor = vec4(color, 1.0);
    }
  `
});
postScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), postMaterial));
let testHurt = 0;

// ==========================================
// 6. SE(3) 相机状态 & 校准状态
// ==========================================
let camX = 0, camY = 0, camZ = 0;
let camYaw = 0, camPitch = 0;
let lastSE3Time = performance.now();

// 新协议：init / reset 后前 1.0s 服务端校准，忽略玩家输入
let calibratingUntil = 0;
let lastAckEventId = 0;

function buildPoseC2W(x: number, y: number, z: number, yaw: number, pitch: number): number[][] {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  return [
    [cy, sy * sp, sy * cp, x],
    [0,  cp,      -sp,     y],
    [-sy, cy * sp, cy * cp, z],
    [0,  0,        0,      1]
  ];
}

const activeKeys = new Set<string>();

function getVelocities() {
  const speed = 2.0;
  const turnSpeed = 1.5;
  let vx = 0, vz = 0, vyaw = 0;
  const cyaw = Math.cos(camYaw), syaw = Math.sin(camYaw);
  if (activeKeys.has('W')) { vx += syaw * speed; vz += cyaw * speed; }
  if (activeKeys.has('S')) { vx -= syaw * speed; vz -= cyaw * speed; }
  if (activeKeys.has('A') || activeKeys.has('J')) vyaw -= turnSpeed;
  if (activeKeys.has('D') || activeKeys.has('L')) vyaw += turnSpeed;
  return { vx, vz, vyaw };
}

function sendSE3Pose() {
  if (ws.readyState !== WebSocket.OPEN) return;
  if (performance.now() < calibratingUntil) return; // 校准期间不发玩家位姿

  const { vx, vz, vyaw } = getVelocities();
  const poses_c2w: number[][][] = [];
  for (let k = 0; k < 4; k++) {
    const dtk = k * 0.25;
    poses_c2w.push(buildPoseC2W(
      camX + vx * dtk,
      camY,
      camZ + vz * dtk,
      camYaw + vyaw * dtk,
      camPitch
    ));
  }
  const W = 832, H = 464;
  const intrinsics = [800 / W, 800 / H, 0.5, 0.5];

  ws.send(encode({
    type: "event",
    kind: "se3_pose",
    payload: { poses_c2w, intrinsics }
  }));
}

// ==========================================
// 7. 渲染循环 & Frame Pacer
// ==========================================
let pendingYaw = 0, pendingPitch = 0;
const MOUSE_SENS = 0.0022;

canvas.addEventListener('click', () => { canvas.requestPointerLock(); });
document.addEventListener('mousemove', (e) => {
  if (document.pointerLockElement !== canvas) return;
  if (performance.now() < calibratingUntil) return; // 校准期间忽略鼠标

  const dyaw = e.movementX * MOUSE_SENS;
  const dpitch = e.movementY * MOUSE_SENS;
  camYaw += dyaw;
  camPitch = THREE.MathUtils.clamp(camPitch + dpitch, -0.8, 0.8);
  pendingYaw += dyaw;
  pendingPitch += dpitch;
  sendSE3Pose();
});

const frameBuffer: ImageBitmap[] = [];
let displayedBitmap: ImageBitmap | null = null;

const hudFps = document.getElementById('hud-fps')!;
const hudNeuralFps = document.getElementById('hud-neural-fps')!;
const hudChunkMs = document.getElementById('hud-chunk-ms')!;
const hudBuffer = document.getElementById('hud-buffer')!;
const hudKeys = document.getElementById('hud-keys')!;

let lastTime = performance.now();
let fpsLastTime = performance.now();
let frames = 0;

let lastFrameDrawTime = 0;
const TARGET_NEURAL_FPS = 16;
const FRAME_INTERVAL = 1000 / TARGET_NEURAL_FPS;
let neuralFpsCounter = 0;
let neuralFpsTimer = performance.now();

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  const dt = Math.min((now - lastTime) / 1000, 0.1);
  lastTime = now;

  frames++;
  if (now >= fpsLastTime + 1000) {
    hudFps.innerText = frames.toString();
    frames = 0;
    fpsLastTime = now;
  }

  // 校准提示
  if (now < calibratingUntil) {
    const remain = ((calibratingUntil - now) / 1000).toFixed(1);
    hudKeys.innerText = `[ CALIBRATING ${remain}s ]`;
    hudKeys.style.color = '#ffaa00';
  } else if (hudKeys.innerText.includes('CALIBRATING')) {
    hudKeys.innerText = activeKeys.size > 0
      ? `[ ${Array.from(activeKeys).join(' + ')} ]`
      : '[ ]';
    hudKeys.style.color = '#ffff00';
    pendingYaw = 0;
    pendingPitch = 0;
  }

  pendingYaw = THREE.MathUtils.lerp(pendingYaw, 0, 0.08);
  pendingPitch = THREE.MathUtils.lerp(pendingPitch, 0, 0.08);
  bgMaterial.uniforms.uHomography.value.copy(computeHomography(pendingYaw, pendingPitch, 1.2));

  if (frameBuffer.length > 0 && (now - lastFrameDrawTime >= FRAME_INTERVAL)) {
    lastFrameDrawTime = now;
    const nextBitmap = frameBuffer.shift();
    if (nextBitmap) {
      if (displayedBitmap) displayedBitmap.close();
      displayedBitmap = nextBitmap;
      streamTexture.image = displayedBitmap;
      streamTexture.needsUpdate = true;
      bgMaterial.uniforms.uHasFrame.value = 1.0;

      pendingYaw *= 0.35;
      pendingPitch *= 0.35;

      neuralFpsCounter++;
      if (now - neuralFpsTimer >= 1000) {
        hudNeuralFps.innerText = neuralFpsCounter.toString();
        neuralFpsCounter = 0;
        neuralFpsTimer = now;
      }
    }
  }
  hudBuffer.innerText = `${frameBuffer.length} / 16`;

  wandGroup.position.y = baseWandPos.y + Math.sin(now * 0.002) * 0.02;
  wandGroup.rotation.y = baseWandRot.y + pendingYaw * 2;
  wandGroup.rotation.x = baseWandRot.x + pendingPitch * 2;
  wandGroup.rotation.z = baseWandRot.z + currentSway;
  currentSway = THREE.MathUtils.lerp(currentSway, 0, 0.1);
  crystal.rotation.y += dt * 1.5;

  renderer.setRenderTarget(renderTarget);
  renderer.autoClear = false;
  renderer.clear();
  renderer.render(sceneBG, orthoCamera);
  renderer.clearDepth();
  renderer.render(sceneFG, perspCamera);

  renderer.setRenderTarget(null);
  const hurtIntensity = Math.max(collisionRisk, testHurt);
  postMaterial.uniforms.uIntensity.value = THREE.MathUtils.lerp(
    postMaterial.uniforms.uIntensity.value,
    hurtIntensity,
    0.1
  );
  postMaterial.uniforms.uTime.value = now * 0.001;
  renderer.render(postScene, postCamera);

  renderer.setScissorTest(true);
  renderer.setViewport(radarX, radarY, radarSize, radarSize);
  renderer.setScissor(radarX, radarY, radarSize, radarSize);
  renderer.setClearColor(collisionRisk > 0.6 ? 0x550000 : 0x050510, 1);
  renderer.clear();
  renderer.render(sceneRadar, radarCamera);

  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, window.innerWidth, window.innerHeight);
}
animate();

window.addEventListener('resize', () => {
  perspCamera.aspect = window.innerWidth / window.innerHeight;
  perspCamera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderTarget.setSize(window.innerWidth, window.innerHeight);
});

// ==========================================
// 8. 网络通信 + /health 探活 + error 处理
// ==========================================
const wsUrl = (import.meta as any).env?.VITE_WS_URL || 'ws://127.0.0.1:30000/v1/realtime_video/generate';
const healthUrl = wsUrl
  .replace(/^wss?/, (m: string) => (m === 'wss' ? 'https' : 'http'))
  .replace(/\/v1\/.*$/, '/health');

fetch(healthUrl)
  .then(r => r.json())
  .then(data => console.log('[health]', data))
  .catch(err => console.warn('[health] 探活失败:', err));

const ws = new WebSocket(wsUrl);
ws.binaryType = 'arraybuffer';

ws.onopen = () => {
  calibratingUntil = performance.now() + 1000;
  ws.send(encode({
    type: "init",
    prompt: "test",
    size: "832x464",
    fps: 16,
    num_frames: 16,
    realtime_output_format: "webp"
  }));
};

ws.onmessage = async (event) => {
  try {
    const msg: any = decode(new Uint8Array(event.data));

    if (msg.type === 'error') {
      // 新协议：错误消息必须处理，否则会卡死等 ready
      hudKeys.innerText = `ERROR: ${msg.code || 'unknown'}`;
      hudKeys.style.color = '#ff0000';
      console.error('[server error]', msg);
      return;
    }

    if (msg.type === 'ready') {
      if (msg.engine) console.log('[ready] engine=', msg.engine, 'width=', msg.width, 'height=', msg.height);
      if (performance.now() >= calibratingUntil) {
        hudKeys.innerText = '[ Ready ]';
      }
    }
    else if (msg.type === 'frame') {
      if (msg.ack_event_id !== undefined) lastAckEventId = msg.ack_event_id;
      const imgU8 = msg.image_bytes;
      if (imgU8 && imgU8.length > 0) {
        const blob = new Blob([imgU8], { type: 'image/webp' });
        const bitmap = await createImageBitmap(blob);
        if (frameBuffer.length >= 16) {
          const dropped = frameBuffer.shift();
          dropped?.close();
        }
        frameBuffer.push(bitmap);
      }
      const genMs = msg.telemetry?.chunk_gen_ms ?? msg.chunk_gen_ms;
      if (genMs !== undefined) hudChunkMs.innerText = Number(genMs).toFixed(0);
    }
    else if (msg.type === 'map_update') {
      collisionRisk = Number(msg.collision_risk ?? 0);
      const pts = msg.points_xyz;
      const rgb = msg.points_rgb;
      if (pts && rgb) {
        const posAttr = radarGeometry.getAttribute('position') as THREE.BufferAttribute;
        const colAttr = radarGeometry.getAttribute('color') as THREE.BufferAttribute;
        const n = Math.min(pts.length, 4096);
        for (let i = 0; i < n; i++) {
          posAttr.setXYZ(i, pts[i][0], pts[i][1], pts[i][2]);
          colAttr.setXYZ(i, rgb[i][0] / 255, rgb[i][1] / 255, rgb[i][2] / 255);
        }
        radarGeometry.setDrawRange(0, n);
        posAttr.needsUpdate = true;
        colAttr.needsUpdate = true;
      }
      const pose = msg.pose_map_c2w;
      if (pose && pose.length >= 3) {
        const px = pose[0][3], py = pose[1][3], pz = pose[2][3];
        const fx = pose[0][2], fy = pose[1][2], fz = pose[2][2];
        const forward = new THREE.Vector3(fx, fy, fz).normalize();
        cameraFrustum.position.set(px, py, pz);
        cameraFrustum.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), forward);
      }
    }
  } catch (err) {
    console.error('消息解析失败:', err);
  }
};

// ==========================================
// 9. 键盘控制
// ==========================================
setInterval(() => {
  if (activeKeys.size > 0 && performance.now() >= calibratingUntil) {
    const now = performance.now();
    const dt = (now - lastSE3Time) / 1000;
    lastSE3Time = now;
    const speed = 2.0;
    const turnSpeed = 1.5;

    if (activeKeys.has('W')) {
      camX += Math.sin(camYaw) * speed * dt;
      camZ += Math.cos(camYaw) * speed * dt;
    }
    if (activeKeys.has('S')) {
      camX -= Math.sin(camYaw) * speed * dt;
      camZ -= Math.cos(camYaw) * speed * dt;
    }
    if (activeKeys.has('A') || activeKeys.has('J')) camYaw -= turnSpeed * dt;
    if (activeKeys.has('D') || activeKeys.has('L')) camYaw += turnSpeed * dt;

    sendSE3Pose();
  }
}, 100);

window.addEventListener('keydown', (e) => {
  const key = e.key.toUpperCase();
  if (!activeKeys.has(key)) {
    activeKeys.add(key);
    if (performance.now() >= calibratingUntil) {
      hudKeys.innerText = `[ ${Array.from(activeKeys).join(' + ')} ]`;
      hudKeys.style.color = '#ffff00';
    }

    if (key === 'W') currentSway = 0.08;
    if (key === 'S') currentSway = -0.08;
    if (key === 'A' || key === 'J') currentSway = 0.05;
    if (key === 'D' || key === 'L') currentSway = -0.05;

    if (key === 'H') testHurt = Math.min(1.0, testHurt + 0.2);
    if (key === 'R') {
      testHurt = 0;
      collisionRisk = 0;
      calibratingUntil = performance.now() + 1000; // reset 后也校准 1s
      pendingYaw = 0;
      pendingPitch = 0;
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(encode({ type: "reset", reason: "user_key_r" }));
      }
    }

    lastSE3Time = performance.now();
    sendSE3Pose();
  }
});

window.addEventListener('keyup', (e) => {
  const key = e.key.toUpperCase();
  if (activeKeys.has(key)) {
    activeKeys.delete(key);
    if (performance.now() >= calibratingUntil) {
      hudKeys.innerText = activeKeys.size > 0
        ? `[ ${Array.from(activeKeys).join(' + ')} ]`
        : '[ ]';
    }
    sendSE3Pose();
  }
});