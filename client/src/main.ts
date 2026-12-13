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
const perspCamera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 100);

// ==========================================
// 2. 构建背景层
// ==========================================
const geometry = new THREE.PlaneGeometry(2, 2);
const streamTexture = new THREE.Texture();
streamTexture.flipY = false;
streamTexture.wrapS = THREE.ClampToEdgeWrapping;
streamTexture.wrapT = THREE.ClampToEdgeWrapping;
const bgMaterial = new THREE.MeshBasicMaterial({ color: 0xff0000, map: streamTexture });
const backgroundMesh = new THREE.Mesh(geometry, bgMaterial);
backgroundMesh.scale.set(1.1, -1.1, 1);
sceneBG.add(backgroundMesh);

// ==========================================
// 3. 构建前景层 (3D 法杖)
// ==========================================
const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
sceneFG.add(ambientLight);
const pointLight = new THREE.PointLight(0x00ffff, 2, 10);
pointLight.position.set(0.4, -0.1, -0.8); 
sceneFG.add(pointLight);

const wandGroup = new THREE.Group();
const stickGeo = new THREE.CylinderGeometry(0.02, 0.03, 1.2, 16);
const stickMat = new THREE.MeshStandardMaterial({ color: 0x4a2e15, roughness: 0.8 });
const stick = new THREE.Mesh(stickGeo, stickMat);
stick.position.set(0, -0.2, 0);
wandGroup.add(stick);
const crystalGeo = new THREE.OctahedronGeometry(0.12, 0);
const crystalMat = new THREE.MeshStandardMaterial({ color: 0x00ffff, emissive: 0x0088ff, emissiveIntensity: 1.5 });
const crystal = new THREE.Mesh(crystalGeo, crystalMat);
crystal.position.set(0, 0.35, 0);
wandGroup.add(crystal);
wandGroup.position.set(0.45, -0.45, -1.2);
wandGroup.rotation.set(0, -0.5, 0.3);
sceneFG.add(wandGroup);
const baseWandPos = wandGroup.position.clone();
const baseWandRot = wandGroup.rotation.clone();
let currentSway = 0; 

// ==========================================
// 4. 3D 点云雷达系统
// ==========================================
const sceneRadar = new THREE.Scene();
const radarCamera = new THREE.PerspectiveCamera(60, 1, 0.1, 100);
radarCamera.position.set(0, 25, 0); 
radarCamera.lookAt(0, 0, 0);

const radarGeometry = new THREE.BufferGeometry();
const positions = new Float32Array(2048 * 3);
const colors = new Float32Array(2048 * 3);
radarGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
radarGeometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

const radarMaterial = new THREE.PointsMaterial({ size: 0.3, vertexColors: true });
const radarPoints = new THREE.Points(radarGeometry, radarMaterial);
sceneRadar.add(radarPoints);

const ringGeoRadar = new THREE.RingGeometry(8, 8.2, 64);
const ringMatRadar = new THREE.MeshBasicMaterial({ color: 0x00ff00, side: THREE.DoubleSide, transparent: true, opacity: 0.3 });
const radarRing = new THREE.Mesh(ringGeoRadar, ringMatRadar);
radarRing.rotation.x = -Math.PI / 2;
sceneRadar.add(radarRing);

const scanGeo = new THREE.PlaneGeometry(16, 0.1);
const scanMat = new THREE.MeshBasicMaterial({ color: 0x00ff00, side: THREE.DoubleSide, transparent: true, opacity: 0.5 });
const scanLine = new THREE.Mesh(scanGeo, scanMat);
scanLine.rotation.x = -Math.PI / 2;
sceneRadar.add(scanLine);

let collisionWarning = false;
const radarSize = 200;
const radarX = 20;
const radarY = 20;

// ==========================================
// 5. GLSL 后处理 (受伤滤镜)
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
  vertexShader: `
    varying vec2 vUv;
    void main() { vUv = uv; gl_Position = vec4(position, 1.0); }
  `,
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
const postQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), postMaterial);
postScene.add(postQuad);

let hp = 100;
let targetIntensity = 0.0;

// ==========================================
// 6. SE(3) 相机状态与矩阵发送
// ==========================================
let camX = 0, camY = 0, camZ = 0;
let camYaw = 0, camPitch = 0;
let lastSE3Time = performance.now();

function sendSE3Pose() {
  if (ws.readyState !== WebSocket.OPEN) return;
  const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  const r00 = cy, r01 = sy * sp, r02 = sy * cp;
  const r10 = 0,  r11 = cp,    r12 = -sp;
  const r20 = -sy, r21 = cy * sp, r22 = cy * cp;

  const pose_c2w = [
    [r00, r01, r02, camX],
    [r10, r11, r12, camY],
    [r20, r21, r22, camZ],
    [0,   0,   0,   1]
  ];
  const intrinsics = [800, 800, 416, 232]; 

  ws.send(encode({
    type: "event",
    kind: "se3_pose",
    payload: { poses_c2w: [pose_c2w, pose_c2w, pose_c2w, pose_c2w], intrinsics: intrinsics }
  }));
}

// ==========================================
// 7. 渲染循环 & 鼠标延迟隐藏
// ==========================================
let targetOffsetX = 0, targetOffsetY = 0;
let currentOffsetX = 0, currentOffsetY = 0;
let mouseVelocityX = 0, mouseVelocityY = 0;

canvas.addEventListener('click', () => { canvas.requestPointerLock(); });
document.addEventListener('mousemove', (e) => {
  if (document.pointerLockElement === canvas) {
    // 【修正】向右滑鼠标 -> X速度增加，背景向左移（视觉向右）
    mouseVelocityX += e.movementX * 0.0015;
    mouseVelocityY -= e.movementY * 0.0015;
  }
});

const frameBuffer: ImageBitmap[] = []; 
const hudFps = document.getElementById('hud-fps')!;
const hudStatus = document.getElementById('hud-status')!;
let lastTime = performance.now();
let fpsLastTime = performance.now();
let frames = 0;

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

  // 鼠标惯性导致的视角偏移
  targetOffsetX += mouseVelocityX;
  targetOffsetY += mouseVelocityY;
  targetOffsetX = THREE.MathUtils.clamp(targetOffsetX, -0.2, 0.2);
  targetOffsetY = THREE.MathUtils.clamp(targetOffsetY, -0.15, 0.15);
  mouseVelocityX = THREE.MathUtils.lerp(mouseVelocityX, 0, 0.15);
  mouseVelocityY = THREE.MathUtils.lerp(mouseVelocityY, 0, 0.15);
  
  // 平滑回正
  targetOffsetX = THREE.MathUtils.lerp(targetOffsetX, 0, 0.05);
  targetOffsetY = THREE.MathUtils.lerp(targetOffsetY, 0, 0.05);
  currentOffsetX = THREE.MathUtils.lerp(currentOffsetX, targetOffsetX, 0.2);
  currentOffsetY = THREE.MathUtils.lerp(currentOffsetY, targetOffsetY, 0.2);
  
  streamTexture.offset.x = currentOffsetX;
  streamTexture.offset.y = currentOffsetY;

  // 更新背景视频流
  if (frameBuffer.length > 0) {
    if (frameBuffer.length > 30) frameBuffer.splice(0, frameBuffer.length - 1);
    const bitmap = frameBuffer.shift();
    if (bitmap) {
      streamTexture.image = bitmap;
      streamTexture.needsUpdate = true; 
      bgMaterial.color.setHex(0xffffff); 
    }
  }

  // 法杖动画
  wandGroup.position.y = baseWandPos.y + Math.sin(now * 0.002) * 0.02;
  wandGroup.rotation.y = baseWandRot.y + currentOffsetX * 2;
  wandGroup.rotation.x = baseWandRot.x + currentOffsetY * 2;
  wandGroup.rotation.z = baseWandRot.z + currentSway;
  currentSway = THREE.MathUtils.lerp(currentSway, 0, 0.1);
  crystal.rotation.y += dt * 1.5;

  // 雷达扫描线
  scanLine.rotation.z -= dt * 2.0;

  // 1. 渲染主画面到 RenderTarget
  renderer.setRenderTarget(renderTarget);
  renderer.autoClear = false;
  renderer.clear();
  renderer.render(sceneBG, orthoCamera); 
  renderer.clearDepth();                  
  renderer.render(sceneFG, perspCamera);  

  // 2. GLSL 后处理输出到屏幕
  renderer.setRenderTarget(null);
  targetIntensity = (100 - hp) / 100;
  postMaterial.uniforms.uIntensity.value = THREE.MathUtils.lerp(postMaterial.uniforms.uIntensity.value, targetIntensity, 0.1);
  postMaterial.uniforms.uTime.value = now * 0.001;
  renderer.render(postScene, postCamera);

  // 3. 雷达画中画渲染
  renderer.setScissorTest(true);
  renderer.setViewport(radarX, radarY, radarSize, radarSize);
  renderer.setScissor(radarX, radarY, radarSize, radarSize);
  renderer.setClearColor(collisionWarning ? 0x550000 : 0x050510, 1);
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
// 8. 网络通信 & 键盘控制
// ==========================================
const ws = new WebSocket('ws://127.0.0.1:30000/v1/realtime_video/generate');
ws.binaryType = 'arraybuffer';

ws.onopen = () => {
  hudStatus.innerText = 'Connected, Init...';
  ws.send(encode({ type: "init", prompt: "test", size: "832x464", fps: 16, num_frames: 16, realtime_output_format: "webp" }));
};

ws.onmessage = async (event) => {
  try {
    const msg: any = decode(new Uint8Array(event.data));
    
    if (msg.type === 'ready') {
      hudStatus.innerText = 'Ready! Streaming...';
      hudStatus.style.color = '#00ff00';
    } 
    else if (msg.type === 'frame') {
      hudStatus.innerText = `Buffer: ${frameBuffer.length}`;
      const imgU8 = msg.image_bytes; 
      if (imgU8 && imgU8.length > 0) {
        const blob = new Blob([imgU8], { type: 'image/webp' });
        const bitmap = await createImageBitmap(blob);
        frameBuffer.push(bitmap);
      }
    }
    else if (msg.type === 'map_update') {
      collisionWarning = msg.collision_warning; 
      const posU8 = msg.points_xyz_f32 as Uint8Array;
      const colU8 = msg.points_rgb_u8 as Uint8Array;
      if (!posU8 || !colU8) return;
      
      const posBuffer = new Float32Array(posU8.buffer, posU8.byteOffset, posU8.byteLength / 4);
      const colorBuffer = new Uint8Array(colU8.buffer, colU8.byteOffset, colU8.byteLength);
      
      const posAttr = radarGeometry.getAttribute('position') as THREE.BufferAttribute;
      const colAttr = radarGeometry.getAttribute('color') as THREE.BufferAttribute;
      
      const numPoints = posBuffer.length / 3;
      for (let i = 0; i < numPoints; i++) {
        posAttr.setXYZ(i, posBuffer[i*3], 0, posBuffer[i*3+2]); 
        colAttr.setXYZ(i, colorBuffer[i*3]/255, colorBuffer[i*3+1]/255, colorBuffer[i*3+2]/255);
      }
      radarGeometry.setDrawRange(0, numPoints);
      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
    }
  } catch (err) {}
};

const activeKeys = new Set<string>();

setInterval(() => {
  if (activeKeys.size > 0) {
    const now = performance.now();
    const dt = (now - lastSE3Time) / 1000;
    lastSE3Time = now;
    const speed = 2.0;
    const turnSpeed = 1.5;
    if (activeKeys.has('W')) camZ += speed * dt;
    if (activeKeys.has('S')) camZ -= speed * dt;
    if (activeKeys.has('A') || activeKeys.has('J')) camYaw += turnSpeed * dt;
    if (activeKeys.has('D') || activeKeys.has('L')) camYaw -= turnSpeed * dt;
    sendSE3Pose();
  }
}, 100);

window.addEventListener('keydown', (e) => {
  const key = e.key.toUpperCase();
  if (!activeKeys.has(key)) {
    activeKeys.add(key);
    
    if (key === 'W') currentSway = 0.08;
    if (key === 'S') currentSway = -0.08;
    if (key === 'A' || key === 'J') currentSway = 0.05;
    if (key === 'D' || key === 'L') currentSway = -0.05;
    
    if (key === 'H') hp = Math.max(0, hp - 20);
    if (key === 'R') hp = 100;
    
    lastSE3Time = performance.now();
    sendSE3Pose();
  }
});

window.addEventListener('keyup', (e) => {
  const key = e.key.toUpperCase();
  if (activeKeys.has(key)) {
    activeKeys.delete(key);
    sendSE3Pose();
  }
});