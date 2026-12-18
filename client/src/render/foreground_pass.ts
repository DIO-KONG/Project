import * as THREE from 'three';
import type { BackgroundLightSampler } from './light_sampler.ts';

/**
 * Camera-Space 3D Mech Cockpit Foreground Pass (`vFOV = 58.7 deg`).
 *
 * CG Architecture & Rationale:
 * - Rendered strictly in camera-local space after clearing only the depth buffer
 *   (`renderer.clearDepth()`), cleanly bypassing `LingBot-World`'s lack of per-frame
 *   Z-buffer and 12.6% Action-Geometry Slip.
 * - Armored left/right A-pillars, upper visor brow, and lower console frame the outer
 *   edges of the viewport, naturally masking rotational Homography edge artifacts while
 *   keeping the central 75%+ play window unobstructed.
 * - Custom GLSL Surface Shader implements:
 *     1. Hemisphere ambient irradiance (`mix(uGroundColor, uSkyColor, N.y * 0.5 + 0.5)`),
 *     2. Key-light Lambert diffuse + Blinn-Phong specular highlight (`H = normalize(L + V)`),
 *     3. Schlick-approximated Fresnel rim glow for sharp metallic silhouette separation,
 *     4. Diegetic chassis status glow modulated by `uCollisionRisk`.
 * - Spring-damper inertia responds smoothly to WASD locomotion bob/roll and mouse yaw/pitch rate.
 */
export class CockpitForegroundPass {
  public readonly scene = new THREE.Scene();
  public readonly camera: THREE.PerspectiveCamera;
  public readonly root = new THREE.Group();
  public visible = true;

  private readonly armorMat: THREE.ShaderMaterial;
  private readonly darkTrimMat: THREE.ShaderMaterial;
  private readonly statusMat: THREE.ShaderMaterial;

  private swayPos = new THREE.Vector3();
  private swayRot = new THREE.Vector3();
  private bobPhase = 0;

  constructor(viewWidth: number, viewHeight: number) {
    // Match 832x464 @ hFOV=90 deg vertical field of view (~58.7 deg)
    this.camera = new THREE.PerspectiveCamera(58.7, viewWidth / Math.max(1, viewHeight), 0.05, 20.0);

    const makeArmorShader = (baseRgb: [number, number, number], roughness: number, f0: number) =>
      new THREE.ShaderMaterial({
        uniforms: {
          uBaseColor: { value: new THREE.Color(...baseRgb) },
          uSkyColor: { value: new THREE.Color(0.52, 0.65, 0.85) },
          uGroundColor: { value: new THREE.Color(0.24, 0.22, 0.28) },
          uKeyColor: { value: new THREE.Color(0.95, 0.92, 0.88) },
          uKeyDir: { value: new THREE.Vector3(0.35, 0.72, 0.55).normalize() },
          uRoughness: { value: roughness },
          uFresnelF0: { value: f0 },
          uCollisionRisk: { value: 0.0 },
        },
        vertexShader: /* glsl */ `
          varying vec3 vNormalView;
          varying vec3 vViewPos;
          void main() {
            vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
            vViewPos = -mvPos.xyz;
            vNormalView = normalize(normalMatrix * normal);
            gl_Position = projectionMatrix * mvPos;
          }
        `,
        fragmentShader: /* glsl */ `
          uniform vec3 uBaseColor;
          uniform vec3 uSkyColor;
          uniform vec3 uGroundColor;
          uniform vec3 uKeyColor;
          uniform vec3 uKeyDir;
          uniform float uRoughness;
          uniform float uFresnelF0;
          uniform float uCollisionRisk;

          varying vec3 vNormalView;
          varying vec3 vViewPos;

          void main() {
            vec3 N = normalize(vNormalView);
            vec3 V = normalize(vViewPos);
            vec3 L = normalize(uKeyDir);
            vec3 H = normalize(L + V);

            // Coupled hemisphere ambient from live 16x9 background frame
            float hemiT = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
            vec3 ambient = mix(uGroundColor, uSkyColor, hemiT) * uBaseColor * 0.65;

            // Diffuse + Blinn-Phong specular
            float ndotl = max(dot(N, L), 0.0);
            vec3 diffuse = uBaseColor * uKeyColor * ndotl * 0.72;

            float shininess = mix(96.0, 16.0, clamp(uRoughness, 0.0, 1.0));
            float specPow = pow(max(dot(N, H), 0.0), shininess);
            vec3 specular = uKeyColor * specPow * mix(0.45, 0.12, uRoughness);

            // Schlick Fresnel rim
            float fresnel = uFresnelF0 + (1.0 - uFresnelF0) * pow(1.0 - max(dot(N, V), 0.0), 4.0);
            vec3 alertTint = vec3(1.0, 0.18, 0.08) * clamp(uCollisionRisk, 0.0, 1.0) * 0.55;
            vec3 rim = (uSkyColor * 0.35 + alertTint) * fresnel;

            vec3 finalCol = ambient + diffuse + specular + rim;
            gl_FragColor = vec4(pow(max(finalCol, 0.0), vec3(1.0 / 2.2)), 1.0);
          }
        `,
      });

    this.armorMat = makeArmorShader([0.16, 0.19, 0.23], 0.38, 0.12);
    this.darkTrimMat = makeArmorShader([0.07, 0.08, 0.10], 0.58, 0.08);
    this.statusMat = new THREE.ShaderMaterial({
      uniforms: {
        uCollisionRisk: { value: 0.0 },
        uTime: { value: 0.0 },
      },
      vertexShader: `void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: /* glsl */ `
        uniform float uCollisionRisk;
        uniform float uTime;
        void main() {
          vec3 safe = vec3(0.12, 0.90, 0.95);
          vec3 warn = vec3(1.0, 0.65, 0.10);
          vec3 danger = vec3(1.0, 0.14, 0.12);
          float r = clamp(uCollisionRisk, 0.0, 1.0);
          vec3 c = r < 0.5 ? mix(safe, warn, r * 2.0) : mix(warn, danger, (r - 0.5) * 2.0);
          float pulse = r > 0.5 ? (0.7 + 0.3 * sin(uTime * 12.0)) : 1.0;
          gl_FragColor = vec4(c * pulse, 1.0);
        }
      `,
    });

    this.buildCockpitGeometry();
    this.scene.add(this.root);
  }

  private buildCockpitGeometry(): void {
    // Left & right armored A-pillars framing outer ~11% screen margins
    for (const side of [-1, 1]) {
      const pillar = new THREE.Mesh(new THREE.BoxGeometry(0.16, 1.75, 0.22), this.armorMat);
      pillar.position.set(side * 1.12, -0.02, -1.28);
      pillar.rotation.z = side * -0.14;
      pillar.rotation.y = side * -0.32;
      this.root.add(pillar);

      const innerTrim = new THREE.Mesh(new THREE.BoxGeometry(0.045, 1.68, 0.12), this.darkTrimMat);
      innerTrim.position.set(side * 1.02, -0.02, -1.22);
      innerTrim.rotation.z = side * -0.14;
      innerTrim.rotation.y = side * -0.25;
      this.root.add(innerTrim);

      const statusStrip = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.48, 0.02), this.statusMat);
      statusStrip.position.set(side * 0.99, -0.08, -1.16);
      statusStrip.rotation.z = side * -0.14;
      statusStrip.rotation.y = side * -0.25;
      this.root.add(statusStrip);

      // Shoulder strut connecting pillar to lower console
      const strut = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.14, 0.22), this.armorMat);
      strut.position.set(side * 0.72, -0.58, -1.22);
      strut.rotation.z = side * 0.28;
      strut.rotation.y = side * -0.18;
      this.root.add(strut);
    }

    // Upper canopy visor brow + central sensor housing
    const brow = new THREE.Mesh(new THREE.BoxGeometry(2.15, 0.14, 0.26), this.armorMat);
    brow.position.set(0, 0.71, -1.28);
    brow.rotation.x = 0.22;
    this.root.add(brow);

    const browCenterPod = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.09, 0.18), this.darkTrimMat);
    browCenterPod.position.set(0, 0.65, -1.20);
    browCenterPod.rotation.x = 0.25;
    this.root.add(browCenterPod);

    // Lower armored dashboard sill (leaves plenty of center FOV unobstructed)
    const lowerDash = new THREE.Mesh(new THREE.BoxGeometry(1.45, 0.19, 0.34), this.armorMat);
    lowerDash.position.set(0, -0.66, -1.18);
    lowerDash.rotation.x = -0.35;
    this.root.add(lowerDash);

    const consoleBezel = new THREE.Mesh(new THREE.BoxGeometry(0.66, 0.08, 0.16), this.darkTrimMat);
    consoleBezel.position.set(0, -0.57, -1.10);
    consoleBezel.rotation.x = -0.45;
    this.root.add(consoleBezel);

    const dashTelemetryBar = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.014, 0.02), this.statusMat);
    dashTelemetryBar.position.set(0, -0.545, -1.03);
    dashTelemetryBar.rotation.x = -0.45;
    this.root.add(dashTelemetryBar);
  }

  public setViewportSize(width: number, height: number): void {
    this.camera.aspect = width / Math.max(1, height);
    this.camera.updateProjectionMatrix();
  }

  public update(params: {
    dtSec: number;
    timeSec: number;
    motion: { forward: number; strafe: number; dyaw: number; dpitch: number };
    collisionRisk: number;
    lights: BackgroundLightSampler;
  }): void {
    const dt = Math.min(Math.max(params.dtSec, 0), 0.1);
    const moveMag = Math.min(1.0, Math.hypot(params.motion.forward, params.motion.strafe));
    this.bobPhase += dt * (2.2 + moveMag * 7.2);

    const targetPos = new THREE.Vector3(
      -params.motion.strafe * 0.022 + Math.sin(this.bobPhase * 0.5) * 0.004 * moveMag,
      Math.abs(Math.cos(this.bobPhase)) * -0.012 * moveMag - 0.002 * Math.sin(params.timeSec * 1.8),
      params.motion.forward * 0.015
    );
    const targetRot = new THREE.Vector3(
      THREE.MathUtils.clamp(-params.motion.dpitch * 0.035, -0.04, 0.04),
      THREE.MathUtils.clamp(-params.motion.dyaw * 0.045, -0.05, 0.05),
      -params.motion.strafe * 0.025
    );

    const alpha = 1.0 - Math.exp(-10.0 * dt);
    this.swayPos.lerp(targetPos, alpha);
    this.swayRot.lerp(targetRot, alpha);

    this.root.position.copy(this.swayPos);
    this.root.rotation.set(this.swayRot.x, this.swayRot.y, this.swayRot.z);

    for (const mat of [this.armorMat, this.darkTrimMat]) {
      mat.uniforms.uSkyColor.value.copy(params.lights.skyColor);
      mat.uniforms.uGroundColor.value.copy(params.lights.groundColor);
      mat.uniforms.uKeyColor.value.copy(params.lights.keyColor);
      mat.uniforms.uKeyDir.value.copy(params.lights.keyDir);
      mat.uniforms.uCollisionRisk.value = params.collisionRisk;
    }
    this.statusMat.uniforms.uCollisionRisk.value = params.collisionRisk;
    this.statusMat.uniforms.uTime.value = params.timeSec;
  }
}
