import * as THREE from 'three';
import type { BackgroundLightSampler } from './light_sampler.ts';

/**
 * Camera-Space 3D Mech Cockpit Foreground Pass (`vFOV = 58.7 deg`).
 *
 * - Control stick & attitude indicator react immediately to player input;
 *   cockpit chassis follows with slower hydraulic damping to mask 1.0-1.5s world-model latency.
 * - Center-console square/circular radar screen samples RadarPass WebGLRenderTarget texture.
 * - Three.js camera space: +X right, +Y up, -Z forward.
 *   Pitching stick forward (-Z) => negative rotation.x; tilting right (+X) => negative rotation.z.
 */
export class CockpitForegroundPass {
  public readonly scene = new THREE.Scene();
  public readonly camera: THREE.PerspectiveCamera;
  public readonly root = new THREE.Group();
  public visible = true;

  private readonly armorMat: THREE.ShaderMaterial;
  private readonly darkTrimMat: THREE.ShaderMaterial;
  private readonly statusMat: THREE.ShaderMaterial;
  private readonly radarScreenMat: THREE.ShaderMaterial;

  private readonly controlStickPivot = new THREE.Group();
  private readonly attitudeNeedle = new THREE.Group();

  private swayPos = new THREE.Vector3();
  private swayRot = new THREE.Vector3();
  private stickTilt = new THREE.Vector2();
  private attitudeYaw = 0;
  private attitudePitch = 0;
  private bobPhase = 0;

  constructor(viewWidth: number, viewHeight: number) {
    this.camera = new THREE.PerspectiveCamera(58.7, viewWidth / Math.max(1, viewHeight), 0.05, 20.0);

    const makeArmorShader = (baseRgb: [number, number, number], roughness: number, f0: number) =>
      new THREE.ShaderMaterial({
        uniforms: {
          uBaseColor: { value: new THREE.Color(...baseRgb) },
          uSkyColor: { value: new THREE.Color(0.52, 0.65, 0.85) },
          uGroundColor: { value: new THREE.Color(0.24, 0.22, 0.28) },
          uKeyColor: { value: new THREE.Color(0.95, 0.92, 0.88) },
          uKeyDir: { value: new THREE.Vector3(0.35, 0.72, 0.55).normalize() },
          uFillColor: { value: new THREE.Color(0.16, 0.22, 0.32) },
          uFillIntensity: { value: 0.28 },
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
          uniform vec3 uFillColor;
          uniform float uFillIntensity;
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

            float hemiT = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
            vec3 ambient = mix(uGroundColor, uSkyColor, hemiT) * uBaseColor * 0.65;
            vec3 fill = uFillColor * uBaseColor * uFillIntensity;

            float ndotl = max(dot(N, L), 0.0);
            vec3 diffuse = uBaseColor * uKeyColor * ndotl * 0.72;

            float shininess = mix(96.0, 16.0, clamp(uRoughness, 0.0, 1.0));
            float specPow = pow(max(dot(N, H), 0.0), shininess);
            vec3 specular = uKeyColor * specPow * mix(0.45, 0.12, uRoughness);

            float fresnel = uFresnelF0 + (1.0 - uFresnelF0) * pow(1.0 - max(dot(N, V), 0.0), 4.0);
            vec3 alertTint = vec3(1.0, 0.18, 0.08) * clamp(uCollisionRisk, 0.0, 1.0) * 0.55;
            vec3 rim = (uSkyColor * 0.35 + alertTint) * fresnel;

            vec3 finalCol = ambient + fill + diffuse + specular + rim;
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

    this.radarScreenMat = new THREE.ShaderMaterial({
      uniforms: {
        uRadarTex: { value: null as THREE.Texture | null },
        uHasRadar: { value: 0.0 },
        uCollisionRisk: { value: 0.0 },
        uTime: { value: 0.0 },
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uRadarTex;
        uniform float uHasRadar;
        uniform float uCollisionRisk;
        uniform float uTime;
        varying vec2 vUv;

        void main() {
          vec2 centered = vUv - vec2(0.5);
          float r = length(centered) * 2.0;
          if (r > 0.98) discard;

          // Forward-up fan wedge (top of screen)
          float ang = atan(centered.x, centered.y);
          float wedge = smoothstep(1.15, 0.85, abs(ang));

          vec3 base = vec3(0.02, 0.06, 0.09);
          vec3 col = base;

          if (uHasRadar > 0.5) {
            vec3 tex = texture2D(uRadarTex, vUv).rgb;
            col = mix(base, tex, 0.85 + 0.15 * wedge);
          } else {
            float grid = step(0.94, fract(vUv.x * 16.0)) + step(0.94, fract(vUv.y * 16.0));
            col += vec3(0.02, 0.18, 0.16) * clamp(grid, 0.0, 1.0);
          }

          float sweep = 0.5 + 0.5 * sin(ang * 2.0 - uTime * 2.4);
          col += vec3(0.05, 0.35, 0.28) * sweep * wedge * 0.22;

          float danger = clamp(uCollisionRisk, 0.0, 1.0);
          float rim = smoothstep(0.82, 0.98, r);
          col = mix(col, vec3(1.0, 0.18, 0.10), rim * (0.35 + 0.65 * danger));

          col += vec3(0.10, 0.75, 0.80) * smoothstep(0.92, 0.96, r) * (1.0 - smoothstep(0.96, 0.99, r));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    this.buildCockpitGeometry();
    this.buildControlStick();
    this.buildAttitudeIndicator();
    this.buildConsoleRadarScreen();
    this.scene.add(this.root);
  }

  private buildCockpitGeometry(): void {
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

      const strut = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.14, 0.22), this.armorMat);
      strut.position.set(side * 0.72, -0.58, -1.22);
      strut.rotation.z = side * 0.28;
      strut.rotation.y = side * -0.18;
      this.root.add(strut);
    }

    const brow = new THREE.Mesh(new THREE.BoxGeometry(2.15, 0.14, 0.26), this.armorMat);
    brow.position.set(0, 0.71, -1.28);
    brow.rotation.x = 0.22;
    this.root.add(brow);

    const browCenterPod = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.09, 0.18), this.darkTrimMat);
    browCenterPod.position.set(0, 0.65, -1.20);
    browCenterPod.rotation.x = 0.25;
    this.root.add(browCenterPod);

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

    const radarBezel = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.28, 0.025), this.darkTrimMat);
    radarBezel.position.set(0, -0.42, -1.015);
    radarBezel.rotation.x = -0.28;
    this.root.add(radarBezel);
  }

  private buildControlStick(): void {
    const pedestal = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.06, 0.06, 16), this.darkTrimMat);
    pedestal.position.set(0.34, -0.46, -0.95);
    pedestal.rotation.x = -0.35;
    this.root.add(pedestal);

    this.controlStickPivot.position.set(0.34, -0.44, -0.95);

    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.022, 0.20, 12), this.armorMat);
    shaft.position.y = 0.10;
    this.controlStickPivot.add(shaft);

    const grip = new THREE.Mesh(new THREE.BoxGeometry(0.065, 0.075, 0.065), this.statusMat);
    grip.position.y = 0.225;
    this.controlStickPivot.add(grip);

    const tip = new THREE.Mesh(new THREE.SphereGeometry(0.028, 12, 12), this.statusMat);
    tip.position.y = 0.275;
    this.controlStickPivot.add(tip);

    this.root.add(this.controlStickPivot);
  }

  private buildAttitudeIndicator(): void {
    const basePos = new THREE.Vector3(-0.29, -0.44, -1.00);

    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(0.075, 0.008, 12, 36),
      new THREE.MeshBasicMaterial({ color: 0x22d3ee })
    );
    ring.position.copy(basePos);
    ring.rotation.x = -0.25;
    this.root.add(ring);

    const crossBar = new THREE.Mesh(
      new THREE.BoxGeometry(0.11, 0.006, 0.008),
      new THREE.MeshBasicMaterial({ color: 0x1e5f73 })
    );
    crossBar.position.copy(basePos);
    crossBar.rotation.x = -0.25;
    this.root.add(crossBar);

    const needle = new THREE.Mesh(
      new THREE.BoxGeometry(0.012, 0.06, 0.01),
      new THREE.MeshBasicMaterial({ color: 0xffaa22 })
    );
    needle.position.set(0, 0.025, 0.008);
    this.attitudeNeedle.position.copy(basePos);
    this.attitudeNeedle.rotation.x = -0.25;
    this.attitudeNeedle.add(needle);
    this.root.add(this.attitudeNeedle);
  }

  private buildConsoleRadarScreen(): void {
    const screen = new THREE.Mesh(new THREE.PlaneGeometry(0.24, 0.24), this.radarScreenMat);
    screen.position.set(0, -0.42, -0.995);
    screen.rotation.x = -0.28;
    this.root.add(screen);
  }

  public setRadarTexture(texture: THREE.Texture | null): void {
    this.radarScreenMat.uniforms.uRadarTex.value = texture;
    this.radarScreenMat.uniforms.uHasRadar.value = texture ? 1.0 : 0.0;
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

    // Heavy chassis: slow damping (lags behind instant control stick)
    const chassisTargetPos = new THREE.Vector3(
      -params.motion.strafe * 0.018 + Math.sin(this.bobPhase * 0.5) * 0.003 * moveMag,
      Math.abs(Math.cos(this.bobPhase)) * -0.010 * moveMag - 0.002 * Math.sin(params.timeSec * 1.8),
      params.motion.forward * 0.010
    );
    const chassisTargetRot = new THREE.Vector3(
      THREE.MathUtils.clamp(-params.motion.dpitch * 0.028, -0.03, 0.03),
      THREE.MathUtils.clamp(-params.motion.dyaw * 0.036, -0.04, 0.04),
      -params.motion.strafe * 0.020
    );

    const chassisAlpha = 1.0 - Math.exp(-4.2 * dt);
    this.swayPos.lerp(chassisTargetPos, chassisAlpha);
    this.swayRot.lerp(chassisTargetRot, chassisAlpha);

    this.root.position.copy(this.swayPos);
    this.root.rotation.set(this.swayRot.x, this.swayRot.y, this.swayRot.z);

    // Control stick: instant high-response feedback (direction fixed)
    // strafe>0 (D/右) => stickTilt.x>0 => rotation.z<0 => 向右倾
    // forward>0 (W/前) => stickTilt.y>0 => rotation.x<0 => 向前(-Z)倾
    const stickTargetX = THREE.MathUtils.clamp(
      params.motion.strafe * 0.35 + params.motion.dyaw * 0.30,
      -0.42,
      0.42
    );
    const stickTargetY = THREE.MathUtils.clamp(
      params.motion.forward * 0.35 - params.motion.dpitch * 0.20,
      -0.32,
      0.32
    );
    const stickAlpha = 1.0 - Math.exp(-22.0 * dt);
    this.stickTilt.x = THREE.MathUtils.lerp(this.stickTilt.x, stickTargetX, stickAlpha);
    this.stickTilt.y = THREE.MathUtils.lerp(this.stickTilt.y, stickTargetY, stickAlpha);
    this.controlStickPivot.rotation.z = -this.stickTilt.x;
    this.controlStickPivot.rotation.x = -this.stickTilt.y;

    // Attitude needle: same direction as input
    const attTargetYaw = THREE.MathUtils.clamp(
      params.motion.dyaw * 0.55 + params.motion.strafe * 0.20,
      -0.55,
      0.55
    );
    const attTargetPitch = THREE.MathUtils.clamp(
      params.motion.forward * 0.35 - params.motion.dpitch * 0.35,
      -0.45,
      0.45
    );
    const attAlpha = 1.0 - Math.exp(-18.0 * dt);
    this.attitudeYaw = THREE.MathUtils.lerp(this.attitudeYaw, attTargetYaw, attAlpha);
    this.attitudePitch = THREE.MathUtils.lerp(this.attitudePitch, attTargetPitch, attAlpha);
    this.attitudeNeedle.rotation.z = -this.attitudeYaw;
    this.attitudeNeedle.rotation.x = -0.25 - this.attitudePitch;

    for (const mat of [this.armorMat, this.darkTrimMat]) {
      mat.uniforms.uSkyColor.value.copy(params.lights.skyColor);
      mat.uniforms.uGroundColor.value.copy(params.lights.groundColor);
      mat.uniforms.uKeyColor.value.copy(params.lights.keyColor);
      mat.uniforms.uKeyDir.value.copy(params.lights.keyDir);
      mat.uniforms.uCollisionRisk.value = params.collisionRisk;
    }

    this.statusMat.uniforms.uCollisionRisk.value = params.collisionRisk;
    this.statusMat.uniforms.uTime.value = params.timeSec;

    this.radarScreenMat.uniforms.uCollisionRisk.value = params.collisionRisk;
    this.radarScreenMat.uniforms.uTime.value = params.timeSec;
  }
}