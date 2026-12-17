import * as THREE from 'three';

/**
 * Fullscreen Neural Background Pass:
 *   1. Exact Fragment-Shader 2D Rotational Homography Latency Hiding
 *   2. Viewport Cover Aspect Preservation (Zero Stretch)
 *   3. 5-Tap AMD FidelityFX Contrast-Adaptive Sharpening (CAS)
 *
 * Mathematical Derivation:
 * - Source video texture has OpenCV pixel coordinates (u in [0,1] left->right, v in [0,1] top->bottom).
 *   With `streamTexture.flipY = false`, ImageBitmap row 0 (top) uploads to texture coord t = 0,
 *   so Three.js plane `vUv` maps to OpenCV image UV via `cvUv = vec2(vUv.x, 1.0 - vUv.y)`.
 * - Let K be the normalized pinhole intrinsics with `hFOV = 90 deg` (`fx_tex = 0.5`, `fy_tex = fx_tex * aspect_tex`).
 *   A screen pixel corresponds to a local camera ray:
 *     d_local = [ (cvUv.x - 0.5) / fx_view, (cvUv.y - 0.5) / fy_view, 1 ]^T.
 * - Given residual rotation DeltaR = R_ack^T * R_local between the acknowledged video frame pose
 *   and the current local player head orientation:
 *     d_ack = DeltaR * d_local,
 *     u_src = fx_tex * (d_ack.x / d_ack.z) + 0.5,
 *     v_src = fy_tex * (d_ack.y / d_ack.z) + 0.5.
 * - Computing this warp per-fragment eliminates the diagonal interpolation fold caused by
 *   applying perspective homography only at the 4 vertices of a 2-triangle quad.
 */
export class BackgroundPass {
  public readonly scene = new THREE.Scene();
  public readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  public readonly texture = new THREE.Texture();
  public readonly material: THREE.ShaderMaterial;

  private texWidth = 832;
  private texHeight = 464;
  public casStrength = 0.65;

  constructor(viewWidth: number, viewHeight: number) {
    this.texture.flipY = false;
    this.texture.wrapS = THREE.ClampToEdgeWrapping;
    this.texture.wrapT = THREE.ClampToEdgeWrapping;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;

    this.material = new THREE.ShaderMaterial({
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uTexture: { value: this.texture },
        uDeltaR: { value: new THREE.Matrix3() },
        uTexelSize: { value: new THREE.Vector2(1 / this.texWidth, 1 / this.texHeight) },
        uTexAspect: { value: this.texWidth / this.texHeight },
        uViewAspect: { value: Math.max(0.2, viewWidth / Math.max(1, viewHeight)) },
        uCasStrength: { value: this.casStrength },
        uHasFrame: { value: 0.0 },
        uCollisionRisk: { value: 0.0 },
        uTime: { value: 0.0 },
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = vec4(position.xy, 0.0, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uTexture;
        uniform mat3 uDeltaR;
        uniform vec2 uTexelSize;
        uniform float uTexAspect;
        uniform float uViewAspect;
        uniform float uCasStrength;
        uniform float uHasFrame;
        uniform float uCollisionRisk;
        uniform float uTime;
        varying vec2 vUv;

        vec3 sampleCas(sampler2D tex, vec2 uv, vec2 ts, float strength) {
          vec3 c = texture2D(tex, uv).rgb;
          if (strength <= 0.01) return c;
          vec3 n = texture2D(tex, uv + vec2(0.0, -ts.y)).rgb;
          vec3 s = texture2D(tex, uv + vec2(0.0, ts.y)).rgb;
          vec3 w = texture2D(tex, uv + vec2(-ts.x, 0.0)).rgb;
          vec3 e = texture2D(tex, uv + vec2(ts.x, 0.0)).rgb;

          vec3 mn = min(min(min(n, s), min(w, e)), c);
          vec3 mx = max(max(max(n, s), max(w, e)), c);
          vec3 rcpM = 1.0 / max(mx, vec3(1e-4));
          vec3 amp = clamp(min(mn, 1.0 - mx) * rcpM, 0.0, 1.0);
          amp = sqrt(amp);

          float peak = -1.0 / mix(8.0, 5.0, clamp(strength, 0.0, 1.0));
          vec3 weight = amp * peak;
          vec3 outCol = (c + weight * (n + s + w + e)) / max(1.0 + 4.0 * weight, vec3(1e-4));
          return clamp(outCol, 0.0, 1.0);
        }

        void main() {
          if (uHasFrame < 0.5) {
            // Clean dark standby grid backdrop prior to first decoded frame
            vec2 grid = abs(fract(vUv * vec2(16.0, 9.0) - 0.5) - 0.5) / max(fwidth(vUv * vec2(16.0, 9.0)), vec2(1e-4));
            float line = 1.0 - min(min(grid.x, grid.y), 1.0);
            vec3 bg = mix(vec3(0.03, 0.045, 0.07), vec3(0.06, 0.14, 0.22), line * 0.35);
            gl_FragColor = vec4(bg, 1.0);
            return;
          }

          // OpenCV pixel UV: (0,0) top-left -> (1,1) bottom-right
          vec2 cvUv = vec2(vUv.x, 1.0 - vUv.y);

          // Exact hFOV=90deg normalized intrinsics + cover aspect fit
          float fxTex = 0.5;
          float fyTex = 0.5 * uTexAspect;
          float coverScale = max(uViewAspect / uTexAspect, 1.0);
          float fyView = fyTex * coverScale;
          float fxView = fyView / uViewAspect;

          vec3 rayLocal = vec3((cvUv.x - 0.5) / fxView, (cvUv.y - 0.5) / fyView, 1.0);
          vec3 rayAck = uDeltaR * rayLocal;

          float invZ = 1.0 / max(rayAck.z, 0.05);
          vec2 srcUv = vec2(fxTex * rayAck.x * invZ + 0.5, fyTex * rayAck.y * invZ + 0.5);

          // Soft dark vignette fade outside valid texture bounds during extreme rotational warp
          vec2 edge = min(srcUv, 1.0 - srcUv);
          float validMask = smoothstep(-0.005, 0.02, min(edge.x, edge.y));
          vec2 clampedUv = clamp(srcUv, uTexelSize * 0.5, 1.0 - uTexelSize * 0.5);

          vec3 col = sampleCas(uTexture, clampedUv, uTexelSize, uCasStrength);
          col *= mix(0.15, 1.0, validMask);

          // Subtle edge-safe post FX: peripheral radial vignette + collision pulse
          vec2 delta = vUv - vec2(0.5);
          float dist = length(delta);
          float vig = smoothstep(0.32, 0.85, dist);
          float pulse = 0.85 + 0.15 * sin(uTime * 10.0);
          vec3 alertTint = vec3(0.75, 0.06, 0.04) * pulse;
          col = mix(col, alertTint, vig * clamp(uCollisionRisk, 0.0, 1.0) * 0.55);

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.material);
    this.scene.add(quad);
  }

  public setVideoResolution(width: number, height: number): void {
    if (width <= 0 || height <= 0) return;
    this.texWidth = width;
    this.texHeight = height;
    this.material.uniforms.uTexelSize.value.set(1 / width, 1 / height);
    this.material.uniforms.uTexAspect.value = width / height;
  }

  public setViewportSize(width: number, height: number): void {
    this.material.uniforms.uViewAspect.value = Math.max(0.2, width / Math.max(1, height));
  }

  public update(params: {
    deltaR: THREE.Matrix3;
    hasFrame: boolean;
    collisionRisk: number;
    timeSec: number;
  }): void {
    this.material.uniforms.uDeltaR.value.copy(params.deltaR);
    this.material.uniforms.uHasFrame.value = params.hasFrame ? 1.0 : 0.0;
    this.material.uniforms.uCollisionRisk.value = params.collisionRisk;
    this.material.uniforms.uCasStrength.value = this.casStrength;
    this.material.uniforms.uTime.value = params.timeSec;
  }
}
