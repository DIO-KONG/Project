import * as THREE from 'three';
import type { MapUpdateMsg } from '../protocol.ts';

/**
 * Independent 3D Point-Cloud Radar & Visual Camera Frustum Viewport (`LingBot-Map 2.0`).
 *
 * Coordinate Conversion & Mathematical Derivation:
 * - Backend `map_update` reports points & `pose_map_c2w` in OpenCV world coordinates:
 *     +X = right, +Y = down, +Z = forward (optical axis).
 * - Three.js uses right-handed OpenGL world coordinates:
 *     +X = right, +Y = up, -Z = forward.
 * - Basis-change similarity matrix B = diag(1, -1, -1, 1) (where det(B_3) = +1, B^{-1} = B):
 *     p_gl = B_3 * p_cv = (x, -y, -z)
 *     T_gl = B * T_cv * B^{-1}
 *   Preserves handedness and maps OpenCV forward (+Z) to Three.js forward (-Z) and OpenCV up (-Y) to Three.js up (+Y).
 * - Radar overhead camera looks straight down along -Y with explicit non-singular `up = (0, 0, -1)`
 *   so Three.js forward (-Z) always points UP on the radar mini-map and right (+X) points RIGHT.
 * - Scissor pass saves and restores the renderer's clear color and alpha so collision alerts never
 *   contaminate main background/foreground clearing.
 */
export class RadarPass {
  public readonly scene = new THREE.Scene();
  public readonly camera = new THREE.PerspectiveCamera(50, 1, 0.1, 120);

  private readonly maxPoints = 4096;
  private readonly pointGeometry = new THREE.BufferGeometry();
  private readonly positions = new Float32Array(this.maxPoints * 3);
  private readonly colors = new Float32Array(this.maxPoints * 3);

  private readonly frustumLines: THREE.LineSegments;
  private readonly ringGroup = new THREE.Group();
  private readonly trailMax = 96;
  private readonly trailPositions = new Float32Array(this.trailMax * 3);
  private readonly trailGeometry = new THREE.BufferGeometry();
  private trailCount = 0;

  private readonly basis4 = new THREE.Matrix4().makeScale(1, -1, -1);
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly targetCamPos = new THREE.Vector3(0, 6.0, 0);
  private readonly playerPosGl = new THREE.Vector3(0, 0, 0);
  private currentDRef = 1.0;
  private currentCollisionRisk = 0.0;

  private readonly savedClearColor = new THREE.Color();

  constructor() {
    this.camera.up.set(0, 0, -1);
    this.camera.position.set(0, 6.0, 0);
    this.camera.lookAt(0, 0, 0);

    this.pointGeometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
    this.pointGeometry.setAttribute('color', new THREE.BufferAttribute(this.colors, 3));
    this.pointGeometry.setDrawRange(0, 0);

    const points = new THREE.Points(
      this.pointGeometry,
      new THREE.PointsMaterial({ size: 0.12, vertexColors: true, sizeAttenuation: true })
    );
    points.frustumCulled = false;
    this.scene.add(points);

    // Wireframe pyramid frustum pointing along Three.js -Z with apex at local origin (0, 0, 0)
    const apex = [0, 0, 0];
    const zFar = -0.75;
    const hw = 0.55;
    const hh = 0.31;
    const c0 = [-hw, hh, zFar];
    const c1 = [hw, hh, zFar];
    const c2 = [hw, -hh, zFar];
    const c3 = [-hw, -hh, zFar];
    const frustumVerts = new Float32Array([
      ...apex, ...c0, ...apex, ...c1, ...apex, ...c2, ...apex, ...c3,
      ...c0, ...c1, ...c1, ...c2, ...c2, ...c3, ...c3, ...c0,
    ]);
    const frustumGeo = new THREE.BufferGeometry();
    frustumGeo.setAttribute('position', new THREE.BufferAttribute(frustumVerts, 3));
    this.frustumLines = new THREE.LineSegments(
      frustumGeo,
      new THREE.LineBasicMaterial({ color: 0x22ffff })
    );
    this.frustumLines.matrixAutoUpdate = false;
    this.scene.add(this.frustumLines);

    // Player-centered scaled reference rings (1*d_ref inner danger radius, 2.5*d_ref outer span)
    const makeRing = (radius: number, color: number, opacity: number) => {
      const m = new THREE.Mesh(
        new THREE.RingGeometry(radius - 0.02, radius + 0.02, 48),
        new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, opacity })
      );
      m.rotation.x = -Math.PI / 2;
      return m;
    };
    this.ringGroup.add(makeRing(1.0, 0x38bdf8, 0.35));
    this.ringGroup.add(makeRing(2.5, 0x22c55e, 0.28));
    this.scene.add(this.ringGroup);

    // Player breadcrumb path in OpenGL space
    this.trailGeometry.setAttribute('position', new THREE.BufferAttribute(this.trailPositions, 3));
    this.trailGeometry.setDrawRange(0, 0);
    const trail = new THREE.Line(
      this.trailGeometry,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.7 })
    );
    trail.frustumCulled = false;
    this.scene.add(trail);
  }

  public clear(): void {
    this.pointGeometry.setDrawRange(0, 0);
    this.trailCount = 0;
    this.trailGeometry.setDrawRange(0, 0);
    this.playerPosGl.set(0, 0, 0);
    this.currentDRef = 1.0;
    this.currentCollisionRisk = 0.0;
    this.frustumLines.matrix.identity();
    this.ringGroup.position.set(0, 0, 0);
    this.ringGroup.scale.setScalar(1.0);
    this.camera.position.set(0, 6.0, 0);
    this.camera.lookAt(0, 0, 0);
  }

  public ingestMapUpdate(msg: MapUpdateMsg): void {
    this.currentCollisionRisk = THREE.MathUtils.clamp(Number(msg.collision_risk ?? 0), 0, 1);
    const dRef = Number(msg.d_ref ?? 1.0);
    if (Number.isFinite(dRef) && dRef > 0.05) {
      this.currentDRef = dRef;
    }

    const pts = msg.points_xyz;
    const rgb = msg.points_rgb;
    if (Array.isArray(pts) && Array.isArray(rgb)) {
      const n = Math.min(pts.length, rgb.length, this.maxPoints);
      for (let i = 0; i < n; i++) {
        const p = pts[i];
        const c = rgb[i];
        // Basis transform B = diag(1, -1, -1): OpenCV (x, y, z) -> Three.js (x, -y, -z)
        this.positions[i * 3] = p[0];
        this.positions[i * 3 + 1] = -p[1];
        this.positions[i * 3 + 2] = -p[2];
        this.colors[i * 3] = (c[0] ?? 200) / 255;
        this.colors[i * 3 + 1] = (c[1] ?? 200) / 255;
        this.colors[i * 3 + 2] = (c[2] ?? 200) / 255;
      }
      this.pointGeometry.setDrawRange(0, n);
      (this.pointGeometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      (this.pointGeometry.getAttribute('color') as THREE.BufferAttribute).needsUpdate = true;
    }

    const pose = msg.pose_map_c2w;
    if (Array.isArray(pose) && pose.length >= 4) {
      // Column-major arguments to Matrix4.set() are row-major; transform T_gl = B * T_cv * B^{-1}
      this.tmpMat4.set(
        pose[0][0], pose[0][1], pose[0][2], pose[0][3],
        pose[1][0], pose[1][1], pose[1][2], pose[1][3],
        pose[2][0], pose[2][1], pose[2][2], pose[2][3],
        0, 0, 0, 1
      );
      this.frustumLines.matrix.multiplyMatrices(this.basis4, this.tmpMat4).multiply(this.basis4);
      this.frustumLines.matrixWorldNeedsUpdate = true;

      this.playerPosGl.set(pose[0][3], -pose[1][3], -pose[2][3]);
      this.ringGroup.position.copy(this.playerPosGl);
      this.ringGroup.scale.setScalar(this.currentDRef);

      if (this.trailCount >= this.trailMax) {
        this.trailPositions.copyWithin(0, 3);
        this.trailCount = this.trailMax - 1;
      }
      this.trailPositions[this.trailCount * 3] = this.playerPosGl.x;
      this.trailPositions[this.trailCount * 3 + 1] = this.playerPosGl.y;
      this.trailPositions[this.trailCount * 3 + 2] = this.playerPosGl.z;
      this.trailCount += 1;
      this.trailGeometry.setDrawRange(0, this.trailCount);
      (this.trailGeometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    }
  }

  public render(renderer: THREE.WebGLRenderer, viewWidth: number, viewHeight: number, dtSec: number): void {
    const camHeight = Math.max(5.5, 6.4 * this.currentDRef);
    this.targetCamPos.set(this.playerPosGl.x, this.playerPosGl.y + camHeight, this.playerPosGl.z);
    const alpha = 1.0 - Math.exp(-8.0 * Math.min(Math.max(dtSec, 0), 0.1));
    this.camera.position.lerp(this.targetCamPos, alpha);
    this.camera.lookAt(this.playerPosGl);

    const radarSize = Math.round(Math.min(220, Math.max(150, Math.min(viewWidth, viewHeight) * 0.28)));
    const padX = 16;
    const padY = 16;

    renderer.getClearColor(this.savedClearColor);
    const savedAlpha = renderer.getClearAlpha();

    renderer.setScissorTest(true);
    renderer.setViewport(padX, padY, radarSize, radarSize);
    renderer.setScissor(padX, padY, radarSize, radarSize);
    renderer.setClearColor(this.currentCollisionRisk > 0.55 ? 0x3b0712 : 0x060b14, 0.92);
    renderer.clear();
    renderer.render(this.scene, this.camera);

    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, viewWidth, viewHeight);
    renderer.setClearColor(this.savedClearColor, savedAlpha);
  }
}
