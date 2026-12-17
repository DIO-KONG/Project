import * as THREE from 'three';

/**
 * Lightweight 16x9 Background Frame Light & White-Balance Sampler.
 *
 * Bridges the 2D neural video frame into the 3D foreground cockpit shader:
 * - Downsamples every Nth decoded `ImageBitmap` to 16x9 (144 pixels) on CPU (< 0.2 ms),
 * - Extracts upper-hemisphere sky tint, lower-hemisphere ground bounce tint, and
 *   intensity-weighted dominant key-light direction in Three.js camera space (+X right, +Y up, -Z forward),
 * - Smooths colors & direction via EMA to avoid frame-to-frame flicker.
 */
export class BackgroundLightSampler {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly w = 16;
  private readonly h = 9;
  private frameCounter = 0;

  public readonly skyColor = new THREE.Color(0.52, 0.65, 0.85);
  public readonly groundColor = new THREE.Color(0.24, 0.22, 0.28);
  public readonly keyColor = new THREE.Color(0.95, 0.92, 0.88);
  public readonly keyDir = new THREE.Vector3(0.35, 0.72, 0.60).normalize();

  private readonly targetSky = new THREE.Color();
  private readonly targetGround = new THREE.Color();
  private readonly targetKey = new THREE.Color();
  private readonly targetDir = new THREE.Vector3();

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.w;
    this.canvas.height = this.h;
    const context = this.canvas.getContext('2d', { willReadFrequently: true });
    if (!context) {
      throw new Error('2D canvas context unavailable for BackgroundLightSampler');
    }
    this.ctx = context;
  }

  public sampleIfDue(bitmap: ImageBitmap | null, stride = 4): void {
    if (!bitmap) return;
    this.frameCounter += 1;
    if (this.frameCounter % stride !== 1) return;

    this.ctx.drawImage(bitmap, 0, 0, this.w, this.h);
    const data = this.ctx.getImageData(0, 0, this.w, this.h).data;

    let skyR = 0;
    let skyG = 0;
    let skyB = 0;
    let skyCount = 0;
    let gndR = 0;
    let gndG = 0;
    let gndB = 0;
    let gndCount = 0;

    let bestLum = -1;
    let bestR = 1;
    let bestG = 1;
    let bestB = 1;
    let bestX = 0.5;
    let bestY = 0.25;

    for (let y = 0; y < this.h; y++) {
      for (let x = 0; x < this.w; x++) {
        const idx = (y * this.w + x) * 4;
        const r = data[idx] / 255;
        const g = data[idx + 1] / 255;
        const b = data[idx + 2] / 255;
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;

        if (y < 4) {
          skyR += r;
          skyG += g;
          skyB += b;
          skyCount += 1;
        } else {
          gndR += r;
          gndG += g;
          gndB += b;
          gndCount += 1;
        }

        if (lum > bestLum) {
          bestLum = lum;
          bestR = r;
          bestG = g;
          bestB = b;
          bestX = (x + 0.5) / this.w;
          bestY = (y + 0.5) / this.h;
        }
      }
    }

    if (skyCount > 0) {
      this.targetSky.setRGB(skyR / skyCount, skyG / skyCount, skyB / skyCount);
    }
    if (gndCount > 0) {
      this.targetGround.setRGB(gndR / gndCount, gndG / gndCount, gndB / gndCount);
    }
    // Keep key color luminous while preserving scene white balance
    const boost = Math.max(bestR, bestG, bestB, 0.25);
    this.targetKey.setRGB(bestR / boost, bestG / boost, bestB / boost);
    // Direction entering the cockpit canopy (+Z component illuminates pilot-facing armor/console surfaces)
    this.targetDir.set((bestX - 0.5) * 1.4, (0.5 - bestY) * 1.1 + 0.55, 0.55).normalize();

    const alpha = 0.16;
    this.skyColor.lerp(this.targetSky, alpha);
    this.groundColor.lerp(this.targetGround, alpha);
    this.keyColor.lerp(this.targetKey, alpha);
    this.keyDir.lerp(this.targetDir, alpha).normalize();
  }
}
