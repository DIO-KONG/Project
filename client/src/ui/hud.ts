import type { ControlMode, HealthPayload, MapUpdateMsg } from '../protocol.ts';

export interface HudActions {
  onConnectUrl: (url: string) => void;
  onToggleMode: () => void;
  onToggleCas: () => void;
  onToggleCockpit: () => void;
  onReset: () => void;
}

export class HUDController {
  private readonly elStatus: HTMLElement;
  private readonly elHealth: HTMLElement;
  private readonly elRenderFps: HTMLElement;
  private readonly elNeuralFps: HTMLElement;
  private readonly elChunkMs: HTMLElement;
  private readonly elBuffer: HTMLElement;
  private readonly elAck: HTMLElement;
  private readonly elKeys: HTMLElement;
  private readonly elReconPts: HTMLElement;
  private readonly elReconDist: HTMLElement;
  private readonly elRiskFill: HTMLElement;
  private readonly elRiskVal: HTMLElement;
  private readonly elExplored: HTMLElement;
  private readonly elBanner: HTMLElement;
  private readonly elLockHint: HTMLElement;
  private readonly elRadarLabel: HTMLElement;
  private readonly elModeBtn: HTMLButtonElement;
  private readonly elCasBtn: HTMLButtonElement;
  private readonly elCockpitBtn: HTMLButtonElement;
  private readonly elWsInput: HTMLInputElement;

  private lastDomUpdateMs = 0;
  private hasErrorBanner = false;

  constructor(initialWsUrl: string, actions: HudActions) {
    this.elStatus = document.getElementById('hud-status')!;
    this.elHealth = document.getElementById('hud-health')!;
    this.elRenderFps = document.getElementById('hud-render-fps')!;
    this.elNeuralFps = document.getElementById('hud-neural-fps')!;
    this.elChunkMs = document.getElementById('hud-chunk-ms')!;
    this.elBuffer = document.getElementById('hud-buffer')!;
    this.elAck = document.getElementById('hud-ack')!;
    this.elKeys = document.getElementById('hud-keys')!;
    this.elReconPts = document.getElementById('hud-recon-pts')!;
    this.elReconDist = document.getElementById('hud-recon-dist')!;
    this.elRiskFill = document.getElementById('hud-risk-fill')!;
    this.elRiskVal = document.getElementById('hud-risk-val')!;
    this.elExplored = document.getElementById('hud-explored')!;
    this.elBanner = document.getElementById('hud-banner')!;
    this.elLockHint = document.getElementById('hud-lock-hint')!;
    this.elRadarLabel = document.getElementById('radar-label')!;

    this.elModeBtn = document.getElementById('btn-mode') as HTMLButtonElement;
    this.elCasBtn = document.getElementById('btn-cas') as HTMLButtonElement;
    this.elCockpitBtn = document.getElementById('btn-cockpit') as HTMLButtonElement;
    this.elWsInput = document.getElementById('ws-url-input') as HTMLInputElement;

    this.elWsInput.value = initialWsUrl;
    document.getElementById('btn-connect')?.addEventListener('click', () => {
      actions.onConnectUrl(this.elWsInput.value);
    });
    document.getElementById('btn-reset')?.addEventListener('click', () => actions.onReset());
    this.elModeBtn.addEventListener('click', () => actions.onToggleMode());
    this.elCasBtn.addEventListener('click', () => actions.onToggleCas());
    this.elCockpitBtn.addEventListener('click', () => actions.onToggleCockpit());
  }

  public setStatus(status: string, detail = ''): void {
    this.elStatus.textContent = detail ? `${status} — ${detail}` : status;
    this.elStatus.dataset.state = status;
  }

  public setHealth(health: HealthPayload | null, error?: string): void {
    if (!health) {
      this.elHealth.textContent = `OFFLINE (${error || 'unreachable'})`;
      this.elHealth.style.color = '#f87171';
      return;
    }
    const vram = health.vram_used_gb !== undefined ? ` | VRAM ${health.vram_used_gb.toFixed(1)}G` : '';
    this.elHealth.textContent = `${health.engine} | recon=${health.recon_backend} | warm=${String(health.warm)}${vram}`;
    this.elHealth.style.color = health.warm ? '#4ade80' : '#fbbf24';
  }

  public showError(code: string, message: string): void {
    this.hasErrorBanner = true;
    this.elBanner.textContent = `SERVER ERROR [${code}]: ${message}`;
    this.elBanner.className = 'banner error';
    this.elBanner.style.display = 'block';
  }

  public clearError(): void {
    this.hasErrorBanner = false;
    this.elBanner.style.display = 'none';
  }

  public setPointerLocked(locked: boolean): void {
    this.elLockHint.style.opacity = locked ? '0.0' : '1.0';
  }

  public syncToggles(mode: ControlMode, casOn: boolean, cockpitOn: boolean): void {
    this.elModeBtn.textContent = `Ctrl [M]: ${mode === 'se3_pose' ? 'SE(3)' : 'KEYS'}`;
    this.elCasBtn.textContent = `CAS [C]: ${casOn ? 'ON' : 'OFF'}`;
    this.elCockpitBtn.textContent = `Cockpit [F]: ${cockpitOn ? 'ON' : 'OFF'}`;
  }

  public updateMapTelemetry(msg: MapUpdateMsg): void {
    const risk = Math.max(0, Math.min(1, Number(msg.collision_risk ?? 0)));
    const pct = Math.round(risk * 100);
    this.elReconPts.textContent = `${msg.consensus_points} pts (d_ref=${Number(msg.d_ref ?? 1).toFixed(2)})`;
    this.elReconDist.textContent = `${Number(msg.nearest_obstacle_dist ?? 8).toFixed(2)}`;
    this.elRiskFill.style.width = `${pct}%`;
    this.elRiskFill.style.backgroundColor = risk > 0.6 ? '#ef4444' : risk > 0.3 ? '#f59e0b' : '#22d3ee';
    this.elRiskVal.textContent = risk.toFixed(2);
    this.elExplored.textContent = `${(Number(msg.explored_ratio ?? 0) * 100).toFixed(1)}%`;
    this.elRadarLabel.textContent = `3D RADAR · ${msg.consensus_points} pts · risk ${risk.toFixed(2)}`;
  }

  public updateTick(params: {
    nowMs: number;
    renderFps: number;
    neuralFps: number;
    chunkGenMs: number;
    bufferDepth: number;
    bufferCap: number;
    ackEventId: number;
    ackRttMs: number;
    calibratingRemainSec: number;
    activeKeys: Set<string>;
  }): void {
    if (!this.hasErrorBanner) {
      if (params.calibratingRemainSec > 0) {
        this.elBanner.textContent = `CALIBRATING 3D RADAR (${params.calibratingRemainSec.toFixed(1)}s) — HOLD`;
        this.elBanner.className = 'banner calib';
        this.elBanner.style.display = 'block';
      } else if (this.elBanner.classList.contains('calib')) {
        this.elBanner.style.display = 'none';
      }
    }

    if (params.nowMs - this.lastDomUpdateMs < 55) return;
    this.lastDomUpdateMs = params.nowMs;

    this.elRenderFps.textContent = String(params.renderFps);
    this.elNeuralFps.textContent = String(params.neuralFps);
    this.elChunkMs.textContent = `${params.chunkGenMs.toFixed(0)} ms`;
    this.elBuffer.textContent = `${params.bufferDepth} / ${params.bufferCap}`;
    this.elAck.textContent = `#${params.ackEventId} (${params.ackRttMs.toFixed(0)} ms)`;
    this.elKeys.textContent =
      params.activeKeys.size > 0 ? `[ ${Array.from(params.activeKeys).join(' + ')} ]` : '[ IDLE ]';
  }
}
