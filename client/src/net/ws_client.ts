import { decode, encode } from '@msgpack/msgpack';
import type {
  ErrorMsg,
  FrameMsg,
  GameStateMsg,
  HealthPayload,
  InitMsg,
  MapUpdateMsg,
  ReadyMsg,
  ServerMsg,
} from '../protocol.ts';

export interface WsCallbacks {
  onStatusChange: (status: string, detail?: string) => void;
  onHealth: (health: HealthPayload | null, error?: string) => void;
  onReady: (msg: ReadyMsg) => void;
  onError: (msg: ErrorMsg) => void;
  onFrame: (msg: FrameMsg) => void;
  onMapUpdate: (msg: MapUpdateMsg) => void;
  onGameState: (msg: GameStateMsg) => void;
}

/**
 * WebSocket + MessagePack client implementing docs/protocol.md (v0.2).
 *
 * Handles HTTP `/health` preflight probing, automatic `init` negotiation,
 * explicit `error` reporting without deadlocking on `ready`, and monotonic `event_id` allocation.
 */
export class RealtimeWsClient {
  private ws: WebSocket | null = null;
  private wsUrl: string;
  private eventSeq = 0;
  private readonly callbacks: WsCallbacks;
  private prompt = 'Ancient floating stone ruins above glowing clouds, crisp directional lighting.';

  constructor(initialUrl: string, callbacks: WsCallbacks) {
    this.wsUrl = initialUrl;
    this.callbacks = callbacks;
  }

  public get url(): string {
    return this.wsUrl;
  }

  public get isOpen(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  public nextEventId(): number {
    this.eventSeq += 1;
    return this.eventSeq;
  }

  public setPrompt(prompt: string): void {
    const trimmed = prompt.trim();
    if (trimmed.length > 0) {
      this.prompt = trimmed;
    }
  }

  public connect(newUrl?: string): void {
    if (newUrl && newUrl.trim().length > 0) {
      this.wsUrl = newUrl.trim();
    }
    this.disconnect(false);
    this.probeHealth();

    this.callbacks.onStatusChange('CONNECTING', this.wsUrl);
    const sock = new WebSocket(this.wsUrl);
    sock.binaryType = 'arraybuffer';
    this.ws = sock;

    sock.onopen = () => {
      if (this.ws !== sock) return;
      this.callbacks.onStatusChange('NEGOTIATING', 'Sending v0.2 init');
      const initMsg: InitMsg = {
        type: 'init',
        session_id: 'csc4140_client',
        prompt: this.prompt,
        size: '832x464',
        fps: 16,
        num_frames: 16,
        num_inference_steps: 4,
        guidance_scale: 1.0,
        realtime_output_format: 'webp',
        output_compression: 88,
        enable_3d_map: true,
      };
      sock.send(encode(initMsg));
    };

    sock.onmessage = (ev: MessageEvent) => {
      if (this.ws !== sock || !(ev.data instanceof ArrayBuffer)) return;
      try {
        const msg = decode(new Uint8Array(ev.data)) as ServerMsg;
        switch (msg.type) {
          case 'ready':
            this.callbacks.onStatusChange('STREAMING', `${msg.engine} (${msg.width}x${msg.height})`);
            this.callbacks.onReady(msg);
            break;
          case 'error':
            this.callbacks.onStatusChange('ERROR', `${msg.code}: ${msg.message}`);
            this.callbacks.onError(msg);
            break;
          case 'frame':
            this.callbacks.onFrame(msg);
            break;
          case 'map_update':
            this.callbacks.onMapUpdate(msg);
            break;
          case 'game_state':
            this.callbacks.onGameState(msg);
            break;
          default:
            break;
        }
      } catch (err) {
        console.error('[ws_client] MessagePack decode failed:', err);
      }
    };

    sock.onerror = () => {
      if (this.ws !== sock) return;
      this.callbacks.onStatusChange('SOCKET_ERROR', 'WebSocket transport error');
    };

    sock.onclose = (ev: CloseEvent) => {
      if (this.ws !== sock) return;
      this.ws = null;
      this.callbacks.onStatusChange('CLOSED', `code=${ev.code}`);
    };
  }

  public disconnect(notify = true): void {
    if (this.ws) {
      const old = this.ws;
      this.ws = null;
      old.onopen = null;
      old.onmessage = null;
      old.onerror = null;
      old.onclose = null;
      if (old.readyState === WebSocket.OPEN || old.readyState === WebSocket.CONNECTING) {
        old.close(1000, 'client reconnect');
      }
      if (notify) {
        this.callbacks.onStatusChange('DISCONNECTED');
      }
    }
  }

  public sendMsgpack(payload: object): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(encode(payload));
    }
  }

  public async probeHealth(): Promise<void> {
    const healthUrl = this.wsUrl
      .replace(/^wss?/, (scheme) => (scheme === 'wss' ? 'https' : 'http'))
      .replace(/\/v1\/.*$/, '/health');
    try {
      const resp = await fetch(healthUrl, { cache: 'no-store' });
      if (!resp.ok) {
        this.callbacks.onHealth(null, `HTTP ${resp.status}`);
        return;
      }
      const data = (await resp.json()) as HealthPayload;
      this.callbacks.onHealth(data);
    } catch (err) {
      this.callbacks.onHealth(null, err instanceof Error ? err.message : 'unreachable');
    }
  }
}
