import * as THREE from 'three';
import type { ControlMode } from '../protocol.ts';

/**
 * SE(3) Camera Kinematics & Latency-Residual Tracker.
 *
 * Coordinate Conventions & Mathematical Derivations:
 * 1. OpenCV World & Camera Frame (matches `server/control.py` and `docs/protocol.md` v0.2):
 *    +X = right, +Y = down, +Z = forward (optical axis).
 *    Camera-to-world orientation parameterized by Euler angles (yaw psi, pitch theta):
 *      R_c2w(psi, theta) = R_y(psi) * R_x(theta)
 *        [ cos(psi)   sin(psi)*sin(theta)   sin(psi)*cos(theta) ]
 *      = [    0            cos(theta)            -sin(theta)    ]
 *        [-sin(psi)   cos(psi)*sin(theta)   cos(psi)*cos(theta) ]
 *    Forward axis f = R[:, 2] = [sin(psi)*cos(theta), -sin(theta), cos(psi)*cos(theta)]^T:
 *      - psi > 0 turns right (+X), theta > 0 pitches up (-Y in OpenCV).
 *      - Mouse down (movementY > 0) decrements theta (look down), matching `server/control.py`.
 *
 * 2. OpenCV <-> Three.js / WebGL Basis Change:
 *    Three.js uses (+X right, +Y up, -Z forward), related by B = diag(1, -1, -1, 1):
 *      T_gl = B * T_cv * B^{-1}  (where B^{-1} = B, det(B_3) = +1).
 *
 * 3. Server Kinematics Parity:
 *    - Angular speed bounded to <= MAX_ROT_RAD_PER_S (45 deg/s = pi/4 rad/s).
 *    - Translation speed: WALK_SPEED = 2.0/s (0.5 per 0.25s latent), SPRINT_SPEED = 4.0/s.
 *    - Extrapolates 4 future latents at dt_k = (k + 1) * 0.25 s (k = 0..3).
 *
 * 4. Homography Residual Rotation:
 *    Given acknowledged frame pose R_ack and current player orientation R_local:
 *      DeltaR = R_ack^T * R_local
 *    transforms a local camera ray d_local into the acknowledged frame's camera ray d_ack.
 *
 * 5. Mouse Residual Backlog:
 *    Raw mouse delta is converted to radians and queued, but the server enforces <= 45 deg/s.
 *    To avoid "release drift" (pendingMouseYawRad continuing to turn the camera long after the
 *    mouse stops), unconsumed backlog is capped and exponentially decayed each frame instead of
 *    being linearly drained at 45 deg/s.
 */

export const MAX_ROT_RAD_PER_S = Math.PI / 4; // 45 deg/s matching server/control.py
export const WALK_SPEED = 2.0; // 0.5 per 0.25s latent
export const SPRINT_SPEED = 4.0; // 1.0 per 0.25s latent
export const CALIBRATION_MS = 1000;
export const MOUSE_SENS_RAD_PER_PX = 0.0018;

// Residual mouse backlog cap (~12.6 deg) and decay time constant for post-release settling.
export const MAX_PENDING_MOUSE_RAD = 0.22;
const MOUSE_RESIDUAL_TAU_SEC = 0.055;

export interface PoseRecord {
  eventId: number;
  yaw: number;
  pitch: number;
  sentMs: number;
}

export interface ExtrapolatedVelocity {
  vx: number;
  vy: number;
  vz: number;
  vyaw: number;
  vpitch: number;
}

export function buildRotationC2W(yaw: number, pitch: number): THREE.Matrix3 {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const m = new THREE.Matrix3();
  m.set(
    cy, sy * sp, sy * cp,
    0, cp, -sp,
    -sy, cy * sp, cy * cp
  );
  return m;
}

export function buildPoseMatrix4x4(
  x: number,
  y: number,
  z: number,
  yaw: number,
  pitch: number
): number[][] {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  return [
    [cy, sy * sp, sy * cp, x],
    [0.0, cp, -sp, y],
    [-sy, cy * sp, cy * cp, z],
    [0.0, 0.0, 0.0, 1.0],
  ];
}

export function extractPoseFromC2W(pose: number[][]): {
  x: number;
  y: number;
  z: number;
  yaw: number;
  pitch: number;
} | null {
  if (!pose || pose.length < 3 || pose[0].length < 4) return null;
  const fx = pose[0][2];
  const fy = pose[1][2];
  const fz = pose[2][2];
  const pitch = Math.asin(THREE.MathUtils.clamp(-fy, -1.0, 1.0));
  const yaw = Math.atan2(fx, fz);
  return {
    x: pose[0][3],
    y: pose[1][3],
    z: pose[2][3],
    yaw,
    pitch,
  };
}

export class CameraSE3Controller {
  public x = 0;
  public y = 0;
  public z = 0;
  public yaw = 0;
  public pitch = 0;

  public mode: ControlMode = 'se3_pose';
  public readonly activeKeys = new Set<string>();

  private calibratingUntilMs = 0;
  private needsPostCalibSync = false;
  private pendingMouseDx = 0;
  private pendingMouseDy = 0;
  private pendingMouseYawRad = 0;
  private pendingMousePitchRad = 0;
  private dirty = false;

  private readonly history: PoseRecord[] = [];
  private lastAckRttMs = 0;
  private lastMotionStep = { forward: 0, strafe: 0, dyaw: 0, dpitch: 0 };

  public get isDirty(): boolean {
    return this.dirty;
  }

  public startCalibration(nowMs: number): void {
    this.calibratingUntilMs = nowMs + CALIBRATION_MS;
    this.needsPostCalibSync = true;
    this.pendingMouseDx = 0;
    this.pendingMouseDy = 0;
    this.pendingMouseYawRad = 0;
    this.pendingMousePitchRad = 0;
    this.dirty = false;
  }

  public resetAll(nowMs: number): void {
    this.x = 0;
    this.y = 0;
    this.z = 0;
    this.yaw = 0;
    this.pitch = 0;
    this.history.length = 0;
    this.lastAckRttMs = 0;
    this.lastMotionStep = { forward: 0, strafe: 0, dyaw: 0, dpitch: 0 };
    this.startCalibration(nowMs);
  }

  public isCalibrating(nowMs: number): boolean {
    return nowMs < this.calibratingUntilMs;
  }

  public calibrationRemainingSeconds(nowMs: number): number {
    return Math.max(0, (this.calibratingUntilMs - nowMs) / 1000);
  }

  public get ackRttMs(): number {
    return this.lastAckRttMs;
  }

  public get motionRates(): { forward: number; strafe: number; dyaw: number; dpitch: number } {
    return this.lastMotionStep;
  }

  public handleKeyDown(rawKey: string): boolean {
    const key = rawKey.toUpperCase();
    if (this.activeKeys.has(key)) return false;
    this.activeKeys.add(key);
    return true;
  }

  public handleKeyUp(rawKey: string): boolean {
    const key = rawKey.toUpperCase();
    return this.activeKeys.delete(key);
  }

  public clearInputs(): void {
    this.activeKeys.clear();
    this.pendingMouseDx = 0;
    this.pendingMouseDy = 0;
    this.pendingMouseYawRad = 0;
    this.pendingMousePitchRad = 0;
  }

  public accumulateMouse(movementX: number, movementY: number, nowMs: number): void {
    if (this.isCalibrating(nowMs)) return;
    if (movementX === 0 && movementY === 0) return;

    this.pendingMouseDx += movementX;
    this.pendingMouseDy += movementY;

    const dyaw = movementX * MOUSE_SENS_RAD_PER_PX;
    // OpenCV pitch > 0 = up; mouse down (movementY > 0) decrements pitch (matches server/control.py)
    const dpitch = -movementY * MOUSE_SENS_RAD_PER_PX;

    // Cap backlog so a single fast swipe cannot leave seconds of slow residual turning.
    this.pendingMouseYawRad = THREE.MathUtils.clamp(
      this.pendingMouseYawRad + dyaw,
      -MAX_PENDING_MOUSE_RAD,
      MAX_PENDING_MOUSE_RAD
    );
    this.pendingMousePitchRad = THREE.MathUtils.clamp(
      this.pendingMousePitchRad + dpitch,
      -MAX_PENDING_MOUSE_RAD,
      MAX_PENDING_MOUSE_RAD
    );
    this.dirty = true;
  }

  /**
   * Called when calibration completes and a fresh frame pose is available from the server.
   * Aligns local SE(3) origin to the server's post-intro-sweep pose to guarantee zero snapback.
   */
  public syncFromServerPoseIfNeeded(nowMs: number, framePoseC2W?: number[][]): boolean {
    if (this.isCalibrating(nowMs) || !this.needsPostCalibSync) return false;
    if (!framePoseC2W) return false;
    const parsed = extractPoseFromC2W(framePoseC2W);
    if (!parsed) return false;
    this.x = parsed.x;
    this.y = parsed.y;
    this.z = parsed.z;
    this.yaw = parsed.yaw;
    this.pitch = parsed.pitch;
    this.needsPostCalibSync = false;
    this.pendingMouseDx = 0;
    this.pendingMouseDy = 0;
    this.pendingMouseYawRad = 0;
    this.pendingMousePitchRad = 0;
    return true;
  }

  /**
   * Advances local camera kinematics by `dt` seconds while honoring the server's <= 45 deg/s limit.
   */
  public step(dtSec: number, nowMs: number): void {
    const dt = Math.min(Math.max(dtSec, 0), 0.1);
    if (this.isCalibrating(nowMs) || this.needsPostCalibSync) {
      this.pendingMouseYawRad = 0;
      this.pendingMousePitchRad = 0;
      this.lastMotionStep = { forward: 0, strafe: 0, dyaw: 0, dpitch: 0 };
      return;
    }

    const maxRotStep = MAX_ROT_RAD_PER_S * dt;
    const residualDecay = Math.exp(-dt / MOUSE_RESIDUAL_TAU_SEC);

    let keyYawAxis = 0;
    let keyPitchAxis = 0;
    if (this.activeKeys.has('J') || this.activeKeys.has('ARROWLEFT')) keyYawAxis -= 1;
    if (this.activeKeys.has('L') || this.activeKeys.has('ARROWRIGHT')) keyYawAxis += 1;
    if (this.activeKeys.has('I') || this.activeKeys.has('ARROWUP')) keyPitchAxis += 1;
    if (this.activeKeys.has('K') || this.activeKeys.has('ARROWDOWN')) keyPitchAxis -= 1;

    // Consume at most one server-allowed rotational step from mouse backlog.
    const mouseStepYaw = THREE.MathUtils.clamp(
      this.pendingMouseYawRad,
      -maxRotStep,
      maxRotStep
    );
    const mouseStepPitch = THREE.MathUtils.clamp(
      this.pendingMousePitchRad,
      -maxRotStep,
      maxRotStep
    );

    // Rapidly decay unconsumed backlog instead of draining it slowly at 45 deg/s.
    this.pendingMouseYawRad = THREE.MathUtils.clamp(
      (this.pendingMouseYawRad - mouseStepYaw) * residualDecay,
      -MAX_PENDING_MOUSE_RAD,
      MAX_PENDING_MOUSE_RAD
    );
    this.pendingMousePitchRad = THREE.MathUtils.clamp(
      (this.pendingMousePitchRad - mouseStepPitch) * residualDecay,
      -MAX_PENDING_MOUSE_RAD,
      MAX_PENDING_MOUSE_RAD
    );

    // Add keyboard rotation but keep total per-step rotation within the server limit.
    const keyYawWanted = keyYawAxis * maxRotStep;
    const keyPitchWanted = keyPitchAxis * maxRotStep;
    const dyaw = THREE.MathUtils.clamp(mouseStepYaw + keyYawWanted, -maxRotStep, maxRotStep);
    const dpitch = THREE.MathUtils.clamp(mouseStepPitch + keyPitchWanted, -maxRotStep, maxRotStep);

    this.yaw += dyaw;
    this.pitch = THREE.MathUtils.clamp(this.pitch + dpitch, -0.8, 0.8);
    if (Math.abs(dyaw) > 1e-6 || Math.abs(dpitch) > 1e-6) {
      this.dirty = true;
    }

    const sprinting = this.activeKeys.has('SHIFT');
    const speed = sprinting ? SPRINT_SPEED : WALK_SPEED;

    let fwdAxis = 0;
    let strafeAxis = 0;
    let vertAxis = 0;
    if (this.activeKeys.has('W')) fwdAxis += 1;
    if (this.activeKeys.has('S')) fwdAxis -= 1;
    if (this.activeKeys.has('D')) strafeAxis += 1;
    if (this.activeKeys.has('A')) strafeAxis -= 1;
    if (this.activeKeys.has('E')) vertAxis += 1;
    if (this.activeKeys.has('Q')) vertAxis -= 1;

    const norm = Math.hypot(fwdAxis, strafeAxis, vertAxis);
    if (norm > 1e-6) {
      const scale = speed / Math.max(1, norm);
      const cy = Math.cos(this.yaw);
      const sy = Math.sin(this.yaw);
      // OpenCV forward = (sin(yaw), 0, cos(yaw)), right = (cos(yaw), 0, -sin(yaw)), up = (0, -1, 0)
      const vx = (sy * fwdAxis + cy * strafeAxis) * scale;
      const vy = -vertAxis * scale;
      const vz = (cy * fwdAxis - sy * strafeAxis) * scale;
      this.x += vx * dt;
      this.y += vy * dt;
      this.z += vz * dt;
      this.dirty = true;
    }

    this.lastMotionStep = {
      forward: fwdAxis,
      strafe: strafeAxis,
      dyaw: dt > 1e-4 ? dyaw / dt : 0,
      dpitch: dt > 1e-4 ? dpitch / dt : 0,
    };
  }

  public getVelocities(): ExtrapolatedVelocity {
    const sprinting = this.activeKeys.has('SHIFT');
    const speed = sprinting ? SPRINT_SPEED : WALK_SPEED;
    let fwd = 0;
    let strafe = 0;
    let vert = 0;
    let keyYaw = 0;
    let keyPitch = 0;
    if (this.activeKeys.has('W')) fwd += 1;
    if (this.activeKeys.has('S')) fwd -= 1;
    if (this.activeKeys.has('D')) strafe += 1;
    if (this.activeKeys.has('A')) strafe -= 1;
    if (this.activeKeys.has('E')) vert += 1;
    if (this.activeKeys.has('Q')) vert -= 1;
    if (this.activeKeys.has('J') || this.activeKeys.has('ARROWLEFT')) keyYaw -= 1;
    if (this.activeKeys.has('L') || this.activeKeys.has('ARROWRIGHT')) keyYaw += 1;
    if (this.activeKeys.has('I') || this.activeKeys.has('ARROWUP')) keyPitch += 1;
    if (this.activeKeys.has('K') || this.activeKeys.has('ARROWDOWN')) keyPitch -= 1;

    const norm = Math.hypot(fwd, strafe, vert);
    const scale = norm > 1e-6 ? speed / Math.max(1, norm) : 0;
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    return {
      vx: (sy * fwd + cy * strafe) * scale,
      vy: -vert * scale,
      vz: (cy * fwd - sy * strafe) * scale,
      vyaw: keyYaw * MAX_ROT_RAD_PER_S,
      vpitch: keyPitch * MAX_ROT_RAD_PER_S,
    };
  }

  /**
   * Builds the next protocol event (`se3_pose` or `camera_actions`) and records its pose history.
   * Returns `null` while intro calibration is active.
   */
  public buildEventMessage(nextEventId: () => number, nowMs: number): object | null {
    if (this.isCalibrating(nowMs) || this.needsPostCalibSync) return null;

    this.dirty = false;
    const eventId = nextEventId();
    const clientTsMs = Math.round(Date.now());
    this.history.push({ eventId, yaw: this.yaw, pitch: this.pitch, sentMs: nowMs });
    if (this.history.length > 128) {
      this.history.shift();
    }

    if (this.mode === 'se3_pose') {
      const vel = this.getVelocities();
      const poses_c2w: number[][][] = [];
      for (let k = 0; k < 4; k++) {
        // Extrapolate future 4 latents: dt_k = (k + 1) * 0.25 s
        const dtk = (k + 1) * 0.25;
        const pYaw = this.yaw + vel.vyaw * dtk;
        const pPitch = THREE.MathUtils.clamp(this.pitch + vel.vpitch * dtk, -0.8, 0.8);
        poses_c2w.push(
          buildPoseMatrix4x4(
            this.x + vel.vx * dtk,
            this.y + vel.vy * dtk,
            this.z + vel.vz * dtk,
            pYaw,
            pPitch
          )
        );
      }
      // Normalized OpenCV pinhole intrinsics matching 832x464 @ hFOV = 90 deg (vFOV = 58.7 deg)
      const intrinsics: [number, number, number, number] = [0.5, (0.5 * 832) / 464, 0.5, 0.5];
      this.pendingMouseDx = 0;
      this.pendingMouseDy = 0;
      return {
        type: 'event',
        kind: 'se3_pose',
        event_id: eventId,
        payload: {
          poses_c2w,
          intrinsics,
          client_ts_ms: clientTsMs,
        },
      };
    }

    const actions = Array.from(this.activeKeys);
    const dx = this.pendingMouseDx;
    const dy = this.pendingMouseDy;
    this.pendingMouseDx = 0;
    this.pendingMouseDy = 0;
    return {
      type: 'event',
      kind: 'camera_actions',
      event_id: eventId,
      payload: {
        mode: 'state',
        transitions: [{ actions, client_ts_ms: clientTsMs }],
        mouse_dx: Number(dx.toFixed(2)),
        mouse_dy: Number(dy.toFixed(2)),
      },
    };
  }

  /**
   * Computes bounded residual rotation DeltaR = R_ack^T * R_local for Homography latency hiding.
   */
  public computeResidualRotation(
    ackEventId: number,
    framePoseC2W: number[][] | undefined,
    nowMs: number
  ): THREE.Matrix3 {
    if (this.isCalibrating(nowMs)) {
      return new THREE.Matrix3();
    }

    let ackYaw = this.yaw;
    let ackPitch = this.pitch;

    // Prefer exact server-rendered pose when available, while still measuring RTT from ackEventId
    if (ackEventId > 0) {
      for (let i = this.history.length - 1; i >= 0; i--) {
        if (this.history[i].eventId === ackEventId) {
          this.lastAckRttMs = Math.max(0, nowMs - this.history[i].sentMs);
          ackYaw = this.history[i].yaw;
          ackPitch = this.history[i].pitch;
          break;
        }
      }
    }

    if (framePoseC2W) {
      const srv = extractPoseFromC2W(framePoseC2W);
      if (srv && this.mode === 'camera_actions') {
        ackYaw = srv.yaw;
        ackPitch = srv.pitch;
      }
    }

    // Clamp residual delta so extreme rotational lag does not tear the quad past cockpit bounds
    const maxYawLag = THREE.MathUtils.degToRad(16);
    const maxPitchLag = THREE.MathUtils.degToRad(11);
    const clampedLocalYaw = ackYaw + THREE.MathUtils.clamp(this.yaw - ackYaw, -maxYawLag, maxYawLag);
    const clampedLocalPitch =
      ackPitch + THREE.MathUtils.clamp(this.pitch - ackPitch, -maxPitchLag, maxPitchLag);

    const rAck = buildRotationC2W(ackYaw, ackPitch);
    const rLocal = buildRotationC2W(clampedLocalYaw, clampedLocalPitch);
    const rAckT = rAck.clone().transpose();
    return rAckT.multiply(rLocal);
  }
}