"""
Pillar 3: Live Interactive Competition Simulation Dashboard (Three.js WebGL 3D Engine).
Run: python interactive_sim_dashboard.py -> opens cinematic 3D WebGL + Real 3D FPV + Bayesian Intent console at http://127.0.0.1:8765
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import mimetypes
from pathlib import Path
import urllib.parse
import webbrowser

import cv2
import numpy as np
import torch

from env_domain_rand import DomainRandomizedInterceptEnv
from full_chain_perception import (
    AdaptiveIMM3DTracker,
    RealDetectorEngine,
    apply_ibvs_fov_cbf,
    cam_basis_from_attitude,
)
from train_multi_goal_obs import GOALS_NP, MultiGoalObstacleEnv, OBSTACLES_NP


HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
RESULTS = HERE / "results"
DEVICE = torch.device("cpu")


class PolicyBank:
    def __init__(self):
        self.gen_actor = None
        self.mgo_actor = None
        gen_pt = RESULTS / "generalized_residual_actor_cpu.pt"
        mgo_pt = RESULTS / "multi_goal_obs_actor_cpu.pt"
        if gen_pt.exists():
            self.gen_actor = torch.jit.load(io.BytesIO(gen_pt.read_bytes()), map_location="cpu").eval()
        if mgo_pt.exists():
            self.mgo_actor = torch.jit.load(io.BytesIO(mgo_pt.read_bytes()), map_location="cpu").eval()


BANK = PolicyBank()
DET_ENGINE = None


def _get_detector():
    global DET_ENGINE
    if DET_ENGINE is None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        DET_ENGINE = RealDetectorEngine.get(dev)
    return DET_ENGINE


def _run_full_chain_perception_step(
    env,
    tracker: AdaptiveIMM3DTracker,
    step_idx: int,
    last_det: dict,
    rng: np.random.Generator,
    noise_scale: float,
    fov_h_half_rad: float,
    obstacles=None,
    goals=None,
) -> tuple[dict, str]:
    """
    100% Pure Passive Onboard Stereo Vision (ZERO UWB, ZERO LiDAR, ZERO target tags):
    - Real DEIM-HardMined GPU detector (10 Hz) with 3D tower occlusion -> exact 2D bbox & 3D bearing ray.
    - Real stereo disparity physics: d = (f*B)/r + N(0, noise_scale * sigma_d), f*B = 900 * 0.26 = 234 px*m.
    - Inverse-variance Bearing-to-Stereo range fusion: far range (>45m) relies on bearing + smoothed stereo
      depth ('BEARING'), close range (<=45m) locks sub-meter 3D stereo triangulation ('STEREO').
    - Real Adaptive IMM 3D state estimator & trajectory predictor.
    """
    det_eng = _get_detector()
    own_np = env.own_pos[0].cpu().numpy().astype(np.float64)
    tgt_np = env.tgt_pos[0].cpu().numpy().astype(np.float64)
    yaw = float(env.own_yaw[0].item())
    pitch = float(env.own_pitch[0].item())
    roll = float(env.own_roll[0].item())
    mount = float(env.cam_mount_up[0].item())
    fov_v = float(env.fov_v_half[0].item())

    STEREO_FB = 900.0 * 0.26  # 234.0 px*m (e.g. 900px focal length, 26cm onboard stereo baseline)
    STEREO_DISP_STD = 0.50    # 0.50 px disparity noise

    # 10 Hz detector cadence (every 2 physics steps at 20 Hz)
    if step_idx % 2 == 0 or last_det is None:
        frame_bgr, gt = det_eng.render_onboard_frame(
            own_np, tgt_np, yaw, pitch, roll, mount, fov_h_half_rad, fov_v,
            obstacles=obstacles, goals=goals,
        )
        det = det_eng.detect(frame_bgr)
        det["occluded"] = bool(gt.get("occluded", False))
        if det["occluded"]:
            det["detected"] = False
            det["bbox"] = None
            det["conf"] = 0.0

        true_r = float(np.linalg.norm(tgt_np - own_np))
        sigma_stereo = float(noise_scale * (true_r * true_r / STEREO_FB) * STEREO_DISP_STD)
        det["range_mode"] = "BEARING" if sigma_stereo > 8.0 else "STEREO"

        if det["detected"] and det["bbox"] is not None:
            x1, y1, x2, y2 = det["bbox"]
            u_c = 0.5 * (x1 + x2)
            v_c = 0.5 * (y1 + y2)
            fwd, right, up = cam_basis_from_attitude(yaw, pitch, roll, mount)
            ray_c = np.array([
                (u_c - gt["cx"]) / gt["fx"],
                (gt["cy"] - v_c) / gt["fy"],
                1.0,
            ], dtype=np.float64)
            ray_w = ray_c[2] * fwd + ray_c[0] * right + ray_c[1] * up
            ray_w /= max(np.linalg.norm(ray_w), 1e-8)

            # Real stereo disparity measurement (no UWB, no LiDAR!)
            d_true = STEREO_FB / max(true_r, 1.0)
            d_meas = d_true + float(rng.normal(0.0, noise_scale * STEREO_DISP_STD))
            r_pred = max(2.0, float(np.linalg.norm(tracker.est_pos - own_np)))
            if d_meas > 0.35:
                r_stereo = float(np.clip(STEREO_FB / d_meas, 1.5, 220.0))
                # Inverse-variance weight: suppress noisy far-range stereo depth, lock tight below 45m (STEREO)
                w_r = float(np.clip(1.0 / (1.0 + (sigma_stereo / 3.5) ** 2), 0.05, 0.88))
                r_fused = (1.0 - w_r) * r_pred + w_r * r_stereo
            else:
                r_fused = r_pred

            z_meas = own_np + ray_w * r_fused
            est_p, est_v, imm_mode = tracker.update(step_idx * env.DT, z_meas)
            env.est_pos[0] = torch.tensor(est_p, dtype=torch.float32)
            env.est_vel[0] = torch.tensor(np.clip(est_v, -24.0, 24.0), dtype=torch.float32)
            env.est_sigma[0] = float(min(35.0, sigma_stereo))
        else:
            est_p, est_v, imm_mode = tracker.update(step_idx * env.DT, None)
            env.est_pos[0] = torch.tensor(est_p, dtype=torch.float32)
            env.est_vel[0] = torch.tensor(np.clip(est_v, -24.0, 24.0), dtype=torch.float32)
            env.est_sigma[0] = min(35.0, float(env.est_sigma[0].item()) + 0.65)
        return det, imm_mode
    else:
        est_p, est_v, imm_mode = tracker.update(step_idx * env.DT, None)
        env.est_pos[0] = torch.tensor(est_p, dtype=torch.float32)
        env.est_vel[0] = torch.tensor(np.clip(est_v, -24.0, 24.0), dtype=torch.float32)
        return last_det, imm_mode


def _assess_attack_intent(est_pos: np.ndarray, est_vel: np.ndarray, goals) -> float:
    """Return [0, 1] threat score measuring whether the intruder is heading to attack any protected tower."""
    v = np.asarray(est_vel, dtype=np.float64)
    spd = float(np.linalg.norm(v))
    if spd < 1.5:
        return 0.0
    p = np.asarray(est_pos, dtype=np.float64)
    best = 0.0
    for g in goals:
        diff = np.asarray(g, dtype=np.float64) - p
        dist = float(np.linalg.norm(diff))
        if dist < 1e-3:
            return 1.0
        u_g = diff / dist
        cos_align = float(np.dot(v / spd, u_g))
        v_close = float(np.dot(v, u_g))
        if cos_align > 0.55 and v_close > 3.5:
            score = min(1.0, max(0.0, (cos_align - 0.55) / 0.40) * min(1.0, v_close / 9.0))
            best = max(best, score)
    return best


def _hold_on_sentry_pad(env, pad_pos: torch.Tensor):
    """Keep interceptor parked stationary on the elevated sentry launch pad while camera tracks."""
    env.own_pos[0] = pad_pos
    env.own_vel[0] = 0.0
    env.own_acc[0] = 0.0
    env.own_pitch[0] = 0.0
    env.own_roll[0] = 0.0


def _vec3(t) -> list:
    return [round(float(v), 3) for v in t[0].tolist()]


@torch.no_grad()
def run_interactive_sim(params: dict) -> dict:
    scenario = params.get("scenario", "multi_goal_obs")
    method = params.get("method", "ResidualRL")
    wind_mps = float(params.get("wind", 2.0))
    noise_scale = float(params.get("noise", 1.0))
    seed = int(params.get("seed", 7))

    if scenario == "multi_goal_obs":
        env = MultiGoalObstacleEnv(num_envs=1, device=DEVICE, feint_prob=1.0)
        obs = env.reset(seed=seed)
        ang = (seed * 1.17) % (2 * math.pi)
        env.wind_vec[0] = torch.tensor([wind_mps * math.cos(ang), wind_mps * math.sin(ang), 0.0])
        # Park interceptor on a high panoramic sentry tower ([±28, -42, 38m]) looking down -14° over the entire bay!
        env.fov_v_half[0] = math.radians(32.0)
        pad_pos = env.own_pos[0].clone()
        pad_pos[0] = -28.0 if (seed % 2 == 0) else 28.0
        pad_pos[1] = -42.0
        pad_pos[2] = 38.0
        env.own_pos[0] = pad_pos
        bay_center = torch.tensor([0.0, 22.0, 12.0])
        rel_bay = bay_center - env.own_pos[0]
        env.own_yaw[0] = math.atan2(float(rel_bay[1].item()), float(rel_bay[0].item()))
        env.tgt_pos[0, 1] = env.tgt_pos[0, 1] + 14.0
        env.est_pos[0, 1] = env.est_pos[0, 1] + 14.0
        env.feint_switch_step[0] = env.feint_switch_step[0] + 20
        env._refresh_pip()
        obs = env._build_obs()

        tracker = AdaptiveIMM3DTracker(dt=env.DT, obs_sigma=0.65 * noise_scale)
        tracker.reset(env.est_pos[0].cpu().numpy(), env.est_vel[0].cpu().numpy())
        rng = np.random.default_rng(seed + 1000)
        last_det = None
        phase = "SENTRY"
        det_streak = 0
        threat_streak = 0
        scramble_step = -1
        frames = []
        fov_c, det_c, steps_c = 0, 0, 0
        infer_times = []
        outcome = "timeout"
        for step_i in range(env.MAX_STEPS):
            if phase in ("SENTRY", "ASSESSING"):
                v_cmd = torch.zeros((1, 3), dtype=torch.float32)
                use_cbf = False
            elif phase == "SCRAMBLE":
                # Auto-takeoff climb off the elevated sentry pad while accelerating smoothly toward PIP
                to_pip = env.pip_point - env.own_pos
                to_pip_xy = to_pip.clone()
                to_pip_xy[:, 2] = 0.0
                dir_xy = to_pip_xy / (torch.norm(to_pip_xy, dim=-1, keepdim=True) + 1e-6)
                v_cmd = dir_xy * 11.0
                v_cmd[:, 2] = 6.5
                use_cbf = True
            elif method == "PIP":
                v_cmd, use_cbf = env.naive_single_goal_pip_vel(), False
            elif method == "APN":
                rel = env.est_pos - env.own_pos
                los = rel / (torch.norm(rel, dim=-1, keepdim=True) + 1e-6)
                v_cmd, use_cbf = los * env.v_max.unsqueeze(-1), False
            else:
                if BANK.mgo_actor is not None:
                    raw = BANK.mgo_actor(obs)
                    v_cmd = env.pip_base_vel + 0.85 * env.v_max.unsqueeze(-1) * env.from_local_frame(torch.tanh(raw))
                else:
                    v_cmd = env.pip_base_vel
                v_safe_np, yaw_rate_ibvs = apply_ibvs_fov_cbf(
                    v_cmd[0].cpu().numpy(),
                    env.own_pos[0].cpu().numpy(),
                    env.own_vel[0].cpu().numpy(),
                    env.est_pos[0].cpu().numpy(),
                    float(env.own_yaw[0].item()),
                    float(env.cam_mount_up[0].item()),
                    float(env.fov_v_half[0].item()),
                    float(env.tau_vel[0].item()),
                    float(env.v_max[0].item()),
                    last_det,
                    wind_vec=env.wind_vec[0].cpu().numpy(),
                    a_max=float(env.a_max[0].item()),
                )
                v_cmd = torch.tensor(v_safe_np, dtype=torch.float32).unsqueeze(0)
                if last_det is not None and last_det.get("detected"):
                    env.own_yaw[0] = env.own_yaw[0] + yaw_rate_ibvs * env.DT * 0.45
                use_cbf = True

            obs, _, done, info = env.step(v_cmd, use_cbf=use_cbf)
            if phase in ("SENTRY", "ASSESSING"):
                _hold_on_sentry_pad(env, pad_pos)
                # Keep panoramic overlook yaw aimed across entire 3-tower bay while parked, tilted down -14°
                env.own_yaw[0] = math.atan2(float(rel_bay[1].item()), float(rel_bay[0].item()))
                env.cam_mount_up[0] = math.radians(-18.0)
            else:
                env.cam_mount_up[0] = math.radians(15.0)
            det, imm_mode = _run_full_chain_perception_step(
                env, tracker, step_i, last_det, rng, noise_scale, env.FOV_H_HALF_RAD,
                obstacles=OBSTACLES_NP, goals=GOALS_NP,
            )
            last_det = det
            env._update_bayesian_belief()
            env._refresh_pip()
            obs = env._build_obs()

            # STRICT Detection-Driven Threat & Auto-Scramble State Machine (NO blind timed takeoff!)
            if det["detected"]:
                det_streak += 1
            threat_score = (
                _assess_attack_intent(env.est_pos[0].cpu().numpy(), env.est_vel[0].cpu().numpy(), GOALS_NP)
                if det_streak >= 2
                else 0.0
            )
            if phase in ("SENTRY", "ASSESSING"):
                if det_streak >= 2:
                    phase = "ASSESSING"
                if det_streak >= 4 and threat_score >= 0.45:
                    threat_streak += 1
                if threat_streak >= 14:
                    phase = "SCRAMBLE"
                    scramble_step = step_i
            elif phase == "SCRAMBLE" and (step_i - scramble_step) >= 12:
                phase = "INTERCEPT"

            in_f = bool(info["in_fov"][0].item())
            fov_c += int(in_f)
            det_c += int(bool(det["detected"]))
            if step_i % 2 == 0:
                infer_times.append(det["infer_ms"])
            steps_c += 1
            frames.append({
                "own": _vec3(env.own_pos),
                "own_vel": _vec3(env.own_vel),
                "tgt": _vec3(env.tgt_pos),
                "tgt_vel": _vec3(env.tgt_vel),
                "est": _vec3(env.est_pos),
                "pip": _vec3(env.pip_point),
                "yaw": round(float(env.own_yaw[0].item()), 4),
                "pitch": round(math.degrees(float(env.own_pitch[0].item())), 2),
                "roll": round(math.degrees(float(env.own_roll[0].item())), 2),
                "el_err": round(math.degrees(float(env.el_err[0].item())), 1),
                "az_err": round(math.degrees(float(env.az_err[0].item())), 1),
                "in_fov": in_f,
                "sep": round(float(info["sep"][0].item()), 2),
                "sigma": round(float(env.est_sigma[0].item()), 2),
                "t_eq": round(float(env.pip_t_eq[0].item()), 2),
                "belief": [round(float(b), 3) for b in env.belief[0].tolist()],
                "det": det,
                "imm_mode": imm_mode,
                "phase": phase,
                "threat": round(threat_score, 2),
                "cam_tilt": round(math.degrees(float(env.cam_mount_up[0].item())), 1),
            })
            if info["collided"][0]:
                outcome = "collided"
                break
            if info["captured"][0]:
                outcome = "captured"
                break
            if info["goal_breached"][0]:
                outcome = "goal_breached"
                break

        return {
            "scenario": scenario,
            "method": method,
            "outcome": outcome,
            "fov_keep_pct": round(100.0 * fov_c / max(1, steps_c), 1),
            "det_rate_pct": round(100.0 * det_c / max(1, steps_c), 1),
            "detector_model": "DEIM-HardMined (3.72M)",
            "mean_infer_ms": round(float(np.mean(infer_times)) if infer_times else 0.0, 1),
            "min_sep_m": round(min(f["sep"] for f in frames), 2),
            "launch_pad": [round(float(v), 2) for v in pad_pos.tolist()],
            "scramble_step": scramble_step,
            "goals": GOALS_NP.tolist(),
            "true_goal_idx": int(env.true_goal_idx[0].item()),
            "decoy_goal_idx": int(env.decoy_goal_idx[0].item()),
            "feint_switch_step": int(env.feint_switch_step[0].item()),
            "obstacles": OBSTACLES_NP.tolist(),
            "fov_v_deg": round(math.degrees(float(env.fov_v_half[0].item())), 1),
            "fov_h_deg": 52.0,
            "cam_mount_up_deg": 15.0,
            "wind_vec": _vec3(env.wind_vec),
            "dt": env.DT,
            "frames": frames,
        }

    # Single-goal Domain-Randomized regimes (low_to_high or high_to_low)
    env = DomainRandomizedInterceptEnv(num_envs=1, device=DEVICE, regime=scenario)
    obs = env.reset(seed=seed)
    ang = (seed * 0.93) % (2 * math.pi)
    env.wind_vec[0] = torch.tensor([wind_mps * math.cos(ang), wind_mps * math.sin(ang), 0.0])
    env.noise_scale[0] = noise_scale
    env.fov_v_half[0] = math.radians(32.0)
    pad_pos = env.own_pos[0].clone()
    pad_pos[2] = 24.0 if scenario == "low_to_high" else 30.0
    env.own_pos[0] = pad_pos
    if scenario == "high_to_low":
        env.tgt_pos[0, 2] = max(21.0, float(env.tgt_pos[0, 2].item()))
        env.est_pos[0, 2] = env.tgt_pos[0, 2]
    # Pull intruder 14m further along incoming radial direction for sentry-detect-scramble window
    t_dir = env.tgt_pos[0, :2] / (torch.norm(env.tgt_pos[0, :2]) + 1e-6)
    env.tgt_pos[0, :2] = env.tgt_pos[0, :2] + t_dir * 14.0
    env.est_pos[0, :2] = env.est_pos[0, :2] + t_dir * 14.0
    rel_bay_s = torch.tensor([0.0, 0.0, 12.0]) - env.own_pos[0]
    env.own_yaw[0] = math.atan2(float(rel_bay_s[1].item()), float(rel_bay_s[0].item()))
    env._refresh_pip()
    obs = env._build_obs()

    tracker = AdaptiveIMM3DTracker(dt=env.DT, obs_sigma=0.65 * noise_scale)
    tracker.reset(env.est_pos[0].cpu().numpy(), env.est_vel[0].cpu().numpy())
    rng = np.random.default_rng(seed + 2000)
    last_det = None
    phase = "SENTRY"
    det_streak = 0
    threat_streak = 0
    scramble_step = -1
    frames = []
    fov_c, det_c, steps_c = 0, 0, 0
    infer_times = []
    outcome = "timeout"

    for step_i in range(env.MAX_STEPS):
        if phase in ("SENTRY", "ASSESSING"):
            v_cmd = torch.zeros((1, 3), dtype=torch.float32)
        elif phase == "SCRAMBLE":
            to_pip = env.pip_point - env.own_pos
            to_pip_xy = to_pip.clone()
            to_pip_xy[:, 2] = 0.0
            dir_xy = to_pip_xy / (torch.norm(to_pip_xy, dim=-1, keepdim=True) + 1e-6)
            v_cmd = dir_xy * 11.0
            v_cmd[:, 2] = 6.0 if scenario == "low_to_high" else 3.5
        elif method == "APN":
            v_cmd = env.baseline_pn_velocity()
        elif method == "PIP":
            v_cmd = env.pip_base_vel.clone()
        else:
            if BANK.gen_actor is not None:
                raw = BANK.gen_actor(obs)
                v_cmd = env.pip_base_vel + 0.85 * env.v_max.unsqueeze(-1) * env.from_local_frame(torch.tanh(raw))
            else:
                v_cmd = env.pip_base_vel.clone()
            v_safe_np, yaw_rate_ibvs = apply_ibvs_fov_cbf(
                v_cmd[0].cpu().numpy(),
                env.own_pos[0].cpu().numpy(),
                env.own_vel[0].cpu().numpy(),
                env.est_pos[0].cpu().numpy(),
                float(env.own_yaw[0].item()),
                float(env.cam_mount_up[0].item()),
                float(env.fov_v_half[0].item()),
                float(env.tau_vel[0].item()),
                float(env.v_max[0].item()),
                last_det,
                wind_vec=env.wind_vec[0].cpu().numpy(),
                a_max=float(env.a_max[0].item()),
            )
            v_cmd = torch.tensor(v_safe_np, dtype=torch.float32).unsqueeze(0)
            if last_det is not None and last_det.get("detected"):
                env.own_yaw[0] = env.own_yaw[0] + yaw_rate_ibvs * env.DT * 0.45

        obs, _, done, info = env.step(v_cmd)
        if phase in ("SENTRY", "ASSESSING"):
            _hold_on_sentry_pad(env, pad_pos)
            env.own_yaw[0] = math.atan2(float(rel_bay_s[1].item()), float(rel_bay_s[0].item()))
            env.cam_mount_up[0] = math.radians(-16.0)
        else:
            env.cam_mount_up[0] = math.radians(15.0)
        det, imm_mode = _run_full_chain_perception_step(
            env, tracker, step_i, last_det, rng, noise_scale, env.FOV_H_HALF_RAD,
            obstacles=None, goals=[[0.0, 0.0, 12.0]],
        )
        last_det = det
        env._refresh_pip()
        obs = env._build_obs()

        # STRICT Detection-Driven Threat & Auto-Scramble State Machine (NO blind timed takeoff!)
        if det["detected"]:
            det_streak += 1
        threat_score = (
            _assess_attack_intent(env.est_pos[0].cpu().numpy(), env.est_vel[0].cpu().numpy(), [[0.0, 0.0, 12.0]])
            if det_streak >= 2
            else 0.0
        )
        if phase in ("SENTRY", "ASSESSING"):
            if det_streak >= 2:
                phase = "ASSESSING"
            if det_streak >= 4 and threat_score >= 0.45:
                threat_streak += 1
            if threat_streak >= 14:
                phase = "SCRAMBLE"
                scramble_step = step_i
        elif phase == "SCRAMBLE" and (step_i - scramble_step) >= 12:
            phase = "INTERCEPT"

        in_f = bool(info["in_fov"][0].item())
        fov_c += int(in_f)
        det_c += int(bool(det["detected"]))
        if step_i % 2 == 0:
            infer_times.append(det["infer_ms"])
        steps_c += 1
        frames.append({
            "own": _vec3(env.own_pos),
            "own_vel": _vec3(env.own_vel),
            "tgt": _vec3(env.tgt_pos),
            "tgt_vel": _vec3(env.tgt_vel),
            "est": _vec3(env.est_pos),
            "pip": _vec3(env.pip_point),
            "yaw": round(float(env.own_yaw[0].item()), 4),
            "pitch": round(math.degrees(float(env.own_pitch[0].item())), 2),
            "roll": round(math.degrees(float(env.own_roll[0].item())), 2),
            "el_err": round(math.degrees(float(env.el_err[0].item())), 1),
            "az_err": round(math.degrees(float(env.az_err[0].item())), 1),
            "in_fov": in_f,
            "sep": round(float(info["sep"][0].item()), 2),
            "sigma": round(float(env.est_sigma[0].item()), 2),
            "t_eq": round(float(env.pip_t_eq[0].item()), 2),
            "belief": [1.0],
            "det": det,
            "imm_mode": imm_mode,
            "phase": phase,
            "threat": round(threat_score, 2),
            "cam_tilt": round(math.degrees(float(env.cam_mount_up[0].item())), 1),
        })
        if info["captured"][0]:
            outcome = "captured"
            break
        if info["goal_breached"][0]:
            outcome = "goal_breached"
            break

    return {
        "scenario": scenario,
        "method": method,
        "outcome": outcome,
        "fov_keep_pct": round(100.0 * fov_c / max(1, steps_c), 1),
        "det_rate_pct": round(100.0 * det_c / max(1, steps_c), 1),
        "detector_model": "DEIM-HardMined (3.72M)",
        "mean_infer_ms": round(float(np.mean(infer_times)) if infer_times else 0.0, 1),
        "min_sep_m": round(min(f["sep"] for f in frames), 2),
        "launch_pad": [round(float(v), 2) for v in pad_pos.tolist()],
        "scramble_step": scramble_step,
        "goals": [[0.0, 0.0, 12.0]],
        "true_goal_idx": 0,
        "decoy_goal_idx": 0,
        "feint_switch_step": -1,
        "obstacles": [],
        "fov_v_deg": round(math.degrees(float(env.fov_v_half[0].item())), 1),
        "fov_h_deg": 52.0,
        "cam_mount_up_deg": 15.0,
        "wind_vec": _vec3(env.wind_vec),
        "dt": env.DT,
        "frames": frames,
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_file(self, path: Path):
        if not path.exists() or not path.is_file():
            self.send_response(404)
            self.end_headers()
            return
        mime, _ = mimetypes.guess_type(str(path))
        if path.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif path.suffix == ".html":
            mime = "text/html; charset=utf-8"
        elif path.suffix == ".css":
            mime = "text/css; charset=utf-8"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache" if path.suffix in (".html", ".js", ".css") else "public, max-age=86400")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html")
        elif parsed.path.startswith("/static/"):
            rel = parsed.path[len("/static/"):]
            target = (STATIC_DIR / rel).resolve()
            if str(target).startswith(str(STATIC_DIR.resolve())):
                self._send_file(target)
            else:
                self.send_response(403)
                self.end_headers()
        elif parsed.path == "/api/robustness":
            rob_file = RESULTS / "robustness_sweep.json"
            if rob_file.exists():
                body = rob_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()
        elif parsed.path == "/api/simulate":
            qs = urllib.parse.parse_qs(parsed.query)
            params = {k: v[0] for k, v in qs.items()}
            payload = run_interactive_sim(params)
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/detect":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size > 0 else None
            if img is None:
                self.send_response(400)
                self.end_headers()
                return
            det = _get_detector().detect(img)
            det["img_w"] = int(img.shape[1])
            det["img_h"] = int(img.shape[0])
            det["source"] = "live_3d_fpv"
            body = json.dumps(det).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        return


def main():
    port = 8765
    server = ThreadingHTTPServer(("0.0.0.0", port), DashboardHandler)
    print(f"WebGL 3D UAV Interception Dashboard running at http://127.0.0.1:{port} (LAN/Tunnel ready on 0.0.0.0:{port})")
    server.serve_forever()


if __name__ == "__main__":
    main()
