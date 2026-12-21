"""
Pillar 4:
1) Export 56~59 KB Residual RL policies to ONNX (if onnx installed) + TorchScript + ROS 2 / PX4 Offboard deployment template for Jetson Orin Nano Super 8GB.
2) Run vectorized Wind (0..6 m/s) and Stereo Noise (0.5x..2.5x) Robustness Stress-Test Sweep comparing ResidualRL vs PIP vs APN.
Saves:
  - results/robustness_sweep.json
  - results/robustness_stress_test.png
  - jetson_deploy/px4_offboard_rl_node.py
  - jetson_deploy/README_JETSON.md
  - jetson_deploy/*.onnx (if onnx available) and *.pt
"""

import io
import json
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from env_domain_rand import DomainRandomizedInterceptEnv
from train_multi_goal_obs import MultiGoalObstacleEnv


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEPLOY = HERE / "jetson_deploy"
DEPLOY.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_ts(path: Path, device: torch.device):
    return torch.jit.load(io.BytesIO(path.read_bytes()), map_location=device).eval()


def export_jetson_package():
    gen_pt = RESULTS / "generalized_residual_actor_cpu.pt"
    mgo_pt = RESULTS / "multi_goal_obs_actor_cpu.pt"
    exported = []

    for name, src, dim in [
        ("generalized_residual_actor", gen_pt, 22),
        ("multi_goal_obs_actor", mgo_pt, 30),
    ]:
        if not src.exists():
            continue
        dst_pt = DEPLOY / f"{name}_cpu.pt"
        shutil.copy2(src, dst_pt)
        exported.append(str(dst_pt.name))

        # Attempt ONNX export via in-memory buffer (Windows non-ASCII path safe!)
        try:
            import onnx  # noqa: F401
            model = load_ts(src, torch.device("cpu"))
            dummy = torch.zeros((1, dim), dtype=torch.float32)
            buf = io.BytesIO()
            torch.onnx.export(
                model,
                dummy,
                buf,
                input_names=["obs"],
                output_names=["residual_vel_local"],
                opset_version=13,
                dynamic_axes={"obs": {0: "batch"}, "residual_vel_local": {0: "batch"}},
            )
            onnx_path = DEPLOY / f"{name}.onnx"
            onnx_path.write_bytes(buf.getvalue())
            exported.append(f"{onnx_path.name} ({onnx_path.stat().st_size / 1024:.1f} KB)")
        except Exception as e:
            exported.append(f"{name}.onnx skipped ({type(e).__name__}: {e})")

    # Write ROS 2 + PX4 Offboard C++/Python deployment node template
    node_code = '''#!/usr/bin/env python3
"""
Jetson Orin Nano Super 8GB -> PX4 Offboard Residual-RL Interception Node (ROS 2 Humble / px4_msgs).
Model footprint: ~56 KB (11.8K params), CPU/TRT inference: <0.05 ms @ 50-100 Hz.
"""

import io
import math
from pathlib import Path
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import torch
except ImportError:
    torch = None


class ResidualRLOffboardController:
    """
    Drop-in lightweight Residual RL + Equal-Time PIP velocity controller.
    Inputs:
      - own_pos, own_vel, own_yaw, own_pitch, own_roll (from PX4 VehicleLocalPosition / VehicleAttitude)
      - est_pos, est_vel, est_sigma (from onboard stereo camera EKF/IMM tracker)
      - goal_pos (protected asset 3D coordinates)
    Output:
      - v_cmd_enu: [vx, vy, vz] (m/s) -> convert to PX4 NED [vy, vx, -vz] and publish TrajectorySetpoint!
    """

    def __init__(self, model_path: str, v_max: float = 14.5, cam_mount_up_deg: float = 15.0):
        self.v_max = v_max
        self.cam_mount_up = math.radians(cam_mount_up_deg)
        p = Path(model_path)
        self.use_onnx = p.suffix == ".onnx" and ort is not None
        if self.use_onnx:
            self.sess = ort.InferenceSession(str(p), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            self.in_name = self.sess.get_inputs()[0].name
        else:
            assert torch is not None, "Install torch or onnxruntime on Jetson"
            self.ts_model = torch.jit.load(io.BytesIO(p.read_bytes()), map_location="cpu").eval()

    def infer_residual(self, obs_vec: np.ndarray) -> np.ndarray:
        x = obs_vec.astype(np.float32).reshape(1, -1)
        if self.use_onnx:
            raw = self.sess.run(None, {self.in_name: x})[0][0]
        else:
            with torch.no_grad():
                raw = self.ts_model(torch.from_numpy(x)).numpy()[0]
        return np.tanh(raw)

    @staticmethod
    def equal_time_pip(own_pos, est_pos, est_vel, goal_pos, v_max: float):
        """Closed-form dynamic equal-time intercept point (t_own == t_target)."""
        to_goal = goal_pos - est_pos
        d_goal = float(np.linalg.norm(to_goal)) + 1e-6
        tgt_spd = max(float(np.linalg.norm(est_vel)), 2.0)
        t_arr = d_goal / tgt_spd
        t_lo, t_hi = 0.05, max(0.2, t_arr)
        for _ in range(10):
            t_mid = 0.5 * (t_lo + t_hi)
            p_pred = est_pos + (to_goal / d_goal) * (tgt_spd * t_mid)
            t_own = float(np.linalg.norm(p_pred - own_pos)) / max(v_max * 0.88, 1.0)
            if t_own <= t_mid:
                t_hi = t_mid
            else:
                t_lo = t_mid
        t_eq = 0.5 * (t_lo + t_hi)
        pip = est_pos + (to_goal / d_goal) * (tgt_spd * t_eq)
        vec = pip - own_pos
        dist = float(np.linalg.norm(vec)) + 1e-6
        v_pip = (vec / dist) * min(v_max, dist / max(t_eq, 0.25))
        return v_pip, pip, t_eq

    @staticmethod
    def enu_to_px4_ned(v_enu: np.ndarray) -> np.ndarray:
        """Convert ENU [East, North, Up] velocity to PX4 Offboard NED [North, East, Down]."""
        return np.array([v_enu[1], v_enu[0], -v_enu[2]], dtype=np.float32)


if __name__ == "__main__":
    print("PX4 Offboard Residual-RL template ready. Load generalized_residual_actor.onnx or _cpu.pt on Jetson Orin Nano.")
'''
    (DEPLOY / "px4_offboard_rl_node.py").write_text(node_code, encoding="utf-8")

    readme = """# Jetson Orin Nano Super 8GB + PX4 Offboard Deployment Guide

## 1. Included Lightweight Models (~56-59 KB)
- `generalized_residual_actor_cpu.pt` / `.onnx` (22-D obs, 11,811 params, single-goal domain-randomized interception)
- `multi_goal_obs_actor_cpu.pt` / `.onnx` (30-D obs, 3-tower Bayesian intent + 3D building CBF avoidance)

## 2. Optional TensorRT FP16 Build on Jetson
```bash
/usr/src/tensorrt/bin/trtexec \\
  --onnx=generalized_residual_actor.onnx \\
  --saveEngine=generalized_residual_actor_fp16.plan \\
  --fp16
```

## 3. ROS 2 + PX4 Offboard Velocity Setpoint Pipeline
1. Subscribe `/fmu/out/vehicle_local_position` and `/fmu/out/vehicle_attitude` (PX4 `px4_msgs`).
2. Fuse onboard stereo camera detections into `(est_pos, est_vel, est_sigma)`.
3. Run `ResidualRLOffboardController.equal_time_pip(...)` + `infer_residual(obs)` at `20-50 Hz`.
4. Convert `v_cmd_enu` via `enu_to_px4_ned` and publish to `/fmu/in/trajectory_setpoint`.
"""
    (DEPLOY / "README_JETSON.md").write_text(readme, encoding="utf-8")
    return exported


@torch.no_grad()
def eval_batch(regime: str, method: str, actor, wind_mps: float, noise_scale: float, n_envs: int = 128, seed: int = 100):
    env = DomainRandomizedInterceptEnv(num_envs=n_envs, device=DEVICE, regime=regime)
    obs = env.reset(seed=seed)
    angles = torch.linspace(0, 2 * math.pi, n_envs, device=DEVICE)
    env.wind_vec[:, 0] = wind_mps * torch.cos(angles)
    env.wind_vec[:, 1] = wind_mps * torch.sin(angles)
    env.wind_vec[:, 2] = 0.0
    env.noise_scale[:] = noise_scale

    active = torch.ones(n_envs, dtype=torch.bool, device=DEVICE)
    captured = torch.zeros(n_envs, dtype=torch.bool, device=DEVICE)
    fov_steps = torch.zeros(n_envs, device=DEVICE)
    tot_steps = torch.zeros(n_envs, device=DEVICE)

    for _ in range(env.MAX_STEPS):
        if not active.any():
            break
        if method == "APN":
            v_cmd = env.baseline_pn_velocity()
        elif method == "PIP":
            v_cmd = env.pip_base_vel.clone()
        else:
            raw = actor(obs)
            v_cmd = env.pip_base_vel + 0.85 * env.v_max.unsqueeze(-1) * env.from_local_frame(torch.tanh(raw))

        obs, _, done, info = env.step(v_cmd)
        fov_steps += (info["in_fov"].float() * active.float())
        tot_steps += active.float()
        newly_cap = active & info["captured"]
        captured |= newly_cap
        active &= ~done

    cap_rate = round(100.0 * captured.float().mean().item(), 1)
    fov_keep = round(100.0 * (fov_steps / tot_steps.clamp(min=1.0)).mean().item(), 1)
    return cap_rate, fov_keep


def run_robustness_sweep():
    actor = load_ts(RESULTS / "generalized_residual_actor_cpu.pt", DEVICE)
    winds = [0.0, 1.5, 3.0, 4.5, 6.0]
    noises = [0.5, 1.0, 1.5, 2.0, 2.5]
    methods = ["ResidualRL", "PIP", "APN"]

    wind_curves = {m: {"cap": [], "fov": []} for m in methods}
    for w in winds:
        for m in methods:
            cap, fov = eval_batch("low_to_high", m, actor, wind_mps=w, noise_scale=1.0, n_envs=128, seed=200 + int(w * 10))
            wind_curves[m]["cap"].append(cap)
            wind_curves[m]["fov"].append(fov)

    noise_curves = {m: {"cap": [], "fov": []} for m in methods}
    for ns in noises:
        for m in methods:
            cap, fov = eval_batch("low_to_high", m, actor, wind_mps=2.0, noise_scale=ns, n_envs=128, seed=400 + int(ns * 10))
            noise_curves[m]["cap"].append(cap)
            noise_curves[m]["fov"].append(fov)

    data = {
        "n_episodes_per_point": 128,
        "regime": "low_to_high (Narrow FoV Stress Test)",
        "winds": winds,
        "noises": noises,
        "wind_curves": wind_curves,
        "noise_curves": noise_curves,
    }
    (RESULTS / "robustness_sweep.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    # Render publication-quality figure
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    fig.patch.set_facecolor("#0b121c")
    colors = {"ResidualRL": "#34f5c5", "PIP": "#38bdf8", "APN": "#fb7185"}
    labels = {"ResidualRL": "Ours: 56KB Residual RL", "PIP": "Baseline: Intent-PIP", "APN": "Baseline: APN"}

    for ax, xs, curves, xlabel, title in [
        (axes[0], winds, wind_curves, "3D Wind Gust Speed (m/s)", "Wind Disturbance Robustness (Capture Rate %)"),
        (axes[1], noises, noise_curves, "Stereo Depth Noise Multiplier", "Stereo Noise Robustness (FoV Keep Rate %)"),
    ]:
        ax.set_facecolor("#111b2a")
        key = "cap" if "Capture" in title else "fov"
        for m in methods:
            ax.plot(xs, curves[m][key], marker="o", linewidth=2.4, color=colors[m], label=labels[m])
        ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=10)
        ax.set_ylabel("Rate (%)", color="#cbd5e1", fontsize=10)
        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.grid(True, color="#243447", linestyle="--", alpha=0.6)
        ax.tick_params(colors="#94a3b8")
        for sp in ax.spines.values():
            sp.set_color("#2a3c52")
        ax.legend(facecolor="#0d1624", edgecolor="#2a3c52", labelcolor="#e2e8f0", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(RESULTS / "robustness_stress_test.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return data


if __name__ == "__main__":
    exp = export_jetson_package()
    print("Jetson Deploy Package:", exp)
    rob = run_robustness_sweep()
    print("Wind 6.0 m/s Capture:", {m: rob["wind_curves"][m]["cap"][-1] for m in ["ResidualRL", "PIP", "APN"]})
    print("Noise 2.5x FoV Keep:", {m: rob["noise_curves"][m]["fov"][-1] for m in ["ResidualRL", "PIP", "APN"]})
