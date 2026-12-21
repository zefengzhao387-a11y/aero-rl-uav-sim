#!/usr/bin/env python3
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
