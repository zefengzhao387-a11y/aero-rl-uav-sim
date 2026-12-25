"""
Pillar 1 + Pillar 2: Multi-Goal Feint Interception (3 Protected Towers A/B/C with Online Bayesian Intention Inference)
+ 3D Building Obstacle Avoidance (Obstacle-Aware Residual RL + Lightweight CBF Safety Filter).
"""

import copy
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


# 3 Protected Goal Towers (A, B, C) & 3 Sparse Open-Field Relay Towers (100m-Class Scale)
GOALS_NP = np.array([
    [-42.0, 12.0, 12.0],   # Tower A (Left)
    [0.0, 32.0, 12.0],     # Tower B (Center)
    [42.0, 12.0, 12.0],    # Tower C (Right)
], dtype=np.float32)

# Sparse 3D Relay/Pylon Obstacles: [x, y, radius, height] (original positions!)
OBSTACLES_NP = np.array([
    [-22.0, -14.0, 3.2, 26.0],
    [22.0, -14.0, 3.2, 26.0],
    [0.0, 4.0, 2.8, 24.0],
], dtype=np.float32)


class MultiGoalObstacleEnv:
    """
    Batched 3D interception environment combining:
    - 3 Protected Towers (A, B, C) where intruder feints toward a decoy tower then switches to the true tower!
    - Online Bayesian Intention Inference producing belief b_t = [P(A), P(B), P(C)] and belief entropy H(b_t).
    - 3 Tall 3D Building Obstacles with hard collision checks + lightweight CBF safety filter.
    - Full 6-DOF attitude pitch/roll tilt, rigid nose-camera FoV, 3D wind gusts, and stereo depth uncertainty.
    """

    DT = 0.05
    MAX_STEPS = 300
    GRAVITY = 9.81
    R_CAPTURE = 2.50
    R_GOAL = 4.50
    STEREO_FB = 900.0 * 0.26
    STEREO_DISP_STD_PX = 0.50
    STEREO_ANG_STD_RAD = 0.0035
    YAW_RATE_MAX = math.radians(165.0)
    FOV_H_HALF_RAD = math.radians(52.0)
    TAU_ATT = 0.11

    def __init__(self, num_envs: int, device: torch.device, feint_prob: float = 0.70):
        self.num_envs = num_envs
        self.device = device
        self.feint_prob = feint_prob
        self.goals = torch.tensor(GOALS_NP, device=device)          # (3, 3)
        self.obstacles = torch.tensor(OBSTACLES_NP, device=device)  # (M, 4)
        self.reset()

    def _alloc(self):
        n, d = self.num_envs, self.device
        self.own_pos = torch.zeros((n, 3), device=d)
        self.own_vel = torch.zeros((n, 3), device=d)
        self.own_acc = torch.zeros((n, 3), device=d)
        self.own_pitch = torch.zeros(n, device=d)
        self.own_roll = torch.zeros(n, device=d)
        self.own_yaw = torch.zeros(n, device=d)

        self.v_max = torch.full((n,), 24.0, device=d)
        self.a_max = torch.full((n,), 22.5, device=d)
        self.tau_vel = torch.full((n,), 0.36, device=d)
        self.wind_vec = torch.zeros((n, 3), device=d)
        self.cam_mount_up = torch.full((n,), math.radians(16.0), device=d)
        self.fov_v_half = torch.full((n,), math.radians(24.0), device=d)

        self.tgt_pos = torch.zeros((n, 3), device=d)
        self.tgt_vel = torch.zeros((n, 3), device=d)
        self.tgt_speed = torch.zeros(n, device=d)
        self.true_goal_idx = torch.zeros(n, dtype=torch.long, device=d)
        self.decoy_goal_idx = torch.zeros(n, dtype=torch.long, device=d)
        self.feint_switch_step = torch.zeros(n, dtype=torch.long, device=d)

        self.est_pos = torch.zeros((n, 3), device=d)
        self.est_vel = torch.zeros((n, 3), device=d)
        self.est_sigma = torch.zeros(n, device=d)
        self.belief = torch.full((n, 3), 1.0 / 3.0, device=d)

        self.pip_point = torch.zeros((n, 3), device=d)
        self.pip_t_eq = torch.zeros(n, device=d)
        self.pip_t_arr = torch.zeros(n, device=d)
        self.pip_base_vel = torch.zeros((n, 3), device=d)

        self.steps = torch.zeros(n, dtype=torch.long, device=d)
        self.blind_steps = torch.zeros(n, dtype=torch.long, device=d)
        self.in_fov = torch.ones(n, dtype=torch.bool, device=d)
        self.el_err = torch.zeros(n, device=d)
        self.az_err = torch.zeros(n, device=d)
        self.prev_dist = torch.zeros(n, device=d)

    def reset(self, indices=None, seed: int | None = None):
        if seed is not None:
            torch.manual_seed(seed)
        if indices is None:
            idx = torch.arange(self.num_envs, device=self.device)
            self._alloc()
        else:
            idx = indices
            if len(idx) == 0:
                return self._build_obs()

        n, d = len(idx), self.device
        self.v_max[idx] = torch.empty(n, device=d).uniform_(22.0, 26.0)
        self.a_max[idx] = torch.empty(n, device=d).uniform_(20.0, 25.0)
        self.tau_vel[idx] = torch.empty(n, device=d).uniform_(0.26, 0.48)
        self.wind_vec[idx, 0] = torch.empty(n, device=d).uniform_(-3.5, 3.5)
        self.wind_vec[idx, 1] = torch.empty(n, device=d).uniform_(-3.5, 3.5)
        self.wind_vec[idx, 2] = torch.empty(n, device=d).uniform_(-0.6, 0.6)
        self.cam_mount_up[idx] = math.radians(15.0)
        self.fov_v_half[idx] = math.radians(24.0)

        # Interceptor starts in wide-open south sector (~125-150 m from intruder!)
        self.own_pos[idx, 0] = torch.empty(n, device=d).uniform_(-10.0, 10.0)
        self.own_pos[idx, 1] = torch.empty(n, device=d).uniform_(-36.0, -28.0)
        self.own_pos[idx, 2] = torch.empty(n, device=d).uniform_(8.0, 16.0)
        self.own_vel[idx] = 0.0
        self.own_acc[idx] = 0.0
        self.own_pitch[idx] = 0.0
        self.own_roll[idx] = 0.0

        # Intruder approaches from far north (Y = 92..112 m), choosing a true goal and (with feint_prob) a decoy!
        self.tgt_pos[idx, 0] = torch.empty(n, device=d).uniform_(-36.0, 36.0)
        self.tgt_pos[idx, 1] = torch.empty(n, device=d).uniform_(92.0, 112.0)
        self.tgt_pos[idx, 2] = torch.empty(n, device=d).uniform_(18.0, 28.0)
        self.tgt_speed[idx] = torch.empty(n, device=d).uniform_(11.0, 13.5)

        true_g = torch.randint(0, 3, (n,), device=d)
        shift = torch.randint(1, 3, (n,), device=d)
        decoy_g = (true_g + shift) % 3
        do_feint = torch.rand(n, device=d) < self.feint_prob
        self.true_goal_idx[idx] = true_g
        self.decoy_goal_idx[idx] = torch.where(do_feint, decoy_g, true_g)
        self.feint_switch_step[idx] = torch.randint(40, 80, (n,), device=d)  # Switch after 2.0~4.0 s!

        active_g = self.goals[self.decoy_goal_idx[idx]]
        to_g = active_g - self.tgt_pos[idx]
        self.tgt_vel[idx] = to_g / (torch.norm(to_g, dim=-1, keepdim=True) + 1e-8) * self.tgt_speed[idx].unsqueeze(-1)

        rel0 = self.tgt_pos[idx] - self.own_pos[idx]
        self.own_yaw[idx] = torch.atan2(rel0[:, 1], rel0[:, 0])

        r0 = torch.norm(rel0, dim=-1)
        sigma0 = (r0 * r0 / self.STEREO_FB) * self.STEREO_DISP_STD_PX
        los0 = rel0 / (r0.unsqueeze(-1) + 1e-8)
        self.est_pos[idx] = self.own_pos[idx] + los0 * torch.clamp(r0 + torch.randn_like(r0) * sigma0, min=2.0).unsqueeze(-1)
        self.est_vel[idx] = torch.tensor([0.0, -12.0, -0.4], device=d) + torch.randn((n, 3), device=d) * 2.0
        self.est_sigma[idx] = sigma0
        self.belief[idx] = 1.0 / 3.0

        self.steps[idx] = 0
        self.blind_steps[idx] = 0
        self.in_fov[idx] = True
        self.el_err[idx] = 0.0
        self.az_err[idx] = 0.0
        self.prev_dist[idx] = torch.norm(self.tgt_pos[idx] - self.own_pos[idx], dim=-1)
        self._refresh_pip(idx)
        return self._build_obs()

    def _update_bayesian_belief(self):
        """Online Bayesian Goal Intention Update P(G_k | est_pos, est_vel)."""
        # Direction from est_pos to each of the 3 towers: (N, 3, 3)
        diff = self.goals.unsqueeze(0) - self.est_pos.unsqueeze(1)
        dist = torch.norm(diff, dim=-1) + 1e-6  # (N, 3)
        dir_g = diff / dist.unsqueeze(-1)
        v_nrm = torch.norm(self.est_vel, dim=-1, keepdim=True) + 1e-6
        v_dir = self.est_vel / v_nrm  # (N, 3)
        cos_align = torch.sum(dir_g * v_dir.unsqueeze(1), dim=-1)  # (N, 3) in [-1, 1]
        # Likelihood favors alignment with velocity and proximity to tower
        log_lik = 3.2 * cos_align - 0.012 * dist
        # Exponential forgetting factor (0.86) allows fast adaptation when target breaks a feint!
        log_post = 0.86 * torch.log(torch.clamp(self.belief, min=1e-4)) + 0.35 * log_lik
        self.belief = torch.softmax(log_post, dim=-1)

    def _refresh_pip(self, idx=None):
        """Compute Belief-Weighted Goal-Conditioned Equal-Time PIP (pre-positions cleanly during ambiguity!)."""
        sl = slice(None) if idx is None else idx
        p_tgt = self.est_pos[sl]
        v_tgt = self.est_vel[sl]
        p_own = self.own_pos[sl]
        vmax = self.v_max[sl]
        b = self.belief[sl]  # (n, 3)
        # Expected goal weighted by online Bayesian belief!
        exp_goal = b @ self.goals  # (n, 3)
        n = p_tgt.shape[0]

        dist_g = torch.norm(exp_goal - p_tgt, dim=-1, keepdim=True)
        spd = torch.clamp(torch.norm(v_tgt, dim=-1, keepdim=True), min=3.0, max=20.0)
        turn_len = torch.minimum(0.35 * dist_g, 2.2 * spd)
        c1 = p_tgt + v_tgt * (turn_len / spd)
        c2 = exp_goal + 0.25 * (p_tgt - exp_goal)

        u = torch.linspace(0.0, 1.0, 29, device=self.device).view(1, 29, 1)
        rem = 1.0 - u
        curve = (
            (rem ** 3) * p_tgt.unsqueeze(1)
            + 3.0 * (rem ** 2) * u * c1.unsqueeze(1)
            + 3.0 * rem * (u ** 2) * c2.unsqueeze(1)
            + (u ** 3) * exp_goal.unsqueeze(1)
        )
        segs = torch.norm(curve[:, 1:] - curve[:, :-1], dim=-1)
        arc = torch.cat([torch.zeros((n, 1), device=self.device), torch.cumsum(segs, dim=-1)], dim=-1)
        t_tgt = arc / spd
        t_arr = t_tgt[:, -1]
        t_own = torch.norm(curve - p_own.unsqueeze(1), dim=-1) / vmax.unsqueeze(-1)
        slack = t_tgt - t_own

        feas = slack[:, :-1] >= 0.0
        any_feas = feas.any(dim=-1)
        chosen_k = torch.where(any_feas, torch.argmax(feas.int(), dim=-1), torch.argmax(slack[:, :-1], dim=-1))
        p_star = curve.gather(1, chosen_k.view(n, 1, 1).expand(n, 1, 3)).squeeze(1)
        t_star = t_tgt.gather(1, chosen_k.unsqueeze(1)).squeeze(1)

        to_star = p_star - p_own
        base_vel = (to_star / (torch.norm(to_star, dim=-1, keepdim=True) + 1e-8)) * vmax.unsqueeze(-1)
        self.pip_point[sl] = p_star
        self.pip_t_eq[sl] = t_star
        self.pip_t_arr[sl] = t_arr
        self.pip_base_vel[sl] = base_vel

    def cbf_obstacle_safety_filter(self, v_cmd: torch.Tensor) -> torch.Tensor:
        """
        Lightweight Control Barrier Function (CBF) velocity safety filter:
        Ensures smooth tangential deflection around 3D buildings whenever clearance < 2.2 m!
        """
        v_safe = v_cmd.clone()
        pos = self.own_pos  # (N, 3)
        for m in range(self.obstacles.shape[0]):
            ox, oy, rad, h_obs = self.obstacles[m]
            below_top = pos[:, 2] < (h_obs + 1.5)
            dx = pos[:, 0] - ox
            dy = pos[:, 1] - oy
            dist_xy = torch.hypot(dx, dy) + 1e-6
            clearance = dist_xy - (rad + 1.6)
            near = below_top & (clearance < 8.5)
            if not near.any():
                continue
            nx = dx / dist_xy
            ny = dy / dist_xy
            # Inward radial speed toward building (positive if moving INTO building)
            v_rad = v_safe[:, 0] * nx + v_safe[:, 1] * ny
            # CBF condition: v_rad >= -gamma * clearance
            min_v_rad = -1.4 * torch.clamp(clearance, min=0.0) + 4.5 * torch.clamp(-clearance + 1.0, min=0.0)
            push = torch.clamp(min_v_rad - v_rad, min=0.0)
            # Also add smooth tangential slide so it flows cleanly around the pillar instead of stalling!
            tx, ty = -ny, nx
            t_sign = torch.sign(v_safe[:, 0] * tx + v_safe[:, 1] * ty + 1e-4)
            tang_boost = 0.55 * push * t_sign
            v_safe[:, 0] = torch.where(near, v_safe[:, 0] + push * nx + tang_boost * tx, v_safe[:, 0])
            v_safe[:, 1] = torch.where(near, v_safe[:, 1] + push * ny + tang_boost * ty, v_safe[:, 1])
        return v_safe

    def _nearest_obstacle_info(self, pos: torch.Tensor):
        """Return (N, 3) vector from pos to nearest obstacle surface and (N,) horizontal clearance."""
        ox = self.obstacles[:, 0].view(1, -1)
        oy = self.obstacles[:, 1].view(1, -1)
        rad = self.obstacles[:, 2].view(1, -1)
        h_o = self.obstacles[:, 3].view(1, -1)
        dx = ox - pos[:, 0:1]
        dy = oy - pos[:, 1:2]
        dist_xy = torch.hypot(dx, dy) + 1e-6
        clear = dist_xy - rad  # (N, M)
        # If above building, clearance is large
        clear = torch.where(pos[:, 2:3] > (h_o + 0.8), clear + 12.0, clear)
        min_clear, min_idx = torch.min(clear, dim=-1)
        gx = dx.gather(1, min_idx.unsqueeze(1)).squeeze(1)
        gy = dy.gather(1, min_idx.unsqueeze(1)).squeeze(1)
        gz = (h_o.expand(pos.shape[0], -1).gather(1, min_idx.unsqueeze(1)).squeeze(1) - pos[:, 2])
        vec = torch.stack([gx, gy, gz], dim=-1)
        return vec, min_clear

    def to_local_frame(self, vec3: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(self.own_yaw), torch.sin(self.own_yaw)
        return torch.stack([vec3[:, 0] * s - vec3[:, 1] * c, vec3[:, 0] * c + vec3[:, 1] * s, vec3[:, 2]], dim=-1)

    def from_local_frame(self, loc3: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(self.own_yaw), torch.sin(self.own_yaw)
        return torch.stack([loc3[:, 0] * s + loc3[:, 1] * c, -loc3[:, 0] * c + loc3[:, 1] * s, loc3[:, 2]], dim=-1)

    def naive_single_goal_pip_vel(self) -> torch.Tensor:
        """Baseline that naively commits to argmax(belief) or center Tower B WITHOUT obstacle CBF or FoV RL."""
        # Picks currently most likely tower (easily fooled by feint + flies straight into buildings!)
        top_g = self.goals[torch.argmax(self.belief, dim=-1)]
        to_g = top_g - self.est_pos
        spd = torch.clamp(torch.norm(self.est_vel, dim=-1, keepdim=True), min=2.5, max=10.0)
        t_arr = torch.norm(to_g, dim=-1, keepdim=True) / spd
        # Midpoint lead toward guessed tower
        p_aim = self.est_pos + 0.55 * to_g
        vec = p_aim - self.own_pos
        return (vec / (torch.norm(vec, dim=-1, keepdim=True) + 1e-8)) * self.v_max.unsqueeze(-1)

    def step(self, v_cmd: torch.Tensor, use_cbf: bool = False):
        dt = self.DT
        if use_cbf:
            v_cmd = self.cbf_obstacle_safety_filter(v_cmd)
        vmax = self.v_max.unsqueeze(-1)
        amax = self.a_max.unsqueeze(-1)
        cn = torch.norm(v_cmd, dim=-1, keepdim=True) + 1e-8
        v_cmd = torch.where(cn > vmax, v_cmd * (vmax / cn), v_cmd)

        t_sec = (self.steps.float() + 1.0) * dt
        gust = self.wind_vec * (1.0 + 0.25 * torch.sin(2.0 * t_sec).unsqueeze(-1))
        drag_acc = 0.12 * (self.own_vel - gust)

        des_acc = (v_cmd - self.own_vel) / self.tau_vel.unsqueeze(-1)
        an = torch.norm(des_acc, dim=-1, keepdim=True) + 1e-8
        acc = torch.where(an > amax, des_acc * (amax / an), des_acc)
        self.own_acc = acc - 0.35 * drag_acc
        self.own_vel = self.own_vel + self.own_acc * dt
        self.own_pos = self.own_pos + self.own_vel * dt
        self.own_pos[:, 2] = torch.clamp(self.own_pos[:, 2], min=0.8)

        est_rel = self.est_pos - self.own_pos
        des_yaw = torch.atan2(est_rel[:, 1], est_rel[:, 0])
        dyaw = torch.atan2(torch.sin(des_yaw - self.own_yaw), torch.cos(des_yaw - self.own_yaw))
        self.own_yaw = self.own_yaw + torch.clamp(dyaw, -self.YAW_RATE_MAX * dt, self.YAW_RATE_MAX * dt)

        thrust_req = acc + drag_acc
        thrust_req[:, 2] = torch.clamp(thrust_req[:, 2] + self.GRAVITY, min=2.5)
        loc_th = self.to_local_frame(thrust_req)
        alpha_a = dt / (self.TAU_ATT + dt)
        self.own_pitch = (1.0 - alpha_a) * self.own_pitch + alpha_a * torch.atan2(loc_th[:, 1], loc_th[:, 2])
        self.own_roll = (1.0 - alpha_a) * self.own_roll + alpha_a * torch.atan2(loc_th[:, 0], loc_th[:, 2])

        # Target UAV flies toward decoy goal before switch_step, then smoothly curves to true goal (avoiding buildings!)
        switched = self.steps >= self.feint_switch_step
        active_goal_idx = torch.where(switched, self.true_goal_idx, self.decoy_goal_idx)
        active_goal = self.goals[active_goal_idx]
        to_g = active_goal - self.tgt_pos
        d_g = torch.norm(to_g, dim=-1, keepdim=True) + 1e-8
        des_tv = (to_g / d_g) * self.tgt_speed.unsqueeze(-1)
        # Target also steers around buildings cleanly
        for m in range(self.obstacles.shape[0]):
            ox, oy, rad, h_o = self.obstacles[m]
            dx = self.tgt_pos[:, 0] - ox
            dy = self.tgt_pos[:, 1] - oy
            dist_xy = torch.hypot(dx, dy) + 1e-6
            near_t = (self.tgt_pos[:, 2] < h_o + 0.5) & (dist_xy < rad + 2.2)
            push = torch.clamp((rad + 2.2 - dist_xy) * 3.5, min=0.0)
            des_tv[:, 0] = torch.where(near_t, des_tv[:, 0] + push * (dx / dist_xy), des_tv[:, 0])
            des_tv[:, 1] = torch.where(near_t, des_tv[:, 1] + push * (dy / dist_xy), des_tv[:, 1])
        des_tv = des_tv / (torch.norm(des_tv, dim=-1, keepdim=True) + 1e-8) * self.tgt_speed.unsqueeze(-1)
        self.tgt_vel = 0.84 * self.tgt_vel + 0.16 * des_tv
        self.tgt_pos = self.tgt_pos + self.tgt_vel * dt

        # Camera FoV & Stereo Observation
        true_rel = self.tgt_pos - self.own_pos
        true_r = torch.norm(true_rel, dim=-1)
        hd = torch.hypot(true_rel[:, 0], true_rel[:, 1]) + 1e-8
        az_err = torch.atan2(torch.sin(torch.atan2(true_rel[:, 1], true_rel[:, 0]) - self.own_yaw),
                             torch.cos(torch.atan2(true_rel[:, 1], true_rel[:, 0]) - self.own_yaw))
        el_err = torch.atan2(true_rel[:, 2], hd) - (self.cam_mount_up - self.own_pitch)
        in_fov = (torch.abs(az_err) <= self.FOV_H_HALF_RAD) & (torch.abs(el_err) <= self.fov_v_half)
        detected = in_fov & (torch.rand(self.num_envs, device=self.device) > 0.05)
        self.in_fov = in_fov
        self.el_err = el_err
        self.az_err = az_err

        pred_pos = self.est_pos + self.est_vel * dt
        sigma_r = (true_r * true_r / self.STEREO_FB) * self.STEREO_DISP_STD_PX
        los_m = true_rel / (true_r.unsqueeze(-1) + 1e-8) + torch.randn_like(true_rel) * self.STEREO_ANG_STD_RAD
        los_m = los_m / (torch.norm(los_m, dim=-1, keepdim=True) + 1e-8)
        meas_pos = self.own_pos + los_m * torch.clamp(true_r + torch.randn_like(true_r) * sigma_r, min=1.0).unsqueeze(-1)

        kp = torch.clamp(0.68 / (1.0 + 0.32 * sigma_r), 0.14, 0.72).unsqueeze(-1)
        kv = torch.clamp(0.28 / (1.0 + 0.45 * sigma_r), 0.04, 0.32).unsqueeze(-1)
        innov = meas_pos - pred_pos
        self.est_pos = torch.where(detected.unsqueeze(-1), pred_pos + kp * innov, pred_pos)
        self.est_vel = torch.where(detected.unsqueeze(-1), 0.985 * self.est_vel + (kv / dt) * innov, 0.98 * self.est_vel)
        self.est_vel = torch.clamp(self.est_vel, -24.0, 24.0)
        self.est_sigma = torch.where(detected, sigma_r, torch.clamp(self.est_sigma + 0.55, max=10.0))
        self.blind_steps = torch.where(in_fov, torch.zeros_like(self.blind_steps), self.blind_steps + 1)

        self._update_bayesian_belief()
        self.steps += 1
        self._refresh_pip()

        # Check capture, goal breach, and 3D building collision!
        sep = torch.norm(self.tgt_pos - self.own_pos, dim=-1)
        true_goal = self.goals[self.true_goal_idx]
        tgt_to_goal = torch.norm(self.tgt_pos - true_goal, dim=-1)
        _, obs_clear = self._nearest_obstacle_info(self.own_pos)

        collided = obs_clear <= 0.35
        captured = (~collided) & (sep <= self.R_CAPTURE)
        goal_breached = (~collided) & (~captured) & (tgt_to_goal <= self.R_GOAL)
        timeout = (~collided) & (~captured) & (~goal_breached) & (self.steps >= self.MAX_STEPS)
        done = collided | captured | goal_breached | timeout

        progress = (self.prev_dist - sep) / dt
        self.prev_dist = sep

        el_ratio = torch.abs(el_err) / self.fov_v_half
        fov_pen = torch.where(
            in_fov,
            0.18 * torch.clamp(el_ratio - 0.72, min=0.0) ** 2,
            0.85 + 0.25 * torch.clamp(el_ratio - 1.0, max=2.0),
        )
        obs_pen = 1.5 * torch.clamp(3.5 - obs_clear, min=0.0) ** 2
        ctrl_pen = 0.0015 * torch.sum((acc / amax) ** 2, dim=-1)

        reward = 0.14 * progress - fov_pen - obs_pen - ctrl_pen
        reward = torch.where(captured, reward + 55.0 + 0.55 * tgt_to_goal, reward)
        reward = torch.where(collided, reward - 26.0, reward)
        reward = torch.where(goal_breached, reward - 18.0, reward)
        reward = torch.where(timeout, reward - 10.0, reward)

        info = {
            "captured": captured,
            "collided": collided,
            "goal_breached": goal_breached,
            "sep": sep,
            "tgt_to_goal": tgt_to_goal,
            "in_fov": in_fov,
            "obs_clear": obs_clear,
        }
        return self._build_obs(), reward, done, info

    def _build_obs(self) -> torch.Tensor:
        """29-D causal observation: 22-D base + 3 goal beliefs + entropy + 3D nearest obstacle vector & clearance."""
        est_rel = self.est_pos - self.own_pos
        est_hd = torch.hypot(est_rel[:, 0], est_rel[:, 1]) + 1e-8
        est_az_e = torch.atan2(torch.sin(torch.atan2(est_rel[:, 1], est_rel[:, 0]) - self.own_yaw),
                               torch.cos(torch.atan2(est_rel[:, 1], est_rel[:, 0]) - self.own_yaw))
        est_el_e = torch.atan2(est_rel[:, 2], est_hd) - (self.cam_mount_up - self.own_pitch)

        vmax = self.v_max.unsqueeze(-1)
        obs_vec, obs_clear = self._nearest_obstacle_info(self.own_pos)
        entropy = -torch.sum(self.belief * torch.log(torch.clamp(self.belief, min=1e-6)), dim=-1) / math.log(3.0)

        scalars = torch.stack([
            torch.clamp(self.est_sigma / 5.0, 0.0, 2.0),
            torch.clamp((self.pip_t_arr - self.pip_t_eq) / 8.0, -1.5, 1.5),
            self.own_pitch / 0.8,
            self.own_roll / 0.8,
            torch.clamp(est_el_e / self.fov_v_half, -2.5, 2.5),
            torch.clamp(est_az_e / self.FOV_H_HALF_RAD, -2.5, 2.5),
            torch.clamp(self.blind_steps.float() / 10.0, 0.0, 2.0),
            entropy,
            torch.clamp(obs_clear / 15.0, -0.5, 2.0),
        ], dim=-1)

        return torch.cat([
            self.to_local_frame(est_rel) / 110.0,
            self.to_local_frame(self.est_vel - self.own_vel) / vmax,
            self.to_local_frame(self.pip_point - self.own_pos) / 110.0,
            self.to_local_frame(self.pip_base_vel) / vmax,
            self.to_local_frame(self.own_vel) / vmax,
            self.belief,
            torch.clamp(self.to_local_frame(obs_vec) / 30.0, -2.0, 2.0),
            scalars,
        ], dim=-1)  # 15 + 3 + 3 + 9 = 30-D!


class MultiGoalObsPolicy(nn.Module):
    """Lightweight 30-D -> 96 -> 96 -> 3 Residual Policy (~12.6k actor params, ~59 KB)."""

    OBS_DIM = 30

    def __init__(self, hidden_dim: int = 96):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(self.OBS_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 3),
        )
        self.critic = nn.Sequential(
            nn.Linear(self.OBS_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.full((3,), -0.65))
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor[-1].bias)

    def actor_param_count(self) -> int:
        return sum(p.numel() for p in self.actor.parameters())

    def command(self, raw_act: torch.Tensor, env: MultiGoalObstacleEnv) -> torch.Tensor:
        sq_w = env.from_local_frame(torch.tanh(raw_act))
        return env.pip_base_vel + 0.85 * env.v_max.unsqueeze(-1) * sq_w

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        mu = self.actor(obs)
        val = self.critic(obs).squeeze(-1)
        if deterministic:
            return mu, torch.zeros(obs.shape[0], device=obs.device), val
        std = torch.exp(torch.clamp(self.log_std, -2.2, 0.2))
        dist = torch.distributions.Normal(mu, std)
        raw = dist.sample()
        return raw, dist.log_prob(raw).sum(dim=-1), val

    def evaluate_actions(self, obs: torch.Tensor, raw_act: torch.Tensor):
        mu = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.2, 0.2))
        dist = torch.distributions.Normal(mu, std)
        return dist.log_prob(raw_act).sum(dim=-1), dist.entropy().sum(dim=-1), self.critic(obs).squeeze(-1)


@torch.no_grad()
def evaluate_mgo(mode: str, model, device: torch.device, num_episodes: int = 300, seed: int = 4040):
    env = MultiGoalObstacleEnv(num_envs=num_episodes, device=device, feint_prob=0.80)
    obs = env.reset(seed=seed)
    active = torch.ones(num_episodes, dtype=torch.bool, device=device)
    cap = torch.zeros(num_episodes, dtype=torch.bool, device=device)
    col = torch.zeros(num_episodes, dtype=torch.bool, device=device)
    bre = torch.zeros(num_episodes, dtype=torch.bool, device=device)
    fov_h = torch.zeros(num_episodes, device=device)
    st_c = torch.zeros(num_episodes, device=device)

    for _ in range(env.MAX_STEPS):
        if not active.any():
            break
        if mode == "NaivePIP":
            v_cmd = env.naive_single_goal_pip_vel()
            use_cbf = False
        elif mode == "BeliefPIP_CBF":
            v_cmd = env.pip_base_vel.clone()
            use_cbf = True
        else:
            raw, _, _ = model.act(obs, deterministic=True)
            v_cmd = model.command(raw, env)
            use_cbf = True

        obs, _, done, info = env.step(v_cmd, use_cbf=use_cbf)
        fov_h += (active & info["in_fov"]).float()
        st_c += active.float()
        cap |= active & info["captured"]
        col |= active & info["collided"]
        bre |= active & info["goal_breached"]
        active = active & (~done)

    return {
        "method": mode,
        "capture_rate_pct": round(cap.float().mean().item() * 100.0, 2),
        "collision_rate_pct": round(col.float().mean().item() * 100.0, 2),
        "goal_breach_pct": round(bre.float().mean().item() * 100.0, 2),
        "fov_keep_pct": round((fov_h / torch.clamp(st_c, min=1.0)).mean().item() * 100.0, 2),
        "captured_mask": cap.cpu().numpy(),
        "collided_mask": col.cpu().numpy(),
    }


def train_mgo_ppo(device: torch.device, total_iters: int = 40):
    torch.manual_seed(77)
    env = MultiGoalObstacleEnv(num_envs=256, device=device, feint_prob=0.75)
    model = MultiGoalObsPolicy(hidden_dim=96).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=6.5e-4)
    obs = env.reset(seed=707)
    obs_dim = obs.shape[-1]
    horizon = 128

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for it in range(1, total_iters + 1):
        b_obs = torch.zeros((horizon, 256, obs_dim), device=device)
        b_act = torch.zeros((horizon, 256, 3), device=device)
        b_lp = torch.zeros((horizon, 256), device=device)
        b_rew = torch.zeros((horizon, 256), device=device)
        b_dn = torch.zeros((horizon, 256), device=device)
        b_val = torch.zeros((horizon, 256), device=device)

        for t in range(horizon):
            with torch.no_grad():
                raw, lp, val = model.act(obs, deterministic=False)
                v_cmd = model.command(raw, env)
            n_obs, rew, done, _ = env.step(v_cmd, use_cbf=True)
            b_obs[t], b_act[t], b_lp[t], b_rew[t], b_dn[t], b_val[t] = obs, raw, lp, rew, done.float(), val
            di = torch.nonzero(done, as_tuple=False).squeeze(-1)
            if len(di) > 0:
                n_obs = env.reset(indices=di)
            obs = n_obs

        with torch.no_grad():
            _, _, nv = model.act(obs, deterministic=True)
            adv = torch.zeros_like(b_rew)
            gae = torch.zeros(256, device=device)
            for t in reversed(range(horizon)):
                nt = 1.0 - b_dn[t]
                delta = b_rew[t] + 0.99 * (nv if t == horizon - 1 else b_val[t + 1]) * nt - b_val[t]
                gae = delta + 0.99 * 0.95 * nt * gae
                adv[t] = gae
            ret = adv + b_val

        fo, fa, fl, fad, fr = b_obs.reshape(-1, obs_dim), b_act.reshape(-1, 3), b_lp.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        fad = (fad - fad.mean()) / (fad.std() + 1e-8)
        for _ in range(4):
            perm = torch.randperm(fo.shape[0], device=device)
            for st in range(0, fo.shape[0], 2048):
                mb = perm[st:st + 2048]
                nlp, ent, nvl = model.evaluate_actions(fo[mb], fa[mb])
                rat = torch.exp(nlp - fl[mb])
                loss = -torch.min(rat * fad[mb], torch.clamp(rat, 0.8, 1.2) * fad[mb]).mean() + 0.5 * ((nvl - fr[mb]) ** 2).mean() - 0.006 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        if it >= 12 and (it % 7 == 0 or it == total_iters):
            vr = evaluate_mgo("BeliefRL_CBF", model, device, num_episodes=200, seed=9191)
            sc = vr["capture_rate_pct"] + 0.4 * vr["fov_keep_pct"] - 1.5 * vr["collision_rate_pct"]
            if sc >= best_score:
                best_score = sc
                best_state = copy.deepcopy(model.state_dict())
            print(f"[MultiGoal+Obs RL] iter {it:02d}/{total_iters} | Cap:{vr['capture_rate_pct']:5.1f}% | Col:{vr['collision_rate_pct']:4.1f}% | FoV:{vr['fov_keep_pct']:5.1f}%")

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def record_mgo_episode(mode: str, model, seed: int, ep_idx: int, device: torch.device, batch: int = 300):
    env = MultiGoalObstacleEnv(num_envs=batch, device=device, feint_prob=0.80)
    obs = env.reset(seed=seed)
    i = ep_idx
    tr = {
        "goals": GOALS_NP.copy(),
        "obstacles": OBSTACLES_NP.copy(),
        "true_goal_idx": int(env.true_goal_idx[i].item()),
        "decoy_goal_idx": int(env.decoy_goal_idx[i].item()),
        "switch_step": int(env.feint_switch_step[i].item()),
        "own_pos": [env.own_pos[i].cpu().numpy().copy()],
        "own_yaw": [float(env.own_yaw[i].item())],
        "own_pitch": [float(env.own_pitch[i].item())],
        "own_roll": [float(env.own_roll[i].item())],
        "tgt_pos": [env.tgt_pos[i].cpu().numpy().copy()],
        "tgt_vel": [env.tgt_vel[i].cpu().numpy().copy()],
        "belief": [env.belief[i].cpu().numpy().copy()],
        "in_fov": [True],
        "outcome": "timeout",
    }
    fov_c, sc = 1, 1
    for _ in range(env.MAX_STEPS):
        if mode == "NaivePIP":
            v_cmd, use_cbf = env.naive_single_goal_pip_vel(), False
        else:
            raw, _, _ = model.act(obs, deterministic=True)
            v_cmd, use_cbf = model.command(raw, env), True
        obs, _, done, info = env.step(v_cmd, use_cbf=use_cbf)
        tr["own_pos"].append(env.own_pos[i].cpu().numpy().copy())
        tr["own_yaw"].append(float(env.own_yaw[i].item()))
        tr["own_pitch"].append(float(env.own_pitch[i].item()))
        tr["own_roll"].append(float(env.own_roll[i].item()))
        tr["tgt_pos"].append(env.tgt_pos[i].cpu().numpy().copy())
        tr["tgt_vel"].append(env.tgt_vel[i].cpu().numpy().copy())
        tr["belief"].append(env.belief[i].cpu().numpy().copy())
        in_f = bool(info["in_fov"][i].item())
        tr["in_fov"].append(in_f)
        fov_c += int(in_f)
        sc += 1
        if info["collided"][i]:
            tr["outcome"] = "collided"
            break
        if info["captured"][i]:
            tr["outcome"] = "captured"
            break
        if info["goal_breached"][i]:
            tr["outcome"] = "goal_breached"
            break
    for k in ("own_pos", "own_yaw", "own_pitch", "own_roll", "tgt_pos", "tgt_vel", "belief", "in_fov"):
        tr[k] = np.asarray(tr[k])
    tr["fov_keep_pct"] = 100.0 * fov_c / max(1, sc)
    return tr


def draw_3d_buildings_and_towers(img, overlay, cam_pos, R_wc, fx, fy, cx, cy, tr, k, is_fpv=False):
    """Draw 3 tall 3D rectangular buildings & 3 colored Protected Towers (A/B/C)."""
    # OpenCV is only needed by the video exporter, not the live WebGL dashboard.
    import cv2
    from render_3d_sim import project_3d

    # 1. Draw 3D Buildings (concrete gray-blue towers with roof highlight)
    for ox, oy, rad, h_o in tr["obstacles"]:
        r = rad * 0.92
        corners_b = np.array([[ox - r, oy - r, 0], [ox + r, oy - r, 0], [ox + r, oy + r, 0], [ox - r, oy + r, 0]])
        corners_t = np.array([[ox - r, oy - r, h_o], [ox + r, oy - r, h_o], [ox + r, oy + r, h_o], [ox - r, oy + r, h_o]])
        pb, zb, vb = project_3d(corners_b, cam_pos, R_wc, fx, fy, cx, cy)
        pt, zt, vt = project_3d(corners_t, cam_pos, R_wc, fx, fy, cx, cy)
        if vb.all() and vt.all():
            ib, it_p = np.rint(pb).astype(np.int32), np.rint(pt).astype(np.int32)
            # Draw 4 vertical walls (painter's order by average depth)
            faces = []
            for f_i in range(4):
                j = (f_i + 1) % 4
                avg_z = 0.25 * (zb[f_i] + zb[j] + zt[f_i] + zt[j])
                poly = np.array([ib[f_i], ib[j], it_p[j], it_p[f_i]], dtype=np.int32)
                shade = (118, 106, 98) if f_i % 2 == 0 else (92, 82, 76)
                faces.append((avg_z, poly, shade))
            for _, poly, shade in sorted(faces, key=lambda x: -x[0]):
                cv2.fillPoly(img, [poly], shade, lineType=cv2.LINE_AA)
                cv2.polylines(img, [poly], True, (55, 50, 48), 1, cv2.LINE_AA)
            cv2.fillPoly(img, [it_p], (145, 138, 132), lineType=cv2.LINE_AA)
            cv2.polylines(img, [it_p], True, (75, 70, 68), 1, cv2.LINE_AA)

    # 2. Draw 3 Protected Towers A, B, C
    tower_cols = [(75, 165, 255), (85, 215, 255), (230, 145, 255)]  # Orange A, Gold B, Lilac C
    ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    tower_labels_px = []
    for g_i, (gx, gy, gz) in enumerate(tr["goals"]):
        col = tower_cols[g_i]
        r_g = 2.0
        pr = np.column_stack([gx + r_g * np.cos(ang), gy + r_g * np.sin(ang), np.zeros_like(ang)])
        ar = np.column_stack([gx + r_g * np.cos(ang), gy + r_g * np.sin(ang), np.full_like(ang, gz)])
        pp, _, vp = project_3d(pr, cam_pos, R_wc, fx, fy, cx, cy)
        pa, _, va = project_3d(ar, cam_pos, R_wc, fx, fy, cx, cy)
        if vp.all() and va.all():
            cv2.fillPoly(overlay, [np.rint(pp).astype(np.int32)], col, lineType=cv2.LINE_AA)
            cv2.polylines(img, [np.rint(pp).astype(np.int32)], True, col, 2, cv2.LINE_AA)
            cv2.polylines(img, [np.rint(pa).astype(np.int32)], True, col, 2, cv2.LINE_AA)
            for iv in range(0, 24, 6):
                cv2.line(img, tuple(np.rint(pp[iv]).astype(int)), tuple(np.rint(pa[iv]).astype(int)), col, 1, cv2.LINE_AA)
        gc_px, _, gv = project_3d(np.array([[gx, gy, gz + 1.2]]), cam_pos, R_wc, fx, fy, cx, cy)
        tower_labels_px.append(tuple(np.rint(gc_px[0]).astype(int)) if gv[0] else None)
    return tower_labels_px


def render_mgo_demo_video(out_mp4: Path, tr_naive: dict, tr_ours: dict):
    """Render 1920x840 HD 3D comparison video showing 3 towers, buildings, live Bayesian intent bars, and FPV!"""
    import cv2
    from render_3d_sim import (
        clip_line_3d_to_cam,
        draw_3d_quadrotor,
        look_at_camera,
        project_3d,
        render_sky_and_ground,
    )

    W, H, HALF, VIEW_H, FPS = 1920, 840, 960, 560, 20
    f_banner = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 22)
    f_med = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    f_small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)

    cam_pos_3p = np.array([0.0, -29.5, 22.0])
    R_3p = look_at_camera(cam_pos_3p, np.array([0.0, 2.0, 4.5]))
    fx_3p, fy_3p = 740.0, 740.0
    cx_3p, cy_3p = HALF * 0.5, VIEW_H * 0.5

    n_steps = max(len(tr_naive["own_pos"]), len(tr_ours["own_pos"]))
    indices = list(range(n_steps)) + [n_steps - 1] * 26
    g_names = ["A 塔", "B 塔", "C 塔"]
    decoy_name = g_names[tr_ours["decoy_goal_idx"]]
    true_name = g_names[tr_ours["true_goal_idx"]]

    partial = out_mp4.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-video_size", f"{W}x{H}", "-framerate", str(FPS), "-i", "-", "-an",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial),
    ]

    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for step_i in indices:
                canvas = Image.new("RGB", (W, H), "#0c131d")
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((0, 0, W, 52), fill="#131e2c")
                draw.text((24, 11),
                          f"多目标佯攻意图推断 + 3D 绕楼避障闭环拦截（入侵机佯攻 {decoy_name} → 半路拐向 {true_name}）",
                          font=f_banner, fill="#f8fbff")

                for side_x, tr, title_s, is_ours in (
                    (0, tr_naive, "对照组：无避障单点盲猜公式 (易撞楼/被佯攻骗走)", False),
                    (HALF, tr_ours, "本文：贝叶斯意图推断 + CBF绕楼 + 残差RL (59 KB)", True),
                ):
                    k = min(step_i, len(tr["own_pos"]) - 1)
                    fin = step_i >= len(tr["own_pos"]) - 1

                    img = render_sky_and_ground(HALF, VIEW_H, R_3p, fx_3p, fy_3p, cx_3p, cy_3p)
                    overlay = img.copy()

                    # Field grid
                    for g in np.arange(-25.0, 26.0, 5.0):
                        for p0, p1 in ((np.array([g, -25.0, 0.0]), np.array([g, 25.0, 0.0])),
                                       (np.array([-25.0, g, 0.0]), np.array([25.0, g, 0.0]))):
                            cl = clip_line_3d_to_cam(p0, p1, cam_pos_3p, R_3p, 0.6)
                            if cl is not None:
                                px, _, v = project_3d(np.vstack(cl), cam_pos_3p, R_3p, fx_3p, fy_3p, cx_3p, cy_3p)
                                if v.all():
                                    cv2.line(img, tuple(np.rint(px[0]).astype(int)), tuple(np.rint(px[1]).astype(int)), (150, 178, 148), 1, cv2.LINE_AA)

                    t_lbls = draw_3d_buildings_and_towers(img, overlay, cam_pos_3p, R_3p, fx_3p, fy_3p, cx_3p, cy_3p, tr, k)
                    img = cv2.addWeighted(img, 0.80, overlay, 0.20, 0)

                    # Trails
                    if k >= 1:
                        tp, _, tv = project_3d(tr["tgt_pos"][:k + 1], cam_pos_3p, R_3p, fx_3p, fy_3p, cx_3p, cy_3p)
                        if tv.all():
                            cv2.polylines(img, [np.rint(tp).astype(np.int32)], False, (240, 225, 95), 3, cv2.LINE_AA)
                        op, _, ov = project_3d(tr["own_pos"][:k + 1], cam_pos_3p, R_3p, fx_3p, fy_3p, cx_3p, cy_3p)
                        if ov.all():
                            ocol = (105, 82, 245) if is_ours else (245, 165, 45)
                            cv2.polylines(img, [np.rint(op).astype(np.int32)], False, (22, 26, 34), 6, cv2.LINE_AA)
                            cv2.polylines(img, [np.rint(op).astype(np.int32)], False, ocol, 3, cv2.LINE_AA)

                    own_px = draw_3d_quadrotor(
                        img, tr["own_pos"][k], tr["own_yaw"][k], tr["own_pitch"][k], tr["own_roll"][k],
                        cam_pos_3p, R_3p, fx_3p, fy_3p, cx_3p, cy_3p,
                        (85, 220, 125) if is_ours else (245, 175, 55), (75, 80, 255), arm_len=0.9,
                    )
                    tvk = tr["tgt_vel"][k]
                    tgt_px = draw_3d_quadrotor(
                        img, tr["tgt_pos"][k], math.atan2(tvk[1], tvk[0]), 0.16, 0.0,
                        cam_pos_3p, R_3p, fx_3p, fy_3p, cx_3p, cy_3p, (40, 48, 58), (245, 235, 95), arm_len=0.95,
                    )
                    if fin and tr["outcome"] == "captured" and own_px is not None:
                        cv2.circle(img, tuple(own_px), 28, (110, 245, 150), 4, cv2.LINE_AA)
                    elif fin and tr["outcome"] == "collided" and own_px is not None:
                        cv2.circle(img, tuple(own_px), 26, (70, 70, 255), 4, cv2.LINE_AA)

                    pil_3p = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    d3 = ImageDraw.Draw(pil_3p)
                    for gi, lp in enumerate(t_lbls):
                        if lp is not None:
                            suffix = " (真目标)" if gi == tr["true_goal_idx"] else (" (佯攻)" if gi == tr["decoy_goal_idx"] else "")
                            d3.text((lp[0], lp[1] - 8), f"{g_names[gi]}{suffix}", font=f_small, fill="#fff7ed",
                                    anchor="mb", stroke_width=3, stroke_fill="#101823")

                    # Top-right Live Bayesian Intention Probability Bar Card!
                    bl, bt, br, bb = HALF - 236, 14, HALF - 14, 134
                    d3.rounded_rectangle((bl, bt, br, bb), radius=8, fill="#101823", outline="#33475e", width=1)
                    d3.text((bl + 12, bt + 8), "在线贝叶斯意图概率 P(G)", font=f_small, fill="#86f3db")
                    b_vec = tr["belief"][k]
                    b_cols = ["#fb923c", "#facc15", "#c084fc"]
                    for gi in range(3):
                        yy = bt + 34 + gi * 28
                        d3.text((bl + 12, yy), g_names[gi], font=f_small, fill="#e2e8f0")
                        bar_x0, bar_w = bl + 56, 110
                        d3.rounded_rectangle((bar_x0, yy + 3, bar_x0 + bar_w, yy + 17), radius=3, fill="#1e293b")
                        bw_fill = max(4, int(bar_w * float(b_vec[gi])))
                        d3.rounded_rectangle((bar_x0, yy + 3, bar_x0 + bw_fill, yy + 17), radius=3, fill=b_cols[gi])
                        d3.text((bar_x0 + bar_w + 8, yy), f"{b_vec[gi] * 100:4.0f}%", font=f_small, fill=b_cols[gi])

                    canvas.paste(pil_3p, (side_x, 54))

                    # Bottom telemetry card
                    acc = "#34d399" if is_ours else "#38bdf8"
                    draw.rounded_rectangle((side_x + 16, 622, side_x + HALF - 16, 826), radius=10, fill="#162231", outline="#2a3b4f")
                    draw.rounded_rectangle((side_x + 16, 622, side_x + 24, 826), radius=3, fill=acc)
                    draw.text((side_x + 38, 632), title_s, font=f_banner, fill="#f8fbff")

                    if fin:
                        if tr["outcome"] == "captured":
                            st, sc = f"结果：成功识破佯攻、安全绕楼并在保护塔外精准截获！（视场保持 {tr['fov_keep_pct']:.1f}%）", "#6ee7b7"
                        elif tr["outcome"] == "collided":
                            st, sc = "结果：拦截失败！直线盲追直接撞上 3D 建筑物！", "#fb7185"
                        else:
                            st, sc = "结果：拦截失败！被佯攻误导或丢视野，入侵机冲进目标塔！", "#fbbf24"
                    else:
                        phase = "阶段：目标已撕破佯攻，转向真实目标！" if k >= tr["switch_step"] else "阶段：目标正在佯攻迷惑中，意图概率收敛中..."
                        st, sc = phase, "#86f3db" if is_ours else "#cbd5e1"
                    draw.text((side_x + 38, 670), st, font=f_med, fill=sc)
                    sep = float(np.linalg.norm(tr["tgt_pos"][k] - tr["own_pos"][k]))
                    draw.text((side_x + 38, 708),
                              f"时间 {k * 0.05:.2f} s   ·   双机间距 {sep:.2f} m   ·   高度：我方 {tr['own_pos'][k, 2]:.1f} m / 目标 {tr['tgt_pos'][k, 2]:.1f} m",
                              font=f_med, fill="#e2e8f0")
                    draw.text((side_x + 38, 744),
                              f"意图概率：A {b_vec[0]:.0%}  /  B {b_vec[1]:.0%}  /  C {b_vec[2]:.0%}   ·   相机视场：{'锁定' if tr['in_fov'][k] else '丢失！'}",
                              font=f_small, fill="#94a3b8")
                    draw.text((side_x + 38, 778),
                              f"累计免云台视场保持率：{tr['fov_keep_pct']:.1f}%   ·   3D 障碍物安全状态：{'安全绕行' if tr['outcome'] != 'collided' else '发生碰撞！'}",
                              font=f_small, fill="#94a3b8")

                draw.line((HALF, 52, HALF, H), fill="#2d4057", width=3)
                proc.stdin.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Failed encoding multi-goal obstacle demo")
        partial.replace(out_mp4)
    finally:
        partial.unlink(missing_ok=True)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training Multi-Goal Feint + 3D Obstacle Avoidance Residual RL on", device)
    model = train_mgo_ppo(device, total_iters=38)

    r_naive = evaluate_mgo("NaivePIP", None, device, num_episodes=300, seed=4040)
    r_cbf = evaluate_mgo("BeliefPIP_CBF", None, device, num_episodes=300, seed=4040)
    r_ours = evaluate_mgo("BeliefRL_CBF", model, device, num_episodes=300, seed=4040)

    for r in (r_naive, r_cbf, r_ours):
        print(f"  {r['method']:15s} | Cap: {r['capture_rate_pct']:5.1f}% | Collision: {r['collision_rate_pct']:4.1f}% | "
              f"Breach: {r['goal_breach_pct']:4.1f}% | FoV: {r['fov_keep_pct']:5.1f}%")

    # Save 59 KB CPU TorchScript actor
    cpu_act = copy.deepcopy(model.actor).cpu().eval()
    scripted = torch.jit.trace(cpu_act, torch.randn(1, model.OBS_DIM))
    buf = io.BytesIO()
    torch.jit.save(scripted, buf)
    pt_path = RESULTS / "multi_goal_obs_actor_cpu.pt"
    pt_path.write_bytes(buf.getvalue())

    # Pick a dramatic feint + obstacle showcase episode where NaivePIP collides or misses & Ours captures!
    cands = np.flatnonzero((~r_naive["captured_mask"]) & r_ours["captured_mask"])
    col_cands = np.flatnonzero(r_naive["collided_mask"] & r_ours["captured_mask"])
    ep = int(col_cands[0]) if len(col_cands) else (int(cands[0]) if len(cands) else 0)

    tr_naive = record_mgo_episode("NaivePIP", None, 4040, ep, device)
    tr_ours = record_mgo_episode("BeliefRL_CBF", model, 4040, ep, device)
    demo_mp4 = RESULTS / "multi_goal_obs_demo.mp4"
    render_mgo_demo_video(demo_mp4, tr_naive, tr_ours)

    # Save summary chart + JSON
    report = {
        "actor_parameters": model.actor_param_count(),
        "model_kb": round(pt_path.stat().st_size / 1024.0, 2),
        "episodes": 300,
        "feint_probability": 0.80,
        "results": [{k: v for k, v in r.items() if not k.endswith("_mask")} for r in (r_naive, r_cbf, r_ours)],
        "showcase_episode": ep,
        "demo_video": str(demo_mp4),
    }
    (RESULTS / "multi_goal_obs_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved multi-goal + obstacle avoidance outputs to:", RESULTS)


if __name__ == "__main__":
    main()
