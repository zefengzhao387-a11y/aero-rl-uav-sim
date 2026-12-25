"""
Domain-Randomized 3D Quadrotor Interception Environment (6-DOF attitude tilt, 3D wind gusts,
multi-regime altitude geometry [low-to-high / level / high-to-low], variable FoV, and stereo depth uncertainty).
"""

import math
import torch
import torch.nn as nn


class DomainRandomizedInterceptEnv:
    """
    Batched 3D quadrotor interception simulation with full Domain Randomization:
    - Randomized engagement geometry: low-to-high, level, AND high-to-low engagements.
    - Randomized 3D wind gusts affecting aerodynamic drag and true airframe pitch/roll tilt.
    - Randomized flight controller lag (tau_v), max acceleration (a_max), and max speed (v_max).
    - Randomized rigid nose-camera upward mount angle and vertical FoV (from narrow 20 deg to wide 35 deg).
    - Realistic stereo depth uncertainty sigma_z = noise_scale * (r^2 / (f*B)) * sigma_d + random dropouts.
    - 360-degree azimuth-invariant local heading observation frame (zero ground-truth leakage).
    """

    DT = 0.05
    MAX_STEPS = 280
    GRAVITY = 9.81
    R_CAPTURE = 2.40
    R_GOAL = 4.50
    STEREO_FB = 900.0 * 0.26
    STEREO_DISP_STD_PX = 0.50
    STEREO_ANG_STD_RAD = 0.0035
    YAW_RATE_MAX = math.radians(160.0)
    FOV_H_HALF_RAD = math.radians(52.0)
    TAU_ATT = 0.11

    def __init__(self, num_envs: int, device: torch.device, regime: str = "domain_rand"):
        self.num_envs = num_envs
        self.device = device
        self.regime = regime
        self.goal = torch.tensor([0.0, 0.0, 12.0], device=device).unsqueeze(0).expand(num_envs, 3)
        self.reset()

    def _alloc_buffers(self):
        n, d = self.num_envs, self.device
        self.own_pos = torch.zeros((n, 3), device=d)
        self.own_vel = torch.zeros((n, 3), device=d)
        self.own_acc = torch.zeros((n, 3), device=d)
        self.own_pitch = torch.zeros(n, device=d)
        self.own_roll = torch.zeros(n, device=d)
        self.own_yaw = torch.zeros(n, device=d)

        self.v_max = torch.full((n,), 24.0, device=d)
        self.a_max = torch.full((n,), 22.5, device=d)
        self.tau_vel = torch.full((n,), 0.38, device=d)
        self.drag_coeff = torch.full((n,), 0.12, device=d)
        self.wind_vec = torch.zeros((n, 3), device=d)
        self.cam_mount_up = torch.full((n,), math.radians(15.0), device=d)
        self.fov_v_half = torch.full((n,), math.radians(24.0), device=d)
        self.noise_scale = torch.ones(n, device=d)
        self.drop_prob = torch.full((n,), 0.05, device=d)

        self.tgt_pos = torch.zeros((n, 3), device=d)
        self.tgt_vel = torch.zeros((n, 3), device=d)
        self.tgt_speed = torch.zeros(n, device=d)
        self.tgt_weave_amp = torch.zeros(n, device=d)
        self.tgt_weave_freq = torch.zeros(n, device=d)
        self.tgt_weave_phase = torch.zeros(n, device=d)
        self.tgt_turn_bias = torch.zeros(n, device=d)

        self.est_pos = torch.zeros((n, 3), device=d)
        self.est_vel = torch.zeros((n, 3), device=d)
        self.est_sigma = torch.zeros(n, device=d)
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
            self._alloc_buffers()
        else:
            idx = indices
            if len(idx) == 0:
                return self._build_obs()

        n, d = len(idx), self.device
        reg = self.regime

        if reg == "domain_rand":
            self.v_max[idx] = torch.empty(n, device=d).uniform_(22.0, 26.0)
            self.a_max[idx] = torch.empty(n, device=d).uniform_(19.5, 25.5)
            self.tau_vel[idx] = torch.empty(n, device=d).uniform_(0.24, 0.56)
            self.drag_coeff[idx] = torch.empty(n, device=d).uniform_(0.07, 0.13)
            self.wind_vec[idx, 0] = torch.empty(n, device=d).uniform_(-4.0, 4.0)
            self.wind_vec[idx, 1] = torch.empty(n, device=d).uniform_(-4.0, 4.0)
            self.wind_vec[idx, 2] = torch.empty(n, device=d).uniform_(-0.9, 0.9)
            self.cam_mount_up[idx] = torch.empty(n, device=d).uniform_(math.radians(10.0), math.radians(22.0))
            self.fov_v_half[idx] = torch.empty(n, device=d).uniform_(math.radians(21.0), math.radians(34.0))
            self.noise_scale[idx] = torch.empty(n, device=d).uniform_(0.6, 1.8)
            self.drop_prob[idx] = torch.empty(n, device=d).uniform_(0.02, 0.10)
        elif reg == "low_to_high":
            self.v_max[idx] = 24.0
            self.a_max[idx] = 22.5
            self.tau_vel[idx] = 0.38
            self.drag_coeff[idx] = 0.10
            self.wind_vec[idx, 0] = torch.empty(n, device=d).uniform_(-2.0, 2.0)
            self.wind_vec[idx, 1] = torch.empty(n, device=d).uniform_(-2.2, 1.2)
            self.wind_vec[idx, 2] = 0.0
            self.cam_mount_up[idx] = math.radians(15.0)
            self.fov_v_half[idx] = math.radians(23.0)
            self.noise_scale[idx] = 1.0
            self.drop_prob[idx] = 0.05
        elif reg == "high_to_low":
            self.v_max[idx] = 24.0
            self.a_max[idx] = 22.5
            self.tau_vel[idx] = 0.38
            self.drag_coeff[idx] = 0.10
            self.wind_vec[idx, 0] = torch.empty(n, device=d).uniform_(-2.0, 2.0)
            self.wind_vec[idx, 1] = torch.empty(n, device=d).uniform_(-2.0, 2.0)
            self.wind_vec[idx, 2] = 0.0
            self.cam_mount_up[idx] = math.radians(14.0)
            self.fov_v_half[idx] = math.radians(24.0)
            self.noise_scale[idx] = 1.0
            self.drop_prob[idx] = 0.05
        elif reg == "strong_wind":
            self.v_max[idx] = 24.0
            self.a_max[idx] = 22.5
            self.tau_vel[idx] = 0.42
            self.drag_coeff[idx] = 0.12
            w_ang = torch.empty(n, device=d).uniform_(0.0, 2 * math.pi)
            self.wind_vec[idx, 0] = 5.2 * torch.cos(w_ang)
            self.wind_vec[idx, 1] = 5.2 * torch.sin(w_ang)
            self.wind_vec[idx, 2] = torch.empty(n, device=d).uniform_(-0.8, 0.8)
            self.cam_mount_up[idx] = math.radians(15.0)
            self.fov_v_half[idx] = math.radians(24.0)
            self.noise_scale[idx] = 1.1
            self.drop_prob[idx] = 0.05
        elif reg == "heavy_noise":
            self.v_max[idx] = 24.0
            self.a_max[idx] = 22.5
            self.tau_vel[idx] = 0.38
            self.drag_coeff[idx] = 0.10
            self.wind_vec[idx] = 0.0
            self.cam_mount_up[idx] = math.radians(15.0)
            self.fov_v_half[idx] = math.radians(24.0)
            self.noise_scale[idx] = 2.0
            self.drop_prob[idx] = 0.12
        else:
            raise ValueError(f"Unknown regime: {reg}")

        base_heading = torch.empty(n, device=d).uniform_(-math.pi, math.pi)
        own_r = torch.empty(n, device=d).uniform_(42.0, 56.0)
        self.own_pos[idx, 0] = -own_r * torch.cos(base_heading)
        self.own_pos[idx, 1] = -own_r * torch.sin(base_heading)

        tgt_az_off = torch.empty(n, device=d).uniform_(-0.75, 0.75)
        tgt_r = torch.empty(n, device=d).uniform_(60.0, 80.0)
        tgt_ang = base_heading + tgt_az_off
        self.tgt_pos[idx, 0] = tgt_r * torch.cos(tgt_ang)
        self.tgt_pos[idx, 1] = tgt_r * torch.sin(tgt_ang)

        if reg == "low_to_high":
            self.own_pos[idx, 2] = torch.empty(n, device=d).uniform_(6.0, 11.0)
            self.tgt_pos[idx, 2] = torch.empty(n, device=d).uniform_(24.0, 34.0)
        elif reg == "high_to_low":
            self.own_pos[idx, 2] = torch.empty(n, device=d).uniform_(28.0, 36.0)
            self.tgt_pos[idx, 2] = torch.empty(n, device=d).uniform_(12.0, 19.0)
        else:
            self.own_pos[idx, 2] = torch.empty(n, device=d).uniform_(6.0, 34.0)
            self.tgt_pos[idx, 2] = torch.empty(n, device=d).uniform_(12.0, 34.0)

        self.own_vel[idx] = 0.0
        self.own_acc[idx] = 0.0
        self.own_pitch[idx] = 0.0
        self.own_roll[idx] = 0.0

        self.tgt_speed[idx] = torch.empty(n, device=d).uniform_(11.0, 14.0)
        self.tgt_weave_amp[idx] = torch.empty(n, device=d).uniform_(2.8, 6.0)
        self.tgt_weave_freq[idx] = torch.empty(n, device=d).uniform_(0.6, 1.3)
        self.tgt_weave_phase[idx] = torch.empty(n, device=d).uniform_(0.0, 2 * math.pi)
        self.tgt_turn_bias[idx] = torch.empty(n, device=d).uniform_(-3.5, 3.5)

        to_goal = self.goal[idx] - self.tgt_pos[idx]
        self.tgt_vel[idx] = to_goal / (torch.norm(to_goal, dim=-1, keepdim=True) + 1e-8) * self.tgt_speed[idx].unsqueeze(-1)

        rel0 = self.tgt_pos[idx] - self.own_pos[idx]
        self.own_yaw[idx] = torch.atan2(rel0[:, 1], rel0[:, 0])

        r0 = torch.norm(rel0, dim=-1)
        sigma0 = self._stereo_depth_std(r0, idx)
        los0 = rel0 / (r0.unsqueeze(-1) + 1e-8)
        noisy_r0 = torch.clamp(r0 + torch.randn_like(r0) * sigma0, min=1.5)
        self.est_pos[idx] = self.own_pos[idx] + los0 * noisy_r0.unsqueeze(-1)
        est_to_g = self.goal[idx] - self.est_pos[idx]
        est_dir_g = est_to_g / (torch.norm(est_to_g, dim=-1, keepdim=True) + 1e-8)
        self.est_vel[idx] = est_dir_g * 12.0 + torch.randn((n, 3), device=d) * 2.5
        self.est_sigma[idx] = sigma0

        self.steps[idx] = 0
        self.blind_steps[idx] = 0
        self.in_fov[idx] = True
        self.el_err[idx] = 0.0
        self.az_err[idx] = 0.0
        self.prev_dist[idx] = torch.norm(self.tgt_pos[idx] - self.own_pos[idx], dim=-1)
        self._refresh_pip(idx)
        return self._build_obs()

    def _stereo_depth_std(self, dist: torch.Tensor, idx=None) -> torch.Tensor:
        ns = self.noise_scale if idx is None else self.noise_scale[idx]
        # Pure passive onboard stereo depth std: sigma_z = ns * (r^2 / (f * B)) * sigma_d
        return ns * (dist * dist / self.STEREO_FB) * self.STEREO_DISP_STD_PX

    def _refresh_pip(self, idx=None):
        sl = slice(None) if idx is None else idx
        p_tgt = self.est_pos[sl]
        v_tgt = self.est_vel[sl]
        p_own = self.own_pos[sl]
        goal = self.goal[sl]
        vmax = self.v_max[sl]
        n = p_tgt.shape[0]

        dist_g = torch.norm(goal - p_tgt, dim=-1, keepdim=True)
        spd = torch.clamp(torch.norm(v_tgt, dim=-1, keepdim=True), min=3.0, max=20.0)
        turn_len = torch.minimum(0.38 * dist_g, 2.2 * spd)
        c1 = p_tgt + v_tgt * (turn_len / spd)
        c2 = goal + 0.25 * (p_tgt - goal)

        u = torch.linspace(0.0, 1.0, 33, device=self.device).view(1, 33, 1)
        rem = 1.0 - u
        curve = (
            (rem ** 3) * p_tgt.unsqueeze(1)
            + 3.0 * (rem ** 2) * u * c1.unsqueeze(1)
            + 3.0 * rem * (u ** 2) * c2.unsqueeze(1)
            + (u ** 3) * goal.unsqueeze(1)
        )
        segs = torch.norm(curve[:, 1:] - curve[:, :-1], dim=-1)
        arc = torch.cat([torch.zeros((n, 1), device=self.device), torch.cumsum(segs, dim=-1)], dim=-1)
        t_tgt = arc / spd
        t_arr = t_tgt[:, -1]
        t_own = torch.norm(curve - p_own.unsqueeze(1), dim=-1) / vmax.unsqueeze(-1)
        slack = t_tgt - t_own

        feas = slack[:, :-1] >= 0.0
        any_feas = feas.any(dim=-1)
        first_k = torch.argmax(feas.int(), dim=-1)
        best_k = torch.argmax(slack[:, :-1], dim=-1)
        chosen_k = torch.where(any_feas, first_k, best_k)

        k_prev = torch.clamp(chosen_k - 1, min=0)
        gc = chosen_k.view(n, 1, 1).expand(n, 1, 3)
        gp = k_prev.view(n, 1, 1).expand(n, 1, 3)
        p_curr = curve.gather(1, gc).squeeze(1)
        p_prev = curve.gather(1, gp).squeeze(1)

        s_curr = slack.gather(1, chosen_k.unsqueeze(1)).squeeze(1)
        s_prev = slack.gather(1, k_prev.unsqueeze(1)).squeeze(1)
        t_curr = t_tgt.gather(1, chosen_k.unsqueeze(1)).squeeze(1)
        t_prev = t_tgt.gather(1, k_prev.unsqueeze(1)).squeeze(1)

        interp_mask = any_feas & (chosen_k > 0) & (s_prev < 0.0)
        alpha = torch.clamp(-s_prev / (s_curr - s_prev + 1e-8), 0.0, 1.0)
        alpha = torch.where(interp_mask, alpha, torch.ones_like(alpha))

        p_star = p_prev + alpha.unsqueeze(-1) * (p_curr - p_prev)
        t_star = t_prev + alpha * (t_curr - t_prev)
        to_star = p_star - p_own
        base_vel = (to_star / (torch.norm(to_star, dim=-1, keepdim=True) + 1e-8)) * vmax.unsqueeze(-1)

        self.pip_point[sl] = p_star
        self.pip_t_eq[sl] = t_star
        self.pip_t_arr[sl] = t_arr
        self.pip_base_vel[sl] = base_vel

    def to_local_frame(self, vec3: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(self.own_yaw), torch.sin(self.own_yaw)
        x_r = vec3[:, 0] * s - vec3[:, 1] * c
        y_f = vec3[:, 0] * c + vec3[:, 1] * s
        return torch.stack([x_r, y_f, vec3[:, 2]], dim=-1)

    def from_local_frame(self, loc3: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(self.own_yaw), torch.sin(self.own_yaw)
        wx = loc3[:, 0] * s + loc3[:, 1] * c
        wy = -loc3[:, 0] * c + loc3[:, 1] * s
        return torch.stack([wx, wy, loc3[:, 2]], dim=-1)

    def baseline_pn_velocity(self) -> torch.Tensor:
        rel_p = self.est_pos - self.own_pos
        rel_v = self.est_vel - self.own_vel
        los = rel_p / (torch.norm(rel_p, dim=-1, keepdim=True) + 1e-6)
        v_perp = rel_v - torch.sum(rel_v * los, dim=-1, keepdim=True) * los
        v_cmd = los * self.v_max.unsqueeze(-1) + 2.8 * v_perp
        nrm = torch.norm(v_cmd, dim=-1, keepdim=True) + 1e-6
        return v_cmd * (torch.clamp(nrm, max=self.v_max.unsqueeze(-1)) / nrm)

    def step(self, v_cmd: torch.Tensor):
        dt = self.DT
        vmax = self.v_max.unsqueeze(-1)
        amax = self.a_max.unsqueeze(-1)
        cn = torch.norm(v_cmd, dim=-1, keepdim=True) + 1e-8
        v_cmd = torch.where(cn > vmax, v_cmd * (vmax / cn), v_cmd)

        t_sec = (self.steps.float() + 1.0) * dt
        gust = self.wind_vec * (1.0 + 0.25 * torch.sin(2.1 * t_sec).unsqueeze(-1))
        rel_air_vel = self.own_vel - gust
        drag_acc = self.drag_coeff.unsqueeze(-1) * rel_air_vel

        desired_acc = (v_cmd - self.own_vel) / self.tau_vel.unsqueeze(-1)
        an = torch.norm(desired_acc, dim=-1, keepdim=True) + 1e-8
        acc = torch.where(an > amax, desired_acc * (amax / an), desired_acc)
        net_acc = acc - 0.35 * drag_acc
        self.own_acc = net_acc
        self.own_vel = self.own_vel + net_acc * dt
        self.own_pos = self.own_pos + self.own_vel * dt
        self.own_pos[:, 2] = torch.clamp(self.own_pos[:, 2], min=0.8)

        est_rel = self.est_pos - self.own_pos
        des_yaw = torch.atan2(est_rel[:, 1], est_rel[:, 0])
        dyaw = torch.atan2(torch.sin(des_yaw - self.own_yaw), torch.cos(des_yaw - self.own_yaw))
        self.own_yaw = self.own_yaw + torch.clamp(dyaw, -self.YAW_RATE_MAX * dt, self.YAW_RATE_MAX * dt)

        thrust_req = acc + drag_acc
        thrust_req[:, 2] = torch.clamp(thrust_req[:, 2] + self.GRAVITY, min=2.5)
        loc_thrust = self.to_local_frame(thrust_req)
        eq_pitch = torch.atan2(loc_thrust[:, 1], loc_thrust[:, 2])
        eq_roll = torch.atan2(loc_thrust[:, 0], loc_thrust[:, 2])
        alpha_a = dt / (self.TAU_ATT + dt)
        self.own_pitch = (1.0 - alpha_a) * self.own_pitch + alpha_a * eq_pitch
        self.own_roll = (1.0 - alpha_a) * self.own_roll + alpha_a * eq_roll

        to_g = self.goal - self.tgt_pos
        d_g = torch.norm(to_g, dim=-1, keepdim=True) + 1e-8
        dir_g = to_g / d_g
        perp = torch.stack([-dir_g[:, 1], dir_g[:, 0], torch.zeros_like(dir_g[:, 0])], dim=-1)
        perp = perp / (torch.norm(perp, dim=-1, keepdim=True) + 1e-8)
        taper = torch.clamp((d_g.squeeze(-1) - 6.0) / 36.0, 0.0, 1.0)
        lat_speed = taper * (
            self.tgt_turn_bias
            + self.tgt_weave_amp * torch.cos(self.tgt_weave_freq * t_sec + self.tgt_weave_phase)
        )
        raw_v = dir_g * self.tgt_speed.unsqueeze(-1) + perp * lat_speed.unsqueeze(-1)
        raw_v[:, 2] += 0.65 * taper * torch.sin(1.4 * t_sec + self.tgt_weave_phase)
        self.tgt_vel = raw_v / (torch.norm(raw_v, dim=-1, keepdim=True) + 1e-8) * self.tgt_speed.unsqueeze(-1)
        self.tgt_pos = self.tgt_pos + self.tgt_vel * dt

        true_rel = self.tgt_pos - self.own_pos
        true_r = torch.norm(true_rel, dim=-1)
        hd = torch.hypot(true_rel[:, 0], true_rel[:, 1]) + 1e-8
        true_az = torch.atan2(true_rel[:, 1], true_rel[:, 0])
        az_err = torch.atan2(torch.sin(true_az - self.own_yaw), torch.cos(true_az - self.own_yaw))
        true_el = torch.atan2(true_rel[:, 2], hd)
        cam_el = self.cam_mount_up - self.own_pitch
        el_err = true_el - cam_el

        in_fov = (torch.abs(az_err) <= self.FOV_H_HALF_RAD) & (torch.abs(el_err) <= self.fov_v_half)
        detected = in_fov & (torch.rand(self.num_envs, device=self.device) > self.drop_prob)
        self.in_fov = in_fov
        self.el_err = el_err
        self.az_err = az_err

        pred_pos = self.est_pos + self.est_vel * dt
        sigma_r = self._stereo_depth_std(true_r)
        los_true = true_rel / (true_r.unsqueeze(-1) + 1e-8)
        los_meas = los_true + torch.randn_like(los_true) * (self.noise_scale.unsqueeze(-1) * self.STEREO_ANG_STD_RAD)
        los_meas = los_meas / (torch.norm(los_meas, dim=-1, keepdim=True) + 1e-8)
        r_meas = torch.clamp(true_r + torch.randn_like(true_r) * sigma_r, min=1.0)
        meas_pos = self.own_pos + los_meas * r_meas.unsqueeze(-1)

        k_pos = torch.clamp(0.68 / (1.0 + 0.32 * sigma_r), 0.14, 0.72).unsqueeze(-1)
        k_vel = torch.clamp(0.28 / (1.0 + 0.45 * sigma_r), 0.04, 0.32).unsqueeze(-1)
        innov = meas_pos - pred_pos

        self.est_pos = torch.where(detected.unsqueeze(-1), pred_pos + k_pos * innov, pred_pos)
        self.est_vel = torch.where(
            detected.unsqueeze(-1),
            0.985 * self.est_vel + (k_vel / dt) * innov,
            0.98 * self.est_vel,
        )
        self.est_vel = torch.clamp(self.est_vel, -24.0, 24.0)
        self.est_sigma = torch.where(detected, sigma_r, torch.clamp(self.est_sigma + 0.55, max=10.0))
        self.blind_steps = torch.where(in_fov, torch.zeros_like(self.blind_steps), self.blind_steps + 1)

        self.steps += 1
        self._refresh_pip()

        sep = torch.norm(self.tgt_pos - self.own_pos, dim=-1)
        tgt_to_goal = torch.norm(self.tgt_pos - self.goal, dim=-1)
        captured = sep <= self.R_CAPTURE
        goal_breached = (~captured) & (tgt_to_goal <= self.R_GOAL)
        timeout = (~captured) & (~goal_breached) & (self.steps >= self.MAX_STEPS)
        done = captured | goal_breached | timeout

        progress = (self.prev_dist - sep) / dt
        self.prev_dist = sep

        el_ratio = torch.abs(el_err) / self.fov_v_half
        fov_pen = torch.where(
            in_fov,
            0.30 * torch.clamp(el_ratio - 0.68, min=0.0) ** 2,
            1.45 + 0.45 * torch.clamp(el_ratio - 1.0, max=2.0),
        )
        ctrl_pen = 0.0025 * torch.sum((acc / amax) ** 2, dim=-1)

        reward = 0.075 * progress - fov_pen - ctrl_pen
        reward = torch.where(captured, reward + 30.0 + 0.35 * tgt_to_goal, reward)
        reward = torch.where(goal_breached, reward - 18.0, reward)
        reward = torch.where(timeout, reward - 10.0, reward)

        info = {
            "captured": captured,
            "goal_breached": goal_breached,
            "timeout": timeout,
            "sep": sep,
            "tgt_to_goal": tgt_to_goal,
            "in_fov": in_fov,
        }
        return self._build_obs(), reward, done, info

    def _build_obs(self) -> torch.Tensor:
        est_rel = self.est_pos - self.own_pos
        est_hd = torch.hypot(est_rel[:, 0], est_rel[:, 1]) + 1e-8
        est_az = torch.atan2(est_rel[:, 1], est_rel[:, 0])
        est_az_err = torch.atan2(torch.sin(est_az - self.own_yaw), torch.cos(est_az - self.own_yaw))
        est_el_err = torch.atan2(est_rel[:, 2], est_hd) - (self.cam_mount_up - self.own_pitch)

        vmax = self.v_max.unsqueeze(-1)
        rel_est_loc = self.to_local_frame(est_rel) / 110.0
        rel_vel_loc = self.to_local_frame(self.est_vel - self.own_vel) / vmax
        pip_vec_loc = self.to_local_frame(self.pip_point - self.own_pos) / 110.0
        base_v_loc = self.to_local_frame(self.pip_base_vel) / vmax
        own_v_loc = self.to_local_frame(self.own_vel) / vmax

        scalars = torch.stack([
            torch.clamp(self.est_sigma / 5.0, 0.0, 2.0),
            torch.clamp((self.pip_t_arr - self.pip_t_eq) / 8.0, -1.5, 1.5),
            self.own_pitch / 0.8,
            self.own_roll / 0.8,
            torch.clamp(est_el_err / self.fov_v_half, -2.5, 2.5),
            torch.clamp(est_az_err / self.FOV_H_HALF_RAD, -2.5, 2.5),
            torch.clamp(self.blind_steps.float() / 10.0, 0.0, 2.0),
        ], dim=-1)
        return torch.cat([rel_est_loc, rel_vel_loc, pip_vec_loc, base_v_loc, own_v_loc, scalars], dim=-1)


class GeneralizedResidualPolicy(nn.Module):
    """Ultra-lightweight 22-D -> 96 -> 96 -> 3 MLP (11,811 actor params, ~56 KB) for Jetson CPU."""

    OBS_DIM = 22

    def __init__(self, hidden_dim: int = 96, residual: bool = True):
        super().__init__()
        self.residual = residual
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
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05 if residual else 0.3)
        nn.init.zeros_(self.actor[-1].bias)

    def actor_param_count(self) -> int:
        return sum(p.numel() for p in self.actor.parameters())

    def command_from_raw(self, raw_action: torch.Tensor, env: DomainRandomizedInterceptEnv) -> torch.Tensor:
        sq_world = env.from_local_frame(torch.tanh(raw_action))
        vmax = env.v_max.unsqueeze(-1)
        if self.residual:
            return env.pip_base_vel + 0.85 * vmax * sq_world
        return vmax * sq_world

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        mu = self.actor(obs)
        val = self.critic(obs).squeeze(-1)
        if deterministic:
            return mu, torch.zeros(obs.shape[0], device=obs.device), val
        std = torch.exp(torch.clamp(self.log_std, -2.2, 0.2))
        dist = torch.distributions.Normal(mu, std)
        raw = dist.sample()
        return raw, dist.log_prob(raw).sum(dim=-1), val

    def evaluate_actions(self, obs: torch.Tensor, raw_actions: torch.Tensor):
        mu = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.2, 0.2))
        dist = torch.distributions.Normal(mu, std)
        return dist.log_prob(raw_actions).sum(dim=-1), dist.entropy().sum(dim=-1), self.critic(obs).squeeze(-1)
