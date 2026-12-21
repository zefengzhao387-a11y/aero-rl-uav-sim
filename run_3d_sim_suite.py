"""Train Domain-Randomized Residual RL, stress-test across 4 physical regimes, and render 3D outdoor + FPV demo."""

import copy
import csv
import io
import json
import math
from pathlib import Path
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
import torch.nn as nn

from env_domain_rand import DomainRandomizedInterceptEnv, GeneralizedResidualPolicy
from render_3d_sim import render_3d_comparison_video


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


@torch.no_grad()
def evaluate_regime(method: str, model, regime: str, device: torch.device, num_episodes: int = 300, seed: int = 2026):
    env = DomainRandomizedInterceptEnv(num_envs=num_episodes, device=device, regime=regime)
    obs = env.reset(seed=seed)

    active = torch.ones(num_episodes, dtype=torch.bool, device=device)
    captured = torch.zeros(num_episodes, dtype=torch.bool, device=device)
    breached = torch.zeros(num_episodes, dtype=torch.bool, device=device)
    min_dist = torch.norm(env.tgt_pos - env.own_pos, dim=-1)
    cap_margin = torch.zeros(num_episodes, device=device)
    fov_hits = torch.zeros(num_episodes, device=device)
    active_steps = torch.zeros(num_episodes, device=device)

    for _ in range(env.MAX_STEPS):
        if not active.any():
            break
        if method == "APN":
            v_cmd = env.baseline_pn_velocity()
        elif method == "PIP":
            v_cmd = env.pip_base_vel.clone()
        else:
            raw, _, _ = model.act(obs, deterministic=True)
            v_cmd = model.command_from_raw(raw, env)

        obs, _, done, info = env.step(v_cmd)
        min_dist = torch.where(active, torch.minimum(min_dist, info["sep"]), min_dist)
        fov_hits += (active & info["in_fov"]).float()
        active_steps += active.float()

        nc = active & info["captured"]
        captured |= nc
        breached |= active & info["goal_breached"]
        cap_margin = torch.where(nc, info["tgt_to_goal"], cap_margin)
        active = active & (~done)

    return {
        "regime": regime,
        "method": method,
        "episodes": num_episodes,
        "capture_rate_pct": round(captured.float().mean().item() * 100.0, 2),
        "goal_breach_pct": round(breached.float().mean().item() * 100.0, 2),
        "fov_keep_pct": round((fov_hits / torch.clamp(active_steps, min=1.0)).mean().item() * 100.0, 2),
        "mean_min_dist_m": round(min_dist.mean().item(), 3),
        "mean_goal_margin_m": round(cap_margin[captured].mean().item() if captured.any() else 0.0, 3),
        "captured_mask": captured.cpu().numpy(),
    }


def train_domain_rand_ppo(residual: bool, device: torch.device, total_iters: int = 44, num_envs: int = 256, horizon: int = 128):
    torch.manual_seed(42 if residual else 142)
    env = DomainRandomizedInterceptEnv(num_envs=num_envs, device=device, regime="domain_rand")
    model = GeneralizedResidualPolicy(hidden_dim=96, residual=residual).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=6.5e-4)

    obs = env.reset(seed=300 if residual else 400)
    obs_dim = obs.shape[-1]

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for it in range(1, total_iters + 1):
        b_obs = torch.zeros((horizon, num_envs, obs_dim), device=device)
        b_act = torch.zeros((horizon, num_envs, 3), device=device)
        b_logp = torch.zeros((horizon, num_envs), device=device)
        b_rew = torch.zeros((horizon, num_envs), device=device)
        b_done = torch.zeros((horizon, num_envs), device=device)
        b_val = torch.zeros((horizon, num_envs), device=device)

        for t in range(horizon):
            with torch.no_grad():
                raw, logp, val = model.act(obs, deterministic=False)
                v_cmd = model.command_from_raw(raw, env)
            next_obs, rew, done, _ = env.step(v_cmd)
            b_obs[t] = obs
            b_act[t] = raw
            b_logp[t] = logp
            b_rew[t] = rew
            b_done[t] = done.float()
            b_val[t] = val

            done_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
            if len(done_idx) > 0:
                next_obs = env.reset(indices=done_idx)
            obs = next_obs

        with torch.no_grad():
            _, _, next_val = model.act(obs, deterministic=True)
            adv = torch.zeros_like(b_rew)
            gae = torch.zeros(num_envs, device=device)
            for t in reversed(range(horizon)):
                nt = 1.0 - b_done[t]
                nv = next_val if t == horizon - 1 else b_val[t + 1]
                delta = b_rew[t] + 0.99 * nv * nt - b_val[t]
                gae = delta + 0.99 * 0.95 * nt * gae
                adv[t] = gae
            returns = adv + b_val

        f_obs = b_obs.reshape(-1, obs_dim)
        f_act = b_act.reshape(-1, 3)
        f_logp = b_logp.reshape(-1)
        f_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        f_ret = returns.reshape(-1)

        bs = f_obs.shape[0]
        for _ in range(4):
            perm = torch.randperm(bs, device=device)
            for st in range(0, bs, 2048):
                mb = perm[st:st + 2048]
                new_lp, ent, new_v = model.evaluate_actions(f_obs[mb], f_act[mb])
                ratio = torch.exp(new_lp - f_logp[mb])
                p_loss = -torch.min(ratio * f_adv[mb], torch.clamp(ratio, 0.8, 1.2) * f_adv[mb]).mean()
                v_loss = 0.5 * ((new_v - f_ret[mb]) ** 2).mean()
                loss = p_loss + 0.5 * v_loss - 0.006 * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if it >= 12 and (it % 6 == 0 or it == total_iters):
            m_tag = "ResidualRL" if residual else "PureRL"
            v_low = evaluate_regime(m_tag, model, "low_to_high", device, num_episodes=150, seed=9001)
            v_hi = evaluate_regime(m_tag, model, "high_to_low", device, num_episodes=150, seed=9002)
            score = 0.5 * (v_low["capture_rate_pct"] + v_hi["capture_rate_pct"]) + 0.45 * 0.5 * (v_low["fov_keep_pct"] + v_hi["fov_keep_pct"])
            if score >= best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
            print(f"[{m_tag:10s}] iter {it:02d}/{total_iters} | Low->Hi Cap:{v_low['capture_rate_pct']:5.1f}% FoV:{v_low['fov_keep_pct']:5.1f}% | "
                  f"Hi->Low Cap:{v_hi['capture_rate_pct']:5.1f}% FoV:{v_hi['fov_keep_pct']:5.1f}%")

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def record_3d_episode(method: str, model, regime: str, seed: int, ep_idx: int, device: torch.device, batch: int = 300):
    env = DomainRandomizedInterceptEnv(num_envs=batch, device=device, regime=regime)
    obs = env.reset(seed=seed)
    i = ep_idx
    tr = {
        "goal": env.goal[i].cpu().numpy().copy(),
        "wind_vec": env.wind_vec[i].cpu().numpy().copy(),
        "cam_mount_up": float(env.cam_mount_up[i].item()),
        "fov_v_half": float(env.fov_v_half[i].item()),
        "own_pos": [env.own_pos[i].cpu().numpy().copy()],
        "own_yaw": [float(env.own_yaw[i].item())],
        "own_pitch": [float(env.own_pitch[i].item())],
        "own_roll": [float(env.own_roll[i].item())],
        "tgt_pos": [env.tgt_pos[i].cpu().numpy().copy()],
        "tgt_vel": [env.tgt_vel[i].cpu().numpy().copy()],
        "est_pos": [env.est_pos[i].cpu().numpy().copy()],
        "in_fov": [True],
        "el_err_deg": [0.0],
        "sigma_m": [float(env.est_sigma[i].item())],
        "outcome": "timeout",
    }
    fov_c, steps_c = 1, 1
    min_sep = float(torch.norm(env.tgt_pos[i] - env.own_pos[i]).item())
    for _ in range(env.MAX_STEPS):
        if method == "PIP":
            v_cmd = env.pip_base_vel.clone()
        else:
            raw, _, _ = model.act(obs, deterministic=True)
            v_cmd = model.command_from_raw(raw, env)
        obs, _, done, info = env.step(v_cmd)
        tr["own_pos"].append(env.own_pos[i].cpu().numpy().copy())
        tr["own_yaw"].append(float(env.own_yaw[i].item()))
        tr["own_pitch"].append(float(env.own_pitch[i].item()))
        tr["own_roll"].append(float(env.own_roll[i].item()))
        tr["tgt_pos"].append(env.tgt_pos[i].cpu().numpy().copy())
        tr["tgt_vel"].append(env.tgt_vel[i].cpu().numpy().copy())
        tr["est_pos"].append(env.est_pos[i].cpu().numpy().copy())
        in_f = bool(info["in_fov"][i].item())
        tr["in_fov"].append(in_f)
        tr["el_err_deg"].append(math.degrees(float(env.el_err[i].item())))
        tr["sigma_m"].append(float(env.est_sigma[i].item()))
        fov_c += int(in_f)
        steps_c += 1
        min_sep = min(min_sep, float(info["sep"][i].item()))
        if info["captured"][i]:
            tr["outcome"] = "captured"
            break
        if info["goal_breached"][i]:
            tr["outcome"] = "goal_breached"
            break

    for k in ("own_pos", "own_yaw", "own_pitch", "own_roll", "tgt_pos", "tgt_vel", "est_pos", "in_fov", "el_err_deg", "sigma_m"):
        tr[k] = np.asarray(tr[k])
    tr["fov_keep_pct"] = 100.0 * fov_c / max(1, steps_c)
    tr["min_sep_m"] = min_sep
    return tr


def benchmark_cpu(model: GeneralizedResidualPolicy, out_pt: Path):
    cpu_actor = copy.deepcopy(model.actor).cpu().eval()
    ex = torch.randn(1, model.OBS_DIM)
    scripted = torch.jit.trace(cpu_actor, ex)
    buf = io.BytesIO()
    torch.jit.save(scripted, buf)
    out_pt.write_bytes(buf.getvalue())
    size_kb = out_pt.stat().st_size / 1024.0

    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            for _ in range(1000):
                _ = scripted(ex)
            ts = []
            for _ in range(5000):
                t0 = time.perf_counter_ns()
                _ = scripted(ex)
                ts.append((time.perf_counter_ns() - t0) / 1e6)
    finally:
        torch.set_num_threads(prev_t)
    arr = np.asarray(ts)
    return {
        "actor_parameters": model.actor_param_count(),
        "torchscript_file_kb": round(size_kb, 2),
        "cpu_1thread_p50_ms": round(float(np.percentile(arr, 50)), 4),
        "cpu_1thread_p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def save_benchmark_figure(out_png: Path, results_by_regime: dict, sample_rgb: np.ndarray, deploy_info: dict):
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16.0, 10.2), dpi=220, facecolor="#ffffff")
    gs_top = fig.add_gridspec(1, 1, left=0.04, right=0.97, top=0.89, bottom=0.47)
    gs_bot = fig.add_gridspec(1, 2, left=0.06, right=0.97, top=0.40, bottom=0.08, wspace=0.16)

    fig.suptitle(
        f"全工况域随机化 3D 闭环拦截仿真评测（低打高 / 高打低 / 4.2 m/s 强阵风 / 2× 双目大噪声）\n"
        f"通用轻量策略：{deploy_info['actor_parameters']:,} 参数 · {deploy_info['torchscript_file_kb']:.1f} KB · "
        f"单核 CPU P50 = {deploy_info['cpu_1thread_p50_ms']:.3f} ms",
        fontsize=14.0, fontweight="bold", color="#0f172a", y=0.968,
    )

    ax_top = fig.add_subplot(gs_top[0, 0])
    ax_top.imshow(sample_rgb)
    ax_top.set_title("（a）Windows 原生 3D 室外场地渲染 + 实时随低头倾斜的机头第一视角（FPV）同屏对比", fontsize=12, fontweight="bold", pad=6)
    ax_top.set_xticks([])
    ax_top.set_yticks([])

    regimes = ["low_to_high", "high_to_low", "strong_wind", "heavy_noise"]
    reg_labels = ["工况1：低打高\n(窄视场最易丢锁)", "工况2：高打低\n(俯冲防盲目爬升)", "工况3：强风阵风\n(4.2 m/s 侧/顶风)", "工况4：恶劣双目\n(2×噪声+12%漏检)"]
    methods = [("APN", "传统比例导引", "#64748b"), ("PIP", "纯等时基线", "#0284c7"),
               ("PureRL", "纯端到端 RL", "#f59e0b"), ("ResidualRL", "本文：域随机化残差 RL", "#e11d48")]

    x = np.arange(len(regimes))
    w = 0.19

    for ax, metric_key, ylabel, title_s in (
        (fig.add_subplot(gs_bot[0, 0]), "capture_rate_pct", "终点前成功截获率 (%)", "（b）四大物理工况泛化截获率对比（各 300 组 = 1,200 次）"),
        (fig.add_subplot(gs_bot[0, 1]), "fov_keep_pct", "免云台机载视场保持率 (%)", "（c）四大物理工况免云台机头视场保持率对比"),
    ):
        ax.set_facecolor("#f8fafc")
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#cbd5e1")
        for j, (m_key, m_lbl, col) in enumerate(methods):
            vals = [results_by_regime[r][m_key][metric_key] for r in regimes]
            bars = ax.bar(x + (j - 1.5) * w, vals, width=w, color=col, alpha=0.90, label=m_lbl)
            if m_key == "ResidualRL":
                for b in bars:
                    h = b.get_height()
                    ax.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom",
                            fontsize=8.8, fontweight="bold", color="#9f1239")
        ax.set_xticks(x)
        ax.set_xticklabels(reg_labels, fontsize=9.3)
        ax.set_ylim(0, 114)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title_s, fontsize=11.5, fontweight="bold", pad=7)
        ax.legend(loc="lower left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.8, ncol=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training full Domain-Randomized policies on {device}...")

    t0 = time.time()
    pure_model = train_domain_rand_ppo(residual=False, device=device, total_iters=42)
    res_model = train_domain_rand_ppo(residual=True, device=device, total_iters=42)
    print(f"Finished training in {time.time() - t0:.1f} s")

    regimes = ["low_to_high", "high_to_low", "strong_wind", "heavy_noise"]
    results_by_regime = {}
    csv_rows = []
    for r_idx, reg in enumerate(regimes):
        results_by_regime[reg] = {}
        print(f"=== Evaluating Regime: {reg} (300 episodes) ===")
        for m_name, mod in (("APN", None), ("PIP", None), ("PureRL", pure_model), ("ResidualRL", res_model)):
            res = evaluate_regime(m_name, mod, reg, device, num_episodes=300, seed=3000 + r_idx * 100)
            results_by_regime[reg][m_name] = res
            print(f"  {m_name:10s} | Capture: {res['capture_rate_pct']:5.1f}% | FoV: {res['fov_keep_pct']:5.1f}% | MinDist: {res['mean_min_dist_m']:.2f}m")
            csv_rows.append({k: v for k, v in res.items() if k != "captured_mask"})

    # Pick 2 contrasting showcase episodes for the 3D outdoor + live FPV comparison reel!
    def pick_ep(reg, seed):
        pip_m = results_by_regime[reg]["PIP"]["captured_mask"]
        res_m = results_by_regime[reg]["ResidualRL"]["captured_mask"]
        cands = np.flatnonzero((~pip_m) & res_m)
        return int(cands[0]) if len(cands) else 0

    ep_low = pick_ep("low_to_high", 3000)
    ep_hi = pick_ep("high_to_low", 3100)
    tr_low_pip = record_3d_episode("PIP", None, "low_to_high", 3000, ep_low, device)
    tr_low_res = record_3d_episode("ResidualRL", res_model, "low_to_high", 3000, ep_low, device)
    tr_hi_pip = record_3d_episode("PIP", None, "high_to_low", 3100, ep_hi, device)
    tr_hi_res = record_3d_episode("ResidualRL", res_model, "high_to_low", 3100, ep_hi, device)

    demo_mp4 = RESULTS / "3d_sim_comparison_demo.mp4"
    render_3d_comparison_video(demo_mp4, [
        ("场景 1：低打高窄视野 + 逆风机动截击（验证防低头丢视野）", tr_low_pip, tr_low_res),
        ("场景 2：高打低俯冲 + 侧风截击（验证不盲目爬高，直接自适应俯冲）", tr_hi_pip, tr_hi_res),
    ])

    # Grab a vivid mid-flight frame from Scenario 1 where PIP loses FPV and Ours locks FPV!
    cap = cv2.VideoCapture(str(demo_mp4))
    best_f = 18
    lim = min(len(tr_low_pip["in_fov"]), len(tr_low_res["in_fov"]))
    diffs = [k for k in range(8, lim - 4) if (not tr_low_pip["in_fov"][k]) and tr_low_res["in_fov"][k]]
    if diffs:
        best_f = diffs[len(diffs) // 2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, best_f)
    ok_f, bgr_s = cap.read()
    cap.release()
    sample_rgb = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2RGB) if ok_f else np.zeros((840, 1920, 3), dtype=np.uint8)

    deploy_info = benchmark_cpu(res_model, RESULTS / "generalized_residual_actor_cpu.pt")
    print("Deployment footprint:", deploy_info)

    save_benchmark_figure(RESULTS / "domain_rand_benchmark.png", results_by_regime, sample_rgb, deploy_info)

    with (RESULTS / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    clean_json = {
        "deployment_footprint": deploy_info,
        "four_regime_results": {
            reg: {m: {k: v for k, v in d.items() if k != "captured_mask"} for m, d in md.items()}
            for reg, md in results_by_regime.items()
        },
        "outputs": {
            "demo_3d_video": str(demo_mp4),
            "benchmark_figure": str(RESULTS / "domain_rand_benchmark.png"),
            "cpu_model": str(RESULTS / "generalized_residual_actor_cpu.pt"),
        },
    }
    (RESULTS / "benchmark_report.json").write_text(json.dumps(clean_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("All Domain-Randomized 3D simulation deliverables saved to:", RESULTS)


if __name__ == "__main__":
    main()
