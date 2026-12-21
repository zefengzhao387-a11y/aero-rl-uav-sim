"""Fast GPU PPO retraining of both 56-59 KB Residual RL actors for 100m-class open-field scale."""

import io
import time
from pathlib import Path
import torch
import torch.nn as nn

from env_domain_rand import DomainRandomizedInterceptEnv, GeneralizedResidualPolicy
from train_multi_goal_obs import MultiGoalObstacleEnv, MultiGoalObsPolicy

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
JETSON = HERE / "jetson_deploy"


def policy_eval(policy, obs):
    mean = policy.actor(obs)
    std = torch.exp(torch.clamp(policy.log_std, -3.0, 0.5)).expand_as(mean)
    val = policy.critic(obs).squeeze(-1)
    return mean, std, val


def train_ppo(env, policy, total_iters: int, horizon: int, use_cbf: bool, label: str):
    device = env.device
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)
    obs = env.reset()
    n = env.num_envs
    t0 = time.perf_counter()

    for it in range(1, total_iters + 1):
        buf_obs, buf_act, buf_logp, buf_rew, buf_done, buf_val = [], [], [], [], [], []
        for _ in range(horizon):
            with torch.no_grad():
                mean, std, val = policy_eval(policy, obs)
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(-1)
                a_tan = torch.tanh(act)
                res_world = env.from_local_frame(a_tan * (0.85 * env.v_max.unsqueeze(-1)))
                v_cmd = env.pip_base_vel + res_world
            nxt, rew, done, _ = env.step(v_cmd, use_cbf=use_cbf) if use_cbf else env.step(v_cmd)
            buf_obs.append(obs)
            buf_act.append(act)
            buf_logp.append(logp)
            buf_rew.append(rew)
            buf_done.append(done.float())
            buf_val.append(val)
            if done.any():
                env.reset(torch.where(done)[0])
                nxt = env._build_obs()
            obs = nxt

        with torch.no_grad():
            _, _, last_val = policy_eval(policy, obs)

        b_obs = torch.stack(buf_obs)
        b_act = torch.stack(buf_act)
        b_logp = torch.stack(buf_logp)
        b_rew = torch.stack(buf_rew)
        b_done = torch.stack(buf_done)
        b_val = torch.stack(buf_val)

        adv = torch.zeros_like(b_rew)
        gae = torch.zeros(n, device=device)
        for t in reversed(range(horizon)):
            nv = last_val if t == horizon - 1 else b_val[t + 1]
            mask = 1.0 - b_done[t]
            delta = b_rew[t] + 0.99 * nv * mask - b_val[t]
            gae = delta + 0.99 * 0.95 * mask * gae
            adv[t] = gae
        ret = adv + b_val

        f_obs = b_obs.reshape(-1, b_obs.shape[-1])
        f_act = b_act.reshape(-1, 3)
        f_logp = b_logp.reshape(-1)
        f_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        f_ret = ret.reshape(-1)

        bs = f_obs.shape[0]
        mb = max(512, bs // 4)
        for _ in range(4):
            perm = torch.randperm(bs, device=device)
            for start in range(0, bs, mb):
                idx = perm[start : start + mb]
                mean, std, val = policy_eval(policy, f_obs[idx])
                dist = torch.distributions.Normal(mean, std)
                logp = dist.log_prob(f_act[idx]).sum(-1)
                ratio = torch.exp(logp - f_logp[idx])
                s1 = ratio * f_adv[idx]
                s2 = torch.clamp(ratio, 0.8, 1.2) * f_adv[idx]
                p_loss = -torch.min(s1, s2).mean()
                v_loss = 0.5 * ((val - f_ret[idx]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = p_loss + 0.5 * v_loss - 0.004 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.8)
                opt.step()

        if it % 20 == 0 or it == total_iters:
            print(f"[{label}] iter {it:3d}/{total_iters} mean_rew={b_rew.mean().item():+.3f} elapsed={time.perf_counter()-t0:.1f}s")


@torch.no_grad()
def eval_model(env, policy, use_cbf: bool, label: str):
    obs = env.reset(seed=42)
    n = env.num_envs
    done_mask = torch.zeros(n, dtype=torch.bool, device=env.device)
    captured = torch.zeros(n, dtype=torch.bool, device=env.device)
    collided = torch.zeros(n, dtype=torch.bool, device=env.device)
    fov_hits = torch.zeros(n, device=env.device)
    steps_n = torch.zeros(n, device=env.device)
    init_sep = torch.norm(env.tgt_pos - env.own_pos, dim=-1).mean().item()

    for _ in range(env.MAX_STEPS):
        active = ~done_mask
        if not active.any():
            break
        mean, _, _ = policy_eval(policy, obs)
        a_tan = torch.tanh(mean)
        res_world = env.from_local_frame(a_tan * (0.85 * env.v_max.unsqueeze(-1)))
        v_cmd = env.pip_base_vel + res_world
        obs, _, done, info = env.step(v_cmd, use_cbf=use_cbf) if use_cbf else env.step(v_cmd)
        fov_hits += (info["in_fov"].float() * active.float())
        steps_n += active.float()
        newly = done & active
        captured |= newly & info["captured"]
        if "collided" in info:
            collided |= newly & info["collided"]
        done_mask |= newly

    cap_rate = captured.float().mean().item() * 100.0
    col_rate = collided.float().mean().item() * 100.0
    fov_rate = (fov_hits / torch.clamp(steps_n, min=1.0)).mean().item() * 100.0
    print(f"EVAL [{label}] init_dist={init_sep:.1f}m | Capture={cap_rate:.1f}% | Collide={col_rate:.1f}% | FoV={fov_rate:.1f}%")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Retraining 100m-scale Residual RL on:", device)

    # 1. Generalized Single-Tower 100m Residual RL (22 -> 96 -> 96 -> 3)
    env_gen = DomainRandomizedInterceptEnv(num_envs=512, device=device, regime="domain_rand")
    pol_gen = GeneralizedResidualPolicy(hidden_dim=96, residual=True).to(device)
    train_ppo(env_gen, pol_gen, total_iters=140, horizon=32, use_cbf=False, label="Gen100m")
    for reg in ("low_to_high", "high_to_low"):
        eval_model(DomainRandomizedInterceptEnv(num_envs=128, device=device, regime=reg), pol_gen, False, reg)
    gen_cpu = pol_gen.actor.cpu().eval()
    gen_ts = torch.jit.trace(gen_cpu, torch.zeros(1, GeneralizedResidualPolicy.OBS_DIM))
    buf = io.BytesIO()
    torch.jit.save(gen_ts, buf)
    (RESULTS / "generalized_residual_actor_cpu.pt").write_bytes(buf.getvalue())
    (JETSON / "generalized_residual_actor_cpu.pt").write_bytes(buf.getvalue())
    print("Saved TorchScript generalized_residual_actor_cpu.pt")

    # 2. Multi-Goal + Sparse Obstacle 100m Residual RL (30 -> 96 -> 96 -> 3)
    env_mgo = MultiGoalObstacleEnv(num_envs=512, device=device, feint_prob=0.70)
    pol_mgo = MultiGoalObsPolicy(hidden_dim=96).to(device)
    train_ppo(env_mgo, pol_mgo, total_iters=140, horizon=32, use_cbf=True, label="MGO100m")
    eval_model(MultiGoalObstacleEnv(num_envs=128, device=device, feint_prob=0.75), pol_mgo, True, "multi_goal_obs")
    mgo_cpu = pol_mgo.actor.cpu().eval()
    mgo_ts = torch.jit.trace(mgo_cpu, torch.zeros(1, MultiGoalObsPolicy.OBS_DIM))
    buf2 = io.BytesIO()
    torch.jit.save(mgo_ts, buf2)
    (RESULTS / "multi_goal_obs_actor_cpu.pt").write_bytes(buf2.getvalue())
    (JETSON / "multi_goal_obs_actor_cpu.pt").write_bytes(buf2.getvalue())
    print("Saved TorchScript multi_goal_obs_actor_cpu.pt")


if __name__ == "__main__":
    main()
