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

import torch

from env_domain_rand import DomainRandomizedInterceptEnv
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
        frames = []
        fov_c, steps_c = 0, 0
        outcome = "timeout"
        for _ in range(env.MAX_STEPS):
            if method == "PIP":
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
                use_cbf = True

            obs, _, done, info = env.step(v_cmd, use_cbf=use_cbf)
            in_f = bool(info["in_fov"][0].item())
            fov_c += int(in_f)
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
            "min_sep_m": round(min(f["sep"] for f in frames), 2),
            "goals": GOALS_NP.tolist(),
            "true_goal_idx": int(env.true_goal_idx[0].item()),
            "decoy_goal_idx": int(env.decoy_goal_idx[0].item()),
            "feint_switch_step": int(env.feint_switch_step[0].item()),
            "obstacles": OBSTACLES_NP.tolist(),
            "fov_v_deg": round(math.degrees(float(env.fov_v_half[0].item())), 1),
            "fov_h_deg": 40.0,
            "cam_mount_up_deg": round(math.degrees(float(env.cam_mount_up[0].item())), 1),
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
    frames = []
    fov_c, steps_c = 0, 0
    outcome = "timeout"

    for _ in range(env.MAX_STEPS):
        if method == "APN":
            v_cmd = env.baseline_pn_velocity()
        elif method == "PIP":
            v_cmd = env.pip_base_vel.clone()
        else:
            if BANK.gen_actor is not None:
                raw = BANK.gen_actor(obs)
                v_cmd = env.pip_base_vel + 0.85 * env.v_max.unsqueeze(-1) * env.from_local_frame(torch.tanh(raw))
            else:
                v_cmd = env.pip_base_vel.clone()

        obs, _, done, info = env.step(v_cmd)
        in_f = bool(info["in_fov"][0].item())
        fov_c += int(in_f)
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
        "min_sep_m": round(min(f["sep"] for f in frames), 2),
        "goals": [[0.0, 0.0, 6.0]],
        "true_goal_idx": 0,
        "decoy_goal_idx": 0,
        "feint_switch_step": -1,
        "obstacles": [],
        "fov_v_deg": round(math.degrees(float(env.fov_v_half[0].item())), 1),
        "fov_h_deg": 40.0,
        "cam_mount_up_deg": round(math.degrees(float(env.cam_mount_up[0].item())), 1),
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
        self.send_header("Cache-Control", "no-cache" if path.suffix == ".html" else "public, max-age=86400")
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

    def log_message(self, format, *args):
        return


def main():
    port = 8765
    server = ThreadingHTTPServer(("0.0.0.0", port), DashboardHandler)
    print(f"WebGL 3D UAV Interception Dashboard running at http://127.0.0.1:{port} (LAN/Tunnel ready on 0.0.0.0:{port})")
    server.serve_forever()


if __name__ == "__main__":
    main()
