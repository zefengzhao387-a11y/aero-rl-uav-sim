"""Recompute replay data and rebuild both portable HTML pages."""

import json
from pathlib import Path

from build_frontend import build_frontend
from interactive_sim_dashboard import run_interactive_sim


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "public_static_site"


def build_static_bundle():
    OUT.mkdir(parents=True, exist_ok=True)

    scenarios = ["multi_goal_obs", "low_to_high", "high_to_low"]
    methods = ["ResidualRL", "PIP", "APN"]
    seeds = [7, 12, 19, 25, 42]

    episodes = {}
    total = 0
    for sc in scenarios:
        episodes[sc] = {}
        for m in methods:
            episodes[sc][m] = {}
            for sd in seeds:
                ep = run_interactive_sim({
                    "scenario": sc,
                    "method": m,
                    "wind": 2.0,
                    "noise": 1.0,
                    "seed": sd,
                })
                episodes[sc][m][str(sd)] = ep
                total += 1

    rob_path = RESULTS / "robustness_sweep.json"
    robustness = json.loads(rob_path.read_text(encoding="utf-8")) if rob_path.exists() else None

    pack = {
        "version": "1.0",
        "scenarios": scenarios,
        "methods": methods,
        "seeds": seeds,
        "episodes": episodes,
        "robustness": robustness,
    }
    pack_path = OUT / "sim_pack.json"
    pack_path.write_text(json.dumps(pack, separators=(",", ":")), encoding="utf-8")

    build_frontend()
    print(f"Built static bundle: {total} episodes, sim_pack.json = {pack_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    build_static_bundle()
