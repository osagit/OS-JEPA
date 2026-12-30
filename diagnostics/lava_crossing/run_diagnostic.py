#!/usr/bin/env python
"""Zero-shot transfer of the frozen reference agent to MiniGrid lava environments.

No retraining. Variants: full_acs2_ego_no_prior (reference) and full_acs2_ego (with the
one-step predictor obstacle prior). Native MiniGrid step limits. Passive logging only.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import torch
from osjepa import DEVICE, set_seed
import osjepa.agents as agents
from osjepa.perception import detect_external_targets
from osjepa.system1 import LatentACS2
from osjepa.world_model import LocalPatchEncoder, ResidualGatedPredictor, encode, make_env
from osjepa.world_model_rgb import RGBPatchEncoder, GatedPredictorRGB, encode_rgb, make_rgb_env
from experiments.E13_benchmark_reproductible import run_benchmark as bench

ENVS = ["MiniGrid-LavaCrossingS9N1-v0", "MiniGrid-LavaGapS5-v0"]
VARIANTS = ["full_acs2_ego_no_prior", "full_acs2_ego"]
CAMPAIGN = {"symbolic": "E13_prospective", "rgb": "E13_rgb_prospective"}
RARITY = 0.35  # default threshold of detect_external_targets


def load_agent(obs, seed, root):
    rgb = obs == "rgb"
    path = Path(root) / CAMPAIGN[obs] / "checkpoints" / f"seed_{seed}.pt"
    d = torch.load(path, map_location="cpu", weights_only=False)
    assert d["obs"] == obs and d["seed"] == seed
    enc = RGBPatchEncoder() if rgb else LocalPatchEncoder()
    pred = GatedPredictorRGB() if rgb else ResidualGatedPredictor()
    enc.load_state_dict(d["enc"]); enc.to(DEVICE).eval()
    pred.load_state_dict(d["pred"]); pred.to(DEVICE).eval()
    s1 = LatentACS2.from_list(d["s1_acs2_ego_rules"], quality_weighted=d["s1_quality_weighted"])
    return dict(enc=enc, pred=pred, self_protos=d["self_protos"].to(DEVICE),
                dir_deltas={int(k): tuple(v) for k, v in d["dir_deltas"].items()},
                s1_acs2_ego=s1, encode=encode_rgb if rgb else encode,
                make_env=make_rgb_env if rgb else make_env), hashlib.sha256(path.read_bytes()).hexdigest()


LOG = []


def make_recorder(M):
    class Rec(agents.Episode):
        def __init__(self, env, seed, trace=None):
            super().__init__(env, seed, trace)
            u = env.unwrapped
            self.env = env
            self.lava = {(x, y) for x in range(u.grid.width) for y in range(u.grid.height)
                         if u.grid.get(x, y) is not None and u.grid.get(x, y).type == "lava"}
            z = M["encode"](M["enc"], self.obs)
            tg = {t[0] for t in detect_external_targets(z, M["self_protos"], min_rarity=RARITY)}
            self.lava_detected_reset = bool(self.lava & tg)
            self.n_lava = len(self.lava)
            LOG.append(self)

        def died(self):
            u = self.env.unwrapped
            c = u.grid.get(*u.agent_pos)
            return (not self.success) and c is not None and c.type == "lava"
    return Rec


def worker(job):
    obs, seed, root, episodes, threads = job
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    M, digest = load_agent(obs, seed, root)
    ep_seeds = list(range(bench.EPISODE_SEED_BASE, bench.EPISODE_SEED_BASE + episodes))
    orig = agents.Episode
    agents.Episode = make_recorder(M)
    out = {}
    try:
        for k, env in enumerate(ENVS):
            for v in VARIANTS:
                LOG.clear()
                # same seeding rule as E13; lava envs are not in bench.ENVS so the index continues after it
                set_seed(seed * 7919 + len(bench.ENVS) + k)
                r = agents.evaluate(v, M, env, ep_seeds)
                eps = []
                for e, rec in zip(r["episodes"], LOG, strict=True):
                    died = rec.died()
                    eps.append({**e, "died_in_lava": died,
                                "timeout": (not e["success"]) and not died,
                                "lava_detected_at_reset": rec.lava_detected_reset,
                                "n_lava_cells": rec.n_lava})
                out[f"{env}|{v}"] = {"native_max_steps": r["native_max_steps"], "episodes": eps}
                print(f"{obs} seed={seed} {env} {v}: {r['n_success']}/{r['n_episodes']}", flush=True)
    finally:
        agents.Episode = orig
    return obs, seed, digest, out, time.perf_counter() - t0


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": statistics.mean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0, "n": len(xs)}


def aggregate(per_seed):
    res = {}
    for key in per_seed[next(iter(per_seed))]:
        rows = {}
        for s, d in per_seed.items():
            eps = d[key]["episodes"]
            n = len(eps)
            succ = [e["steps"] for e in eps if e["success"]]
            rows[s] = {
                "success_pct": 100 * len(succ) / n,
                "lava_death_pct": 100 * sum(e["died_in_lava"] for e in eps) / n,
                "timeout_pct": 100 * sum(e["timeout"] for e in eps) / n,
                "mean_steps_success": statistics.mean(succ) if succ else None,
                "lava_detected_at_reset_pct": 100 * sum(e["lava_detected_at_reset"] for e in eps) / n,
            }
        agg = {m: ms([r[m] for r in rows.values()]) for m in next(iter(rows.values()))}
        allsucc = [e["steps"] for d in per_seed.values() for e in d[key]["episodes"] if e["success"]]
        agg["pooled_mean_steps_success"] = statistics.mean(allsucc) if allsucc else None
        agg["native_max_steps"] = next(iter(per_seed.values()))[key]["native_max_steps"]
        res[key] = {"per_seed": rows, "aggregate": agg}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-root", default=os.environ.get("OSJEPA_CHECKPOINT_ROOT", "artifacts/logs"))
    ap.add_argument("--obs", default="symbolic,rgb")
    ap.add_argument("--seeds", default="5,6,7,8,9")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args()
    t0 = time.perf_counter()
    seeds = [int(s) for s in a.seeds.split(",")]
    import gymnasium, minigrid
    summary = {"meta": {
        "command": " ".join([sys.executable] + sys.argv), "environments": ENVS, "variants": VARIANTS,
        "training_seeds": seeds, "test_seeds": [bench.EPISODE_SEED_BASE, bench.EPISODE_SEED_BASE + a.episodes - 1],
        "checkpoint_root": a.checkpoint_root, "rgb_highlight": False, "rarity_threshold": RARITY,
        "std": "sample standard deviation across training seeds (ddof=1)",
        "torch": torch.__version__, "python": platform.python_version(), "gymnasium": gymnasium.__version__,
        "minigrid": minigrid.__version__, "platform": platform.platform(), "device": str(DEVICE),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }, "results": {}}
    out = Path(a.out)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for obs in a.obs.split(","):
            per_seed, hashes = {}, {}
            jobs = [(obs, s, a.checkpoint_root, a.episodes, a.threads) for s in seeds]
            for _, s, h, res, _ in pool.imap_unordered(worker, jobs):
                per_seed[s] = res
                hashes[str(s)] = h
            per_seed = dict(sorted(per_seed.items()))
            summary["results"][obs] = {"checkpoint_sha256": hashes, "variants": aggregate(per_seed)}
            (out / f"episodes_{obs}.json").write_text(json.dumps(per_seed))
    summary["meta"]["wall_time_s"] = time.perf_counter() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
