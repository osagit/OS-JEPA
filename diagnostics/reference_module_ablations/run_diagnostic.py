#!/usr/bin/env python
"""Module ablations re-run on the final reference agent (full_acs2_ego_no_prior).

Frozen checkpoints, native step limits, the 9 E13 benchmark worlds. Ablations are built
from osjepa primitives inside this script; osjepa itself is untouched.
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
import random
from osjepa.perception import detect_external_targets, get_self_pose
from osjepa.system1_xcsr import ego_discrete, ego_features
from osjepa.world_model import NUM_ACTIONS
from osjepa.system1 import LatentACS2
from osjepa.world_model import LocalPatchEncoder, ResidualGatedPredictor, encode, make_env
from osjepa.world_model_rgb import RGBPatchEncoder, GatedPredictorRGB, encode_rgb, make_rgb_env
from experiments.E13_benchmark_reproductible import run_benchmark as bench

ENVS = bench.ENVS
REF = "full_acs2_ego_no_prior"
VARIANTS = [REF, "s1_only_ego", "full_no_interact_ego_no_prior", "random"]
CAMPAIGN = {"symbolic": "E13_prospective", "rgb": "E13_rgb_prospective"}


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


def run_reactive_ego(ep, M):
    """S1 only: the frozen ego ACS2 rules aim at the most salient cell; no graph, no interaction."""
    enc, protos, s1, deltas = M["enc"], M["self_protos"], M["s1_acs2_ego"], M["dir_deltas"]
    prev_rot = None
    while not ep.done:
        z_t = M["encode"](enc, ep.obs)
        pose, d = get_self_pose(z_t, protos)
        targets = detect_external_targets(z_t, protos)
        if not targets:
            a, prev_rot = random.randint(0, NUM_ACTIONS - 1), None
        else:
            x = ego_discrete(ego_features(z_t, targets[0][0], protos, deltas))
            a, prev_rot = agents._anti_oscillation(s1.select_action(x, explore=False), prev_rot)
        ep.step(a)


agents.RUNNERS["s1_only_ego"] = run_reactive_ego
agents.RUNNERS["full_no_interact_ego_no_prior"] = lambda ep, M: agents.run_full(
    ep, M, allow_interact=False, s1_kind="acs2_ego", pred_prior=False)


def worker(job):
    obs, seed, root, episodes, threads = job
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    M, digest = load_agent(obs, seed, root)
    ep_seeds = list(range(bench.EPISODE_SEED_BASE, bench.EPISODE_SEED_BASE + episodes))
    out = {}
    for e in ENVS:
        for v in VARIANTS:
            set_seed(seed * 7919 + ENVS.index(e))  # same rule as E13
            r = agents.evaluate(v, M, e, ep_seeds)
            out[f"{e}|{v}"] = {"native_max_steps": r["native_max_steps"], "episodes": r["episodes"]}
        print(f"{obs} seed={seed} {e} done", flush=True)
    return obs, seed, digest, out, time.perf_counter() - t0


def reference_check(obs, per_seed):
    """Compare the re-run reference with the paper's saved E13 prospective results."""
    tot = match = 0
    for s, d in per_seed.items():
        ref = json.loads((ROOT / "results" / CAMPAIGN[obs] / f"seed_{s}.json").read_text())["eval"][REF]
        for e in ENVS:
            old = [(x["success"], x["steps"]) for x in ref[e]["episodes"]]
            new = [(x["success"], x["steps"]) for x in d[f"{e}|{REF}"]["episodes"]]
            tot += len(old)
            match += sum(a == b for a, b in zip(old, new, strict=True))
    return {"episodes": tot, "exact_match": match}


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": statistics.mean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0, "n": len(xs)}


def aggregate(per_seed):
    res = {}
    for key in per_seed[next(iter(per_seed))]:
        succ_pct, steps = [], []
        for d in per_seed.values():
            eps = d[key]["episodes"]
            sc = [x["steps"] for x in eps if x["success"]]
            succ_pct.append(100 * len(sc) / len(eps))
            steps.append(statistics.mean(sc) if sc else None)
        res[key] = {"success_pct": ms(succ_pct), "mean_steps_success": ms(steps),
                    "success_pct_per_seed": succ_pct,
                    "native_max_steps": next(iter(per_seed.values()))[key]["native_max_steps"]}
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
        "command": " ".join([sys.executable] + sys.argv), "environments": ENVS, "variants": VARIANTS, "reference": REF,
        "training_seeds": seeds, "test_seeds": [bench.EPISODE_SEED_BASE, bench.EPISODE_SEED_BASE + a.episodes - 1],
        "checkpoint_root": a.checkpoint_root, "rgb_highlight": False, 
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
            summary["results"][obs] = {"checkpoint_sha256": hashes, "reference_reproduction": reference_check(obs, per_seed),
                                       "variants": aggregate(per_seed)}
            (out / f"episodes_{obs}.json").write_text(json.dumps(per_seed))
    summary["meta"]["wall_time_s"] = time.perf_counter() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
