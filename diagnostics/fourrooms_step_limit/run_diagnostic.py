#!/usr/bin/env python
"""Post hoc diagnostic: FourRooms with step limits 100, 200 and 400.

Reuses the paper's reference agent (full_acs2_ego_no_prior) and frozen checkpoints.
Only the evaluation environment's max_steps changes.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import torch
from osjepa import DEVICE, set_seed
import osjepa.agents as agents
from osjepa.system1 import LatentACS2
from osjepa.world_model import LocalPatchEncoder, ResidualGatedPredictor, encode, make_env
from osjepa.world_model_rgb import RGBPatchEncoder, GatedPredictorRGB, encode_rgb, make_rgb_env
from experiments.E13_benchmark_reproductible import run_benchmark as bench
from experiments.E13_benchmark_reproductible.oracle_shortest_paths import shortest

ENV = "MiniGrid-FourRooms-v0"
VARIANT = "full_acs2_ego_no_prior"
CAMPAIGN = {"symbolic": "E13_prospective", "rgb": "E13_rgb_prospective"}
WINDOW = 50


def avg(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def checkpoint_path(args, obs, seed):
    base = Path(args.checkpoint_root)
    return base / CAMPAIGN[obs] / "checkpoints" / f"seed_{seed}.pt"


def load_agent(obs, seed, args):
    rgb = obs == "rgb"
    path = checkpoint_path(args, obs, seed)
    d = torch.load(path, map_location="cpu", weights_only=False)
    assert d["obs"] == obs and d["seed"] == seed
    enc = RGBPatchEncoder() if rgb else LocalPatchEncoder()
    pred = GatedPredictorRGB() if rgb else ResidualGatedPredictor()
    enc.load_state_dict(d["enc"]); enc.to(DEVICE).eval()
    pred.load_state_dict(d["pred"]); pred.to(DEVICE).eval()
    s1 = LatentACS2.from_list(d["s1_acs2_ego_rules"], quality_weighted=d["s1_quality_weighted"])
    M = dict(enc=enc, pred=pred, self_protos=d["self_protos"].to(DEVICE),
             dir_deltas={int(k): tuple(v) for k, v in d["dir_deltas"].items()},
             s1_acs2_ego=s1, encode=encode_rgb if rgb else encode,
             make_env=make_rgb_env if rgb else make_env)
    return M, hashlib.sha256(path.read_bytes()).hexdigest()


def periodic_tail(ep):
    """Smallest period if the final WINDOW actions and states repeat exactly."""
    if len(ep.actions) < WINDOW:
        return None
    states = ep.states[-(WINDOW + 1):]
    acts = ep.actions[-WINDOW:]
    for p in range(1, WINDOW // 2 + 1):
        if all(acts[i] == acts[i + p] for i in range(WINDOW - p)) and all(
            states[i][:2] == states[i + p][:2] for i in range(WINDOW + 1 - p)
        ):
            return p
    return None


RECORDED = []


class RecordedEpisode(agents.Episode):
    """Passive logging only: ground truth never reaches the agent."""

    def __init__(self, env, seed, trace=None):
        super().__init__(env, seed, trace)
        self.seed = seed
        u = env.unwrapped
        self.actions = []
        self.modes = []
        self.states = [self.truth()]
        self.env = env
        self.oracle = shortest(env)
        self.free_cells = sum(
            1 for x in range(u.grid.width) for y in range(u.grid.height)
            if u.grid.get(x, y) is None or u.grid.get(x, y).type != "wall"
        )
        self.goal = next(
            (x, y) for x in range(u.grid.width) for y in range(u.grid.height)
            if u.grid.get(x, y) is not None and u.grid.get(x, y).type == "goal"
        )
        RECORDED.append(self)

    def truth(self):
        u = self.env.unwrapped
        return (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir))

    def step(self, a, note=None):
        out = super().step(a, note)
        self.actions.append(int(a))
        self.modes.append((note or {}).get("mode"))
        self.states.append(self.truth())
        return out


def details(ep):
    pos = [s[:2] for s in ep.states]
    seen = {pos[0]}
    new_steps = []
    for i in range(1, len(pos)):
        if pos[i] not in seen:
            seen.add(pos[i])
            new_steps.append(i)
    tail = pos[-(WINDOW + 1):]
    n = ep.steps
    new_tail = sum(1 for t in new_steps if t > n - WINDOW)
    period = periodic_tail(ep)
    if ep.success:
        behavior = None
    elif period is not None:
        behavior = "periodic_cycle"
    elif new_tail > 0:
        behavior = "still_discovering"
    else:
        behavior = "revisiting_nonperiodic"
    goal_adjacent = [
        t for t, (x, y) in enumerate(pos)
        if abs(x - ep.goal[0]) + abs(y - ep.goal[1]) == 1
    ]
    forward_blocked = sum(
        1 for i, a in enumerate(ep.actions) if a == 2 and pos[i] == pos[i + 1]
    )
    moves = sum(1 for i in range(1, len(pos)) if pos[i] != pos[i - 1])
    return {
        "seed": ep.seed, "success": ep.success, "steps": n,
        "oracle_initial_steps": ep.oracle,
        "oracle_final_steps": 0 if ep.success else shortest(ep.env),
        "unique_positions": len(seen),
        "coverage": len(seen) / ep.free_cells,
        "last_50_new_positions": new_tail,
        "last_50_unique_positions": len(set(tail)),
        "last_new_position_step": new_steps[-1] if new_steps else 0,
        "last_new_position_age": n - (new_steps[-1] if new_steps else 0),
        "periodic_tail_period": period if not ep.success else None,
        "failure_behavior": behavior,
        "forward_moves": moves,
        "forward_blocked": forward_blocked,
        "modes": dict(Counter(str(m) for m in ep.modes)),
        "last_50_modes": dict(Counter(str(m) for m in ep.modes[-WINDOW:])),
        "steps_adjacent_to_goal": len(goal_adjacent),
        "actions": ep.actions,
        "states": ep.states,
    }


def worker(job):
    obs, seed, limits, args = job
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    M, digest = load_agent(obs, seed, args)
    base_make = M["make_env"]
    ep_seeds = list(range(bench.EPISODE_SEED_BASE, bench.EPISODE_SEED_BASE + args.episodes))
    original = agents.Episode
    original_runner = agents.RUNNERS[VARIANT]
    captured = []

    def runner(ep, model):
        original_runner(ep, model)
        captured.append(details(ep))

    agents.Episode = RecordedEpisode
    agents.RUNNERS[VARIANT] = runner
    out = {}
    try:
        for lim in limits:
            if lim == 100:
                M["make_env"] = base_make
            else:
                M["make_env"] = lambda name, lim=lim: base_make(name, max_steps=lim)
            RECORDED.clear()
            captured.clear()
            set_seed(seed * 7919 + bench.ENVS.index(ENV))
            r = agents.evaluate(VARIANT, M, ENV, ep_seeds)
            assert r["native_max_steps"] == lim
            for a, b in zip(r["episodes"], captured, strict=True):
                assert (a["seed"], a["success"], a["steps"]) == (b["seed"], b["success"], b["steps"])
            out[lim] = {"episodes": list(captured), "wall_time_s": r["wall_time_s"]}
            print(f"{obs} seed={seed} limit={lim}: {r['n_success']}/{r['n_episodes']} "
                  f"success, {r['wall_time_s']:.1f}s", flush=True)
    finally:
        agents.Episode = original
        agents.RUNNERS[VARIANT] = original_runner
    return obs, seed, digest, out, time.perf_counter() - t0


def reference(obs, seed):
    p = ROOT / "results" / CAMPAIGN[obs] / f"seed_{seed}.json"
    return json.loads(p.read_text())["eval"][VARIANT][ENV]


def check_100(obs, data, seeds):
    mismatches, matched, total = [], 0, 0
    per_seed = {}
    for s in seeds:
        ref = reference(obs, s)
        ref_eps = {e["seed"]: e for e in ref["episodes"]}
        eps = data[s][100]["episodes"]
        for e in eps:
            total += 1
            r = ref_eps[e["seed"]]
            if (e["success"], e["steps"]) == (r["success"], r["steps"]):
                matched += 1
            else:
                mismatches.append({"seed": s, "test_seed": e["seed"],
                                   "rerun": [e["success"], e["steps"]],
                                   "paper": [r["success"], r["steps"]]})
        per_seed[str(s)] = {
            "rerun_success_pct": 100 * sum(e["success"] for e in eps) / len(eps),
            "paper_success_pct": ref["success_rate"],
        }
    return {"episodes": total, "exact_match_success_and_steps": matched,
            "mismatches": mismatches, "per_seed": per_seed}


def prefix_consistent(a, b):
    """Check that a shorter run is a prefix of the longer run."""
    x, y = a["actions"], b["actions"]
    if a["success"]:
        return b["success"] and x == y
    return x == y[:len(x)]


def extra_stats(eps):
    rec = [e for e in eps if e["success"] and e["steps"] > 100]
    return {
        "max_steps_success": max((e["steps"] for e in eps if e["success"]), default=None),
        "min_new_positions_last_50_failure": min((e["last_50_new_positions"] for e in eps if not e["success"]), default=None),
        "mean_oracle_initial_steps": avg(e["oracle_initial_steps"] for e in eps),
        "mean_steps_all_episodes": avg(e["steps"] for e in eps),
        "recovered_mean_oracle_initial_steps": avg(e["oracle_initial_steps"] for e in rec),
    }


def aggregate(obs, data, seeds, limits):
    result = {"reproduction_100": check_100(obs, data, seeds), "limits": {}, "recovery": {}}
    for lim in limits:
        per_seed, all_eps = {}, []
        for s in seeds:
            eps = data[s][lim]["episodes"]
            all_eps.extend(eps)
            succ = [e for e in eps if e["success"]]
            fail = [e for e in eps if not e["success"]]
            per_seed[str(s)] = {
                "n_success": len(succ), "n": len(eps),
                "success_pct": 100 * len(succ) / len(eps),
                "mean_steps_success": avg(e["steps"] for e in succ),
                "mean_steps_failure": avg(e["steps"] for e in fail),
            }
        succ = [e for e in all_eps if e["success"]]
        fail = [e for e in all_eps if not e["success"]]
        mean, std = bench.mean_std([v["success_pct"] for v in per_seed.values()])
        sm, ss = bench.mean_std([v["mean_steps_success"] for v in per_seed.values()])
        modes = Counter()
        tail_modes = Counter()
        for e in fail:
            modes.update(e["modes"])
            tail_modes.update(e["last_50_modes"])
        result["limits"][str(lim)] = {
            "success_mean_pct": mean, "success_std_pct": std,
            "n_success": len(succ), "n_failure": len(fail), "n": len(all_eps),
            "mean_steps_success_pooled": avg(e["steps"] for e in succ),
            "mean_steps_success_across_seeds": sm,
            "std_steps_success_across_seeds": ss,
            "mean_steps_failure_pooled": avg(e["steps"] for e in fail),
            "failure_steps_counts": dict(Counter(str(e["steps"]) for e in fail)),
            "failures": {
                "behavior_last_50": dict(Counter(e["failure_behavior"] for e in fail)),
                "periodic_tail_periods": dict(Counter(str(e["periodic_tail_period"]) for e in fail if e["periodic_tail_period"])),
                "mean_unique_positions": avg(e["unique_positions"] for e in fail),
                "mean_coverage": avg(e["coverage"] for e in fail),
                "mean_last_50_new_positions": avg(e["last_50_new_positions"] for e in fail),
                "mean_last_50_unique_positions": avg(e["last_50_unique_positions"] for e in fail),
                "mean_steps_since_last_new_position": avg(e["last_new_position_age"] for e in fail),
                "mean_oracle_initial_steps": avg(e["oracle_initial_steps"] for e in fail),
                "mean_oracle_final_steps": avg(e["oracle_final_steps"] for e in fail),
                "mean_forward_moves": avg(e["forward_moves"] for e in fail),
                "mean_forward_blocked": avg(e["forward_blocked"] for e in fail),
                "n_ever_adjacent_to_goal": sum(e["steps_adjacent_to_goal"] > 0 for e in fail),
                "modes": dict(modes), "last_50_modes": dict(tail_modes),
            },
            "n_distinct_trajectories_across_training_seeds": len({
                (e["seed"], tuple(e["actions"])) for e in all_eps
            }),
            "per_seed": per_seed,
        }
        result["limits"][str(lim)].update(extra_stats(all_eps))
    for lim in limits:
        if lim == 100:
            continue
        failed = recovered = lost = consistent = total = 0
        recovered_steps = []
        for s in seeds:
            for a, b in zip(data[s][100]["episodes"], data[s][lim]["episodes"], strict=True):
                assert a["seed"] == b["seed"]
                total += 1
                consistent += int(prefix_consistent(a, b))
                if not a["success"]:
                    failed += 1
                    if b["success"]:
                        recovered += 1
                        recovered_steps.append(b["steps"])
                elif not b["success"]:
                    lost += 1
        result["recovery"][str(lim)] = {
            "failures_at_100": failed, "recovered": recovered,
            "recovered_fraction": recovered / failed if failed else None,
            "mean_steps_recovered": avg(recovered_steps),
            "successes_at_100_lost": lost,
            "prefix_consistent": consistent, "paired_episodes": total,
        }
    # Effective distinct test layouts.
    result["distinct_failed_test_layouts"] = {
        str(lim): sorted({e["seed"] for s in seeds for e in data[s][lim]["episodes"] if not e["success"]})
        for lim in limits
    }
    return result


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-root", default=os.environ.get("OSJEPA_CHECKPOINT_ROOT", "artifacts/logs"),
                    help="Directory containing E13_prospective/checkpoints and E13_rgb_prospective/checkpoints")
    ap.add_argument("--obs", default="symbolic,rgb")
    ap.add_argument("--seeds", default="5,6,7,8,9")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args()
    t0 = time.perf_counter()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    modalities = args.obs.split(",")
    limits = [100, 200, 400]

    summary = {"meta": {
        "command": " ".join([sys.executable] + sys.argv),
        "environment": ENV, "variant": VARIANT, "training_seeds": seeds,
        "test_seeds": list(range(bench.EPISODE_SEED_BASE, bench.EPISODE_SEED_BASE + args.episodes)),
        "limits": limits, "checkpoint_root": args.checkpoint_root,
        "rgb_highlight": False, "std": "sample standard deviation across training seeds (ddof=1)",
        "device": str(DEVICE), "threads_per_worker": args.threads, "workers": args.workers,
        "torch": torch.__version__, "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "failure_window": WINDOW,
    }}
    import gymnasium, minigrid
    summary["meta"].update(gymnasium=gymnasium.__version__, minigrid=minigrid.__version__)
    summary["results"] = {}
    trajectories = {}
    ctx = mp.get_context("spawn")

    with ctx.Pool(args.workers) as pool:
        for obs in modalities:
            data = {s: {} for s in seeds}
            hashes = {}
            # Reproduce the native limit first, then run the extended limits.
            for phase in ([100], [200, 400]):
                jobs = [(obs, s, phase, args) for s in seeds]
                for o, s, digest, r, elapsed in pool.imap_unordered(worker, jobs):
                    data[s].update(r)
                    hashes[str(s)] = digest
                if phase == [100]:
                    chk = check_100(obs, data, seeds)
                    print(f"{obs} reproduction: {chk['exact_match_success_and_steps']}/{chk['episodes']} exact episodes", flush=True)
                    if chk["mismatches"]:
                        print(json.dumps(chk["mismatches"][:20]), flush=True)
            agg = aggregate(obs, data, seeds, limits)
            agg["checkpoint_sha256"] = hashes
            summary["results"][obs] = agg
            trajectories[obs] = {
                str(s): {str(lim): [
                    {k: v for k, v in e.items() if k not in ("states",)}
                    for e in data[s][lim]["episodes"]
                ] for lim in limits}
                for s in seeds
            }
            summary["meta"]["wall_time_s"] = time.perf_counter() - t0
            write_json(out / "summary.json", summary)
            write_json(out / "episodes.json", trajectories)
    print(f"Done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
