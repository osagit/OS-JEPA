"""E13 — Benchmark zéro-shot multi-graines de l'architecture JEPA + graphe S2 + ACS2 S1 figé, et ablations.

Lancer depuis la racine :
    .venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --seeds 0,1,2,3,4 --episodes 50

Sorties : artifacts/logs/E13/seed_<s>.json, artifacts/logs/E13/summary.json, artifacts/logs/E13/run.log
          artifacts/checkpoints/E13/seed_<s>.pt (encodeur, prédicteur, prototypes, règles S1)
"""

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from osjepa import DEVICE, set_seed  # noqa: E402
from osjepa.agents import OPTIONAL_VARIANTS, VARIANTS, evaluate  # noqa: E402
from osjepa.perception import calibrate_dir_deltas, self_calibrate  # noqa: E402
from osjepa.system1 import LatentACS2, s1_sanity, train_s1_blocked, train_s1_subgoals  # noqa: E402
from osjepa.system1_xcsr import ego_discrete, s1_xcsr_sanity, train_s1_xcsr  # noqa: E402
from osjepa.world_model import encode, evaluate_world_model, make_env, train_world_model  # noqa: E402
from osjepa.world_model_rgb import (  # noqa: E402
    encode_rgb,
    evaluate_world_model_rgb,
    make_rgb_env,
    self_calibrate_rgb,
    train_rgb_world_model,
)

ENVS = [
    "MiniGrid-Empty-5x5-v0",
    "MiniGrid-Empty-8x8-v0",
    "MiniGrid-Empty-16x16-v0",
    "MiniGrid-DoorKey-5x5-v0",
    "MiniGrid-DoorKey-6x6-v0",
    "MiniGrid-DoorKey-8x8-v0",
    "MiniGrid-Unlock-v0",
    "MiniGrid-SimpleCrossingS9N1-v0",
    "MiniGrid-FourRooms-v0",
]
WM_EVAL_ENVS = ["MiniGrid-Empty-8x8-v0", "MiniGrid-Empty-16x16-v0", "MiniGrid-DoorKey-8x8-v0", "MiniGrid-FourRooms-v0"]
EPISODE_SEED_BASE = 300  # mêmes épisodes de test pour toutes les graines d'entraînement
WM_EVAL_SEED_BASE = 900_000


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, s


def run_seed(seed, n_episodes, variants, log, ckpt_dir, obs="symbolic", s1_sanity_gate=False):
    set_seed(seed)
    log(f"\n================ GRAINE {seed} ({obs}) ================")
    rgb = obs == "rgb"
    enc_fn, env_fn = (encode_rgb, make_rgb_env) if rgb else (encode, make_env)
    if rgb:
        enc, pred, wm_info = train_rgb_world_model("MiniGrid-Empty-8x8-v0", epochs_p1=250, epochs_p2=600,
                                                   seed_base=100_000 * (seed + 1), log=log)
        wm_eval = {e: evaluate_world_model_rgb(enc, pred, e, seed_base=WM_EVAL_SEED_BASE) for e in WM_EVAL_ENVS}
    else:
        enc, pred, wm_info = train_world_model("MiniGrid-Empty-8x8-v0", epochs_p1=250, epochs_p2=400,
                                               seed_base=100_000 * (seed + 1), log=log)
        wm_eval = {e: evaluate_world_model(enc, pred, e, seed_base=WM_EVAL_SEED_BASE) for e in WM_EVAL_ENVS}
    for e, r in wm_eval.items():
        log(f"  [WM] {e:28s} " + " ".join(f"{k}: {v['pred_over_id']:.3f}/{v['pred_over_id_moving']:.3f}" for k, v in r.items())
            + "   (pred/id global / cases qui bougent)")

    protos = self_calibrate_rgb(enc) if rgb else self_calibrate(enc)
    deltas = calibrate_dir_deltas(enc, protos, encode_fn=enc_fn, make_env_fn=env_fn)
    log(f"  Auto-calibration directions: {deltas}")

    # J15 (RGB) : S1 entraîné et utilisé comme dans E12/test_jepa_subgoal_rgb.py (voir train_s1_subgoals).
    s1, t_s1 = train_s1_subgoals(enc, protos, n_episodes=600, max_steps=30, encode_fn=enc_fn, make_env_fn=env_fn,
                                 quality_weighted=not rgb, rgb_variant=rgb)
    sanity = s1_sanity(s1, deltas)
    log(f"  S1 (sous-buts, Empty-Random-5x5): {len(s1.classifiers)} règles | {t_s1:.2f}s | sanity {sanity}/16")
    s1_attempts = 1
    # Analyse post hoc (option --s1-sanity-gate) : réentraîner S1 avec d'autres épisodes d'entraînement
    # (Empty-Random-5x5 uniquement) tant que le test des 16 états voisins échoue. Aucune donnée de test.
    while s1_sanity_gate and sanity < 16 and s1_attempts < 5:
        s1, t_s1 = train_s1_subgoals(enc, protos, n_episodes=600, max_steps=30, seed_base=1000 + 1000 * s1_attempts,
                                     encode_fn=enc_fn, make_env_fn=env_fn, quality_weighted=not rgb, rgb_variant=rgb)
        s1_attempts += 1
        sanity = s1_sanity(s1, deltas)
        log(f"  S1 réentraîné (tentative {s1_attempts}) : {len(s1.classifiers)} règles | sanity {sanity}/16")
    if "s1_adajepa_blocked" in variants:
        s1b, pred_b, t_s1b, n_ada = train_s1_blocked(enc, pred, protos, n_episodes=150, max_steps=40)
        log(f"  S1 ablation blocked (Empty-5x5 + AdaJEPA): {len(s1b.classifiers)} règles | {t_s1b:.2f}s | {n_ada} adaptations")
    else:
        s1b, pred_b, t_s1b, n_ada = None, None, None, None

    s1x, t_s1x, sanity_x = None, None, None
    if any(v.startswith("full_xcsr") for v in variants):
        set_seed(seed * 104_729 + 16)  # S1 XCSR indépendant des autres entraînements ; aucun critère de réentraînement
        s1x, t_s1x = train_s1_xcsr(enc, protos, deltas, n_episodes=600, max_steps=30, encode_fn=enc_fn, make_env_fn=env_fn)
        sanity_x = s1_xcsr_sanity(s1x, enc, protos, deltas, encode_fn=enc_fn, make_env_fn=env_fn)
        log(f"  S1 ContinuousXCSR (sous-buts voisins, Empty-Random-5x5): {len(s1x.classifiers)} règles | {t_s1x:.2f}s | sanity {sanity_x}/16")

    s1e, t_s1e, sanity_e = None, None, None
    if any(v.startswith("full_acs2_ego") for v in variants):
        # Ablation : même recette et même entrée égocentrique que XCSR, discrétisée (avant / côté / derrière), apprise par ACS2.
        set_seed(seed * 104_729 + 32)
        s1e, t_s1e = train_s1_xcsr(enc, protos, deltas, n_episodes=600, max_steps=30, encode_fn=enc_fn, make_env_fn=env_fn,
                                   learner=LatentACS2(quality_weighted=not rgb), discretize=ego_discrete)
        sanity_e = s1_xcsr_sanity(s1e, enc, protos, deltas, encode_fn=enc_fn, make_env_fn=env_fn, discretize=ego_discrete)
        log(f"  S1 ACS2 égocentrique discret (avant/côté/derrière): {len(s1e.classifiers)} règles | {t_s1e:.2f}s | sanity {sanity_e}/16")

    torch.save({"obs": obs, "s1_acs2_ego_rules": s1e.to_list() if s1e is not None else None, "s1_xcsr_rules": s1x.to_list() if s1x is not None else None, "enc": enc.state_dict(), "pred": pred.state_dict(),
                "pred_blocked": pred_b.state_dict() if pred_b is not None else None,
                "self_protos": protos.cpu(), "dir_deltas": deltas, "s1_rules": s1.to_list(), "s1_quality_weighted": not rgb,
                "s1_blocked_rules": s1b.to_list() if s1b is not None else None, "seed": seed}, ckpt_dir / f"seed_{seed}.pt")

    M = dict(enc=enc, pred=pred, self_protos=protos, dir_deltas=deltas, s1=s1, s1_blocked=s1b, pred_blocked=pred_b, s1_xcsr=s1x, s1_acs2_ego=s1e,
             encode=enc_fn, make_env=env_fn)
    ep_seeds = list(range(EPISODE_SEED_BASE, EPISODE_SEED_BASE + n_episodes))
    evals = {}
    for v in variants:
        log(f"\n  --- Variante {v} ---")
        for e in ENVS:
            set_seed(seed * 7919 + ENVS.index(e))  # hasard des politiques (fallback aléatoire) reproductible
            r = evaluate(v, M, e, ep_seeds)
            evals.setdefault(v, {})[e] = r
            ms = f"{r['mean_steps_success']:6.1f}" if r["mean_steps_success"] is not None else "   n/a"
            log(f"  [{v:18s}] {e:30s} | {r['n_success']:3d}/{r['n_episodes']} ({r['success_rate']:5.1f}%) "
                f"| pas (réussis): {ms} | max natif: {r['native_max_steps']} | {r['wall_time_s']:.1f}s")
    return {"seed": seed, "obs": obs, "world_model": {"train": wm_info, "eval": wm_eval},
            "dir_deltas": {str(k): v for k, v in deltas.items()},
            "s1": {"n_rules": len(s1.classifiers), "train_time_s": t_s1, "sanity_16": sanity, "attempts": s1_attempts},
            "s1_acs2_ego": {"n_rules": len(s1e.classifiers) if s1e else None, "train_time_s": t_s1e, "sanity_16": sanity_e},
            "s1_xcsr": {"n_rules": len(s1x.classifiers) if s1x else None, "train_time_s": t_s1x, "sanity_16": sanity_x},
            "s1_blocked": {"n_rules": len(s1b.classifiers) if s1b else None, "train_time_s": t_s1b, "n_adapt_steps": n_ada},
            "eval": evals}


def summarize(results, variants):
    summ = {}
    for v in variants:
        for e in ENVS:
            rows = [r["eval"][v][e] for r in results]
            m, s = mean_std([x["success_rate"] for x in rows])
            ms, ss = mean_std([x["mean_steps_success"] for x in rows])
            k, n = sum(x["n_success"] for x in rows), sum(x["n_episodes"] for x in rows)
            lo, hi = wilson(k, n)
            summ.setdefault(v, {})[e] = {"success_mean": m, "success_std": s, "steps_mean": ms, "steps_std": ss,
                                         "pooled_k": k, "pooled_n": n, "wilson95": [lo, hi],
                                         "native_max_steps": rows[0]["native_max_steps"]}
    wm = {}
    for e in WM_EVAL_ENVS:
        for h in results[0]["world_model"]["eval"][e]:
            g = mean_std([r["world_model"]["eval"][e][h]["pred_over_id"] for r in results])
            mv = mean_std([r["world_model"]["eval"][e][h]["pred_over_id_moving"] for r in results])
            wm.setdefault(e, {})[h] = {"global_mean": g[0], "global_std": g[1], "moving_mean": mv[0], "moving_std": mv[1]}
    cost = {
        "wm_train_time_s": mean_std([r["world_model"]["train"]["time_total_s"] for r in results]),
        "s1_train_time_s": mean_std([r["s1"]["train_time_s"] for r in results]),
        "s1_n_rules": mean_std([r["s1"]["n_rules"] for r in results]),
        "s1_blocked_n_rules": mean_std([r["s1_blocked"]["n_rules"] for r in results]),
        "s1_xcsr_n_rules": mean_std([r.get("s1_xcsr", {}).get("n_rules") for r in results]),
        "s1_acs2_ego_n_rules": mean_std([r.get("s1_acs2_ego", {}).get("n_rules") for r in results]),
        "s1_xcsr_train_time_s": mean_std([r.get("s1_xcsr", {}).get("train_time_s") for r in results]),
        "wm_eff_rank": mean_std([r["world_model"]["train"].get("eff_rank") for r in results]),
    }
    return {"success": summ, "world_model": wm, "cost": cost}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--variants", default=",".join(VARIANTS), help=f"parmi {VARIANTS + OPTIONAL_VARIANTS}")
    ap.add_argument("--out", default=None, help="défaut : artifacts/logs/E13 (symbolique) ou artifacts/logs/E13_rgb")
    ap.add_argument("--obs", choices=["symbolic", "rgb"], default="symbolic",
                    help="symbolic : grille one-hot ; rgb : pixels RGBImgObsWrapper(tile_size=8), highlight=False")
    ap.add_argument("--threads", type=int, default=2, help="threads CPU (fixé pour la reproductibilité)")
    ap.add_argument("--summarize-only", action="store_true", help="agréger les seed_*.json existants")
    ap.add_argument("--s1-sanity-gate", action="store_true",
                    help="analyse post hoc : réentraîner S1 (5x5 seulement) tant que le test des 16 états échoue")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    suffix = ("" if args.obs == "symbolic" else "_rgb") + ("_s1gate" if args.s1_sanity_gate else "")
    out = ROOT / (args.out or f"artifacts/logs/E13{suffix}")
    out.mkdir(parents=True, exist_ok=True)
    # Avec --out explicite (essais, contrôles), les checkpoints vont à côté des logs : ne jamais écraser ceux du benchmark.
    ckpt_dir = (out / "checkpoints") if args.out else ROOT / f"artifacts/checkpoints/E13{suffix}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    variants = [v for v in args.variants.split(",") if v]
    unknown = [v for v in variants if v not in VARIANTS + OPTIONAL_VARIANTS]
    if unknown:
        ap.error(f"variantes inconnues : {unknown}")
    log = Tee(out / ("run.log" if args.summarize_only or len(seeds) > 1 else f"run_seed_{seeds[0]}.log"))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = None
    meta = {"cmd": " ".join(sys.argv), "obs": args.obs, "s1_sanity_gate": args.s1_sanity_gate, "seeds": seeds, "episodes_per_seed": args.episodes, "variants": variants,
            "device": str(DEVICE), "threads": args.threads, "torch": torch.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "git_commit": commit, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import gymnasium
        import minigrid
        meta.update(gymnasium=gymnasium.__version__, minigrid=minigrid.__version__)
    except Exception:
        pass
    log(f"E13 | {json.dumps(meta)}")

    results = []
    for sd in seeds:
        if args.summarize_only:
            results.append(json.loads((out / f"seed_{sd}.json").read_text()))
            continue
        t0 = time.perf_counter()
        r = run_seed(sd, args.episodes, variants, log, ckpt_dir, obs=args.obs, s1_sanity_gate=args.s1_sanity_gate)
        r["wall_time_s"] = time.perf_counter() - t0
        (out / f"seed_{sd}.json").write_text(json.dumps(r, indent=1))
        results.append(r)

    summ = summarize(results, variants)
    (out / "summary.json").write_text(json.dumps({"meta": meta, **summ}, indent=1))
    log(f"\n================ BILAN ({len(seeds)} graines x {args.episodes} épisodes) ================")
    for v in variants:
        log(f"\n  {v}")
        for e in ENVS:
            s = summ["success"][v][e]
            st = f"{s['steps_mean']:6.1f}" if s["steps_mean"] is not None else "   n/a"
            log(f"    {e:30s} | {s['success_mean']:5.1f}% ± {s['success_std']:4.1f} | IC95 Wilson [{s['wilson95'][0]:5.1f}, {s['wilson95'][1]:5.1f}] "
                f"| {s['pooled_k']}/{s['pooled_n']} | pas: {st}")


if __name__ == "__main__":
    main()
