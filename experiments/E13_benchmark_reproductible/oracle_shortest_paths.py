"""Analyse (oracle privilégié, jamais utilisé par l'agent) : plus court chemin en actions {gauche, droite, avancer}.

Pour les mondes de navigation pure, compare le nombre de pas de l'agent au plus court chemin réel sur les
mêmes épisodes de test (graines 300..), et vérifie si les échecs de FourRooms sont dus à la limite native.

    .venv/bin/python experiments/E13_benchmark_reproductible/oracle_shortest_paths.py
Sortie : artifacts/logs/E13/oracle_paths.json
"""

import json
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402
import minigrid  # noqa: E402,F401

DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # convention MiniGrid : 0=est, 1=sud, 2=ouest, 3=nord
NAV_ENVS = ["MiniGrid-Empty-5x5-v0", "MiniGrid-Empty-8x8-v0", "MiniGrid-Empty-16x16-v0",
            "MiniGrid-SimpleCrossingS9N1-v0", "MiniGrid-FourRooms-v0"]


def shortest(env):
    u = env.unwrapped
    start = (*u.agent_pos, u.agent_dir)
    q, seen = deque([(start, 0)]), {start}
    while q:
        (x, y, d), n = q.popleft()
        cell = u.grid.get(x, y)
        if cell is not None and cell.type == "goal":
            return n
        dx, dy = DIRS[d]
        nxt = [(x, y, (d - 1) % 4), (x, y, (d + 1) % 4)]
        c = u.grid.get(x + dx, y + dy)
        if c is None or c.can_overlap():
            nxt.append((x + dx, y + dy, d))
        for s in nxt:
            if s not in seen:
                seen.add(s)
                q.append((s, n + 1))
    return None


def main():
    summ = json.loads((ROOT / "artifacts/logs/E13/summary.json").read_text())
    seeds = summ["meta"]["seeds"]
    runs = [json.loads((ROOT / f"artifacts/logs/E13/seed_{s}.json").read_text()) for s in seeds]
    n_ep = summ["meta"]["episodes_per_seed"]
    out = {}
    for e in NAV_ENVS:
        env = gym.make(e)
        opt = {}
        for sd in range(300, 300 + n_ep):
            env.reset(seed=sd)
            opt[sd] = shortest(env)
        env.close()
        ratios, fail_opt, succ_opt = [], [], []
        for r in runs:
            for ep in r["eval"]["full"][e]["episodes"]:
                o = opt[ep["seed"]]
                if ep["success"]:
                    ratios.append(ep["steps"] / o)
                    succ_opt.append(o)
                else:
                    fail_opt.append(o)
        out[e] = {
            "optimal_steps_mean": sum(opt.values()) / len(opt),
            "agent_over_optimal_mean": sum(ratios) / len(ratios) if ratios else None,
            "n_success": len(ratios), "n_fail": len(fail_opt),
            "optimal_steps_mean_on_failures": sum(fail_opt) / len(fail_opt) if fail_opt else None,
            "optimal_steps_mean_on_successes": sum(succ_opt) / len(succ_opt) if succ_opt else None,
            "native_max_steps": summ["success"]["full"][e]["native_max_steps"],
        }
        print(f"{e:30s} optimal moyen {out[e]['optimal_steps_mean']:5.1f} | agent/optimal (réussis) "
              f"{out[e]['agent_over_optimal_mean'] or float('nan'):.2f} | échecs {len(fail_opt)} "
              f"(optimal moyen sur échecs: {out[e]['optimal_steps_mean_on_failures'] or float('nan'):.1f})")
    (ROOT / "artifacts/logs/E13/oracle_paths.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
