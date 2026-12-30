"""E13 — Diagnostic du prior d'obstacle à 1 pas : les cases marquées « bloquées » par le prédicteur le sont-elles vraiment ?

Rejoue la variante `full` (ACS2, symbolique) des modèles E13 sur les épisodes de test 300..349 et, à chaque marque
`pred_blocked`, lit le type réel de la case dans l'observation (analyse seulement, jamais utilisé par l'agent).
Lancer depuis la racine : .venv/bin/python experiments/E13_benchmark_reproductible/diag_pred_prior.py
Sortie : artifacts/logs/E13_ablations/diag_pred_prior.json et .log
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from osjepa import agents  # noqa: E402
from osjepa.system1 import LatentACS2  # noqa: E402
from osjepa.system2 import EpisodicSubgoalGraph  # noqa: E402
from osjepa.world_model import LocalPatchEncoder, ResidualGatedPredictor  # noqa: E402

OBJ = {1: "empty", 2: "wall", 4: "door", 5: "key", 8: "goal", 10: "agent"}
ENVS = ["MiniGrid-DoorKey-8x8-v0", "MiniGrid-SimpleCrossingS9N1-v0", "MiniGrid-FourRooms-v0"]


def main():
    torch.set_num_threads(2)
    out = ROOT / "artifacts/logs/E13_ablations"
    res, lines = {}, []
    orig = EpisodicSubgoalGraph.mark_pred_blocked
    for seed in range(5):
        ck = torch.load(ROOT / f"artifacts/checkpoints/E13/seed_{seed}.pt", weights_only=False)
        enc, pred = LocalPatchEncoder(), ResidualGatedPredictor()
        enc.load_state_dict(ck["enc"])
        pred.load_state_dict(ck["pred"])
        enc.eval()
        pred.eval()
        M = dict(enc=enc, pred=pred, self_protos=ck["self_protos"], dir_deltas=ck["dir_deltas"],
                 s1=LatentACS2.from_list(ck["s1_rules"], quality_weighted=True))
        for env_name in ENVS:
            cnt = Counter()
            current = {}

            def spy(self, p, _cnt=cnt, _cur=current):
                if p not in self.visited:
                    _cnt[OBJ.get(int(_cur["obs"][p[0], p[1], 0]), str(int(_cur["obs"][p[0], p[1], 0])))] += 1
                return orig(self, p)

            EpisodicSubgoalGraph.mark_pred_blocked = spy
            env = agents.make_env(env_name)
            for sd in range(300, 350):
                ep = agents.Episode(env, sd)
                real_step = ep.step

                def step(a, note=None, _ep=ep, _rs=real_step, _cur=current):
                    o = _rs(a, note)
                    _cur["obs"] = o
                    return o

                current["obs"] = ep.obs
                ep.step = step
                random.seed(seed * 7919 + sd)
                agents.run_full(ep, M)
            env.close()
            EpisodicSubgoalGraph.mark_pred_blocked = orig
            res.setdefault(env_name, Counter()).update(cnt)
            lines.append(f"graine {seed} {env_name:32s} marques pred_blocked par type réel : {dict(cnt)}")
    for e, c in res.items():
        tot = sum(c.values())
        lines.append(f"TOTAL {e:32s} {tot} marques ; murs {c.get('wall', 0)} ({100 * c.get('wall', 0) / max(tot, 1):.1f} %) ; "
                     f"cases libres {c.get('empty', 0)} ({100 * c.get('empty', 0) / max(tot, 1):.1f} %) ; autres {dict(c)}")
    (out / "diag_pred_prior.log").write_text("\n".join(lines) + "\n")
    (out / "diag_pred_prior.json").write_text(json.dumps({e: dict(c) for e, c in res.items()}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
