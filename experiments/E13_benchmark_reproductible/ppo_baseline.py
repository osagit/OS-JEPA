"""E13 — Baseline RL : PPO entraîné sur Empty-8x8, évalué zéro-shot sur les 9 mondes d'E13.

Même entrée que le modèle du monde symbolique (grille complète one-hot 21 x H x W, FullyObsWrapper),
mêmes 7 actions MiniGrid, paramètres MiniGrid par défaut (dont max_steps natif), mêmes épisodes de
test (graines 300..349) et même définition du succès (récompense > 0) que run_benchmark.py.
Le réseau finit par AdaptiveAvgPool2d((4, 4)) : il accepte toutes les tailles de grille sans
redimensionner ni recadrer l'observation. Aucun réentraînement à l'évaluation.

Lancer depuis la racine :
    .venv/bin/python experiments/E13_benchmark_reproductible/ppo_baseline.py --seeds 0,1,2,3,4
Sorties : artifacts/logs/E13_ppo/{seed_<s>.json, run_seed_<s>.log, summary.json},
          artifacts/checkpoints/E13_ppo/seed_<s>.pt
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from osjepa import set_seed  # noqa: E402
from osjepa.world_model import make_env, obs_to_onehot  # noqa: E402
from run_benchmark import ENVS, EPISODE_SEED_BASE, Tee, mean_std, wilson  # noqa: E402

TRAIN_ENV = "MiniGrid-Empty-8x8-v0"
N_ACTIONS = 7
TRAIN_SEED_BASE = 5_000_000  # graines de reset d'entraînement, disjointes des épisodes de test


class ActorCritic(nn.Module):
    def __init__(self, in_ch=21, pool=4, hidden=128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((pool, pool)), nn.Flatten(),
            nn.Linear(64 * pool * pool, hidden), nn.ReLU(),
        )
        self.pi = nn.Linear(hidden, N_ACTIONS)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def train_ppo(seed, total_frames, log, n_envs=8, n_steps=128, epochs=4, minibatch=256, lr=2.5e-4,
              gamma=0.99, lam=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5):
    set_seed(seed)
    net = ActorCritic()
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    envs = [make_env(TRAIN_ENV) for _ in range(n_envs)]
    reset_count = [0]

    def reset(i):
        reset_count[0] += 1
        return obs_to_onehot(envs[i].reset(seed=TRAIN_SEED_BASE + 1000 * seed + reset_count[0])[0])

    obs = torch.stack([reset(i) for i in range(n_envs)])
    ep_ret, ep_len = np.zeros(n_envs), np.zeros(n_envs, dtype=int)
    done_eps, curve, frames, t0 = [], [], 0, time.perf_counter()
    n_updates = total_frames // (n_envs * n_steps)
    for upd in range(1, n_updates + 1):
        for g in opt.param_groups:
            g["lr"] = lr * (1 - (upd - 1) / n_updates)
        buf_o, buf_a, buf_lp, buf_v, buf_r, buf_d = [], [], [], [], [], []
        for _ in range(n_steps):
            with torch.no_grad():
                logits, v = net(obs)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            rews, dones, nxt = [], [], []
            for i in range(n_envs):
                o, r, term, trunc, _ = envs[i].step(int(a[i]))
                ep_ret[i] += r
                ep_len[i] += 1
                d = term or trunc
                if d:
                    done_eps.append((ep_ret[i], ep_len[i], r > 0))
                    ep_ret[i], ep_len[i] = 0.0, 0
                    nxt.append(reset(i))
                else:
                    nxt.append(obs_to_onehot(o))
                rews.append(r)
                dones.append(float(term))  # troncature : on bootstrape la valeur (pas de fin réelle)
            buf_o.append(obs); buf_a.append(a); buf_lp.append(dist.log_prob(a)); buf_v.append(v)
            buf_r.append(torch.tensor(rews, dtype=torch.float32)); buf_d.append(torch.tensor(dones))
            obs = torch.stack(nxt)
            frames += n_envs
        with torch.no_grad():
            _, last_v = net(obs)
        adv, gae = torch.zeros(n_steps, n_envs), torch.zeros(n_envs)
        for t in reversed(range(n_steps)):
            nv = last_v if t == n_steps - 1 else buf_v[t + 1]
            delta = buf_r[t] + gamma * nv * (1 - buf_d[t]) - buf_v[t]
            gae = delta + gamma * lam * (1 - buf_d[t]) * gae
            adv[t] = gae
        ret = adv + torch.stack(buf_v)
        O, A, LP = torch.cat(buf_o), torch.cat(buf_a), torch.cat(buf_lp)
        ADV, RET = adv.reshape(-1), ret.reshape(-1)
        for _ in range(epochs):
            perm = torch.randperm(O.shape[0])
            for k in range(0, O.shape[0], minibatch):
                idx = perm[k:k + minibatch]
                logits, v = net(O[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(A[idx]) - LP[idx]).exp()
                ad = (ADV[idx] - ADV[idx].mean()) / (ADV[idx].std() + 1e-8)
                pg = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                loss = pg + vf_coef * ((v - RET[idx]) ** 2).mean() - ent_coef * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        recent = done_eps[-50:]
        if recent:
            row = {"update": upd, "frames": frames, "return": float(np.mean([e[0] for e in recent])),
                   "length": float(np.mean([e[1] for e in recent])), "success": 100.0 * np.mean([e[2] for e in recent])}
            curve.append(row)
            if upd % 10 == 0 or upd == n_updates:
                log(f"  [PPO train {TRAIN_ENV}] upd {upd:4d} | frames {frames:7d} | retour {row['return']:.3f} "
                    f"| longueur {row['length']:6.1f} | succès {row['success']:5.1f}% (50 derniers épisodes)")
    for e in envs:
        e.close()
    return net, curve, time.perf_counter() - t0


@torch.no_grad()
def evaluate_ppo(net, env_name, episode_seeds, greedy, gen):
    env = make_env(env_name)
    per_ep = []
    for sd in episode_seeds:
        o, _ = env.reset(seed=sd)
        steps, success = 0, False
        while True:
            logits, _ = net(obs_to_onehot(o).unsqueeze(0))
            a = int(logits.argmax(-1)) if greedy else int(torch.multinomial(logits.softmax(-1)[0], 1, generator=gen))
            o, r, term, trunc, _ = env.step(a)
            steps += 1
            if r > 0:
                success = True
            if success or term or trunc:
                break
        per_ep.append({"seed": sd, "success": success, "steps": steps})
    native = env.unwrapped.max_steps
    env.close()
    k = sum(e["success"] for e in per_ep)
    ss = [e["steps"] for e in per_ep if e["success"]]
    return {"env": env_name, "native_max_steps": native, "n_episodes": len(per_ep), "n_success": k,
            "success_rate": 100.0 * k / len(per_ep), "mean_steps_success": sum(ss) / len(ss) if ss else None,
            "episodes": per_ep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--frames", type=int, default=200_000, help="budget d'interactions d'entraînement (Empty-8x8)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="artifacts/logs/E13_ppo")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / "artifacts/checkpoints/E13_ppo"
    ckpt.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    log = Tee(out / ("run.log" if args.summarize_only or len(seeds) > 1 else f"run_seed_{seeds[0]}.log"))
    import gymnasium
    import minigrid
    meta = {"cmd": " ".join(sys.argv), "seeds": seeds, "episodes_per_seed": args.episodes, "frames": args.frames,
            "train_env": TRAIN_ENV, "threads": args.threads, "torch": torch.__version__, "python": platform.python_version(),
            "gymnasium": gymnasium.__version__, "minigrid": minigrid.__version__, "platform": platform.platform(),
            "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    log(f"E13-PPO | {json.dumps(meta)}")
    ep_seeds = list(range(EPISODE_SEED_BASE, EPISODE_SEED_BASE + args.episodes))
    results = []
    for sd in seeds:
        if args.summarize_only:
            results.append(json.loads((out / f"seed_{sd}.json").read_text()))
            continue
        log(f"\n================ PPO GRAINE {sd} ================")
        net, curve, t_train = train_ppo(sd, args.frames, log)
        net.eval()
        torch.save({"net": net.state_dict(), "seed": sd, "frames": args.frames}, ckpt / f"seed_{sd}.pt")
        n_params = sum(p.numel() for p in net.parameters())
        log(f"  Entraînement : {t_train:.1f}s | {n_params} paramètres")
        evals = {}
        for mode in ("greedy", "sampled"):
            for e in ENVS:
                gen = torch.Generator().manual_seed(sd * 7919 + ENVS.index(e))
                r = evaluate_ppo(net, e, ep_seeds, greedy=mode == "greedy", gen=gen)
                evals.setdefault(mode, {})[e] = r
                ms = f"{r['mean_steps_success']:6.1f}" if r["mean_steps_success"] is not None else "   n/a"
                log(f"  [PPO {mode:7s}] {e:30s} | {r['n_success']:3d}/{r['n_episodes']} ({r['success_rate']:5.1f}%) "
                    f"| pas (réussis): {ms} | max natif: {r['native_max_steps']}")
        r = {"seed": sd, "train_time_s": t_train, "n_params": n_params, "frames": args.frames, "curve": curve, "eval": evals}
        (out / f"seed_{sd}.json").write_text(json.dumps(r, indent=1))
        results.append(r)

    summ = {}
    log(f"\n================ BILAN PPO ({len(results)} graines x {args.episodes} épisodes) ================")
    for mode in ("greedy", "sampled"):
        log(f"\n  PPO {mode}")
        for e in ENVS:
            rows = [r["eval"][mode][e] for r in results]
            m, s = mean_std([x["success_rate"] for x in rows])
            st, _ = mean_std([x["mean_steps_success"] for x in rows])
            k, n = sum(x["n_success"] for x in rows), sum(x["n_episodes"] for x in rows)
            lo, hi = wilson(k, n)
            summ.setdefault(mode, {})[e] = {"success_mean": m, "success_std": s, "steps_mean": st, "pooled_k": k,
                                            "pooled_n": n, "wilson95": [lo, hi]}
            sts = f"{st:6.1f}" if st is not None else "   n/a"
            log(f"    {e:30s} | {m:5.1f}% ± {s:4.1f} | IC95 Wilson [{lo:5.1f}, {hi:5.1f}] | {k}/{n} | pas: {sts}")
    cost = {"train_time_s": mean_std([r["train_time_s"] for r in results]), "n_params": results[0]["n_params"],
            "final_train_success": mean_std([r["curve"][-1]["success"] for r in results])}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "success": summ, "cost": cost}, indent=1))


if __name__ == "__main__":
    main()
