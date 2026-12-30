"""E13 — Baseline LeJEPA (SIGReg) + PPO, même protocole que ppo_baseline.py.

Étape 1 : l'encodeur RGBPatchEncoder d'E13 (7 760 poids) est pré-entraîné sur des trajectoires
Empty-8x8 RGB (highlight=False, mêmes données que le modèle du monde RGB) avec une loss LeJEPA :
prédiction du latent suivant (conv + action) SANS EMA ni stop-gradient, + SIGReg (test d'Epps-Pulley
sur projections 1D aléatoires, cible N(0, I)) appliquée aux embeddings de tuiles.
Étape 2 : encodeur GELÉ (mode retenu) ; même tête PPO que ppo_baseline.py (ActorCritic, entrée = latent
16 canaux au lieu de 21), même budget (200 000 interactions sur Empty-8x8), mêmes hyperparamètres.
Étape 3 : évaluation zéro-shot sur les 9 mondes, graines 0..4 x 50 épisodes (graines de test 300..349).

    .venv/bin/python experiments/E13_lejepa_baseline/eval_lejepa_ppo.py --seeds 0   # (une par process)
    .venv/bin/python experiments/E13_lejepa_baseline/eval_lejepa_ppo.py --seeds 0,1,2,3,4 --summarize-only
Sorties : artifacts/logs/E13_lejepa_baseline/
"""

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/E13_benchmark_reproductible"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from osjepa import set_seed  # noqa: E402
from osjepa.world_model import LATENT_CH, NUM_ACTIONS  # noqa: E402
from osjepa.world_model_rgb import (RGBPatchEncoder, collect_rgb_trajectories, make_rgb_env,  # noqa: E402
                                    rgb_to_tensor)
from run_benchmark import ENVS, EPISODE_SEED_BASE, Tee, mean_std, wilson  # noqa: E402
from ppo_baseline import ActorCritic, N_ACTIONS, TRAIN_ENV, TRAIN_SEED_BASE  # noqa: E402


def sigreg(z, n_proj=256, n_pts=17, t_max=5.0):
    """SIGReg (LeJEPA) : Epps-Pulley sur projections 1D aléatoires. z : (N, D)."""
    N, D = z.shape
    a = F.normalize(torch.randn(D, n_proj), dim=0)
    p = z @ a  # (N, n_proj)
    t = torch.linspace(-t_max, t_max, n_pts)
    w = torch.exp(-t ** 2 / 2)  # fenêtre gaussienne ; cf. cible exp(-t²/2)
    xt = p.unsqueeze(-1) * t  # (N, P, T)
    err = (xt.cos().mean(0) - w) ** 2 + xt.sin().mean(0) ** 2
    return (torch.trapezoid(err * w, t, dim=-1) * N).mean()


class Predictor(nn.Module):
    def __init__(self, ch=LATENT_CH):
        super().__init__()
        self.emb = nn.Embedding(NUM_ACTIONS, ch)
        self.net = nn.Sequential(nn.Conv2d(2 * ch, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, ch, 3, padding=1))

    def forward(self, z, a):
        ae = self.emb(a)[:, :, None, None].expand(-1, -1, z.shape[2], z.shape[3])
        return z + self.net(torch.cat([z, ae], 1))


def pretrain_lejepa(seed, log, steps=1500, batch=64, lam=0.05):
    set_seed(seed)
    trajs = collect_rgb_trajectories(TRAIN_ENV, n_episodes=80, max_steps=40, seed_base=10_000 + 1000 * seed)
    enc, pred = RGBPatchEncoder(), Predictor()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    for s in range(1, steps + 1):
        fs, acts = [], []
        for _ in range(batch):
            fr, ac = random.choice(trajs)
            t = random.randint(0, len(ac) - 1)
            fs.append(torch.stack([fr[t], fr[t + 1]]))
            acts.append(ac[t])
        fs, acts = torch.stack(fs), torch.stack(acts)
        z0, z1 = enc(fs[:, 0]), enc(fs[:, 1])  # pas de stop-gradient, pas d'EMA
        l_pred = F.mse_loss(pred(z0, acts), z1)
        emb = torch.cat([z0, z1]).permute(0, 2, 3, 1).reshape(-1, LATENT_CH)
        l_sig = sigreg(emb)
        loss = (1 - lam) * l_pred + lam * l_sig
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 250 == 0 or s == 1:
            sv = torch.linalg.svdvals(emb.detach() - emb.detach().mean(0))
            er = float(torch.exp(-(p := sv / sv.sum()) @ torch.log(p + 1e-12)))
            log(f"  [LeJEPA pretrain] step {s:4d} | pred {l_pred.item():.4f} | sigreg {l_sig.item():.3f} | "
                f"z_std {emb.std(0).mean().item():.2f} | eff_rank {er:.1f}/{LATENT_CH}")
    enc.eval()
    for p_ in enc.parameters():
        p_.requires_grad_(False)
    return enc


def train_ppo(enc, seed, total_frames, log, n_envs=8, n_steps=128, epochs=4, minibatch=256, lr=2.5e-4,
              gamma=0.99, lam=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5):
    """Boucle identique à ppo_baseline.train_ppo ; l'observation est le latent gelé de l'image RGB."""
    set_seed(seed)
    net = ActorCritic(in_ch=LATENT_CH)
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    envs = [make_rgb_env(TRAIN_ENV) for _ in range(n_envs)]
    reset_count = [0]

    @torch.no_grad()
    def E(o):
        return enc(rgb_to_tensor(o).unsqueeze(0))[0]

    def reset(i):
        reset_count[0] += 1
        return E(envs[i].reset(seed=TRAIN_SEED_BASE + 1000 * seed + reset_count[0])[0])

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
                if term or trunc:
                    done_eps.append((ep_ret[i], ep_len[i], r > 0))
                    ep_ret[i], ep_len[i] = 0.0, 0
                    nxt.append(reset(i))
                else:
                    nxt.append(E(o))
                rews.append(r)
                dones.append(float(term))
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
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        recent = done_eps[-50:]
        if recent:
            row = {"update": upd, "frames": frames, "return": float(np.mean([e[0] for e in recent])),
                   "length": float(np.mean([e[1] for e in recent])), "success": 100.0 * np.mean([e[2] for e in recent])}
            curve.append(row)
            if upd % 10 == 0 or upd == n_updates:
                log(f"  [PPO train] upd {upd:4d} | frames {frames:7d} | retour {row['return']:.3f} "
                    f"| longueur {row['length']:6.1f} | succès {row['success']:5.1f}%")
    for e in envs:
        e.close()
    return net, curve, time.perf_counter() - t0


@torch.no_grad()
def evaluate(enc, net, env_name, episode_seeds, greedy, gen):
    env = make_rgb_env(env_name)
    per_ep = []
    for sd in episode_seeds:
        o, _ = env.reset(seed=sd)
        steps, success = 0, False
        while True:
            logits, _ = net(enc(rgb_to_tensor(o).unsqueeze(0)))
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


def table(out, log):
    """Comparer les baselines à la référence RGB ACS2-ego sans prior, jamais à l'ancien agent full."""
    ppo = json.loads((ROOT / "artifacts/logs/E13_ppo/summary.json").read_text())["success"]
    ref_dir = ROOT / "artifacts/logs/E13_rgb_reference_dev"
    fresh_dir = ROOT / "artifacts/logs/E13_rgb_prospective"
    ref = json.loads((ref_dir / "summary.json").read_text())["success"]["full_acs2_ego_no_prior"]
    fresh = json.loads((fresh_dir / "summary.json").read_text())["success"]["full_acs2_ego_no_prior"]
    lj = json.loads((out / "summary.json").read_text())["success"]
    lines = ["<!-- généré par eval_lejepa_ppo.py depuis les summary.json archivés -->", "",
             "Succès en %, moyenne ± écart-type sur les graines ; ordre des modes : greedy / sampled.", "",
             "| Monde | PPO seul, symbolique (greedy / sampled) | LeJEPA (SIGReg) + PPO, RGB (greedy / sampled) | OS-JEPA RGB référence, 0–4 | OS-JEPA RGB référence, 5–9 |",
             "|---|---|---|---|---|"]

    def value(r):
        return f"{r['success_mean']:.1f} ± {r['success_std']:.1f}"

    def modes(src, env):
        return f"{value(src['greedy'][env])} / {value(src['sampled'][env])}"

    for e in ENVS:
        name = e.replace("MiniGrid-", "").replace("-v0", "")
        lines.append(f"| {name} | {modes(ppo, e)} | {modes(lj, e)} | {value(ref[e])} | {value(fresh[e])} |")
    text = "\n".join(lines) + "\n"
    (out / "results_tables.md").write_text(text, encoding="utf-8")
    log(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--frames", type=int, default=200_000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="artifacts/logs/E13_lejepa_baseline")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    log = Tee(out / ("run.log" if args.summarize_only or len(seeds) > 1 else f"run_seed_{seeds[0]}.log"))
    meta = {"cmd": " ".join(sys.argv), "seeds": seeds, "episodes_per_seed": args.episodes, "frames": args.frames,
            "train_env": TRAIN_ENV, "mode": "encodeur LeJEPA gelé + tête PPO entraînée", "torch": torch.__version__,
            "python": platform.python_version(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    log(f"E13-LeJEPA+PPO | {json.dumps(meta)}")
    ep_seeds = list(range(EPISODE_SEED_BASE, EPISODE_SEED_BASE + args.episodes))
    results = []
    for sd in seeds:
        if args.summarize_only:
            results.append(json.loads((out / f"seed_{sd}.json").read_text()))
            continue
        log(f"\n================ LeJEPA+PPO GRAINE {sd} ================")
        enc = pretrain_lejepa(sd, log)
        net, curve, t_train = train_ppo(enc, sd, args.frames, log)
        net.eval()
        n_enc, n_head = sum(p.numel() for p in enc.parameters()), sum(p.numel() for p in net.parameters())
        log(f"  Entraînement PPO : {t_train:.1f}s | encodeur {n_enc} poids (gelé) | tête {n_head}")
        evals = {}
        for mode in ("greedy", "sampled"):
            for e in ENVS:
                gen = torch.Generator().manual_seed(sd * 7919 + ENVS.index(e))
                r = evaluate(enc, net, e, ep_seeds, mode == "greedy", gen)
                evals.setdefault(mode, {})[e] = r
                ms = f"{r['mean_steps_success']:6.1f}" if r["mean_steps_success"] is not None else "   n/a"
                log(f"  [{mode:7s}] {e:30s} | {r['n_success']:3d}/{r['n_episodes']} ({r['success_rate']:5.1f}%) | pas: {ms}")
        r = {"seed": sd, "train_time_s": t_train, "n_params_encoder": n_enc, "n_params_head": n_head,
             "frames": args.frames, "curve": curve, "eval": evals}
        (out / f"seed_{sd}.json").write_text(json.dumps(r, indent=1))
        results.append(r)
    if not args.summarize_only and len(seeds) == 1:
        return
    summ = {}
    for mode in ("greedy", "sampled"):
        for e in ENVS:
            rows = [r["eval"][mode][e] for r in results]
            m, s = mean_std([x["success_rate"] for x in rows])
            st, _ = mean_std([x["mean_steps_success"] for x in rows])
            k, n = sum(x["n_success"] for x in rows), sum(x["n_episodes"] for x in rows)
            summ.setdefault(mode, {})[e] = {"success_mean": m, "success_std": s, "steps_mean": st, "pooled_k": k,
                                            "pooled_n": n, "wilson95": list(wilson(k, n))}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "success": summ}, indent=1))
    table(out, log)


if __name__ == "__main__":
    main()
