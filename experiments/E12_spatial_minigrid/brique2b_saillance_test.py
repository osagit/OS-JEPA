"""
Brique 2b - Comparatif Saillance spatiale : Encodeur 3x3 vs Encodeur local 1x1
(100 % generique : aucune regle codee en dur sur les couleurs ou objets).

Idee :
- Voie "Quoi" (encodeur 1x1) : encode chaque patch localement, sans bavure sur les bords ni voisins.
- Voie "Physique / Ou" (predicteur 3x3) : regarde les voisins pour simuler deplacements et collisions.
"""

import random
import gymnasium as gym
import minigrid  # noqa: F401
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
import torch
import torch.nn as nn
import torch.nn.functional as F

from brique1_socle_spatial import (
    DEVICE,
    K_STEPS,
    LATENT_CH,
    GatedPredictor,
    InverseDynamicsHead,
    SpatialEncoder,
    collect_trajectories,
    obs_to_onehot,
    sample_rollout_batch,
    vicreg_loss,
)

# Codes objets MiniGrid uniquement pour l'affichage du diagnostic (jamais vus par le modele)
OBJ_CHAR = {1: ".", 2: "#", 4: "D", 5: "K", 6: "B", 7: "X", 8: "G", 9: "L", 10: "A"}
OBJ_NAME = {1: "sol", 2: "mur", 4: "porte", 5: "cle", 6: "balle", 7: "boite", 8: "goal", 9: "lave", 10: "agent"}
INTERESTING_OBJS = {4, 5, 6, 7, 8, 9}


class LocalPatchEncoder(nn.Module):
    """Encodeur 1x1 : chaque patch est encode independamment (zero bavure des bords / voisins)."""
    def __init__(self, in_ch=21, latent_ch=LATENT_CH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(32, latent_ch, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


def train_encoder(env_name, enc_cls, epochs=150):
    trajs = collect_trajectories(env_name, n_episodes=60, max_steps=35)
    enc = enc_cls().to(DEVICE)
    t_enc = enc_cls().to(DEVICE)
    t_enc.load_state_dict(enc.state_dict())
    pred = GatedPredictor().to(DEVICE)
    inv_head = InverseDynamicsHead().to(DEVICE)

    opt = torch.optim.Adam(
        list(enc.parameters()) + list(pred.parameters()) + list(inv_head.parameters()),
        lr=1e-3,
    )

    last_inv_acc = 0.0
    last_ratio = 0.0
    for ep in range(1, epochs + 1):
        obs_seq, act_seq = sample_rollout_batch(trajs, 64, K_STEPS)
        z = enc(obs_seq[:, 0])
        z_0 = z
        with torch.no_grad():
            z_targets = [t_enc(obs_seq[:, k]) for k in range(1, K_STEPS + 1)]

        loss_pred = 0.0
        for k in range(K_STEPS):
            z = pred(z, act_seq[:, k])
            loss_pred = loss_pred + F.mse_loss(z, z_targets[k])
        loss_pred = loss_pred / K_STEPS

        z_1_online = enc(obs_seq[:, 1])
        logits_a = inv_head(z_0, z_1_online)
        loss_inv = F.cross_entropy(logits_a, act_seq[:, 0])
        loss_var, loss_cov, _ = vicreg_loss(z_0)

        loss = loss_pred + 0.5 * loss_inv + 0.5 * loss_var + 0.05 * loss_cov
        opt.zero_grad()
        loss.backward()
        opt.step()

        for p, tp in zip(enc.parameters(), t_enc.parameters()):
            tp.data.mul_(0.99).add_(p.data, alpha=0.01)

        if ep == epochs:
            with torch.no_grad():
                z_t0 = t_enc(obs_seq[:, 0])
                id_err = F.mse_loss(z_t0, z_targets[0]).item()
                pred_err = F.mse_loss(pred(z_t0, act_seq[:, 0]), z_targets[0]).item()
                last_ratio = pred_err / (id_err + 1e-8)
                last_inv_acc = (logits_a.argmax(dim=-1) == act_seq[:, 0]).float().mean().item()

    t_enc.eval()
    return t_enc, last_ratio, last_inv_acc


@torch.no_grad()
def compute_rarity_map(z_map, k_neighbors=None):
    C, H, W = z_map.shape
    N = H * W
    if k_neighbors is None:
        k_neighbors = max(3, N // 8)
    patches = z_map.permute(1, 2, 0).reshape(N, C)
    dists = torch.cdist(patches, patches, p=2)
    knn_dists = torch.topk(dists, k=k_neighbors + 1, largest=False, dim=1).values[:, 1:]
    return knn_dists.mean(dim=1).reshape(H, W)


@torch.no_grad()
def compute_external_saliency(enc, obs_t, obs_next):
    zt = enc(obs_to_onehot(obs_t).unsqueeze(0).to(DEVICE))[0]
    zn = enc(obs_to_onehot(obs_next).unsqueeze(0).to(DEVICE))[0]
    rarity = compute_rarity_map(zt)
    motion = (zn - zt).norm(dim=0)
    motion_norm = motion / (motion.max() + 1e-6)
    ext_saliency = rarity * torch.exp(-4.0 * motion_norm)
    return ext_saliency.cpu()


def print_grid_and_saliency(obs, ext_sal):
    H, W, _ = obs.shape
    print("  Grille reelle (#=mur, .=sol, A=agent, G=goal, K=cle, D=porte) | Saillance externe :")
    for x in range(H):
        row_obj = " ".join(OBJ_CHAR.get(int(obs[x, y, 0]), "?") for y in range(W))
        row_sal = " ".join(f"{ext_sal[x, y]:4.1f}" for y in range(W))
        print(f"    {row_obj}   |   {row_sal}")


def evaluate_env(env_name, label, enc_cls, n_trials=20, show_grid=False):
    enc, pred_ratio, inv_acc = train_encoder(env_name, enc_cls, epochs=150)
    env = ImgObsWrapper(FullyObsWrapper(gym.make(env_name)))
    top1_hits = 0
    top3_hits = 0
    all_objs_found = 0

    for trial in range(n_trials):
        obs_t, _ = env.reset(seed=100 + trial)
        obs_next, _, _, _, _ = env.step(0)

        ext_sal = compute_external_saliency(enc, obs_t, obs_next)
        H, W = ext_sal.shape
        flat_idx = torch.topk(ext_sal.reshape(-1), k=3).indices.tolist()
        top_coords = [(idx // W, idx % W) for idx in flat_idx]
        top_objs = [int(obs_t[x, y, 0]) for x, y in top_coords]

        n_interest = sum(
            1 for x in range(H) for y in range(W) if int(obs_t[x, y, 0]) in INTERESTING_OBJS
        )
        found_in_top = sum(1 for o in top_objs[: max(1, n_interest)] if o in INTERESTING_OBJS)

        if top_objs[0] in INTERESTING_OBJS:
            top1_hits += 1
        if any(o in INTERESTING_OBJS for o in top_objs):
            top3_hits += 1
        if found_in_top == min(3, n_interest):
            all_objs_found += 1

        if trial == 0 and show_grid:
            print_grid_and_saliency(obs_t, ext_sal)
            desc = [f"({x},{y})={OBJ_NAME.get(o, o)} ({ext_sal[x, y]:.2f})" for (x, y), o in zip(top_coords, top_objs)]
            print(f"  Top-3 pics (essai 0) : {', '.join(desc)}")

    env.close()
    print(
        f"  [{label:12s}] physique: pred/id={pred_ratio:.3f}, inv_acc={inv_acc*100:.0f}% | "
        f"Top-1={top1_hits}/{n_trials} ({100*top1_hits/n_trials:.0f}%), "
        f"Top-3={top3_hits}/{n_trials} ({100*top3_hits/n_trials:.0f}%), "
        f"tous objets={all_objs_found}/{n_trials}"
    )


def main():
    for env_name in ["MiniGrid-Empty-8x8-v0", "MiniGrid-DoorKey-5x5-v0"]:
        print(f"\n=== {env_name} (device={DEVICE}) ===")
        random.seed(42)
        torch.manual_seed(42)
        evaluate_env(env_name, "Enc 3x3", SpatialEncoder, n_trials=20, show_grid=False)
        random.seed(42)
        torch.manual_seed(42)
        evaluate_env(env_name, "Enc 1x1", LocalPatchEncoder, n_trials=20, show_grid=True)


if __name__ == "__main__":
    main()
