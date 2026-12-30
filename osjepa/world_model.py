"""Modèle du monde : encodeur de patchs 1x1 (voie « quoi ») + prédicteur résiduel gated 3x3 (voie « où »).

Repris de E12 (brique1_socle_spatial.py, brique2b_saillance_test.py, brique3_saillance_affordance.py).
Seules différences : graines explicites pour la collecte, chronométrage, et une évaluation sur
trajectoires tenues à part (mesure pred/id, globale et sur les cases qui bougent).
"""

import math
import random
import time

import gymnasium as gym
import minigrid  # noqa: F401
import torch
import torch.nn as nn
import torch.nn.functional as F
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper

from osjepa import DEVICE

NUM_ACTIONS = 3  # 0: tourner à gauche, 1: tourner à droite, 2: avancer
LATENT_CH = 16
K_STEPS = 5
IN_CH = 21  # 11 types d'objets + 6 couleurs + 4 états (one-hot MiniGrid)


def make_env(env_name, **kwargs):
    return ImgObsWrapper(FullyObsWrapper(gym.make(env_name, **kwargs)))


def obs_to_onehot(obs):
    """Grille MiniGrid (H, W, 3) -> tenseur binaire (21, H, W)."""
    t = torch.from_numpy(obs).long()
    obj = F.one_hot(t[:, :, 0].clamp(0, 10), num_classes=11)
    col = F.one_hot(t[:, :, 1].clamp(0, 5), num_classes=6)
    sta = F.one_hot(t[:, :, 2].clamp(0, 3), num_classes=4)
    return torch.cat([obj, col, sta], dim=-1).float().permute(2, 0, 1)


@torch.no_grad()
def encode(enc, obs):
    return enc(obs_to_onehot(obs).unsqueeze(0).to(DEVICE))[0]


def collect_trajectories(env_name, n_episodes, max_steps, seed_base):
    """Marche aléatoire sur les 3 actions de navigation (aucune récompense utilisée)."""
    env = make_env(env_name)
    trajs = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        frames, actions = [obs_to_onehot(obs)], []
        for _ in range(max_steps):
            a = random.randint(0, NUM_ACTIONS - 1)
            obs, _, term, trunc, _ = env.step(a)
            actions.append(a)
            frames.append(obs_to_onehot(obs))
            if term or trunc:
                break
        if len(actions) >= K_STEPS:
            trajs.append((torch.stack(frames), torch.tensor(actions, dtype=torch.long)))
    env.close()
    return trajs


def sample_rollout_batch(trajs, batch_size, k_steps):
    obs_seq, act_seq = [], []
    for _ in range(batch_size):
        frames, actions = random.choice(trajs)
        t0 = random.randint(0, len(actions) - k_steps)
        obs_seq.append(frames[t0 : t0 + k_steps + 1])
        act_seq.append(actions[t0 : t0 + k_steps])
    return torch.stack(obs_seq).to(DEVICE), torch.stack(act_seq).to(DEVICE)


class LocalPatchEncoder(nn.Module):
    """Encodeur 1x1 : chaque case est encodée seule (pas de bavure entre voisins)."""

    def __init__(self, in_ch=IN_CH, latent_ch=LATENT_CH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(32, latent_ch, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


class InverseDynamicsHead(nn.Module):
    """Prédit a_t depuis (z_t, z_{t+1}) avec max-pool spatial (force l'encodage de l'agent)."""

    def __init__(self, latent_ch=LATENT_CH, num_actions=NUM_ACTIONS):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(latent_ch * 3, 32, kernel_size=3, padding=1), nn.ReLU())
        self.fc = nn.Linear(32, num_actions)

    def forward(self, z_t, z_next):
        h = self.conv(torch.cat([z_t, z_next, z_next - z_t], dim=1))
        return self.fc(h.amax(dim=(2, 3)))


class ResidualGatedPredictor(nn.Module):
    """z_{t+1} = z_t + sigmoid(g) * delta, avec (g, delta) = f_3x3(z_t, emb(a_t)) ; démarre à l'identité."""

    def __init__(self, latent_ch=LATENT_CH, num_actions=NUM_ACTIONS, hidden=64):
        super().__init__()
        self.act_emb = nn.Embedding(num_actions, latent_ch)
        self.body = nn.Sequential(
            nn.Conv2d(latent_ch * 2, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Conv2d(hidden, latent_ch * 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, z, action):
        B, C, H, W = z.shape
        a_map = self.act_emb(action).view(B, C, 1, 1).expand(B, C, H, W)
        gate, delta = self.head(self.body(torch.cat([z, a_map], dim=1))).chunk(2, dim=1)
        return z + torch.sigmoid(gate) * delta


def vicreg_loss(z):
    B, C, H, W = z.shape
    zf = z.permute(0, 2, 3, 1).reshape(-1, C)
    std = torch.sqrt(zf.var(dim=0) + 1e-4)
    loss_var = F.relu(1.0 - std).mean()
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return loss_var, (off**2).sum() / C, std.mean().item()


@torch.no_grad()
def effective_rank(z):
    C = z.shape[1]
    zf = z.permute(0, 2, 3, 1).reshape(-1, C).float().cpu()
    zc = zf - zf.mean(dim=0, keepdim=True)
    eig = torch.linalg.eigvalsh((zc.T @ zc) / max(1, zc.shape[0] - 1)).clamp(min=1e-12)
    p = eig / eig.sum()
    return math.exp(-(p * torch.log(p)).sum().item())


def train_world_model(env_name="MiniGrid-Empty-8x8-v0", epochs_p1=250, epochs_p2=400, seed_base=10_000, log=print):
    """Phase 1 : encodeur 1x1 + dynamique inverse + VICReg. Phase 2 : encodeur figé, prédicteur sur K=5 pas."""
    t0 = time.perf_counter()
    trajs = collect_trajectories(env_name, n_episodes=100, max_steps=40, seed_base=seed_base)
    enc = LocalPatchEncoder().to(DEVICE)
    inv_head = InverseDynamicsHead().to(DEVICE)
    pred = ResidualGatedPredictor().to(DEVICE)
    info = {}

    opt_enc = torch.optim.Adam(list(enc.parameters()) + list(inv_head.parameters()), lr=2e-3)
    for ep in range(1, epochs_p1 + 1):
        obs_seq, act_seq = sample_rollout_batch(trajs, 64, K_STEPS)
        z_0, z_1 = enc(obs_seq[:, 0]), enc(obs_seq[:, 1])
        logits_a = inv_head(z_0, z_1)
        loss_inv = F.cross_entropy(logits_a, act_seq[:, 0])
        loss_var, loss_cov, z_std = vicreg_loss(z_0)
        loss = loss_inv + 0.1 * loss_var + 0.02 * loss_cov
        opt_enc.zero_grad()
        loss.backward()
        opt_enc.step()
        if ep % 50 == 0:
            with torch.no_grad():
                inv_acc = (logits_a.argmax(dim=-1) == act_seq[:, 0]).float().mean().item()
                rank = effective_rank(z_0)
            log(f"[Phase 1 - Enc] Ep {ep:03d} | inv_acc: {inv_acc * 100:.1f}% | z_std: {z_std:.2f} | eff_rank: {rank:.1f}/{LATENT_CH}")
            info.update(inv_acc=inv_acc, z_std=z_std, eff_rank=rank)
    t1 = time.perf_counter()

    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)

    opt_pred = torch.optim.Adam(pred.parameters(), lr=1e-3)
    for ep in range(1, epochs_p2 + 1):
        obs_seq, act_seq = sample_rollout_batch(trajs, 64, K_STEPS)
        with torch.no_grad():
            z_0 = enc(obs_seq[:, 0])
            z_targets = [enc(obs_seq[:, k]) for k in range(1, K_STEPS + 1)]
        z, z_prev_tgt, loss_pred = z_0, z_0, 0.0
        for k in range(K_STEPS):
            z = pred(z, act_seq[:, k])
            changed = ((z_targets[k] - z_prev_tgt).norm(dim=1, keepdim=True) > 0.05).float()
            loss_pred = loss_pred + ((1.0 + 10.0 * changed) * (z - z_targets[k]) ** 2).mean()
            z_prev_tgt = z_targets[k]
        loss_pred = loss_pred / K_STEPS
        opt_pred.zero_grad()
        loss_pred.backward()
        opt_pred.step()
        if ep % 100 == 0:
            log(f"[Phase 2 - Pred] Ep {ep:03d} | loss: {loss_pred.item():.5f}")
    pred.eval()
    t2 = time.perf_counter()
    info.update(time_phase1_s=t1 - t0, time_phase2_s=t2 - t1, time_total_s=t2 - t0,
                n_params_enc=sum(p.numel() for p in enc.parameters()),
                n_params_pred=sum(p.numel() for p in pred.parameters()))
    return enc, pred, info


@torch.no_grad()
def evaluate_world_model(enc, pred, env_name, seed_base, n_episodes=60, max_steps=40, n_windows=512):
    """pred/id(t+k) sur des trajectoires aléatoires jamais vues.

    id = la copie (z_{t+k} ~ z_t). Ratio < 1 : le modèle bat la copie. On mesure aussi le ratio
    restreint aux cases qui changent réellement entre t et t+k (règle du projet).
    """
    state = random.getstate()
    random.seed(seed_base)
    trajs = collect_trajectories(env_name, n_episodes=n_episodes, max_steps=max_steps, seed_base=seed_base)
    obs_seq, act_seq = sample_rollout_batch(trajs, n_windows, K_STEPS)
    random.setstate(state)
    z0 = enc(obs_seq[:, 0])
    z = z0
    out = {}
    for k in range(K_STEPS):
        z = pred(z, act_seq[:, k])
        tgt = enc(obs_seq[:, k + 1])
        err_p = ((z - tgt) ** 2).sum(dim=1)
        err_i = ((z0 - tgt) ** 2).sum(dim=1)
        moving = (tgt - z0).norm(dim=1) > 0.05
        out[f"t+{k + 1}"] = {
            "pred_over_id": float(err_p.mean() / (err_i.mean() + 1e-12)),
            "pred_over_id_moving": float(err_p[moving].mean() / (err_i[moving].mean() + 1e-12)) if moving.any() else None,
            "frac_moving_cells": float(moving.float().mean()),
        }
    return out
