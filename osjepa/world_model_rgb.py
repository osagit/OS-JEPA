"""Modèle du monde sur pixels RGB bruts (J15), repris de E12/test_jepa_subgoal_rgb.py.

Observation : RGBImgObsWrapper(tile_size=8) sur la grille complète, rendue avec highlight=False
(pas de cône de vue surligné). highlight est un argument de rendu de MiniGridEnv : il ne change ni
la dynamique, ni les récompenses, ni max_steps.
"""

import math
import random
import time

import gymnasium as gym
import minigrid  # noqa: F401
import torch
import torch.nn as nn
import torch.nn.functional as F
from minigrid.wrappers import ImgObsWrapper, RGBImgObsWrapper

from osjepa import DEVICE
from osjepa.world_model import K_STEPS, LATENT_CH, NUM_ACTIONS, effective_rank

TILE_SIZE = 8


def make_rgb_env(env_name, **kwargs):
    return ImgObsWrapper(RGBImgObsWrapper(gym.make(env_name, highlight=False, **kwargs), tile_size=TILE_SIZE))


def rgb_to_tensor(obs):
    """Image (H*8, W*8, 3) uint8 -> tenseur (3, H*8, W*8) dans [0, 1]."""
    return torch.from_numpy(obs.copy()).float().permute(2, 0, 1) / 255.0


class RGBPatchEncoder(nn.Module):
    """Chaque tuile 8x8 est encodée indépendamment (conv stride 8, puis 1x1) : latent H x W."""

    def __init__(self, latent_ch=LATENT_CH, tile_size=TILE_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=tile_size, stride=tile_size), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=1), nn.ReLU(),
            nn.Conv2d(32, latent_ch, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


class MotionWeightedInverseDynamics(nn.Module):
    """Dynamique inverse avec pooling pondéré par ||z_{t+1} - z_t|| (évite la dilution par les tuiles statiques)."""

    def __init__(self, latent_ch=LATENT_CH, num_actions=NUM_ACTIONS):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(latent_ch * 2, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=1), nn.ReLU(),
        )
        self.fc = nn.Linear(32, num_actions)

    def forward(self, z_t, z_n):
        diff = z_n - z_t
        h = self.conv(torch.cat([z_t, diff], dim=1))
        w = diff.norm(dim=1, keepdim=True)
        w = w / (w.sum(dim=(2, 3), keepdim=True) + 1e-4)
        return self.fc((h * w).sum(dim=(2, 3)))


class GatedPredictorRGB(nn.Module):
    """z_{t+1} = z_t + sigmoid(g) * delta ; corps 3x3, têtes 1x1, biais de porte initial -2."""

    def __init__(self, latent_ch=LATENT_CH, num_actions=NUM_ACTIONS):
        super().__init__()
        self.act_emb = nn.Embedding(num_actions, 8)
        self.body = nn.Sequential(
            nn.Conv2d(latent_ch + 8, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.delta_head = nn.Conv2d(64, latent_ch, kernel_size=1)
        self.gate_head = nn.Conv2d(64, latent_ch, kernel_size=1)
        nn.init.constant_(self.gate_head.bias, -2.0)

    def forward(self, z_t, action):
        B, _, H, W = z_t.shape
        a = self.act_emb(action).view(B, 8, 1, 1).expand(B, 8, H, W)
        h = self.body(torch.cat([z_t, a], dim=1))
        return z_t + torch.sigmoid(self.gate_head(h)) * self.delta_head(h)


def log_cosh_loss(pred_z, target_z, beta=0.2):
    """Perte log-cosh bornée (esprit ReJEPA), forme numériquement stable."""
    d = (pred_z - target_z).abs() / beta
    return (beta * (d + F.softplus(-2.0 * d) - math.log(2.0))).mean()


def collect_rgb_trajectories(env_name, n_episodes, max_steps, seed_base):
    env = make_rgb_env(env_name)
    trajs = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        frames, actions = [rgb_to_tensor(obs)], []
        for _ in range(max_steps):
            a = random.randint(0, NUM_ACTIONS - 1)
            obs, _, term, trunc, _ = env.step(a)
            actions.append(a)
            frames.append(rgb_to_tensor(obs))
            if term or trunc:
                break
        if len(actions) >= K_STEPS:
            trajs.append((torch.stack(frames), torch.tensor(actions, dtype=torch.long)))
    env.close()
    return trajs


def _batch(trajs, batch_size, k):
    fs, acts = [], []
    for _ in range(batch_size):
        frames, actions = random.choice(trajs)
        t = random.randint(0, len(actions) - k)
        fs.append(frames[t : t + k + 1])
        acts.append(actions[t : t + k])
    return torch.stack(fs).to(DEVICE), torch.stack(acts).to(DEVICE)


def _encode_seq(enc, frames):
    B, T, C, H, W = frames.shape
    return enc(frames.view(B * T, C, H, W)).view(B, T, LATENT_CH, H // TILE_SIZE, W // TILE_SIZE)


def train_rgb_world_model(env_name="MiniGrid-Empty-8x8-v0", epochs_p1=250, epochs_p2=600, seed_base=10_000, log=print):
    """Phase 1 : encodeur + dynamique inverse pondérée + isométrie locale pixels/latent (sans décodeur).
    Phase 2 : encodeur figé, prédicteur gated sur 5 pas en boucle ouverte, perte log-cosh (beta = 0.2)."""
    t0 = time.perf_counter()
    trajs = collect_rgb_trajectories(env_name, n_episodes=80, max_steps=40, seed_base=seed_base)
    enc, inv, pred = RGBPatchEncoder().to(DEVICE), MotionWeightedInverseDynamics().to(DEVICE), GatedPredictorRGB().to(DEVICE)
    info = {}
    P = 3 * TILE_SIZE * TILE_SIZE

    opt1 = torch.optim.Adam(list(enc.parameters()) + list(inv.parameters()), lr=2e-3)
    for ep in range(1, epochs_p1 + 1):
        frames, acts = _batch(trajs, 64, 1)
        x_t, x_n = frames[:, 0], frames[:, 1]
        z_t, z_n = enc(x_t), enc(x_n)
        logits = inv(z_t, z_n)
        loss_inv = F.cross_entropy(logits, acts[:, 0])
        # Isométrie locale : la distance latente entre tuiles suit la distance en pixels
        # (paires aléatoires + paires temporelles t -> t+1 sur les tuiles qui changent).
        p_t = F.unfold(x_t, kernel_size=TILE_SIZE, stride=TILE_SIZE).transpose(1, 2).reshape(-1, P)
        p_n = F.unfold(x_n, kernel_size=TILE_SIZE, stride=TILE_SIZE).transpose(1, 2).reshape(-1, P)
        zt_f = z_t.permute(0, 2, 3, 1).reshape(-1, LATENT_CH)
        zn_f = z_n.permute(0, 2, 3, 1).reshape(-1, LATENT_CH)
        i1 = torch.randint(0, p_t.shape[0], (256,), device=DEVICE)
        i2 = torch.randint(0, p_t.shape[0], (256,), device=DEVICE)
        with torch.no_grad():
            d_pix_r = (p_t[i1] - p_t[i2]).pow(2).mean(-1).add(1e-8).sqrt() * 2.0
        d_z_r = (zt_f[i1] - zt_f[i2]).pow(2).mean(-1).add(1e-8).sqrt()
        pix_diff = (p_n - p_t).pow(2).mean(-1).add(1e-8).sqrt()
        active = torch.nonzero(pix_diff > 1e-3, as_tuple=False).squeeze(-1)
        if active.numel() > 0:
            d_z_a = (zn_f[active] - zt_f[active]).pow(2).mean(-1).add(1e-8).sqrt()
            loss_iso = 0.5 * (F.mse_loss(d_z_r, d_pix_r) + F.mse_loss(d_z_a, pix_diff[active].detach() * 2.0))
        else:
            loss_iso = F.mse_loss(d_z_r, d_pix_r)
        loss = loss_inv + loss_iso + 1e-2 * z_t.pow(2).mean()
        opt1.zero_grad()
        loss.backward()
        opt1.step()
        if ep % 50 == 0:
            with torch.no_grad():
                acc = (logits.argmax(-1) == acts[:, 0]).float().mean().item()
                rank = effective_rank(z_t)
                std = z_t.std(dim=(0, 2, 3)).mean().item()
            log(f"[RGB Phase 1 - Enc] Ep {ep:03d} | inv_acc: {acc * 100:5.1f}% | iso: {loss_iso.item():.4f} | z_std: {std:.2f} | eff_rank: {rank:.1f}/{LATENT_CH}")
            info.update(inv_acc=acc, z_std=std, eff_rank=rank)
    t1 = time.perf_counter()

    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    opt2 = torch.optim.Adam(pred.parameters(), lr=2e-3)
    for ep in range(1, epochs_p2 + 1):
        frames, acts = _batch(trajs, 64, K_STEPS)
        with torch.no_grad():
            zs = _encode_seq(enc, frames)
        z, loss = zs[:, 0], 0.0
        for k in range(K_STEPS):
            z = pred(z, acts[:, k])
            loss = loss + log_cosh_loss(z, zs[:, k + 1], beta=0.2)
        loss = loss / K_STEPS
        opt2.zero_grad()
        loss.backward()
        opt2.step()
        if ep % 100 == 0:
            log(f"[RGB Phase 2 - Pred] Ep {ep:03d} | loss: {loss.item():.5f}")
    pred.eval()
    t2 = time.perf_counter()
    info.update(time_phase1_s=t1 - t0, time_phase2_s=t2 - t1, time_total_s=t2 - t0,
                n_params_enc=sum(p.numel() for p in enc.parameters()),
                n_params_pred=sum(p.numel() for p in pred.parameters()))
    return enc, pred, info


@torch.no_grad()
def self_calibrate_rgb(enc, env_name="MiniGrid-Empty-8x8-v0"):
    """4 rotations à droite sur place ; « moi » = la case dont les 4 vues sont toutes distinctes."""
    env = make_rgb_env(env_name)
    obs, _ = env.reset(seed=0)
    zs = []
    for _ in range(4):
        zs.append(enc(rgb_to_tensor(obs).unsqueeze(0).to(DEVICE))[0])
        obs, _, _, _, _ = env.step(1)
    env.close()
    zs = torch.stack(zs)
    pair = torch.stack([(zs[i] - zs[j]).norm(dim=0) for i in range(4) for j in range(i + 1, 4)]).min(dim=0).values
    idx = int(pair.argmax().item())
    W = pair.shape[1]
    return zs[:, :, idx // W, idx % W].clone()


@torch.no_grad()
def encode_rgb(enc, obs):
    return enc(rgb_to_tensor(obs).unsqueeze(0).to(DEVICE))[0]


@torch.no_grad()
def evaluate_world_model_rgb(enc, pred, env_name, seed_base, n_episodes=60, max_steps=40, n_windows=512):
    """Même mesure que world_model.evaluate_world_model (pred / copie, global et cases qui bougent), en RGB."""
    state = random.getstate()
    random.seed(seed_base)
    trajs = collect_rgb_trajectories(env_name, n_episodes=n_episodes, max_steps=max_steps, seed_base=seed_base)
    out = {}
    errs_p, errs_i, movs = [[] for _ in range(K_STEPS)], [[] for _ in range(K_STEPS)], [[] for _ in range(K_STEPS)]
    for _ in range(n_windows // 64):
        frames, acts = _batch(trajs, 64, K_STEPS)
        zs = _encode_seq(enc, frames)
        z0, z = zs[:, 0], zs[:, 0]
        for k in range(K_STEPS):
            z = pred(z, acts[:, k])
            tgt = zs[:, k + 1]
            errs_p[k].append(((z - tgt) ** 2).sum(dim=1))
            errs_i[k].append(((z0 - tgt) ** 2).sum(dim=1))
            movs[k].append((tgt - z0).norm(dim=1) > 0.05)
    random.setstate(state)
    for k in range(K_STEPS):
        ep_, ei, mv = torch.cat(errs_p[k]), torch.cat(errs_i[k]), torch.cat(movs[k])
        out[f"t+{k + 1}"] = {
            "pred_over_id": float(ep_.mean() / (ei.mean() + 1e-12)),
            "pred_over_id_moving": float(ep_[mv].mean() / (ei[mv].mean() + 1e-12)) if mv.any() else None,
            "frac_moving_cells": float(mv.float().mean()),
        }
    return out
