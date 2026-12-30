import argparse
import math
import random
import time
import gymnasium as gym
import minigrid  # noqa: F401
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
import torch
import torch.nn as nn
import torch.nn.functional as F

from brique1_socle_spatial import DEVICE, LATENT_CH, NUM_ACTIONS, obs_to_onehot
from brique3_saillance_affordance import train_world_model


# ============================================================================
# 1. Les 3 architectures candidates (a encodeur fige identique)
# ============================================================================
class ConwayPredictor(nn.Module):
    """Automate cellulaire neuronal 3x3 residuel (sans porte)."""
    def __init__(self, latent_ch=LATENT_CH, num_actions=NUM_ACTIONS):
        super().__init__()
        self.act_emb = nn.Embedding(num_actions, 8)
        self.net = nn.Sequential(
            nn.Conv2d(latent_ch + 8, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, latent_ch, kernel_size=1),
        )

    def forward(self, z_t, action):
        B, _, H, W = z_t.shape
        a = self.act_emb(action).view(B, 8, 1, 1).expand(B, 8, H, W)
        return z_t + self.net(torch.cat([z_t, a], dim=1))


class GatedPredictor(nn.Module):
    """Predicteur 3x3 residuel a porte (J10 / J12)."""
    def __init__(self, latent_ch=LATENT_CH, num_actions=NUM_ACTIONS):
        super().__init__()
        self.act_emb = nn.Embedding(num_actions, 8)
        self.body = nn.Sequential(
            nn.Conv2d(latent_ch + 8, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.delta_head = nn.Conv2d(64, latent_ch, kernel_size=1)
        self.gate_head = nn.Conv2d(64, latent_ch, kernel_size=1)
        nn.init.constant_(self.gate_head.bias, -2.0)

    def forward(self, z_t, action):
        B, _, H, W = z_t.shape
        a = self.act_emb(action).view(B, 8, 1, 1).expand(B, 8, H, W)
        h = self.body(torch.cat([z_t, a], dim=1))
        gate = torch.sigmoid(self.gate_head(h))
        return z_t + gate * self.delta_head(h)


class SpatialTransformerPredictor(nn.Module):
    """Transformer spatial residuel sur les tokens (H*W) de la grille."""
    def __init__(self, latent_ch=LATENT_CH, num_actions=NUM_ACTIONS, d_model=64, nhead=4):
        super().__init__()
        self.act_emb = nn.Embedding(num_actions, 8)
        self.in_proj = nn.Linear(latent_ch + 8, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            dropout=0.0, batch_first=True, activation="relu"
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.out_proj = nn.Linear(d_model, latent_ch)

    def forward(self, z_t, action):
        B, C, H, W = z_t.shape
        a = self.act_emb(action).view(B, 8, 1, 1).expand(B, 8, H, W)
        tokens = torch.cat([z_t, a], dim=1).permute(0, 2, 3, 1).reshape(B, H * W, C + 8)
        h = self.in_proj(tokens) + self.pos_emb[:, : H * W, :]
        h = self.encoder(h)
        delta = self.out_proj(h).reshape(B, H, W, C).permute(0, 3, 1, 2)
        return z_t + delta


# ============================================================================
# 2. Collecte et evaluation strictes (train / test separes)
# ============================================================================
def collect_latent_trajs(enc, env_name, n_episodes, max_steps=40, seed_offset=0):
    env = ImgObsWrapper(FullyObsWrapper(gym.make(env_name)))
    trajs = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        frames = [obs_to_onehot(obs)]
        actions = []
        for _ in range(max_steps):
            a = random.randint(0, NUM_ACTIONS - 1)
            obs, _, term, trunc, _ = env.step(a)
            actions.append(a)
            frames.append(obs_to_onehot(obs))
            if term or trunc:
                break
        if len(actions) >= 5:
            with torch.no_grad():
                zs = enc(torch.stack(frames).to(DEVICE))
            trajs.append((zs.cpu(), torch.tensor(actions, dtype=torch.long)))
    env.close()
    return trajs


def sample_latent_batch(trajs, batch_size=64, k_steps=5):
    zs_list, acts_list = [], []
    for _ in range(batch_size):
        zs, acts = random.choice(trajs)
        t = random.randint(0, len(acts) - k_steps)
        zs_list.append(zs[t : t + k_steps + 1])
        acts_list.append(acts[t : t + k_steps])
    return torch.stack(zs_list).to(DEVICE), torch.stack(acts_list).to(DEVICE)


def train_and_eval_predictor(name, model, train_trajs, test_trajs, epochs=300):
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        zs, acts = sample_latent_batch(train_trajs, batch_size=64, k_steps=5)
        z_cur = zs[:, 0]
        loss = 0.0
        for k in range(5):
            z_cur = model(z_cur, acts[:, k])
            loss = loss + F.mse_loss(z_cur, zs[:, k + 1])
        loss = loss / 5.0
        opt.zero_grad()
        loss.backward()
        opt.step()
    train_time = time.perf_counter() - t0

    model.eval()
    zs_test, acts_test = sample_latent_batch(test_trajs, batch_size=256, k_steps=5)
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        z_cur = zs_test[:, 0]
        for k in range(5):
            z_cur = model(z_cur, acts_test[:, k])
            if k == 0:
                z_p1 = z_cur
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        id1 = F.mse_loss(zs_test[:, 0], zs_test[:, 1]).item() + 1e-8
        id5 = F.mse_loss(zs_test[:, 0], zs_test[:, 5]).item() + 1e-8
        r1 = F.mse_loss(z_p1, zs_test[:, 1]).item() / id1
        r5 = F.mse_loss(z_cur, zs_test[:, 5]).item() / id5

    print(f"  [{name:11s}] params: {n_params:6d} | t+1: {r1:.4f} | t+5: {r5:.4f} | train: {train_time:4.1f}s | inf: {inf_ms:5.2f}ms")
    return r1, r5, train_time, inf_ms


def run_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    print(f"\n================ DUEL GRAINE {seed} ================")
    enc, _ = train_world_model("MiniGrid-Empty-8x8-v0", epochs_p1=250, epochs_p2=1)
    for p in enc.parameters():
        p.requires_grad = False
    enc.eval()

    train_trajs = collect_latent_trajs(enc, "MiniGrid-Empty-8x8-v0", n_episodes=80, seed_offset=1000 + seed)
    test_trajs = collect_latent_trajs(enc, "MiniGrid-Empty-8x8-v0", n_episodes=40, seed_offset=9000 + seed)

    models = {
        "Conway": ConwayPredictor().to(DEVICE),
        "Gated": GatedPredictor().to(DEVICE),
        "Transformer": SpatialTransformerPredictor().to(DEVICE),
    }
    res = {}
    for name, m in models.items():
        res[name] = train_and_eval_predictor(name, m, train_trajs, test_trajs, epochs=300)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="42,123,7")
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    all_res = [run_seed(sd) for sd in seeds]
    print(f"\n================ BILAN DUEL ({len(seeds)} graines) ================")
    for name in ["Conway", "Gated", "Transformer"]:
        r1s = [r[name][0] for r in all_res]
        r5s = [r[name][1] for r in all_res]
        m1, m5 = sum(r1s) / len(r1s), sum(r5s) / len(r5s)
        s1 = math.sqrt(sum((x - m1) ** 2 for x in r1s) / len(r1s))
        s5 = math.sqrt(sum((x - m5) ** 2 for x in r5s) / len(r5s))
        print(f"  {name:11s} | pred/id(t+1): {m1:.4f} +/- {s1:.4f} | pred/id(t+5): {m5:.4f} +/- {s5:.4f}")


if __name__ == "__main__":
    main()
