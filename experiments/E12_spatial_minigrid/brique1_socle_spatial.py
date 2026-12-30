import math
import random
import gymnasium as gym
import minigrid  # noqa: F401
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
import torch
import torch.nn as nn
import torch.nn.functional as F

ENV_NAME = "MiniGrid-Empty-8x8-v0"
NUM_ACTIONS = 3  # 0: gauche, 1: droite, 2: avancer
LATENT_CH = 16
K_STEPS = 5
BATCH_SIZE = 64
EPOCHS = 250

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


def obs_to_onehot(obs):
    """Convertit la grille MiniGrid (H, W, 3) en tenseur binaire (21, H, W)."""
    t = torch.from_numpy(obs).long()
    obj = F.one_hot(t[:, :, 0].clamp(0, 10), num_classes=11)
    col = F.one_hot(t[:, :, 1].clamp(0, 5), num_classes=6)
    sta = F.one_hot(t[:, :, 2].clamp(0, 3), num_classes=4)
    return torch.cat([obj, col, sta], dim=-1).float().permute(2, 0, 1)


def collect_trajectories(env_name, n_episodes=80, max_steps=40):
    env = ImgObsWrapper(FullyObsWrapper(gym.make(env_name)))
    trajs = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        frames = [obs_to_onehot(obs)]
        actions = []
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


class SpatialEncoder(nn.Module):
    def __init__(self, in_ch=21, latent_ch=LATENT_CH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, latent_ch, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


class GatedPredictor(nn.Module):
    def __init__(self, latent_ch=LATENT_CH, num_actions=NUM_ACTIONS):
        super().__init__()
        self.act_emb = nn.Embedding(num_actions, latent_ch)
        self.net = nn.Sequential(
            nn.Conv2d(latent_ch * 2, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, latent_ch * 2, kernel_size=3, padding=1),
        )

    def forward(self, z, action):
        B, C, H, W = z.shape
        a_map = self.act_emb(action).view(B, C, 1, 1).expand(B, C, H, W)
        out = self.net(torch.cat([z, a_map], dim=1))
        gate, delta = out.chunk(2, dim=1)
        return torch.sigmoid(gate) * z + delta


class InverseDynamicsHead(nn.Module):
    """Predit a_t depuis (z_t, z_{t+1}) avec max-pool spatial (force l'encodage de l'agent)."""
    def __init__(self, latent_ch=LATENT_CH, num_actions=NUM_ACTIONS):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(latent_ch * 3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.fc = nn.Linear(32, num_actions)

    def forward(self, z_t, z_next):
        h = self.conv(torch.cat([z_t, z_next, z_next - z_t], dim=1))
        h = h.amax(dim=(2, 3))
        return self.fc(h)


def vicreg_loss(z):
    B, C, H, W = z.shape
    zf = z.permute(0, 2, 3, 1).reshape(-1, C)
    std = torch.sqrt(zf.var(dim=0) + 1e-4)
    loss_var = F.relu(1.0 - std).mean()
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    loss_cov = (off ** 2).sum() / C
    return loss_var, loss_cov, std.mean().item()


@torch.no_grad()
def effective_rank(z):
    B, C, H, W = z.shape
    zf = z.permute(0, 2, 3, 1).reshape(-1, C).float().cpu()
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=1e-12)
    p = eigvals / eigvals.sum()
    return math.exp(-(p * torch.log(p)).sum().item())


def sample_rollout_batch(trajs, batch_size, k_steps):
    obs_seq, act_seq = [], []
    for _ in range(batch_size):
        frames, actions = random.choice(trajs)
        t0 = random.randint(0, len(actions) - k_steps)
        obs_seq.append(frames[t0 : t0 + k_steps + 1])
        act_seq.append(actions[t0 : t0 + k_steps])
    return torch.stack(obs_seq).to(DEVICE), torch.stack(act_seq).to(DEVICE)


class AvgGoalProbe(nn.Module):
    """Approche E11 : moyenne globale."""
    def __init__(self, latent_ch=LATENT_CH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_ch * 2, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, z, z_g):
        return self.net(torch.cat([z.mean(dim=(2, 3)), z_g.mean(dim=(2, 3))], dim=-1)).squeeze(-1)


class SpatialGoalProbe(nn.Module):
    """Approche E12 : comparaison locale + max-pool spatial."""
    def __init__(self, latent_ch=LATENT_CH):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(latent_ch * 3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.fc = nn.Linear(64, 1)

    def forward(self, z, z_g):
        h = self.conv(torch.cat([z, z_g, z_g - z], dim=1))
        pooled = torch.cat([h.amax(dim=(2, 3)), h.mean(dim=(2, 3))], dim=-1)
        return self.fc(pooled).squeeze(-1)


def main():
    print(f"Device: {DEVICE} | Env: {ENV_NAME}")
    trajs = collect_trajectories(ENV_NAME)
    print(f"Trajectoires collectees: {len(trajs)}")

    enc = SpatialEncoder().to(DEVICE)
    t_enc = SpatialEncoder().to(DEVICE)
    t_enc.load_state_dict(enc.state_dict())
    pred = GatedPredictor().to(DEVICE)
    inv_head = InverseDynamicsHead().to(DEVICE)

    opt = torch.optim.Adam(
        list(enc.parameters()) + list(pred.parameters()) + list(inv_head.parameters()),
        lr=1e-3,
    )

    for ep in range(1, EPOCHS + 1):
        obs_seq, act_seq = sample_rollout_batch(trajs, BATCH_SIZE, K_STEPS)
        z = enc(obs_seq[:, 0])
        z_0 = z

        loss_pred = 0.0
        with torch.no_grad():
            z_targets = [t_enc(obs_seq[:, k]) for k in range(1, K_STEPS + 1)]

        for k in range(K_STEPS):
            z = pred(z, act_seq[:, k])
            loss_pred = loss_pred + F.mse_loss(z, z_targets[k])
        loss_pred = loss_pred / K_STEPS

        # Dynamique inverse sur le pas 0 -> 1 (enc en ligne pour guider l'encodeur)
        z_1_online = enc(obs_seq[:, 1])
        logits_a = inv_head(z_0, z_1_online)
        loss_inv = F.cross_entropy(logits_a, act_seq[:, 0])

        loss_var, loss_cov, z_std = vicreg_loss(z_0)
        loss = loss_pred + 0.5 * loss_inv + 0.5 * loss_var + 0.05 * loss_cov

        opt.zero_grad()
        loss.backward()
        opt.step()

        for p, tp in zip(enc.parameters(), t_enc.parameters()):
            tp.data.mul_(0.99).add_(p.data, alpha=0.01)

        if ep % 50 == 0:
            with torch.no_grad():
                z_t0 = t_enc(obs_seq[:, 0])
                id_err1 = F.mse_loss(z_t0, z_targets[0]).item()
                pred_err1 = F.mse_loss(pred(z_t0, act_seq[:, 0]), z_targets[0]).item()
                inv_acc = (logits_a.argmax(dim=-1) == act_seq[:, 0]).float().mean().item()
                rank = effective_rank(z_t0)
            print(
                f"Ep {ep:03d} | pred/id(t+1): {pred_err1 / (id_err1 + 1e-8):.3f} | "
                f"inv_acc: {inv_acc * 100:.1f}% | z_std: {z_std:.2f} | eff_rank: {rank:.1f}/{LATENT_CH}"
            )

    # --- DUEL : AvgPool (E11) vs Spatial (E12) sur distance en pas (1..12) ---
    print("\n--- Test sonde distance au but : AvgPool (E11) vs Spatial (E12) ---")
    probes = {"AvgPool (E11)": AvgGoalProbe().to(DEVICE), "Spatial (E12)": SpatialGoalProbe().to(DEVICE)}
    opts = {k: torch.optim.Adam(m.parameters(), lr=2e-3) for k, m in probes.items()}

    def sample_dist_batch(bs=64):
        xs, gs, ds = [], [], []
        for _ in range(bs):
            frames, _ = random.choice(trajs)
            t1 = random.randint(0, len(frames) - 13)
            d = random.randint(1, 12)
            xs.append(frames[t1])
            gs.append(frames[t1 + d])
            ds.append(float(d))
        return torch.stack(xs).to(DEVICE), torch.stack(gs).to(DEVICE), torch.tensor(ds, device=DEVICE)

    for _ in range(150):
        x, g, d = sample_dist_batch()
        with torch.no_grad():
            zx, zg = t_enc(x), t_enc(g)
        for name, probe in probes.items():
            err = F.mse_loss(probe(zx, zg), d)
            opts[name].zero_grad()
            err.backward()
            opts[name].step()

    with torch.no_grad():
        x, g, d = sample_dist_batch(256)
        zx, zg = t_enc(x), t_enc(g)
        for name, probe in probes.items():
            mae = F.l1_loss(probe(zx, zg), d).item()
            print(f"{name:15s} | MAE distance au but: {mae:.2f} pas")


if __name__ == "__main__":
    main()