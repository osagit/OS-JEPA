"""
Brique 3 - Boucle complete : Saillance + Planification latente + Memoire d'affordance
(100 % generique : aucune lecture de coordonnees MiniGrid, aucune regle sur les couleurs).

Entrainement en 2 phases :
- Phase 1 : Enc 1x1 + dynamique inverse (250 pas -> inv_acc ~ 100 %).
- Phase 2 : Enc 1x1 fige + ResidualGatedPredictor initialise a l'identite (z + delta) -> pred/id < 0.05.
- Planification : argmin spatial + penalite d'incertitude (impossible de hacker le flou).
"""

import itertools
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
    NUM_ACTIONS,
    InverseDynamicsHead,
    collect_trajectories,
    effective_rank,
    obs_to_onehot,
    sample_rollout_batch,
    vicreg_loss,
)
from brique2b_saillance_test import LocalPatchEncoder, compute_rarity_map

HORIZON = 2
ALL_ACTION_SEQS = torch.tensor(
    list(itertools.product(range(NUM_ACTIONS), repeat=HORIZON)),
    dtype=torch.long,
    device=DEVICE,
)  # (81, 4)


class ResidualGatedPredictor(nn.Module):
    """Predicteur residuel initialise a l'identite : z_{t+1} = z_t + sigmoid(gate) * delta."""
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
        # Demarre exactement a l'identite (pred/id = 1.000, zero choc sur le decor immobile)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, z, action):
        B, C, H, W = z.shape
        a_map = self.act_emb(action).view(B, C, 1, 1).expand(B, C, H, W)
        out = self.head(self.body(torch.cat([z, a_map], dim=1)))
        gate, delta = out.chunk(2, dim=1)
        return z + torch.sigmoid(gate) * delta


def train_world_model(env_name="MiniGrid-Empty-8x8-v0", epochs_p1=250, epochs_p2=400):
    trajs = collect_trajectories(env_name, n_episodes=100, max_steps=40)
    enc = LocalPatchEncoder().to(DEVICE)
    inv_head = InverseDynamicsHead().to(DEVICE)
    pred = ResidualGatedPredictor().to(DEVICE)

    # --- Phase 1 : Stabiliser l'encodeur local 1x1 ---
    opt_enc = torch.optim.Adam(list(enc.parameters()) + list(inv_head.parameters()), lr=2e-3)
    for ep in range(1, epochs_p1 + 1):
        obs_seq, act_seq = sample_rollout_batch(trajs, 64, K_STEPS)
        z_0 = enc(obs_seq[:, 0])
        z_1 = enc(obs_seq[:, 1])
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
            print(f"[Phase 1 - Enc] Ep {ep:03d} | inv_acc: {inv_acc * 100:.1f}% | z_std: {z_std:.2f} | eff_rank: {rank:.1f}/{LATENT_CH}")

    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)

    # --- Phase 2 : Entrainer ResidualGatedPredictor sur cibles latentes 100 % fixes ---
    opt_pred = torch.optim.Adam(pred.parameters(), lr=1e-3)
    for ep in range(1, epochs_p2 + 1):
        obs_seq, act_seq = sample_rollout_batch(trajs, 64, K_STEPS)
        with torch.no_grad():
            z_0 = enc(obs_seq[:, 0])
            z_targets = [enc(obs_seq[:, k]) for k in range(1, K_STEPS + 1)]

        z = z_0
        z_prev_tgt = z_0
        loss_pred = 0.0
        for k in range(K_STEPS):
            z = pred(z, act_seq[:, k])
            changed = ((z_targets[k] - z_prev_tgt).norm(dim=1, keepdim=True) > 0.05).float()
            w = 1.0 + 10.0 * changed
            loss_pred = loss_pred + (w * (z - z_targets[k]) ** 2).mean()
            z_prev_tgt = z_targets[k]
        loss_pred = loss_pred / K_STEPS

        opt_pred.zero_grad()
        loss_pred.backward()
        opt_pred.step()

        if ep % 100 == 0:
            with torch.no_grad():
                id_err = F.mse_loss(z_0, z_targets[0]).item()
                pred_err = F.mse_loss(pred(z_0, act_seq[:, 0]), z_targets[0]).item()
                z_k = z_0
                for k in range(K_STEPS):
                    z_k = pred(z_k, act_seq[:, k])
                id_err_k = F.mse_loss(z_0, z_targets[-1]).item()
                pred_err_k = F.mse_loss(z_k, z_targets[-1]).item()
            print(
                f"[Phase 2 - Pred] Ep {ep:03d} | pred/id(t+1): {pred_err / (id_err + 1e-8):.4f} "
                f"| pred/id(t+{K_STEPS}): {pred_err_k / (id_err_k + 1e-8):.4f}"
            )

    pred.eval()
    return enc, pred


class AffordanceMemory:
    """Memorise la valence (satisfaction / douleur / neutre) des prototypes latents rencontres."""
    def __init__(self, match_radius=0.5):
        self.entries = []
        self.match_radius = match_radius

    def query_valence(self, z_patch):
        if not self.entries:
            return 0.5
        best_dist, best_val = 1e9, 0.5
        for proto, val, _ in self.entries:
            d = (z_patch - proto).norm().item()
            if d < best_dist:
                best_dist, best_val = d, val
        return best_val if best_dist < self.match_radius else 0.5

    def record(self, z_patch, valence):
        for entry in self.entries:
            if (z_patch - entry[0]).norm().item() < self.match_radius:
                n = entry[2] + 1
                entry[0] = (entry[0] * entry[2] + z_patch) / n
                entry[1] = 0.5 * entry[1] + 0.5 * valence
                entry[2] = n
                return
        self.entries.append([z_patch.detach().clone(), float(valence), 1])


@torch.no_grad()
def self_calibrate(enc, env):
    """L'agent pivote 4 fois sur place pour apprendre a se reconnaitre dans le latent."""
    obs, _ = env.reset()
    z_prev = enc(obs_to_onehot(obs).unsqueeze(0).to(DEVICE))[0]
    self_protos = []
    for _ in range(4):
        obs_next, _, _, _, _ = env.step(0)
        z_next = enc(obs_to_onehot(obs_next).unsqueeze(0).to(DEVICE))[0]
        motion = (z_next - z_prev).norm(dim=0)
        idx = motion.argmax().item()
        W = z_next.shape[2]
        sx, sy = idx // W, idx % W
        self_protos.append(z_next[:, sx, sy])
        z_prev = z_next
    return torch.stack(self_protos)


@torch.no_grad()
def locate_self_hard(z_batch, self_protos):
    """
    Localisation nette par argmin (empeche le piratage par le flou vers le centre).
    Retourne pos (B, 2) et match_err (B,) = distance au prototype 'moi' le plus proche.
    """
    B, C, H, W = z_batch.shape
    patches = z_batch.permute(0, 2, 3, 1).reshape(B, H * W, C)
    dists = torch.cdist(patches, self_protos.unsqueeze(0).expand(B, -1, -1), p=2).min(dim=-1).values  # (B, N)
    match_err, best_idx = dists.min(dim=-1)  # (B,)
    px = (best_idx // W).float()
    py = (best_idx % W).float()
    return torch.stack([px, py], dim=-1), match_err


@torch.no_grad()
def detect_external_targets(z_map, self_protos, min_rarity=0.35):
    """Repere les pics de rarete externes (en excluant les cases qui ressemblent a 'moi')."""
    C, H, W = z_map.shape
    rarity = compute_rarity_map(z_map)
    patches = z_map.permute(1, 2, 0).reshape(H * W, C)
    dist_self = torch.cdist(patches, self_protos, p=2).min(dim=-1).values.reshape(H, W)
    not_self = 1.0 - torch.exp(-3.0 * dist_self)
    ext_sal = rarity * not_self

    targets = []
    flat = ext_sal.reshape(-1)
    vals, idxs = torch.topk(flat, k=min(5, H * W))
    for v, idx in zip(vals.tolist(), idxs.tolist()):
        if v >= min_rarity:
            tx, ty = idx // W, idx % W
            targets.append(((tx, ty), z_map[:, tx, ty], v))
    return targets


@torch.no_grad()
def plan_action_to_target(pred, z_t, self_protos, target_xy):
    """Evalue les 81 sequences d'actions (horizon 4) dans le latent et choisit la meilleure 1ere action."""
    N = ALL_ACTION_SEQS.shape[0]
    z = z_t.unsqueeze(0).expand(N, -1, -1, -1).clone()
    target_vec = torch.tensor([float(target_xy[0]), float(target_xy[1])], device=DEVICE).view(1, 2)

    prev_pos, _ = locate_self_hard(z, self_protos)
    best_dist_along_traj = torch.full((N,), 1e9, device=DEVICE)
    invalid_pen = torch.zeros(N, device=DEVICE)
    step_bonus = torch.zeros(N, device=DEVICE)

    for k in range(HORIZON):
        z = pred(z, ALL_ACTION_SEQS[:, k])
        pos, err = locate_self_hard(z, self_protos)
        prev_dist = (prev_pos - target_vec).abs().sum(dim=-1)
        jump = (pos - prev_pos).abs().sum(dim=-1)
        # Garde-fou physique : rejeter teleportation (>1 case/pas) ou hallucination loin de la cible
        # (au contact d un objet inconnu, une incertitude est normale : il faut oser y entrer !)
        bad_step = (jump > 1.01) | ((err > 1.0) & (prev_dist > 1.5))
        invalid_pen = invalid_pen + bad_step.float() * 100.0
        dist = (pos - target_vec).abs().sum(dim=-1)
        best_dist_along_traj = torch.minimum(best_dist_along_traj, dist)
        step_bonus = step_bonus + dist * (0.05 * (HORIZON - k))
        prev_pos = pos

    final_pos, final_err = locate_self_hard(z, self_protos)
    final_dist = (final_pos - target_vec).abs().sum(dim=-1)
    cost = final_dist + 0.5 * best_dist_along_traj + step_bonus + invalid_pen

    best_seq_idx = cost.argmin().item()
    return int(ALL_ACTION_SEQS[best_seq_idx, 0].item()), final_pos[best_seq_idx].tolist(), final_err[best_seq_idx].item()


def evaluate_agent(enc, pred, self_protos, memory, env_name, n_episodes=20, max_steps=80, trace_ep0=False):
    env = ImgObsWrapper(FullyObsWrapper(gym.make(env_name)))
    successes = 0
    steps_list = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=200 + ep)
        z_t = enc(obs_to_onehot(obs).unsqueeze(0).to(DEVICE))[0]

        for step in range(1, max_steps + 1):
            targets = detect_external_targets(z_t, self_protos)
            if not targets:
                action = random.randint(0, NUM_ACTIONS - 1)
                chosen_proto, target_xy, pred_pos, pred_err = None, None, (0.0, 0.0), 0.0
            else:
                scored = [(memory.query_valence(proto), xy, proto) for xy, proto, _ in targets]
                scored.sort(key=lambda item: item[0], reverse=True)
                _, target_xy, chosen_proto = scored[0]
                action, pred_pos, pred_err = plan_action_to_target(pred, z_t, self_protos, target_xy)

            if trace_ep0 and ep == 0 and step <= 15:
                pos_est, _ = locate_self_hard(z_t.unsqueeze(0), self_protos)
                p = pos_est[0].tolist()
                print(
                    f"    [trace ep0 step={step}] self=({p[0]:.0f},{p[1]:.0f}) "
                    f"target={target_xy} -> act={action} (imagine t+2: {pred_pos[0]:.0f},{pred_pos[1]:.0f}, err={pred_err:.2f})"
                )

            obs_next, reward, term, trunc, _ = env.step(action)
            z_next = enc(obs_to_onehot(obs_next).unsqueeze(0).to(DEVICE))[0]

            if term or reward != 0:
                if chosen_proto is not None:
                    valence = 1.0 if reward > 0 else -1.0
                    memory.record(chosen_proto, valence)
                if reward > 0:
                    successes += 1
                    steps_list.append(step)
                break

            z_t = z_next
            if trunc:
                break

    env.close()
    avg_steps = sum(steps_list) / len(steps_list) if steps_list else 0.0
    print(
        f"  {env_name:24s} | reussite: {successes:2d}/{n_episodes} ({100*successes/n_episodes:5.1f}%) "
        f"| pas moyens (reussis): {avg_steps:.1f}"
    )


def main():
    random.seed(42)
    torch.manual_seed(42)
    print(f"=== Entrainement 2 phases (Enc 1x1 fige + ResidualGatedPredictor) sur Empty-8x8 ({DEVICE}) ===")
    enc, pred = train_world_model("MiniGrid-Empty-8x8-v0", epochs_p1=250, epochs_p2=400)

    cal_env = ImgObsWrapper(FullyObsWrapper(gym.make("MiniGrid-Empty-8x8-v0")))
    self_protos = self_calibrate(enc, cal_env)
    cal_env.close()

    memory = AffordanceMemory()
    print("\n=== Evaluation deterministe (saillance -> planification latente -> affordance) ===")
    evaluate_agent(enc, pred, self_protos, memory, "MiniGrid-Empty-8x8-v0", n_episodes=20, max_steps=60, trace_ep0=True)
    print("\n=== Test generalisation ZERO-SHOT (meme modele, nouvelles tailles de grilles) ===")
    evaluate_agent(enc, pred, self_protos, memory, "MiniGrid-Empty-5x5-v0", n_episodes=20, max_steps=40)
    evaluate_agent(enc, pred, self_protos, memory, "MiniGrid-Empty-16x16-v0", n_episodes=20, max_steps=120)

    print(f"\nMemoire d'affordance apprise : {len(memory.entries)} objet(s) memorise(s)")
    for i, (_, val, cnt) in enumerate(memory.entries):
        print(f"  Objet #{i}: valence={val:+.2f} (rencontre {cnt} fois)")


if __name__ == "__main__":
    main()
