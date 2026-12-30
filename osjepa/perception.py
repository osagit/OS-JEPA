"""Perception générique dans le latent : auto-localisation (« moi ») et saillance par rareté.

Aucune lecture des coordonnées ou des types d'objets MiniGrid : tout est déduit de z = enc(obs).
"""

import torch

from osjepa.world_model import encode, make_env


@torch.no_grad()
def compute_rarity_map(z_map, k_neighbors=None):
    """Rareté d'une case = distance moyenne à ses k plus proches voisins dans l'espace latent."""
    C, H, W = z_map.shape
    N = H * W
    k = k_neighbors or max(3, N // 8)
    patches = z_map.permute(1, 2, 0).reshape(N, C)
    dists = torch.cdist(patches, patches, p=2)
    return torch.topk(dists, k=k + 1, largest=False, dim=1).values[:, 1:].mean(dim=1).reshape(H, W)


@torch.no_grad()
def self_calibrate(enc, env_name="MiniGrid-Empty-8x8-v0"):
    """L'agent pivote 4 fois sur place : la case qui change le plus = « moi » (un prototype par orientation)."""
    env = make_env(env_name)
    obs, _ = env.reset(seed=0)
    z_prev = encode(enc, obs)
    protos = []
    for _ in range(4):
        obs, _, _, _, _ = env.step(0)
        z_next = encode(enc, obs)
        idx = (z_next - z_prev).norm(dim=0).argmax().item()
        W = z_next.shape[2]
        protos.append(z_next[:, idx // W, idx % W])
        z_prev = z_next
    env.close()
    return torch.stack(protos)


@torch.no_grad()
def locate_self_hard(z_batch, self_protos):
    """Position (B, 2) de la case la plus proche d'un prototype « moi », et distance correspondante."""
    B, C, H, W = z_batch.shape
    patches = z_batch.permute(0, 2, 3, 1).reshape(B, H * W, C)
    dists = torch.cdist(patches, self_protos.unsqueeze(0).expand(B, -1, -1), p=2).min(dim=-1).values
    match_err, best = dists.min(dim=-1)
    return torch.stack([(best // W).float(), (best % W).float()], dim=-1), match_err


@torch.no_grad()
def get_self_pose(z_t, self_protos):
    pos, _ = locate_self_hard(z_t.unsqueeze(0), self_protos)
    px, py = int(pos[0, 0].item()), int(pos[0, 1].item())
    d = int((self_protos - z_t[:, px, py]).norm(dim=-1).argmin().item())
    return (px, py), d


@torch.no_grad()
def detect_external_targets(z_map, self_protos, min_rarity=0.35, top_k=5):
    """Pics de rareté hors « moi » : [((x, y), z_patch, score), ...] triés par score décroissant."""
    C, H, W = z_map.shape
    rarity = compute_rarity_map(z_map)
    patches = z_map.permute(1, 2, 0).reshape(H * W, C)
    dist_self = torch.cdist(patches, self_protos, p=2).min(dim=-1).values.reshape(H, W)
    ext = rarity * (1.0 - torch.exp(-3.0 * dist_self))
    vals, idxs = torch.topk(ext.reshape(-1), k=min(top_k, H * W))
    return [((i // W, i % W), z_map[:, i // W, i % W], v) for v, i in zip(vals.tolist(), idxs.tolist(), strict=True) if v >= min_rarity]


@torch.no_grad()
def external_saliency_map(z_map, self_protos):
    C, H, W = z_map.shape
    rarity = compute_rarity_map(z_map)
    patches = z_map.permute(1, 2, 0).reshape(H * W, C)
    dist_self = torch.cdist(patches, self_protos, p=2).min(dim=-1).values.reshape(H, W)
    return rarity * (1.0 - torch.exp(-3.0 * dist_self))


@torch.no_grad()
def calibrate_dir_deltas(enc, self_protos, env_name="MiniGrid-Empty-8x8-v0", encode_fn=encode, make_env_fn=make_env):
    """Auto-calibre le déplacement (dx, dy) associé à chaque prototype d'orientation."""
    env = make_env_fn(env_name)
    obs, _ = env.reset(seed=0)
    for a in [2, 2, 1, 2, 2]:
        obs, _, _, _, _ = env.step(a)
    deltas = {}
    for _ in range(4):
        (px, py), d = get_self_pose(encode_fn(enc, obs), self_protos)
        obs_f, _, _, _, _ = env.step(2)
        (nx, ny), _ = get_self_pose(encode_fn(enc, obs_f), self_protos)
        if (nx, ny) != (px, py):
            deltas[d] = (nx - px, ny - py)
        obs, _, _, _, _ = env.step(1)
    env.close()
    return deltas
