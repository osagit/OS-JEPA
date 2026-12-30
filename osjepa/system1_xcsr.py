"""Système 1 continu : ContinuousXCSR (J16a), port de E12/test_jepa_xcsr_proto.py.

Entrée égocentrique continue, invariante à la taille de la grille, lue dans le latent :
    x = [fwd_proj, side_proj, dist_clipped]
position et cap de « moi » obtenus par un softmax pointu sur les prototypes de soi (aucun argmax).
Règles = hyperrectangles [low, high] dans R^3, actions {0, 1, 2}, mise à jour XCS de Wilson
(prédiction, erreur, précision, fitness relative), covering et élagage ; pas d'algorithme génétique.
"""

import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from osjepa.perception import get_self_pose
from osjepa.world_model import LATENT_CH, NUM_ACTIONS, encode, make_env


def soft_agent_pos_and_heading(z_t, self_protos, dir_deltas, temp=20.0):
    _, H, W = z_t.shape
    dists_all = (z_t.unsqueeze(0) - self_protos.view(4, LATENT_CH, 1, 1)).norm(dim=1)
    weights = F.softmax(-temp * dists_all.min(dim=0).values.reshape(-1), dim=0).view(H, W)
    rows = torch.arange(H, dtype=z_t.dtype, device=z_t.device).view(H, 1)
    cols = torch.arange(W, dtype=z_t.dtype, device=z_t.device).view(1, W)
    pos = torch.stack([(weights * rows).sum(), (weights * cols).sum()])
    z_agent = (z_t * weights.unsqueeze(0)).sum(dim=(1, 2))
    w_dir = F.softmax(-temp * (self_protos - z_agent.unsqueeze(0)).norm(dim=-1), dim=0)
    delta_vecs = torch.zeros(4, 2, dtype=z_t.dtype, device=z_t.device)
    for d_i, (vx, vy) in dir_deltas.items():
        delta_vecs[d_i, 0], delta_vecs[d_i, 1] = float(vx), float(vy)
    heading = (w_dir.unsqueeze(1) * delta_vecs).sum(dim=0)
    return pos, heading / heading.norm().clamp(min=1e-6)


def ego_features(z_t, goal_pos, self_protos, dir_deltas, temp=20.0):
    """[fwd_proj, side_proj, dist_clipped] de « moi » vers la case goal_pos."""
    pos, heading = soft_agent_pos_and_heading(z_t, self_protos, dir_deltas, temp=temp)
    delta = torch.tensor([float(goal_pos[0]), float(goal_pos[1])], dtype=z_t.dtype) - pos.cpu()
    dist = float(delta.norm())
    if dist < 1e-4:
        return np.zeros(3, dtype=np.float32)
    ux, uy = float(delta[0]) / dist, float(delta[1]) / dist
    hx, hy = float(heading[0]), float(heading[1])
    return np.array([ux * hx + uy * hy, ux * -hy + uy * hx, min(dist, 2.0) / 2.0], dtype=np.float32)


def ego_discrete(x, thr=0.5):
    """Discrétisation du repère égocentrique : (signe avant, signe côté), seuil 0.5 sur les projections
    unitaires. Sous-but voisin -> (1, 0) devant, (-1, 0) derrière, (0, ±1) sur un côté ; (0, 0) = atteint."""
    return (int(x[0] > thr) - int(x[0] < -thr), int(x[1] > thr) - int(x[1] < -thr))


class ContinuousXCSR:
    def __init__(self, state_dim=3, num_actions=NUM_ACTIONS, max_pop=200, beta=0.2, gamma=0.95, eps=0.2,
                 eps0=0.05, alpha_acc=0.1, nu=5.0, min_spread=0.15, max_spread=0.45):
        self.state_dim, self.num_actions, self.max_pop = state_dim, num_actions, max_pop
        self.beta, self.gamma, self.eps, self.eps0 = beta, gamma, eps, eps0
        self.alpha_acc, self.nu, self.min_spread, self.max_spread = alpha_acc, nu, min_spread, max_spread
        self.lows, self.highs, self.actions, self.preds, self.errors, self.fitness, self.exp = [], [], [], [], [], [], []

    @property
    def classifiers(self):
        return self.actions

    def _match_indices(self, x):
        if not self.actions:
            return []
        mask = np.all((x >= np.asarray(self.lows, dtype=np.float32)) & (x <= np.asarray(self.highs, dtype=np.float32)), axis=1)
        return np.where(mask)[0].tolist()

    def _remove(self, i):
        for lst in (self.lows, self.highs, self.actions, self.preds, self.errors, self.fitness, self.exp):
            lst.pop(i)

    def _prune_if_needed(self):
        while len(self.actions) > self.max_pop:
            cands = [i for i, e in enumerate(self.exp) if e >= 5] or list(range(len(self.actions)))
            self._remove(min(cands, key=lambda i: self.fitness[i]))

    def _cover_action(self, x, action):
        self._prune_if_needed()
        r = np.random.uniform(self.min_spread, self.max_spread, size=self.state_dim).astype(np.float32)
        self.lows.append(x - r)
        self.highs.append(x + r)
        self.actions.append(int(action))
        self.preds.append(0.0)
        self.errors.append(0.01)
        self.fitness.append(0.1)
        self.exp.append(0)

    def _ensure_covered(self, x):
        ms = self._match_indices(x)
        missing = [a for a in range(self.num_actions) if a not in {self.actions[i] for i in ms}]
        for a in missing:
            self._cover_action(x, a)
        return self._match_indices(x) if missing else ms

    def prediction_array(self, x, cover=False):
        ms = self._ensure_covered(x) if cover else self._match_indices(x)
        pa, fsum = {}, {}
        for i in ms:
            a, f = self.actions[i], max(self.fitness[i], 1e-6)
            pa[a] = pa.get(a, 0.0) + self.preds[i] * f
            fsum[a] = fsum.get(a, 0.0) + f
        return {a: pa[a] / fsum[a] for a in pa}, ms

    def select_action(self, x, explore=True):
        if explore and random.random() < self.eps:
            self._ensure_covered(x)
            return random.randint(0, self.num_actions - 1)
        pa, _ = self.prediction_array(x, cover=explore)
        if not pa:
            if not self.actions:
                return random.randint(0, self.num_actions - 1)
            centers = 0.5 * (np.asarray(self.lows) + np.asarray(self.highs))
            return self.actions[int(np.argmin(np.linalg.norm(centers - x, axis=1)))]
        return max(pa.items(), key=lambda kv: kv[1])[0]

    def update(self, x, a, r, x_next, done):
        pa_n, _ = self.prediction_array(x_next, cover=False)
        target = float(r) + self.gamma * (0.0 if (done or not pa_n) else float(max(pa_n.values())))
        action_set = [i for i in self._ensure_covered(x) if self.actions[i] == a]
        if not action_set:
            return
        kappas = {}
        for i in action_set:
            self.exp[i] += 1
            lr = (1.0 / self.exp[i]) if self.exp[i] < (1.0 / self.beta) else self.beta
            err = abs(target - self.preds[i])
            self.preds[i] += lr * (target - self.preds[i])
            self.errors[i] += lr * (err - self.errors[i])
            kappas[i] = 1.0 if self.errors[i] < self.eps0 else self.alpha_acc * (self.errors[i] / self.eps0) ** (-self.nu)
        ksum = sum(kappas.values()) + 1e-12
        for i in action_set:
            self.fitness[i] += self.beta * (kappas[i] / ksum - self.fitness[i])
        self._prune_if_needed()

    def to_list(self):
        return [(lo.tolist(), hi.tolist(), a, p, e, f, x) for lo, hi, a, p, e, f, x in
                zip(self.lows, self.highs, self.actions, self.preds, self.errors, self.fitness, self.exp, strict=True)]


def train_s1_xcsr(enc, self_protos, dir_deltas, n_episodes=600, max_steps=30, seed_base=1000,
                  encode_fn=encode, make_env_fn=make_env, learner=None, discretize=None):
    """Recette J16a : Empty-Random-5x5, sous-but = case voisine intérieure, -0.02 par pas,
    façonnage 0.1 x progrès, bootstrap coupé seulement au sous-but atteint ; puis gel.

    learner / discretize : même recette pour un autre S1 (ablation : LatentACS2 sur ego_discrete)."""
    t0 = time.perf_counter()
    xcsr = learner if learner is not None else ContinuousXCSR()
    feat = (lambda z, g: discretize(ego_features(z, g, self_protos, dir_deltas))) if discretize else \
        (lambda z, g: ego_features(z, g, self_protos, dir_deltas))
    env = make_env_fn("MiniGrid-Empty-Random-5x5-v0")
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        z_t = encode_fn(enc, obs)
        _, H, W = z_t.shape
        pose, _ = get_self_pose(z_t, self_protos)
        goal = random.choice([(pose[0] + dx, pose[1] + dy) for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]
                              if 1 <= pose[0] + dx < H - 1 and 1 <= pose[1] + dy < W - 1])
        x = feat(z_t, goal)
        for _ in range(max_steps):
            a = xcsr.select_action(x, explore=True)
            obs_n, _, term, trunc, _ = env.step(a)
            z_n = encode_fn(enc, obs_n)
            pose_n, _ = get_self_pose(z_n, self_protos)
            x_n = feat(z_n, goal)
            reached = pose_n == goal
            progress = (abs(goal[0] - pose[0]) + abs(goal[1] - pose[1])) - (abs(goal[0] - pose_n[0]) + abs(goal[1] - pose_n[1]))
            xcsr.update(x, a, (1.0 if reached else -0.02) + 0.1 * progress, x_n, reached)
            pose, x = pose_n, x_n
            if reached or term or trunc:
                break
    env.close()
    return xcsr, time.perf_counter() - t0


def s1_xcsr_sanity(xcsr, enc, self_protos, dir_deltas, encode_fn=encode, make_env_fn=make_env, discretize=None):
    """16 états (4 orientations x 4 sous-buts voisins), dans Empty-8x8 loin des murs, comme le prototype J16a."""
    env = make_env_fn("MiniGrid-Empty-8x8-v0")
    obs, _ = env.reset(seed=0)
    for a in [2, 2, 1, 2, 2]:
        obs, *_ = env.step(a)
    ok = 0
    for _ in range(4):
        z_t = encode_fn(enc, obs)
        pose, d = get_self_pose(z_t, self_protos)
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            x = ego_features(z_t, (pose[0] + dx, pose[1] + dy), self_protos, dir_deltas)
            a = xcsr.select_action(discretize(x) if discretize else x, explore=False)
            ok += int(a == 2) if dir_deltas.get(d) == (dx, dy) else int(a in (0, 1))
        obs, *_ = env.step(1)
    env.close()
    return ok
