"""Système 1 : réflexes ACS2 simplifiés (règles exactes condition -> action -> effet, valeur Q, qualité).

Variante « LatentACS2 » de E12 : pas de symbole joker '#', pas d'algorithme génétique ; une règle est
créée quand l'effet observé n'est prédit par aucune règle de l'ensemble d'action (spécialisation
anticipative), et sa qualité monte ou descend selon que l'effet anticipé se réalise.
"""

import copy
import random
import time

import torch
import torch.nn.functional as F

from osjepa import DEVICE
from osjepa.perception import detect_external_targets, get_self_pose
from osjepa.world_model import NUM_ACTIONS, encode, make_env, obs_to_onehot

ACT_FORWARD = torch.tensor([2], dtype=torch.long, device=DEVICE)


class Classifier:
    __slots__ = ("condition", "action", "effect", "q", "exp", "quality")

    def __init__(self, condition, action, effect):
        self.condition, self.action, self.effect = condition, action, effect
        self.q, self.exp, self.quality = 0.0, 1, 0.5


class LatentACS2:
    def __init__(self, alpha=0.25, gamma=0.95, eps=0.2, quality_weighted=True):
        self.classifiers = []
        self.alpha, self.gamma, self.eps = alpha, gamma, eps
        # E12 symbolique : valeur q * (1 + qualité) / 2 ; E12 RGB (J15) : q seul.
        self.quality_weighted = quality_weighted

    def match_set(self, state):
        return [c for c in self.classifiers if c.condition == state]

    def select_action(self, state, explore=True):
        if explore and random.random() < self.eps:
            return random.randint(0, NUM_ACTIONS - 1)
        ms = self.match_set(state)
        if not ms:
            return random.randint(0, NUM_ACTIONS - 1)
        best_a, best_v = None, -1e9
        for a in range(NUM_ACTIONS):
            cands = [c for c in ms if c.action == a]
            if not cands:
                val = 0.5 if explore else -1e9
            elif self.quality_weighted:
                val = max(c.q * (0.5 + 0.5 * c.quality) for c in cands)
            else:
                val = max(c.q for c in cands)
            if val > best_v:
                best_v, best_a = val, a
        if best_a is None or best_v == -1e9:
            return random.randint(0, NUM_ACTIONS - 1)
        return best_a

    def update(self, s, a, r, s_next, done):
        action_set = [c for c in self.match_set(s) if c.action == a]
        effect = tuple(sn - si for si, sn in zip(s, s_next, strict=True))
        max_next_q = 0.0 if done else max((c.q for c in self.match_set(s_next)), default=0.0)
        target = r + self.gamma * max_next_q
        matched = False
        for c in action_set:
            c.exp += 1
            c.q += self.alpha * (target - c.q)
            if c.effect == effect:
                c.quality = min(1.0, c.quality + 0.1)
                matched = True
            else:
                c.quality = max(0.0, c.quality - 0.1)
        if not matched:
            nc = Classifier(s, a, effect)
            nc.q = target
            self.classifiers.append(nc)

    def to_list(self):
        return [(c.condition, c.action, c.effect, c.q, c.exp, c.quality) for c in self.classifiers]

    @classmethod
    def from_list(cls, rules, quality_weighted=True):
        m = cls(quality_weighted=quality_weighted)
        for cond, a, eff, q, exp, qual in rules:
            c = Classifier(tuple(cond), a, tuple(eff))
            c.q, c.exp, c.quality = q, exp, qual
            m.classifiers.append(c)
        return m


def state_to_goal(pose, d, goal):
    """État symbolique de S1 : (orientation, signe de dx, signe de dy) vers le sous-but."""
    (px, py), (tx, ty) = pose, goal
    return (d, (tx > px) - (tx < px), (ty > py) - (ty < py))


def train_s1_subgoals(enc, self_protos, n_episodes=600, max_steps=30, seed_base=1000,
                      encode_fn=encode, make_env_fn=make_env, quality_weighted=True, rgb_variant=False):
    """S1 de l'architecture complète : sous-buts aléatoires dans Empty-Random-5x5, puis gel.

    rgb_variant=True reproduit E12/test_jepa_subgoal_rgb.py (J15) : sous-but = case voisine
    intérieure, pénalité -0.02 par pas, et bootstrap coupé seulement quand le sous-but est atteint.
    """
    t0 = time.perf_counter()
    acs2 = LatentACS2(quality_weighted=quality_weighted)
    env = make_env_fn("MiniGrid-Empty-Random-5x5-v0")
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        z0 = encode_fn(enc, obs)
        H, W = z0.shape[1], z0.shape[2]
        pose, d = get_self_pose(z0, self_protos)
        if rgb_variant:
            goal = random.choice([(pose[0] + dx, pose[1] + dy) for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]
                                  if 1 <= pose[0] + dx < H - 1 and 1 <= pose[1] + dy < W - 1])
        else:
            goal = random.choice([(x, y) for x in range(1, H - 1) for y in range(1, W - 1) if (x, y) != pose])
        s = state_to_goal(pose, d, goal)
        for _ in range(max_steps):
            a = acs2.select_action(s, explore=True)
            obs_n, _, term, trunc, _ = env.step(a)
            pose_n, d_n = get_self_pose(encode_fn(enc, obs_n), self_protos)
            s_n = state_to_goal(pose_n, d_n, goal)
            reached = pose_n == goal
            dist = abs(goal[0] - pose[0]) + abs(goal[1] - pose[1])
            dist_n = abs(goal[0] - pose_n[0]) + abs(goal[1] - pose_n[1])
            r_int = (1.0 if reached else (-0.02 if rgb_variant else 0.0)) + 0.1 * (dist - dist_n)
            done = reached or term or trunc
            acs2.update(s, a, r_int, s_n, reached if rgb_variant else done)
            pose, d, s = pose_n, d_n, s_n
            if done:
                break
    env.close()
    return acs2, time.perf_counter() - t0


def s1_sanity(acs2, dir_deltas):
    """16 états (4 orientations x 4 sous-buts voisins) : avancer si aligné, sinon tourner."""
    ok = 0
    for d in range(4):
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            a = acs2.select_action((d, dx, dy), explore=False)
            ok += int(a == 2) if dir_deltas.get(d) == (dx, dy) else int(a in (0, 1))
    return ok


# ---------------------------------------------------------------------------------------------
# Ablation « S1 + AdaJEPA (blocked) » : port de E12/test_adajepa_acs2_blocked.py (niveau 1)
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def predict_front_blocked(z_t, pose, pred, self_protos):
    """Le prédicteur imagine « avancer » : si « moi » ne bouge pas dans le latent prédit, devant = bloqué."""
    (nx, ny), _ = get_self_pose(pred(z_t.unsqueeze(0), ACT_FORWARD)[0], self_protos)
    return int((nx, ny) == pose)


def blocked_state(z_t, pred, self_protos):
    pose, d = get_self_pose(z_t, self_protos)
    blocked = predict_front_blocked(z_t, pose, pred, self_protos)
    targets = detect_external_targets(z_t, self_protos)
    if not targets:
        return (d, 0, 0, blocked), pose, None
    tgt = targets[0][0]
    return state_to_goal(pose, d, tgt) + (blocked,), pose, tgt


class AdaJEPA:
    """Adaptation en ligne du prédicteur sur un tampon de transitions réelles (rejeu)."""

    def __init__(self, enc, pred, lr=1e-3, buffer_size=2000, batch_size=32):
        self.enc, self.pred = enc, pred
        self.opt = torch.optim.Adam(pred.parameters(), lr=lr)
        self.buffer, self.buffer_size, self.batch_size = [], buffer_size, batch_size
        self.n_updates = 0

    def add(self, obs_t, a, obs_n):
        if len(self.buffer) >= self.buffer_size:
            self.buffer.pop(0)
        self.buffer.append((obs_t, a, obs_n))

    def adapt_step(self):
        if len(self.buffer) < self.batch_size:
            return None
        shape = random.choice(self.buffer)[0].shape
        same = [b for b in self.buffer if b[0].shape == shape]
        if len(same) < self.batch_size:
            return None
        batch = random.sample(same, self.batch_size)
        obs_t = torch.stack([obs_to_onehot(b[0]) for b in batch]).to(DEVICE)
        acts = torch.tensor([b[1] for b in batch], dtype=torch.long, device=DEVICE)
        obs_n = torch.stack([obs_to_onehot(b[2]) for b in batch]).to(DEVICE)
        with torch.no_grad():
            z_t, z_n = self.enc(obs_t), self.enc(obs_n)
        self.pred.train()
        loss = F.mse_loss(self.pred(z_t, acts), z_n)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.pred.eval()
        self.n_updates += 1
        return float(loss.item())


def train_s1_blocked(enc, pred, self_protos, n_episodes=150, max_steps=40, seed_base=1000):
    """S1 sur (d, dx, dy, blocked) vers la cible saillante, récompense réelle + façonnage ; AdaJEPA sur une COPIE de pred."""
    t0 = time.perf_counter()
    pred_b = copy.deepcopy(pred)
    ada = AdaJEPA(enc, pred_b)
    acs2 = LatentACS2()
    env = make_env("MiniGrid-Empty-5x5-v0")

    def dist(pose, tgt):
        return 0 if tgt is None else abs(tgt[0] - pose[0]) + abs(tgt[1] - pose[1])

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        z_t = encode(enc, obs)
        s, pose, tgt = blocked_state(z_t, pred_b, self_protos)
        for _ in range(max_steps):
            a = acs2.select_action(s, explore=True)
            obs_n, reward, term, trunc, _ = env.step(a)
            z_n = encode(enc, obs_n)
            s_n, pose_n, tgt_n = blocked_state(z_n, pred_b, self_protos)
            r_int = float(reward) + 0.1 * (dist(pose, tgt) - dist(pose_n, tgt_n))
            acs2.update(s, a, r_int, s_n, term or trunc)
            ada.add(obs, a, obs_n)
            obs, s, pose, tgt = obs_n, s_n, pose_n, tgt_n
            if term or trunc:
                break
        ada.adapt_step()
    env.close()
    return acs2, pred_b, time.perf_counter() - t0, ada.n_updates
