"""Boucles d'évaluation (zéro-shot) pour l'architecture complète et les ablations.

Protocole honnête :
- paramètres MiniGrid par défaut (dont max_steps natif) : l'épisode s'arrête à la première
  troncature ou terminaison renvoyée par l'environnement ;
- chaque action envoyée à l'environnement compte comme un pas, y compris les actions
  d'interaction (pickup / toggle) ;
- succès = récompense > 0 renvoyée par l'environnement (MiniGrid ne la donne qu'au but atteint,
  ou à la porte ouverte pour Unlock).
"""

import random
import time

import torch

from osjepa.perception import detect_external_targets, external_saliency_map, get_self_pose
from osjepa.system1 import ACT_FORWARD, blocked_state, state_to_goal
from osjepa.system1_xcsr import ego_discrete, ego_features
from osjepa.system2 import EpisodicSubgoalGraph
from osjepa.world_model import NUM_ACTIONS, encode, make_env

INTERACT_ACTIONS = [3, 5]  # pickup, toggle : essayées de façon générique sur tout objet saillant bloquant
VARIANTS = ["full", "full_no_interact", "reactive_s1", "s1_adajepa_blocked", "random"]
# Variante optionnelle (J16a) : même boucle que "full", S1 = ContinuousXCSR sur entrée égocentrique continue.
# Ablations optionnelles : sans le prior d'obstacle à 1 pas du prédicteur (*_no_prior), et ACS2 sur le
# repère égocentrique discrétisé (avant / gauche / droite / derrière) lu dans le latent comme pour XCSR.
OPTIONAL_VARIANTS = ["full_xcsr", "full_no_prior", "full_xcsr_no_prior", "full_acs2_ego", "full_acs2_ego_no_prior"]


class Episode:
    """Enveloppe minimale : compte les pas, mémorise succès / fin, et trace optionnelle pour les GIFs."""

    def __init__(self, env, seed, trace=None):
        self.env, self.trace = env, trace
        self.obs, _ = env.reset(seed=seed)
        self.steps, self.success, self.done = 0, False, False

    def step(self, a, note=None):
        if self.trace is not None:
            self.trace.append(dict(note or {}, frame=self.env.unwrapped.get_frame(highlight=False, tile_size=32), action=a))
        self.obs, r, term, trunc, _ = self.env.step(a)
        self.steps += 1
        if r > 0:
            self.success = True
        self.done = self.success or term or trunc
        if self.done and self.trace is not None:
            self.trace.append(dict(note or {}, frame=self.env.unwrapped.get_frame(highlight=False, tile_size=32), action=None, final=True, success=self.success))
        return self.obs


def _anti_oscillation(a, prev_rot):
    """Ne pas annuler sa propre rotation au pas suivant (gauche puis droite sur place)."""
    if prev_rot is not None and a in (0, 1) and a != prev_rot:
        a = prev_rot
    return a, (a if a in (0, 1) else None)


def _enc(M):
    return M.get("encode", encode)


def run_full(ep, M, allow_interact=True, s1_kind="acs2", pred_prior=True):
    enc, pred, protos, deltas = M["enc"], M["pred"], M["self_protos"], M["dir_deltas"]
    s1 = {"acs2": M.get("s1"), "xcsr": M.get("s1_xcsr"), "acs2_ego": M.get("s1_acs2_ego")}[s1_kind]
    encode = _enc(M)
    z_t = encode(enc, ep.obs)
    graph = EpisodicSubgoalGraph(z_t.shape[1], z_t.shape[2])
    pose, d = get_self_pose(z_t, protos)
    graph.mark_visited(pose)
    prev_rot = None
    while not ep.done:
        salient = [t[0] for t in detect_external_targets(z_t, protos)[:3]]
        front = (pose[0] + deltas[d][0], pose[1] + deltas[d][1]) if d in deltas else None
        # Prior gratuit du modèle du monde : si « avancer » imaginé laisse « moi » immobile, la case est suspecte.
        if pred_prior and front and graph.in_bounds(front) and front not in graph.visited and front not in salient:
            with torch.no_grad():
                p_pose, _ = get_self_pose(pred(z_t.unsqueeze(0), ACT_FORWARD)[0], protos)
            if p_pose == pose:
                graph.mark_pred_blocked(front)
        subgoal, target = graph.choose_subgoal(pose, salient, front_pos=front)
        if subgoal is None:
            a, mode = random.randint(0, NUM_ACTIONS - 1), "random"
        else:
            if s1_kind == "xcsr":
                x = ego_features(z_t, subgoal, protos, deltas)
            elif s1_kind == "acs2_ego":
                x = ego_discrete(ego_features(z_t, subgoal, protos, deltas))
            else:
                x = state_to_goal(pose, d, subgoal)
            a, mode = s1.select_action(x, explore=False), "S1"
            a, _ = _anti_oscillation(a, prev_rot)
        prev_rot = a if a in (0, 1) else None
        note = dict(pose=pose, d=d, subgoal=subgoal, target=target, salient=salient, mode=mode,
                    saliency=external_saliency_map(z_t, protos).cpu() if ep.trace is not None else None)
        obs_n = ep.step(a, note)
        if ep.done:
            break
        z_n = encode(enc, obs_n)
        pose_n, d_n = get_self_pose(z_n, protos)
        if a == 2 and pose_n == pose and front and graph.in_bounds(front):
            graph.mark_blocked(front)
            # Interaction générique : essayer chaque action d'interaction sur l'objet saillant qui bloque,
            # et garder celle qui modifie le latent de cette case (aucune règle clé / porte / but).
            if allow_interact and front in salient and front not in graph.tried_salient:
                changed = False
                for ia in INTERACT_ACTIONS:
                    obs_i = ep.step(ia, dict(note, mode="interact"))
                    if ep.done:
                        break
                    z_i = encode(enc, obs_i)
                    delta = float((z_i[:, front[0], front[1]] - z_n[:, front[0], front[1]]).norm())
                    z_n = z_i
                    pose_n, d_n = get_self_pose(z_n, protos)
                    if delta > 0.1:
                        graph.on_world_changed(front)
                        changed = True
                        break
                if ep.done:
                    break
                if not changed:
                    graph.tried_salient.add(front)
        else:
            graph.mark_visited(pose_n)
        z_t, pose, d = z_n, pose_n, d_n


def run_reactive(ep, M):
    """S1 seul (même S1 figé), qui vise directement l'objet le plus saillant : ni graphe, ni interaction."""
    enc, protos, s1 = M["enc"], M["self_protos"], M["s1"]
    encode = _enc(M)
    prev_rot = None
    while not ep.done:
        z_t = encode(enc, ep.obs)
        pose, d = get_self_pose(z_t, protos)
        targets = detect_external_targets(z_t, protos)
        if not targets:
            a, prev_rot = random.randint(0, NUM_ACTIONS - 1), None
            tgt = None
        else:
            tgt = targets[0][0]
            a, prev_rot = _anti_oscillation(s1.select_action(state_to_goal(pose, d, tgt), explore=False), prev_rot)
        ep.step(a, dict(pose=pose, d=d, subgoal=tgt, target=tgt, salient=[t[0] for t in targets[:3]], mode="S1"))


def run_blocked(ep, M):
    """Ablation J13 : S1 sur (d, dx, dy, blocked), « blocked » imaginé par le prédicteur adapté (AdaJEPA)."""
    enc, protos, s1b, pred_b = M["enc"], M["self_protos"], M["s1_blocked"], M["pred_blocked"]
    prev_rot = None
    while not ep.done:
        s, pose, tgt = blocked_state(encode(enc, ep.obs), pred_b, protos)
        a, prev_rot = _anti_oscillation(s1b.select_action(s, explore=False), prev_rot)
        ep.step(a, dict(pose=pose, subgoal=tgt, target=tgt, mode="S1"))


def run_random(ep, M):
    while not ep.done:
        ep.step(random.randint(0, 6))


RUNNERS = {
    "full": lambda ep, M: run_full(ep, M, allow_interact=True),
    "full_no_interact": lambda ep, M: run_full(ep, M, allow_interact=False),
    "reactive_s1": run_reactive,
    "s1_adajepa_blocked": run_blocked,
    "random": run_random,
    "full_xcsr": lambda ep, M: run_full(ep, M, allow_interact=True, s1_kind="xcsr"),
    "full_no_prior": lambda ep, M: run_full(ep, M, allow_interact=True, pred_prior=False),
    "full_xcsr_no_prior": lambda ep, M: run_full(ep, M, allow_interact=True, s1_kind="xcsr", pred_prior=False),
    "full_acs2_ego": lambda ep, M: run_full(ep, M, allow_interact=True, s1_kind="acs2_ego"),
    "full_acs2_ego_no_prior": lambda ep, M: run_full(ep, M, allow_interact=True, s1_kind="acs2_ego", pred_prior=False),
}


def evaluate(variant, M, env_name, episode_seeds):
    env = M.get("make_env", make_env)(env_name)
    t0 = time.perf_counter()
    per_ep = []
    for sd in episode_seeds:
        ep = Episode(env, sd)
        RUNNERS[variant](ep, M)
        per_ep.append({"seed": sd, "success": ep.success, "steps": ep.steps})
    elapsed = time.perf_counter() - t0
    native = env.unwrapped.max_steps
    env.close()
    n_succ = sum(e["success"] for e in per_ep)
    steps_succ = [e["steps"] for e in per_ep if e["success"]]
    return {
        "env": env_name, "variant": variant, "native_max_steps": native,
        "n_episodes": len(per_ep), "n_success": n_succ,
        "success_rate": 100.0 * n_succ / len(per_ep),
        "mean_steps_success": sum(steps_succ) / len(steps_succ) if steps_succ else None,
        "total_env_steps": sum(e["steps"] for e in per_ep),
        "wall_time_s": elapsed, "episodes": per_ep,
    }
