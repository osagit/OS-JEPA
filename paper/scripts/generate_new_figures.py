#!/usr/bin/env python
"""Generate the three missing paper figures (fig10, fig11, fig12) from real repository data.

Run from the repository root:
    .venv/bin/python paper/scripts/generate_new_figures.py

Outputs (paper/figures/): fig10_worlds_overview, fig11_learning_vs_transfer, fig12_transparent_box
each as .pdf (vector, 300 dpi raster parts) and .png (200 dpi).
Does not modify paper/main.tex and does not touch git.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle, Circle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from osjepa.agents import Episode, run_full  # noqa: E402
from osjepa.system1 import LatentACS2  # noqa: E402
from osjepa.world_model_rgb import RGBPatchEncoder, GatedPredictorRGB, encode_rgb, make_rgb_env  # noqa: E402

FIG = ROOT / "paper" / "figures"
LOGS = ROOT / "artifacts" / "logs"

C_PPO = "#64748B"
C_LEJ = "#E08A1E"
C_OS = "#0E9F6E"
C_ACCENT = "#C2410C"
C_INK = "#1F2937"
C_MUTED = "#6B7280"
C_PATH = "#1D4ED8"
OBJ_COL = {"key": "#D97706", "door": "#B91C1C", "goal": "#15803D"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 12,
    "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9CA3AF", "xtick.color": C_INK, "ytick.color": C_INK,
    "text.color": C_INK, "axes.labelcolor": C_INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    "legend.frameon": False,
})


def short(w):
    return w.replace("MiniGrid-", "").replace("-v0", "")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf", "and .png")


def grid_info(env_name, seed=300, tile=32):
    env = make_rgb_env(env_name)
    env.reset(seed=seed)
    u = env.unwrapped
    frame = u.get_frame(highlight=False, tile_size=tile)
    objs, walls = {}, set()
    for x in range(u.grid.width):
        for y in range(u.grid.height):
            c = u.grid.get(x, y)
            if c is None:
                continue
            if c.type == "wall":
                walls.add((x, y))
            elif c.type == "key":
                objs["key"] = (x, y)
            elif c.type == "door":
                objs["door"] = (x, y)
            elif c.type == "goal":
                objs["goal"] = (x, y)
    info = dict(frame=frame, objs=objs, walls=walls, W=u.grid.width, H=u.grid.height,
                start=(int(u.agent_pos[0]), int(u.agent_pos[1])), carrying=u.carrying is not None)
    env.close()
    return info


def load_agent(seed=5):
    d = torch.load(LOGS / "E13_rgb_prospective" / "checkpoints" / f"seed_{seed}.pt", map_location="cpu", weights_only=False)
    enc = RGBPatchEncoder(); enc.load_state_dict(d["enc"]); enc.eval()
    pred = GatedPredictorRGB(); pred.load_state_dict(d["pred"]); pred.eval()
    s1e = LatentACS2.from_list(d["s1_acs2_ego_rules"], quality_weighted=d["s1_quality_weighted"])
    M = dict(enc=enc, pred=pred, self_protos=d["self_protos"],
             dir_deltas={int(k): tuple(v) for k, v in d["dir_deltas"].items()},
             s1_acs2_ego=s1e, encode=encode_rgb, make_env=make_rgb_env)
    return M, d["s1_acs2_ego_rules"]


def run_traced(M, env_name, seed=300):
    env = make_rgb_env(env_name)
    trace = []
    ep = Episode(env, seed, trace=trace)
    run_full(ep, M, allow_interact=True, s1_kind="acs2_ego", pred_prior=False)
    env.close()
    return ep, trace


def ring(ax, cell, tile, color, lw=2.4):
    x, y = cell
    ax.add_patch(Circle(((x + 0.5) * tile, (y + 0.5) * tile), tile * 0.46, fill=False, ec=color, lw=lw, zorder=5))


# ----------------------------------------------------------------------------- fig 10
def fig10(M):
    ep, trace = run_traced(M, "MiniGrid-DoorKey-8x8-v0", 300)
    poses = [(int(t["pose"][1]), int(t["pose"][0])) for t in trace if "pose" in t]  # latent (row, col) -> grid (x, y)
    print("DoorKey-8x8 seed 300: success", ep.success, "steps", ep.steps, "n poses", len(poses))

    fig = plt.figure(figsize=(12.8, 6.3))
    gs = fig.add_gridspec(2, 5, width_ratios=[1.5, 1, 1, 1, 1], wspace=0.16, hspace=0.34,
                          left=0.015, right=0.99, top=0.84, bottom=0.11)
    tile = 32
    axL = fig.add_subplot(gs[:, 0])
    info = grid_info("MiniGrid-Empty-8x8-v0")
    axL.imshow(info["frame"], interpolation="nearest")
    axL.set_xticks([]); axL.set_yticks([])
    for s in axL.spines.values():
        s.set_visible(True); s.set_color(C_ACCENT); s.set_linewidth(3.2)
    axL.set_title("Training world ONLY\n(Empty-8x8)", fontsize=13.5, fontweight="bold", color=C_ACCENT, pad=10)
    axL.set_xlabel("No keys, no doors, no walls inside,\nno demos", fontsize=11, color=C_INK, labelpad=8)

    unseen = ["MiniGrid-Empty-5x5-v0", "MiniGrid-Empty-16x16-v0", "MiniGrid-DoorKey-5x5-v0", "MiniGrid-DoorKey-6x6-v0",
              "MiniGrid-DoorKey-8x8-v0", "MiniGrid-Unlock-v0", "MiniGrid-SimpleCrossingS9N1-v0", "MiniGrid-FourRooms-v0"]
    axes = []
    for i, w in enumerate(unseen):
        ax = fig.add_subplot(gs[i // 4, 1 + i % 4])
        axes.append(ax)
        inf = grid_info(w)
        ax.imshow(inf["frame"], interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#D1D5DB"); s.set_linewidth(1.0)
        ax.set_title(short(w), fontsize=11, pad=5)
        if w == "MiniGrid-DoorKey-8x8-v0":
            print("dk8 objs", inf["objs"], "start", inf["start"], "first poses", poses[:4], "last", poses[-2:])
            xs = [(p[0] + 0.5) * tile for p in poses]
            ys = [(p[1] + 0.5) * tile for p in poses]
            ax.plot(xs, ys, ls=(0, (2.0, 1.5)), lw=2.4, color=C_PATH, zorder=3)
            ax.plot(xs[0], ys[0], marker="o", ms=8, mfc="white", mec=C_PATH, mew=2.2, ls="none", zorder=6)
            for k in ("key", "door", "goal"):
                if k in inf["objs"]:
                    ring(ax, inf["objs"][k], tile, OBJ_COL[k])
            for s in ax.spines.values():
                s.set_color(C_PATH); s.set_linewidth(2.0)
            ax.set_xlabel("OS-JEPA path, seed 300: " + ("solved" if ep.success else "not solved")
                          + f" in {ep.steps} steps", fontsize=9, color=C_PATH, labelpad=4)

    x0 = axes[0].get_position().x0
    x1 = axes[3].get_position().x1
    fig.text((x0 + x1) / 2, 0.945, "8 unseen worlds, evaluated zero-shot (never seen during training)",
             ha="center", va="center", fontsize=13.5, fontweight="bold", color=C_INK)
    handles = [
        Line2D([0], [0], ls=(0, (2, 1.5)), lw=2.4, color=C_PATH, label="OS-JEPA trajectory (DoorKey-8x8)"),
        Line2D([0], [0], marker="o", ls="none", ms=8, mfc="white", mec=C_PATH, mew=2.2, label="start"),
        Line2D([0], [0], marker="o", ls="none", ms=10, mfc="none", mec=OBJ_COL["key"], mew=2.4, label="key"),
        Line2D([0], [0], marker="o", ls="none", ms=10, mfc="none", mec=OBJ_COL["door"], mew=2.4, label="locked door"),
        Line2D([0], [0], marker="o", ls="none", ms=10, mfc="none", mec=OBJ_COL["goal"], mew=2.4, label="goal"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=((x0 + x1) / 2, 0.005), fontsize=10)
    save(fig, "fig10_worlds_overview")
    return ep, trace


# ----------------------------------------------------------------------------- fig 11
def curves(folder):
    grid = np.arange(2048, 199680 + 1, 1024)
    per = []
    for s in range(5):
        c = json.load(open(LOGS / folder / f"seed_{s}.json"))["curve"]
        f = np.array([p["frames"] for p in c], float)
        y = np.array([p["success"] for p in c], float)
        per.append(np.interp(grid, f, y))
    A = np.stack(per)
    k = 5  # rolling mean over 5 updates (~5k frames) to reduce evaluation noise
    kernel = np.ones(k) / k
    S = np.stack([np.convolve(np.pad(a, (k // 2, k // 2), mode="edge"), kernel, mode="valid") for a in A])
    return grid, S.mean(0), S.std(0, ddof=1), A


def fig11():
    ppo = json.load(open(LOGS / "E13_ppo" / "summary.json"))["success"]["sampled"]
    lej = json.load(open(LOGS / "E13_lejepa_baseline" / "summary.json"))["success"]["sampled"]
    osj = json.load(open(LOGS / "E13_rgb_prospective" / "summary.json"))["success"]["full_acs2_ego_no_prior"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(13.4, 5.3), gridspec_kw=dict(width_ratios=[1, 1.4], wspace=0.2))
    for folder, col, lab in [("E13_ppo", C_PPO, "PPO (symbolic obs.)"),
                             ("E13_lejepa_baseline", C_LEJ, "LeJEPA (SIGReg) + PPO (RGB)")]:
        g, m, sd, A = curves(folder)
        a.plot(g / 1000, m, color=col, lw=2.2, label=lab)
        a.fill_between(g / 1000, np.clip(m - sd, 0, 100), np.clip(m + sd, 0, 100), color=col, alpha=0.18, lw=0)
        print(folder, "smoothed final mean", round(float(m[-1]), 1), "raw last-10-updates mean",
              round(float(A[:, -10:].mean()), 1))
    a.set_xlim(0, 200); a.set_ylim(-2, 108)
    a.set_xlabel("Environment frames (thousands)\nCurves: mean +/- 1 std over 5 seeds, smoothed over 5k frames.", fontsize=10)
    a.set_ylabel("Training success on Empty-8x8 (%)")
    a.set_title("(a) Learning on the training world", loc="left", fontweight="bold")
    a.grid(axis="y", color="#E5E7EB", lw=0.8)
    a.set_axisbelow(True)
    a.legend(loc="center right", fontsize=10, bbox_to_anchor=(1.0, 0.42))
    a.set_title("(a) Learning on the training world", loc="left", fontweight="bold")
    a.text(0.0, 1.015, "", transform=a.transAxes)

    envs = ["MiniGrid-Empty-16x16-v0", "MiniGrid-DoorKey-5x5-v0", "MiniGrid-DoorKey-6x6-v0", "MiniGrid-DoorKey-8x8-v0",
            "MiniGrid-Unlock-v0", "MiniGrid-SimpleCrossingS9N1-v0", "MiniGrid-FourRooms-v0"]
    labels = ["Empty\n16x16", "DoorKey\n5x5", "DoorKey\n6x6", "DoorKey\n8x8", "Unlock", "Simple\nCrossing", "FourRooms"]
    series = [(ppo, C_PPO, "PPO (symbolic obs.), sampled"),
              (lej, C_LEJ, "LeJEPA (SIGReg) + PPO (RGB), sampled"),
              (osj, C_OS, "OS-JEPA RGB (LCS egocentric, seeds 5-9)")]
    x = np.arange(len(envs)); w = 0.26
    for k, (src, col, lab) in enumerate(series):
        vals = [src[e]["success_mean"] for e in envs]
        errs = [src[e]["success_std"] for e in envs]
        print(lab, [round(v, 1) for v in vals], "std", [round(v, 1) for v in errs])
        xs = x + (k - 1) * w
        b.bar(xs, vals, w, color=col, label=lab, yerr=errs, error_kw=dict(ecolor="#374151", lw=0.9, capsize=2.5), zorder=3)
        for xi, v, e in zip(xs, vals, errs):
            bump = 7.0 if (k == 1 and 0 < v < 15) else 2.0
            b.text(xi, v + e + bump, f"{v:.1f}" if v > 0 else "0", ha="center", va="bottom", fontsize=8.2, color=C_INK)
    b.set_xticks(x); b.set_xticklabels(labels, fontsize=10)
    b.set_ylim(0, 135)
    b.set_yticks([0, 20, 40, 60, 80, 100])
    b.set_ylabel("Zero-shot success (%)")
    b.set_title("(b) Zero-shot transfer to unseen worlds", loc="left", fontweight="bold")
    b.grid(axis="y", color="#E5E7EB", lw=0.8)
    b.set_axisbelow(True)
    b.legend(loc="upper center", ncol=3, fontsize=8.8, bbox_to_anchor=(0.5, -0.20), columnspacing=1.0, handlelength=1.4)
    b.set_xlabel("Bars: mean over 5 training seeds, 50 episodes each; error bars: +/- 1 std across seeds.",
                 fontsize=8.8, color=C_MUTED, labelpad=8)
    save(fig, "fig11_learning_vs_transfer")


# ----------------------------------------------------------------------------- fig 12
ACT = {0: "turn left", 1: "turn right", 2: "move forward"}


def ego_txt(s):
    f, sd = tuple(s)
    if abs(f) > 1 or abs(sd) > 1:
        return f"({f:+d}, {sd:+d})"
    parts = []
    if f == 1: parts.append("ahead")
    if f == -1: parts.append("behind")
    if sd == 1: parts.append("side +")
    if sd == -1: parts.append("side -")
    if not parts: parts.append("reached")
    return " + ".join(parts)


def effect_txt(e):
    f, sd = tuple(e)
    if f == 0 and sd == 0:
        return "no change"
    parts = []
    if f: parts.append(f"ahead {f:+d}")
    if sd: parts.append(f"side {sd:+d}")
    return ", ".join(parts)


def fig12(M, rules, ep, trace):
    fig = plt.figure(figsize=(13.6, 6.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.06, left=0.02, right=0.985, top=0.88, bottom=0.04)
    axA = fig.add_subplot(gs[0]); axB = fig.add_subplot(gs[1])
    axA.set_axis_off()

    n_total = len(rules)
    good = sorted([r for r in rules if r[5] >= 0.9], key=lambda r: -r[4])
    chosen, seen = [], set()
    for r in good:
        key = (tuple(r[0]), r[1])
        if key in seen:
            continue
        seen.add(key); chosen.append(r)
        if len(chosen) == 5:
            break
    print("rules total", n_total, "reliable", len(good))
    for r in rules:
        print("  all", r)
    print("chosen", chosen)

    axA.set_xlim(0, 100); axA.set_ylim(0, 100)
    axA.set_title("(a) System 1: anticipatory rules learned by the egocentric LCS", loc="left", fontweight="bold", fontsize=12)
    cols = [2, 30, 48, 76, 90]
    heads = ["Condition (egocentric)", "Action", "Anticipated change", "q", "quality"]
    y = 88
    axA.add_patch(Rectangle((0, y - 4.2), 100, 8.6, fc="#F3F4F6", ec="none"))
    for cx, h in zip(cols, heads):
        axA.text(cx, y, h, fontsize=10, fontweight="bold", va="center")
    for i, (cond, act, eff, q, expn, qual) in enumerate(chosen):
        yy = y - 11 - i * 10.2
        if i % 2 == 1:
            axA.add_patch(Rectangle((0, yy - 4.6), 100, 9.4, fc="#FAFAFA", ec="none"))
        eff_t = effect_txt(eff)
        vals = ["subgoal " + ego_txt(cond), ACT[act], eff_t, f"{q:.2f}", f"{qual:.2f}"]
        for cx, v in zip(cols, vals):
            axA.text(cx, yy, v, fontsize=10, va="center")
    yb = y - 11 - 5 * 10.2 + 1.5
    axA.plot([0, 100], [yb + 3.5, yb + 3.5], color="#E5E7EB", lw=1)
    axA.text(2, yb, f"Checkpoint of seed 5 (frozen after training on Empty-8x8 only): {n_total} rules in total, "
                    f"{len(good)} with quality >= 0.9.\nThe rows show the most experienced reliable rules with distinct "
                    "(condition, action) pairs.",
             fontsize=9.3, va="top", color=C_INK, linespacing=1.45)
    axA.text(2, yb - 11, "Condition: where the current subgoal lies relative to the agent's heading.\n"
                         "Anticipated effect: the predicted change of that relative position after the action\n"
                         "(ahead -1: the subgoal gets one cell closer in front; side +/-1: it shifts to a side).\n"
                         "side + and side - are the two lateral directions of the egocentric frame.",
             fontsize=9, va="top", color=C_MUTED, linespacing=1.45)

    # ---- graph
    axB.set_title("(b) System 2: episodic graph, DoorKey-8x8 episode (seed 300)", loc="left", fontweight="bold", fontsize=12)
    inf = grid_info("MiniGrid-DoorKey-8x8-v0")
    W, H, walls, objs = inf["W"], inf["H"], inf["walls"], inf["objs"]
    poses = [(int(t["pose"][1]), int(t["pose"][0])) for t in trace if "pose" in t]
    visited = list(dict.fromkeys(poses))
    edges = set()
    for p, q in zip(poses[:-1], poses[1:]):
        if p != q and abs(p[0] - q[0]) + abs(p[1] - q[1]) == 1:
            edges.add(frozenset((p, q)))
    sal = set()
    for t in trace:
        for s in t.get("salient", []) or []:
            sal.add((int(s[1]), int(s[0])))
    targets = [(int(t["target"][1]), int(t["target"][0])) for t in trace if t.get("target") is not None]
    seq = ([targets[0]] + [b_ for a_, b_ in zip(targets, targets[1:]) if a_ != b_]) if targets else []
    print("visited", len(visited), "edges", len(edges), "salient", sorted(sal), "objs", objs, "start", inf["start"])
    print("target sequence:", seq)
    print("interact steps:", sum(1 for t in trace if t.get("mode") == "interact"))

    for x in range(W):
        for y in range(H):
            fc = "#4B5563" if (x, y) in walls else "#F9FAFB"
            axB.add_patch(Rectangle((x, y), 1, 1, fc=fc, ec="#E5E7EB", lw=0.6))
    for e in edges:
        (x1, y1), (x2, y2) = list(e)
        axB.plot([x1 + 0.5, x2 + 0.5], [y1 + 0.5, y2 + 0.5], color="#93C5FD", lw=4.0, zorder=2, solid_capstyle="round")
    for p in visited:
        axB.scatter(p[0] + 0.5, p[1] + 0.5, s=170, color="#DBEAFE", edgecolor="#1D4ED8", lw=1.4, zorder=3)
    P = np.array(poses, float) + 0.5
    axB.plot(P[:, 0], P[:, 1], color="#1D4ED8", lw=1.1, ls=(0, (1.5, 1.5)), alpha=0.9, zorder=4)
    # salient cells detected by the agent
    for s in sal:
        axB.add_patch(Rectangle((s[0] + 0.08, s[1] + 0.08), 0.84, 0.84, fill=False, ec="#7C3AED", lw=2.0,
                                ls=(0, (2, 1.2)), zorder=5))
    # object labels from the environment layout (for the reader only)
    lab_names = {"key": "key", "door": "door", "goal": "goal"}
    for k, pos in objs.items():
        axB.text(pos[0] + 0.5, pos[1] + 0.5, lab_names[k], ha="center", va="center", fontsize=8.2,
                 color="white", fontweight="bold", zorder=7,
                 bbox=dict(boxstyle="round,pad=0.15", fc=OBJ_COL[k], ec="none"))
    st = poses[0]
    axB.scatter(st[0] + 0.5, st[1] + 0.5, marker="o", s=60, color="white", edgecolor="#111827", lw=1.6, zorder=6)
    axB.set_xlim(-0.05, W + 0.05); axB.set_ylim(H + 0.05, -0.05)
    axB.set_aspect("equal")
    axB.set_xticks([]); axB.set_yticks([])
    for s in axB.spines.values():
        s.set_visible(False)
    chain = " -> ".join(
        ("key" if tuple(t) == objs.get("key") else "door" if tuple(t) == objs.get("door") else
         "goal" if tuple(t) == objs.get("goal") else f"cell {tuple(t)}") for t in seq)
    stages = []
    obj_at = {tuple(v): k for k, v in objs.items()}
    seen_obj = set()
    for t in seq:
        t = tuple(t)
        if t in obj_at:
            stages.append(obj_at[t]); seen_obj.add(obj_at[t])
        elif "key" not in seen_obj:
            if "toward key" not in stages: stages.append("toward key")
        elif "goal" not in seen_obj:
            if "toward goal" not in stages: stages.append("toward goal")
    chain_detail = chain
    chain = " -> ".join(stages)
    print("chain", chain, "| detail", chain_detail)
    handles = [
        Line2D([0], [0], marker="o", ls="none", ms=10, mfc="#DBEAFE", mec="#1D4ED8", label="visited node"),
        Line2D([0], [0], color="#93C5FD", lw=4, label="transition edge"),
        Line2D([0], [0], color="#1D4ED8", lw=1.1, ls=(0, (1.5, 1.5)), label="path followed"),
        Line2D([0], [0], marker="s", ls="none", ms=10, mfc="none", mec="#7C3AED", mew=2, label="salient cell detected"),
        Line2D([0], [0], marker="o", ls="none", ms=7, mfc="white", mec="#111827", label="start"),
    ]
    axB.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=9,
               columnspacing=1.2, handletextpad=0.5)
    axB.set_xlabel(f"Subgoal chain followed by S2: {chain}\n"
                   f"Episode {'solved' if ep.success else 'not solved'} in {ep.steps} steps; "
                   f"{len(visited)} visited nodes, {len(edges)} edges.",
                   fontsize=9.3, color=C_INK, labelpad=46)
    save(fig, "fig12_transparent_box")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    M, rules = load_agent(5)
    ep, trace = fig10(M)
    fig11()
    fig12(M, rules, ep, trace)


if __name__ == "__main__":
    main()
