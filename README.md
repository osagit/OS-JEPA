<p align="center">
  <img src="docs/media/logo_os_jepa.png" alt="OS-JEPA logo" width="220">
</p>

# OS-JEPA: Frozen Reflexes and Episodic Subgoals

Official code, verified results, paper source, and interactive showcase for:

**Frozen Reflexes and Episodic Subgoals: Zero-Shot Hierarchical Control with a Compact JEPA**
*Olivier Sagit (Preprint, December 2026)*

<p align="center">
  <a href="docs/media/osjepa_promo_v2.mp4"><img src="docs/media/osjepa_promo_v2_poster.jpg" alt="OS-JEPA 38-second promo video" width="900"></a>
</p>

**Promo video (38 s, HD):** [`docs/media/osjepa_promo_v2.mp4`](docs/media/osjepa_promo_v2.mp4)

<p align="center">
  <img src="docs/media/hero_3panels_doorkey8x8.gif" alt="Inside the agent: three-panel live view on DoorKey 8x8" width="900">
</p>

*Inside the agent: three-panel live view on DoorKey 8x8.*

We decouple compact latent prediction, learned motor reflexes (ACS2-ego), and episodic subgoal planning in MiniGrid, training exclusively in empty rooms with no demonstrations, no hand-coded navigation rules, and no test-time weight updates. On five fresh training seeds evaluated under preregistered criteria, the reference agent achieves 100% zero-shot success across all eight non-FourRooms tasks and 64.0% (symbolic) / 66.8% (RGB) on FourRooms, while never querying the forward predictor at control time.

- **Paper (PDF):** [`paper/main.pdf`](paper/main.pdf)
- **Interactive Showcase:** [`docs/index.html`](docs/index.html) (open locally in any browser), or [https://osagit.github.io/OS-JEPA/](https://osagit.github.io/OS-JEPA/)

## Key Results (Fresh Seeds 5 to 9, 50 Episodes per Seed)

| Environment | Symbolic Reference (`ACS2-ego`, no prior) | RGB Reference (`ACS2-ego`, no prior) | PPO Alone (symbolic, sampled) | LeJEPA (SIGReg) + PPO (RGB, sampled) | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty 5x5 | 100.0% | 100.0% | 100.0% | 14.0% | 42.0% |
| Empty 8x8 | 100.0% | 100.0% | 100.0% | 100.0% | 24.0% |
| Empty 16x16 | 100.0% | 100.0% | 59.2% | 84.8% | 11.2% |
| DoorKey 5x5 | 100.0% | 100.0% | 0.0% | 0.0% | 8.4% |
| DoorKey 6x6 | 100.0% | 100.0% | 0.0% | 0.0% | 7.2% |
| DoorKey 8x8 | 100.0% | 100.0% | 0.0% | 0.0% | 2.8% |
| Unlock | 100.0% | 100.0% | 0.0% | 0.0% | 5.2% |
| SimpleCrossing S9N1 | 100.0% | 100.0% | 11.2% | 7.6% | 6.4% |
| Four Rooms | 64.0% | 66.8% | 4.8% | 4.0% | 3.2% |

In a separate fixed-budget predictor comparison on a shared frozen symbolic encoder (3 seeds, 80 episodes in Empty 8x8), the gated local predictor (52,920 params) reaches 0.0097 pred/copy error at t+1 and 0.0250 at t+5, compared to 0.0670 / 0.1472 for a Conway predictor (51,880 params) and 0.5922 / 0.5865 for an untuned Transformer (73,704 params).

## Zero-Shot Transfer

<p align="center">
  <img src="docs/media/zeroshot_2x2_grid.gif" alt="Zero-shot transfer across unseen MiniGrid worlds" width="900">
</p>

*Zero-shot transfer from empty-room training to unseen MiniGrid worlds.*

<p align="center">
  <img src="paper/figures/fig11_learning_vs_transfer.png" alt="Learning versus zero-shot transfer" width="900">
</p>

*Learning versus zero-shot transfer.*

## Interpretable Reflexes

<p align="center">
  <img src="paper/figures/fig12_transparent_box.png" alt="Transparent box: readable reflexes and episodic subgoals" width="900">
</p>

*Transparent box: readable reflexes and episodic subgoals.*

## Repository Map

- `osjepa/`: Core Python package (symbolic and RGB world models, perception, ACS2-ego and XCSR System 1, episodic subgoal graph System 2, and agent variants).
- `experiments/`: Reproducible scripts for the Paper 1 campaigns:
  - `E13_benchmark_reproductible/`: Deterministic symbolic and RGB benchmark (`run_benchmark.py`), PPO baseline (`ppo_baseline.py`), obstacle prior diagnostic (`diag_pred_prior.py`), and shortest-path oracle (`oracle_shortest_paths.py`).
  - `E13_lejepa_baseline/`: Frozen LeJEPA (SIGReg) + PPO RGB baseline (`eval_lejepa_ppo.py`).
  - `E12_spatial_minigrid/`: Fixed-budget predictor comparison (`duel_predictors.py`, Gated vs. Conway vs. Transformer).
- `results/`: Verified JSON logs and summaries for all Paper 1 campaigns, plus the predictor duel log.
- `paper/`: LaTeX source (`main.tex`), compiled preprint (`main.pdf`), bibliography (`references.bib`), figures (`figures/`), tables (`tables/`), and figure generation scripts (`scripts/`).
- `docs/`: Static interactive showcase (`index.html`) and embedded demo videos/GIFs (`media/`).

## Installation

Python 3.11+ is required. In a fresh virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

*(On CPU-only Linux machines, you may pass `--extra-index-url https://download.pytorch.org/whl/cpu` to install CPU PyTorch wheels.)*

## Quick Verification

Run a short end-to-end verification (1 fresh seed, 3 episodes per world, symbolic reference agent `full_acs2_ego_no_prior` across all 9 MiniGrid environments):

```bash
python experiments/E13_benchmark_reproductible/run_benchmark.py \
  --seeds 5 \
  --episodes 3 \
  --variants full_acs2_ego_no_prior \
  --out /tmp/osjepa_smoke_out
```

This trains the world model on Empty 8x8, trains the ACS2-ego reflexes on Empty-Random 5x5, freezes both, and evaluates zero-shot transfer across all 9 worlds in roughly 1 to 2 minutes on CPU.

## Reproducing Paper Campaigns

### 1. Prospective Confirmation (Fresh Seeds 5 to 9, 50 Episodes)

```bash
# Symbolic grid
python experiments/E13_benchmark_reproductible/run_benchmark.py \
  --obs symbolic --seeds 5,6,7,8,9 --episodes 50 \
  --variants full_acs2_ego,full_acs2_ego_no_prior,full_xcsr,full_xcsr_no_prior \
  --out artifacts/logs/E13_prospective

# RGB pixels (highlight=False)
python experiments/E13_benchmark_reproductible/run_benchmark.py \
  --obs rgb --seeds 5,6,7,8,9 --episodes 50 \
  --variants full_acs2_ego,full_acs2_ego_no_prior,full_xcsr,full_xcsr_no_prior \
  --out artifacts/logs/E13_rgb_prospective
```

### 2. Baselines (PPO and LeJEPA + PPO)

```bash
python experiments/E13_benchmark_reproductible/ppo_baseline.py --seeds 0,1,2,3,4
python experiments/E13_lejepa_baseline/eval_lejepa_ppo.py --seeds 0,1,2,3,4
```

### 3. Fixed-Budget Predictor Comparison (Gated vs. Conway vs. Transformer)

```bash
python experiments/E12_spatial_minigrid/duel_predictors.py
```

## License

- **Code:** Licensed under [CC BY-NC 4.0](LICENSE) (Copyright 2026 Olivier Sagit): free for research and non-commercial use with attribution; commercial use requires permission from Olivier Sagit (olivier.sagit@gmail.com).
- **Paper text and figures (`paper/`):** Licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), as on the [Zenodo preprint](https://doi.org/10.5281/zenodo.25789673).
