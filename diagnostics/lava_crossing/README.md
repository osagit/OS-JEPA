# Lava zero-shot transfer diagnostic

Post hoc diagnostic, no retraining: the frozen reference agent (`full_acs2_ego_no_prior`) and the same agent with the one-step predictor obstacle prior (`full_acs2_ego`) are evaluated as is on `MiniGrid-LavaCrossingS9N1-v0` and `MiniGrid-LavaGapS5-v0`. Paper and `osjepa/` untouched.

## Command

```bash
python -B diagnostics/lava_crossing/run_diagnostic.py --checkpoint-root artifacts/logs
```

Versions: python 3.13.2, torch 2.15.0, gymnasium 1.4.0, minigrid 3.3.0, macOS-27.3.1-arm64-arm-64bit-Mach-O. Git HEAD e2464d59b7 (working tree has uncommitted paper changes). Wall time 12.5 s.

## Protocol and deviations

- Checkpoints: the saved prospective-campaign checkpoints (`E13_prospective`, `E13_rgb_prospective`, training seeds 5-9) from the lab repository; no retraining was needed. SHA-256 in `summary.json`.
- 50 test episodes per cell, test seeds 300-349 (E13 convention). RGB with `highlight=False`. Native step limits (LavaCrossingS9N1: 324, LavaGapS5: 100).
- Deviation: policy-randomness seed is `seed*7919 + 9 + k` (k = 0 Crossing, 1 Gap), continuing E13's `seed*7919 + index` rule since these worlds are not in the E13 list.
- Lava death = episode ended unsuccessfully with the agent standing on a lava cell; timeout = unsuccessful otherwise. Both are logged passively from ground truth, never given to the agent.
- Lava detection = at reset, at least one ground-truth lava cell is among the (top-5, rarity ≥ 0.35) targets returned by `detect_external_targets` on the first observation. This is a reset-time measure only, not tracked over the episode.
- Environment mean ± sample std (ddof=1) over 5 training seeds. Mean successful length is pooled over successful episodes (many cells have few or no successes); per-seed values and success counts are in `summary.json`/`episodes_*.json`.

## Results

| Modality | World (limit) | Variant | Success % | Lava death % | Step-limit % | Mean steps, successes (pooled) | Lava detected at reset % |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| symbolic | LavaCrossingS9N1-v0 (324) | reference (no prior) | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | - | 100.0 ± 0.0 |
| symbolic | LavaCrossingS9N1-v0 (324) | with prior | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | - | 100.0 ± 0.0 |
| symbolic | LavaGapS5-v0 (100) | reference (no prior) | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | - | 100.0 ± 0.0 |
| symbolic | LavaGapS5-v0 (100) | with prior | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | - | 100.0 ± 0.0 |
| rgb | LavaCrossingS9N1-v0 (324) | reference (no prior) | 2.4 ± 3.3 | 97.6 ± 3.3 | 0.0 ± 0.0 | 13.0 | 36.4 ± 33.4 |
| rgb | LavaCrossingS9N1-v0 (324) | with prior | 4.8 ± 10.7 | 95.2 ± 10.7 | 0.0 ± 0.0 | 67.6 | 36.4 ± 33.4 |
| rgb | LavaGapS5-v0 (100) | reference (no prior) | 19.2 ± 26.3 | 80.8 ± 26.3 | 0.0 ± 0.0 | 5.0 | 42.0 ± 38.3 |
| rgb | LavaGapS5-v0 (100) | with prior | 14.0 ± 31.3 | 80.0 ± 44.7 | 6.0 ± 13.4 | 5.3 | 42.0 ± 38.3 |

Reading: failures are almost entirely lava deaths, not step-limit overruns (the one exception is LavaGap with prior, RGB). In symbolic, lava is detected as salient in 100% of the layouts at reset yet the agent still dies in every episode, which is what is expected when every salient cell is treated as a target. Detection in RGB is partial and varies strongly across seeds. These are measurements on one transfer test, not a mechanism proof.
