# FourRooms step limit diagnostic

Post hoc appendix diagnostic for the Paper 1 reference agent, `full_acs2_ego_no_prior` (ACS2-ego without the one-step predictor prior, episodic graph, frontier exploration and generic interaction). It does not replace the headline results under the native 100-step limit.

## Run

From the repository root:

```bash
/tmp/test_osjepa_venv/bin/python -B diagnostics/fourrooms_step_limit/run_diagnostic.py --obs symbolic,rgb
```

The script loads the saved frozen checkpoints of the prospective campaigns from `artifacts/logs` by default (or the `OSJEPA_CHECKPOINT_ROOT` environment variable); the reported run used the checkpoints of the private lab repository. Use `--checkpoint-root` for another directory laid out as `E13_prospective/checkpoints/seed_<s>.pt` and `E13_rgb_prospective/checkpoints/seed_<s>.pt`. Checkpoints can be regenerated with the original `experiments/E13_benchmark_reproductible/run_benchmark.py` commands in the root README. The full run took about 97 seconds.

Training seeds are 5 to 9 and test seeds are 300 to 349 (250 episodes per modality and limit). RGB uses `highlight=False`. Each limit is evaluated in a separate run through the unchanged `osjepa.agents.evaluate`. The 100-step run uses the default environment; for 200 and 400 only `max_steps` is passed to the environment constructor. Passive logging records ground-truth positions and oracle distances for analysis only; the agent never receives them.

## Results

| Modality | Limit | Success, mean ± std (%) | Successes | Mean steps, successes | Mean steps, failures | 100-step failures recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Symbolic | 100 | 64.0 ± 0.0 | 160/250 | 21.56 | 100 | |
| Symbolic | 200 | 100.0 ± 0.0 | 250/250 | 63.42 | no failures | 90/90 (100%) |
| Symbolic | 400 | 100.0 ± 0.0 | 250/250 | 63.42 | no failures | 90/90 (100%) |
| RGB | 100 | 66.8 ± 1.10 | 167/250 | 25.22 | 100 | |
| RGB | 200 | 96.8 ± 1.10 | 242/250 | 62.56 | 200 | 75/83 (90.36%) |
| RGB | 400 | 100.0 ± 0.0 | 250/250 | 68.10 | no failures | 83/83 (100%) |

The standard deviation is the sample standard deviation across the five training seeds, as in E13. Episode lengths above are pooled over episodes. Averaging the per-seed mean successful lengths, as E13 does, gives 25.20 steps for RGB at 100 and 62.55 at 200; the other values agree when rounded.

All 250 symbolic and all 250 RGB episodes at 100 steps exactly match the paper's saved results in both success and episode length. Every extended run continues the same trajectory as the corresponding 100-step run.

## Failure behavior

Over the final 50 steps, every failed episode discovered at least one previously unvisited position, and none was an exact periodic cycle (periods up to 25 steps).

| Failures | Count | Mean new positions in final 50 | Minimum new positions in final 50 | Mean distinct positions visited |
| --- | ---: | ---: | ---: | ---: |
| Symbolic, 100 | 90 | 14.17 | 10 | 29.89 |
| RGB, 100 | 83 | 12.88 | 6 | 28.81 |
| RGB, 200 | 8 | 12.13 | 11 | 47.88 |

The agent was therefore still exploring, although it revisited positions and ran into walls. At 100 steps, symbolic failures averaged 45.67 forward moves and 10.61 blocked forward actions; RGB failures averaged 44.59 forward moves and 11.12 blocked forward actions.

The longest episode took 191 steps in symbolic and 261 in RGB. Those episodes that failed at 100 steps and succeeded by 400 took on average 137.83 symbolic steps (oracle 22.78) and 154.40 RGB steps (oracle 22.95). The 250 episodes per modality reuse the same 50 test layouts, and several training seeds produce identical trajectories.

## Deviations from the paper protocol

- Saved checkpoints were reused instead of retraining, and only FourRooms and the reference variant were evaluated.
- Extended limits: 200 and 400. MiniGrid also rescales the positive success reward with `max_steps`; the agent does not use rewards, and success is still defined as a positive reward.
- Software: Linux, Python 3.13.5, PyTorch 2.16.0+cpu, compared with macOS, Python 3.14.7 and PyTorch 2.15.0 in the saved paper results. Gymnasium 1.4.0 and MiniGrid 3.3.0 are the same. Four processes ran in parallel with two threads each.

## Files

- `run_diagnostic.py`: diagnostic script.
- `summary.json`: aggregate and per-seed results, reproduction checks and checkpoint hashes.
- `episodes.json`: per-episode measurements and action sequences.
