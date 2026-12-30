# Module ablations on the final reference agent

Re-run of the Appendix A module ablations (initial configuration) on the final reference, `full_acs2_ego_no_prior`, with the saved frozen prospective checkpoints (seeds 5-9). Paper and `osjepa/` untouched.

## Command

```bash
python -B diagnostics/reference_module_ablations/run_diagnostic.py --checkpoint-root artifacts/logs
```

Versions: python 3.13.2, torch 2.15.0, gymnasium 1.4.0, minigrid 3.3.0, macOS-27.3.1-arm64-arm-64bit-Mach-O. Git HEAD e2464d59b7 (working tree has uncommitted paper changes). Wall time 467.7 s.

## Ablations

- **S1 only (ego)**: the frozen ego ACS2 rules aim directly at the most salient cell; no episodic graph, no interaction, no prior (random action if no target). Implemented in the script (`run_reactive_ego`), mirroring `osjepa.agents.run_reactive` but with the ego state used by the reference.
- **Full w/o interaction**: reference loop with `allow_interact=False`.
- **Random**: random policy, as in the old table.
- Not reproduced: *S1+blocked* (requires its own training of an adapted predictor and S1 on a different state; not a variant of the frozen reference checkpoints).

## Protocol and deviations

9 E13 worlds, test seeds 300-349, 50 episodes, native step limits, RGB `highlight=False`, policy seed `seed*7919 + world index` as in E13. The reference rerun matches the saved E13 results episode for episode (check below), so the pipeline is reproduced exactly. Cells: mean ± sample std over 5 training seeds of success %, then (mean over seeds of per-seed mean successful length). Random has no step-limit-free interpretation; its length is over its few successes.

## Results (success % ± std, mean successful length)

### symbolic (reference re-run vs saved E13 results: 2250/2250 episodes identical in success and length)

| World | Full (reference) | S1 only (ego) | Full w/o interaction | Random |
| --- | ---: | ---: | ---: | ---: |
| Empty-5x5 | 100.0 ± 0.0 (5.0) | 100.0 ± 0.0 (6.0) | 100.0 ± 0.0 (5.0) | 44.0 ± 5.8 (58.0) |
| Empty-8x8 | 100.0 ± 0.0 (11.0) | 100.0 ± 0.0 (13.0) | 100.0 ± 0.0 (11.0) | 20.4 ± 6.1 (156.4) |
| Empty-16x16 | 100.0 ± 0.0 (27.0) | 100.0 ± 0.0 (31.0) | 100.0 ± 0.0 (27.0) | 14.0 ± 5.1 (672.4) |
| DoorKey-5x5 | 100.0 ± 0.0 (14.9) | 0.0 ± 0.0 (-) | 0.0 ± 0.0 (-) | 5.2 ± 4.1 (136.5) |
| DoorKey-6x6 | 100.0 ± 0.0 (17.7) | 0.0 ± 0.0 (-) | 0.0 ± 0.0 (-) | 4.0 ± 3.7 (221.6) |
| DoorKey-8x8 | 100.0 ± 0.0 (24.0) | 0.0 ± 0.0 (-) | 0.0 ± 0.0 (-) | 1.2 ± 1.8 (269.0) |
| Unlock | 100.0 ± 0.0 (14.1) | 0.0 ± 0.0 (-) | 0.0 ± 0.0 (-) | 6.0 ± 3.7 (146.6) |
| SimpleCrossingS9N1 | 100.0 ± 0.0 (40.8) | 6.0 ± 0.0 (15.0) | 100.0 ± 0.0 (40.8) | 5.6 ± 2.2 (241.1) |
| FourRooms | 64.0 ± 0.0 (21.6) | 36.0 ± 0.0 (9.3) | 64.0 ± 0.0 (21.6) | 4.0 ± 2.4 (37.2) |

### rgb (reference re-run vs saved E13 results: 2250/2250 episodes identical in success and length)

| World | Full (reference) | S1 only (ego) | Full w/o interaction | Random |
| --- | ---: | ---: | ---: | ---: |
| Empty-5x5 | 100.0 ± 0.0 (5.0) | 100.0 ± 0.0 (6.4) | 100.0 ± 0.0 (5.0) | 44.0 ± 5.8 (58.0) |
| Empty-8x8 | 100.0 ± 0.0 (11.0) | 100.0 ± 0.0 (13.8) | 100.0 ± 0.0 (11.0) | 20.4 ± 6.1 (156.4) |
| Empty-16x16 | 100.0 ± 0.0 (27.0) | 100.0 ± 0.0 (35.0) | 100.0 ± 0.0 (27.0) | 14.0 ± 5.1 (672.4) |
| DoorKey-5x5 | 100.0 ± 0.0 (14.4) | 0.0 ± 0.0 (-) | 0.0 ± 0.0 (-) | 5.2 ± 4.1 (136.5) |
| DoorKey-6x6 | 100.0 ± 0.0 (17.4) | 0.0 ± 0.0 (-) | 0.0 ± 0.0 (-) | 4.0 ± 3.7 (221.6) |
| DoorKey-8x8 | 100.0 ± 0.0 (23.8) | 0.0 ± 0.0 (-) | 0.0 ± 0.0 (-) | 1.2 ± 1.8 (269.0) |
| Unlock | 100.0 ± 0.0 (14.1) | 0.0 ± 0.0 (-) | 0.0 ± 0.0 (-) | 6.0 ± 3.7 (146.6) |
| SimpleCrossingS9N1 | 100.0 ± 0.0 (43.2) | 4.4 ± 2.2 (16.6) | 100.0 ± 0.0 (43.2) | 5.6 ± 2.2 (241.1) |
| FourRooms | 66.8 ± 1.1 (25.2) | 34.8 ± 1.1 (9.4) | 66.8 ± 1.1 (25.2) | 4.0 ± 2.4 (37.2) |

Reading: removing interaction gives numbers identical to the reference on Empty, SimpleCrossing and FourRooms, and drops DoorKey (5x5, 6x6, 8x8) and Unlock from 100% to 0%, so the interaction primitive is what unlocks these worlds. S1 only also gets 0% on DoorKey/Unlock, keeps 100% on Empty (with slightly longer paths) and falls to 4.4-6.0% on SimpleCrossing and 34.8-36.0% on FourRooms (reference: 100% and 64.0-66.8%). Random is far below everywhere.
