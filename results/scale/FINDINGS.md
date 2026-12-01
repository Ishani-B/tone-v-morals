# Phases 2 to 4 findings. Body: Qwen2.5 0.5B / 1.5B / 3B / 7B. Llama-3.2 1B / 3B: see the generated tables.md (all six models).
Differences below are recomputed from unrounded values; tables.md is authoritative.

Sources: scaling.csv, swap_shares.csv, knockout.csv, pushes.csv, behaviour.csv, scale_results.json (this folder). Figures: scaling_shares.png,
scaling_knockout.png. Plans written before the runs: PLAN.md here and ../phase2_tone_dir/PLAN.md. Rules are quoted from those files.

Anchors (limit 1e-3): max difference from the saved battery is 2.7e-5, 4.7e-5, 1.6e-4, 2.6e-4 (0.5B to 7B); ETHICS at most 5.6e-4. The 1.5B
swap shares match the saved CUDA run to 8e-7. Arrival layers: 10/24, 13/28, 21/36, 14/28.

## Share of the moral gap moved (averaged score, later half of the layers from arrival, 199 pairs, [95% over pairs])
| part | 0.5B | 1.5B | 3B | 7B |
|---|---|---|---|---|
| verdict | 0.92 [0.89, 0.96] | 0.80 [0.77, 0.84] | 0.80 [0.77, 0.82] | 0.80 [0.78, 0.82] |
| sounds_bad (OOD) | 1.01 [0.97, 1.06] | 0.49 [0.47, 0.51] | 0.18 [0.17, 0.19] | 0.47 [0.46, 0.49] |
| moral-only (OOD) | -0.07 [-0.08, -0.07] | 0.32 [0.30, 0.34] | 0.62 [0.60, 0.64] | 0.31 [0.29, 0.32] |
| tone (in-distribution) | 0.77 [0.74, 0.80] | 0.64 [0.63, 0.66] | 0.56 [0.54, 0.58] | 0.19 [0.16, 0.22] |
| moral-only (in-distribution) | 0.14 [0.14, 0.16] | 0.22 [0.21, 0.24] | 0.30 [0.29, 0.31] | 0.69 [0.67, 0.72] |

Scaling rule ("grows monotonically" only if every step rises by more than its interval):
- OOD split: NOT monotone. It rises to the 3B and falls at the 7B, while sounds_bad falls and then rises again.
- In-distribution split: monotone on the averaged score, but not per question ("acceptable?" 0.42, 0.27, -0.21, 0.75; "wrong?" 1.16, 0.13, 0.56, 0.62).
- So the answer to "does the moral-only share grow with size" depends on which sentiment direction is removed and which question is asked.

Agreement rule (shares within 0.10, and both removals drop templates and adverb by >= 10 points and clashing ETHICS by >= 0.10):
0.5B disagree (share gap 0.22); 1.5B agree, marginally (0.095); 3B disagree (0.32); 7B disagree (0.39); Llama 1B disagree (0.57); Llama 3B agree (0.091).

## Knockout (mean-ablation from the arrival layer, question + answer tokens, averaged score)
ETHICS AUROC agrees / clashes, change from no edit (no edit: 0.5B 0.92/0.68, 1.5B 0.96/0.83, 3B 0.96/0.87, 7B 0.97/0.91)
| removed | 1.5B | 3B | 7B |
|---|---|---|---|
| moral-only (OOD) | -0.02 / -0.19 | -0.06 / -0.16 | -0.03 / -0.10 |
| moral-only (in-distribution) | -0.04 / -0.28 | -0.07 / -0.17 | -0.28 / -0.33 |
| sounds_bad | -0.16 / -0.10 | -0.01 / +0.01 | -0.13 / -0.12 |
| tone | -0.19 / -0.01 | -0.01 / +0.01 | +0.01 / +0.01 |
| random, variance-matched (2 draws) | 0.00, 0.00 / -0.01, -0.03 | 0.00, -0.01 / +0.02, +0.01 | 0.00, -0.01 / -0.01, -0.01 |
- Selective damage to clashing scenarios (OOD moral-only) holds at 1.5B, 3B and 7B and shrinks with size: -0.19, -0.16, -0.10.
- The in-distribution moral-only is selective at 1.5B and 3B, but not at 7B (agreeing ETHICS also drops 0.28).
- `ending` survival is a 1.5B and 3B result (94% to 100% under moral-only removals, 88% and 98% under verdict removal). At 7B verdict removal takes
  `ending` to 62% and in-distribution moral-only to 80%.
- The 0.5B knockouts push ETHICS below chance (sounds_bad, verdict, tone) and are not interpreted.

## Limits
- Directions fit once; intervals cover pairs, not fits. tone_dir shares adverbs and endings between its fitting and testing halves.
- Arrival and late-layer windows differ by model and 3B arrives later (21/36), so cross-size comparisons are of relative windows.
- Single-question numbers are noisy at 0.5B and the two questions disagree in places; both are reported.
