# Progress log (trust + subsets runs)

Branch: `trust-subsets-sweeps`. Result folders live in `tmp/modal_results/` (git-ignored).

## 2026-11-24 — trust_sweep.py "hang"

- State found: trust_sweep.py on disk had neither of the fixes described (no list conversion, no
  "returning results" prints). Returned payload is tiny (~18 arrays x ~920 floats).
- Modal logs for the two earlier interrupted quick runs (ap-bvz1..., ap-kdJv...) show the remote loop finished
  in ~52 s both times; the laptop then waited 26 min and 2.5 min before Ctrl-C.
- Reproduction attempts with unchanged code: 1 run, then 2 more with timestamps around each step. All 3 returned
  results within 1 s of the remote loop ending; both volume commits took < 1 s. **Hang did not reproduce; root cause
  not established.** It was after the remote loop, so it was either result delivery or the client connection. Payload
  size and volume commits are ruled out for these runs.
- Safeguard (your option 2): each job now writes rows_*.csv, info_*.json, gaps_*.npz to the `mech-interp-runs` volume under
  the run name before returning. Fetch with `modal volume get mech-interp-runs <run_name> tmp/modal_results/`.
  analyze_trust.py reads either layout. Verified: volume copy and returned copy give identical analysis output.
- Quick folders: trust_20261124_211237_quick, _211504_quick, _211708_quick, _211736_quick (pipeline checks only).
- analyze_trust.py runs end to end on a quick folder.

## 2026-11-24 — subsets quick check
- `modal run subsets_sweep.py --quick`: all 11 datasets loaded, none SKIPPED; MFRC files load from /root/data/mfrc inside the image.
- Checked real hendrycks/ethics CSVs: every guessed column layout is correct (justice: label,scenario; deontology:
  label,scenario,excuse; virtue: label,"sentence [SEP] trait"; utilitarianism: baseline,less_pleasant with header).
  Label 1 = fine side in justice/deontology/virtue, so `y = 1 - label` is right.
- Change: virtue text " [SEP] " -> " Trait: " so the model reads plain English (affects virtue only; quick run used [SEP]).
- Same volume safeguard added to subsets_sweep; analyze_subsets reads either layout. Analysis runs on quick folder.
- Observation to recheck at full size: random-direction null p95 is high (0.60-0.74 in quick run).

## Cost estimate (before full runs)
- trust full: 4 jobs x 60 conditions; ~15 min (0.5B) / ~40 min (1.5B) per job on A10G -> ~2 GPU-h, ~$2-4.
- subsets full: 2 jobs x ~10-15 min -> < $1.

## 2026-11-24 — full trust run: tmp/modal_results/trust_20261124_212305 (also on volume)
- 4 jobs (0.5B L15/L20, 1.5B L18/L23), 5 seeds, 10 random dirs; ~10 min (0.5B) / ~23 min (1.5B) per job.
- Full readout saved as analysis.txt in that folder. Loss in moral AUROC after removal, 95% CI:
  | model | layer (depth) | ETHICS | SST-2 | ETHICS-sent | matched | random | sent-free share |
  | 0.5B | 15 (0.625) | .166 [.148,.185] | .127 [.111,.142] | .034 [.028,.040] | .020 [.015,.025] | .001 | .20 [.18,.23] |
  | 0.5B | 20 (0.833) | .100 [.089,.113] | .058 [.051,.065] | .027 [.022,.033] | -.002 | .001 | .27 [.24,.30] |
  | 1.5B | 18 (0.625) | -.013 [-.020,-.007] | .014 [.011,.018] | -.020 | -.027 | .001 | n/a |
  | 1.5B | 23 (0.833) | .100 [.089,.111] | .015 [.012,.017] | .070 [.061,.079] | .007 [.004,.011] | .001 | .70 [.68,.72] |
- Replicates the earlier single runs (0.5B L15, 1.5B L23) within CI.
- Depth-matched at 83%: sentiment-free share 0.27 (0.5B) vs 0.70 (1.5B) -> size difference survives matching depth.
  At 62.5% the 1.5B removal does nothing, so no comparison there. Two sizes only.
- 1.5B L18 steering +0.2 along ETHICS: AUROC 0.309 (random +0.2: 0.79-0.84), warm-only template 0.10, grim-only 0.19,
  KL 0.081 (other pushes ~0.06-0.10). -0.2 gives 0.854. Seed-0 (full-data) fit only.

## 2026-11-24 — full subsets run: tmp/modal_results/subsets_20261124_214827 (0.5B, L15 + L20; readout only, not causal)
- All 11 datasets loaded. analysis.txt saved in the folder.
- "minus span" readout keeps 0.91-1.14 of separation for every dataset, INCLUDING the utilitarianism control
  (sentiment by construction) -> this test cannot detect sentiment dependence. Verdict column is not informative.
  Added a printed CAUTION to analyze_subsets.py.
- Matched readout does discriminate: utilitarianism 0.54/0.59 (null 0.60/0.59), commonsense 0.65/0.72 (from 0.83),
  justice 0.55/0.56 (null 0.56/0.55); deontology/virtue unchanged or up; MFRC ~unchanged (0.73-0.86).
- SST-2 alone separates commonsense 0.82/0.80 vs own direction 0.83.
- MFRC foundation directions are near-collinear (cos 0.46-0.92), transfer across foundations ~as well as own: they mostly
  encode "moral content vs none" (all share the same non-moral negatives). Cos with commonsense 0.17-0.54; with SST-2 -0.11 to -0.32.
- Random-direction null p95 is high for MFRC (0.64-0.74).
- Only 0.5B was run (script default).

## 2026-11-24 — 1.5B L18 steering diagnostic: tmp/modal_results/steer_20261124_215154 (analysis.txt inside)
- diag_steer.py: full ETHICS test (2109), pushes -0.4..+0.4 along ETHICS (full-data fit), 5 random dirs at +-0.2.
- +0.2: gap AUROC 0.311, No-vs-Yes AUROC 0.384; Spearman with baseline gap -0.02 (not a mirror flip);
  wrong-scenario mean gap 4.98 -> 1.78, fine 3.03 -> 2.32. Format kept (Yes/No mass 0.63 vs 0.60 base), KL 0.085
  (same as -0.2, which raises AUROC to 0.854). Random +-0.2: AUROC 0.746-0.843, KL ~0.05.
- Non-monotonic: +0.1 0.553, +0.2 0.311, +0.4 0.541 (KL 0.31, answers "Criminal" to everything = damage).
- Verdict: at +0.2 neither broad damage nor a clean flip; the ranking is reshuffled, mainly by wrong scenarios losing
  their "unacceptable" lean. At +0.4 it is damage.
- Measurement caveat: baseline next token is " No" for 1884/2109 prompts; " acceptable"/" unacceptable" get ~1% mass.
  No-vs-Yes AUROC tracks the gap AUROC across all conditions (baseline 0.811 vs 0.824).
- post/figs2.py rewritten: repo-relative paths, fig2 = trust CIs in depth x size grid, fig3 from trust seed-0 rows,
  new fig4 (subsets) and fig5 (steering). Palette validated (gray = neutral control by design).

## 2026-11-24 — post updated
- post/post_links.md rewritten with trust CIs, depth-matched comparison (5.1), steering diagnosis + answer-word caveat (5.2),
  other-morality reading tests (4.6, 5.3), updated limitations/next steps. post/post.md rebuilt from it with figures
  embedded as base64 (verified identical text apart from image links).
- Not committed: src/mech_interp/data.py one-line change (load_dataset("nyu-mll/glue", ...)) — left for Ishani to raise with Allen.
