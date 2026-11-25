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
