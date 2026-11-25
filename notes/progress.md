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
