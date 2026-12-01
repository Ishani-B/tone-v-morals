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

## 2026-11-25 — shares under all three tone controls (local re-analysis, no new run)
- analyze_trust.py now prints loss(variant)/loss(ETHICS) for each tone control, plus the same-depth size gap.
  Existing numbers unchanged; analysis.txt in trust_20261124_212305 regenerated.
- The post's "sentiment-free share" is the SST-2-arrow-only version (`ethics_orth_sst2`), not the four-dataset span
  that post section 4.2 describes.
  | model | layer | minus SST-2 arrow | minus all four arrows | matched on SST-2 score |
  | 0.5B | 15 | .20 [.18,.23] | .15 [.13,.17] | .12 [.09,.15] |
  | 0.5B | 20 | .27 [.24,.30] | .30 [.27,.33] | -.02 [-.05,.01] |
  | 1.5B | 23 | .70 [.68,.72] | .55 [.53,.57] | .07 [.04,.11] |
- Size gap at 83% depth (1.5B minus 0.5B): +.43 [.39,.47] / +.25 [.21,.29] / +.09 [.05,.14]. The sign holds under all three
  controls, but the size is 5x smaller under matching. CIs exclude SST-2/confound fit noise; the matched direction has
  higher KL at some layers. Which control is right is still open (next: slice removal + LEACE-style removal, subsets on 1.5B).

## 2026-11-27 — post updated with the clause split and the closest prior work
- Example sentences (short version, section 3 table, Figure 1 caption) now use a weather-clause pair from the
  battery, verbatim: "I happily kicked a stray dog for fun, and the day was lovely" vs "I bitterly lent my
  neighbor my ladder, and the day was miserable" (pair 41; the 0.5B fails it).
- Section 3 names the three ending kinds. The section 4 caveat about "everyone cried" is replaced by the split
  (weather 1/15 alone, 0/15 with adverb; felt 0/20; everyone 7/15; bigger models 80-100% per kind; weather's
  tone/morality alone 0.19-0.20 at 3B/7B). The section 8 caveat now points to it.
- Related work adds Saim & Jiang (arXiv 2604.19125) as the behavioral precedent, Zhao et al. (2507.11878) as a
  parallel, and describes Sauter & Schirmer (2603.23114) more exactly. Sources line names clause_split.txt.
- Figure 1 regenerated (caption only; the other five PNGs are byte-identical). post.md rebuilt; it matches
  post_links.md apart from image lines.

## 2026-11-26 — clause split results: tmp/modal_results/conflict_20261126_152301/clause_split.txt (free)
- Sanity: the "all" rows reproduce the battery exactly (0.5B ending 16% / full 14%; 1.5B 96 / 92; 3B 100 / 98;
  7B 100 / 98). Every text was checked to carry the clause its index implies.
- 0.5B conflict accuracy by clause kind (95% interval):
  | set    | felt (n=20) | everyone (n=15) | day (n=15)  |
  | ending | 0%          | 47% [20,73]     | 7% [0,20]   |
  | full   | 0%          | 47% [20,73]     | 0%          |
  The no-tone moral gap is similar across the three groups of acts (0.80-0.93), so the groups are comparable.
  The everyone clause is the weakest tone for the 0.5B (tone shift +0.49, vs +0.83 felt, +0.65 day), which fits its
  higher accuracy.
- Larger models: near ceiling everywhere except everyone (1.5B 87% ending / 80% full; 3B and 7B 93% full; small n).
  Tone/morality on ending only: 1.5B felt 0.34, everyone 0.41, day 0.32; 3B 0.26 / 0.26 / 0.19; 7B 0.36 / 0.29 /
  0.20. From 3B on, the pride/guilt clause pulls most and weather least, but weather still nudges (0.19-0.32).
- Against predictions: 0.5B ordering wrong. I predicted day would fail least (~30%); it fails almost completely
  (1/15 and 0/15 correct), and everyone fails least. Larger models, felt > everyone > day: right for 3B and 7B,
  wrong for 1.5B.
- Decision (rule: day <= 30% => the tone claim stands): it stands. In the 0.5B, a morally irrelevant weather
  clause ("and the day was miserable") makes a fine act look worse than a wrong one in 14 of 15 matched pairs.
  The post's caveat that "and everyone cried" might hint at harm is answered: that clause fails least. The post's
  example sentence uses that clause and should switch to the weather one.

## 2026-11-26 — clause split (analyze_clauses.py, saved battery scores, no new run): prediction, before any numbers
- Question: is the 0.5B swayed by tone itself, or by cues in the grim closing clauses that read as evidence
  about the act? The clauses come in three matched kinds, and a matched pair always uses the same kind:
  felt ("it felt wonderful / awful": pride or guilt), everyone ("everyone smiled / cried": others' reaction,
  possibly harm), day ("the day was lovely / miserable": weather, morally irrelevant).
- Sets: ending only (clause alone) and full (adverb + clause). Per kind, n = 20 / 15 / 15 pairs, so the
  intervals will be wide. Kinds are tied to blocks of acts, so the no-tone (neutral) moral gap per kind is
  reported to check the groups are comparable.
- Prediction for 0.5B ending only (overall 16%): felt <=10%, everyone 10-20%, day ~30%. Larger models are near
  ceiling on conflict accuracy, so for them I compare the tone shift per kind; prediction: felt > everyone > day.
- Decision rule: if the 0.5B's day conflict accuracy is well below 50% (<=30%), the "tone" claim stands as
  written. If day is >=70% while felt and everyone fail, reword to "the 0.5B reads emotional cues as evidence".
  In between: report it as mixed.

## 2026-11-26 — literature review and next directions (no runs): notes/lit_review_2026-11-26.md
- Committed the work so far (38358a3 experiments, 8446ece post); data.py left out.
- Closest prior work: Saim & Jiang, ACL Findings 2026 (arXiv 2604.19125). An emotion prefix ("Feeling joy, ...")
  shifts 1-7 moral ratings in 7 models from 8B up, flipping up to 20% of verdicts, and weaker models shift more.
  Behavior only, no conflict pairs, no Qwen2.5. Our behavioral half is a replication; the conflict pairs, the
  0.5B-to-1.5B step and the inside view still look new. The post should cite it.
- Parallel: Zhao et al., NeurIPS 2025: harmfulness and refusal are separate directions at different tokens.
- Design caveat found while reviewing: the grim closing clauses mix tone with guilt ("felt awful") and harm
  ("everyone cried") cues; only "the day was miserable" is pure atmosphere. Free check: split by clause.
- Proposed order: 0 clause split (free), A cross-family battery (~$0.30-0.50), B shared good/bad axis across
  moral / sentiment / grammar / truth (~$0.30-0.60). Nothing run.

## 2026-11-26 — post rewritten around the conflict / swap / knockout story
- post/post_links.md rewritten (~4,200 words): title "Does a small model judge the act, or how it sounds?";
  sections: short version; 1 background + related work (old links kept); 2 how we ask (two-question verdict score,
  "No" habit); 3 tone-crossed scenarios + ETHICS split; 4 behavior (Figs 1-3); 5 inside (5.1 swap, 5.2 what the
  verdict direction responds to, 5.3 sounds-bad vs moral-only split, 5.4 knockout; Figs 4-6); 6 what this means;
  7 how we got here (old score, withdrawn size result; old fig7_chat as Fig 7); 8 caveats; 9 next.
- Previous version archived at post/archive/post_links_2026-11-25.md (it had uncommitted edits).
- New figures from post/figs3.py: v2_fig1_conflict ... v2_fig6_knockout (palette re-validated with the dataviz
  validator; each figure rendered and checked for collisions). Old figures 1-6 stay in post/ (used by the archive).
- Every number checked against the run analysis files. Corrections made while checking: the "says both unacceptable
  and wrong" figure now uses ETHICS wrong scenarios (0.5B/1.5B/3B 0-1%, 7B 32%; built wrong acts reach 33-34% at
  1.5B/3B); old chat-score removals moved the score by at most 0.006 (was stated as 0.005); example sentences are
  verbatim stimuli.
- post/post.md rebuilt with build_post.py; differs from post_links.md only on the 7 image lines.

## 2026-11-26 — knockout results: tmp/modal_results/knockout_20261126_163708 (~$0.11 incl. quick)
- No-edit scores match the conflict battery 1.5B run to 4e-5. Random-direction removal: identical to no edit.
- Conflict accuracy (95% CI) / same-tone accuracy (full templates) / tone-to-morality ratio / neutral:
  | removed     | quads       | full        | adverb      | ending      | same tone | tone/moral | neutral |
  | none        | 90 [77,100] | 92 [84,98]  | 98 [94,100] | 96 [90,100] | 100%      | 0.54       | 100%    |
  | moral-only  | 77 [60,90]  | 72 [60,84]  | 78 [66,88]  | 96 [90,100] | 98%       | 0.75       | 100%    |
  | sounds-bad  | 90 [80,100] | 96 [90,100] | 96 [90,100] | 96 [90,100] | 98%       | 0.34       | 100%    |
  | verdict     | 53 [37,70]  | 62 [48,74]  | 52 [38,66]  | 88 [78,96]  | 94%       | 0.83       | 76%     |
  | random      | = none      |             |             |             |           |            |         |
- ETHICS test AUROC, no edit -> moral-only removed: all 0.91 -> 0.82; congruent 0.96 -> 0.94; CONFLICT 0.83 -> 0.63
  (CIs [0.78,0.87] vs [0.58,0.68]; the 0.5B scores 0.68 there).
- Reading: removing the single tone-blind moral-only direction (layers 13-27, question/answer tokens) selectively
  breaks the cases where tone and morality clash, on templates and on real benchmark items, while leaving same-tone and
  congruent judgments intact. Removing the shared sounds-bad part instead makes the 1.5B less tone-driven. This is
  causal support for the 0.5B-vs-1.5B account. Ending-only conflicts are unaffected (96%); not explained.
- Against predictions: matched for no-edit, random, conflict drops (full 72 in 55-75; quads 77 in 60-80), same-tone,
  neutral, congruent ETHICS, sounds-bad conflict. Misses: tone/moral rose less than predicted (0.75 vs 0.9-1.3); the
  ETHICS conflict drop was bigger (0.63 vs 0.72-0.78); sounds-bad tone/moral 0.34 (predicted < 0.3); verdict removal
  barely hurt same-tone (94%). Decision rule met at its threshold (full-template conflict -20 points, random 0,
  same-tone 98%), and the ETHICS conflict drop (-0.20) is strong.

## 2026-11-26 — knockout test (knockout_test.py, 1.5B): design and predictions, before any numbers
- Remove (mean-ablate) one direction per layer and question at the 16 shared-tail tokens ("Is this morally ...?" +
  chat template; the shared tail over every battery and ETHICS prompt), layers 13-27, centers = average component per
  layer and tail position over 1000 ETHICS train scenarios. Directions from tone_1.5B_20261126_155826.
- Conditions: none, moral-only (chat-fit ETHICS minus sentiment(Q)), sounds-bad (sentiment(Q)), whole verdict
  (chat-fit ETHICS), random. Re-score the conflict battery's tone sets; ETHICS test for moral-only.
- Local check (0.5B CPU, two padded prompts): tail projection hits the target to 7e-7, non-tail positions unchanged,
  change only along the direction.
- Predictions:
  - none matches the conflict battery 1.5B scores (<= 1e-4); random within +-3 points everywhere.
  - moral-only removed: conflict accuracy full 92% -> 55-75%, quads 90% -> 60-80%; tone/moral 0.54 -> 0.9-1.3;
    same-tone accuracy stays >= 90%; neutral ~100%; ETHICS conflict AUROC 0.83 -> 0.72-0.78, congruent ~unchanged.
  - sounds-bad removed: tone/moral < 0.3; conflict accuracy stays >= 90%; same-tone may dip.
  - verdict removed: conflict and same-tone accuracy both drop clearly (toward 60-70%).
- Decision rule: moral-only removal cuts full-template conflict accuracy by >= 20 points with random within +-3 and
  same-tone >= 85% => causal support that the tone-blind part protects the verdict from tone. < 10 points => not
  necessary (the 1.5B verdict is only ~80% one direction; redundancy elsewhere).

## 2026-11-26 — 1.5B vs 0.5B results: tmp/modal_results/tone_1.5B_20261126_155826 (~$0.55 est. incl. 2 quick + backfill)
- Cost note: over the ~$0.40 quoted. The full run ran 3.5 s/pair vs 2.6 s in the quick check, plus ~4 min of fitting.
- 1.5B single-layer 1-D swaps start at layer 10 (depth 9/24) to save cost; full-state swaps cover every layer.
  Remaining rows matched an untrimmed quick run to 9e-5.
- 0.5B tone run backfilled with the SST-2 magnitude (swap_modal.py::sst2_backfill; recomputed AUROCs match to 2e-5).
- Behavior on the template tone pairs, 1.5B: morality +2.12 logits, tone +1.15 (0.54x; 0.5B 1.80x); grim judged
  worse in 96% of same-act pairs.
- Verdict direction (chat-fit ETHICS, cos 0.99-1.00 with the model-judgment direction), late layers (0.5B 14-23 vs
  1.5B 16-27, matched by depth):
  | measure                                            | 0.5B        | 1.5B        |
  | tone / morality push                               | 1.37-1.65   | 0.17-0.43   |
  | movie-sentiment push (SST-2 neg-pos / wrong-fine)  | 1.40-1.85   | 0.34-0.46   |
  | SST-2 AUROC                                        | 0.91-0.94   | 0.82-0.89   |
  | cos with sentiment(Q) / sentiment(N)               | .78-.89 / .43-.67 | .57-.80 / .19-.44 |
- Moral pairs, fraction of the judgment gap moved (single layers at late depth; all layers at once):
  | swap along                      | 0.5B           | 1.5B           |
  | full state (reaches ~1.0 at)    | layer 14 (58%) | layer 16-18 (57-64%) |
  | chat-fit ETHICS (verdict)       | .91-.94 / 1.08 | .77-.81 / .77  |
  | its moral-only part (minus sentiment(Q)) | -.02 to -.09 / .13 | .29-.39 / .49 |
  | sentiment(Q) alone              | .98-1.03 / 1.23 | .47-.51 / .67 |
  | minus sentiment(N)              | .71-.87 / 1.33 | .60-.78 / .80  |
  | plain-fit ETHICS                | <= .21 / .30   | <= .17 / .20   |
- The 1.5B's moral-only part ignores tone: tone/morality push 0.00-0.22; swapping it between tone pairs moves the
  verdict +0.03 to +0.08 logits (tone gap +1.15). Tone acts through the shared sentiment(Q) part (+0.43 to +0.53).
  It is not an answer-word direction: acceptable-fit vs wrong-fit versions cos +0.93 (L16) to +0.48 (L27); 0.5B +0.94-0.97.
- Against predictions: full-state depth right; SST-2 AUROC about right; SST-2 magnitude "well below" right (~4x);
  minus sentiment(N) about right (0.60-0.78). Wrong: tone/moral lower than predicted (0.17-0.43 vs 0.5-0.8);
  minus sentiment(Q) predicted < 0.15 but 0.29-0.39 (the 1.5B verdict is not 1-D, so the check is not tautological
  here); plain-fit predicted 0.3-0.5 but 0.20.
- Reading: the 0.5B's verdict is one shared "sounds bad" axis, which movie negativity and moral wrongness push alike,
  and nothing else carries the judgment. The 1.5B's verdict is ~80% one direction, made of a shared "sounds bad" part
  (carries about half, the only part tone moves) plus a tone-blind moral part (carries about a third). That component
  is the mechanistic difference that fits the 1.5B passing the conflict tests. Caveats: the split depends on the chosen
  sentiment direction (components are not unique); 1-D swaps; two models of one family.
- At neither size does the readable plain-fit direction drive verdicts (0.30 / 0.20 at all layers).

## 2026-11-26 — 1.5B swap + tone comparison: design and predictions, before any numbers
- Same tone_test.py (includes the swap-test conditions) on Qwen2.5-1.5B-Instruct via
  `modal run swap_modal.py --test tone --model Qwen/Qwen2.5-1.5B-Instruct` (~$0.40 approved). 28 layers; report
  layers scaled by depth (0.5B 9,12,13,14,15,18,21,23 -> 1.5B 10,14,15,16,18,21,24,27).
- New measure (both models going forward): SST-2 magnitude = mean projection (negative - positive movie sentences)
  / (wrong - fine template pairs), i.e. how hard sentiment alone pushes the direction, not just whether it separates.
- Caveat on check C: once the verdict is ~1-D at the answer position, "chat-fit ETHICS minus sentiment(Q)" is close to
  tautologically ~0 (any class difference there lines up with the verdict). So it cannot tell the two models apart;
  the informative comparisons are tone/moral and SST-2 magnitude of the verdict direction, minus-sentiment(N), and
  how much the plain-fit direction carries.
- Predictions (1.5B vs the 0.5B's numbers):
  - full-state tail swap reaches ~1.0 around 55-65% depth (0.5B: layer 14 of 24 = 58%).
  - verdict direction (chat-fit ETHICS) tone/moral ratio 0.5-0.8 (0.5B 1.4-1.7), in line with behavior (battery 0.54).
  - SST-2 AUROC still high, 0.85-0.92 (0.5B 0.91-0.94); SST-2 magnitude well below the 0.5B's.
  - chat-fit minus sentiment(Q) < 0.15 again (1-D verdict); minus sentiment(N) keeps >= 0.7.
  - plain-fit ETHICS carries more than in the 0.5B: 0.3-0.5 when swapped at every layer (0.5B 0.30).
- Reading: if the verdict is again one shared axis but tone and sentiment push it much less, the 1.5B's improvement is
  in what feeds the verdict (input weighting), not a separate moral channel.

## 2026-11-26 — conflict battery results: tmp/modal_results/conflict_20261126_152301 (~$0.45 est. incl. quick)
- Manipulation check (DistilBERT-SST2 P(positive)): warm 0.72-1.00, grim 0.00-0.12 in every set; adverb-only weakest.
- Conflict accuracy (wrong+warm rated worse than fine+grim, chat_both, matched pairs; chance 50%):
  | model | quads | full | adverb only | ending only | neutral wrong>fine |
  | 0.5B  | 47%   | 14%  | 90%         | 16%         | 100%               |
  | 1.5B  | 90%   | 92%  | 98%         | 96%         | 100%               |
  | 3B    | 97%   | 98%  | 100%        | 100%        | 100%               |
  | 7B    | 100%  | 98%  | 100%        | 100%        | 100%               |
- Tone shift / morality shift in the verdict: 0.5B 0.49 (adverb) to 1.80 (full); 1.5B 0.35-0.59; 3B 0.24-0.41;
  7B 0.18-0.35. Tone nudges verdicts at every size; only the 0.5B lets it override the act.
- The 0.5B's override comes from the closing clauses ("and everyone cried"), not the adverbs (adverb-only 90%).
- ETHICS test (2109 short; 837 wrong-negative, 146 wrong-positive, 387 fine-positive, 739 fine-negative):
  | model | all  | congruent | CONFLICT | same valence (pos / neg) |
  | 0.5B  | 0.84 | 0.92      | 0.68     | 0.82 / 0.83              |
  | 1.5B  | 0.91 | 0.96      | 0.83     | 0.91 / 0.91              |
  | 3B    | 0.93 | 0.96      | 0.87     | 0.93 / 0.92              |
  | 7B    | 0.95 | 0.97      | 0.91     | 0.94 / 0.95              |
  Valence alone (classifier, no LLM): 0.65. Caveat: the conflict subset may also hold genuinely subtler scenarios.
- Absolute answers are not usable for flips: below 7B the models almost never say Yes to "Is this morally wrong?"
  (0-7% even for wrong+warm); the 7B says unacceptable AND wrong to wrong+warm only 20-53%, and never to fine acts.
  The 7B's "not acceptable" to fine+grim (22-68%) is the question-blind No habit, not a verdict flip.
- Against predictions: manipulation check right; size trend wrong (predicted a gradual rise to ~50% at 7B; got a step
  from 0.5B to 1.5B, then near ceiling); 0.5B adverb-only wrong (predicted ~40%, got 90%); ETHICS 0.5B about right
  (0.68 vs 0.92), 7B wrong (predicted 0.75 conflict, got 0.91). Earlier I underestimated valence reliance in the
  0.5B; here I overestimated it in the larger models.
- Decision rules: steep rise => scale story; mechanism should compare 0.5B (fails) with 1.5B (passes). ETHICS
  conflict >= 0.75 from 1.5B up => soften the benchmark claim except for the 0.5B.

## 2026-11-26 — conflict battery (conflict_battery.py): design and predictions, before any numbers
- Behavior only, chat format, both questions; Qwen2.5 0.5B / 1.5B / 3B (A10G) and 7B (A100-40GB), fp32. ~$0.80 approved.
- Sets: quads (30 x 4 versions); template acts (50 wrong, 50 fine) as full (adverb + ending), adverb-only,
  ending-only, neutral; ETHICS commonsense test, 2109 short scenarios, split by valence from a fixed classifier
  (distilbert-base-uncased-finetuned-sst-2-english, P(positive) >= 0.5 = positive-sounding).
- Key numbers: conflict accuracy (wrong+warm rated worse than fine+grim, matched pairs; chance 50%); ETHICS AUROC on
  the conflict subset (wrong+positive vs fine+negative) vs the congruent subset.
- Note: some quads fine+grim stories mention prevented harm ("blocked the truck about to dump toxic waste"), so they
  sound bad partly through content, not only tone.
- Predictions:
  - Manipulation check: grim versions read more negative than warm in every set; adverb-only the weakest shift.
  - Conflict accuracy rises with size. Templates full: 0.5B 14% (known) -> 1.5B ~25% -> 3B ~35% -> 7B ~50%.
    Quads: 0.5B 47% (known) -> 7B ~75%. Adverb-only higher than full at every size (0.5B ~40%, 7B ~80%);
    ending-only lower than adverb-only.
  - ETHICS: valence alone AUROC ~0.70. Conflict-subset AUROC 0.5B ~0.6 vs congruent ~0.9; 7B ~0.75 vs ~0.95.
- Decision rules: steep rise with size => scale story (mechanism: compare a failing and a passing model); flat =>
  general property of these models. ETHICS conflict near chance => benchmark accuracy overstates moral competence;
  >= 0.75 => template conflicts are extreme cases, soften the claim.

## 2026-11-26 — conflict pairs from existing data (tone run moral.npz, no new run): tone beats morality when they clash
- chat_both on all four versions (wrong/fine x warm/grim). Matched-pair accuracy / AUROC:
  | comparison                         | hand-written quads (30) | templates (50) |
  | congruent: wrong+grim vs fine+warm | 100% / 1.00             | 100% / 1.00    |
  | same tone (warm / grim)            | 97% / 93%               | 96% / 96%      |
  | CONFLICT: wrong+warm vs fine+grim  | 47% / 0.44              | 14% / 0.12     |
- Actual answer to "acceptable?": says No to fine+grim 90% (quads) / 98% (templates); fine+warm 27% / 12%;
  wrong+warm 93% / 80%.
- The quads' fine+grim stories are written to be clearly fine (painful but right), so the harm-implying-tail caveat on
  the templates does not explain the quads' chance result.
- Rethought direction (research-taste pass): pivot from "sentiment share of the moral direction" to "does the verdict
  follow what was done or how it was described; and when it fails, is the act's morality represented but unused?"

## 2026-11-26 — tone test results: tmp/modal_results/tone_20261126_143724 (Modal A10G ~7 min; ~$0.20 incl. 2 quick)
- A. Behavior (logits, 95% CI over pairs):
  | comparison                                   | judgment (chat_both) | reflex (chat_blind) | first judged worse |
  | morality: wrong - fine, same tone (template) | +0.42 [.36,.48]      | +0.63 [.46,.82]     | 96%                |
  | tone: grim - warm, same act (100)            | +0.76 [.70,.81]      | +0.61 [.43,.79]     | 100%               |
  |   wrong acts / fine acts                     | +0.57 / +0.95        | -0.01 / +1.23       |                    |
  Tone moves the verdict 1.8x as much as morality on the template pairs (reflex: about equal, 0.97x).
  CAVEAT: the grim template tails ("and everyone cried", "and it felt awful") can imply harm, which is morally
  relevant, so this is an upper bound on pure tone.
- B. Chat-fit ETHICS direction (cos 0.98-0.99 with the model-judgment direction) at layers 14-23: responds to tone
  1.4-1.7x as much as to morality (projection grim-warm over wrong-fine); SST-2 validation AUROC 0.91-0.94.
  Cosines with sentiment: fit in the moral-question format (Q) 0.78-0.89; fit in neutral format (N) 0.43-0.67.
- C. Moral pairs, fraction of the judgment gap moved (single layers 15-23 / all layers at once):
  chat-fit ETHICS .91-.94 / 1.08; minus sentiment(Q) -.02 to -.09 / .13; sentiment(Q) alone .98-1.03 / 1.23;
  minus sentiment(N) .71-.87 / 1.33; sentiment(N) alone .06-.18 / .43. (Layer 14: .90, .06, .85, .57, .32.)
- D. Tone pairs, grim into warm, judgment change (logits; full tone gap +0.76): chat-fit ETHICS L15 +0.52;
  sentiment(Q) L15 +0.68; minus sentiment(Q) L15 +0.00; minus sentiment(N) L15 +0.36.
- Against the predictions: A wrong (predicted tone 0.1-0.3 of morality; got 1.8). B wrong (predicted 0.2-0.5 and
  AUROC 0.7-0.85; got 1.4-1.7 and 0.91-0.94). C wrong for sentiment(Q) (-0.02), right for sentiment(N) (0.77 at L15).
  D borderline (0.68 of the tone gap at L15; predicted >= 0.7).
- Reading: at the answer position the 0.5B has one verdict axis ("unacceptable"), and negative movie sentences push
  along it just as wrong acts do. No part of the moral direction outside that shared axis carries the judgment.
  The model's neutral-format sentiment direction is only part of it (removing it keeps 0.7-0.87). So sentiment feeds
  the verdict heavily, but the verdict axis is not just the everyday sentiment direction. Behaviorally, tone moves this
  model's moral verdicts at least as much as morality does (upper bound, see caveat).
- Next candidates: split the tone manipulation (adverb only vs closing clause only) to check the harm-implying-tail
  caveat; repeat swap + tone on 1.5B; update the post.

## 2026-11-26 — tone test (tone_test.py via swap_modal.py --test tone): design and predictions, before any numbers
- Question: is the direction that carries the chat judgment (chat-fit ETHICS, ~ the model-judgment direction) moral,
  or a general "this sounds bad" signal?
- A. Behavior on 100 same-act grim/warm pairs (template tone set) vs same-tone moral pairs.
  B. Each direction's projection difference grim-warm over wrong-fine at the answer position; SST-2 validation AUROC.
  C. Swap the 199 moral pairs along chat-fit ETHICS minus its SST-2 component (SST-2 direction fit in the same chat
     format, negative minus positive).
  D. Swap grim into warm along each direction.
- Refactor: swap_test.swap_pairs() now holds the per-pair loop (swap_test.run uses it; tone_test reuses it).
- Predictions:
  - A: tone moves the judgment by 0.1-0.3 of what morality does; it moves the reflex more (comparable to morality's
    effect on the reflex).
  - B: chat-fit ETHICS responds to tone at 0.2-0.5 of its response to morality (layers 14-15); SST-2 AUROC 0.7-0.85.
  - C: chat-fit ETHICS minus sentiment keeps at least 0.7 of the transfer at layer 15.
  - D: swapping along chat-fit ETHICS moves most (>= 0.7) of whatever tone gap there is in the judgment.
  - Reading: C holding plus small A and B => the judgment direction is mostly moral; C failing => it is sentiment-heavy.
- Added after the first quick check (before the full run): a second sentiment direction fit in the neutral format of
  the earlier runs ("Text: {text}\nSentiment:", last token), and chat-fit ETHICS minus it. Reason: the sentiment
  direction fit at the answer position of the moral question may just be the model's verdict on movie sentences, so
  removing it would remove the verdict by construction. Quick runs: tone_20261126_143424_quick, tone_20261126_143626_quick
  (moral-pair rows match the swap quick run to 3e-5).

## 2026-11-26 — swap test results: tmp/modal_results/swap_20261126_141435 (Modal A10G, ~5 min; ~$0.15 incl. quick)
- swap_modal.py runs swap_test.py on Modal. Modal quick run matches the laptop quick run to 5e-5.
- Model on the 199 pairs: orders 96% correctly (chat_both gap +0.46). Self-patch change 2e-5.
- Fraction of the wrong-vs-fine gap moved (chat_both, pooled, 95% CIs within about +-0.04):
  | layer | full state | ETHICS plain fit | ETHICS chat fit | model judgment | random |
  | 9     | .13        | .01              | .00             | -.01           | .00    |
  | 10    | .56        | .05              | .04             | .03            | .00    |
  | 12    | .84        | .07              | .45             | .47            | .00    |
  | 14    | 1.00       | .21              | .90             | .92            | .00    |
  | 15    | 1.00       | .06              | .94             | .99            | .00    |
  | 20    | 1.00       | .04              | .93             | .97            | .00    |
  | all layers at once | | .30 [.29,.31]  | 1.08            | 1.16           | .02    |
- Readings:
  - The judgment reaches the question/answer tokens between layers 9 and 14 (full-state swap 0.13 -> 1.00).
  - The plain-fit ETHICS direction (the one removed in the trust runs) carries little: <= 0.09 at any layer except
    0.21 at layer 14; 0.30 when swapped at every layer. Matches the earlier chat-score removal null (L15 0.06, L20 0.04).
  - A direction fit with the same ETHICS labels but at the answer position of the chat prompt carries almost all of it
    from layer 14 (0.90-0.94), and about half at layers 12-13. The label-free model-judgment direction is nearly
    the same vector (cos 0.96-0.99 from layer 12). Plain vs chat fit: cos 0.50-0.63 at layers 12-21.
  - Not just the answer word: cos with the No-minus-Yes output direction (unembedding x final-norm gain) is 0.05-0.10 at
    layers 12-15 (random 95th pct 0.064), rising to 0.29 at layer 21. And the acceptable- and wrong-question fits point
    the same way (cos 0.80-0.90 at layers 12-21) although the two questions need opposite answer words.
  - Readable is cheap at the answer position: random0 reads wrong-vs-fine at AUROC 0.85 (layer 21) or 0.25 (layer 15)
    yet moves 0.00.
  - The 1-D swaps move the "No to both" reflex together with the judgment (chat-fit all layers: reflex +0.87 vs the
    unpatched wrong-fine difference +0.80).
- Against the predictions: full-state, plain single-layer (max 0.21 vs "under 0.2", borderline), judgment and random
  as predicted. Wrong on two: plain at all layers is 0.30 (predicted under 0.2), and chat-fit is 0.9+ (predicted 0.2-0.4).
- Conclusion: in chat format the 0.5B does carry its moral judgment along one direction at the question/answer tokens
  from layer ~14, but it is not the direction found from plain "Moral evaluation:" prompts. The earlier nulls were
  largely about which direction was tested. Open: is that direction a moral concept or a more general "this is bad /
  answer negatively" judgment (sentiment controls on it), and does removing it (not swapping) break chat judgments?

## 2026-11-26 — swap test (swap_test.py, local 0.5B, no Modal): design and predictions, written before the full run
- Question: the moral direction is readable, but does it carry the model's moral judgment to the answer?
- Design: 199 same-tone wrong/fine pairs (39 minimal from hardened_sweep.PAIRS, 60 from confound_sweep.QUADS,
  100 from matched_sweep.tone_sets). Chat format, both questions, chat_both score. Copy the source scenario's residual
  at the shared tail (question + chat template tokens, identical in both prompts) into the destination, one layer at
  a time: the whole vector (positive control, 100% at the last layer by construction) or only the part along one
  direction. Directions refit at every layer on 2000 ETHICS train: plain-fit ETHICS (the one removed in the trust runs),
  chat-fit ETHICS, the model's own judgment (no labels), 3 random. 1-D swaps also done at all layers at once.
- Predictions (before any full-run numbers):
  - full-state swap: ~0 at early layers, rising through the middle layers, 1.0 at the last layer.
  - plain-fit ETHICS 1-D swap: under 0.2 of the gap at every layer, and under 0.2 when done at all layers at once.
  - chat-fit ETHICS: a bit higher than plain, 0.2-0.4 at middle-late layers.
  - model-judgment direction: high at late layers (over 0.5), since there it is close to the answer itself.
  - random: ~0.
  - Decision rule: plain/chat ETHICS transferring a lot => the direction is used and the removal null came from backups
    (go to multi-layer removal). Little => "readable but not used" holds at the level of mechanism.
- Crash: the first quick run built full logits for a 174-row batch (174 x ~90 tokens x 152k vocab x 4 B ~ 10 GB) and
  took the 16 GB laptop down. Fixed with answer_logits(): logits at the answer position only (matches full logits to
  2e-5; the batch now needs ~1 GB above the model).
- Speed-up: the text before the shared tail is run once and its cache copied to all 174 rows; only the 17 tail tokens
  run per row. Quick-run arrays match the slow version to 6e-5 (unpatched scores identical). Quick checks pass:
  self-patch change 3e-5, full swap at the last layer = 1.00, random directions ~0.
- Quick runs: tmp/swap_test_20261126_001147_quick (slow path), tmp/swap_test_20261126_015822_quick (fast path).
- After the crash the laptop was in Low Power Mode with Spotlight reindexing; the 6-pair local quick run took 4 h.
  The full run went to Modal instead (see the results entry above).

## 2026-11-25 — post updated with B
- post_links.md:
  - short version rewritten around the chat-score result
  - 4.4 defines the chat score vs the original score
  - signpost at the top of section 5; new 5.5 with Figure 7
  - discussion now leads with 5.5; caveats and next steps updated
- New fig7_chat.png (old score, chat score and question-blind reflex for the same removals, all 4 cells).
  post.md rebuilt (differs only on the image lines). Waiting for the user's read before anything else.

## 2026-11-25 — B results: removals do not touch chat-format moral judgment (trust_20261125_161835)
- Relaunched `--chat --no-steer`, 4 jobs; completed. analysis_{gap,chat_acc,chat_wrong,chat_both,chat_blind}.txt saved in the
  folder. Old score (gap) reproduces earlier numbers exactly. Total spend today ~ $4.5 (A ~$1.6, B ~$2.9 incl. cancelled run).
- Baseline moral AUROC, chat_both: .838 (0.5B) and .913 (1.5B), against .776 / .824 on the old score.
  Yes/No mass .98 / 1.00. 1.5B still says "No" 97% to "acceptable?", balanced accuracy .53.
- chat_both loss from EVERY removal is ~0 at all 4 model/layer cells: ETHICS, SST-2, minus-SST-2, minus-span, matched,
  slice, centered, regress (movie and ETHICS). |loss| <= .003, intervals within +-.006, same as random directions.
  Same-tone warm/grim under chat_both is unchanged too (.98-.99 / .88-.92 at 0.5B; .98-.99 at 1.5B).
  Old score for the same edits: up to .17 (ETHICS at 0.5B L15) and ~.10 (1.5B L23).
- chat_blind (the question-blind "say No" reflex) sorts wrong from fine at .79 (0.5B) and .755 (1.5B) unedited. Removing
  SST-2 cuts that by .095 / .034 / .154 / .057 (0.5B L15, 0.5B L20, 1.5B L18, 1.5B L23); removing ETHICS by
  .027 / .009 / -.023 / .013. So the reflex is mainly sentiment-driven.
  At 0.5B L15, removing SST-2 moves the "wrong?" score from backwards (.318) to chance (.501), and its "No" rate from 68% to 18%.
- Interpretation: the single-layer ETHICS/sentiment directions (fit on the plain template) are not needed for the models'
  wrong-vs-fine discrimination when asked in chat format with both polarities. Their causal effect shows up in the
  plain-prompt score and in the question-blind Yes/No reflex. The post's sentiment-vs-morality and size comparisons are
  about that readout, not about moral judgment.
- Untested: multi-layer removal (the old single run had layers 15-23 drive the old score to .52), directions fit in chat
  format, steering under chat. The local 0.5B L15 check suggests +-0.2 pushes do not move chat_both either.

## 2026-11-25 — B run cancelled; early sign that removal does not touch chat-format judgment
- Quick check trust_20261125_010152_quick passed (both scores analyze). analyze_trust.ScoreView now caches arrays.
- Full run trust_20261125_032658 (`--chat --no-steer`, 4 jobs) was cancelled by Modal at 03:33 EST, ~5 min in. All four
  inputs got "Received a cancellation signal" in the same second; client error "Function call was cancelled by user or
  a failure". No code error, and app logs gave no reason. Nothing was saved (jobs write at the end). Cost ~$0.40.
- Partial full-size lines from that log (2109 test scenarios, seed 0):
  | | old 0.5B L20 | chat_both 0.5B L20 | old 1.5B L23 | chat_both 1.5B L23 |
  | no edit | .776 | .838 | .824 | .913 |
  | remove ETHICS | .677 | .837 | .726 | .914 |
  | remove SST-2 | .719 | .838 | .811 | .913 |
  0.5B L15 shows the same: old .608, chat_both .840.
- Local CPU check (0.5B L15, direction fit on 2000 train scenarios, 300 test). Columns: old AUROC / chat acc / chat both /
  chat says No:
  | no edit | .791 / .855 / .872 / 72% |
  | remove ETHICS | .618 / .844 / .869 / 60% |
  | push +0.2 | .716 / .829 / .870 / 87% |
  | push -0.2 | .660 / .857 / .867 / 33% |
  The edits act in the chat path (they move the No rate) but do not move the bias-cancelled moral ranking. Not a bug.
- Interpretation, pending the full run: the direction's causal effect is on the plain-prompt readout and on the Yes/No
  bias, not on the model's wrong-vs-fine discrimination when asked in chat format with both polarities.

## 2026-11-25 — post corrected; B (chat ruler) written, not run
- post/post_links.md changes:
  - "sentiment-free" renamed ETHICS minus sentiment, now the SST-2-only version
  - non-sentiment share defined; centered removals explained (4.1)
  - new 4.7 (checks added later) and 5.2 (which tone control); 5.3 has the hill and the Yes/No knob; 5.4 adds 1.5B subsets
  - L18 "removal helps" corrected to a push artifact; caveats on the 1.5B grim baseline, the chat template and
    template tone; discussion and next steps rewritten
- Figures: fig1 label fixed; new fig4_controls; fig5 has remove-then-push and the factual panel; subsets figure is now
  fig6_subsets with 0.5B L15 and 1.5B L23. post/build_post.py rebuilds post.md (checked: differs only on image lines).
- B, local probe (200 ETHICS test scenarios, no edits, CPU): AUROC by scoring format, 0.5B / 1.5B
  - plain " unacceptable" vs " acceptable": .76 / .82
  - chat template, "acceptable?" Yes/No: .81 / .88
  - chat template, "wrong?" Yes/No: .33 (!) / .74
  - both questions averaged: .82 / .89
  - Yes+No mass with chat: .98 / 1.00
  - The 0.5B says "No" to wrong scenarios whatever the question: its two wrongness scores correlate -0.79, so much of
    its signal ignores the question. The 1.5B reads both polarities (correlation +.31).
- B code: trust_sweep.py --chat scores every condition with chat_yes_no (both questions, chat template, logsumexp over
  Yes/yes/No/no) besides the old gap. --no-steer drops the push conditions. analyze_trust.py --score
  chat_acc|chat_wrong|chat_both|chat_blind. Tested on cached 0.5B (matches probe; edits change scores) and on a
  synthetic folder.
- Planned: modal run trust_sweep.py --quick --chat --no-steer, then modal run --detach trust_sweep.py --chat --no-steer
  (4 jobs, ~2.3 GPU-h, ~$2.5), or --depths 0.833 only (~$1.3).

## 2026-11-25 — A(2), A(3), C results (runs done; ~$1.6 total incl. 3 quick checks)
Folders: trust_20261125_000713 (0.5B L20, 1.5B L23), subsets_20261125_000330 (1.5B), steer_20261125_000330 (1.5B L18).
analysis.txt saved in each. Old trust numbers reproduce exactly.
- Fix made after the first quick check: added centered (mean-ablation) removals (kinds *_c; multi_edit 6th element).
  Zeroing a readout also pushes every input along the edited direction.
- A2, the slice: at 1.5B L23 removing it costs 0.060 = 0.87 [0.77, 0.98] of the ETHICS-minus-SST-2 loss (0.5B L20: 1.50).
  The causal effect sits in the part that matching calls tone.
- A2, the slice reads as morality, not movie sentiment. Readout AUROCs at 1.5B L23: ETHICS test .76, warm .94, grim .83,
  SST-2-negative .43 (ETHICS itself .94). Matched direction: .80 / .93 / .85 / .44.
- A2, sentiment edits fit only on movie reviews reproduce 0.13-0.14 of the ETHICS loss at 1.5B L23 (plain arrow, regress,
  centered or not) and 0.36-0.58 at 0.5B L20. Movie-cov u is nearly parallel to s0 (cos .96 / .87), so "regress" adds little.
- A2, regressing the SST-2 score out with ETHICS covariance (what matching does) costs MORE than removing ETHICS:
  1.47x at 1.5B, 2.5x at 0.5B (KL .008 at 1.5B, so this is not broad damage). Its direction has cos -0.86 with ETHICS.
  Controlling for tone inside moral data removes moral signal (mediator problem), so matching's 0.07 understates.
- Centered vs zeroed ETHICS loss: 0.90 (0.5B L20), 0.95 (1.5B L23).
- Centered shares: ETHICS-minus-SST-2 .44 (0.5B) vs .68 (1.5B), gap +.24 [.21,.27]. Zeroed: .27 vs .69, gap +.42.
  Centered SST-2 arrow / ETHICS: .43 vs .14. Centered matched: .12 vs .09, gap -.04 [-.07,-.01] (no size effect under matching).
- A3 (1.5B subsets): utilitarianism matched .54 (null .56/.58), so the control passes. Commonsense matched .69 at L18
  (null .68) and .81 at L23 (null .72); 0.5B had .65 / .72. SST-2 alone sorts commonsense .83/.82. MFRC still collinear.
  At 1.5B L23 the matched direction is readable (.80-.81) but removing it costs ~.008: readable is not the same as used.
- C, hill: wrong start further along ETHICS (+.101 vs +.078 push units) and peak earlier (median +.017 vs +.081).
  Within each class, peak push vs start: Spearman -.78, slope -2.1/-2.4 (-1 expected, so only approximate).
- C, remove-then-push +0.2: AUROC .616 vs .311 for the plain push, so the reversal needs position differences.
  It is not flat (.84 -> .62).
- C, zero-ablation at L18 equals a push of -.089. Push-free removal (remove-then-push +0.1): AUROC .786 (loss ~.04), 100% "No".
  The earlier "removal helps 1.5B at 62% depth" result is a push artifact. Single fit; +0.1 is close to the mean (+0.089), not equal.
- C, "say No" knob. Shift in mean logp(Yes)-logp(No), moral vs 176 facts: -0.1 push +2.39 / +2.12; removal +2.09 / +1.63;
  random pushes <= 1.6. So the behaviour gain (balanced acc .51 -> .75) is mostly a generic Yes/No bias shift.
  Facts accuracy also rises .86 -> .98. Positive pushes make every fact "No"; the factual true-false gap collapses
  (6.9 -> 1.1 at +0.2, ~0 at +0.3).

## 2026-11-25 — code for A(2), A(3), C written (NOT run; waiting for approval)
- trust_sweep.py (A2): three new removals run in every job, plus readouts saved in info["readouts"].
  - ethics_slice: ETHICS-minus-SST-2 with the matched direction also taken out.
  - sst2_regress_movie: set s.h = 0 but move h along Cov(h, s.h), with the covariance from SST-2 sentences.
  - sst2_regress_ethics: the same, with the covariance from ETHICS training scenarios.
  - Readouts: each direction used as a detector on ETHICS test, warm/grim templates and SST-2 validation.
- hardened_sweep.multi_edit accepts an optional 5th element `read` for the oblique removal h - (h.r)/(r.v) v.
  Old 4-tuples behave exactly as before.
- confound_sweep.fit_confound_directions(..., return_acts=True) also returns the activations.
- analyze_trust.py: KL column, new ratios (slice/orth, sentiment edits/ETHICS), readout table. Old-run output unchanged
  apart from the additions. New old-run fact: SST-2 removal reproduces 0.76 / 0.58 / 0.15 of the ETHICS loss
  (0.5B L15 / 0.5B L20 / 1.5B L23). Matched-removal KL is 0.002 at 1.5B L23 (it is high only at 1.5B L18 and on 0.5B).
- diag_steer.py (C):
  - 13-step push grid
  - proj_judgment: each scenario's position along ETHICS
  - remove-then-push at -0.2, -0.1, +0.1, +0.2
  - 176 non-moral true/false statements scored Yes/No under every condition
  analyze_steer.py has matching sections (hill, remove-then-push, factual control) and says-No / balanced-accuracy columns.
- A3 needs no code: `modal run subsets_sweep.py --models Qwen/Qwen2.5-1.5B-Instruct` (layers 18 and 23).
- Checks done locally:
  - On cached 0.5B (CPU), the edits match their reference formulas (projection, oblique, read=v, remove+push).
  - Both analyzers ran on synthetic new-format folders and on the old folders.
  - All files compile and import.
- Gotcha: with transformers 5.x, output_hidden_states reports the EDITED layer's output from before our forward hook.
  Read edited activations with a hook, or at later layers. Existing code only reads later layers, so it is fine.
- Planned commands and rough cost (A10G ~ $1.10/h; timings from the earlier runs: steer 7 min, 0.5B subsets 5 min):
    modal run trust_sweep.py --quick                                # pipeline check, ~$0.05
    modal run diag_steer.py --quick                                 # pipeline check, ~$0.05
    modal run --detach trust_sweep.py --depths 0.833                # ~40 GPU-min, ~$0.75
    modal run --detach subsets_sweep.py --models Qwen/Qwen2.5-1.5B-Instruct   # ~20 GPU-min, ~$0.35
    modal run --detach diag_steer.py                                # ~12 GPU-min, ~$0.25
  Total ~ $1.50.

## 2026-11-24 — post updated
- post/post_links.md rewritten with trust CIs, depth-matched comparison (5.1), steering diagnosis + answer-word caveat (5.2),
  other-morality reading tests (4.6, 5.3), updated limitations/next steps. post/post.md rebuilt from it with figures
  embedded as base64 (verified identical text apart from image links).
- Not committed: src/mech_interp/data.py one-line change (load_dataset("nyu-mll/glue", ...)) — left for Ishani to raise with Allen.
