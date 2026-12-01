# Phase 1 findings: why `ending only` survives ablation (Qwen2.5-1.5B-Instruct)

Local run, MPS float32. Plan and criteria were written before any model run (PLAN.md). Every number is in a saved file:
phase1_results.json, geometry_cosines.csv, pca_energy.csv, rank_sweep.csv, swap_transfer.csv, repro_check.json. Figure:
phase1_ending_only.png.

## Answer in one paragraph
Best-supported reading: `ending only` survives because about half of its "wrong?" signal lies outside the ablated `verdict` direction.
On "wrong?", pasting `verdict` at the question + answer tokens (layers 17-27) moves 0.46 to 0.56 of the `ending` gap; for `adverb` it moves 1.08 to 1.58.
On "acceptable?" it moves 0.99 to 1.14 and 0.95 to 1.06. The averaged score keeps the surviving "wrong?" signal, so accuracy stays high.
Not supported: a multi-dimensional subspace (a 1-D direction fit on `ending` is enough), and late reading from the main clause.
Partly supported: late reading from the ending-clause words. With `verdict` removed they still carry 0.34 of the surviving gap at layer 13
and 0.15 at layer 15, against 0.87 at the question + answer words. This is a smaller route on top of the off-direction signal, not instead of it.
Why the `ending` "wrong?" direction differs from `verdict` is not established.

## What was checked and what came out
1. Reproduction. All 10 reproduction passes match the saved CUDA run (max abs log-prob difference 1.1e-4). All
   conflict and same-tone accuracies in the post's 5.4 table reproduce exactly.
2. Split by question (conflict accuracy, `ending`). Nothing removed: acceptable? 92%, wrong? 96%. Moral-only removed: 42% and 96%.
   `verdict` removed: 40% and 86%. Adverb with `verdict` removed: 44% and 44%.
3. Geometry (cosines averaged over layers 17-27). `ending` wrong-minus-fine vs `verdict`: 0.96 (acceptable?), 0.83 (wrong?). `adverb` vs
   `verdict`: 0.98 and 0.96. Random direction: 0.01.
   Not decisive on its own: templates also have a low wrong?-cosine (0.87) and still break under `verdict` removal.
4. PCA. `ending` is not more spread out than `adverb`: first uncentered component 0.63 vs 0.57 ("wrong?", layers 17-27).
5. Rank (cross-fitted; pairs split into two halves). A one-dimensional direction fit on `ending` takes `ending` conflict accuracy from 96% to 48%,
   and `verdict` takes it to 88%. The same direction drops same-tone pairs to 51% and plain acts to 36%, so by the pre-set rule it is
   general loss of the act signal, not a selective break. No rank from 1 to 16 (nor the verdict+k variants) broke
   `ending` while keeping same-tone at 90% or above. No 2D or 3D subspace is needed. Rank-matched random subspaces
   (rank 1 to 5) leave `ending` at 92% to 98%; from rank 8 the random control also loses accuracy.
   Caution on the pre-set rule: one random rank-8 draw gives `ending` 76% with same-tone 91%, so it would itself count as a
   'selective break'. The rule is only meaningful at rank 5 or below.
6. Swap, nothing removed, 37 length-matched `ending` pairs (self-patch error 6e-5; swapping every position moves 1.00 at every layer).
   Main clause share of the gap: 0.30 at layer 13, 0.08 at layer 15, 0.01 at layer 16. Question + answer tokens: 0.63 at layer 13, 1.05 at layer 16.
   The act is still read a little from the main clause after layer 13 and not after layer 16.
7. Swap with `verdict` removed (37 pairs). Surviving gap: "wrong?" +0.69, "acceptable?" -0.06, averaged +0.32.
   On "wrong?", pasting the main clause at layer 13 moves -0.10 of it, question + answer tokens 0.87, ending clause 0.34, `.\n` -0.12.
   Rejected: "the model reads the act from the main clause after layer 13, around the ablated tokens". The surviving signal is
   mostly at the ablated positions by layer 13 (0.87), with the ending clause still carrying 0.34; at layer 10 it is split between the ending-clause words (0.58) and the question + answer words (0.40).
8. Contrast (`adverb`, `verdict` removed, 33 pairs). Surviving gap: "wrong?" -0.11, "acceptable?" -0.05 (logits): nothing survives, so shares are not meaningful.

## Limits
- One model, one seed for the random control (two draws), one fit of the existing directions. The rank test halves share the three ending phrases.
- The swap uses length-matched pairs (37 of 50 `ending`, 33 of 50 `adverb`), because scenario words must line up one to one.
- The `adverb` "wrong?" gap is small (0.56 logits), so its shares are noisy; its overshoot above 1 is not evidence of anything.
- The ".\n" token is not the route for `ending`. For `adverb`, it carries some of the gap at layers 10 to 15 (0.22 to 0.35, averaged).
- Why the "wrong?" `ending` direction differs from `verdict` is not established. Single-question scores also carry the "No" habit.
