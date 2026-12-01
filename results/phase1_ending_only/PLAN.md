# Phase 1 plan: why does `ending only` survive ablation? (Qwen2.5-1.5B-Instruct)

Written 2026-11-30 before any model run. Nothing in tmp/, post/ or notes/ is modified.

Inputs (existing, read only)
- directions: tmp/modal_results/tone_1.5B_20261126_155826/directions.npz
  verdict = eth_chat_{q}, sounds-bad = sentiment_{q}, moral-only = eth_chat_minus_sent_{q}; one per layer and question
- reference knockout: tmp/modal_results/knockout_20261126_163708/knockout.npz
- stimuli: conflict_battery.stimuli(); prompt: swap_test.chat_prompt(); verdict score = average of both questions

Known before running (recomputed from saved scores, no new run)
- Baseline conflict margins are the same for ending (+1.43) and adverb (+1.46), so a larger starting margin is not the reason.
- With `verdict` ablated, ending conflict accuracy is 88% on the averaged score, 40% on "acceptable?" alone and 86% on
  "wrong?" alone. Adverb: 44% and 44%. So the survival looks specific to the "wrong?" question. To be confirmed by stage 1.

Checks that must pass
- Ablation here reproduces the saved knockout scores for all five conditions (report max abs error; MPS vs CUDA).
- Self-patch changes nothing; pasting the tail at the last layer moves 100%.

Stages
1. Reproduce. Split every number by question.
2. Geometry. Directions fit on ending/adverb/templates/quads (wrong minus fine; wrong-warm minus fine-grim) at the answer
   token, layers 13-27, vs verdict / moral-only / sounds-bad / random.
3. PCA. Pair differences wrong minus fine: uncentered SVD (energy per component, mean included) and centered PCA.
4. Rank-k ablation, cross-fitted (fit on even pairs, tested on odd, and the reverse), mean-ablation only:
   a. top-k of ending differences; b. top-k of adverb differences; c. verdict + top-k ending differences orthogonal to it;
   d. verdict + top-k ending differences measured while verdict is already ablated (the surviving signal);
   e. control: random k-dim subspaces inside the top 50 components of ETHICS activations. This is a harder control than a
      random unit vector, which carries almost none of the variance.
5. Swap, layers 0-27, length-matched pairs so scenario tokens line up one to one. Sites: question+answer tokens (16), the
   ".\n" token that ends the scenario (NOT covered by the 16-token ablation), main clause, ending clause.
   Whole state and 1-D verdict. Repeated with moral-only and verdict ablated (which site carries the SURVIVING gap?).

Logical constraint, stated up front: the ablation covers the answer token at every layer 13-27. Reading the act late from
main-clause tokens therefore cannot restore the ablated component. Late reading can only explain survival if it
delivers the act in OTHER directions at the answer token. Stages 4 and 5 test the two halves of that separately.

Criteria
- "broken" (lenient) = held-out ending conflict accuracy <= 78% (adverb-only under moral-only removal);
  "broken" (strict) = 95% interval includes 50%.
- It only counts as selective if same-tone accuracy stays >= 90%; otherwise it is general damage and is reported so.
- A rank is reported only if it also beats the random-subspace control of the same rank.
