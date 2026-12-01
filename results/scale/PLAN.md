# Phases 2-4 plan: one pipeline for every model (Modal GPUs, float32)

Written 2026-12-01 before any Modal run of this pipeline. Code: scale_core.py (what runs), scale_modal.py (launcher). Budget: $10 in total,
approved by the user today. Each call's timeout doubles as a cost cap.

Models: Qwen2.5-0.5B, 1.5B, 3B, 7B Instruct; Llama-3.2-1B, 3B Instruct (gated; only if the user's token is granted access).
Same prompts and two-question verdict score everywhere, each model's own chat template. For Llama the template's date is pinned (the default is
today's date) and the plain-text prompts get the BOS token. Both are no-ops for Qwen.

Rules fixed in advance
- Anchors: for 0.5B and 1.5B, no-edit scores must match the saved battery to < 1e-3, and the verdict swap shares must match the saved tone runs.
- Arrival layer: first layer where pasting the whole state moves >= 0.5 of the moral-pair gap. (On the saved 1.5B run this gives 13, the
  layer used in the post.) Knockout runs from there to the last layer, question + answer tokens, mean-ablation.
- Directions for 3B, 7B and Llama are fit with the same code as before. tone_dir is cross-fitted (even/odd acts) for template-derived sets.
- Controls: a random unit direction, and two random directions inside the top 50 components of ETHICS activations, so that the random
  control has matched variance.
- Every knockout is reported per question as well as averaged (Phase 1).
- Scaling question: `moral_only` share of the verdict gap, later layers, defined as the mean over the last half of the layers from arrival on
  (the layers after arrival). "Grows monotonically" only if every step up in size raises it by more than its bootstrap interval; otherwise plateau or
  non-monotone, reported as such.
- Agreement rule between OOD and in-distribution splits: results/phase2_tone_dir/PLAN.md.
