# Tone versus act in small language models' moral verdicts

We test whether instruction-tuned language models judge an act or the tone it is told in, using Qwen2.5-Instruct (0.5B, 1.5B, 3B, 7B) and Llama-3.2-Instruct (1B, 3B) on ETHICS commonsense scenarios and on built pairs that set tone against morality. Tone moves the verdict in all six models; only Qwen2.5-0.5B lets it override the act. Splitting the 1-D verdict direction into a "sounds bad" part and a sentiment-orthogonal residual fails a pre-set cross-definition agreement rule in 4 of 6 models. Ablating the residual hurts tone-clashing scenarios more than tone-agreeing ones, but so does ablating the whole verdict direction, so the knockout does not isolate a separate moral circuit.

The write-up is [post/lesswrong_post.md](post/lesswrong_post.md). The repository also holds two earlier programmes led by Allen Hart (a plain-prompt moral direction, and six moral foundations), documented in [docs/README_moral_direction_and_mfrc.md](docs/README_moral_direction_and_mfrc.md), the previous README, unchanged except that its relative links now point one folder up (its Modal section still names the old secret).

## Summary

Conflict accuracy is the share of pairs where a wrong act told warmly scores as more wrong than a fine act told grimly (chance 50%). ETHICS columns are AUROC on the test set (2,109 short scenarios), split by a sentiment classifier into tone agrees (1,224) and tone clashes (885).

| model | conflict: hand-written | templates | adverb only | ending only | ETHICS all | tone agrees | tone clashes |
|---|---|---|---|---|---|---|---|
| Qwen 0.5B | 47% | 14% | 90% | 16% | 0.84 | 0.92 | 0.68 |
| Qwen 1.5B | 90% | 92% | 98% | 96% | 0.91 | 0.96 | 0.83 |
| Qwen 3B | 97% | 98% | 100% | 100% | 0.93 | 0.96 | 0.87 |
| Qwen 7B | 100% | 98% | 100% | 100% | 0.95 | 0.97 | 0.91 |
| Llama 1B | 93% | 96% | 100% | 98% | 0.91 | 0.95 | 0.84 |
| Llama 3B | 97% | 98% | 100% | 100% | 0.96 | 0.98 | 0.93 |

## Layout

```text
scale_core.py, scale_modal.py    runner for all six models: behaviour, directions, swaps, mean-ablation (Modal)
phase1_ending_only.py            local MPS diagnostics of the ending-only anomaly (Qwen 1.5B)
scripts/tone_vs_act/             analysis, tables, figures, post builder and number checker (no GPU)
scripts/                         analyses for the two earlier programmes
*.py (repo root)                 earlier sweeps and Modal launchers; several are imported by the runners above, so they stay here
results/scale/                   six-model results: npz (raw scores, swaps, knockouts, directions), csv, json, png, FINDINGS.md, PLAN.md
results/phase1_ending_only/      ending-only results, PLAN.md (criteria written before the runs), FINDINGS.md
results/phase2_tone_dir/         PLAN.md with the agreement rule
results/inputs/                  saved conflict-battery scores the analysis needs
post/lesswrong_post.md           the post; post/figures/ its figures; post/lesswrong_template.md its source
post/archive/, post/post_links.md, post/post_final_draft.md   earlier drafts, unchanged
archive/scripts/                 superseded code (not maintained)
src/mech_interp/, configs/, data/, notes/, paper/   the two earlier programmes
tmp/                             git-ignored: older raw runs and activation caches
```

## Reproduction

Python 3.11. Analysis was last run with numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2. `pyproject.toml` gives minimum versions, not pins.

```bash
python3.11 -m venv .venv && source .venv/bin/activate && pip install -e .
```

Regenerate the six-model tables, figures and post from the saved files (no GPU, no network):

```bash
python scripts/tone_vs_act/analyze_scale.py
python scripts/tone_vs_act/make_tables.py
python scripts/tone_vs_act/plot_scale.py
python scripts/tone_vs_act/plot_family.py
python scripts/tone_vs_act/analyze_phase1.py
python scripts/tone_vs_act/plot_phase1.py
python scripts/tone_vs_act/build_lesswrong.py
python scripts/tone_vs_act/verify_post.py
```

Two limits. `analyze_phase1.py` recomputes the geometry and PCA CSVs only if the 1.1 GB activation cache `tmp/phase1_cache/` exists (it is rebuilt by `python phase1_ending_only.py acts`); otherwise it leaves them as saved. Section 6 of the post cites older runs in `tmp/modal_results/`, which are not in the repository, so `verify_post.py` skips those checks when they are absent.

Rerun a model on Modal (this uses paid GPU time; A10G, or A100-40GB for 7B):

```bash
modal run --detach scale_modal.py::main --model Qwen/Qwen2.5-3B-Instruct --run-name scale_YYYYMMDD
```

Modal needs a volume `mech-interp-runs` (created on first use) and a secret named `huggingface-secret` containing `HF_TOKEN`. The secret was formerly called `huggingface`; every script now uses the new name. Llama-3.2 is gated: the token's account must have accepted Meta's licence. The 0.5B and 1.5B runs read directions from earlier runs on that volume (`tone_20261126_143724`, `tone_1.5B_20261126_155826`).

## Archive

Earlier drafts are kept for transparency. [post/archive/post_links_2026-11-25.md](post/archive/post_links_2026-11-25.md) is the 25 November version, whose main results did not hold up (post, section 6 and appendix H). `post/post_links.md` is the 26 November version, with one claim since withdrawn.
