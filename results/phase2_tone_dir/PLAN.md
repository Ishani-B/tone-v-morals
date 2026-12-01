# Phase 2 plan: in-distribution `tone` direction (Qwen2.5-0.5B and 1.5B)

Written 2026-12-01 before any Phase 2 model run. Local MPS float32. Nothing in tmp/, post/ or notes/ is modified.

Directions (answer token, moral chat prompt, one per layer and per question)
- tone_dir: grim minus warm, same act, averaged over wrong and fine acts (50 wrong + 50 fine template acts).
- verdict_dir (eth_chat), sounds_bad_dir (sentiment, movie reviews in the moral prompt) and neutral_sentiment_dir: existing,
  from tone_20261126_143724 (0.5B) and tone_1.5B_20261126_155826.
- moral_only_in_dist = verdict_dir minus its component along tone_dir (renormalised). OOD version: existing eth_chat_minus_sent.

Guard against fitting and testing on the same acts: template-derived sets and the template rows of the swap pairs use a
tone_dir fit on the other half of the acts (even/odd). Quads, minimal pairs, ETHICS and the geometry use the all-acts fit.
Limit stated up front: the tone words (5 adverbs, 3 endings) are the same in every fold, so this does not test new wording.

Runs
1. Geometry: cosine matrix of the four directions, every layer, both questions, plus fold-to-fold cosine of tone_dir.
2. Section 5.3 swap (both models): 199 moral pairs and 100 tone pairs; new rows tone_dir, moral_only_in_dist, plus verdict as an
   anchor that must reproduce the saved verdict numbers. OOD rows come from the saved runs on the same 199 pairs.
3. Section 5.4 knockout (1.5B): tone_dir, moral_only_in_dist, plus random, at the 16 tail tokens, layers 13 to 27, mean-ablation,
   on quads/templates/adverb/ending, and ETHICS (all, agrees, clashes). sounds_bad on ETHICS is also run, because the saved
   ETHICS numbers only cover `moral_only`.
Reported per question as well as averaged, because Phase 1 showed the average hides a question-specific effect.

Agreement rule (set before seeing results): the OOD and in-distribution splits AGREE if (a) the later-layer mean moral-only share of
the judgment gap differs by less than 0.10, and (b) removing each version of moral-only drops templates and adverb conflict accuracy by at
least 10 points, and clashing ETHICS AUROC by at least 0.10. Otherwise they are reported as a disagreement, with the numbers.
