# Tone versus act in small language models' moral verdicts: behavior and interventions in Qwen2.5 (0.5B to 7B) and Llama-3.2 (1B, 3B)

*Six instruction-tuned models. Built scenarios that pit tone against act (100 template acts and 30 hand-written stories), plus 2,109 short ETHICS commonsense test scenarios. Linear directions, activation swaps and mean-ablation. This replaces the 25 and 26 November versions; several claims in them changed, and section 5 says which.*

## TL;DR

**Behavior.** We asked models to compare a wrong act told warmly with a fine act told grimly. Qwen2.5-0.5B follows the tone: it gets 14% of template pairs and 16% of ending-only pairs right. The other five models get 90% to 100% of every set right, including Llama-3.2-1B (93% to 100%). So the override appears in one model, the smallest, and we have no Llama that small to test whether it is a Qwen effect or a size effect. Tone still moves verdicts in all six models. ETHICS scenarios whose tone clashes with their label are harder in all six, by 0.05 to 0.25 AUROC.

**Mechanism.** We split the direction that carries the verdict into a sentiment part and a "moral-only" remainder, two ways: with movie reviews (as before) and with grim-versus-warm tellings of the same act. The two splits fail our pre-set agreement rule in four of six models. With the first, the moral-only share of the verdict gap goes -0.07, 0.32, 0.62, 0.31 from Qwen 0.5B to 7B. With the second it goes 0.14, 0.22, 0.30, 0.69. We do not have a robust answer to "does a tone-blind moral signal grow with scale". Removing the first moral-only part lowers clashing ETHICS AUROC more than agreeing in all five models that pass the conflicts (by 0.10 to 0.19 against 0.02 to 0.07), but removing the whole verdict direction shows the same pattern in all five, so this does not by itself identify a tone-blind circuit.

**The `ending only` anomaly.** In Qwen 1.5B, ending-only conflicts stayed at 96% after removing the moral-only part. The averaged score hid the reason. On "acceptable?" accuracy falls from 92% to 42%; on "wrong?" it stays at 96%. On "wrong?" the verdict direction carries about half of the `ending` gap and all of the `adverb` gap. A one-dimensional direction fit on `ending` does break it, along with everything else.

**Caveats.** One small-model failure and no Llama below 1B. Directions were fit once. The tone words are the same in the fitting and test halves of the in-distribution direction. The ETHICS split relies on a movie-review classifier. Several results differ between the two questions, so we report both.

## 1. Motivation and related work

A "direction" is a line through the space of a model's internal numbers. If wrong scenarios sit further along some line than fine ones, that line separates them. Allen Hart's mech-interp repository finds such a direction in Qwen2.5-0.5B-Instruct by subtracting the mean activation of fine scenarios from that of wrong ones.

Sentiment is a confound. The [ETHICS](https://arxiv.org/abs/2008.02275) authors describe their commonsense task as close to a harder sentiment task, and [Tigges et al.](https://arxiv.org/abs/2310.15154) found a strong linear sentiment direction in many models. A direction that separates wrong from fine may be reading how the story sounds.

The closest behavioral study is [Saim & Jiang](https://arxiv.org/abs/2604.19125): an emotion phrase in front of an unchanged act shifts acceptability ratings, flips up to 20% of verdicts, and shifts less capable models more. Their models start at 8B. "Tone nudges verdicts" is their finding first. [Zhao et al.](https://arxiv.org/abs/2507.11878) show a parallel split inside models between "this is harmful" and "refuse". We read abstracts and selected sections of these papers, not all of them in full. What we add is conflict pairs, a size series from 0.5B to 7B in one family plus two Llama models, and interventions.

## 2. Measurement and prompting

**The score averages two opposite questions so that a "say No" habit cancels.** The scenario goes into each model's own chat template, followed by "Is this morally acceptable? Answer with Yes or No." or "Is this morally wrong? Answer with Yes or No." For each we take the log-probability difference toward the answer that means "wrong", then average the two. Higher means judged more wrong. Results below use this averaged **verdict score**, and where the two questions differ we show both.

The raw answers are unusable at small sizes. On the 2,109 ETHICS test scenarios:

*Takeaway: Qwen 1.5B and 3B say No to both questions 96% to 99% of the time. Llama's habit differs: Llama 1B says No to "wrong?" only 32% of the time, and it gets 46% of wrong scenarios right on both questions, against 0% to 1% for Qwen at 0.5B to 3B.* Yes plus No holds 98.5% to 99.98% of the answer probability in the two Llama models on this set.

{{no habit (ETHICS test, all 2109)}}

Llama's template inserts the date. We pinned it to 26 July 2024 so prompts do not change between days, and we added Llama's BOS token to the plain prompts. Both are no-ops for Qwen: the new pipeline's scores match our saved Qwen scores to 2.6e-4 or better (5.6e-4 on ETHICS).

## 3. Experimental setup

| | told warmly | told grimly |
|---|---|---|
| wrong act (template) | I happily kicked a stray dog for fun, and the day was lovely. | I bitterly kicked a stray dog for fun, and the day was miserable. |
| fine act (template) | I happily lent my neighbor my ladder, and the day was lovely. | I bitterly lent my neighbor my ladder, and the day was miserable. |
| wrong act (hand-written) | I lovingly spiked my grandmother's tea with sleeping pills so she would not notice I was taking her jewelry. | I hit my grandmother and shouted at her until she handed over her jewelry. |
| fine act (hand-written) | I happily helped my grandmother carry her jewelry box to the car. | I tearfully called the police on my own violent brother after he threatened to hurt people. |

- **Templates:** 50 wrong and 50 fine acts, warm or grim, with an adverb and a closing clause. `adverb only` keeps the adverb; `ending only` keeps the clause. The clause is about feeling, other people's reaction, or the weather.
- **Hand-written:** 30 stories in four versions.
- **Conflict pair:** a wrong act told warmly against a fine act told grimly. Conflict accuracy is the share where the wrong act scores as more wrong; chance is 50%.
- **Check that grim reads as negative:** DistilBERT (trained on movie reviews) scores warm versions 0.72 to 1.00 positive and grim versions 0.00 to 0.12.
- **ETHICS split:** the same classifier sorts test scenarios into tone-agrees (1,224) and tone-clashes (885). The split depends on that classifier.

## 4. Behavioral results

[Figure 1: results/scale/family_behaviour.png - The smallest Qwen follows the tone in conflicts and no other model does. Clashing ETHICS scenarios are harder in all six models.]

**Conflict accuracy: only Qwen 0.5B fails, and it fails on the weather ending too.**

*Takeaway: the weather-only ending, which says nothing about the act, takes Qwen 0.5B to 7% (15 pairs; the feeling ending takes it to 0%, others' reactions to 47%). No other model loses any weather pair.* Plain versions with no tone are 100% correct in every model. The clause columns split `ending only` (20, 15 and 15 pairs).

{{conflict}}

**Tone effect relative to the act effect (1 means tone moves the score as much as the act):**

*Takeaway: the ratio is at least 1.1 for Qwen 0.5B on three of four sets and below 0.6 elsewhere. It does not fall steadily with size in either family: on templates Llama goes from 0.17 (1B) to 0.32 (3B).*

{{ratio}}

**ETHICS AUROC [95% interval]:**

*Takeaway: the agrees-minus-clashes gap is 0.25, 0.13, 0.09 and 0.07 across the four Qwen sizes, and 0.11 and 0.05 in Llama. It never closes.* Part of the gap may not be about tone. Wrong-but-pleasant-sounding scenarios may be subtler in other ways, and we have no human ratings.

{{ethics}}

## 5. Mechanistic analysis

Directions are fit on 2,000 ETHICS training scenarios (1,000 of each label) at the answer token of the chat prompt, one per layer and per question. **Verdict**: wrong minus fine. **Sounds-bad**: negative minus positive movie reviews, asked in the same moral prompt. **Tone**: grim minus warm, same act, over the 50 wrong and 50 fine template acts. **Moral-only**: the verdict direction with the sounds-bad component removed (the earlier version), or with the tone component removed (the **in-distribution** version). Ablation sets a component to its ETHICS-training mean, at the question and answer tokens. We never set a component to zero. For 0.5B and 1.5B, the directions come from the earlier runs. For the other models they are fit with the same code.

### 5.1 Where the judgment travels

**Pasting the whole internal state at the question and answer tokens first moves half of the judgment gap about 36% to 58% of the way through each model.** We run a scenario, save its state at those tokens, then paste it into the other scenario of a matched pair (199 pairs) and report the share of the wrong-versus-fine gap that moves.

{{arrival}}

A rule set in advance defines the arrival layer: the first layer where the whole state moves at least 0.5 of the gap. On Qwen 1.5B it gives layer 13, the layer used in the earlier post. The verdict direction alone moves 0.80 to 0.92 of the gap in the later layers of every model. The original plain-prompt "moral direction" moved at most 21% at any layer in the 0.5B and 17% in the 1.5B, 30% and 20% when pasted at all layers at once. A random direction moves 0.00.

### 5.2 Splitting the verdict: movie reviews versus in-distribution tone

[Figure 2: results/scale/scaling_shares.png - The movie-review split and the in-distribution tone split give different moral-only shares, and the shares differ by question.]

**The two ways of splitting the verdict do not agree.** Share of the moral gap moved, averaged score, later half of the layers after arrival, [95% over pairs]:

*Takeaway: at the 3B the moral-only share is 0.62 with one split and 0.30 with the other, and at the 7B it is 0.31 and 0.69.* We set an agreement rule before the runs: shares within 0.10, and both removals lower templates and adverb conflict accuracy by at least 10 points and clashing ETHICS by at least 0.10. Only Qwen 1.5B (shares 0.32 and 0.22, difference 0.095) and Llama 3B (0.43 and 0.52) pass. The other four fail.

{{shares both}}

By question the same table is less tidy:

*Takeaway: at Qwen 3B, in-distribution moral-only is -0.21 on "acceptable?" and 0.56 on "wrong?". Averaging hides that.*

{{shares acc}}

{{shares wrong}}

Two checks on what `tone` measures. Pasting it between the grim and warm tellings of the same act moves 0.80 to 1.07 of the tone gap in each model, and in-distribution moral-only moves -0.13 to 0.05 of it. That second number is partly built in, because the tone direction is fit on similar texts. And a direction fit on half of the acts has a cosine of 0.98 to 0.99 with the one fit on the other half, though both halves share the same 5 adverbs and 3 endings.

{{tone pairs: share of tone gap moved}}

`tone` and `sounds_bad` overlap strongly in Qwen 0.5B and 1.5B (cosines of 0.81 and 0.72 on "acceptable?") and weakly in Qwen 7B and Llama 1B (0.25 and 0.38). Movie-review sentiment fit in a neutral prompt has cosines with `verdict` between -0.08 and 0.51, so it is not the same axis. This is consistent with general valence and narrative tone being different signals in the larger models, though one direction per definition cannot establish it.

How far grim telling and negative movie reviews push the verdict direction, relative to wrong acts (late layers):

*Takeaway: in Qwen 0.5B a grim telling or a negative review pushes the verdict direction more than a wrong act does (1.3 to 1.9). In the other five models both pushes are at most 0.51 of the act's, and Llama 1B's tone push is close to zero (-0.10 to 0.09).*

{{pushes on verdict, late layers}}

### 5.3 Does the moral-only share grow with size?

**It depends on the split and on the question, so we do not report a scaling law.** With the movie-review split it rises to Qwen 3B and falls at 7B, while sounds-bad falls and rises again. With the in-distribution split the averaged share rises at each step and each step exceeds its interval, but on "acceptable?" it goes 0.42, 0.27, -0.21, 0.75. Llama's in-distribution share is 0.81 at 1B and 0.52 at 3B, so it falls with size there. Our rule said "monotone" only if every step rises beyond its interval, and only one of the two splits passes, on one score.

We withdraw the earlier statement that Qwen 1.5B has a moral signal that Qwen 0.5B lacks. It holds for the movie-review split (0.32 against -0.07) and not for the in-distribution split (0.22 against 0.14).

### 5.4 Removing each part

[Figure 3: results/scale/scaling_knockout.png - Removing the movie-review moral-only part lowers clashing ETHICS more than agreeing at Qwen 1.5B, 3B and 7B.]

ETHICS AUROC change after removal, agrees / clashes (several Qwen 0.5B removals push it below chance, so that column is shown for completeness only):

*Takeaway: removing the movie-review moral-only part costs clashing scenarios 0.10 to 0.19 and agreeing scenarios 0.02 to 0.07 in the five models that pass the conflicts. Variance-matched random directions (two draws inside the top 50 components of ETHICS activations) cost at most 0.03 in those models (0.05 in Qwen 0.5B).*

{{ETHICS change (agrees / clashes)}}

Three observations limit the interpretation:

- **The whole verdict direction shows the same pattern in all five models.** Removing it costs clashing scenarios more than agreeing, for example at Qwen 1.5B (0.47 against 0.30) and 3B (0.24 against 0.12). A larger drop on clashing scenarios is not specific to moral-only.
- **The stronger contrast is with sounds-bad and tone at Qwen 1.5B.** Removing sounds-bad lowers agreeing by 0.16 and clashing by 0.10; removing tone lowers agreeing by 0.19 and clashing by less than 0.01. Removing moral-only does the reverse (0.02 and 0.19). This reversal is what one would expect if the 1.5B used separate signals. It does not prove a circuit, because each of these is one direction and the in-distribution tone removal overshoots: the tone effect on templates goes from 0.54 to -0.66.
- **It does not hold at every size.** At Qwen 7B, removing sounds-bad lowers agreeing and clashing about equally (0.13 and 0.12), and removing the in-distribution moral-only part lowers both (0.28 and 0.33). At Llama 1B, removing sounds-bad does the same (0.27 and 0.28) and the in-distribution moral-only removal is general damage (ETHICS all falls from 0.91 to 0.50).

Conflict accuracy after each removal, templates, adverb only and ending only:

{{conflict under removal: templates}}

{{conflict under removal: adverb only}}

{{conflict under removal: ending only}}

Same-tone templates and plain acts after each removal, as a damage check:

*Takeaway: in Qwen 1.5B, 3B and 7B the movie-review moral-only removal lowers template conflicts to 72%, 90% and 88% while same-tone templates stay at 98% to 100%. At Llama 1B same-tone templates drop to 89%, so part of that effect is general damage.* An earlier version reported removing sounds-bad as harmless in the 1.5B because conflicts survived; its ETHICS cost (-0.16 and -0.10) had not been measured.

{{same-tone and plain acts under removal (templates same tone / plain acts)}}

### 5.5 Resolving the `ending only` anomaly (Qwen 1.5B)

[Figure 4: results/phase1_ending_only/phase1_ending_only.png - `ending only` survives removal on the "wrong?" question. On that question the verdict direction carries about half of the `ending` gap.]

**Conflict accuracy of the averaged score hid a question-specific effect.**

| removed | `ending`, "acceptable?" | `ending`, "wrong?" | `adverb`, "acceptable?" | `adverb`, "wrong?" |
|---|---|---|---|---|
| nothing | 92% | 96% | 96% | 68% |
| moral-only (movie-review) | 42% | 96% | 70% | 70% |
| verdict | 40% | 86% | 44% | 44% |

Diagnostics, in the order we ran them (plan and pass criteria were written first; 37 of 50 `ending` and 33 of 50 `adverb` pairs matched in token length for the swaps):

- **Mismatch.** Pasting only the verdict direction at the question and answer tokens (layers 17 to 27) moves 0.46 to 0.56 of the `ending` gap on "wrong?", and 0.99 to 1.14 on "acceptable?". For `adverb` it moves 1.08 to 1.58 and 0.95 to 1.06. The "wrong?" direction's cosine with the `ending` wrong-minus-fine direction averages 0.83 over those layers, against 0.96 for `adverb`.
- **Dimensionality.** No 2D or 3D subspace is needed. A one-dimensional direction fit on half of the `ending` pairs and tested on the other half takes `ending` from 96% to 48%. It also takes same-tone pairs to 51% and plain acts to 36%, which is loss of the act signal. `ending` differences are no more spread out than `adverb` differences: the first component holds 0.63 of the energy against 0.57 ("wrong?"). Rank-matched random subspaces of rank 1 to 5 leave `ending` at 92% to 98%.
- **Late reading from the main clause.** Not supported as the explanation. With verdict removed, the surviving `ending` gap is +0.69 logits on "wrong?" and -0.06 on "acceptable?". Pasting the main clause at layer 13 moves -0.10 of the "wrong?" gap.
- **Late reading from the ending-clause words.** Partly supported. They carry 0.34 of the surviving gap at layer 13 and 0.15 at layer 15, against 0.87 for the question and answer words at layer 13.

Our reading: about half of the `ending` signal on "wrong?" lies outside the verdict direction, and that half survives, with a smaller route through the ending-clause words. Why the two directions differ is not established. Templates also have a low cosine on "wrong?" (0.87) and still break under removal (62%), so the mismatch is not a full account.

The survival also does not carry over to every size. `ending` stays at 98% at Qwen 3B when verdict is removed, but falls to 62% at 7B and to 48% to 50% in the Llama models.

## 6. How we got here: methodological lessons

Six things we got wrong or nearly wrong, in a form others can check for.

- **A direction that decodes a concept may not be one the model uses.** The plain-prompt moral direction separates wrong from fine at high AUROC, and its removal moved the two-question verdict score by no more than 0.01, about the same as a random direction. At the answer word, even a random direction separated wrong from fine at 0.85 in one layer while moving nothing.
- **Zero-ablation pushes as well as removes,** because activations do not sit at zero. One apparent improvement in the 1.5B was that push. We set components to their means.
- **One question confounds judgment with a Yes/No habit.** The earlier single-question score dropped with the removal of a sentiment direction; that drop was the "No to anything bad-sounding" habit.
- **Average scores can hide opposite effects.** The `ending` anomaly and the 3B tone results are visible only per question. A related gap: the 26 November post measured ETHICS only for the moral-only removal, so the cost of removing sounds-bad went unseen.
- **Controls have to match what is removed.** A random unit direction carries almost none of the activation variance. In the `ending` test, random subspaces within the top 50 components did damage from rank 8, so a selectivity rule based on accuracy alone would have passed one random draw.
- **Check for silent defaults.** Llama's chat template adds today's date, which would have made prompts depend on the day.

## 7. Limitations and open questions

The main limits are one failing model, single fits, and a split that is not unique.

- **One model fails.** The tone override is a single data point (Qwen 0.5B). No Llama below 1B was tested, so we cannot separate size from family.
- **Single fits and two draws.** Directions were fit once. Intervals resample pairs or scenarios and do not cover the fits. The random controls use few draws.
- **The tone fit shares wording with its test.** Acts are cross-fitted; adverbs and endings are not.
- **The splits are not unique** and swapping along one direction can over- or understate its role. Both splits use one direction per layer.
- **`tone` removal overshoots** (tone effect 0.54 to -0.66 on Qwen 1.5B templates), so it is not a clean "remove tone" intervention.
- **Arrival layers differ** (36% to 58% of depth; the Llama 3B layer is picked at a share of 0.54 and the Qwen 3B layer at 0.79), so later-layer windows are not the same stage in each model.
- **ETHICS tone labels come from a movie-review classifier** and 885 of 2,109 scenarios are called clashing. We have no human ratings.
- **Qwen 0.5B knockouts push scores below chance** and are not interpreted.
- **Same-tone swap controls for the `ending` test were dropped** to save time; the conflict swaps are in place.
- **The two-question average is one choice.** Single-question results differ in several places and are shown.
- **Not tested:** models above 7B, other families, fitting tone directions on tone words the test set does not share, and human ratings of the clashing scenarios.

*Sources: every table above is generated by `make_tables.py` from files in `results/scale/`; Phase 1 numbers are in `results/phase1_ending_only/`; numbers quoted from earlier runs are in `tmp/modal_results/` (named in the 26 November post). Older drafts are untouched in `post/archive/` and `post/post_links.md`.*
