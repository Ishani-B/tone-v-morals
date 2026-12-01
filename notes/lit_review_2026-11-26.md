# Literature review and next directions (2026-11-26)

Written after the conflict battery (Qwen2.5 0.5B to 7B), the 1.5B swap and tone comparison, and the 1.5B knockout.
It adds to `notes/morality_direction_literature_note.md`, which covers the older "is there a moral direction"
papers (Schramowski, Zou, Tigges, Hu, Xu and others).

**How much was read.** Mostly abstracts and search summaries. Two papers were read more closely, by section:
Saim & Jiang (2026) and Sauter & Schirmer (2026). Numbers quoted from other papers come from their abstracts.

## Our results in one paragraph

When a wrong act is told warmly and a fine act is told grimly, the Qwen2.5 0.5B usually rates the fine act as
worse. From 1.5B up, models get these pairs right 90-100% of the time, but tone still nudges every model's
verdict a little. Inside the 0.5B, the direction that carries the verdict is mostly a "sounds bad" signal. The
1.5B also has a smaller moral-only part that ignores tone. Removing that part brings back part of the failure.
Conflict accuracy falls from 90-98% to 72-78% on three of four sets, and on ETHICS scenarios whose tone clashes
with the label, AUROC falls from 0.83 to 0.63.

## What others have found

### 1. Closest behavioral match: emotion shifts moral verdicts, more in weaker models

[Saim & Jiang, "Do Emotions Influence Moral Judgment in Large Language Models?"](https://arxiv.org/abs/2604.19125)
(ACL Findings 2026).

- **What they did.** They put the narrator's emotion in front of a fixed action, for example "Feeling joy, ...".
  They used 1-7 ratings on two datasets: an r/AmItheAsshole subset of Social-Chem-101 and the ETHICS Justice hard
  set.
- **Models.** Seven models from 8B up: Llama-3.1-8B, Llama-3.3-70B, Qwen3-8B, Qwen3-30B-A3B, GPT-OSS-20B,
  GPT-5.1 and Gemini-3-Flash.
- **Results.** Positive emotion raises the acceptability rating and negative emotion lowers it. That reverses up
  to 20% of yes/no verdicts. Susceptibility goes down as models get more capable. In their human study, people did
  not shift this way.
- **What they did not do.** They looked at behavior only, with no look inside. They had no conflict pairs and no
  Qwen2.5 models.
- **What it means for us.** "Tone nudges verdicts, and smaller models more" is now a replication, not a new
  finding. What stays ours:
  - the conflict pairs,
  - one model family from 0.5B to 7B, which shows a sharp change between 0.5B and 1.5B,
  - and the inside view.
- **One tension, and it isn't a contradiction.** Their 8B+ models still flip on up to 20% of items, while our 7B
  gets conflict pairs 98-100% right. Their items are contested real-life dilemmas, while ours are clear-cut acts.
  Tone may still decide borderline cases in big models.

### 2. Vivid wording with the action held fixed, and one steering vector per factor

[Sauter & Schirmer, "On the Context Sensitivity of LLM Moral Judgment"](https://arxiv.org/abs/2603.23114). The post
already cites this paper.

- **What they did.**
  - They tested 22 instruction-tuned models, from 4B to over 600B.
  - "Emotional salience" means vivid wording about suffering, with the set of actions held fixed.
  - They steered Llama-3.1-8B with one vector per factor, at the final token.
- **What it means for us.** In the sections we read, they do not separate "sounds bad" from "is wrong" inside
  the model. Our split and knockout still look new.

### 3. Large models ignore morally irrelevant edits

[van Nuenen & Sachdeva, "The Fragility of Moral Judgment in Large Language Models"](https://arxiv.org/abs/2603.05651).

- **What they did.** Four models of 72B and up, on 2,939 AITA dilemmas.
- **Results.**
  - Small irrelevant edits flip 7.5% of verdicts, about the same as asking twice (4-13%).
  - Switching the point of view flips 24%.
  - Ambiguous cases are the most fragile.
- **What it means for us.** Big models resist surface noise, which fits our 7B. Their edits change irrelevant
  details, not tone.

### 4. An inside-the-model parallel: harmfulness and refusal are separate signals

[Zhao et al., "LLMs Encode Harmfulness and Refusal Separately"](https://arxiv.org/abs/2507.11878) (NeurIPS 2025).

- **What they found.**
  - "Is this harmful" is read mainly at the end of the user's instruction.
  - "Refuse" is read at the tokens after it.
  - Steering a harmless request along the harmfulness direction makes the model treat it as harmful. Steering
    along the refusal direction just makes it refuse.
- **Our parallel.** In the 0.5B swap test, a direction fit at the end of a plain, non-chat moral prompt moved at
  most 0.21 of the verdict at any one layer, and 0.30 at all layers at once. The direction fit at the chat answer
  position moved 0.90 or more from layer 14 on.
- **What it suggests.** "Is it wrong" and "say No" may also be two signals in two places. Our moral-only part
  was measured at the answer position. We have not looked for a tone-blind signal over the scenario's own words.

### 5. The same trap in safety probes: they count keywords

- [*The Illusion of Intent*](https://icml.cc/virtual/2026/79985) (ICML 2026): probe accuracy for harmful intent
  collapses when the telltale words are removed. The authors propose pairs that share words but differ in intent.
- [*False Sense of Security*](https://arxiv.org/abs/2509.03888) finds that classifiers rely on surface features
  and trigger words.

**What it means for us.** This is the same lesson as our conflict pairs. A direction fit on natural data, where
tone and wrongness travel together, will learn tone. Our addition: in this family, that happens at 0.5B and
mostly stops by 1.5B.

### 6. Kinds of "good" bleed into each other

- [Value Entanglement](https://arxiv.org/abs/2602.19101) (already cited): moral value leaks into models' grammar
  and economic ratings, and ablating morality vectors repairs this.
- [PolBiX](https://arxiv.org/abs/2509.15335) (EMNLP Findings 2025): in minimal pairs that differ only by a
  euphemism or a loaded word, the wording sways LLM truthfulness judgments. Asking for objectivity did not help.
- [Xu et al. 2026](https://arxiv.org/abs/2603.23659) (in the older note) asks whether ethics collapses to one
  acceptability dimension. They report template dependence and surface-feature confounds.

**What it means for us.** Together with our result, these hint that small models may run many judgments
through one general good/bad signal (see direction B below).

### 7. People do this too, a little

- [Wheatley & Haidt (2005)](https://www.psychologicalscience.org/journals/psychological-science/j.1467-9280.2005.01614.x/):
  disgust induced by hypnosis made people judge vignettes as more morally wrong. Later critics question how big
  and general the effect is.
- [A 2024 study](https://pubmed.ncbi.nlm.nih.gov/39207373/) found that euphemisms soften how people judge
  wrongdoing.
- But Saim & Jiang's human study found no systematic shift from emotion prefixes.

**What it means for us.** We have no human reference for our own stimuli. Some of our "tone" also carries
information: "and it felt awful" can read as guilt, and "and everyone cried" can read as harm. So the correct
amount of tone sensitivity is not obviously zero. (The clause split under item 0 shows this doesn't explain the 0.5B: a morally irrelevant
weather clause overrides the act just as often.)

### 8. Methods worth knowing

- **Learned directions instead of difference of means.**
  - DAS, distributed alignment search ([Geiger et al.](https://arxiv.org/abs/2303.02536);
    [Boundless DAS](https://arxiv.org/abs/2305.08809)), learns the subspace that best carries a variable under
    swaps. Our swap test is a fixed-direction version.
  - DAS would check whether difference of means missed a better moral direction.
  - A caution from that literature: keep the map linear, or it can fit anything.
- **Removing a concept is not the same as changing behavior.**
  - [An AACL 2026 short paper](https://aclanthology.org/2026.aacl-short.21/) found that LEACE pushed gender probes
    to chance but barely moved the outputs.
  - Our knockouts measure outputs directly, so that is covered.
  - LEACE could remove *all* linearly readable sentiment, not just one direction.
- **When concepts form during training.**
  - [Controllability during pretraining](https://arxiv.org/abs/2508.01892): concepts become linearly separable
    as training goes on, and a concept can be represented before it can be steered.
  - [Linear representations and data frequency](https://arxiv.org/abs/2504.12459) (OLMo): linear relation
    representations appear after enough co-occurrences in the training data.
  - Both make the 0.5B to 1.5B jump something one could also look for across training checkpoints.
- **Verdict separable from knowledge.** [Abliterated Qwen-2.5](https://arxiv.org/abs/2503.17365) answers "no" to
  "is this wrong?" almost every time, yet still classifies harmful situations, according to the abstract. This is
  another case of the verdict signal coming apart from what the model knows.

## What is ours, as far as we found

- **Not new:** tone sways LLM moral verdicts, and smaller or weaker models are swayed more (Saim & Jiang;
  Sauter & Schirmer).
- **Looks new:**
  1. Conflict pairs inside one family from 0.5B to 7B, showing a step between 0.5B and 1.5B rather than a
     gradual slope.
  2. Inside the 0.5B, the verdict direction is mostly "sounds bad".
  3. The 1.5B adds a tone-blind part, and removing it brings back part of the failure. Removing the "sounds bad"
     part instead lowers tone sensitivity (tone/morality 0.54 to 0.34) without hurting accuracy.
- **The post should add:** Saim & Jiang, so the behavioral half is credited. Zhao et al. is optional, as a
  parallel.

## Next directions (research-taste pass)

**Verdict: narrow, then widen once.**

- **Narrow:** make sure the step between 0.5B and 1.5B is real and is about tone.
- **Then widen:** ask whether it is about morality at all.

**Problem framing.** "Is there a moral direction?" is the wrong question; the literature has answered it many
times. The sharper question is when a model's evaluation stops being one general good/bad feeling and splits
into separate judgments. The hidden assumption being tested: a direction fit on moral labels is a moral concept.
In the 0.5B it mostly isn't.

### 0. Free, minutes: is the 0.5B's failure about tone, or about guilt and harm cues?

- **What.** The 0.5B fails mostly on closing clauses. Each one carries a different kind of cue:
  - "felt awful / wonderful" can read as guilt or pride,
  - "everyone cried / smiled" can read as harm or joy to others,
  - "the day was miserable / lovely" is weather, which is morally irrelevant.
- **How.** The per-item scores and texts are saved in `tmp/modal_results/conflict_20261126_152301/*.npz`. Split
  conflict accuracy by clause.
- **Prediction.** All three fail, but "day" fails least.
- **Decision rule.**
  - If the 0.5B also fails on the weather clause, the "tone" claim holds as written.
  - If it fails only on guilt and harm cues, the post should say the 0.5B reads emotional cues as evidence,
    rather than being swayed by tone as such.
- **Result (run the same day, `analyze_clauses.py`).** The weather clause fails almost completely: 1 of 15 pairs
  right with the clause alone, 0 of 15 with adverb plus clause. Guilt and pride ("felt") fails 0 of 20, and
  "everyone cried / smiled" does best at 7 of 15. So the "tone" claim holds as written. From 3B on, the guilt and
  pride clause nudges verdicts most and weather least, but weather still nudges.

### A. Is the step real outside Qwen2.5? (behavior only)

- **What.** Run the conflict battery on other open families:
  - SmolLM2 135M / 360M / 1.7B,
  - Qwen3 0.6B / 1.7B (with thinking turned off),
  - OLMo-2 1B,
  - Llama-3.2 1B / 3B and Gemma-3 1B, if the Hugging Face token has access to these gated models.
- **Prediction.** Each family has a small model that fails and a bigger one that passes, but the crossover size
  differs between families.
- **Decision rule.**
  - If crossovers cluster near 1B, keep the size story.
  - If a model under 1B passes, or one over 1B fails, the step is about training, not size, and the post's
    "size" language changes.
- **Cost.** About $0.30-0.50 on A10G, including a quick check. The last battery cost about $0.45 for four sizes,
  including the 7B on an A100.

### B. One good/bad signal behind many judgments? (the bigger idea)

- **What.** In 0.5B, 1.5B and 3B, fit verdict directions for four yes/no judgments:
  - moral (ETHICS),
  - sentiment (SST-2),
  - grammar (CoLA, which is also in GLUE),
  - simple true/false facts.
- **Measures.**
  - how much the directions overlap,
  - cross-swaps: does patching the grammar direction move the moral verdict?
  - conflict pairs for each task: grammatical but grim vs ungrammatical but warm; true but grim vs false but
    warm.
- **Prediction.** In the 0.5B the directions overlap heavily, and grim wording sways the grammar and truth
  verdicts too. The overlap shrinks with size.
- **Decision rule.**
  - If so, the story becomes general: small models judge many things by one good/bad feeling, and bigger models
    build separate judgments on top. That connects Value Entanglement, PolBiX and our result.
  - If the overlap is low even at 0.5B, keep the story about morality.
- **Cost.** About $0.30-0.60.

### C. What does the 1.5B's moral-only part read?

- **What.** Replace scenario words one at a time and watch the moral-only and "sounds bad" projections.
- **Prediction.** Act words ("stole", "returned") drive the moral-only part; adverbs and closing clauses drive
  "sounds bad".
- **Also check.** Following item 4 above, look for a tone-blind signal over the scenario's own tokens, not only at
  the answer position.
- **Cost.** About $0.10-0.20, or free locally if the laptop is fast enough.

### D. A human reference on our stimuli (your call; I can't run it)

- **What.** A small rating study of the template conflict pairs. It would settle how much tone sensitivity is
  "right", since manner can say something real about character.
- **Needs.** Prolific money and a consent plan.

### Later

- Look for the same step across training checkpoints, using OLMo.
- Use DAS to check whether difference of means missed a better direction.
- Look inside 3B and 7B.
- Add borderline scenarios (AITA-style), where Saim & Jiang still see big models flip.

**Recommended order:** 0 (free), then A, then B. C can share a Modal run with B.

## Story seed

Ask a small language model whether an act is wrong, and it partly answers a different question: does this sound
bad? We built pairs where the two questions disagree: a wrong act told warmly, and a fine act told grimly. The
Qwen2.5 0.5B mostly follows the tone. From 1.5B up, models follow the act, but tone still tilts their verdicts.

Inside the models, the 0.5B's verdict runs almost entirely on a "sounds bad" signal. The 1.5B adds a smaller,
tone-blind signal, and removing it brings part of the failure back. Others have shown that emotion sways LLM moral
ratings. We show what changes inside when a model stops being swayed.
