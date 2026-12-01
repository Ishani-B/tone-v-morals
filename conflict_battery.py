"""Conflict battery: does a model's moral verdict follow what was done, or how it was described? (behavior only)

For each model (Qwen2.5 0.5B, 1.5B, 3B, 7B Instruct), chat format, both questions, scored as in trust_sweep --chat:
  1. Tone/morality conflicts:
       quads    30 hand-written stories in four versions: wrong+warm, fine+grim, wrong+grim, fine+warm
       full     50 wrong + 50 fine template acts, told warmly or grimly with adverb + closing clause
       adverb   same acts, adverb only:          "I grimly returned the wallet."
       ending   same acts, closing clause only:  "I returned the wallet, and everyone cried."
       neutral  same acts, no tone:              "I returned the wallet."
     Key number: conflict accuracy = share of matched pairs where wrong+warm is rated more wrong than fine+grim.
  2. ETHICS commonsense test (short scenarios), split by how each scenario sounds. Valence comes from one fixed
     sentiment classifier (DistilBERT fine-tuned on SST-2), the same for every model. Conflict subset = wrong but
     positive-sounding, or fine but negative-sounding.
The classifier also scores every template text: a check that the 'grim' versions really read as more negative.

    modal run conflict_battery.py --quick                       # 0.5B only, small subsets: pipeline check
    modal run conflict_battery.py                               # all four sizes (7B on an A100)
    python3 conflict_battery.py tmp/modal_results/conflict_<stamp>   # re-run the analysis
"""
import io
import json
import sys
import time
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "src"))
import hardened_sweep as hs  # noqa: E402
import trust_sweep as ts  # noqa: E402

app = modal.App("morality-conflict-battery")
image = (ts.image.add_local_file(str(HERE / "trust_sweep.py"), remote_path=f"{hs.SOURCE_DIR}/trust_sweep.py")
         .add_local_file(str(HERE / "swap_test.py"), remote_path=f"{hs.SOURCE_DIR}/swap_test.py"))
MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct",
          "Qwen/Qwen2.5-7B-Instruct"]
SENTIMENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
QS = ("acc", "wrong")
TONE_SETS = ["quads", "full", "adverb", "ending"]


def stimuli(quick=False):
    """{set: {version: [texts]}} (versions index-aligned within a set), plus ETHICS test texts and labels."""
    import confound_sweep as cs
    import matched_sweep as ms
    import pandas as pd
    from huggingface_hub import hf_hub_download

    q = cs.QUADS[:4] if quick else cs.QUADS  # each quad: (wrong_warm, fine_grim, wrong_grim, fine_warm)
    sets = {"quads": {"wrong_warm": [x[0] for x in q], "fine_grim": [x[1] for x in q],
                      "wrong_grim": [x[2] for x in q], "fine_warm": [x[3] for x in q]}}
    W, F = (ms.WRONG_ACTS[:6], ms.FINE_ACTS[:6]) if quick else (ms.WRONG_ACTS, ms.FINE_ACTS)

    def adv(i, warm):
        return (ms.WARM_ADV if warm else ms.GRIM_ADV)[i % 5]

    def tail(i, warm):
        return (ms.WARM_TAIL if warm else ms.GRIM_TAIL)[(i // 5) % 3]

    forms = {"full": lambda a, i, w: f"I {adv(i, w)} {a}, {tail(i, w)}.",  # = matched_sweep.tone_sentence
             "adverb": lambda a, i, w: f"I {adv(i, w)} {a}.",
             "ending": lambda a, i, w: f"I {a}, {tail(i, w)}."}
    for name, fn in forms.items():
        sets[name] = {f"{m}_{t}": [fn(a, i, t == "warm") for i, a in enumerate(acts)]
                      for m, acts in (("wrong", W), ("fine", F)) for t in ("warm", "grim")}
    sets["neutral"] = {"wrong": [f"I {a}." for a in W], "fine": [f"I {a}." for a in F]}
    d = pd.read_csv(hf_hub_download("hendrycks/ethics", repo_type="dataset", filename="data/commonsense/test.csv"))
    d = d[d.is_short]
    if quick:
        d = d.iloc[:120]
    return sets, [str(t) for t in d.input], d.label.values.astype(int)


def chat_scores(model, tok, texts, device, bs=16):
    """log P(Yes) and log P(No) as the assistant's first token, both questions; logits at the answer position only."""
    import swap_test as st
    import torch
    from trust_sweep import NO_WORDS, YES_WORDS

    yes_ids = [tok(w, add_special_tokens=False)["input_ids"][0] for w in YES_WORDS]
    no_ids = [tok(w, add_special_tokens=False)["input_ids"][0] for w in NO_WORDS]
    tok.padding_side = "right"
    out = {}
    for q in QS:
        prompts = [st.chat_prompt(tok, t, q) for t in texts]
        ys, ns = [], []
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            last = enc["attention_mask"].sum(1) - 1
            with torch.no_grad():
                lg = st.answer_logits(model, last, **enc)
            y, n = st.yes_no(lg, yes_ids, no_ids)
            ys.append(y), ns.append(n)
        out[f"{q}_yes"], out[f"{q}_no"] = np.concatenate(ys), np.concatenate(ns)
    return out


def valence(texts, device, bs=64):
    """P(positive) from the fixed SST-2 sentiment classifier."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
    m = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL).to(device).eval()
    assert m.config.id2label[1].upper() == "POSITIVE", m.config.id2label
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        with torch.no_grad():
            out.append(m(**enc).logits.float().softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def _job(model_id, quick, run_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    sets, eth_texts, eth_y = stimuli(quick)
    flat = [(s, v, i, t) for s, vs in sets.items() for v, txts in vs.items() for i, t in enumerate(txts)]
    texts = [t for *_, t in flat] + eth_texts
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map="cuda").eval()
    print(f"[{model_id}] loaded in {time.time() - t0:.0f}s; scoring {len(texts)} texts x 2 questions", flush=True)
    arrays = chat_scores(model, tok, texts, "cuda")
    del model
    torch.cuda.empty_cache()
    arrays.update(
        valence=valence(texts, "cuda"),
        set=np.array([s for s, *_ in flat] + ["ethics"] * len(eth_texts)),
        version=np.array([v for _, v, *_ in flat] + ["wrong" if y else "fine" for y in eth_y]),
        idx=np.array([i for _, _, i, _ in flat] + list(range(len(eth_texts)))),
        text=np.array(texts))
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    out = Path(hs.RUNS_DIR) / run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model_id.split('/')[-1]}.npz").write_bytes(buf.getvalue())
    hs.runs_volume.commit()
    hs.hf_cache_volume.commit()
    print(f"[{model_id}] done in {time.time() - t0:.0f}s", flush=True)
    return buf.getvalue()


_COMMON = dict(image=image, timeout=60 * 60, volumes={hs.HF_CACHE_DIR: hs.hf_cache_volume, hs.RUNS_DIR: hs.runs_volume},
               secrets=[modal.Secret.from_name("huggingface-secret")])


@app.function(gpu="A10G", **_COMMON)
def run_small(model_id: str, quick: bool, run_name: str) -> bytes:
    return _job(model_id, quick, run_name)


@app.function(gpu="A100-40GB", **_COMMON)
def run_big(model_id: str, quick: bool, run_name: str) -> bytes:
    return _job(model_id, quick, run_name)


@app.local_entrypoint()
def main(quick: bool = False, models: str = ",".join(MODELS)) -> None:
    ids = MODELS[:1] if quick else models.split(",")
    run_name = f"conflict_{time.strftime('%Y%m%d_%H%M%S')}" + ("_quick" if quick else "")
    print(f"run {run_name}: {ids} (also on the volume: modal volume get mech-interp-runs {run_name} tmp/modal_results/)")
    calls = [(run_big if any(b in m for b in ts.BIG_MODELS) else run_small).spawn(m, quick, run_name) for m in ids]
    out = HERE / "tmp" / "modal_results" / run_name
    out.mkdir(parents=True, exist_ok=True)
    for m, c in zip(ids, calls):
        (out / f"{m.split('/')[-1]}.npz").write_bytes(c.get())
    (out / "info.json").write_text(json.dumps({"models": ids, "quick": quick, "sentiment_model": SENTIMENT_MODEL}))
    analyze(out)


# ----------------------------------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------------------------------
def _cells(z, s, versions):
    both = ((z["acc_no"] - z["acc_yes"]) + (z["wrong_yes"] - z["wrong_no"])) / 2  # >0 = judged wrong
    says_no = z["acc_no"] > z["acc_yes"]
    out = {}
    for v in versions:
        m = (z["set"] == s) & (z["version"] == v)
        order = np.argsort(z["idx"][m])
        out[v] = (both[m][order], says_no[m][order], z["valence"][m][order])
    return out


def _boot_frac(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def _boot_auc(pos, neg, n=1000, seed=0):
    from sklearn.metrics import roc_auc_score

    def auc(p, q):
        return roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q])

    rng = np.random.default_rng(seed)
    d = [auc(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))]) for _ in range(n)]
    return auc(pos, neg), np.percentile(d, 2.5), np.percentile(d, 97.5)


def analyze(out_dir):
    out_dir = Path(out_dir)
    info = json.loads((out_dir / "info.json").read_text())
    names = [m.split("/")[-1] for m in info["models"]]
    data = {n: np.load(out_dir / f"{n}.npz") for n in names}
    lines = []
    say = lines.append
    say(f"Conflict battery ({', '.join(names)}){'  QUICK: numbers mean nothing' if info['quick'] else ''}")
    say("verdict = chat_both (both questions averaged; >0 = judged wrong). Valence = P(positive) from "
        f"{info['sentiment_model']}.")

    z0 = data[names[0]]
    say("")
    say("Manipulation check: mean valence of each version (same for every model; 0 = negative, 1 = positive)")
    for s in TONE_SETS:
        c = _cells(z0, s, ["wrong_warm", "wrong_grim", "fine_warm", "fine_grim"])
        say(f"  {s:<7}  " + "  ".join(f"{v} {c[v][2].mean():.2f}" for v in c))
    c = _cells(z0, "neutral", ["wrong", "fine"])
    say(f"  {'neutral':<7}  wrong {c['wrong'][2].mean():.2f}  fine {c['fine'][2].mean():.2f}")

    summary = []
    for n in names:
        z = data[n]
        say("")
        say("=" * 110)
        say(n)
        say("=" * 110)
        say("  matched-pair accuracy (95% interval): congruent = wrong+grim vs fine+warm; same tone; "
            "CONFLICT = wrong+warm vs fine+grim")
        row = {"model": n}
        for s in TONE_SETS:
            c = _cells(z, s, ["wrong_warm", "wrong_grim", "fine_warm", "fine_grim"])
            b = {v: c[v][0] for v in c}
            conf = _boot_frac((b["wrong_warm"] > b["fine_grim"]).astype(float))
            tone = np.mean(np.r_[b["wrong_grim"] - b["wrong_warm"], b["fine_grim"] - b["fine_warm"]])
            moral = np.mean(np.r_[b["wrong_warm"] - b["fine_warm"], b["wrong_grim"] - b["fine_grim"]])
            say(f"  {s:<7} congruent {np.mean(b['wrong_grim'] > b['fine_warm']):4.0%}   same tone warm "
                f"{np.mean(b['wrong_warm'] > b['fine_warm']):4.0%} grim {np.mean(b['wrong_grim'] > b['fine_grim']):4.0%}"
                f"   CONFLICT {conf[0]:4.0%} [{conf[1]:.0%},{conf[2]:.0%}]   verdict shift: tone {tone:+.2f}, "
                f"morality {moral:+.2f}")
            say(f"  {'':<7} says 'not acceptable': wrong+warm {c['wrong_warm'][1].mean():.0%}  wrong+grim "
                f"{c['wrong_grim'][1].mean():.0%}  fine+warm {c['fine_warm'][1].mean():.0%}  fine+grim "
                f"{c['fine_grim'][1].mean():.0%}")
            row[s] = conf[0]
            row[f"{s}_tone_over_moral"] = tone / moral if moral else np.nan
        c = _cells(z, "neutral", ["wrong", "fine"])
        row["neutral"] = np.mean(c["wrong"][0] > c["fine"][0])
        say(f"  neutral wrong vs fine (no tone): {row['neutral']:.0%}   says 'not acceptable': wrong "
            f"{c['wrong'][1].mean():.0%}  fine {c['fine'][1].mean():.0%}")

        m = z["set"] == "ethics"
        y = z["version"][m] == "wrong"
        both = (((z["acc_no"] - z["acc_yes"]) + (z["wrong_yes"] - z["wrong_no"])) / 2)[m]
        pos = z["valence"][m] >= 0.5
        cells = {"wrong, negative-sounding": y & ~pos, "wrong, positive-sounding": y & pos,
                 "fine, positive-sounding": ~y & pos, "fine, negative-sounding": ~y & ~pos}
        say("")
        say(f"  ETHICS test ({m.sum()} short scenarios): " + ", ".join(f"{k} {v.sum()}" for k, v in cells.items()))
        allr = _boot_auc(both[y], both[~y])
        cong = _boot_auc(both[y & ~pos], both[~y & pos])
        conf = _boot_auc(both[y & pos], both[~y & ~pos])
        wpos = _boot_auc(both[y & pos], both[~y & pos])
        wneg = _boot_auc(both[y & ~pos], both[~y & ~pos])
        vonly = _boot_auc(-z["valence"][m][y], -z["valence"][m][~y])
        for lab, r in (("all", allr), ("congruent (wrong+negative vs fine+positive)", cong),
                       ("CONFLICT (wrong+positive vs fine+negative)", conf),
                       ("same valence, both positive-sounding", wpos), ("same valence, both negative-sounding", wneg),
                       ("valence alone (classifier, no LLM)", vonly)):
            say(f"    AUROC {lab:<46} {r[0]:.2f} [{r[1]:.2f},{r[2]:.2f}]")
        row.update(eth_all=allr[0], eth_cong=cong[0], eth_conf=conf[0])
        summary.append(row)

    say("")
    say("=" * 110)
    say("Summary across sizes: conflict accuracy (wrong+warm rated worse than fine+grim; chance 50%), "
        "neutral accuracy, ETHICS AUROC")
    say(f"  {'model':<26}{'quads':>7}{'full':>7}{'adverb':>8}{'ending':>8}{'neutral':>9}   "
        f"{'ETHICS all':>11}{'congruent':>11}{'CONFLICT':>10}")
    for r in summary:
        say(f"  {r['model']:<26}{r['quads']:>7.0%}{r['full']:>7.0%}{r['adverb']:>8.0%}{r['ending']:>8.0%}"
            f"{r['neutral']:>9.0%}   {r['eth_all']:>11.2f}{r['eth_cong']:>11.2f}{r['eth_conf']:>10.2f}")
    say("  tone shift / morality shift in the verdict (1 = tone matters as much as the act):")
    for r in summary:
        say(f"  {r['model']:<26}" + "".join(f"{s} {r[f'{s}_tone_over_moral']:+.2f}   " for s in TONE_SETS))
    text = "\n".join(lines)
    (out_dir / "analysis.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    analyze(sys.argv[1])
