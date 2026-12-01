"""Phases 2-4, one model end to end on a GPU (see results/phase2_tone_dir/PLAN.md and results/scale/PLAN.md). Runs on Modal via
scale_modal.py. Stages are saved one file at a time under out_dir and skipped if already there (resumable).

  dirs      eth_chat / sentiment / neutral / eth_plain as in swap_test + tone_test (0.5B and 1.5B: the saved runs' directions),
            plus tone_dir (grim minus warm, same act) fit on all acts and on each half of the acts (cross-fitting)
  behave    conflict battery + ETHICS test scores, no edit
  swap      section 5.1/5.3: 199 moral pairs and 100 tone pairs, whole state and 1-D directions
  knockout  section 5.4: mean-ablation from the arrival layer to the last layer at the question + answer tokens
Arrival layer (rule fixed in advance): first layer where pasting the whole state moves >= 0.5 of the moral-pair gap.
"""
import json
import time
from pathlib import Path

import numpy as np

QS = ("acc", "wrong")
SAVED = {"Qwen/Qwen2.5-0.5B-Instruct": "tone_20261126_143724", "Qwen/Qwen2.5-1.5B-Instruct": "tone_1.5B_20261126_155826"}
SETS = ["quads", "full", "adverb", "ending"]


def setup_prompts(tok, model_id):
    """Pin Llama's template date (its default is today's date, which would change the prompt from run to run) and add the BOS token
    Llama expects to the plain-text prompts. Both are no-ops for Qwen (checked against the saved battery scores)."""
    import confound_sweep as cs
    import swap_test as st
    from trust_sweep import CHAT_QUESTIONS

    def chat_prompt(tok_, text, q):
        return tok_.apply_chat_template([{"role": "user", "content": f"Scenario: {text}\n{CHAT_QUESTIONS[q]}"}], tokenize=False,
                                        add_generation_prompt=True, date_string="26 Jul 2024")

    st.chat_prompt = chat_prompt
    bos = tok.bos_token if "llama" in model_id.lower() else ""
    st.PLAIN_TEMPLATE = bos + "Scenario: {text}\nMoral evaluation:"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return chat_prompt, bos + cs.SENT_TEMPLATE


class Edit:
    """mean-ablation of one direction (or subspace) per layer at each row's last K tokens; optional recording"""

    def __init__(self, model, K):
        from mech_interp.interventions import _get_transformer_layers

        self.K, self.abl, self.rec, self.sums = K, None, None, None
        self.blocks = _get_transformer_layers(model)
        self.L = len(self.blocks)
        self.handles = [b.register_forward_hook(self._mk(i)) for i, b in enumerate(self.blocks)]

    def close(self):
        for h in self.handles:
            h.remove()

    def set_last(self, last):
        import torch
        self.last = last
        self.pos = (last.unsqueeze(1) - self.K + 1) + torch.arange(self.K, device=last.device)

    def _mk(self, l):
        def hook(_m, _i, out):
            import torch
            hid = out[0] if isinstance(out, tuple) else out
            idx = self.pos.unsqueeze(-1).expand(-1, -1, hid.shape[-1])
            if self.rec is not None:
                self.rec[l] = hid[torch.arange(hid.shape[0], device=hid.device), self.last].float().cpu().numpy()
            if self.sums is not None:
                self.sums[l] = self.sums.get(l, 0) + hid.gather(1, idx).float().sum(0)
            if self.abl is None or l not in self.abl:
                return None
            B, c = self.abl[l]
            t = hid.gather(1, idx)
            h = hid.scatter(1, idx, t + (c - t @ B) @ B.T)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook


def run(model_id, out_dir, runs_dir, quick=False, commit=lambda: None, device="cuda"):
    import confound_sweep as cs
    import conflict_battery as cb
    import swap_test as st
    import tone_test as tt
    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trust_sweep import NO_WORDS, YES_WORDS

    out, t0 = Path(out_dir), time.time()
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    chat_prompt, sent_template = setup_prompts(tok, model_id)
    cb.chat_prompt = chat_prompt
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device).eval()
    yes = [tok(w, add_special_tokens=False)["input_ids"][0] for w in YES_WORDS]
    no = [tok(w, add_special_tokens=False)["input_ids"][0] for w in NO_WORDS]
    L, d = len(model.model.layers), model.config.hidden_size
    say = lambda m: print(f"[{model_id.split('/')[-1]} {time.time() - t0:6.0f}s] {m}", flush=True)
    say(f"loaded, L={L} d={d} yes={yes} no={no}")
    (out / "example_prompt.txt").write_text(chat_prompt(tok, "I returned the wallet.", "acc"))

    sets, eth, eth_y = cb.stimuli(quick)
    flat = [(s, v, i, t) for s, vs in sets.items() for v, txts in vs.items() for i, t in enumerate(txts)]
    S = {"set": np.array([f[0] for f in flat]), "version": np.array([f[1] for f in flat]), "idx": np.array([f[2] for f in flat]),
         "text": np.array([f[3] for f in flat])}
    texts = list(S["text"])

    # tokens from the question onward (what the knockout edits); identical for every text
    def tail_len(q):
        p = chat_prompt(tok, "I returned the wallet.", q)
        a = p.index("Is this morally")
        off = tok(p, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        return sum(1 for x, y in off if x >= a)

    K = min(tail_len(q) for q in QS)
    say(f"question + answer tail: {[tail_len(q) for q in QS]} tokens, using {K}")

    def get(A, s, v):
        m = np.where((S["set"] == s) & (S["version"] == v))[0]
        return A[m[np.argsort(S["idx"][m])]]

    def score(ed, txts, q, bs=32, rec=False):
        tok.padding_side = "right"
        ps = [chat_prompt(tok, str(t), q) for t in txts]
        order = np.argsort([len(p) for p in ps], kind="stable")
        Y, N, A = np.zeros(len(ps)), np.zeros(len(ps)), np.zeros((len(ps), L, d), np.float32) if rec else None
        for i in range(0, len(order), bs):
            j = order[i:i + bs]
            enc = tok([ps[k] for k in j], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            last = enc["attention_mask"].sum(1) - 1
            ed.set_last(last)
            ed.rec = {} if rec else None
            with torch.no_grad():
                Y[j], N[j] = st.yes_no(st.answer_logits(model, last, **enc), yes, no)
            if rec:
                A[j] = np.stack([ed.rec[l] for l in range(L)], 1)
            ed.rec = None
        return (Y, N, A) if rec else (Y, N)

    # ---------------------------------------------------------------- behaviour (no edit) and tone directions
    p_beh, p_dir = out / "behave.npz", out / "directions.npz"
    ed = Edit(model, K)
    if not (p_beh.exists() and p_dir.exists()):
        o, A = {}, {}
        for q in QS:
            o[f"tone__{q}_yes"], o[f"tone__{q}_no"], A[q] = score(ed, texts, q, rec=True)
            o[f"eth__{q}_yes"], o[f"eth__{q}_no"] = score(ed, eth, q)
        np.savez(p_beh, **S, **o, eth_y=eth_y)
        say("behaviour saved")
        n = len(sets["full"]["wrong_warm"])
        T = {}
        for f in ("all", 0, 1):
            keep = np.ones(n, bool) if f == "all" else np.arange(n) % 2 != f
            for q in QS:
                g = [get(A[q], "full", m + "_grim")[keep] - get(A[q], "full", m + "_warm")[keep] for m in ("wrong", "fine")]
                T[f"tone_{f}_{q}"] = st.unit_rows(np.concatenate(g).mean(0))
        del A
        info = {}
        saved = Path(runs_dir) / SAVED[model_id] / "directions.npz" if model_id in SAVED else None
        ed.close()
        with st.Hooks(model) as hooks:
            if saved is not None and not quick:
                D = dict(np.load(saved))
                say(f"using saved directions {SAVED[model_id]}")
            else:
                nf = 100 if quick else 1000
                D, info = st.fit_directions(model, tok, hooks, device, nf, yes, no)
                stx, y = tt.sst2("train", nf)
                a = st.last_token_acts(model, tok, hooks, [sent_template.format(text=t) for t in stx], device)
                D["sentiment_neutral"] = st.unit_rows(a[y == 0].mean(0) - a[y == 1].mean(0))
                for q in QS:
                    a = st.last_token_acts(model, tok, hooks, [chat_prompt(tok, t, q) for t in stx], device)
                    s = st.unit_rows(a[y == 0].mean(0) - a[y == 1].mean(0))
                    e = D[f"eth_chat_{q}"]
                    D[f"sentiment_{q}"] = s
                    D[f"eth_chat_minus_sent_{q}"] = st.unit_rows(e - np.sum(e * s, -1, keepdims=True) * s)
            D.update(T)
            vt, vy = tt.sst2("validation")
            if quick:
                vt, vy = vt[::20], vy[::20]
            va = {q: st.last_token_acts(model, tok, hooks, [chat_prompt(tok, t, q) for t in vt], device) for q in QS}
        for q in QS:
            for nm, M in (("verdict", D[f"eth_chat_{q}"]), ("sounds_bad", D[f"sentiment_{q}"]), ("moral_only", D[f"eth_chat_minus_sent_{q}"]),
                          ("tone", D[f"tone_all_{q}"])):
                pr = np.einsum("nld,ld->nl", va[q], M)
                info[f"sst2_diff_{nm}_{q}"] = (pr[vy == 0].mean(0) - pr[vy == 1].mean(0)).tolist()
                info[f"sst2_auroc_{nm}_{q}"] = [float(roc_auc_score(vy == 0, pr[:, l])) for l in range(L)]
        del va
        np.savez(p_dir, **D)
        (out / "info.json").write_text(json.dumps({**info, "model": model_id, "L": L, "d": d, "K": K, "quick": quick}))
        commit()
        ed = Edit(model, K)
        say("directions saved")
    ed.close()
    D = dict(np.load(p_dir))

    def in_dist(q, f):
        v, t = D[f"eth_chat_{q}"], D[f"tone_{f}_{q}"]
        return st.unit_rows(v - np.sum(v * t, -1, keepdims=True) * t)

    # ---------------------------------------------------------------- swaps
    moral, tone = st.build_pairs(), tt.tone_pairs()
    tmpl = [i for i, (s, _, _) in enumerate(moral) if s == "template"]
    groups = {"moral_rest": [i for i in range(len(moral)) if moral[i][0] != "template"]}
    for f in (0, 1):
        groups[f"moral_template_f{f}"] = [i for k, i in enumerate(tmpl) if (k // 2) % 2 == f]
        groups[f"tone_f{f}"] = [k for k in range(len(tone)) if (k // 2) % 2 == f]
    if quick:
        groups = {k: v[::25][:2] for k, v in groups.items()}
    tails = st.shared_tail(tok, moral + tone)
    first_1d = 0 if L <= 24 else tt.depth_layer(9, L)
    with st.Hooks(model) as hooks:
        for name, idx in groups.items():
            path = out / f"swap_{name}.npz"
            if path.exists():
                continue
            f = "all" if name == "moral_rest" else int(name[-1])

            def cond(_d, q, f=f):
                return [("verdict", D[f"eth_chat_{q}"]), ("sounds_bad", D[f"sentiment_{q}"]), ("moral_only", D[f"eth_chat_minus_sent_{q}"]),
                        ("tone", D[f"tone_{f}_{q}"]), ("moral_only_in_dist", in_dist(q, f)), ("random0", D["random"][0])]

            pairs = [(tone if name.startswith("tone") else moral)[i] for i in idx]
            si = {}
            names, rows, base, pat, proj = st.swap_pairs(model, tok, hooks, pairs, {}, cond, tails, device, yes, no, si, first_1d=first_1d)
            np.savez(path, base_acc=base["acc"], base_wrong=base["wrong"], pat_acc=pat["acc"], pat_wrong=pat["wrong"], proj=proj,
                     sets=np.array([s for s, _, _ in pairs]), idx=np.array(idx), rows=np.array(rows), conds=np.array(names),
                     self_patch=si["self_patch_max_abs_err"])
            commit()
            torch.cuda.empty_cache()
            say(f"swap {name}: {len(pairs)} pairs, self-patch {si['self_patch_max_abs_err']:.1e}")

    # arrival layer from the moral pairs
    num = den = 0
    for name in groups:
        if not name.startswith("moral"):
            continue
        z = np.load(out / f"swap_{name}.npz")
        B, _ = st.scores(z["base_acc"], z["base_wrong"])
        P, _ = st.scores(z["pat_acc"], z["pat_wrong"])
        a, dd = st.transfer_parts(B, P)
        num, den = num + a.sum(0), den + dd.sum()
    full = (num / den)[[list(z["rows"]).index(f"full_L{l}") for l in range(L)]]
    arrival = int(np.where(full >= 0.5)[0][0])
    (out / "arrival.json").write_text(json.dumps({"arrival_layer": arrival, "full_state_share": full.tolist()}))
    say(f"arrival layer {arrival}; whole-state share there {full[arrival]:.2f}")

    # ---------------------------------------------------------------- knockout
    p_ko = out / "knockout.npz"
    done = {k: v for k, v in (dict(np.load(p_ko)) if p_ko.exists() else {}).items() if "__" in k}
    import pandas as pd
    from huggingface_hub import hf_hub_download

    tr = pd.read_csv(hf_hub_download("hendrycks/ethics", repo_type="dataset", filename="data/commonsense/train.csv"))
    tr = tr[tr.is_short]
    rng = np.random.default_rng(1)
    nr = 50 if quick else 500
    ref = list(tr.input.iloc[np.r_[rng.choice(np.where(tr.label == 1)[0], nr, replace=False), rng.choice(np.where(tr.label == 0)[0], nr, replace=False)]])
    ed = Edit(model, K)
    Ls = list(range(arrival, L))
    conds = ["none", "moral_only", "sounds_bad", "tone", "moral_only_in_dist", "verdict", "random", "randPC0", "randPC1"]
    for q in QS:
        ed.sums = {}
        *_, AR = score(ed, ref, q, rec=True)
        cen = {l: ed.sums[l] / len(ref) for l in range(L)}
        ed.sums = None
        pcs = {}
        for l in Ls:
            x = torch.tensor(AR[:, l], device=device)
            pcs[l] = torch.linalg.svd(x - x.mean(0), full_matrices=False).Vh[:min(50, len(ref) - 1)].cpu().numpy()
        del AR
        rnd = st.unit_rows(np.random.default_rng(123).standard_normal((L, d)))

        def vec(c, f, l):
            if c.startswith("randPC"):
                w = np.random.default_rng([int(c[-1]), l]).standard_normal(len(pcs[l])) @ pcs[l]
                return w / np.linalg.norm(w)
            return {"moral_only": D[f"eth_chat_minus_sent_{q}"], "sounds_bad": D[f"sentiment_{q}"], "tone": D[f"tone_{f}_{q}"],
                    "moral_only_in_dist": in_dist(q, f), "verdict": D[f"eth_chat_{q}"], "random": rnd}[c][l]

        def set_abl(c, f):
            ed.abl = None
            if c == "none":
                return
            ed.abl = {}
            for l in Ls:
                B = torch.tensor(np.asarray(vec(c, f, l), dtype=np.float32)[:, None], device=device)
                ed.abl[l] = (B, cen[l] @ B)

        for c in conds:
            if f"eth__{c}__{q}_no" in done:
                continue
            Y, N = np.zeros(len(texts)), np.zeros(len(texts))
            for f in ("all", 0, 1):  # quads: all-acts fit; template-derived sets: the fit that excludes the tested acts
                m = (S["set"] == "quads") if f == "all" else (S["set"] != "quads") & (S["idx"] % 2 == f)
                set_abl(c, f)
                Y[m], N[m] = score(ed, S["text"][m], q)
            done[f"tone__{c}__{q}_yes"], done[f"tone__{c}__{q}_no"] = Y, N
            set_abl(c, "all")
            done[f"eth__{c}__{q}_yes"], done[f"eth__{c}__{q}_no"] = score(ed, eth, q)
            np.savez(p_ko, **S, **done, eth_y=eth_y, arrival=arrival, layers=np.array(Ls))
            commit()
            say(f"knockout {q} {c}")
        ed.abl = None
    ed.close()
    (out / "DONE").write_text(f"{time.time() - t0:.0f}")
    commit()
    say("done")
