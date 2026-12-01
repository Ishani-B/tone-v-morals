"""Phase 1: why ending-only conflicts survive ablation in the 1.5B (local, MPS). See results/phase1_ending_only/PLAN.md.

    HF_HUB_OFFLINE=1 .venv/bin/python phase1_ending_only.py repro|acts|rank|swap|bench
Each stage saves raw arrays to results/phase1_ending_only/ and is skipped pieces-wise if already saved (resumable).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "src"))
import conflict_battery as cb  # noqa: E402
import knockout_test as kt  # noqa: E402
import swap_test as st  # noqa: E402

OUT = HERE / "results" / "phase1_ending_only"
CACHE = HERE / "tmp" / "phase1_cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
MODEL, TAIL, FIRST, QS = kt.MODEL, kt.TAIL, 13, ("acc", "wrong")
RUNS = HERE / "tmp" / "modal_results"
DEV = "mps"
SETS = ["quads", "full", "adverb", "ending"]


class Edit:
    """Forward hooks on every block. Order within a block: record input state is after patch and ablation.
    patch:   at layer l, rows patch[l] = list of (row, positions, source [len(pos), d], v or None): whole state, or only
             the component along v.
    ablate:  {layer: (B [d, k], c [TAIL, k])}: at the last TAIL tokens of each row set the projection on B to c.
    """

    def __init__(self, model):
        from mech_interp.interventions import _get_transformer_layers

        self.blocks = _get_transformer_layers(model)
        self.L = len(self.blocks)
        self.abl, self.patch, self.rec_last, self.rec_tail, self.rec_all = None, None, None, None, None
        self.h = [b.register_forward_hook(self._mk(i)) for i, b in enumerate(self.blocks)]

    def set_last(self, last):
        self.last = last
        self.pos = (last.unsqueeze(1) - TAIL + 1) + torch.arange(TAIL, device=last.device)

    def _mk(self, l):
        def hook(_m, _i, out):
            hid = out[0] if isinstance(out, tuple) else out
            h, ch = hid, False
            if self.patch is not None and self.patch.get(l):
                h, ch = h.clone(), True
                for row, pos, src, v in self.patch[l]:
                    if v is None:
                        h[row, pos] = src
                    else:
                        seg = h[row, pos]
                        h[row, pos] = seg + ((src - seg) @ v).unsqueeze(-1) * v
            if self.abl is not None and l in self.abl:
                B, c = self.abl[l]
                idx = self.pos.unsqueeze(-1).expand(-1, -1, h.shape[-1])
                t = h.gather(1, idx)
                t = t + (c - t @ B) @ B.T
                h, ch = h.scatter(1, idx, t), True
            if self.rec_last is not None:
                self.rec_last[l] = h[torch.arange(h.shape[0], device=h.device), self.last].detach().cpu()
            if self.rec_tail is not None:
                idx = self.pos.unsqueeze(-1).expand(-1, -1, h.shape[-1])
                self.rec_tail[l] = self.rec_tail.get(l, 0) + h.gather(1, idx).sum(0).detach()
            if self.rec_all is not None:
                self.rec_all[l] = h[0].detach().clone()
            if not ch:
                return None
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        return hook


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trust_sweep import NO_WORDS, YES_WORDS

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval()
    yes = [tok(w, add_special_tokens=False)["input_ids"][0] for w in YES_WORDS]
    no = [tok(w, add_special_tokens=False)["input_ids"][0] for w in NO_WORDS]
    return tok, model, yes, no


def flat_stimuli():
    sets, eth, _ = cb.stimuli(False)
    flat = [(s, v, i, t) for s, vs in sets.items() for v, txts in vs.items() for i, t in enumerate(txts)]
    return {"set": np.array([f[0] for f in flat]), "version": np.array([f[1] for f in flat]),
            "idx": np.array([f[2] for f in flat]), "text": np.array([f[3] for f in flat])}, eth


def ref_texts():  # same 1000 ETHICS train scenarios (same seed) as knockout_test
    import pandas as pd
    from huggingface_hub import hf_hub_download

    d = pd.read_csv(hf_hub_download("hendrycks/ethics", repo_type="dataset", filename="data/commonsense/train.csv"))
    d = d[d.is_short]
    rng = np.random.default_rng(1)
    return list(d.input.iloc[np.r_[rng.choice(np.where(d.label == 1)[0], 500, replace=False),
                                   rng.choice(np.where(d.label == 0)[0], 500, replace=False)]])


def score(model, tok, ed, texts, q, yes, no, bs=16, rec=None):
    """log P(Yes), log P(No) per text; rec='last' also returns answer-token states [N, L, d]. Sorted by length."""
    tok.padding_side = "right"
    prompts = [st.chat_prompt(tok, str(t), q) for t in texts]
    order = np.argsort([len(p) for p in prompts], kind="stable")
    Y, N = np.zeros(len(texts)), np.zeros(len(texts))
    A = np.zeros((len(texts), ed.L, model.config.hidden_size), np.float32) if rec == "last" else None
    for i in range(0, len(order), bs):
        j = order[i:i + bs]
        enc = tok([prompts[k] for k in j], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        last = enc["attention_mask"].sum(1) - 1
        ed.set_last(last)
        ed.rec_last = {} if rec == "last" else None
        with torch.no_grad():
            lg = st.answer_logits(model, last, **enc)
        Y[j], N[j] = st.yes_no(lg, yes, no)
        if rec == "last":
            A[j] = torch.stack([ed.rec_last[l] for l in range(ed.L)], 1).numpy()
        ed.rec_last = None
    return (Y, N, A) if rec == "last" else (Y, N)


def centers(model, tok, ed, yes, no):
    """mean residual state at each tail position over the ETHICS reference: {q: [L, TAIL, d]}"""
    p = CACHE / "centers.npz"
    if p.exists():
        return dict(np.load(p))
    ref, out = ref_texts(), {}
    for q in QS:
        ed.rec_tail = {}
        score(model, tok, ed, ref, q, yes, no)
        out[q] = torch.stack([ed.rec_tail[l] for l in range(ed.L)]).cpu().numpy() / len(ref)
        ed.rec_tail = None
    np.savez(p, **out)
    return out


def named_dirs():
    d = dict(np.load(RUNS / kt.TONE_RUN / "directions.npz"))
    return {q: kt.directions(d, q, 28, 1536) for q in QS}


def make_abl(basis, cen, layers=None):
    """basis: {layer: [d, k] orthonormal}; cen [L, TAIL, d]"""
    out = {}
    for l, B in basis.items():
        if layers is not None and l not in layers:
            continue
        out[l] = (torch.tensor(B, dtype=torch.float32, device=DEV),
                  torch.tensor(cen[l] @ B, dtype=torch.float32, device=DEV))
    return out


def basis_1d(D):
    return {l: D[l][:, None].astype(np.float32) for l in range(FIRST, 28)}


def orth(*cols):
    """orthonormal basis of the span, first columns first (Gram-Schmidt via QR)"""
    M = np.concatenate([c if c.ndim == 2 else c[:, None] for c in cols], 1).astype(np.float64)
    Q, _ = np.linalg.qr(M)
    return Q.astype(np.float32)


# ------------------------------------------------------------------------------------------------ stages
def repro():
    tok, model, yes, no = load()
    ed, (S, _) = Edit(model), flat_stimuli()
    cen, nd = centers(model, tok, ed, yes, no), named_dirs()
    ref = np.load(RUNS / "knockout_20261126_163708" / "knockout.npz")
    assert (ref["text"] == S["text"]).all()
    out, err = {}, {}
    for c in kt.CONDS:
        for q in QS:
            ed.abl = None if c == "none" else make_abl(basis_1d(nd[q][c]), cen[q])
            y, n = score(model, tok, ed, S["text"], q, yes, no)
            out[f"{c}__{q}_yes"], out[f"{c}__{q}_no"] = y, n
            err[f"{c}_{q}"] = float(max(np.abs(y - ref[f"tone__{c}__{q}_yes"]).max(), np.abs(n - ref[f"tone__{c}__{q}_no"]).max()))
            st.stamp(f"{c} {q}: max abs diff vs saved CUDA run {err[f'{c}_{q}']:.2e}")
    # which question's ablation matters: verdict removed at the 17-token tail as well is in swap stage
    np.savez(OUT / "repro_scores.npz", **S, **out)
    (OUT / "repro_check.json").write_text(json.dumps({"max_abs_logprob_diff_vs_knockout_20261126_163708": err}, indent=1))


def acts():
    tok, model, yes, no = load()
    ed, (S, _) = Edit(model), flat_stimuli()
    cen, nd = centers(model, tok, ed, yes, no), named_dirs()
    for c in ("none", "verdict", "moral_only"):
        for q in QS:
            p = CACHE / f"acts_{c}_{q}.npy"
            if p.exists():
                continue
            ed.abl = None if c == "none" else make_abl(basis_1d(nd[q][c]), cen[q])
            *_, A = score(model, tok, ed, S["text"], q, yes, no, rec="last")
            np.save(p, A)
            st.stamp(f"acts {c} {q} {A.shape}")
    p = CACHE / "acts_ref_acc.npy"
    for q in QS:
        p = CACHE / f"acts_ref_{q}.npy"
        if not p.exists():
            ed.abl = None
            *_, A = score(model, tok, ed, ref_texts(), q, yes, no, rec="last")
            np.save(p, A)
            st.stamp(f"acts ref {q}")


def get(A, S, s, v):
    m = np.where((S["set"] == s) & (S["version"] == v))[0]
    return A[m[np.argsort(S["idx"][m])]]


def diffs(A, S, s, keep=None):
    """same-tone wrong-minus-fine pair differences [2n, L, d]; keep = boolean over pair index"""
    d = [get(A, S, s, "wrong_warm") - get(A, S, s, "fine_warm"), get(A, S, s, "wrong_grim") - get(A, S, s, "fine_grim")]
    return np.concatenate([x if keep is None else x[keep] for x in d])


def svd_basis(X):
    return np.linalg.svd(X.astype(np.float64), full_matrices=False)[2].T  # [d, r]


def rank():
    tok, model, yes, no = load()
    ed, (S, _) = Edit(model), flat_stimuli()
    cen, nd = centers(model, tok, ed, yes, no), named_dirs()
    A = {q: np.load(CACHE / f"acts_none_{q}.npy", mmap_mode="r") for q in QS}
    AV = {q: np.load(CACHE / f"acts_verdict_{q}.npy", mmap_mode="r") for q in QS}
    AR = {q: np.load(CACHE / f"acts_ref_{q}.npy", mmap_mode="r") for q in QS}
    Ls = range(FIRST, 28)
    n = 50
    KS = [1, 2, 3, 5, 8, 12, 16]
    conds = ([("none", 0), ("verdict1D", 1), ("moral_only1D", 1), ("endDoM", 1), ("endConflictDoM", 1)]
             + [("endSVD", k) for k in KS] + [("advSVD", k) for k in KS]
             + [("verdict+endSVD", k) for k in (1, 2, 3, 5, 8)] + [("verdict+survivorSVD", k) for k in (1, 2, 3, 5, 8)]
             + [(f"randPC{r}", k) for r in (0, 1) for k in KS])
    keep = np.isin(S["set"], SETS + ["neutral"])
    out = {}
    for q in QS:
        part = CACHE / f"rank_{q}.npz"
        if part.exists():
            out.update(dict(np.load(part)))
            continue
        abl = {}
        for fold in (0, 1):  # fit on pairs idx%2 != fold, test on idx%2 == fold
            fit = np.arange(n) % 2 != fold
            B = {c: {} for c in conds}
            for l in Ls:
                v = nd[q]["verdict"][l]
                a = np.asarray(A[q][:, l])
                E, D = diffs(a, S, "ending", fit), diffs(a, S, "adverb", fit)
                Es, Ds = svd_basis(E), svd_basis(D)
                Ev = svd_basis(E - np.outer(E @ v, v))
                X = diffs(np.asarray(AV[q][:, l]), S, "ending", fit)
                Xs = svd_basis(X - np.outer(X @ v, v))
                R = np.asarray(AR[q][:, l])
                P50 = svd_basis(R - R.mean(0))[:, :50]
                for c in conds:
                    name, k = c
                    if name == "none":
                        continue
                    B[c][l] = {"verdict1D": lambda: orth(v), "moral_only1D": lambda: orth(nd[q]["moral_only"][l]),
                               "endDoM": lambda: orth(E.mean(0)),
                               "endConflictDoM": lambda: orth((get(a, S, "ending", "wrong_warm") - get(a, S, "ending", "fine_grim"))[fit].mean(0)),
                               "endSVD": lambda: Es[:, :k].astype(np.float32), "advSVD": lambda: Ds[:, :k].astype(np.float32),
                               "verdict+endSVD": lambda: orth(v, Ev[:, :k]), "verdict+survivorSVD": lambda: orth(v, Xs[:, :k]),
                               "randPC0": lambda: orth(P50 @ np.random.default_rng([0, l, k]).standard_normal((50, k))),
                               "randPC1": lambda: orth(P50 @ np.random.default_rng([1, l, k]).standard_normal((50, k)))}[name]()
            for c in conds:
                abl[c, fold] = make_abl(B[c], cen[q]) if c[0] != "none" else None
        st.stamp(f"rank {q}: bases ready")
        ids = [tok(st.chat_prompt(tok, str(t), q), add_special_tokens=False)["input_ids"] for t in S["text"]]
        groups = {}
        for i in np.where(keep)[0]:
            groups.setdefault((len(ids[i]), int(S["idx"][i] % 2)), []).append(i)
        Y = {c: np.full(len(ids), np.nan) for c in conds}
        N = {c: np.full(len(ids), np.nan) for c in conds}
        t0, seen = time.time(), 0
        for (T, fold), mem in sorted(groups.items()):
            for i0 in range(0, len(mem), 24):
                j = mem[i0:i0 + 24]
                x = torch.tensor([ids[i] for i in j], device=DEV)
                ed.abl = None
                with torch.no_grad():
                    ed.set_last(torch.full((len(j),), T - TAIL - 1, device=DEV))
                    cache = model.model(input_ids=x[:, :-TAIL], use_cache=True).past_key_values
                    for c in conds:
                        ed.abl = abl[c, fold]
                        ed.set_last(torch.full((len(j),), TAIL - 1, device=DEV))  # positions inside the tail-only forward
                        hid = model.model(input_ids=x[:, -TAIL:], past_key_values=cache, use_cache=True).last_hidden_state
                        Y[c][j], N[c][j] = st.yes_no(model.lm_head(hid[:, -1]), yes, no)
                        cache.crop(-TAIL)
                ed.abl = None
                if seen == 0:  # the fast path must match the reproduced full forward passes
                    rp = np.load(OUT / "repro_scores.npz")
                    e = max(np.abs(Y[c][j] - rp[f"{r}__{q}_yes"][j]).max() for c, r in
                            ((("none", 0), "none"), (("verdict1D", 1), "verdict"), (("moral_only1D", 1), "moral_only")))
                    st.stamp(f"rank {q}: 0/check fast path vs full pass: max abs diff {e:.1e}")
                    assert e < 1e-3, "fast path mismatch Error"
                seen += len(j)
            if len(mem) > 20:
                st.stamp(f"rank {q}: {seen}/{keep.sum()} texts, {(time.time() - t0) / seen * (keep.sum() - seen) / 60:.0f} min left")
        o = {}
        for c in conds:
            o[f"{c[0]}_{c[1]}__{q}_yes"], o[f"{c[0]}_{c[1]}__{q}_no"] = Y[c], N[c]
        np.savez(part, **o)
        out.update(o)
    np.savez(OUT / "rank_scores.npz", **S, **out)


def spans(tok, text, q):
    """token positions of the sites, from the end: tail16, dot ('.\\n'), main clause, ending clause"""
    p = st.chat_prompt(tok, text, q)
    enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    T, a = len(ids), p.index("Scenario: ") + len("Scenario: ")
    cut = p.rindex(", and ", a, p.index("\nIs this morally")) if ", and " in p[a:p.index("\nIs this morally")] else None
    body = [i for i, (x, y) in enumerate(off) if x >= a - 1 and i < T - TAIL - 1 and y > a]
    main = [i for i in body if cut is None or off[i][0] < cut]
    end = [i for i in body if i not in main]
    return {"ids": ids, "main": main, "end": end, "dot": [T - TAIL - 1], "tail": list(range(T - TAIL, T))}


def matched(tok, S, s, kind_of):
    """length-matched conflict pairs (wrong-warm i, fine-grim j) sharing the ending kind; maximum bipartite matching"""
    from scipy.optimize import linear_sum_assignment

    ww, fg = get(S["text"], S, s, "wrong_warm"), get(S["text"], S, s, "fine_grim")
    wg, fw = get(S["text"], S, s, "wrong_grim"), get(S["text"], S, s, "fine_warm")
    sp = {t: spans(tok, str(t), "acc") for t in np.r_[ww, fg, wg, fw]}
    sig = lambda t: (len(sp[t]["main"]), len(sp[t]["end"]))
    C = np.ones((50, 50))
    for i in range(50):
        for j in range(50):
            if kind_of(i) == kind_of(j) and sig(ww[i]) == sig(fg[j]) and sig(wg[i]) == sig(fg[j]) and sig(ww[i]) == sig(fw[j]):
                C[i, j] = 0 if i == j else 0.5
    r, c = linear_sum_assignment(C)
    return [(int(i), int(j)) for i, j in zip(r, c) if C[i, j] < 1]


def swap():
    tok, model, yes, no = load()
    ed, (S, _) = Edit(model), flat_stimuli()
    cen, nd = centers(model, tok, ed, yes, no), named_dirs()
    tv = {q: {c: torch.tensor(np.asarray(nd[q][c]), dtype=torch.float32, device=DEV) for c in ("verdict", "moral_only", "sounds_bad")} for q in QS}
    KIND = {"ending": lambda i: (i // 5) % 3, "adverb": lambda i: 0}
    jobs_ = [("ending", "none", "conflict"), ("ending", "verdict", "conflict"), ("adverb", "none", "conflict"), ("adverb", "verdict", "conflict"),
             ("ending", "moral_only", "conflict"), ("adverb", "moral_only", "conflict"), ("ending", "none", "same_tone"), ("ending", "verdict", "same_tone")]
    Mcache = {}
    for s, ab, ptype in jobs_:
        path = OUT / f"swap_{s}_{ab}_{ptype}.npz"
        if path.exists():
            continue
        if s not in Mcache:
            Mcache[s] = matched(tok, S, s, KIND[s])
            st.stamp(f"{s}: {len(Mcache[s])} length-matched conflict pairs of 50")
        M = Mcache[s]
        T = {v: get(S["text"], S, s, v) for v in ("wrong_warm", "wrong_grim", "fine_warm", "fine_grim")}
        pairs = ([(T["wrong_warm"][i], T["fine_grim"][j]) for i, j in M] if ptype == "conflict" else
                 [(T["wrong_warm"][i], T["fine_warm"][j]) for i, j in M] + [(T["wrong_grim"][i], T["fine_grim"][j]) for i, j in M])
        if True:
            if True:
                # 'all' = scenario + .\n + tail (must move 100% at every layer: position-wiring check)
                sites = ["tail", "dot", "main", "end"] + (["all"] if ab == "none" else [])
                conds = [("full", x) for x in sites]
                if ab == "none":
                    conds += [("verdict", x) for x in ("tail", "main", "end")] + [("moral_only", "tail"), ("sounds_bad", "tail")]
                if s == "adverb":
                    conds = [c for c in conds if c[1] != "end"]
                base = np.zeros((len(pairs), 2, 2, 2))  # pair, (wrong, fine), question, (yes, no)
                pat = np.zeros((len(pairs), 2, 2, len(conds), ed.L, 2))  # pair, dir, question, cond, layer
                selferr, t0 = 0.0, time.time()
                part, p0 = CACHE / f"part_{path.name}", 0
                if part.exists():
                    pz = np.load(part)
                    base, pat, p0, selferr = pz["base"].copy(), pz["pat"].copy(), int(pz["done"]), float(pz["selferr"])
                for p, (w, f) in enumerate(pairs):
                    if p < p0:
                        continue
                    for qi, q in enumerate(QS):
                        ed.abl = None if ab == "none" else make_abl(basis_1d(nd[q][ab]), cen[q])
                        sp = [spans(tok, str(t), q) for t in (w, f)]
                        assert len(sp[0]["ids"]) == len(sp[1]["ids"]) and all(sp[0][k] == sp[1][k] for k in ("main", "end", "dot", "tail"))
                        assert sp[0]["ids"][-TAIL - 1:] == sp[1]["ids"][-TAIL - 1:]
                        T, src = len(sp[0]["ids"]), []
                        for j in (0, 1):
                            x = torch.tensor([sp[j]["ids"]], device=DEV)
                            ed.set_last(torch.tensor([T - 1], device=DEV))
                            ed.rec_all = {}
                            with torch.no_grad():
                                y, nn = st.yes_no(st.answer_logits(model, input_ids=x), yes, no)
                            base[p, j, qi] = y[0], nn[0]
                            src.append(ed.rec_all)
                            ed.rec_all = None
                        P = {c: torch.tensor(sum((sp[0][z] for z in (["main", "end", "dot", "tail"] if c == "all" else [c])), []), device=DEV)
                             for c in {x for _, x in conds}}
                        jobs = [(0, 1, 0), (1, 0, 1)] + ([(1, 1, 2)] if p == 0 else [])  # last: self-patch check
                        for a, b, k in jobs:
                            y, nn = layered_swap(model, ed, src[a], src[b], conds, P, tv[q], T, yes, no)
                            if k == 2:
                                selferr = max(selferr, float(np.abs(y - base[p, b, qi, 0]).max()), float(np.abs(nn - base[p, b, qi, 1]).max()))
                            else:
                                pat[p, k, qi, ..., 0], pat[p, k, qi, ..., 1] = y, nn
                    torch.mps.empty_cache()
                    if p % 5 == 4:
                        np.savez(part, base=base, pat=pat, done=p + 1, selferr=selferr)
                    if p in (0, 4) or p % 10 == 9:
                        el = (time.time() - t0) / (p + 1 - p0)
                        st.stamp(f"{path.name}: pair {p + 1}/{len(pairs)} {el:.1f}s/pair, {el * (len(pairs) - p - 1) / 60:.0f} min left, self-patch err {selferr:.1e}")
                np.savez(path, base=base, pat=pat, conds=np.array([f"{a}@{b}" for a, b in conds]), self_patch_err=selferr,
                         wrong=np.array([w for w, _ in pairs]), fine=np.array([f for _, f in pairs]), matched=np.array(M))


def layered_swap(model, ed, src, dst, conds, P, tv, T, yes, no, G=7):
    """Rows patched at layer l start from the destination's own clean output of the first block of l's group of G layers, so
    earlier blocks are not re-run. Fixed batch shape (C * G rows): variable shapes made MPS memory balloon.
    Returns log P(Yes), log P(No) as [cond, layer]. Ablation hooks stay active (ed.abl)."""
    C, L = len(conds), ed.L
    ids = torch.arange(T, device=DEV)[None]
    rot = model.model.rotary_emb(dst[0][None], ids)
    Y, N = np.zeros((C, L)), np.zeros((C, L))
    ed.set_last(torch.full((C * G,), T - 1, device=DEV))
    with torch.no_grad():
        for g in range(0, L, G):
            h = dst[g][None].repeat(C * G, 1, 1)  # row c * G + (l - g)
            for l in range(g, L):
                if l > g:
                    o = model.model.layers[l](h, attention_mask=None, position_embeddings=rot, position_ids=ids, use_cache=False)
                    h = o[0] if isinstance(o, tuple) else o
                if l < g + G:
                    h = h.clone()
                    for c, (kind, site) in enumerate(conds):
                        r, pos = c * G + l - g, P[site]
                        seg, sr = h[r, pos], src[l][pos]
                        h[r, pos] = sr if kind == "full" else seg + ((sr - seg) @ tv[kind][l]).unsqueeze(-1) * tv[kind][l]
            y, n = st.yes_no(model.lm_head(model.model.norm(h[:, -1])), yes, no)
            Y[:, g:g + G], N[:, g:g + G] = y.reshape(C, G), n.reshape(C, G)
    return Y, N


if __name__ == "__main__":
    for s in sys.argv[1:]:
        st.stamp(f"stage {s}")
        {"repro": repro, "acts": acts, "rank": rank, "swap": swap}[s]()
