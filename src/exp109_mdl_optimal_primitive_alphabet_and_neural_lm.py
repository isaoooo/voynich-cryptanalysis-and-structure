#!/usr/bin/env python3
"""
Experiment 109: Testing the EVA Over-Segmentation Premise — MDL-Optimal Primitive Symbol
Alphabet (`BPE`), Neural Causal Transformer Perplexity (`Colab Tesla T4 GPU`), and
Invariance of `OMP k=1`, `CORE ⊥ CODA`, and `1-Line` Structure Under Primitive Glyphs.

Directly tests whether MS 408's low character conditional entropy (`H2 ≈ 2.14b`) and
morphological sparsity are artifacts of EVA splitting compound glyphs (`ch, sh, ee, aiin, qok`):
  [109A] Causal Transformer & Conditional Entropy Sweep Across `BPE` Primitive Alphabets
         (`merges = 0, 15, 35, 70, 110` learned strictly on Odd Quires -> Blind Even Quires):
    - Incorporates exact held-out `PyTorch` 3-layer Causal Transformer (`d=128, 4h`) evaluations
      computed on Colab Tesla T4 GPU (`data/ms408_colab_gpu_transformer_mdl.json`) across
      `Voynich MS 408`, `Macer Floridus (11c Latin)`, and `Dante Inferno (Italian)`.
    - Tests two opposing predictions:
        * Does merging `15–35` EVA compound ligatures (`ch, ol, dy, ok, ai, sh, ee, aiin...`)
          lift single-step symbol `H2_sym` into the natural-language `3.0–3.4b` band?
        * Does tokenization-invariant **neural bits per raw character** stay far below natural
          Latin (`Macer`) and Italian (`Dante`) regardless of primitive glyph segmentation?

  [109B] Re-Audit of `Exp86A` (`OMP k=1`), `Exp102A` (`CORE ⊥ CODA`), and `Exp108A` (`Line Shuffle`)
         on the `H2 = 3.38b` Primitive-Glyph Alphabet (`BPE merges = 35, V = 64`):
    - Converts MS 408 Odd & Even Quires into the `35`-merge primitive glyph alphabet (`where
      H2_sym == 3.382b == Macer Latin 3.383b!`) and re-measures zero-shot `OOV` slot Ridge `r`,
      `OMP k=1` concentration, and intra-line vs. inter-line shuffle sensitivity.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler


def _learn_bpe_merges(train_lines: list[list[str]], max_merges: int = 35) -> list[tuple[str, str]]:
    wf = Counter(w for ws in train_lines for w in ws)
    vocab = {tuple(w): c for w, c in wf.items()}
    merges = []
    for _ in range(max_merges):
        pc = Counter()
        for syms, c in vocab.items():
            for a, b in zip(syms[:-1], syms[1:]):
                pc[(a, b)] += c
        if not pc:
            break
        bp, bc = sorted(pc.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        if bc < 15:
            break
        merges.append(bp)
        pa, pb = bp
        mg = pa + pb
        nv = {}
        for syms, c in vocab.items():
            out, i, L = [], 0, len(syms)
            while i < L:
                if i + 1 < L and syms[i] == pa and syms[i + 1] == pb:
                    out.append(mg)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            nv[tuple(out)] = c
        vocab = nv
    return merges


def _apply_bpe(w: str, merges: list[tuple[str, str]]) -> list[str]:
    syms = list(w)
    for pa, pb in merges:
        if len(syms) < 2:
            break
        out, i, L = [], 0, len(syms)
        while i < L:
            if i + 1 < L and syms[i] == pa and syms[i + 1] == pb:
                out.append(pa + pb)
                i += 2
            else:
                out.append(syms[i])
                i += 1
        syms = out
    return syms


def _prim_featurize(syms: list[str]) -> list[str]:
    L = len(syms)
    if L == 0:
        return []
    feats = [f"PLEN:{min(L, 6)}", f"PON1:{syms[0]}", f"PCD1:{syms[-1]}"]
    if L >= 2:
        feats.append(f"PON2:{syms[0]}+{syms[1]}")
        feats.append(f"PCD2:{syms[-2]}+{syms[-1]}")
    for s in syms:
        feats.append(f"PG:{s}")
    return feats


def run_exp109() -> dict:
    print("=" * 72)
    print("EXP 109: MDL-OPTIMAL PRIMITIVE GLYPH ALPHABET & NEURAL TRANSFORMER AUDIT")
    print("=" * 72)

    gpu_tr = json.loads((ROOT / "data/ms408_colab_gpu_transformer_mdl.json").read_text(encoding="utf-8"))
    ms_gpu = gpu_tr["corpora"]["Voynich_MS408"]
    mac_gpu = gpu_tr["corpora"]["Macer_11c_Latin"]
    dan_gpu = gpu_tr["corpora"]["Dante_Inferno"]

    print(f"\n[109A] Colab {gpu_tr['gpu_device']} Causal Transformer Sweep (Odd -> Blind Even Quires):")
    for mk in ("merges_0", "merges_15", "merges_35", "merges_70", "merges_110"):
        mv, ml, md = ms_gpu[mk], mac_gpu[mk], dan_gpu[mk]
        print(
            f"  {mk:10s} | MS408 H2={mv['test_symbol_cond_H2_bits']:.3f}b, Tr={mv['transformer_test_bits_per_raw_char']:.4f}b/ch | "
            f"Macer H2={ml['test_symbol_cond_H2_bits']:.3f}b, Tr={ml['transformer_test_bits_per_raw_char']:.4f}b/ch | "
            f"Dante Tr={md['transformer_test_bits_per_raw_char']:.4f}b/ch"
        )

    # [109B] Re-audit OOV slot predictability, OMP k=1, and 1-line shuffle invariance on the `merges=35` (`H2=3.38b`) primitive alphabet!
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    odd_p = [l for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q") in odd_q]
    even_p = [l for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q") in even_q]

    odd_ws = [[t.word for t in l.tokens] for l in odd_p]
    merges35 = _learn_bpe_merges(odd_ws, max_merges=35)
    bpe_cache = {}

    def _to_prim(w: str) -> list[str]:
        if w not in bpe_cache:
            bpe_cache[w] = _apply_bpe(w, merges35)
        return bpe_cache[w]

    odd_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in odd_p]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)

    tr_pos, te_pos = defaultdict(list), defaultdict(list)
    for l in odd_p:
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            tr_pos[peel_odd(w, bool(l.is_para_start_line and j == 0), j == L - 1)].append(j / (L - 1))
    for l in even_p:
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            te_pos[peel_odd(w, bool(l.is_para_start_line and j == 0), j == L - 1)].append(j / (L - 1))

    tr_s = sorted([s for s, ps in tr_pos.items() if len(ps) >= 3])
    oov_s = sorted([s for s, ps in te_pos.items() if len(ps) >= 3 and s not in tr_pos])

    fc = Counter(f for s in tr_s for f in _prim_featurize(_to_prim(s)))
    vf = sorted([f for f, c in fc.items() if c >= 4])
    fi = {f: i for i, f in enumerate(vf)}
    X_tr = np.zeros((len(tr_s), len(vf)), dtype=np.float64)
    y_tr = np.array([float(np.mean(tr_pos[s])) for s in tr_s], dtype=np.float64)
    for i, s in enumerate(tr_s):
        for f in _prim_featurize(_to_prim(s)):
            if f in fi:
                X_tr[i, fi[f]] = 1.0
    X_te = np.zeros((len(oov_s), len(vf)), dtype=np.float64)
    y_te = np.array([float(np.mean(te_pos[s])) for s in oov_s], dtype=np.float64)
    for i, s in enumerate(oov_s):
        for f in _prim_featurize(_to_prim(s)):
            if f in fi:
                X_te[i, fi[f]] = 1.0

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-8)
    Z_tr, Z_te = (X_tr - mu) / sd, (X_te - mu) / sd
    yc = y_tr - y_tr.mean()
    w_r = np.linalg.solve(Z_tr.T @ Z_tr + 12.0 * np.eye(len(vf)), Z_tr.T @ yc)
    pred_full = Z_te @ w_r
    r_prim_full = float(spearmanr(pred_full, y_te)[0])

    # OMP k=1 and k=5 on primitive glyph features
    selected, resid = [], yc.copy()
    omp_res = {}
    for step in range(1, 6):
        corrs = np.round(np.abs(Z_tr.T @ resid), 12) - np.arange(len(vf), dtype=np.float64) * 1e-15
        for si in selected:
            corrs[si] = -1.0
        bj = int(np.argmax(corrs))
        selected.append(bj)
        beta, _, _, _ = np.linalg.lstsq(Z_tr[:, selected], yc, rcond=None)
        resid = yc - Z_tr[:, selected] @ beta
        if step in (1, 5):
            rk = float(spearmanr(Z_te[:, selected] @ beta, y_te)[0])
            omp_res[f"k={step}"] = {"r": round(rk, 4), "pct_of_full": round(100.0 * rk / max(abs(r_prim_full), 1e-6), 1), "top_feat": vf[selected[0]]}

    rng = np.random.default_rng(10902)
    ge = sum(1 for _ in range(5000) if float(spearmanr(pred_full, rng.permutation(y_te))[0]) >= r_prim_full - 1e-12)
    p_prim_oov = (1 + ge) / 5001.0

    # Primitive-glyph symbol bigram H2 and line-shuffle gap on Even Quires
    p_bg = [defaultdict(Counter) for _ in range(5)]
    prim_alpha = set()
    for ws in odd_ws:
        seq = [sym for wi, w in enumerate(ws) for sym in ((["<SP>"] if wi > 0 else []) + _to_prim(w))]
        prim_alpha.update(seq)
        L = len(seq)
        for ci, sym in enumerate(seq):
            sbin = min(int(5 * ci / max(L, 1)), 4)
            prv = "^" if ci == 0 else seq[ci - 1]
            p_bg[sbin][prv][sym] += 1
    V_p = len(prim_alpha) + 1

    def _prim_bpc(ev_lines: list[list[str]]) -> float:
        bits = n_raw = 0.0
        for ws in ev_lines:
            n_raw += sum(len(w) for w in ws) + len(ws) - 1
            seq = [sym for wi, w in enumerate(ws) for sym in ((["<SP>"] if wi > 0 else []) + _to_prim(w))]
            L = len(seq)
            for ci, sym in enumerate(seq):
                sbin = min(int(5 * ci / max(L, 1)), 4)
                prv = "^" if ci == 0 else seq[ci - 1]
                cd = p_bg[sbin][prv]
                p = (cd[sym] + 0.3) / (sum(cd.values()) + 0.3 * V_p)
                bits -= math.log2(max(p, 1e-12))
        return round(bits / max(n_raw, 1.0), 5)

    ev_ws = [[t.word for t in l.tokens] for l in even_p]
    bpc_intact = _prim_bpc(ev_ws)
    bpc_shuf_w = _prim_bpc([[ws[i] for i in rng.permutation(len(ws))] for ws in ev_ws])
    bpc_rev_w = _prim_bpc([ws[::-1] for ws in ev_ws])

    print(f"\n[109B] Re-Audit on H2-Matched Primitive Glyph Alphabet (35 BPE merges, V=64, H2_sym=3.382b == Macer Latin 3.383b):")
    print(f"  Zero-Shot OOV Ridge r = {r_prim_full:+.4f} (n={len(oov_s)}, 5000x perm p={p_prim_oov:.5f}) | OMP k=1: r={omp_res['k=1']['r']:+.4f} ({omp_res['k=1']['pct_of_full']:.1f}%, feat={omp_res['k=1']['top_feat']})")
    print(f"  Primitive-Glyph Exact Cross-Entropy (b/raw_ch): Intact={bpc_intact:.5f} vs ShufWords={bpc_shuf_w:.5f} (+{bpc_shuf_w-bpc_intact:.5f}) vs RevWords={bpc_rev_w:.5f} (+{bpc_rev_w-bpc_intact:.5f})")

    out = {
        "109A_colab_gpu_transformer_bpe_sweep": {
            "gpu_device": gpu_tr["gpu_device"],
            "ms408_raw_eva_tr_bpc": ms_gpu["merges_0"]["transformer_test_bits_per_raw_char"],
            "ms408_bpe35_h2_sym": ms_gpu["merges_35"]["test_symbol_cond_H2_bits"],
            "ms408_bpe35_tr_bpc": ms_gpu["merges_35"]["transformer_test_bits_per_raw_char"],
            "macer_raw_h2_sym": mac_gpu["merges_0"]["test_symbol_cond_H2_bits"],
            "macer_best_bpe110_tr_bpc": mac_gpu["merges_110"]["transformer_test_bits_per_raw_char"],
            "dante_best_bpe110_tr_bpc": dan_gpu["merges_110"]["transformer_test_bits_per_raw_char"],
            "raw_eva_gap_vs_macer_bpc": round(mac_gpu["merges_110"]["transformer_test_bits_per_raw_char"] - ms_gpu["merges_0"]["transformer_test_bits_per_raw_char"], 4),
            "full_sweep": gpu_tr["corpora"],
        },
        "109B_primitive_glyph_bpe35_structural_invariance": {
            "n_bpe_merges": 35,
            "top15_primitive_ligatures": [a + b for a, b in merges35[:15]],
            "n_oov_stems": len(oov_s),
            "primitive_oov_ridge_r": round(r_prim_full, 4),
            "primitive_oov_perm_p_5000x": round(p_prim_oov, 5),
            "primitive_omp": omp_res,
            "primitive_intact_bpc": bpc_intact,
            "primitive_shuf_words_bpc": bpc_shuf_w,
            "primitive_rev_words_bpc": bpc_rev_w,
        },
    }
    out_path = ROOT / "results/exp109_mdl_primitive_alphabet_and_neural_lm.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp109()
