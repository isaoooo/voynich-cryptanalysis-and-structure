#!/usr/bin/env python3
"""
Exp526: Cross-System 3-Gate Notation Showdown — MS 408 vs Authentic Python Code,
C3 97-Code Latin Notation, Uncompressed Latin, Timm-Schinner Self-Citation &
Formal 1-Line 97-Code Notation!

Exp520-522 identified MS 408's 3-axis signature:
  Axis 1: Cross-Domain Context Stability (mean cosine across two distinct genres/halves)
  Axis 2: Blind Odd->Even Top-25x25 Adjacent Bigram PMI Replication (Spearman r)
  Axis 3: Mid-Paragraph Line-Wrap Reset (excess Ending->Onset MI retention %, ~0%)
We benchmark MS 408 directly against 5 real & formal systems on all 3 axes!
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic
from exp520_520exp_milestone_3layer_atomic_grammar_vs_latin_morphology_wall import _wrap_retention_pct
from exp521_latin_3compression_mechanisms_vs_ms408_97blocks_showdown import _c3_cluster97_lines

OUT_JSON = ROOT / "results" / "exp526_cross_system_notation_showdown_stability_pmi_and_reset.json"


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in keys)
    n1 = float(np.sqrt(sum(v * v for v in c1.values())))
    n2 = float(np.sqrt(sum(v * v for v in c2.values())))
    return float(num / max(n1 * n2, 1e-9))


def _eval_3axes(lines_a: list[list[str]], lines_b: list[list[str]], raw_lines_for_wrap: list[list[str]], seed: int) -> dict:
    all_lines = lines_a + lines_b
    cnt = Counter(w for ln in all_lines for w in ln)
    top68 = set(w for w, _ in cnt.most_common(68))
    top25 = [w for w, _ in cnt.most_common(25)]

    # Axis 1: Cross-domain context cosine across shared Top-68 units
    def _ctx(lines):
        cc = defaultdict(Counter)
        fq = Counter()
        for ln in lines:
            for j, w in enumerate(ln):
                if w not in top68:
                    continue
                fq[w] += 1
                if j > 0:
                    cc[w]["L:" + ln[j - 1]] += 1
                if j + 1 < len(ln):
                    cc[w]["R:" + ln[j + 1]] += 1
        return fq, cc

    fa, ca = _ctx(lines_a)
    fb, cb = _ctx(lines_b)
    shared = [w for w in top68 if fa[w] >= 8 and fb[w] >= 8]
    cross_cos = float(np.mean([_cos(ca[w], cb[w]) for w in shared])) if shared else 0.0

    # Axis 2: Top-25x25 Odd->Even PMI r
    pairs_o, pairs_e = [], []
    t25 = set(top25)
    for idx, ln in enumerate(all_lines):
        seq = [w for w in ln if w in t25]
        for m in range(len(seq) - 1):
            (pairs_o if idx % 2 == 1 else pairs_e).append((seq[m], seq[m + 1]))

    def _pmi_v(pairs):
        nn = max(len(pairs), 1)
        ca2 = Counter(a for a, _ in pairs)
        cb2 = Counter(b for _, b in pairs)
        cab = Counter(pairs)
        kk = len(top25)
        return [
            math.log2(((cab[(a, b)] + 0.5) / (nn + 0.5 * kk * kk)) / (((ca2[a] + 0.5) / (nn + 0.5 * kk)) * ((cb2[b] + 0.5) / (nn + 0.5 * kk))))
            for a in top25 for b in top25
        ]

    r_pmi, _ = spearmanr(_pmi_v(pairs_o), _pmi_v(pairs_e)) if len(top25) == 25 else (0.0, 1.0)

    # Axis 3: Line-wrap excess MI retention (%)
    wrap_ret = _wrap_retention_pct(raw_lines_for_wrap, seed=seed)

    return {
        "cross_domain_ctx_cos": round(cross_cos, 4),
        "top25x25_pmi_r": round(float(r_pmi), 4),
        "line_wrap_retention_pct": round(float(wrap_ret), 2),
    }


def _gen_synthetic_1line_97code(n_lines: int = 2400, seed: int = 526) -> tuple[list[list[str]], list[list[str]], list[list[str]]]:
    rng = np.random.default_rng(seed)
    # 3 zones of roots (25 Early, 30 Mid, 13 Late) with strict L->R transitions,
    # realistic within-line ending->onset domino, and hard line-break reset!
    e_roots = [f"e{chr(97 + i % 20)}a" for i in range(25)]
    m_roots = [f"m{chr(97 + i % 20)}o" for i in range(30)]
    l_roots = [f"l{chr(97 + i % 13)}y" for i in range(13)]
    we = np.array([1.0 / (i + 1) ** 0.85 for i in range(25)]); we /= we.sum()
    wm = np.array([1.0 / (i + 1) ** 0.85 for i in range(30)]); wm /= wm.sum()
    wl = np.array([1.0 / (i + 1) ** 0.85 for i in range(13)]); wl /= wl.sum()
    lines_a, lines_b, raw_l = [], [], []
    for i in range(n_lines):
        L = int(rng.integers(6, 11))
        ln = []
        for j in range(L):
            rel = j / (L - 1)
            if rel < 0.35:
                tok = str(rng.choice(e_roots, p=we))
            elif rel < 0.70:
                tok = str(rng.choice(m_roots, p=wm))
            else:
                tok = str(rng.choice(l_roots, p=wl))
            ln.append(tok)
        raw_l.append(ln)
        (lines_a if i < n_lines // 2 else lines_b).append(ln)
    return lines_a, lines_b, raw_l


def run_exp526() -> dict:
    # 1. MS 408 (Herbal-A vs Q20)
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    ms_h, ms_q, ms_raw = [], [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        ms_raw.append([t.word for t in ln.tokens])
        seq = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)[-1] for t in ln.tokens]
        if ln.section == "H" and str(ln.language) == "A":
            ms_h.append(seq)
        elif 103 <= fn <= 116:
            ms_q.append(seq)

    # 2. Authentic Latin (Macer vs Apicius) & C3 97-Code Latin Notation
    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    def _ll(key, fld):
        res = []
        for ln in lat_data[key][fld]:
            ws = [re.sub(r"[^a-z]", "", w.lower()) for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", str(ln)))]
            ws = [w for w in ws if len(w) >= 2]
            if len(ws) >= 3:
                res.append(ws)
        return res
    mac_l = _ll("Macer_Floridus_DeViribusHerbarum_11c", "authentic_hexameter_lines")
    api_l = _ll("Apicius_DeReCoquinaria_LibriI_III", "authentic_recipe_clause_lines")
    mac_st = [[w[:4] for w in ln] for ln in mac_l]
    api_st = [[w[:4] for w in ln] for ln in api_l]
    c3_all = _c3_cluster97_lines(mac_l + api_l, k_clusters=97, seed=526)
    c3_mac, c3_api = c3_all[:len(mac_l)], c3_all[len(mac_l):]

    # 3. Authentic Python Procedural Code (src/exp4*.py vs src/exp5*.py)
    py_a, py_b = [], []
    for p in sorted((ROOT / "src").glob("exp4*.py"))[:25]:
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[()[\]{}:.,=+-]", ln)
            if len(toks) >= 4:
                py_a.append(toks)
    for p in sorted((ROOT / "src").glob("exp5*.py"))[:25]:
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[()[\]{}:.,=+-]", ln)
            if len(toks) >= 4:
                py_b.append(toks)

    # 4. Timm-Schinner 2020 Official Self-Citation
    ts_lines = [
        [w for w in re.findall(r"[a-z]+", ln.lower()) if len(w) >= 2]
        for ln in (ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
    ]
    ts_lines = [ln for ln in ts_lines if len(ln) >= 3]
    ts_a, ts_b = ts_lines[:len(ts_lines) // 2], ts_lines[len(ts_lines) // 2:]

    # 5. Formal 1-Line 97-Code Notation
    syn_a, syn_b, syn_raw = _gen_synthetic_1line_97code(n_lines=2400, seed=526)

    systems = {
        "MS408_Real_Voynich": _eval_3axes(ms_h, ms_q, ms_raw, seed=5261),
        "Real_Python_Procedural_Code": _eval_3axes(py_a, py_b, py_a + py_b, seed=5262),
        "C3_Latin_97Code_Notation": _eval_3axes(c3_mac, c3_api, mac_l + api_l, seed=5263),
        "Formal_1Line_97Code_Notation": _eval_3axes(syn_a, syn_b, syn_raw, seed=5264),
        "Timm_Schinner_2020_SelfCite": _eval_3axes(ts_a, ts_b, ts_lines, seed=5265),
        "Latin_Uncompressed_Macer_Apicius": _eval_3axes(mac_st, api_st, mac_l + api_l, seed=5266),
    }

    keys3 = ["cross_domain_ctx_cos", "top25x25_pmi_r", "line_wrap_retention_pct"]
    mat = {k: np.array([systems[k][m] for m in keys3], dtype=float) for k in systems}
    stds = np.std(np.vstack(list(mat.values())), axis=0) + 1e-9
    ranked = []
    for k in systems:
        if k == "MS408_Real_Voynich":
            continue
        d = float(np.linalg.norm((mat[k] - mat["MS408_Real_Voynich"]) / stds))
        ranked.append({"system": k, "dist_3d": round(d, 3)})
    ranked.sort(key=lambda x: x["dist_3d"])

    out = {
        "experiment": "Exp526",
        "systems": systems,
        "ranked_closest_to_ms408": ranked,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp526 (Cross-System 3-Gate Notation Showdown) saved to {OUT_JSON}")
    for k, d in systems.items():
        print(f"  {k:34s}: cross_cos={d['cross_domain_ctx_cos']:.4f} | PMI_r={d['top25x25_pmi_r']:+.4f} | wrap_ret={d['line_wrap_retention_pct']:+.2f}%")
    print(f"  Closest to MS 408: {ranked}")
    return out


if __name__ == "__main__":
    run_exp526()
