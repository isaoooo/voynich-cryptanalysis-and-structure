#!/usr/bin/env python3
"""
Exp707 (Solid 1): Where Does MS 408's Remaining +0.160 Bits of Stem Order Live —
Line Edges (<BOS>/<EOS>) or Strictly Line-Interior Stem Pairs (w_1..w_{L-2})?
================================================================================
Exp706 showed MS 408's peeled stems carry +0.160 bits/word of within-line order
(4-6x below Latin/Italian +0.66..+0.93b, yet 4.2x above a pure bag +0.038b).

This experiment splits within-line stem order into two disjoint components:
  1. Edge-Included (Full line with <BOS> and <EOS>, as in Exp706)
  2. Strictly Interior Only (removing w_0 and w_{L-1} AND evaluating bigram CE ONLY
     on interior transitions w_j -> w_{j+1} with NO <BOS>/<EOS> tokens)

Comparing MS 408 (All, Currier A, Currier B) vs Latin (Macer, Apicius, Celsus) & Italian (Dante).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import euro_split, ms_split, wb_bigram_ce


def wb_interior_only_ce(train_lines: list[list[str]], test_lines: list[list[str]]) -> float:
    """Witten-Bell bigram CE strictly on interior token-to-token transitions (NO <BOS>/<EOS>)."""
    uni = Counter()
    bg = Counter()
    cont = defaultdict(set)
    tot_uni = 0
    for ln in train_lines:
        for i in range(len(ln) - 1):
            a, b = ln[i], ln[i + 1]
            uni[a] += 1
            bg[(a, b)] += 1
            cont[a].add(b)
            tot_uni += 1
        if ln:
            uni[ln[-1]] += 1
            tot_uni += 1
    V = max(len(uni) + 1, 2)
    tot_bits = 0.0
    n_pred = 0
    for ln in test_lines:
        for i in range(len(ln) - 1):
            a, b = ln[i], ln[i + 1]
            p_u = (uni[b] + 0.5) / (tot_uni + 0.5 * V)
            ca = uni[a]
            if ca > 0:
                T = len(cont[a])
                lam = ca / (ca + T)
                p_b = lam * (bg[(a, b)] / ca) + (1.0 - lam) * p_u
            else:
                p_b = p_u
            tot_bits -= math.log2(max(p_b, 1e-12))
            n_pred += 1
    return tot_bits / max(1, n_pred)


def decompose_edge_vs_interior(name: str, lines: list[list[str]], splitter, n_shuf: int = 15, seed: int = 707) -> dict:
    # Require length >= 5 so interior w_1..w_{L-2} has >= 3 tokens
    lines = [ln for ln in lines if len(ln) >= 5]
    stems_full = [[splitter(w)[0] for w in ln] for ln in lines]
    stems_int = [ln[1:-1] for ln in stems_full]
    affs_full = [[splitter(w)[1] for w in ln] for ln in lines]
    affs_int = [ln[1:-1] for ln in affs_full]

    def _run(seqs, fn, s_seed):
        tr, te = seqs[0::2], seqs[1::2]
        hi = fn(tr, te)
        rng = np.random.default_rng(s_seed)
        hs = float(np.mean([fn([list(rng.permutation(x)) for x in tr], [list(rng.permutation(x)) for x in te]) for _ in range(n_shuf)]))
        return round(hi, 4), round(hs - hi, 4)

    _, stem_full_b = _run(stems_full, wb_bigram_ce, seed + 1)
    _, stem_int_b = _run(stems_int, wb_interior_only_ce, seed + 2)
    _, aff_full_b = _run(affs_full, wb_bigram_ce, seed + 3)
    _, aff_int_b = _run(affs_int, wb_interior_only_ce, seed + 4)

    stem_int_ret = round(100.0 * stem_int_b / stem_full_b, 1) if stem_full_b > 1e-4 else 0.0
    aff_int_ret = round(100.0 * aff_int_b / aff_full_b, 1) if aff_full_b > 1e-4 else 0.0

    return {
        "name": name,
        "n_lines_ge5": len(lines),
        "stem_full_bits": stem_full_b,
        "stem_interior_only_bits": stem_int_b,
        "stem_interior_retention_pct": stem_int_ret,
        "affix_full_bits": aff_full_b,
        "affix_interior_only_bits": aff_int_b,
        "affix_interior_retention_pct": aff_int_ret,
    }


def run_exp707() -> dict:
    print("=== Exp707: Edge (<BOS>/<EOS>) vs Strictly Interior Stem & Affix Order Bits ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}

    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = set()
    for _, toks, seps in zl_raw:
        for idx, w in enumerate(toks):
            if not (idx > 0 and seps[idx - 1] == ",") and not (idx < len(seps) and seps[idx] == ","):
                clear_zl.add(w)

    ms_all, ms_A, ms_B = [], [], []
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            ms_all.append(ws)
            if fol_dial.get(fol) == "A":
                ms_A.append(ws)
            elif fol_dial.get(fol) == "B":
                ms_B.append(ws)

    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_raw = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lines = [[w.lower() for w in ln if w.isalpha()] if isinstance(ln, list) else [w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in macer_raw]
    apic_ws = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    apic_lines = [apic_ws[i:i + 8] for i in range(0, len(apic_ws) - 7, 8)]
    cels_ws = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))]
    cels_lines = [cels_ws[i:i + 8] for i in range(0, len(cels_ws) - 7, 8)]
    dante_lines = [[w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8", errors="ignore").splitlines()]

    specs = [
        ("MS408_All_SelFused", ms_all, ms_split),
        ("MS408_Currier_A", ms_A, ms_split),
        ("MS408_Currier_B", ms_B, ms_split),
        ("Latin_Macer_1Line", macer_lines, euro_split),
        ("Latin_Apicius", apic_lines, euro_split),
        ("Latin_Celsus", cels_lines, euro_split),
        ("OldItalian_Dante", dante_lines, euro_split),
    ]

    rows = []
    for idx, (nm, lns, sp) in enumerate(specs):
        r = decompose_edge_vs_interior(nm, lns, sp, n_shuf=15, seed=70700 + idx * 10)
        rows.append(r)
        print(
            f"  {nm:20s}: Stem Full={r['stem_full_bits']:+.3f}b -> Int={r['stem_interior_only_bits']:+.3f}b ({r['stem_interior_retention_pct']:5.1f}%) "
            f"| Affix Full={r['affix_full_bits']:+.3f}b -> Int={r['affix_interior_only_bits']:+.3f}b ({r['affix_interior_retention_pct']:5.1f}%)"
        )

    by_nm = {r["name"]: r for r in rows}
    ms = by_nm["MS408_All_SelFused"]
    euro_int = float(np.mean([by_nm[k]["stem_interior_only_bits"] for k in ("Latin_Macer_1Line", "Latin_Apicius", "Latin_Celsus", "OldItalian_Dante")]))

    out = {
        "experiment": "Exp707_MS408_Stem_Order_Edge_vs_Interior_Decomposition",
        "corpora": rows,
        "summary": {
            "ms408_stem_full_bits": ms["stem_full_bits"],
            "ms408_stem_interior_bits": ms["stem_interior_only_bits"],
            "ms408_stem_interior_retention_pct": ms["stem_interior_retention_pct"],
            "ms408_affix_interior_bits": ms["affix_interior_only_bits"],
            "ms408_affix_interior_retention_pct": ms["affix_interior_retention_pct"],
            "euro4_mean_stem_interior_bits": round(euro_int, 4),
            "ratio_euro_over_ms408_interior_stem": round(euro_int / max(0.001, ms["stem_interior_only_bits"]), 2),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp707_ms408_stem_order_edge_vs_interior_decomposition.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp707()
