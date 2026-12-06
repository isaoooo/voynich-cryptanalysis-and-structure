#!/usr/bin/env python3
"""
Exp719 (Solid 1): What Exact Interior Stem Pairs Drive Currier B's Within-Paragraph
Same-Line Co-Occurrence (z = +4.81), and Do They Replicate Blind Odd->Even?
===================================================================================
Exp716 confirmed that Currier B interior stems co-occur on the same line above strictly
within-paragraph shuffling (z = +4.81, p = 0.0123; CurA null). This experiment extracts
the top same-line interior stem pairs in Currier B and tests blind Odd->Even replication
of the top-50 stem same-line lift matrix.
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
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps


def build_sameline_loglift(lines_st: list[list[str]], vocab: list[str], min_exp: float = 2.0) -> dict[tuple[str, str], float]:
    v2i = {w: i for i, w in enumerate(vocab)}
    K = len(vocab)
    M = np.zeros((K, K), dtype=float)
    c1 = np.zeros(K, dtype=float)
    n_l = len(lines_st)
    for ln in lines_st:
        pres = sorted({v2i[w] for w in ln if w in v2i})
        for a in pres:
            c1[a] += 1.0
        for i in range(len(pres)):
            for j in range(i + 1, len(pres)):
                M[pres[i], pres[j]] += 1.0
    out = {}
    for i in range(K):
        for j in range(i + 1, K):
            exp = n_l * (c1[i] / max(1, n_l)) * (c1[j] / max(1, n_l))
            if exp >= min_exp:
                out[(vocab[i], vocab[j])] = math.log2((M[i, j] + 0.5) / (exp + 0.5))
    return out


def run_exp719() -> dict:
    print("=== Exp719: Currier B Within-Paragraph Same-Line Stem Pairs & Blind O->E ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    fols_B = sorted({fol for _, fol, _, _ in recs if fol_dial.get(fol) == "B"})
    odd_B = {f for i, f in enumerate(fols_B) if i % 2 == 0}

    lns_all, lns_odd, lns_even = [], [], []
    for _, fol, toks, seps in recs:
        if fol_dial.get(fol) != "B":
            continue
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            st = [ms_split(w)[0] for w in ws[1:-1]]
            lns_all.append(st)
            (lns_odd if fol in odd_B else lns_even).append(st)

    top45 = [w for w, _ in Counter(w for ln in lns_all for w in ln).most_common(45)]
    ll_all = build_sameline_loglift(lns_all, top45, min_exp=3.0)
    ll_odd = build_sameline_loglift(lns_odd, top45, min_exp=1.5)
    ll_even = build_sameline_loglift(lns_even, top45, min_exp=1.5)

    shared = sorted(set(ll_odd.keys()) & set(ll_even.keys()))
    oe_r, oe_p = spearmanr([ll_odd[k] for k in shared], [ll_even[k] for k in shared])

    top10 = sorted(
        [{"pair": f"{k[0]}+{k[1]}", "log2_lift": round(v, 3), "odd": round(ll_odd.get(k, 0.0), 3), "even": round(ll_even.get(k, 0.0), 3)} for k, v in ll_all.items()],
        key=lambda x: -x["log2_lift"],
    )[:10]

    print(f"  Currier B blind Odd->Even same-line log2-lift ({len(shared)} pairs): r={oe_r:+.4f}, p={oe_p:.2e}")
    print(f"  Top-5 pairs: {[(x['pair'], x['log2_lift']) for x in top10[:5]]}")

    out = {
        "experiment": "Exp719_CurrierB_WithinPara_SameLine_Top_Stem_Pairs",
        "n_curB_lines": len(lns_all),
        "blind_odd_even_replication": {
            "n_shared_pairs": len(shared),
            "spearman_r": round(float(oe_r), 4),
            "p": float(oe_p),
        },
        "top10_sameline_pairs": top10,
        "summary": {
            "n_shared_pairs": len(shared),
            "oe_sameline_r": round(float(oe_r), 4),
            "oe_sameline_p": float(oe_p),
            "top1_pair": top10[0]["pair"],
            "top1_log2_lift": top10[0]["log2_lift"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp719_currierB_within_para_sameline_top_stem_pairs.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp719()
