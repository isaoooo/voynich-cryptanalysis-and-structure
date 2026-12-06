#!/usr/bin/env python3
"""
Exp711 (Solid 2): Line-Edge (w_0 vs w_{L-1}) Stem Inventory & Contribution Decomposition
======================================================================================
Exp707 showed that 100% of MS 408's pooled stem order (+0.150b) disappears when line edges
(w_0 and w_{L-1}) are removed. This experiment decomposes:
  1. How much stem order comes from w_0 (line-start) vs w_{L-1} (line-end) separately,
  2. Top-10 line-start enriched stems and Top-10 line-end enriched stems with blind Odd->Even
     replication (Spearman r of edge-enrichment log-odds across all stems with n >= 20).
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split, wb_bigram_ce


def edge_order_bits(seqs: list[list[str]], seed: int = 711) -> float:
    tr, te = seqs[0::2], seqs[1::2]
    hi = wb_bigram_ce(tr, te)
    rng = np.random.default_rng(seed)
    hs = float(np.mean([wb_bigram_ce([list(rng.permutation(x)) for x in tr], [list(rng.permutation(x)) for x in te]) for _ in range(15)]))
    return round(hs - hi, 4)


def run_exp711() -> dict:
    print("=== Exp711: Line-Edge (w_0 vs w_{L-1}) Stem Order Decomposition & Atlas ===")
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    stems_lines = []
    for _, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            stems_lines.append([ms_split(w)[0] for w in ws])

    # 1. Ablation: Full vs Drop_w0 vs Drop_wLast vs Drop_Both
    b_full = edge_order_bits(stems_lines, seed=7111)
    b_no_w0 = edge_order_bits([ln[1:] for ln in stems_lines], seed=7112)
    b_no_wl = edge_order_bits([ln[:-1] for ln in stems_lines], seed=7113)
    b_no_both = edge_order_bits([ln[1:-1] for ln in stems_lines], seed=7114)

    # 2. Blind Odd->Even replication of w_0 and w_{L-1} stem enrichment log-odds
    def _edge_rates(lns):
        c_w0, c_wl, c_int = Counter(), Counter(), Counter()
        for ln in lns:
            c_w0[ln[0]] += 1
            c_wl[ln[-1]] += 1
            c_int.update(ln[1:-1])
        tot0, totl, toti = sum(c_w0.values()), sum(c_wl.values()), sum(c_int.values())
        return c_w0, c_wl, c_int, tot0, totl, toti

    o0, ol, oi, to0, tol, toi = _edge_rates(stems_lines[0::2])
    e0, el, ei, te0, tel, tei = _edge_rates(stems_lines[1::2])
    a0, al, ai, ta0, tal, tai = _edge_rates(stems_lines)

    tot_all = a0 + al + ai
    common_stems = [st for st, c in tot_all.items() if c >= 25]

    def _lor(c_edge, tot_e, c_in, tot_i, st):
        p_e = (c_edge[st] + 0.5) / (tot_e + 1.0)
        p_i = (c_in[st] + 0.5) / (tot_i + 1.0)
        return math.log2(p_e / p_i)

    r_w0, p_w0 = spearmanr([_lor(o0, to0, oi, toi, s) for s in common_stems], [_lor(e0, te0, ei, tei, s) for s in common_stems])
    r_wl, p_wl = spearmanr([_lor(ol, tol, oi, toi, s) for s in common_stems], [_lor(el, tel, ei, tei, s) for s in common_stems])

    top_w0 = sorted(
        [{"stem": s, "w0_n": a0[s], "int_n": ai[s], "log2_or": round(_lor(a0, ta0, ai, tai, s), 2)} for s in common_stems],
        key=lambda x: -x["log2_or"],
    )[:8]
    top_wl = sorted(
        [{"stem": s, "wLast_n": al[s], "int_n": ai[s], "log2_or": round(_lor(al, tal, ai, tai, s), 2)} for s in common_stems],
        key=lambda x: -x["log2_or"],
    )[:8]

    print(f"  Order bits: Full={b_full:+.4f}b | Drop_w0={b_no_w0:+.4f}b | Drop_wLast={b_no_wl:+.4f}b | Drop_Both={b_no_both:+.4f}b")
    print(f"  Blind O->E ({len(common_stems)} stems >=25): w0 r={r_w0:+.4f} (p={p_w0:.2e}) | wLast r={r_wl:+.4f} (p={p_wl:.2e})")
    t0_s = [f"{x['stem']}({x['log2_or']:+.1f})" for x in top_w0[:5]]
    tl_s = [f"{x['stem']}({x['log2_or']:+.1f})" for x in top_wl[:5]]
    print(f"  Top w0 stems:    {t0_s}")
    print(f"  Top wLast stems: {tl_s}")

    out = {
        "experiment": "Exp711_Line_Edge_w0_and_wLast_Stem_Inventory_Atlas",
        "ablation_order_bits": {
            "Full": b_full,
            "Drop_w0": b_no_w0,
            "Drop_wLast": b_no_wl,
            "Drop_Both": b_no_both,
        },
        "blind_odd_even_edge_enrichment": {
            "n_stems_ge25": len(common_stems),
            "w0_spearman_r": round(float(r_w0), 4),
            "w0_p": float(p_w0),
            "wLast_spearman_r": round(float(r_wl), 4),
            "wLast_p": float(p_wl),
        },
        "top8_w0_enriched_stems": top_w0,
        "top8_wLast_enriched_stems": top_wl,
        "summary": {
            "full_bits": b_full,
            "drop_w0_bits": b_no_w0,
            "drop_wLast_bits": b_no_wl,
            "w0_oe_r": round(float(r_w0), 4),
            "wLast_oe_r": round(float(r_wl), 4),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp711_line_edge_w0_and_wlast_stem_inventory_atlas.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp711()
