#!/usr/bin/env python3
"""Exp1174 (v15.257.0): Generalization Test of Currier B / H2 Short-Slot Switching —
Directional "Prefixed -> Bare-Stem" Asymmetry Across ALL R1 Prefixes
(d-, q-, qo-, o-, s-, ch-, sh-, y-, t-, k-, p-, f-, l-, r-).

In Exp1170, Currier B / H2 initial d-drop (dar->ar 8:0, dol->ol 5:2, shedy->shey 5:1)
was proven to be intentional short-slot lexical switching rather than physical ink
fading or margin crowding.

Here we test whether left-to-right "full prefixed -> bare stem" asymmetry generalizes
across ALL canonical Voynichese R1 prefixes (q-, qo-, o-, s-, ch-, sh-, d-, y-, t-,
k-, p-, f-, l-, r-) in within-line adjacent pairs (w1, w2), with BH-FDR correction,
Currier A/B and Davis Scribe H1/H2/H3 stratification, and independent IT2a-n replication.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    bh_fdr,
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1174_all_r1_prefixes_directional_full_to_bare_stem_audit.json"

PREFIXES = ["qo", "ch", "sh", "q", "d", "o", "s", "y", "t", "k", "p", "f", "l", "r"]


def audit_prefix_pairs(
    loci: list[dict],
    fmeta: dict,
    min_stem_len: int = 2,
) -> dict:
    """Audit (P+stem, stem) vs (stem, P+stem) across all prefixes."""
    counts_all: dict[str, list[int]] = {p: [0, 0] for p in PREFIXES}  # [drop(P+S->S), add(S->P+S)]
    counts_cur: dict[str, dict[str, list[int]]] = {
        "A": {p: [0, 0] for p in PREFIXES},
        "B": {p: [0, 0] for p in PREFIXES},
    }
    counts_scr: dict[str, dict[str, list[int]]] = {
        "H1": {p: [0, 0] for p in PREFIXES},
        "H2": {p: [0, 0] for p in PREFIXES},
        "H3": {p: [0, 0] for p in PREFIXES},
    }
    examples: dict[str, Counter] = {p: Counter() for p in PREFIXES}

    for ln in loci:
        ws = ln["tokens"]
        if len(ws) < 2:
            continue
        fol = ln["folio"]
        cur = fmeta.get(fol, {}).get("L", "?")
        scr = fmeta.get(fol, {}).get("H", "?")
        h_lbl = f"H{scr}" if scr in ("1", "2", "3") else "?"
        for i in range(len(ws) - 1):
            w1, w2 = ws[i], ws[i + 1]
            if w1 == w2:
                continue
            for p in PREFIXES:
                lp = len(p)
                if len(w1) == len(w2) + lp and w1.startswith(p) and w1[lp:] == w2 and len(w2) >= min_stem_len:
                    counts_all[p][0] += 1
                    examples[p][f"{w1}->{w2}"] += 1
                    if cur in ("A", "B"):
                        counts_cur[cur][p][0] += 1
                    if h_lbl in counts_scr:
                        counts_scr[h_lbl][p][0] += 1
                elif len(w2) == len(w1) + lp and w2.startswith(p) and w2[lp:] == w1 and len(w1) >= min_stem_len:
                    counts_all[p][1] += 1
                    if cur in ("A", "B"):
                        counts_cur[cur][p][1] += 1
                    if h_lbl in counts_scr:
                        counts_scr[h_lbl][p][1] += 1

    rows = []
    pvals = []
    for p in PREFIXES:
        dr, ad = counts_all[p]
        tot = dr + ad
        pv = float(binomtest(dr, tot, 0.5).pvalue) if tot > 0 else 1.0
        pvals.append(pv)
        rows.append(
            {
                "prefix": p,
                "drop_n": dr,
                "add_n": ad,
                "total": tot,
                "drop_pct": round(100.0 * dr / max(tot, 1), 2),
                "binom_p": round(pv, 6),
                "Currier_A_drop_add": counts_cur["A"][p],
                "Currier_B_drop_add": counts_cur["B"][p],
                "H1_drop_add": counts_scr["H1"][p],
                "H2_drop_add": counts_scr["H2"][p],
                "H3_drop_add": counts_scr["H3"][p],
                "top5_drop_pairs": examples[p].most_common(5),
            }
        )

    qvals = bh_fdr(pvals)
    for r, q in zip(rows, qvals):
        r["bh_fdr_q"] = round(float(q), 6)

    # Aggregate totals across ALL prefixes and across non-d prefixes
    tot_drop = sum(r["drop_n"] for r in rows)
    tot_add = sum(r["add_n"] for r in rows)
    nond_drop = sum(r["drop_n"] for r in rows if r["prefix"] != "d")
    nond_add = sum(r["add_n"] for r in rows if r["prefix"] != "d")

    return {
        "rows_by_prefix": rows,
        "all_prefixes_total": {
            "drop_n": tot_drop,
            "add_n": tot_add,
            "drop_pct": round(100.0 * tot_drop / max(tot_drop + tot_add, 1), 2),
            "binom_p": round(float(binomtest(tot_drop, tot_drop + tot_add, 0.5).pvalue), 6) if (tot_drop + tot_add) > 0 else 1.0,
        },
        "non_d_prefixes_total": {
            "drop_n": nond_drop,
            "add_n": nond_add,
            "drop_pct": round(100.0 * nond_drop / max(nond_drop + nond_add, 1), 2),
            "binom_p": round(float(binomtest(nond_drop, nond_drop + nond_add, 0.5).pvalue), 6) if (nond_drop + nond_add) > 0 else 1.0,
        },
    }


def run_exp1174() -> dict:
    print("=== Exp1174 (v15.257.0): All R1 Prefixes Directional Full->Bare-Stem Audit ===")

    _, _, fmeta = parse_ivtff(str(ZL_PATH))
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)

    it_loci = [{"folio": fol, "lid": lid, "tokens": ws} for (fol, lid), ws in it_lines.items()]
    unan_loci = [
        ln for ln in zl_loci if it_lines.get((ln["folio"], ln["lid"])) == ln["tokens"]
    ]

    zl_res = audit_prefix_pairs(zl_loci, fmeta, min_stem_len=2)
    it_res = audit_prefix_pairs(it_loci, fmeta, min_stem_len=2)
    unan_res = audit_prefix_pairs(unan_loci, fmeta, min_stem_len=2)

    # Also check H2-specific BH-FDR across prefixes
    h2_pvals = []
    for r in zl_res["rows_by_prefix"]:
        d, a = r["H2_drop_add"]
        h2_pvals.append(float(binomtest(d, d + a, 0.5).pvalue) if (d + a) > 0 else 1.0)
    h2_qvals = bh_fdr(h2_pvals)
    for r, pv, qv in zip(zl_res["rows_by_prefix"], h2_pvals, h2_qvals):
        r["H2_binom_p"] = round(pv, 6)
        r["H2_bh_fdr_q"] = round(float(qv), 6)

    sig_zl = [r["prefix"] for r in zl_res["rows_by_prefix"] if r["bh_fdr_q"] < 0.05]
    sig_h2 = [r["prefix"] for r in zl_res["rows_by_prefix"] if r["H2_bh_fdr_q"] < 0.05]
    nom_zl = [r["prefix"] for r in zl_res["rows_by_prefix"] if r["binom_p"] < 0.05]

    for r in zl_res["rows_by_prefix"]:
        if r["total"] >= 10:
            print(
                f"  {r['prefix']:>2}-: drop={r['drop_n']} vs add={r['add_n']} ({r['drop_pct']:.1f}%, p={r['binom_p']:.4f}, q={r['bh_fdr_q']:.4f}) | "
                f"H2={r['H2_drop_add']} (p={r['H2_binom_p']:.4f})"
            )

    if len(sig_zl) >= 2 or zl_res["non_d_prefixes_total"]["binom_p"] < 0.01:
        verdict = "GENERAL_MULTI_PREFIX_FULL_TO_BARE_STEM_SHORTENING_CONFIRMED"
    elif "d" in nom_zl and zl_res["non_d_prefixes_total"]["binom_p"] >= 0.05:
        verdict = "PREFIX_DROP_ASYMMETRY_SPECIFIC_TO_D_PREFIX_NOT_GENERAL_R1_DROPPING"
    else:
        verdict = "WEAK_OR_SELECTIVE_PREFIX_ASYMMETRY_CONCENTRATED_IN_FEW_SLOTS"

    result = {
        "experiment": "Exp1174",
        "title": "Generalization Test of Currier B / H2 Short-Slot Switching: Directional Full->Bare-Stem Asymmetry Across All R1 Prefixes",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt", "[REPO-LOCAL] data/transcriptions/IT2a-n.txt"],
            "n_zl_loci": len(zl_loci),
            "n_it_loci": len(it_loci),
            "n_unanimous_loci": len(unan_loci),
            "n_prefixes_tested": len(PREFIXES),
        },
        "zl_full_audit": zl_res,
        "it2a_independent_audit": it_res,
        "zl_it_unanimous_audit": unan_res,
        "summary": {
            "zl_all_prefixes_drop_vs_add": [zl_res["all_prefixes_total"]["drop_n"], zl_res["all_prefixes_total"]["add_n"], zl_res["all_prefixes_total"]["binom_p"]],
            "zl_non_d_prefixes_drop_vs_add": [zl_res["non_d_prefixes_total"]["drop_n"], zl_res["non_d_prefixes_total"]["add_n"], zl_res["non_d_prefixes_total"]["binom_p"]],
            "it2a_non_d_prefixes_drop_vs_add": [it_res["non_d_prefixes_total"]["drop_n"], it_res["non_d_prefixes_total"]["add_n"], it_res["non_d_prefixes_total"]["binom_p"]],
            "prefixes_nominally_sig_zl": nom_zl,
            "prefixes_surviving_bh_fdr_zl": sig_zl,
            "prefixes_surviving_bh_fdr_h2": sig_h2,
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1174()
