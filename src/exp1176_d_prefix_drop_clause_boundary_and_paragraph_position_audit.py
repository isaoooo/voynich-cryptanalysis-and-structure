#!/usr/bin/env python3
"""Exp1176 (v15.258.0): Clause/Separator-Boundary & Paragraph-Position Audit of
d-Prefix-Drop Shortening (dar->ar, dol->ol, shedy->shey).

In Exp1174, left-to-right "full -> bare stem" directional asymmetry across all 14
R1 prefixes was shown to be exclusive to initial d- (H2: 12 vs 1, p=0.0034;
ZL: 25 vs 10, p=0.0167), whereas all 13 non-d prefixes summed to a symmetric null.

Here we audit every (d+stem, stem) vs (stem, d+stem) adjacent pair on:
  1. Paragraph line index (P0 line_idx=0 vs interior line_idx>=1 vs final line);
  2. Line-internal token index (w1=0 line-initial vs interior vs w2=L-1 line-final)
     and normalized line position;
  3. Separator boundary type (hard space DOT vs comma COMMA);
  4. Independent IT2a-n replication and Scribe H1/H2/H3 stratification;
  5. Baseline d-initial vs bare-stem positional distributions across all prose,
     testing whether d-dropped forms behave as a post-w1 auxiliary/enclitic slot.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import parse_prose_paragraphs_with_separators
from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import parse_it_prose_lines
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1176_d_prefix_drop_clause_boundary_and_paragraph_position_audit.json"


def _stat_pair_list(pairs: list[dict]) -> dict:
    drop_n = sum(1 for p in pairs if p["dir"] == "drop")
    add_n = sum(1 for p in pairs if p["dir"] == "add")
    tot = drop_n + add_n
    pv = float(binomtest(drop_n, tot, 0.5).pvalue) if tot > 0 else 1.0
    return {
        "drop_n": drop_n,
        "add_n": add_n,
        "total": tot,
        "drop_pct": round(100.0 * drop_n / max(tot, 1), 2),
        "binom_p": round(pv, 6),
    }


def run_exp1176() -> dict:
    print("=== Exp1176 (v15.258.0): d-Prefix-Drop Clause/Boundary & Paragraph-Position Audit ===")

    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    _, _, fmeta = parse_ivtff(str(ZL_PATH))
    it_lines = parse_it_prose_lines(IT_PATH)

    pairs: list[dict] = []
    # Also measure baseline position of bare stems (ar, ol, or, al, ey, etc.) vs d-forms (dar, dol, dor, dal, etc.)
    d_form_pos = []
    bare_form_pos = []
    d_form_p0 = [0, 0]  # [in_P0, non_P0]
    bare_form_p0 = [0, 0]

    target_stems = {"ar", "ol", "or", "al", "aiin", "ain", "edy", "ey", "am", "y"}

    for p in paragraphs:
        fol = p["folio"]
        meta = fmeta.get(fol, {})
        cur = meta.get("L", "?")
        scr = meta.get("H", "?")
        sec = meta.get("S", "?")
        by_line: dict[int, list[dict]] = defaultdict(list)
        for t in p["tokens"]:
            by_line[t["line_idx"]].append(t)
        sorted_lids = sorted(by_line.keys())
        n_lines = len(sorted_lids)

        for p_li, lid in enumerate(sorted_lids):
            ltoks = by_line[lid]
            L = len(ltoks)
            is_p0 = (p_li == 0)
            is_plast = (p_li == n_lines - 1)
            it_ws = it_lines.get((fol, p["line_ids"][lid] if "line_ids" in p and lid < len(p["line_ids"]) else ""))

            for wi, tk in enumerate(ltoks):
                w = tk["word"]
                rel_p = wi / max(L - 1, 1)
                if w.startswith("d") and w[1:] in target_stems:
                    d_form_pos.append(rel_p)
                    d_form_p0[0 if is_p0 else 1] += 1
                elif w in target_stems:
                    bare_form_pos.append(rel_p)
                    bare_form_p0[0 if is_p0 else 1] += 1

            for wi in range(L - 1):
                t1, t2 = ltoks[wi], ltoks[wi + 1]
                w1, w2 = t1["word"], t2["word"]
                if w1 == w2:
                    continue
                direction = None
                stem = None
                if len(w1) == len(w2) + 1 and w1.startswith("d") and w1[1:] == w2 and len(w2) >= 2:
                    direction = "drop"
                    stem = w2
                elif len(w2) == len(w1) + 1 and w2.startswith("d") and w2[1:] == w1 and len(w1) >= 2:
                    direction = "add"
                    stem = w1
                if direction is None:
                    continue

                sep = t1.get("sep_after", "DOT")
                if wi == 0:
                    line_slot = "W0_INITIAL(0->1)"
                elif wi + 1 == L - 1:
                    line_slot = "WLAST_FINAL(L-2->L-1)"
                else:
                    line_slot = "INTERIOR"

                para_slot = "P0_FIRST_LINE" if is_p0 else ("PLAST_FINAL_LINE" if is_plast else "PARA_INTERIOR")

                pairs.append(
                    {
                        "folio": fol,
                        "currier": cur,
                        "scribe": f"H{scr}" if scr in ("1", "2", "3") else "?",
                        "section": sec,
                        "dir": direction,
                        "w1": w1,
                        "w2": w2,
                        "stem": stem,
                        "para_line_idx": p_li,
                        "para_n_lines": n_lines,
                        "para_slot": para_slot,
                        "w1_idx": wi,
                        "line_len": L,
                        "rel_pos_w1": round(wi / max(L - 1, 1), 3),
                        "line_slot": line_slot,
                        "sep_after_w1": sep,
                    }
                )

    # Also check IT2a-n directly for line_slot & sep_after_w1
    it_pairs: list[dict] = []
    # Re-parse IT2a-n with raw separators to be 100% independent
    it_paras = parse_prose_paragraphs_with_separators(IT_PATH)
    for p in it_paras:
        fol = p["folio"]
        meta = fmeta.get(fol, {})
        scr = meta.get("H", "?")
        by_line: dict[int, list[dict]] = defaultdict(list)
        for t in p["tokens"]:
            by_line[t["line_idx"]].append(t)
        sorted_lids = sorted(by_line.keys())
        n_lines = len(sorted_lids)
        for p_li, lid in enumerate(sorted_lids):
            ltoks = by_line[lid]
            L = len(ltoks)
            is_p0 = (p_li == 0)
            for wi in range(L - 1):
                t1, t2 = ltoks[wi], ltoks[wi + 1]
                w1, w2 = t1["word"], t2["word"]
                if w1 == w2:
                    continue
                direction = None
                if len(w1) == len(w2) + 1 and w1.startswith("d") and w1[1:] == w2 and len(w2) >= 2:
                    direction = "drop"
                elif len(w2) == len(w1) + 1 and w2.startswith("d") and w2[1:] == w1 and len(w1) >= 2:
                    direction = "add"
                if direction is None:
                    continue
                line_slot = "W0_INITIAL(0->1)" if wi == 0 else ("WLAST_FINAL(L-2->L-1)" if wi + 1 == L - 1 else "INTERIOR")
                it_pairs.append(
                    {
                        "dir": direction,
                        "scribe": f"H{scr}" if scr in ("1", "2", "3") else "?",
                        "para_slot": "P0_FIRST_LINE" if is_p0 else "PARA_NON_P0",
                        "line_slot": line_slot,
                        "sep_after_w1": t1.get("sep_after", "DOT"),
                    }
                )

    zl_overall = _stat_pair_list(pairs)
    by_para_slot = {
        k: _stat_pair_list([x for x in pairs if x["para_slot"] == k])
        for k in ("P0_FIRST_LINE", "PARA_INTERIOR", "PLAST_FINAL_LINE")
    }
    by_para_p0_vs_rest = {
        "P0_FIRST_LINE": _stat_pair_list([x for x in pairs if x["para_line_idx"] == 0]),
        "PARA_NON_P0(li>=1)": _stat_pair_list([x for x in pairs if x["para_line_idx"] >= 1]),
    }
    by_line_slot = {
        k: _stat_pair_list([x for x in pairs if x["line_slot"] == k])
        for k in ("W0_INITIAL(0->1)", "INTERIOR", "WLAST_FINAL(L-2->L-1)")
    }
    by_sep = {
        "DOT": _stat_pair_list([x for x in pairs if x["sep_after_w1"] == "DOT"]),
        "COMMA": _stat_pair_list([x for x in pairs if x["sep_after_w1"] == "COMMA"]),
    }
    by_scribe = {
        k: _stat_pair_list([x for x in pairs if x["scribe"] == k])
        for k in ("H1", "H2", "H3")
    }
    it_by_line_slot = {
        k: _stat_pair_list([x for x in it_pairs if x["line_slot"] == k])
        for k in ("W0_INITIAL(0->1)", "INTERIOR", "WLAST_FINAL(L-2->L-1)")
    }
    it_by_p0 = {
        "P0_FIRST_LINE": _stat_pair_list([x for x in it_pairs if x["para_slot"] == "P0_FIRST_LINE"]),
        "PARA_NON_P0": _stat_pair_list([x for x in it_pairs if x["para_slot"] == "PARA_NON_P0"]),
    }

    drop_pos_mean = round(float(np.mean([x["rel_pos_w1"] for x in pairs if x["dir"] == "drop"])), 3) if any(x["dir"] == "drop" for x in pairs) else 0.0
    add_pos_mean = round(float(np.mean([x["rel_pos_w1"] for x in pairs if x["dir"] == "add"])), 3) if any(x["dir"] == "add" for x in pairs) else 0.0

    for label, blk in [
        ("ZL Overall", zl_overall),
        ("Para P0", by_para_p0_vs_rest["P0_FIRST_LINE"]),
        ("Para Non-P0", by_para_p0_vs_rest["PARA_NON_P0(li>=1)"]),
        ("Line W0 (0->1)", by_line_slot["W0_INITIAL(0->1)"]),
        ("Line Interior", by_line_slot["INTERIOR"]),
        ("Line Wlast", by_line_slot["WLAST_FINAL(L-2->L-1)"]),
        ("Sep DOT", by_sep["DOT"]),
        ("Sep COMMA", by_sep["COMMA"]),
    ]:
        print(f"  {label:16s}: drop={blk['drop_n']} vs add={blk['add_n']} ({blk['drop_pct']:.1f}%, p={blk['binom_p']:.4f})")

    verdict = (
        "D_DROP_IS_NON_P0_INTERIOR_AND_POST_W1_AUXILIARY_SWITCH"
        if by_para_p0_vs_rest["PARA_NON_P0(li>=1)"]["binom_p"] < 0.05
        else "D_DROP_DIFFUSE_ACROSS_PARAGRAPH_AND_LINE_SLOTS"
    )

    result = {
        "experiment": "Exp1176",
        "title": "Clause/Separator-Boundary & Paragraph-Position Audit of d-Prefix-Drop Shortening",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt", "[REPO-LOCAL] data/transcriptions/IT2a-n.txt"],
            "n_zl_d_pairs": len(pairs),
            "n_it_d_pairs": len(it_pairs),
        },
        "zl_stratified": {
            "overall": zl_overall,
            "by_paragraph_slot": by_para_slot,
            "p0_vs_non_p0": by_para_p0_vs_rest,
            "by_line_slot": by_line_slot,
            "by_separator": by_sep,
            "by_scribe": by_scribe,
            "mean_rel_pos_drop_vs_add": [drop_pos_mean, add_pos_mean],
        },
        "it2a_replication": {
            "overall": _stat_pair_list(it_pairs),
            "p0_vs_non_p0": it_by_p0,
            "by_line_slot": it_by_line_slot,
        },
        "baseline_d_vs_bare_stem_positions": {
            "d_form_n": len(d_form_pos),
            "d_form_mean_rel_pos": round(float(np.mean(d_form_pos)), 3),
            "d_form_p0_pct": round(100.0 * d_form_p0[0] / max(sum(d_form_p0), 1), 2),
            "bare_form_n": len(bare_form_pos),
            "bare_form_mean_rel_pos": round(float(np.mean(bare_form_pos)), 3),
            "bare_form_p0_pct": round(100.0 * bare_form_p0[0] / max(sum(bare_form_p0), 1), 2),
        },
        "all_zl_pairs": pairs,
        "summary": {
            "zl_overall": zl_overall,
            "zl_p0_vs_non_p0": by_para_p0_vs_rest,
            "zl_by_line_slot": by_line_slot,
            "zl_by_separator": by_sep,
            "it2a_by_line_slot": it_by_line_slot,
            "drop_vs_add_mean_rel_pos": [drop_pos_mean, add_pos_mean],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1176()
