#!/usr/bin/env python3
"""
Exp776 (Solid 1): Exact 1-Char Mutation Alphabet of MS 408 S2 (Lev==1)
Parent->Child Pairs — Character Enrichment & Hand-1 vs Hand-3 Agreement
=======================================================================
Exp774 showed MS 408's same-folio co-occurring (Top-100 Parent, S2 Child)
pairs follow Parent-First temporal order (+4.01pp, p=0.035) with 39.7%
1-char insertions and 55.8% substitutions.

Here we extract the exact 1-char edit (INS:x, DEL:x, SUB:a->b) for every
same-folio co-occurring pair across all 5 sections, and test:
  1. Which exact characters are inserted/substituted most often (and their
     enrichment over background MS 408 stem character frequencies).
  2. Whether Hand-1 (Currier A) and Hand-3 (Currier B) share the EXACT SAME
     1-char mutation profile (Spearman r across inserted chars & edit ops).
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev


def exact_edit_op(parent: str, child: str) -> tuple[str, str]:
    """Return (op_type, label) for Lev==1 pair (parent -> child)."""
    lp, lc = len(parent), len(child)
    if lp == lc:
        for a, b in zip(parent, child):
            if a != b:
                return "SUB", f"{a}->{b}"
    elif lc == lp + 1:
        i = 0
        while i < lp and parent[i] == child[i]:
            i += 1
        return "INS", child[i]
    elif lp == lc + 1:
        i = 0
        while i < lc and parent[i] == child[i]:
            i += 1
        return "DEL", parent[i]
    return "OTHER", "?"


def run_exp776() -> dict:
    print("=== Exp776 (Solid 1): Exact 1-Char Mutation Alphabet (Hand-1 vs Hand-3) ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    fol_stems = defaultdict(list)
    fol_hand = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_hand[r.folio] = meta.get(r.folio, {}).get("H", "?")
                for t in r.tokens:
                    fol_stems[r.folio].append(ms_split(t.word)[0])

    valid_fols = [f for f in sorted(fol_stems.keys()) if len(fol_stems[f]) >= 40]
    all_cnt = Counter(w for f in valid_fols for w in fol_stems[f] if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = top100 - top30

    bg_chars = Counter(ch for w, c in all_cnt.items() for ch in w for _ in range(c))
    bg_tot = sum(bg_chars.values())

    parents = {}
    for s in all_cnt:
        if s in top100 or len(s) < 3:
            continue
        ps = [t for t in r31_100 if lev(s, t) == 1]
        if ps:
            parents[s] = ps

    ins_all, sub_all, del_all = Counter(), Counter(), Counter()
    ins_by_h = defaultdict(Counter)
    op_by_h = defaultdict(Counter)

    for f in valid_fols:
        ws = fol_stems[f]
        h = fol_hand[f]
        active_p = {w for w in ws if w in r31_100}
        seen_s = set()
        for w in ws:
            if w in parents and w not in seen_s:
                ps = [p for p in parents[w] if p in active_p]
                if ps:
                    seen_s.add(w)
                    best_p = max(ps, key=lambda x: all_cnt[x])
                    ot, lbl = exact_edit_op(best_p, w)
                    op_by_h[h][f"{ot}:{lbl}"] += 1
                    if ot == "INS":
                        ins_all[lbl] += 1
                        ins_by_h[h][lbl] += 1
                    elif ot == "SUB":
                        sub_all[lbl] += 1
                    elif ot == "DEL":
                        del_all[lbl] += 1

    ins_tot = sum(ins_all.values())
    ins_ranked = []
    for ch, cnt in ins_all.most_common(12):
        obs_p = cnt / max(ins_tot, 1)
        bg_p = bg_chars[ch] / max(bg_tot, 1)
        ins_ranked.append({
            "char": ch, "count": cnt, "share_pct": round(100.0 * obs_p, 1),
            "bg_pct": round(100.0 * bg_p, 1), "enrichment": round(obs_p / max(bg_p, 1e-6), 2),
        })

    sub_ranked = [{"pair": k, "count": v} for k, v in sub_all.most_common(12)]

    # Hand-1 (CurA) vs Hand-3 (CurB) agreement on INS chars and full edit ops
    chars_u = sorted(set(ins_by_h["1"].keys()) | set(ins_by_h["3"].keys()))
    r_ins_h13, p_ins_h13 = spearmanr(
        [ins_by_h["1"][c] for c in chars_u],
        [ins_by_h["3"][c] for c in chars_u],
    )
    ops_u = sorted(k for k in (set(op_by_h["1"].keys()) | set(op_by_h["3"].keys())) if op_by_h["1"][k] + op_by_h["3"][k] >= 2)
    r_op_h13, p_op_h13 = spearmanr(
        [op_by_h["1"][k] for k in ops_u],
        [op_by_h["3"][k] for k in ops_u],
    )

    print(f"  Total Co-Occurring Pairs: INS={ins_tot}, SUB={sum(sub_all.values())}, DEL={sum(del_all.values())}")
    print("  Top Inserted Chars (Parent -> Child):")
    for x in ins_ranked[:6]:
        print(f"    +{x['char']}: n={x['count']:3d} ({x['share_pct']:4.1f}% vs bg {x['bg_pct']:4.1f}%, {x['enrichment']:.2f}x)")
    print("  Top Substitutions:", ", ".join(f"{x['pair']}({x['count']})" for x in sub_ranked[:8]))
    print(f"  Hand-1 (CurA) vs Hand-3 (CurB): INS chars r={r_ins_h13:+.4f} (p={p_ins_h13:.4f}, n={len(chars_u)}) | All Edit Ops r={r_op_h13:+.4f} (p={p_op_h13:.4f}, n={len(ops_u)})")

    res = {
        "experiment": "Exp776_S2_Mutation_Character_Alphabet_Hand1_vs_Hand3",
        "counts": {"INS": ins_tot, "SUB": sum(sub_all.values()), "DEL": sum(del_all.values())},
        "top_insertions": ins_ranked,
        "top_substitutions": sub_ranked,
        "hand1_vs_hand3": {
            "ins_chars_n": len(chars_u),
            "ins_chars_r": round(float(r_ins_h13), 4),
            "ins_chars_p": float(p_ins_h13),
            "all_ops_n": len(ops_u),
            "all_ops_r": round(float(r_op_h13), 4),
            "all_ops_p": float(p_op_h13),
        },
        "summary": {
            "top_ins_char": ins_ranked[0]["char"] if ins_ranked else "?",
            "top_ins_enrichment": ins_ranked[0]["enrichment"] if ins_ranked else 0.0,
            "h1_vs_h3_ins_r": round(float(r_ins_h13), 4),
            "h1_vs_h3_ins_p": float(p_ins_h13),
            "h1_vs_h3_ops_r": round(float(r_op_h13), 4),
            "h1_vs_h3_ops_p": float(p_op_h13),
        },
    }
    out = ROOT / "results/exp776_s2_mutation_character_alphabet_hand1_vs_hand3.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp776()
