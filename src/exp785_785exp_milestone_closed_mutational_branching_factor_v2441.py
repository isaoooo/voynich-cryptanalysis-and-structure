#!/usr/bin/env python3
"""
Exp785 (Solid 1 — 785-Experiment Milestone): Closed Mutational Branching Factor
& Odd->Even Child-Table Reuse — Why MS 408 Stays Bounded at V=2,441 vs Hoax8 5,898
==================================================================================
Exp784 exposed a sharp Layer-3 failure of unconstrained Hoax8(alpha*=0.25): its
stem vocabulary exploded 2.42x (V=5,898 vs MS 408 V=2,441).

Here we measure the EXACT mutational branching anatomy of MS 408 vs Unconstrained
Hoax8(0.25) vs Abjad Medieval Latin across all 70 Ranks 31..100 parent stems:
  1. Unique Lev==1 children per parent (mean, median) & token-to-type reuse ratio.
  2. Top-3 Child Concentration: share of a parent's Lev==1 child tokens absorbed
     by its top-3 most frequent children.
  3. Zero-Leakage Odd->Even Child-Table Coverage: fraction of Even-folio Lev==1
     child TOKENS whose exact child form ALREADY appeared in Odd folios!
  4. S3 (Lev>2) Type-Token Ratio & Cross-Folio Reuse.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev
from exp770_770exp_milestone_length_matched_abjad_latin_and_lev1_control import to_abjad
from exp782_calibrated_hoax8_local_mutation_mixing_fraction_alpha import generate_hoax8_alpha


def audit_branching(docs_lines: list[tuple[str, list[list[str]]]], label: str) -> dict:
    all_cnt = Counter(w for _, lns in docs_lines for ln in lns for w in ln if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = [w for w, _ in all_cnt.most_common(100) if w not in top30]

    # Map each S2 (Lev==1) stem to its highest-frequency R31..100 parent
    child_to_parent = {}
    for s in all_cnt:
        if s in top100 or len(s) < 3:
            continue
        ps = [t for t in r31_100 if lev(s, t) == 1]
        if ps:
            child_to_parent[s] = max(ps, key=lambda x: all_cnt[x])

    # Collect Odd vs Even folio child counts per parent & global child counts
    odd_children = defaultdict(Counter)
    even_children = defaultdict(Counter)
    all_children = defaultdict(Counter)
    child_folios = defaultdict(set)

    for fi, (_, lns) in enumerate(docs_lines):
        is_odd = (fi % 2 == 0)
        for ln in lns:
            for w in ln:
                if w in child_to_parent:
                    p = child_to_parent[w]
                    all_children[p][w] += 1
                    child_folios[w].add(fi)
                    if is_odd:
                        odd_children[p][w] += 1
                    else:
                        even_children[p][w] += 1

    branch_counts = []
    top3_shares = []
    tok_per_type = []
    for p in r31_100:
        cc = all_children[p]
        if not cc:
            continue
        branch_counts.append(len(cc))
        tot = sum(cc.values())
        top3 = sum(v for _, v in cc.most_common(3))
        top3_shares.append(100.0 * top3 / tot)
        tok_per_type.append(tot / len(cc))

    # Zero-leakage Odd->Even child token coverage
    ev_cov = ev_tot = 0
    for p in r31_100:
        o_set = set(odd_children[p].keys())
        for ch, cnt in even_children[p].items():
            ev_tot += cnt
            if ch in o_set:
                ev_cov += cnt
    oe_child_cov_pct = 100.0 * ev_cov / max(ev_tot, 1)

    # Cross-folio child reuse (df >= 2)
    n_child_types = len(child_to_parent)
    n_df2 = sum(1 for ch in child_to_parent if len(child_folios[ch]) >= 2)
    df2_pct = 100.0 * n_df2 / max(n_child_types, 1)

    out = {
        "vocab_V": len(all_cnt),
        "n_s2_lev1_types": n_child_types,
        "mean_children_per_parent": round(float(np.mean(branch_counts)), 2),
        "median_children_per_parent": round(float(np.median(branch_counts)), 1),
        "mean_tok_per_child_type": round(float(np.mean(tok_per_type)), 2),
        "top3_child_token_share_pct": round(float(np.mean(top3_shares)), 1),
        "odd_to_even_child_token_cov_pct": round(oe_child_cov_pct, 1),
        "cross_folio_df2_child_types_pct": round(df2_pct, 1),
        "_branch_list": branch_counts,
    }
    print(
        f"  [{label:11s}] V={out['vocab_V']:4d} | S2_L1_types={out['n_s2_lev1_types']:4d} | "
        f"Child/Parent={out['mean_children_per_parent']:5.2f} (med {out['median_children_per_parent']:4.1f}) | "
        f"Top3={out['top3_child_token_share_pct']:4.1f}% | O->E ChildCov={out['odd_to_even_child_token_cov_pct']:4.1f}% | "
        f"df>=2={out['cross_folio_df2_child_types_pct']:4.1f}%"
    )
    return out


def run_exp785() -> dict:
    print("=== Exp785 (785-Exp Milestone Solid 1): Closed Mutational Branching Factor (MS 408 vs Hoax8 vs Latin) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lines = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    valid_fols = [f for f in sorted(fol_lines.keys()) if len(fol_lines[f]) >= 6 and sum(len(l) for l in fol_lines[f]) >= 40]
    ms_docs = [(fol_sec[f], fol_lines[f]) for f in valid_fols]
    hoax8_docs = generate_hoax8_alpha(ms_docs, alpha=0.25, seed=785)

    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_ws = [to_abjad(w) for w in lat_json["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and to_abjad(w)]
    apicius_ws = [to_abjad(w) for w in lat_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha() and to_abjad(w)]
    celsus_ws = [to_abjad(w) for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and to_abjad(w)]
    lat_docs = []
    for sec, ws in [("Macer", macer_ws), ("Apicius", apicius_ws), ("Celsus", celsus_ws)]:
        for i in range(0, min(len(ws) - 160, 50 * 160), 160):
            blk = ws[i : i + 160]
            lns = [blk[j : j + 8] for j in range(0, len(blk), 8)]
            lat_docs.append((sec, lns))

    ms_r = audit_branching(ms_docs, "MS 408")
    h8_r = audit_branching(hoax8_docs, "Hoax8(0.25)")
    lt_r = audit_branching(lat_docs, "Abjad Latin")

    # Mann-Whitney U on per-parent branching factor: MS 408 vs Hoax8
    p_ms_vs_h8 = float(mannwhitneyu(ms_r["_branch_list"], h8_r["_branch_list"], alternative="less").pvalue)
    print(f"  Branching MS 408 < Hoax8(0.25): MW p = {p_ms_vs_h8:.2e}")

    for d in (ms_r, h8_r, lt_r):
        del d["_branch_list"]

    res = {
        "experiment": "Exp785_785Exp_Milestone_Closed_Mutational_Branching_Factor_V2441",
        "ms408": ms_r,
        "hoax8_025": h8_r,
        "abjad_latin": lt_r,
        "mw_p_ms_less_than_hoax8": p_ms_vs_h8,
    }
    out_p = ROOT / "results/exp785_785exp_milestone_closed_mutational_branching_factor_v2441.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp785()
