#!/usr/bin/env python3
"""
Exp510: Cross-Section Domain Map of MS 408's 68 Standalone-Universal Core Roots!

Takes the exact 68 STANDALONE_UNIVERSAL atomic blocks identified in Exp509 and maps
each root's enrichment across all 6 codex domains (Herbal-A, Balneo, Q20, Pharma Lf,
Pharma Lc, Zodiac Lz), classifying them into domain specialists vs codex-universal
roots, and testing Blind Odd -> Even replication of Herbal-A, Balneo, and Q20 shares!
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
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp510_68_standalone_roots_cross_section_and_domain_map.json"


def run_exp510() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Learn DAG strictly on Odd folios
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    # Identify exact 68 STANDALONE_UNIVERSAL blocks from Top-97 (same definition as Exp509)
    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    dom_cnt = defaultdict(Counter)
    dom_tot = Counter()
    odd_dom = defaultdict(Counter)
    even_dom = defaultdict(Counter)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        fn = _fnum(ln.folio)
        if ln.section == "P" and "Lf" in lt:
            dom = "Pharma_Lf"
        elif ln.section == "P" and "Lc" in lt:
            dom = "Pharma_Lc"
        elif ln.section == "Z" and "Lz" in lt:
            dom = "Zodiac_Lz"
        elif "P" in lt and len(ws) >= 3:
            if ln.section == "H" and str(ln.language) == "A":
                dom = "Herbal_A"
            elif 75 <= fn <= 84:
                dom = "Balneo"
            elif 103 <= fn <= 116:
                dom = "Q20"
            else:
                dom = "Other_Prose"
        else:
            continue

        is_prose = dom in ("Herbal_A", "Balneo", "Q20", "Other_Prose")
        is_odd = (fn % 2 == 1)
        for w in ws:
            pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
            blks = _split_atomic(pl, pos, cset)
            for bi, b in enumerate(blks):
                dom_cnt[dom][b] += 1
                dom_tot[dom] += 1
                if is_prose:
                    tot_blk[b] += 1
                    r_lbl = "STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")
                    role_cnt[b][r_lbl] += 1
                    if dom in ("Herbal_A", "Balneo", "Q20"):
                        if is_odd:
                            odd_dom[b][dom] += 1
                        else:
                            even_dom[b][dom] += 1

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = [
        b for b in top97
        if role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50
    ]

    # Classify each of the 68 roots by relative enrichment across prose sections
    tot_prose_3 = sum(dom_tot[d] for d in ("Herbal_A", "Balneo", "Q20"))
    base_rates = {d: dom_tot[d] / max(tot_prose_3, 1) for d in ("Herbal_A", "Balneo", "Q20")}

    cat_counts = Counter()
    cat_examples = defaultdict(list)
    o_vecs = {d: [] for d in ("Herbal_A", "Balneo", "Q20")}
    e_vecs = {d: [] for d in ("Herbal_A", "Balneo", "Q20")}
    root_rows = []

    for b in roots68:
        c3 = {d: dom_cnt[d][b] for d in ("Herbal_A", "Balneo", "Q20")}
        s3 = max(sum(c3.values()), 1)
        enrich = {d: (c3[d] / s3) / max(base_rates[d], 1e-9) for d in ("Herbal_A", "Balneo", "Q20")}
        best_d = max(enrich, key=enrich.get)
        if enrich[best_d] >= 1.50:
            cat = f"{best_d}_Specialist"
        else:
            cat = "Codex_Universal"
        cat_counts[cat] += 1
        cat_examples[cat].append(b)

        # Odd vs Even shares
        so = max(sum(odd_dom[b].values()), 1)
        se = max(sum(even_dom[b].values()), 1)
        for d in ("Herbal_A", "Balneo", "Q20"):
            o_vecs[d].append(odd_dom[b][d] / so)
            e_vecs[d].append(even_dom[b][d] / se)

        root_rows.append({
            "root": b,
            "prose_count": int(tot_blk[b]),
            "category": cat,
            "herbalA_enrich": round(enrich["Herbal_A"], 2),
            "balneo_enrich": round(enrich["Balneo"], 2),
            "q20_enrich": round(enrich["Q20"], 2),
            "pharma_lf_count": int(dom_cnt["Pharma_Lf"][b]),
            "zodiac_lz_count": int(dom_cnt["Zodiac_Lz"][b]),
        })

    rep = {}
    for d in ("Herbal_A", "Balneo", "Q20"):
        rv, pv = spearmanr(o_vecs[d], e_vecs[d])
        rep[d] = {
            "spearman_r": round(float(rv), 4),
            "p_value": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5),
        }

    out = {
        "experiment": "Exp510",
        "n_standalone_roots": len(roots68),
        "category_counts": dict(cat_counts),
        "category_top6_examples": {k: v[:6] for k, v in cat_examples.items()},
        "blind_odd_even_domain_share_replication": rep,
        "top20_roots_atlas": root_rows[:20],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp510 (68 Standalone Roots Cross-Section Map) saved to {OUT_JSON}")
    print(f"  Categories: {dict(cat_counts)}")
    for d in ("Herbal_A", "Balneo", "Q20"):
        print(f"  Blind Odd->Even {d:8s} share: r={rep[d]['spearman_r']:+.4f} (p={rep[d]['p_value']}) | ex={cat_examples.get(d + '_Specialist', [])[:5]}")
    return out


if __name__ == "__main__":
    run_exp510()
