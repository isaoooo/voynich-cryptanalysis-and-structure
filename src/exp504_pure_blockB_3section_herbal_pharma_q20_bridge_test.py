#!/usr/bin/env python3
"""
Exp504: Pure Right-Half Content Nucleus (Block B) — Within-Folio Cohesion &
Herbal-A <-> Pharma Lf <-> Q20 3-Section Triangle Bridge Test!

Exp503 revealed an unambiguous [Left Grammar Block A] + [Right Content Block B]
asymmetry inside 2-block compounds (Block B has 2.24x wider vocab and +0.789b
higher folio IDF, p = 7.89e-35).
Here we test directly:
  1. Within-Folio Topic Cohesion (1,000x perm) across Herbal-A, Balneo, and Q20:
     Comparing Pure Right-Half (Block_B_Only on compounds) vs Left-Half (Block_A_Only)
     vs Full Rightmost Atomic Block (all tokens mapped to their final atomic DAG block).
  2. Pharma Lf (plant-part labels) <-> Herbal-A <-> Q20 3-Section Bridge:
     Does stripping Left Grammar Block A sharpen the exact overlap between Pharma Lf
     plant labels and Herbal-A / Q20 prose (both overall and strictly for rare/medium
     items, count 5..150)?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp492_vowel_neutralized_consonant_skeleton_cohesion_and_compression import _same_folio_cohesion
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp504_pure_blockB_3section_herbal_pharma_q20_bridge_test.json"


def run_exp504() -> dict:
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

    # Collect per-section folio streams for: Full Core, Block_A (left of compounds), Block_B (right of compounds), Rightmost_Atomic (all tokens)
    sec_core = defaultdict(lambda: defaultdict(list))
    sec_compA = defaultdict(lambda: defaultdict(list))
    sec_compB = defaultdict(lambda: defaultdict(list))
    sec_right = defaultdict(lambda: defaultdict(list))

    lf_core, lf_right = [], []

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        fn = _fnum(ln.folio)
        if ln.section == "P" and "Lf" in lt:
            for w in ws:
                pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
                blks = _split_atomic(pl, pos, cset)
                lf_core.append(pl)
                lf_right.append(blks[-1])
            continue
        if "P" not in lt or len(ws) < 3:
            continue
        sec = (
            "Herbal_A" if (ln.section == "H" and str(ln.language) == "A")
            else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        )
        if sec not in ("Herbal_A", "Balneo", "Q20"):
            continue
        for w in ws:
            pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
            blks = _split_atomic(pl, pos, cset)
            sec_core[sec][ln.folio].append(pl)
            sec_right[sec][ln.folio].append(blks[-1])
            if len(blks) >= 2:
                sec_compA[sec][ln.folio].append(blks[0])
                sec_compB[sec][ln.folio].append(blks[-1])

    # 1. Within-folio cohesion across all 3 sections: Block A vs Block B vs Rightmost Atomic
    cohesion = {}
    for idx, sec in enumerate(("Herbal_A", "Balneo", "Q20")):
        cohesion[sec] = {
            "Compound_Left_BlockA": _same_folio_cohesion(sec_compA[sec], n_perm=1000, seed=5040 + idx),
            "Compound_Right_BlockB": _same_folio_cohesion(sec_compB[sec], n_perm=1000, seed=5050 + idx),
            "All_Rightmost_Atomic": _same_folio_cohesion(sec_right[sec], n_perm=1000, seed=5060 + idx),
        }

    # 2. 3-Section Triangle Bridge (Pharma Lf <-> Herbal-A <-> Q20)
    def _bridge_stats(lf_toks: list[str], ha_dict: dict, q20_dict: dict) -> dict:
        ha_cnt = Counter(w for ws in ha_dict.values() for w in ws)
        q20_cnt = Counter(w for ws in q20_dict.values() for w in ws)
        lf_set = set(lf_toks)
        in_ha = sum(1 for w in lf_toks if ha_cnt[w] >= 1) / max(len(lf_toks), 1) * 100.0
        in_q20 = sum(1 for w in lf_toks if q20_cnt[w] >= 1) / max(len(lf_toks), 1) * 100.0
        in_both = sum(1 for w in lf_toks if ha_cnt[w] >= 1 and q20_cnt[w] >= 1) / max(len(lf_toks), 1) * 100.0
        # Rare/medium shared types (total prose count 5..150)
        tot_cnt = ha_cnt + q20_cnt
        med_lf = {w for w in lf_set if 5 <= tot_cnt[w] <= 150}
        med_tri = {w for w in med_lf if ha_cnt[w] >= 1 and q20_cnt[w] >= 1}
        return {
            "lf_in_herbalA_pct": round(in_ha, 2),
            "lf_in_q20_pct": round(in_q20, 2),
            "lf_in_both_herbalA_and_q20_pct": round(in_both, 2),
            "n_med_lf_types": len(med_lf),
            "n_med_triangle_types": len(med_tri),
            "med_triangle_share_pct": round(len(med_tri) / max(len(med_lf), 1) * 100.0, 2),
        }

    bridge = {
        "Dual_Peeled_Core": _bridge_stats(lf_core, sec_core["Herbal_A"], sec_core["Q20"]),
        "Rightmost_Atomic_BlockB": _bridge_stats(lf_right, sec_right["Herbal_A"], sec_right["Q20"]),
    }

    out = {
        "experiment": "Exp504",
        "within_folio_cohesion": cohesion,
        "three_section_triangle_bridge": bridge,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp504 (Pure Block B Cohesion & 3-Section Bridge) saved to {OUT_JSON}")
    for sec in ("Herbal_A", "Balneo", "Q20"):
        c = cohesion[sec]
        print(f"  {sec:8s}: BlockA={c['Compound_Left_BlockA']['lift']:.2f}x (p={c['Compound_Left_BlockA']['perm_p']}) vs BlockB={c['Compound_Right_BlockB']['lift']:.2f}x (p={c['Compound_Right_BlockB']['perm_p']}) | AllRight={c['All_Rightmost_Atomic']['lift']:.2f}x")
    b_c = bridge["Dual_Peeled_Core"]
    b_r = bridge["Rightmost_Atomic_BlockB"]
    print(f"  Pharma Lf -> Both Herbal-A & Q20: Core={b_c['lf_in_both_herbalA_and_q20_pct']}% -> BlockB={b_r['lf_in_both_herbalA_and_q20_pct']}% | Med Triangle: {b_c['med_triangle_share_pct']}% -> {b_r['med_triangle_share_pct']}%")
    return out


if __name__ == "__main__":
    run_exp504()
