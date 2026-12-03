#!/usr/bin/env python3
"""
Exp252: Strictly Within-Currier-B `Balneological <-> Starred Recipes` Liquid/Water Bridge Crib Audit —
Controlling 100% for Currier A/B Dialect!

If MS 408 encodes medieval medical/balneological prose, roots referring to water, liquids,
heating, vessels, or bathing (`aqua`, `balneum`, `calidus`, `lavare`, etc.) should be:
  1. Enriched in **Balneological (B)** relative to **Herbal-B (H, Currier B)** — controlling
     100% for Currier dialect!
  2. Blindly replicated from **Odd Folios -> Even Folios** inside Currier B!
  3. Simultaneously active as high-frequency bridge roots in **Quire 20 Starred Recipes (S)**!

Exp252 runs this strict within-Currier-B Odd->Even blind replication test across all shared
Stage-2 roots (n >= 10 in Currier B), and catalogs the Top-15 blindly replicated
`Balneo + Recipes` bridge roots (0 unproven plaintext words claimed).
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp252_balneo_recipes_liquid_bridge_cribs.json"


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def run_exp252() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Strictly within Currier B: Balneo (B), Herbal-B (H), Starred Recipes (S)
    c_bal_odd, c_bal_even = Counter(), Counter()
    c_hb_odd, c_hb_even = Counter(), Counter()
    c_rec_odd, c_rec_even = Counter(), Counter()
    c_curB_all = Counter()

    for ln in lines_obj:
        if ln.locus_class != "P" or ln.language != "B":
            continue
        is_odd = (_fnum(ln.folio) % 2 == 1)
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        for w in toks:
            c = _peel_voynich_core(w)
            if len(c) < 2:
                continue
            s2 = _skeletonize_core(c, sub_map, True)
            c_curB_all[s2] += 1
            if ln.section == "B":
                (c_bal_odd if is_odd else c_bal_even)[s2] += 1
            elif ln.section == "H":
                (c_hb_odd if is_odd else c_hb_even)[s2] += 1
            elif ln.section == "S":
                (c_rec_odd if is_odd else c_rec_even)[s2] += 1

    t_bo, t_be = max(sum(c_bal_odd.values()), 1), max(sum(c_bal_even.values()), 1)
    t_ho, t_he = max(sum(c_hb_odd.values()), 1), max(sum(c_hb_even.values()), 1)
    t_ro, t_re = max(sum(c_rec_odd.values()), 1), max(sum(c_rec_even.values()), 1)

    # Evaluate all Currier-B Stage-2 roots with >= 15 total Currier-B occurrences
    vocab = sorted([w for w, n in c_curB_all.items() if n >= 15], key=lambda w: -c_curB_all[w])

    def _log_odds(c1, t1, c2, t2):
        p1 = (c1 + 0.5) / (t1 + 1.0)
        p2 = (c2 + 0.5) / (t2 + 1.0)
        return math.log2(p1 / p2)

    # 1. Blind Odd -> Even replication of Balneo vs Herbal-B log-odds (strictly within Currier B!)
    lo_bh_odd = [_log_odds(c_bal_odd[w], t_bo, c_hb_odd[w], t_ho) for w in vocab]
    lo_bh_even = [_log_odds(c_bal_even[w], t_be, c_hb_even[w], t_he) for w in vocab]
    r_bh, p_bh = spearmanr(lo_bh_odd, lo_bh_even)

    # 2. Blind Odd -> Even replication of Recipes vs Herbal-B log-odds (within Currier B!)
    lo_rh_odd = [_log_odds(c_rec_odd[w], t_ro, c_hb_odd[w], t_ho) for w in vocab]
    lo_rh_even = [_log_odds(c_rec_even[w], t_re, c_hb_even[w], t_he) for w in vocab]
    r_rh, p_rh = spearmanr(lo_rh_odd, lo_rh_even)

    # 3. Cross-Section Correlation: Do Balneo-enriched roots ALSO enrich in Recipes (relative to Herbal-B)?
    # Evaluate cross-split (Balneo-Odd vs Recipes-Even) to guarantee zero shared-folio leakage!
    r_br_cross, p_br_cross = spearmanr(lo_bh_odd, lo_rh_even)

    # Top-15 blindly replicated Balneo+Recipes bridge roots (positive log-odds in BOTH Balneo Odd/Even & Recipes)
    bridge_cands = []
    for i, w in enumerate(vocab):
        bal_min = min(lo_bh_odd[i], lo_bh_even[i])
        rec_min = min(lo_rh_odd[i], lo_rh_even[i])
        if bal_min > 0.2 and rec_min > 0.0 and (c_bal_odd[w] + c_bal_even[w]) >= 10 and (c_rec_odd[w] + c_rec_even[w]) >= 10:
            bridge_cands.append({
                "stage2_root": w,
                "balneo_count": int(c_bal_odd[w] + c_bal_even[w]),
                "recipes_count": int(c_rec_odd[w] + c_rec_even[w]),
                "herbalB_count": int(c_hb_odd[w] + c_hb_even[w]),
                "balneo_vs_herbalB_odd_lo": round(lo_bh_odd[i], 2),
                "balneo_vs_herbalB_even_lo": round(lo_bh_even[i], 2),
                "recipes_vs_herbalB_lo": round(0.5 * (lo_rh_odd[i] + lo_rh_even[i]), 2),
                "bridge_score": round(bal_min + rec_min, 2),
                "claimed_plaintext_word": "NONE_UNPROVEN",
            })
    bridge_cands.sort(key=lambda x: -x["bridge_score"])

    res = {
        "experiment": "Exp252_Within_CurrierB_Balneo_Recipes_Liquid_Bridge_Audit",
        "n_currierB_roots_ge15": len(vocab),
        "blind_odd_even_replication_within_currierB": {
            "Balneo_vs_HerbalB_r": round(float(r_bh), 4),
            "Balneo_vs_HerbalB_p": float(f"{p_bh:.3e}"),
            "Recipes_vs_HerbalB_r": round(float(r_rh), 4),
            "Recipes_vs_HerbalB_p": float(f"{p_rh:.3e}"),
            "CrossSplit_BalneoOdd_vs_RecipesEven_r": round(float(r_br_cross), 4),
            "CrossSplit_BalneoOdd_vs_RecipesEven_p": float(f"{p_br_cross:.3e}"),
        },
        "n_replicated_balneo_recipes_bridges": len(bridge_cands),
        "top15_balneo_recipes_bridge_roots": bridge_cands[:15],
        "headline_metrics": {
            "n_currierB_roots_ge15": len(vocab),
            "balneo_vs_herbalB_odd_even_r": round(float(r_bh), 4),
            "balneo_vs_herbalB_odd_even_p": float(f"{p_bh:.3e}"),
            "recipes_vs_herbalB_odd_even_r": round(float(r_rh), 4),
            "recipes_vs_herbalB_odd_even_p": float(f"{p_rh:.3e}"),
            "cross_split_balneo_recipes_r": round(float(r_br_cross), 4),
            "cross_split_balneo_recipes_p": float(f"{p_br_cross:.3e}"),
            "n_replicated_bridges": len(bridge_cands),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp252 Within-Currier-B (n={len(vocab)} Stage-2 roots >= 15):")
    print(f"  Blind Odd->Even Balneo vs Herbal-B:  r={r_bh:+.4f} (p={p_bh:.2e})")
    print(f"  Blind Odd->Even Recipes vs Herbal-B: r={r_rh:+.4f} (p={p_rh:.2e})")
    print(f"  Cross-Split Balneo(Odd) vs Recipes(Even): r={r_br_cross:+.4f} (p={p_br_cross:.2e})")
    print(f"  Replicated Balneo+Recipes bridge roots: {len(bridge_cands)} | Top-5:", [(x["stage2_root"], x["balneo_count"], x["recipes_count"], x["bridge_score"]) for x in bridge_cands[:5]])
    return res


if __name__ == "__main__":
    run_exp252()
