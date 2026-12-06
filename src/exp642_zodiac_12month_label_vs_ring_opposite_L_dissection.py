#!/usr/bin/env python3
"""
Exp642: Zodiac 12-Month Same-Folio `Lz` Labels vs `@RC` Rings Dissection — Why Do Labels (`r=+0.59`)
and Circular Rings (`r=-0.68`) Move in Opposite `-l` Liquid Directions Across the 12 Months?

Prior-check context (src/check_prior_experiments.py):
  - Directly dissects Exp638's opposite 12-month `-l` liquid trends on the 12 Hand-4 Zodiac folios:
    `Lz` Labels climb in `-l` (Pre 41.5% -> Post 68.8%, r=+0.591, p=0.043), while `@RC` Rings
    drop in `-l` (Pre 61.2% -> Post 47.5%, r=-0.676, p=0.016).
  - Tests:
      1. Direct 12-folio correlation between `Lz -l%` and `RC -l%` on the exact same folio.
      2. Concentric layer split (following Exp589): Outer vs Inner Nymphs and Outer vs Inner Rings
         to test whether the opposite trends hold across concentric wheel layers!
      3. Same-folio liquid stem overlap & complementary `-l <-> -r` stem exchange between `Lz` and
         `@RC` on the same folio!
      4. Confound check: correlation of `-l%` with per-folio token count and mean word length.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp577_zodiac_solstice_edy_single_scribe4_foldout_and_cyclic_calendar_audit import ZODIAC_12, ZMAP

OUT_JSON = ROOT / "results" / "exp642_zodiac_12month_label_vs_ring_opposite_L_dissection.json"
LIQUIDS = ["al", "ol", "ar", "or"]


def _liq(w: str):
    for s in LIQUIDS:
        if w.endswith(s) and len(w) > 2:
            return w[:-2], s
    return None, None


def run_exp642() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Group lines per folio by locus_type order (outer vs inner)
    fol_lz_lines = defaultdict(list)
    fol_rc_lines = defaultdict(list)

    for ln in lines_obj:
        if ln.folio not in ZMAP:
            continue
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if "L" in lt and lt.endswith("Lz"):
            fol_lz_lines[ln.folio].append(ws)
        elif ("R" in lt or "C" in lt) and "L" not in lt:
            fol_rc_lines[ln.folio].append(ws)

    # Split each folio's Lz and RC into first-half (Outer/Early) vs second-half (Inner/Late)
    layers = defaultdict(lambda: {"Pre": Counter(), "Post": Counter(), "months": []})
    lz_l_vec, rc_l_vec, lz_len_vec, rc_len_vec, lz_n_vec, rc_n_vec = [], [], [], [], [], []

    same_folio_exchanges = []
    same_folio_same_stem_same_coda = 0
    same_folio_same_stem_opp_coda = 0

    for m, fol, sign, phase, _ in ZODIAC_12:
        lz_lns = fol_lz_lines[fol]
        rc_lns = fol_rc_lines[fol]
        lz_all = [w for ws in lz_lns for w in ws]
        rc_all = [w for ws in rc_lns for w in ws]

        # Concentric halves
        m_lz = max(len(lz_lns) // 2, 1)
        m_rc = max(len(rc_lns) // 2, 1)
        layer_ws = {
            "Lz_OuterHalf": [w for ws in lz_lns[:m_lz] for w in ws],
            "Lz_InnerHalf": [w for ws in lz_lns[m_lz:] for w in ws],
            "RC_OuterHalf": [w for ws in rc_lns[:m_rc] for w in ws],
            "RC_InnerHalf": [w for ws in rc_lns[m_rc:] for w in ws],
        }
        for lname, ws in layer_ws.items():
            c_l = sum(1 for w in ws if _liq(w)[1] in ("al", "ol"))
            c_r = sum(1 for w in ws if _liq(w)[1] in ("ar", "or"))
            layers[lname][phase]["L"] += c_l
            layers[lname][phase]["R"] += c_r
            if c_l + c_r > 0:
                layers[lname]["months"].append((m, 100.0 * c_l / (c_l + c_r)))

        # Same-folio L% and confound vectors
        lzl = sum(1 for w in lz_all if _liq(w)[1] in ("al", "ol"))
        lzr = sum(1 for w in lz_all if _liq(w)[1] in ("ar", "or"))
        rcl = sum(1 for w in rc_all if _liq(w)[1] in ("al", "ol"))
        rcr = sum(1 for w in rc_all if _liq(w)[1] in ("ar", "or"))
        lz_l_vec.append(100.0 * lzl / max(lzl + lzr, 1))
        rc_l_vec.append(100.0 * rcl / max(rcl + rcr, 1))
        lz_len_vec.append(float(np.mean([len(w) for w in lz_all])) if lz_all else 0.0)
        rc_len_vec.append(float(np.mean([len(w) for w in rc_all])) if rc_all else 0.0)
        lz_n_vec.append(len(lz_all))
        rc_n_vec.append(len(rc_all))

        # Same-folio stem overlap between Lz liquid words and RC liquid words
        lz_st = defaultdict(set)
        rc_st = defaultdict(set)
        for w in lz_all:
            st, s = _liq(w)
            if st and len(st) >= 2:
                lz_st[st].add(s)
        for w in rc_all:
            st, s = _liq(w)
            if st and len(st) >= 2:
                rc_st[st].add(s)
        for st in sorted(set(lz_st) & set(rc_st)):
            c_lz = {"L" if s in ("al", "ol") else "R" for s in lz_st[st]}
            c_rc = {"L" if s in ("al", "ol") else "R" for s in rc_st[st]}
            same_c = bool(c_lz & c_rc)
            opp_c = bool((c_lz - c_rc) or (c_rc - c_lz))
            if same_c and not opp_c:
                same_folio_same_stem_same_coda += 1
            elif opp_c:
                same_folio_same_stem_opp_coda += 1
            same_folio_exchanges.append({
                "folio": fol, "sign": sign, "phase": phase, "stem": st,
                "Lz_sufs": sorted(lz_st[st]), "RC_sufs": sorted(rc_st[st]),
            })

    r_lz_rc, p_lz_rc = spearmanr(lz_l_vec, rc_l_vec)
    r_lz_len, p_lz_len = spearmanr(lz_l_vec, lz_len_vec)
    r_rc_len, p_rc_len = spearmanr(rc_l_vec, rc_len_vec)
    r_lz_n, p_lz_n = spearmanr(lz_l_vec, lz_n_vec)
    r_rc_n, p_rc_n = spearmanr(rc_l_vec, rc_n_vec)

    layer_summary = {}
    for lname, d in sorted(layers.items()):
        pr_l, pr_r = d["Pre"]["L"], d["Pre"]["R"]
        po_l, po_r = d["Post"]["L"], d["Post"]["R"]
        orv, fp = fisher_exact([[po_l, po_r], [pr_l, pr_r]])
        ms = [x[0] for x in d["months"]]
        vs = [x[1] for x in d["months"]]
        rm, pm = spearmanr(ms, vs) if len(ms) >= 5 else (0.0, 1.0)
        layer_summary[lname] = {
            "pre_L_pct": round(100.0 * pr_l / max(pr_l + pr_r, 1), 2),
            "post_L_pct": round(100.0 * po_l / max(po_l + po_r, 1), 2),
            "post_vs_pre_or": round(float(orv), 3),
            "post_vs_pre_p": float(f"{fp:.3e}"),
            "month_1to12_r": round(float(rm), 4),
            "month_1to12_p": float(f"{pm:.3e}"),
        }

    out = {
        "experiment": "Exp642: Zodiac 12-Month Same-Folio `Lz` vs `@RC` Opposite `-l` Dissection (Concentric Layers, Stem Exchange & Confounds)",
        "direct_12folio_Lz_vs_RC_L_correlation": {
            "spearman_r": round(float(r_lz_rc), 4),
            "spearman_p": float(f"{p_lz_rc:.3e}"),
        },
        "concentric_layer_breakdown": layer_summary,
        "same_folio_liquid_stem_overlap": {
            "n_shared_stem_folio_hits": len(same_folio_exchanges),
            "same_coda_hits": same_folio_same_stem_same_coda,
            "opposite_coda_hits": same_folio_same_stem_opp_coda,
            "examples": same_folio_exchanges[:15],
        },
        "confound_controls": {
            "Lz_L_vs_mean_word_len": {"r": round(float(r_lz_len), 4), "p": float(f"{p_lz_len:.3e}")},
            "RC_L_vs_mean_word_len": {"r": round(float(r_rc_len), 4), "p": float(f"{p_rc_len:.3e}")},
            "Lz_L_vs_token_count": {"r": round(float(r_lz_n), 4), "p": float(f"{p_lz_n:.3e}")},
            "RC_L_vs_token_count": {"r": round(float(r_rc_n), 4), "p": float(f"{p_rc_n:.3e}")},
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp642()
