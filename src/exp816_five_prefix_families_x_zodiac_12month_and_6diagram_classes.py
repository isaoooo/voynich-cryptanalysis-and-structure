#!/usr/bin/env python3
"""
Exp816 (Solid 2 — Track A): Complete 5-Prefix Family (ot-, ok-, ch-, sh-, qo-)
x Zodiac 12-Month Solar Declination x 6 Diagram Classes x 5 Prose Sections Map
==============================================================================
Exp813 revealed that ot-/ok- alone tracks Zodiac 12-month Solar Declination
(p=0.042) while dissociating Pharma prose (78.6% ok-) from Herbal_A (52.4% ot-).

Here we build the complete, unified functional map of ALL 5 major MS 408
prefix families (ot-, ok-, ch-, sh-, qo-) across:
  1. Zodiac 12-Month Solar Declination (@Lz): Both prefix token share AND
     within-prefix D1(V:a)% vs 12-month Astronomical Solar Declination.
  2. All 6 Physical Diagram Label Classes (@Lc, @Lf, @Lz, @Ls, @Lt, @Ln):
     5-prefix contingency chi2, Cramer's V, and dominant prefix per class.
  3. All 5 Prose Sections (Herbal_A, Pharma, Herbal_B, Balneo, Stars):
     5-prefix contingency chi2, Cramer's V, and section-specific specialization.
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4 import classify_va_ve
from exp813_universal_otv_okv_paradigm_12month_solar_and_6label_test import ZODIAC_DECL

PREF5 = ("ot", "ok", "ch", "sh", "qo")


def get_pref5(w: str) -> str | None:
    for p in PREF5:
        if w.startswith(p) and len(w) > len(p):
            return p
    return None


def cramers_v(chi2_val: float, n: int, r: int, c: int) -> float:
    return math.sqrt(chi2_val / max(n * min(r - 1, c - 1), 1))


def run_exp816() -> dict:
    print("=== Exp816 (Solid 2 — Track A): 5-Prefix Family x Zodiac 12m x 6 Labels x 5 Prose Map ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_pref_cnt = defaultdict(Counter)
    zod_pref_va = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    lbl_pref = defaultdict(Counter)
    sec_pref = defaultdict(Counter)

    for r in lines:
        if not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        for t in r.tokens:
            w = t.word
            p = get_pref5(w)
            if not p:
                continue
            cls = classify_va_ve(w)
            if r.locus_type.endswith("Lz") and r.folio in ZODIAC_DECL:
                zod_pref_cnt[r.folio][p] += 1
                if cls:
                    zod_pref_va[p][r.folio][0 if cls == "A" else 1] += 1
            if r.locus_class == "L" and lc in ("Lc", "Lf", "Lz", "Ls", "Lt", "Ln"):
                lbl_pref[lc][p] += 1
            if r.locus_class == "P" and sec in ("Herbal_A", "Pharma", "Herbal_B", "Balneo", "Stars"):
                sec_pref[sec][p] += 1

    # 1. Zodiac 12-Month Solar Declination by Prefix Family
    print("  1. Zodiac @Lz 12-Month Solar Declination by 5 Prefix Families:")
    zod_res = {}
    for p in PREF5:
        decls_s, shares = [], []
        for fol, d in ZODIAC_DECL.items():
            tot = sum(zod_pref_cnt[fol].values())
            if tot > 0:
                decls_s.append(d)
                shares.append(100.0 * zod_pref_cnt[fol][p] / tot)
        rs, ps = spearmanr(decls_s, shares)

        decls_v, vas = [], []
        for fol, d in ZODIAC_DECL.items():
            na, ne = zod_pref_va[p][fol]
            if na + ne >= 2:
                decls_v.append(d)
                vas.append(100.0 * na / (na + ne))
        if len(decls_v) >= 6:
            rv, pv = spearmanr(decls_v, vas)
        else:
            rv, pv = 0.0, 1.0
        zod_res[p] = {
            "share_vs_decl_r": round(float(rs), 4) if not math.isnan(rs) else 0.0,
            "share_vs_decl_p": float(ps) if not math.isnan(ps) else 1.0,
            "va_n_folios": len(decls_v),
            "va_vs_decl_r": round(float(rv), 4) if not math.isnan(rv) else 0.0,
            "va_vs_decl_p": float(pv) if not math.isnan(pv) else 1.0,
        }
        print(
            f"     {p:2s}- | Share vs Decl: r={zod_res[p]['share_vs_decl_r']:+.3f} (p={zod_res[p]['share_vs_decl_p']:.3f}) | "
            f"Internal V:a vs Decl (n={len(decls_v):2d}): r={zod_res[p]['va_vs_decl_r']:+.3f} (p={zod_res[p]['va_vs_decl_p']:.4f})"
        )

    # 2. 6 Diagram Label Classes x 5 Prefixes
    lbl_order = ["Lc", "Lf", "Lz", "Ls", "Lt", "Ln"]
    lbl_mat = [[lbl_pref[lc][p] for p in PREF5] for lc in lbl_order]
    chi2_l, p_l, _, _ = chi2_contingency(lbl_mat)
    n_l = sum(sum(row) for row in lbl_mat)
    v_l = cramers_v(chi2_l, n_l, len(lbl_order), len(PREF5))
    print(f"  2. 6 Diagram Label Classes x 5 Prefixes (n={n_l}, chi2={chi2_l:.2f}, p={p_l:.2e}, V={v_l:.3f}):")
    lbl_profiles = {}
    for lc in lbl_order:
        tot = max(sum(lbl_pref[lc].values()), 1)
        prof = {p: round(100.0 * lbl_pref[lc][p] / tot, 1) for p in PREF5}
        lbl_profiles[lc] = prof
        print(f"     @{lc} (n={sum(lbl_pref[lc].values()):3d}): " + " | ".join(f"{p}={prof[p]:4.1f}%" for p in PREF5))

    # 3. 5 Prose Sections x 5 Prefixes
    sec_order = ["Herbal_A", "Pharma", "Herbal_B", "Balneo", "Stars"]
    sec_mat = [[sec_pref[s][p] for p in PREF5] for s in sec_order]
    chi2_s, p_s, _, _ = chi2_contingency(sec_mat)
    n_s = sum(sum(row) for row in sec_mat)
    v_s = cramers_v(chi2_s, n_s, len(sec_order), len(PREF5))
    print(f"  3. 5 Prose Sections x 5 Prefixes (n={n_s}, chi2={chi2_s:.2f}, p={p_s:.2e}, V={v_s:.3f}):")
    sec_profiles = {}
    for s in sec_order:
        tot = max(sum(sec_pref[s].values()), 1)
        prof = {p: round(100.0 * sec_pref[s][p] / tot, 1) for p in PREF5}
        sec_profiles[s] = prof
        print(f"     {s:9s} (n={sum(sec_pref[s].values()):4d}): " + " | ".join(f"{p}={prof[p]:4.1f}%" for p in PREF5))

    res = {
        "experiment": "Exp816_Five_Prefix_Families_x_Zodiac_12Month_and_6Diagram_Classes",
        "zodiac_12m_by_prefix": zod_res,
        "labels_6x5": {
            "n_tokens": n_l,
            "chi2": round(float(chi2_l), 2),
            "p": float(p_l),
            "cramers_v": round(v_l, 3),
            "profiles_pct": lbl_profiles,
        },
        "prose_5x5": {
            "n_tokens": n_s,
            "chi2": round(float(chi2_s), 2),
            "p": float(p_s),
            "cramers_v": round(v_s, 3),
            "profiles_pct": sec_profiles,
        },
    }
    out_p = ROOT / "results/exp816_five_prefix_families_x_zodiac_12month_and_6diagram_classes.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp816()
