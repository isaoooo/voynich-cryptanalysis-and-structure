#!/usr/bin/env python3
"""
Exp764 (Solid 1): Are Zodiac @Lz's Two BH-FDR Survivors — D1 (V:a/V:e) and
D6 (-edy/-ey) — Independent Seasonal Dials or One Single Winter -edy Surge?
===========================================================================
Exp763's 24-cell BH-FDR parameter census left ONLY 2/24 survivors, BOTH in
Zodiac @Lz: D1 V:a/V:e (r=+0.837, q=0.017) and D6 -edy/-ey (r=-0.925, q=0.034).
Because -edy is counted inside V:e, we remove 100% of -edy tokens and test:
  1. Zero-edy V:a vs pure (-ey/-ee) vs 0-param Solar Declination (12 months +
     12-fold jackknife + same-base Summer vs Winter Fisher OR).
  2. Pure -edy% (of all @Lz tokens) vs Solar Declination.
  3. Pure (-ey/-ee)% (of non-edy @Lz tokens) vs Solar Declination.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp758_zodiac_lz_vs_cc_same_folio_stem_vowel_flip_audit import va_ve_base_and_tag


def run_exp764() -> dict:
    print("=== Exp764 (Solid 1): Zodiac @Lz Zero-edy Control — D1 (V:a/V:e) vs D6 (-edy/-ey) Independence ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_info = [
        ("f70v2", "Pisces", 0), ("f70v1", "Aries", 1), ("f71r", "Taurus", 2),
        ("f71v", "Gemini", 3), ("f72r1", "Cancer", 4), ("f72r2", "Leo", 5),
        ("f72r3", "Virgo", 6), ("f72v3", "Libra", 7), ("f72v2", "Scorpio", 8),
        ("f72v1", "Sagittarius", 9), ("f73r", "Capricorn", 10), ("f73v", "Aquarius", 11),
    ]
    lz_by_fol = defaultdict(list)
    for r in lines:
        if r.locus_type.endswith("Lz"):
            lz_by_fol[r.folio].extend(t.word for t in r.tokens)

    decl = []
    va_zero_edy = []
    edy_share_all = []
    ey_share_nonedy = []
    va_share_all = []
    months = []

    hi_a_noedy = hi_e_noedy = lo_a_noedy = lo_e_noedy = 0
    base_hi = defaultdict(lambda: [0, 0])
    base_lo = defaultdict(lambda: [0, 0])

    for fol, sign, idx in zod_info:
        ecl = ((idx - 1) % 12) * 30.0 + 15.0
        d_val = float(23.44 * np.sin(np.deg2rad(ecl)))
        decl.append(d_val)
        ws = lz_by_fol[fol]
        n_tot = len(ws)
        n_edy = sum(1 for w in ws if "edy" in w)
        ws_noedy = [w for w in ws if "edy" not in w]
        na = sum(1 for w in ws_noedy if ("al" in w or "ar" in w or "aiin" in w or "ain" in w) and not ("ey" in w or "ee" in w))
        ne = sum(1 for w in ws_noedy if ("ey" in w or "ee" in w) and not ("al" in w or "ar" in w or "aiin" in w or "ain" in w))
        va_ne = 100.0 * na / max(na + ne, 1)
        edy_p = 100.0 * n_edy / max(n_tot, 1)
        ey_p = 100.0 * ne / max(len(ws_noedy), 1)
        va_all_p = 100.0 * na / max(n_tot, 1)

        va_zero_edy.append(va_ne)
        edy_share_all.append(edy_p)
        ey_share_nonedy.append(ey_p)
        va_share_all.append(va_all_p)

        bucket = base_hi if d_val > 0 else base_lo
        for w in ws_noedy:
            b, tg = va_ve_base_and_tag(w)
            if tg in ("A", "E"):
                bucket[b][0 if tg == "A" else 1] += 1
                if d_val > 0:
                    if tg == "A": hi_a_noedy += 1
                    else: hi_e_noedy += 1
                else:
                    if tg == "A": lo_a_noedy += 1
                    else: lo_e_noedy += 1

        months.append({
            "folio": fol, "sign": sign, "decl": round(d_val, 2),
            "n_tot": n_tot, "n_edy": n_edy, "na_noedy": na, "ne_noedy": ne,
            "va_zero_edy_pct": round(va_ne, 1), "edy_pct": round(edy_p, 1), "ey_nonedy_pct": round(ey_p, 1),
        })

    decl = np.array(decl)
    va_zero_edy = np.array(va_zero_edy)
    edy_share_all = np.array(edy_share_all)
    ey_share_nonedy = np.array(ey_share_nonedy)
    va_share_all = np.array(va_share_all)

    r_va_noedy, p_va_noedy = spearmanr(va_zero_edy, decl)
    r_edy, p_edy = spearmanr(edy_share_all, decl)
    r_ey_noedy, p_ey_noedy = spearmanr(ey_share_nonedy, decl)
    r_va_all, p_va_all = spearmanr(va_share_all, decl)

    # 12-fold jackknife on zero-edy V:a
    jk_sig = 0
    jk_min_r = 1.0
    for i in range(12):
        m = np.ones(12, dtype=bool)
        m[i] = False
        ri, pi = spearmanr(va_zero_edy[m], decl[m])
        if pi < 0.05:
            jk_sig += 1
        jk_min_r = min(jk_min_r, float(ri))

    or_noedy, p_or_noedy = fisher_exact([[hi_a_noedy, hi_e_noedy], [lo_a_noedy, lo_e_noedy]], alternative="greater")

    # Same-base Hi vs Lo strictly zero-edy
    sb_ha = sb_he = sb_la = sb_le = 0
    for b in set(base_hi.keys()) & set(base_lo.keys()):
        sb_ha += base_hi[b][0]; sb_he += base_hi[b][1]
        sb_la += base_lo[b][0]; sb_le += base_lo[b][1]
    or_sb_noedy, p_sb_noedy = fisher_exact([[sb_ha, sb_he], [sb_la, sb_le]], alternative="greater")

    print(f"  Zero-edy V:a/(V:a+ey/ee) vs Solar Decl: r={r_va_noedy:+.4f} (p={p_va_noedy:.4f}) | Jackknife: {jk_sig}/12 p<0.05 (min r={jk_min_r:+.3f})")
    print(f"  Zero-edy Hi vs Lo: All OR={or_noedy:.2f} (p={p_or_noedy:.2e}) | Same-Base OR={or_sb_noedy:.2f} (p={p_sb_noedy:.2e})")
    print(f"  Pure -edy% of all @Lz    vs Solar Decl: r={r_edy:+.4f} (p={p_edy:.4f})")
    print(f"  Pure -ey/-ee% (non-edy)  vs Solar Decl: r={r_ey_noedy:+.4f} (p={p_ey_noedy:.4f})")
    print(f"  Pure V:a% of all @Lz     vs Solar Decl: r={r_va_all:+.4f} (p={p_va_all:.4f})")

    res = {
        "experiment": "Exp764_Zodiac_Va_vs_Edy_Independence_Zero_Edy_Control",
        "zero_edy_va_vs_ey": {
            "r": round(float(r_va_noedy), 4),
            "p": float(p_va_noedy),
            "jk_n_sig_of_12": jk_sig,
            "jk_min_r": round(jk_min_r, 4),
            "all_hi_vs_lo_or": round(float(or_noedy), 3),
            "all_hi_vs_lo_p": float(p_or_noedy),
            "same_base_hi_vs_lo_or": round(float(or_sb_noedy), 3),
            "same_base_hi_vs_lo_p": float(p_sb_noedy),
        },
        "components_vs_solar_decl": {
            "edy_share_all": {"r": round(float(r_edy), 4), "p": float(p_edy)},
            "ey_ee_share_nonedy": {"r": round(float(r_ey_noedy), 4), "p": float(p_ey_noedy)},
            "va_share_all": {"r": round(float(r_va_all), 4), "p": float(p_va_all)},
        },
        "months": months,
        "summary": {
            "zero_edy_r": round(float(r_va_noedy), 4),
            "zero_edy_p": float(p_va_noedy),
            "zero_edy_same_base_or": round(float(or_sb_noedy), 3),
            "zero_edy_same_base_p": float(p_sb_noedy),
            "edy_share_r": round(float(r_edy), 4),
            "edy_share_p": float(p_edy),
            "ey_nonedy_r": round(float(r_ey_noedy), 4),
            "ey_nonedy_p": float(p_ey_noedy),
        },
    }
    out = ROOT / "results/exp764_zodiac_va_vs_edy_independence_zero_edy_control.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp764()
