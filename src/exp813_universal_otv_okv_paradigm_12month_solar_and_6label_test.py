#!/usr/bin/env python3
"""
Exp813 (Solid 2 — Track A): Direct Astronomical & 6-Diagram-Class Test of
the #1/#2 Universal Cross-Scribe Flippers otV & okV (Exp810)
=========================================================================
Exp810 identified otV (720 tokens, 4/4 contrasts POS, Zodiac +42.9pp) and
okV (711 tokens, 4/4 contrasts POS, Zodiac +40.0pp) as MS 408's #1 and #2
universal cross-scribe Dry/Summer vs Wet/Winter vowel-flipping paradigms.

Here we test otV and okV directly against MS 408's physical diagrams:
  1. 12-Month Astronomical Solar Declination Test: Do otV + okV ALONE on
     Zodiac @Lz reproduce the 12-month Solar Declination curve (Spearman r)?
  2. 6-Diagram-Class Dry/Wet Polarity: Compute D1(V:a)% strictly inside
     otV + okV tokens across all 6 label classes (@Lc, @Lf, @Lz, @Ls, @Lt, @Ln).
  3. Direct ot- vs ok- Functional Dissociation: Across all 6 diagram label
     classes and all 5 prose sections, test whether ot-/(ot-+ok-) varies
     systematically by physical diagram domain (chi2, Fisher exact) — e.g.,
     celestial/zodiac vs botanical/pharma vs balneological!
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import chi2_contingency, fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4 import classify_va_ve, vowel_neutral_base

ZODIAC_12 = [
    ("Pisces", "f70v2", 345), ("Aries", "f70v1", 15), ("Taurus_1", "f71r", 45),
    ("Taurus_2", "f71v", 45), ("Gemini", "f72r1", 75), ("Cancer", "f72r2", 105),
    ("Leo", "f72r3", 135), ("Virgo", "f72v3", 165), ("Libra", "f72v2", 195),
    ("Scorpio", "f72v1", 225), ("Sagittarius", "f73r", 255), ("Capricorn", "f73v", 285),
]
# Exact 12-month ecliptic order (Aries..Pisces, 10 distinct signs across 12 folios)
# Match Exp754/797 exact ecliptic longitudes for the 12 Zodiac folios:
ZODIAC_DECL = {
    "f70v2": math.sin(math.radians(345)),  # Pisces
    "f70v1": math.sin(math.radians(15)),   # Aries
    "f71r":  math.sin(math.radians(45)),   # Taurus 1
    "f71v":  math.sin(math.radians(45)),   # Taurus 2
    "f72r1": math.sin(math.radians(75)),   # Gemini
    "f72r2": math.sin(math.radians(105)),  # Cancer
    "f72r3": math.sin(math.radians(135)),  # Leo
    "f72v3": math.sin(math.radians(165)),  # Virgo
    "f72v2": math.sin(math.radians(195)),  # Libra
    "f72v1": math.sin(math.radians(225)),  # Scorpio
    "f73r":  math.sin(math.radians(255)),  # Sagittarius
    "f73v":  math.sin(math.radians(285)),  # Capricorn
}


def run_exp813() -> dict:
    print("=== Exp813 (Solid 2 — Track A): Astronomical & 6-Diagram-Class Audit of otV & okV ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_otok = defaultdict(lambda: [0, 0])  # folio -> [na, ne] for otV/okV
    zod_ot = defaultdict(lambda: [0, 0])
    zod_ok = defaultdict(lambda: [0, 0])
    lbl_va = defaultdict(lambda: [0, 0])
    lbl_ot_ok = defaultdict(lambda: [0, 0])  # [n_ot, n_ok]
    sec_ot_ok = defaultdict(lambda: [0, 0])

    for r in lines:
        if not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        for t in r.tokens:
            w = t.word
            is_ot = w.startswith("ot")
            is_ok = w.startswith("ok")
            cls = classify_va_ve(w)

            if r.locus_type.endswith("Lz") and r.folio in ZODIAC_DECL and cls and (is_ot or is_ok):
                idx = 0 if cls == "A" else 1
                zod_otok[r.folio][idx] += 1
                if is_ot:
                    zod_ot[r.folio][idx] += 1
                if is_ok:
                    zod_ok[r.folio][idx] += 1

            if r.locus_class == "L" and lc in ("Lc", "Lf", "Lz", "Ls", "Lt", "Ln"):
                if cls and (is_ot or is_ok):
                    lbl_va[lc][0 if cls == "A" else 1] += 1
                if is_ot:
                    lbl_ot_ok[lc][0] += 1
                elif is_ok:
                    lbl_ot_ok[lc][1] += 1

            if r.locus_class == "P" and sec in ("Herbal_A", "Herbal_B", "Pharma", "Balneo", "Stars"):
                if is_ot:
                    sec_ot_ok[sec][0] += 1
                elif is_ok:
                    sec_ot_ok[sec][1] += 1

    # 1. Zodiac 12-Folio Solar Declination correlation for otV+okV alone
    decls, va_comb, va_ot, va_ok = [], [], [], []
    per_fol = []
    for fol, d in ZODIAC_DECL.items():
        na, ne = zod_otok[fol]
        if na + ne >= 2:
            pct = 100.0 * na / (na + ne)
            decls.append(d)
            va_comb.append(pct)
            per_fol.append({"folio": fol, "decl": round(d, 3), "na": na, "ne": ne, "va_pct": round(pct, 1)})
    r_comb, p_comb = spearmanr(decls, va_comb)
    print(f"  1. Zodiac @Lz ot-/ok- ALONE vs 12-Month Solar Declination (n={len(decls)} folios): r={r_comb:+.4f} (p={p_comb:.4f})")

    # 2. All 6 Diagram Label Classes: D1(V:a)% strictly inside ot-/ok- tokens
    lbl_va_res = {}
    print("  2. 6 Diagram Label Classes — D1(V:a)% Strictly Inside ot-/ok- Tokens:")
    for lc in ("Lc", "Lf", "Lz", "Ls", "Lt", "Ln"):
        na, ne = lbl_va[lc]
        pct = round(100.0 * na / max(na + ne, 1), 1)
        lbl_va_res[lc] = {"na": na, "ne": ne, "va_pct": pct}
        print(f"     @{lc}: V:a={pct:5.1f}% (n={na+ne:3d})")

    # Dry Pharma (Lc+Lf) vs Wet Balneo (Lt+Ln) inside ot-/ok-
    dry_a = lbl_va["Lc"][0] + lbl_va["Lf"][0]
    dry_e = lbl_va["Lc"][1] + lbl_va["Lf"][1]
    wet_a = lbl_va["Lt"][0] + lbl_va["Ln"][0]
    wet_e = lbl_va["Lt"][1] + lbl_va["Ln"][1]
    or_dw, p_dw = fisher_exact([[dry_a, dry_e], [wet_a, wet_e]])
    print(f"     Dry (@Lc+@Lf) vs Wet (@Lt+@Ln) inside ot-/ok-: OR={or_dw:.2f} (p={p_dw:.4e})")

    # 3. Direct ot- vs ok- Ratio Across 6 Diagram Label Classes & 5 Prose Sections
    lbl_order = ["Lc", "Lf", "Lz", "Ls", "Lt", "Ln"]
    lbl_mat = [[lbl_ot_ok[lc][0], lbl_ot_ok[lc][1]] for lc in lbl_order]
    chi2_l, p_l, _, _ = chi2_contingency(lbl_mat)
    print(f"  3. ot- vs ok- Dissociation Across 6 Diagram Labels (chi2={chi2_l:.2f}, p={p_l:.4e}):")
    lbl_ratio_res = {}
    for lc in lbl_order:
        nt, nk = lbl_ot_ok[lc]
        pct = round(100.0 * nt / max(nt + nk, 1), 1)
        lbl_ratio_res[lc] = {"n_ot": nt, "n_ok": nk, "ot_pct": pct}
        print(f"     @{lc}: ot-={pct:5.1f}% (ot={nt:3d}, ok={nk:3d})")

    sec_order = ["Herbal_A", "Pharma", "Herbal_B", "Balneo", "Stars"]
    sec_mat = [[sec_ot_ok[s][0], sec_ot_ok[s][1]] for s in sec_order]
    chi2_s, p_s, _, _ = chi2_contingency(sec_mat)
    print(f"  4. ot- vs ok- Dissociation Across 5 Prose Sections (chi2={chi2_s:.2f}, p={p_s:.4e}):")
    sec_ratio_res = {}
    for s in sec_order:
        nt, nk = sec_ot_ok[s]
        pct = round(100.0 * nt / max(nt + nk, 1), 1)
        sec_ratio_res[s] = {"n_ot": nt, "n_ok": nk, "ot_pct": pct}
        print(f"     {s:9s}: ot-={pct:5.1f}% (ot={nt:4d}, ok={nk:4d})")

    res = {
        "experiment": "Exp813_Universal_otV_okV_Paradigm_12Month_Solar_and_6Label_Test",
        "zodiac_otok_solar_decl": {
            "n_folios": len(decls),
            "spearman_r": round(float(r_comb), 4),
            "p": float(p_comb),
            "per_folio": per_fol,
        },
        "six_labels_otok_va_polarity": {
            "by_label": lbl_va_res,
            "dry_vs_wet_or": round(float(or_dw), 3) if or_dw != float("inf") else 999.0,
            "dry_vs_wet_p": float(p_dw),
        },
        "ot_vs_ok_dissociation": {
            "labels_chi2": round(float(chi2_l), 2),
            "labels_p": float(p_l),
            "labels_by_class": lbl_ratio_res,
            "prose_chi2": round(float(chi2_s), 2),
            "prose_p": float(p_s),
            "prose_by_section": sec_ratio_res,
        },
    }
    out_p = ROOT / "results/exp813_universal_otv_okv_paradigm_12month_solar_and_6label_test.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp813()
