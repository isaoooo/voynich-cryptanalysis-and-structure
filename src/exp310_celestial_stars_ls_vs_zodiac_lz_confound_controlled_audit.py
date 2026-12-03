#!/usr/bin/env python3
"""
Exp310: Dissecting the Exp305 Celestial 5-Slot Separation — Astro Stars (Ls, n=84) vs.
Zodiac Star-Nymphs (Lz, n=344) [LOFO AUROC=0.6770, z=+5.00].

Determines whether the strong 5-slot divergence between Astro Stars (Ls: V:NONE 25.0%, RF:h 19.1%)
and Zodiac Star-Nymphs (Lz: V:e 32.6%, V:a 23.5%) is:
  (A) A Scribe/Hand artifact,
  (B) A Section-wide Astro (A) vs. Zodiac (Z) register difference (present equally in ring text @Cc), OR
  (C) A genuine Label-Specific Physical-Object difference (Ls Stars vs. A@Cc rings, Lz Nymphs vs. Z@Cc rings).

Tests:
  1. Exact Davis Hand & Folio breakdown of Ls vs. Lz (plus strictly within-Hand-4 LOFO control).
  2. Ring-Text Control: A@Cc (Astro rings) vs. Z@Cc (Zodiac rings) 5-slot LOFO AUROC & marker rates.
  3. Within-Astro (Ls Stars vs. A@Cc/@Ro/@Ri) and Within-Zodiac (Lz Nymphs vs. Z@Cc) 5-slot LOFO AUROC
     — directly separating label-object coding from section-wide register!
"""
import json
import sys
from collections import Counter
from pathlib import Path
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp305_all_label_types_5slot_physical_taxonomy import _classify_label_class, _lofo_binary_5slot

OUT_JSON = ROOT / "results" / "exp310_celestial_stars_ls_vs_zodiac_lz_confound_controlled_audit.json"


def _rate(items: list[tuple[str, str, list[str], int]], feat: str) -> float:
    if not items:
        return 0.0
    return sum(1 for _, _, ft, _ in items if feat in ft) / len(items)


def run_exp310() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ls_all, lz_all = [], []
    a_rings, z_rings = [], []
    ls_hands, lz_hands = Counter(), Counter()
    ls_folios, lz_folios = Counter(), Counter()

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        cls = _classify_label_class(ln.section, lt)
        if cls == "Ls":
            for t in ln.tokens:
                ft = _extract_5slots(t.word, sub_map)
                ls_all.append((ln.folio, t.word, ft, 1, str(ln.hand)))
                ls_hands[str(ln.hand)] += 1
                ls_folios[ln.folio] += 1
        elif cls == "Lz":
            for t in ln.tokens:
                ft = _extract_5slots(t.word, sub_map)
                lz_all.append((ln.folio, t.word, ft, 0, str(ln.hand)))
                lz_hands[str(ln.hand)] += 1
                lz_folios[ln.folio] += 1
        elif ln.section == "A" and any(ch in lt for ch in ("C", "R")):
            for t in ln.tokens:
                ft = _extract_5slots(t.word, sub_map)
                a_rings.append((ln.folio, t.word, ft, 0, str(ln.hand)))
        elif ln.section == "Z" and any(ch in lt for ch in ("C", "R")):
            for t in ln.tokens:
                ft = _extract_5slots(t.word, sub_map)
                z_rings.append((ln.folio, t.word, ft, 0, str(ln.hand)))

    # 1. Strictly within-shared-hand (Hand 4) Ls vs Lz LOFO test
    shared_hands = sorted(set(ls_hands.keys()) & set(lz_hands.keys()))
    ls_h4 = [(f, w, ft, 1) for f, w, ft, _, h in ls_all if h == "4"]
    lz_h4 = [(f, w, ft, 0) for f, w, ft, _, h in lz_all if h == "4"]
    res_h4 = _lofo_binary_5slot(ls_h4 + lz_h4, seed=3101) if (len(ls_h4) >= 10 and len(lz_h4) >= 10) else {"note": "insufficient Hand-4 overlap", "n_ls_h4": len(ls_h4), "n_lz_h4": len(lz_h4)}

    # 2. Ring-Text Control: A_rings (pos=1) vs Z_rings (pos=0)
    ar_pos = [(f, w, ft, 1) for f, w, ft, _, _ in a_rings]
    zr_neg = [(f, w, ft, 0) for f, w, ft, _, _ in z_rings]
    res_rings_a_vs_z = _lofo_binary_5slot(ar_pos + zr_neg, seed=3102)

    # 3. Within-Astro: Ls Stars (pos=1) vs A_rings (pos=0) on the SAME Astro section
    ls_pos = [(f, w, ft, 1) for f, w, ft, _, _ in ls_all]
    ar_neg = [(f, w, ft, 0) for f, w, ft, _, _ in a_rings]
    res_within_astro = _lofo_binary_5slot(ls_pos + ar_neg, seed=3103)

    # 4. Within-Zodiac: Lz Nymphs (pos=1) vs Z_rings (pos=0) on the SAME Zodiac section
    lz_pos = [(f, w, ft, 1) for f, w, ft, _, _ in lz_all]
    res_within_zodiac = _lofo_binary_5slot(lz_pos + zr_neg, seed=3104)

    # Compare the 4 key markers across all 4 strata (Ls, A_rings, Lz, Z_rings)
    key_markers = ["V:NONE", "RF:h", "V:e", "V:a", "V:o", "P:o", "G:k", "S:y", "S:al"]
    marker_table = {}
    for mk in key_markers:
        r_ls = _rate(ls_pos, mk)
        r_ar = _rate(ar_neg, mk)
        r_lz = _rate(lz_pos, mk)
        r_zr = _rate(zr_neg, mk)
        # Fisher test: Ls vs A_rings (is it Star-specific beyond Astro section?)
        a1 = sum(1 for _, _, ft, _ in ls_pos if mk in ft)
        b1 = len(ls_pos) - a1
        c1 = sum(1 for _, _, ft, _ in ar_neg if mk in ft)
        d1 = len(ar_neg) - c1
        _, p_ls_vs_ar = fisher_exact([[a1, b1], [c1, d1]])
        # Fisher test: Lz vs Z_rings (is it Zodiac-Nymph-specific beyond Zodiac section?)
        a2 = sum(1 for _, _, ft, _ in lz_pos if mk in ft)
        b2 = len(lz_pos) - a2
        c2 = sum(1 for _, _, ft, _ in zr_neg if mk in ft)
        d2 = len(zr_neg) - c2
        _, p_lz_vs_zr = fisher_exact([[a2, b2], [c2, d2]])
        marker_table[mk] = {
            "Ls_Stars": round(r_ls, 4),
            "A_Rings": round(r_ar, 4),
            "Lz_Zodiac": round(r_lz, 4),
            "Z_Rings": round(r_zr, 4),
            "p_Ls_vs_A_Rings": float(p_ls_vs_ar),
            "p_Lz_vs_Z_Rings": float(p_lz_vs_zr),
        }

    out = {
        "experiment": "Exp310_Celestial_Ls_vs_Lz_Confound_Controlled_Audit",
        "hand_breakdown": {
            "Ls_Stars_hands": dict(ls_hands),
            "Lz_Zodiac_hands": dict(lz_hands),
            "shared_hands": shared_hands,
        },
        "folio_counts": {
            "Ls_Stars_folios": dict(ls_folios),
            "Lz_Zodiac_n_folios": len(lz_folios),
            "A_Rings_n_tokens": len(ar_neg),
            "Z_Rings_n_tokens": len(zr_neg),
        },
        "within_hand4_Ls_vs_Lz": res_h4,
        "ring_text_control_A_Rings_vs_Z_Rings": res_rings_a_vs_z,
        "within_astro_Ls_Stars_vs_A_Rings": res_within_astro,
        "within_zodiac_Lz_Nymphs_vs_Z_Rings": res_within_zodiac,
        "four_stratum_marker_comparison": marker_table,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp310 DONE -> {OUT_JSON.name}")
    print(f"  Hands: Ls={dict(ls_hands)} | Lz={dict(lz_hands)}")
    print(f"  Within-Hand-4 Ls vs Lz: {res_h4}")
    print(f"  Ring-Text Control (A_Rings vs Z_Rings): LOFO AUROC={res_rings_a_vs_z['lofo_auroc']:.4f}, OOV={res_rings_a_vs_z['oov_auroc']:.4f}, z={res_rings_a_vs_z['perm_z']:+.2f}, p={res_rings_a_vs_z['perm_p']:.4f}")
    print(f"  Within-Astro (Ls Stars vs A_Rings):     LOFO AUROC={res_within_astro['lofo_auroc']:.4f}, OOV={res_within_astro['oov_auroc']:.4f}, z={res_within_astro['perm_z']:+.2f}, p={res_within_astro['perm_p']:.4f}")
    print(f"  Within-Zodiac (Lz Nymphs vs Z_Rings):   LOFO AUROC={res_within_zodiac['lofo_auroc']:.4f}, OOV={res_within_zodiac['oov_auroc']:.4f}, z={res_within_zodiac['perm_z']:+.2f}, p={res_within_zodiac['perm_p']:.4f}")
    print("  4-Stratum Marker Table (Ls | A_Rings | Lz | Z_Rings):")
    for mk in ("V:NONE", "RF:h", "V:e", "V:a", "P:o"):
        m = marker_table[mk]
        print(f"    {mk:6s}: Ls={m['Ls_Stars']*100:5.1f}% | A_R={m['A_Rings']*100:5.1f}% (p={m['p_Ls_vs_A_Rings']:.3f}) || Lz={m['Lz_Zodiac']*100:5.1f}% | Z_R={m['Z_Rings']*100:5.1f}% (p={m['p_Lz_vs_Z_Rings']:.3f})")
    return out


if __name__ == "__main__":
    run_exp310()
