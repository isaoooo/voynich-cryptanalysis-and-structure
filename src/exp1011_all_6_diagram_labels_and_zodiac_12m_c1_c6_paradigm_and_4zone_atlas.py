#!/usr/bin/env python3
"""
Exp1011 (Layer-4 Pivot Phase 2):
All 6 Physical Diagram Label Classes & Zodiac 12-Month Solar Declination Mapped onto
C1-C6 Paradigm Classes and Z1-Z4 Prose Template Zones.

Research Question:
  Exp1008 revealed a sharp functional connection in Pharma: @Lc (Jars) maps onto Z2 Body W_0
  (OR=3.45, p=1.2e-5) while @Lf (Plant Parts) maps onto Z3 Body Interior (OR=1.64, p=0.023).
  Here we generalize this mapping across ALL 6 physical diagram label classes (@Lf, @Lc, @Lz,
  @Ls, @Lt, @Ln) AND across the 12 Zodiac months (Solar Declination):
  1. Direct Paradigm-Class Profile (C1..C6 + RARE) of all 6 physical label classes (Chi2, V).
  2. Prose Template-Zone Mapping (Z1..Z4) of each label class's attested stems in body prose.
  3. Zodiac 12-Month Solar Declination vs C4 / (C4 + C5) and C1..C6 paradigm shares:
     does the canonical Zodiac solstice wave correspond directly to the C4 (Moist) <-> C5 (Dry)
     interior paradigm switch?
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings

# Canonical 12 Zodiac months in astronomical order (Pisces=Mar .. Aquarius=Feb) + Solar Declination
ZODIAC_MONTHS = [
    ("f70v2", "Pisces", -4.0),
    ("f70v1", "Aries_1", 8.0),
    ("f71r", "Aries_2", 12.0),
    ("f71v", "Taurus_1", 16.5),
    ("f72r1", "Taurus_2", 20.0),
    ("f72r2", "Gemini", 23.1),
    ("f72r3", "Cancer", 21.5),
    ("f72v3", "Leo", 14.0),
    ("f72v2", "Virgo", 3.0),
    ("f72v1", "Libra", -8.5),
    ("f73r", "Scorpio", -18.5),
    ("f73v", "Sagittarius", -23.0),
]

LABEL_TYPES = {
    "Lf_Pharma_Plants": lambda r: r.section == "P" and r.locus_type.startswith("@Lf"),
    "Lc_Pharma_Jars": lambda r: r.section == "P" and r.locus_type.startswith("@Lc"),
    "Lz_Zodiac_Nymphs": lambda r: r.section == "Z" and r.locus_type.startswith(("@Lz", "@L0", "@Ls")),
    "Ls_Astro_Stars": lambda r: r.section == "A" and r.locus_type.startswith(("@Ls", "@L0")),
    "Lt_Balneo_Tubes": lambda r: r.section == "B" and r.locus_type.startswith("@Lt"),
    "Ln_Balneo_Nymphs": lambda r: r.section == "B" and r.locus_type.startswith("@Ln"),
}


def run_exp1011() -> dict:
    print("=== Exp1011 (Layer-4 Pivot Phase 2): All 6 Diagram Labels & Zodiac 12m on C1-C6 & Z1-Z4 ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    stem_to_cls = {}
    for c in r1007["stem_paradigm_classes"]:
        for m in c["members"]:
            stem_to_cls[m] = c["class_id"]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    cls_order = ["C1", "C2", "C3", "C4", "C5", "C6", "RARE"]
    zones = ["Z1_Line0_Header", "Z2_Body_W0", "Z3_Body_Interior", "Z4_Body_Wlast"]

    # 1. Collect stems for all 6 label classes + Prose baseline
    lbl_cls_counts = {k: Counter() for k in LABEL_TYPES}
    lbl_stem_sets = {k: set() for k in LABEL_TYPES}
    prose_cls_counts = Counter()
    prose_stem_zones = defaultdict(Counter)

    # Also track Zodiac 12-month folio paradigm counts
    zod_fol_cls = defaultdict(Counter)
    zod_fol_set = {f for f, _, _ in ZODIAC_MONTHS}

    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        stems = []
        for w in ws:
            _, rem, _ = strip_with_rings(w, r1_s, r3_s)
            stems.append(rem if rem else w)

        if r.locus_class == "P":
            n_w = len(stems)
            for wi, st in enumerate(stems):
                cl = stem_to_cls.get(st, "RARE")
                prose_cls_counts[cl] += 1
                if r.is_para_start_line:
                    z = "Z1_Line0_Header"
                elif wi == 0:
                    z = "Z2_Body_W0"
                elif wi == n_w - 1:
                    z = "Z4_Body_Wlast"
                else:
                    z = "Z3_Body_Interior"
                prose_stem_zones[st][z] += 1
        elif r.locus_class == "L":
            for lname, pred in LABEL_TYPES.items():
                if pred(r):
                    for st in stems:
                        lbl_cls_counts[lname][stem_to_cls.get(st, "RARE")] += 1
                        lbl_stem_sets[lname].add(st)
            if r.folio in zod_fol_set:
                for st in stems:
                    zod_fol_cls[r.folio][stem_to_cls.get(st, "RARE")] += 1

    # 6 Label Classes x 7 Paradigm Classes contingency
    lbl_names = list(LABEL_TYPES.keys())
    mat_6x7 = np.array([[lbl_cls_counts[ln][cl] for cl in cls_order] for ln in lbl_names], dtype=int)
    nz_c = mat_6x7.sum(axis=0) > 0
    chi2_6x7, p_6x7, _, _ = chi2_contingency(mat_6x7[:, nz_c])
    v_6x7 = math.sqrt(chi2_6x7 / (mat_6x7.sum() * (min(mat_6x7[:, nz_c].shape) - 1)))

    # Compute C4 vs C5 share (Moist vs Dry core balance) per label class vs Prose
    p_tot = sum(prose_cls_counts.values())
    p_c4_share = 100.0 * prose_cls_counts["C4"] / max(1, prose_cls_counts["C4"] + prose_cls_counts["C5"])
    lbl_profiles = {}
    for ln in lbl_names:
        cnts = lbl_cls_counts[ln]
        tot = max(1, sum(cnts.values()))
        c4, c5 = cnts["C4"], cnts["C5"]
        c4_vs_c5 = 100.0 * c4 / max(1, c4 + c5)
        or_c4, p_c4 = fisher_exact([[c4, c5], [prose_cls_counts["C4"], prose_cls_counts["C5"]]])
        # Prose 4-zone distribution of stems unique to or attested in this label class (excluding Top-50? No, test all attested non-top10 & rare)
        # To avoid Top-50 domination, measure prose 4-zone of this label's NON-Top50 (RARE) + ALL stems separately
        z_all = Counter()
        z_rare = Counter()
        for st in lbl_stem_sets[ln]:
            if st in prose_stem_zones:
                z_all += prose_stem_zones[st]
                if st not in stem_to_cls:
                    z_rare += prose_stem_zones[st]
        zt_r = max(1, sum(z_rare.values()))
        lbl_profiles[ln] = {
            "n_tokens": int(sum(cnts.values())),
            "class_pct": {cl: round(100.0 * cnts[cl] / tot, 1) for cl in cls_order},
            "c4_over_c4c5_pct": round(c4_vs_c5, 1),
            "c4_vs_prose_or": round(float(or_c4), 3),
            "c4_vs_prose_p": float(f"{p_c4:.3e}"),
            "rare_prose_n": int(sum(z_rare.values())),
            "rare_prose_zone_pct": {z: round(100.0 * z_rare[z] / zt_r, 1) for z in zones},
        }

    # 6 Label Classes x 4 Prose Zones (on RARE label stems attested in prose)
    mat_6x4 = np.array([
        [sum(prose_stem_zones[st][z] for st in lbl_stem_sets[ln] if st not in stem_to_cls) for z in zones]
        for ln in lbl_names
    ], dtype=int)
    chi2_6x4, p_6x4, _, _ = chi2_contingency(mat_6x4)
    v_6x4 = math.sqrt(chi2_6x4 / (mat_6x4.sum() * (min(mat_6x4.shape) - 1)))

    # 3. Zodiac 12-Month Solar Declination vs C4/(C4+C5) & C5% & C4% & RARE%
    zod_rows = []
    decls, c4_shares, c5_pcts, c4_pcts, rare_pcts = [], [], [], [], []
    for fol, sign, decl in ZODIAC_MONTHS:
        cnts = zod_fol_cls[fol]
        tot = max(1, sum(cnts.values()))
        c4, c5 = cnts["C4"], cnts["C5"]
        c4s = 100.0 * c4 / max(1, c4 + c5)
        decls.append(decl)
        c4_shares.append(c4s)
        c5_pcts.append(100.0 * c5 / tot)
        c4_pcts.append(100.0 * c4 / tot)
        rare_pcts.append(100.0 * cnts["RARE"] / tot)
        zod_rows.append({
            "folio": fol, "sign": sign, "solar_decl_deg": decl, "n_tokens": int(sum(cnts.values())),
            "C4_n": int(c4), "C5_n": int(c5), "c4_over_c4c5_pct": round(c4s, 1),
            "c5_pct": round(100.0 * c5 / tot, 1), "rare_pct": round(100.0 * cnts["RARE"] / tot, 1),
        })

    r_c4s, p_c4s = spearmanr(decls, c4_shares)
    r_c5, p_c5 = spearmanr(decls, c5_pcts)
    r_c4, p_c4_z = spearmanr(decls, c4_pcts)
    r_rare, p_rare = spearmanr(decls, rare_pcts)

    print(f"  6 Labels x 7 Paradigm Classes: Chi2={chi2_6x7:.1f}, V={v_6x7:.3f}, p={p_6x7:.2e}")
    print(f"  Prose Baseline C4/(C4+C5) = {p_c4_share:.1f}%")
    for ln in lbl_names:
        pr = lbl_profiles[ln]
        cp = pr["class_pct"]
        zp = pr["rare_prose_zone_pct"]
        print(
            f"    {ln:18s} (N={pr['n_tokens']:3d}): C4={cp['C4']:4.1f}% C5={cp['C5']:4.1f}% RARE={cp['RARE']:4.1f}% | "
            f"C4/(C4+C5)={pr['c4_over_c4c5_pct']:4.1f}% (OR={pr['c4_vs_prose_or']:.2f}, p={pr['c4_vs_prose_p']:.1e}) | "
            f"RareProse Z2={zp['Z2_Body_W0']:4.1f}% Z3={zp['Z3_Body_Interior']:4.1f}%"
        )
    print(f"  6 Labels (RARE stems) x 4 Prose Zones: Chi2={chi2_6x4:.1f}, V={v_6x4:.3f}, p={p_6x4:.2e}")
    print(
        f"  Zodiac 12m vs Solar Declination: C4/(C4+C5) r={r_c4s:+.3f} (p={p_c4s:.4f}) | "
        f"C5% r={r_c5:+.3f} (p={p_c5:.4f}) | C4% r={r_c4:+.3f} (p={p_c4_z:.4f}) | RARE% r={r_rare:+.3f} (p={p_rare:.4f})"
    )

    out = {
        "experiment": "Exp1011_All_6_Diagram_Labels_and_Zodiac_12m_C1_C6_and_4Zone_Atlas",
        "prose_baseline_c4_over_c4c5_pct": round(p_c4_share, 1),
        "labels_6x7_paradigm_chi2": round(float(chi2_6x7), 2),
        "labels_6x7_paradigm_v": round(v_6x7, 4),
        "labels_6x7_paradigm_p": float(f"{p_6x7:.3e}"),
        "labels_6x4_rare_prose_zones_chi2": round(float(chi2_6x4), 2),
        "labels_6x4_rare_prose_zones_v": round(v_6x4, 4),
        "labels_6x4_rare_prose_zones_p": float(f"{p_6x4:.3e}"),
        "label_profiles": lbl_profiles,
        "zodiac_12m_solar_decl_tests": {
            "c4_over_c4c5_spearman_r": round(float(r_c4s), 4),
            "c4_over_c4c5_p": float(f"{p_c4s:.4g}"),
            "c5_pct_spearman_r": round(float(r_c5), 4),
            "c5_pct_p": float(f"{p_c5:.4g}"),
            "c4_pct_spearman_r": round(float(r_c4), 4),
            "c4_pct_p": float(f"{p_c4_z:.4g}"),
            "rare_pct_spearman_r": round(float(r_rare), 4),
            "rare_pct_p": float(f"{p_rare:.4g}"),
            "months": zod_rows,
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1011_all_6_diagram_labels_and_zodiac_12m_c1_c6_paradigm_and_4zone_atlas.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1011()
