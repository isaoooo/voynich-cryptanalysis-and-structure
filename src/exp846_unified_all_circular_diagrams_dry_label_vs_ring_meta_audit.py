#!/usr/bin/env python3
"""
Exp846 (Solid 2 — Track A): Unified Codex-Wide Meta-Audit of ALL Circular
Diagrams (f57v, Astro f67/f70, Lunar/Solar f68-f69, Zodiac f70v-f73v,
Rosettes <fRos>) on the Dry Label Pole vs Wet/Neutral Circular Ring Split
=============================================================================
Exp831, Exp834, and Exp843 found that Astronomical Labels sit at the Dry Pole
(D1 > 70%) while Circular Rings sit much lower (D1 ~ 40-49%).

Here we unify EVERY circular diagram stratum in MS 408 into a single
Cochran-Mantel-Haenszel (CMH) meta-audit:
  1. S1_Astro_f67_f70 (Labels vs Circular Rings)
  2. S2_Astro_LunarSolar_f68_f69 (Labels vs Circular Rings)
  3. S3_Zodiac_Summer_f70v_f72r (Nymph Labels @Lz vs Rings @Cc)
  4. S4_Zodiac_Winter_f72v_f73v (Nymph Labels @Lz vs Rings @Cc)
  5. S5_Cosmo_f57v & S6_Rosettes_fRos (standalone Dry Pole profiles)
Does the Dry-Label > Circular-Ring polarity hold codex-wide across MS 408's
circular diagrams?
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4 import cmh_test
from exp813_universal_otv_okv_paradigm_12month_solar_and_6label_test import ZODIAC_DECL
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def extract_fros_words() -> list[str]:
    words = []
    for ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("<fRos."):
            parts = ln.split(">", 1)
            if len(parts) < 2:
                continue
            txt = re.sub(r"<[^>]*>", "", parts[1])
            txt = re.sub(r"\{[^}]*\}", "", txt)
            txt = re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", txt)
            for tok in re.split(r"[.,=\s]+", txt):
                tok = re.sub(r"[^a-z]", "", tok.lower())
                if len(tok) >= 2:
                    words.append(tok)
    return words


def run_exp846() -> dict:
    print("=== Exp846 (Solid 2 — Track A): Unified All-Circular-Diagrams Dry Label vs Ring Meta-Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    strata_ws = defaultdict(lambda: {"L": [], "C": []})
    standalone = {"f57v_All": [], "f57v_R1_C": [], "Rosettes_fRos": extract_fros_words()}

    for r in lines:
        if not r.tokens:
            continue
        fol = r.folio
        ws = [t.word for t in r.tokens]
        cls = r.locus_class

        if fol == "f57v":
            standalone["f57v_All"].extend(ws)
            if cls == "C":
                standalone["f57v_R1_C"].extend(ws)
        elif fol.startswith("f67") or fol in ("f70r1", "f70r2"):
            if cls in ("L", "C"):
                strata_ws["S1_Astro_f67_f70"][cls].extend(ws)
        elif fol.startswith("f68") or fol.startswith("f69"):
            if cls in ("L", "C"):
                strata_ws["S2_Astro_LunarSolar_f68_f69"][cls].extend(ws)
        elif fol in ZODIAC_DECL:
            decl = ZODIAC_DECL[fol]
            sname = "S3_Zodiac_Summer_HiDecl" if decl >= 0 else "S4_Zodiac_Winter_LoDecl"
            if cls in ("L", "C"):
                strata_ws[sname][cls].extend(ws)

    def va_ve(ws):
        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        return va, ve

    strata_res = {}
    cmh_tables = []
    tot_l_va = tot_l_ve = tot_c_va = tot_c_ve = 0
    n_pos = 0

    for sname in ("S1_Astro_f67_f70", "S2_Astro_LunarSolar_f68_f69", "S3_Zodiac_Summer_HiDecl", "S4_Zodiac_Winter_LoDecl"):
        l_va, l_ve = va_ve(strata_ws[sname]["L"])
        c_va, c_ve = va_ve(strata_ws[sname]["C"])
        tot_l_va += l_va
        tot_l_ve += l_ve
        tot_c_va += c_va
        tot_c_ve += c_ve
        cmh_tables.append((l_va, l_ve, c_va, c_ve))
        or_v, p_v = fisher_exact([[l_va, l_ve], [c_va, c_ve]])
        or_safe = 999.0 if math.isinf(or_v) else round(float(or_v), 3)
        l_pct = round(100.0 * l_va / max(l_va + l_ve, 1), 1)
        c_pct = round(100.0 * c_va / max(c_va + c_ve, 1), 1)
        if l_pct > c_pct:
            n_pos += 1
        strata_res[sname] = {
            "labels_d1_pct": l_pct, "labels_va": l_va, "labels_ve": l_ve,
            "rings_d1_pct": c_pct, "rings_va": c_va, "rings_ve": c_ve,
            "delta_pp": round(l_pct - c_pct, 1),
            "fisher_or": or_safe, "fisher_p": float(p_v),
        }
        print(
            f"  [{sname:28s}] Labels D1={l_pct:5.1f}% ({l_va}/{l_va+l_ve}) vs "
            f"Rings D1={c_pct:5.1f}% ({c_va}/{c_va+c_ve}) | Δ={l_pct-c_pct:+5.1f}pp | OR={or_safe:.2f} (p={p_v:.3e})"
        )

    cmh_or, cmh_p = cmh_test(cmh_tables)
    pool_or, pool_p = fisher_exact([[tot_l_va, tot_l_ve], [tot_c_va, tot_c_ve]])
    pool_l_pct = round(100.0 * tot_l_va / max(tot_l_va + tot_l_ve, 1), 1)
    pool_c_pct = round(100.0 * tot_c_va / max(tot_c_va + tot_c_ve, 1), 1)
    print(
        f"  [POOLED 4-Stratum CMH Meta] Labels D1={pool_l_pct:.1f}% ({tot_l_va}/{tot_l_va+tot_l_ve}) vs "
        f"Rings D1={pool_c_pct:.1f}% ({tot_c_va}/{tot_c_va+tot_c_ve}) | CMH OR={cmh_or:.3f} (p={cmh_p:.3e})"
    )

    stand_res = {}
    for k, ws in standalone.items():
        va, ve = va_ve(ws)
        pct = round(100.0 * va / max(va + ve, 1), 1)
        stand_res[k] = {"n_tok": len(ws), "va": va, "ve": ve, "d1_va_pct": pct}
        print(f"  [Standalone {k:14s}] n={len(ws):3d} | D1={pct:5.1f}% ({va}/{va+ve})")

    res = {
        "experiment": "Exp846_Unified_All_Circular_Diagrams_Dry_Label_vs_Ring_Meta_Audit",
        "paired_strata": strata_res,
        "meta_cmh": {
            "n_strata_positive": n_pos,
            "n_strata_total": 4,
            "pooled_labels_d1_pct": pool_l_pct,
            "pooled_rings_d1_pct": pool_c_pct,
            "pooled_fisher_or": round(float(pool_or), 3),
            "pooled_fisher_p": float(pool_p),
            "cmh_or": round(float(cmh_or), 3),
            "cmh_p": float(cmh_p),
        },
        "standalone_circular_diagrams": stand_res,
    }
    out_p = ROOT / "results/exp846_unified_all_circular_diagrams_dry_label_vs_ring_meta_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp846()
