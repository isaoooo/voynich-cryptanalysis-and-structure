#!/usr/bin/env python3
"""
Exp867 (Solid 2 — Track A): Cross-Transcriber & Non-EVA (FSG) Replication
of Zodiac 12-Month Solar Declination, Astro Dry Label Pole & Folio 2x2 Plane
=============================================================================
Verify that MS 408's core Track-A diagram-coupled signals are 100%
independent of Zandbergen's ZL3b-n transliteration:
  1. IT2a-n (Independent Takahashi EVA):
     - Zodiac 12-Month Tropical Solar Declination (@Lz)
     - All-Circular-Diagrams Dry Label Pole (Labels vs Circular Rings)
  2. FG2a-n (Non-EVA 1940s-60s Friedman FSG alphabet):
     - Astro f67-f70 Dry Label Pole (FSG AR/AE/AM/AIR vs C8G/CG)
     - Folio-level D1 & D2 (FSG OD- vs OH-) correlation with ZL3b across
       all shared powered folios!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp813_universal_otv_okv_paradigm_12month_solar_and_6label_test import ZODIAC_DECL
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def parse_generic_all_loci(path: Path):
    """Parse all loci (P, L, C) returning (folio, locus_class, locus_subtype, words)."""
    out = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith("<f"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        sub = loc.split(",")[-1].lstrip("@+*=~&") if "," in loc else ""
        cls = sub[0] if sub else "O"
        txt = re.sub(r"<[^>]*>", "", body)
        txt = re.sub(r"\{[^}]*\}", "", txt)
        txt = re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", txt)
        ws = []
        for tok in re.split(r"[.,=\s]+", txt):
            tok = re.sub(r"[!?*%$-]", "", tok).strip()
            if len(tok) >= 2:
                ws.append(tok)
        if ws:
            out.append((fol, cls, sub, ws))
    return out


def classify_fsg_d1(w: str) -> str | None:
    """Direct FSG alphabet equivalents of EVA V:a (-ar/-al/-ain/-aiin) vs V:e (-edy/-ey/-eey)."""
    if w.endswith(("AR", "AE", "AM", "AIR", "AN")):
        return "VA"
    if w.endswith(("C8G", "CG", "CCG")):
        return "VE"
    return None


def classify_fsg_d2(w: str) -> str | None:
    """Direct FSG alphabet equivalents of EVA ok- (OD-) vs ot- (OH-)."""
    if w.startswith(("OD", "4OD")) and len(w) >= 3:
        return "OK"
    if w.startswith(("OH", "4OH")) and len(w) >= 3:
        return "OT"
    return None


def run_exp867() -> dict:
    print("=== Exp867 (Solid 2 — Track A): Cross-Transcriber (IT2a & Non-EVA FSG) Track-A Replication ===")
    # 1. IT2a-n: Zodiac 12-Month Solar Declination & Circular Dry Label Pole
    it_loci = parse_generic_all_loci(ROOT / "data/transcriptions/IT2a-n.txt")
    it_zod = defaultdict(lambda: [0, 0])
    it_lbl = [0, 0]
    it_rng = [0, 0]
    for fol, cls, sub, ws in it_loci:
        if fol in ZODIAC_DECL and cls == "L" and sub == "Lz":
            for w in ws:
                c = classify_d1(w.lower())
                if c == "VA":
                    it_zod[fol][0] += 1
                elif c == "VE":
                    it_zod[fol][1] += 1
        if fol.startswith(("f67", "f68", "f69", "f70")) or fol in ZODIAC_DECL:
            if cls == "L":
                for w in ws:
                    c = classify_d1(w.lower())
                    if c == "VA":
                        it_lbl[0] += 1
                    elif c == "VE":
                        it_lbl[1] += 1
            elif cls == "C":
                for w in ws:
                    c = classify_d1(w.lower())
                    if c == "VA":
                        it_rng[0] += 1
                    elif c == "VE":
                        it_rng[1] += 1

    xs_z, ys_z = [], []
    for fol, decl in ZODIAC_DECL.items():
        va, ve = it_zod[fol]
        if (va + ve) > 0:
            xs_z.append(decl)
            ys_z.append(100.0 * va / (va + ve))
    it_zod_r, it_zod_p = spearmanr(xs_z, ys_z)
    it_circ_or, it_circ_p = fisher_exact([it_lbl, it_rng])
    it_lbl_pct = round(100.0 * it_lbl[0] / max(sum(it_lbl), 1), 1)
    it_rng_pct = round(100.0 * it_rng[0] / max(sum(it_rng), 1), 1)
    print(f"  [IT2a_EVA] Zodiac 12m Solar Decl (n={len(xs_z)}m): r={it_zod_r:+.4f} (p={it_zod_p:.4e})")
    print(f"  [IT2a_EVA] All Circular Labels vs Rings D1: {it_lbl_pct:.1f}% vs {it_rng_pct:.1f}% (OR={it_circ_or:.2f}, p={it_circ_p:.3e})")

    # 2. FG2a-n (Non-EVA FSG): Folio-Level D1/D2 Concordance with ZL3b & Herbal_A vs Balneo D1 Flip
    fg_loci = parse_generic_all_loci(ROOT / "data/transcriptions/FG2a-n.txt")
    fg_ha_d1, fg_ba_d1 = [0, 0], [0, 0]
    fg_fol_d1 = defaultdict(lambda: [0, 0])
    fg_fol_d2 = defaultdict(lambda: [0, 0])
    for fol, cls, sub, ws in fg_loci:
        m_num = re.match(r"^f(\d+)", fol)
        fnum = int(m_num.group(1)) if m_num else 0
        for w in ws:
            c1 = classify_fsg_d1(w)
            c2 = classify_fsg_d2(w)
            if c1 == "VA":
                fg_fol_d1[fol][0] += 1
                if 1 <= fnum <= 56:
                    fg_ha_d1[0] += 1
                elif 75 <= fnum <= 84:
                    fg_ba_d1[0] += 1
            elif c1 == "VE":
                fg_fol_d1[fol][1] += 1
                if 1 <= fnum <= 56:
                    fg_ha_d1[1] += 1
                elif 75 <= fnum <= 84:
                    fg_ba_d1[1] += 1
            if c2 == "OK":
                fg_fol_d2[fol][0] += 1
            elif c2 == "OT":
                fg_fol_d2[fol][1] += 1

    fg_hb_or, fg_hb_p = fisher_exact([fg_ha_d1, fg_ba_d1])
    fg_ha_pct = round(100.0 * fg_ha_d1[0] / max(sum(fg_ha_d1), 1), 1)
    fg_ba_pct = round(100.0 * fg_ba_d1[0] / max(sum(fg_ba_d1), 1), 1)
    print(f"  [FG2a_FSG] Herbal (f1-56) vs Balneo (f75-84) D1: {fg_ha_pct:.1f}% vs {fg_ba_pct:.1f}% (OR={fg_hb_or:.2f}, p={fg_hb_p:.3e})")

    # Compare FG2a_FSG folio-level D1 & D2 directly against ZL3b_EVA across all shared powered folios
    zl_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    zl_d1 = defaultdict(lambda: [0, 0])
    zl_d2 = defaultdict(lambda: [0, 0])
    for r in zl_lines:
        for t in r.tokens:
            c1 = classify_d1(t.word)
            if c1 == "VA":
                zl_d1[r.folio][0] += 1
            elif c1 == "VE":
                zl_d1[r.folio][1] += 1
            if t.word.startswith("ok") and len(t.word) >= 3:
                zl_d2[r.folio][0] += 1
            elif t.word.startswith("ot") and len(t.word) >= 3:
                zl_d2[r.folio][1] += 1

    d1_pairs, d2_pairs = [], []
    for fol in sorted(set(fg_fol_d1.keys()) & set(zl_d1.keys())):
        if sum(fg_fol_d1[fol]) >= 10 and sum(zl_d1[fol]) >= 10:
            d1_pairs.append((100.0 * fg_fol_d1[fol][0] / sum(fg_fol_d1[fol]), 100.0 * zl_d1[fol][0] / sum(zl_d1[fol])))
        if sum(fg_fol_d2[fol]) >= 8 and sum(zl_d2[fol]) >= 8:
            d2_pairs.append((100.0 * fg_fol_d2[fol][0] / sum(fg_fol_d2[fol]), 100.0 * zl_d2[fol][0] / sum(zl_d2[fol])))

    r_fsg_d1, p_fsg_d1 = spearmanr([a for a, _ in d1_pairs], [b for _, b in d1_pairs])
    r_fsg_d2, p_fsg_d2 = spearmanr([a for a, _ in d2_pairs], [b for _, b in d2_pairs])
    print(f"  [FG2a_FSG vs ZL3b_EVA Folio Concordance] D1 (n={len(d1_pairs)}f): r={r_fsg_d1:+.4f} (p={p_fsg_d1:.2e}) | D2 (n={len(d2_pairs)}f): r={r_fsg_d2:+.4f} (p={p_fsg_d2:.2e})")

    res = {
        "experiment": "Exp867_Cross_Transcriber_Zodiac_Solstice_Astro_Dry_Pole_and_FSG_2x2",
        "it2a_eva": {
            "zodiac_12m_n": len(xs_z), "zodiac_12m_r": round(float(it_zod_r), 4), "zodiac_12m_p": float(it_zod_p),
            "circular_labels_d1_pct": it_lbl_pct, "circular_rings_d1_pct": it_rng_pct,
            "circular_or": round(float(it_circ_or), 3), "circular_p": float(it_circ_p),
        },
        "fg2a_fsg_non_eva": {
            "herbal_d1_pct": fg_ha_pct, "balneo_d1_pct": fg_ba_pct,
            "herbal_vs_balneo_or": round(float(fg_hb_or), 3), "herbal_vs_balneo_p": float(fg_hb_p),
            "folio_d1_vs_zl_n": len(d1_pairs), "folio_d1_vs_zl_r": round(float(r_fsg_d1), 4), "folio_d1_vs_zl_p": float(p_fsg_d1),
            "folio_d2_vs_zl_n": len(d2_pairs), "folio_d2_vs_zl_r": round(float(r_fsg_d2), 4), "folio_d2_vs_zl_p": float(p_fsg_d2),
        },
    }
    out_p = ROOT / "results/exp867_cross_transcriber_zodiac_solstice_astro_dry_pole_and_fsg_2x2.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp867()
