#!/usr/bin/env python3
"""
Exp646 (Physical-Anchor Zero-Shot Projection / 勝負手 — W3):
Zero-Shot Projection of the Exp634/637/645 Physical-Object Suffix Classifier Onto the Rosettes
9-Disc Map (`<fRos>`) & All 10 Cosmological Diagram Folios (`section == 'C'`)!

Prior-check context (src/check_prior_experiments.py):
  - Accounts for Exp103B (Rosettes 9-disc planar Mantel null p=0.503), Exp170/174 (Rosettes
    9-disc hub-ring topology & fold-state archaeology), and Exp586 (Astro/Cosmo solstice null).
  - Trains ZERO parameters on Cosmology or Rosettes! Instead, projects the 6-class physical-object
    10-suffix profiles established in Exp634/637/645 (`Lc` Jars, `Lf` Plants, `Lz` Zodiac, `Ln`
    Nymphs, `Lt` Tubes, `Ls` Stars) ZERO-SHOT onto:
      1. `<fRos>` Rosettes foldout: `@L0` labels vs `@Cc/@Ro/@Ri` rings vs `@Pb` corner prose!
      2. All 6 Hand-4 Cosmological folios (`f67v2, f68v3, f69r, f69v, f70r1, f70r2`): labels vs rings!
      3. All 3 Hand-2 Quire-14 Cosmological panels (`f85r2, f86v3, f86v4`) + `f57v` (Hand 1)!
  - Tests via exact cosine similarity, chi-square heterogeneity across Cosmo folios, and Fisher
    tests whether Rosettes & Cosmo labels/rings segregate onto specific physical-object signatures
    (e.g., `Lt` Tubes `-l/-al` vs `Ls` Stars `-r/-or` vs `Lz` Zodiac `V:a` vs `Ln` Nymphs)!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp634_full_manuscript_6label_by_4liquid_suffix_matrix import CLASSES, LIQUIDS
from exp645_full_100pct_6label_by_10suffix_physical_classification_matrix import SUF10, _suf10

OUT_JSON = ROOT / "results" / "exp646_zeroshot_physical_classifier_projection_rosettes_and_cosmo.json"


def _parse_fros_from_zl(path: Path) -> dict[str, list[str]]:
    """Directly parse <fRos> lines from ZL3b-n.txt into locus-type buckets (excluding uncertain)."""
    buckets = defaultdict(list)
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not raw.startswith("<fRos."):
            continue
        m = re.match(r"^<fRos\.\d+,([^>]+)>\s+(.*)$", raw)
        if not m:
            continue
        lt = m.group(1)
        body = m.group(2)
        # Strip inline <!...> comments and {...} tags
        body = re.sub(r"<![^>]*>", "", body)
        body = re.sub(r"\{[^}]*\}", "", body)
        toks = [t.strip() for t in re.split(r"[.,\s]+", body) if t.strip()]
        clean = [t for t in toks if re.fullmatch(r"[a-z]+", t)]
        if "L" in lt:
            buckets["fRos_Labels_L0"].extend(clean)
        elif "C" in lt or "R" in lt:
            buckets["fRos_Rings_CcRo"].extend(clean)
        elif "P" in lt:
            buckets["fRos_Prose_P"].extend(clean)
        buckets["fRos_ALL"].extend(clean)
    return dict(buckets)


def _vec10(ws: list[str]) -> np.ndarray:
    cnt = Counter(_suf10(w) for w in ws)
    v = np.array([cnt[s] for s in SUF10], dtype=float)
    return v / max(v.sum(), 1.0)


def _vec4(ws: list[str]) -> np.ndarray:
    cnt = Counter(_suf10(w) for w in ws)
    v = np.array([cnt[s] for s in LIQUIDS], dtype=float)
    return v / max(v.sum(), 1.0)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / max(na * nb, 1e-12))


def run_exp646() -> dict:
    zl_path = ROOT / "data/ZL3b-n.txt"
    lines_obj, _, _ = parse_ivtff(str(zl_path), exclude_uncertain=True)

    # 1. Build reference prototypes from the 6 established physical label classes
    ref_ws = {c: [] for c in CLASSES}
    cosmo_folios = defaultdict(list)
    cosmo_loci = defaultdict(list)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if "L" in lt:
            for c in CLASSES:
                if lt.endswith(c):
                    ref_ws[c].extend(ws)
                    break
        if ln.section == "C":
            cosmo_folios[f"{ln.folio}_H{ln.hand}"].extend(ws)
            if "L" in lt:
                cosmo_loci[f"Cosmo_H{ln.hand}_Labels"].extend(ws)
            elif "C" in lt or "R" in lt:
                cosmo_loci[f"Cosmo_H{ln.hand}_Rings"].extend(ws)
            elif "P" in lt:
                cosmo_loci[f"Cosmo_H{ln.hand}_Prose"].extend(ws)

    fros = _parse_fros_from_zl(zl_path)

    ref10 = {c: _vec10(ref_ws[c]) for c in CLASSES}
    ref4 = {c: _vec4(ref_ws[c]) for c in CLASSES}

    def _project(name: str, ws: list[str]) -> dict:
        v10 = _vec10(ws)
        v4 = _vec4(ws)
        cnt = Counter(_suf10(w) for w in ws)
        nl = sum(cnt[s] for s in LIQUIDS)
        sims10 = {c: round(_cos(v10, ref10[c]), 4) for c in CLASSES}
        sims4 = {c: round(_cos(v4, ref4[c]), 4) for c in CLASSES}
        best10 = max(sims10, key=sims10.get)
        best4 = max(sims4, key=sims4.get)
        va = cnt["al"] + cnt["ar"]
        vl = cnt["al"] + cnt["ol"]
        return {
            "target": name,
            "n_tokens": len(ws),
            "n_liquid": nl,
            "liquid_pct": round(100.0 * nl / max(len(ws), 1), 2),
            "Va_within_liq_pct": round(100.0 * va / max(nl, 1), 2),
            "L_within_liq_pct": round(100.0 * vl / max(nl, 1), 2),
            "liq_pcts": {f"-{s}": round(100.0 * cnt[s] / max(nl, 1), 1) for s in LIQUIDS},
            "best_match_10suf": best10,
            "best_cos_10suf": sims10[best10],
            "best_match_4liq": best4,
            "best_cos_4liq": sims4[best4],
            "all_cos_10suf": sims10,
            "all_cos_4liq": sims4,
        }

    fros_proj = [_project(k, fros[k]) for k in ("fRos_ALL", "fRos_Labels_L0", "fRos_Rings_CcRo", "fRos_Prose_P") if k in fros and fros[k]]
    cosmo_loci_proj = [_project(k, v) for k, v in sorted(cosmo_loci.items()) if len(v) >= 15]
    cosmo_fol_proj = [_project(k, v) for k, v in sorted(cosmo_folios.items()) if len(v) >= 30]

    # Heterogeneity test across all Cosmo folios + fRos on the 4 liquid suffixes
    all_units = {**cosmo_folios, "fRos_H4": fros.get("fRos_ALL", [])}
    valid_units = [(k, v) for k, v in sorted(all_units.items()) if sum(1 for w in v if _suf10(w) in LIQUIDS) >= 10]
    mat_c = np.array([[sum(1 for w in ws if _suf10(w) == s) for s in LIQUIDS] for _, ws in valid_units], dtype=int)
    c2_c, p_c, dof_c, _ = chi2_contingency(mat_c)

    # Direct comparison: Hand-4 Cosmo Labels vs Hand-4 Cosmo Rings, and fRos Labels vs fRos Rings
    def _pair_test(w1: list[str], w2: list[str]) -> dict:
        c1 = Counter(_suf10(w) for w in w1)
        c2 = Counter(_suf10(w) for w in w2)
        m = np.array([[c1[s] for s in LIQUIDS], [c2[s] for s in LIQUIDS]], dtype=int)
        chi2_v, pv = chi2_contingency(m)[:2] if m.sum(axis=0).min() > 0 else (0.0, 1.0)
        l1, r1 = c1["al"] + c1["ol"], c1["ar"] + c1["or"]
        l2, r2 = c2["al"] + c2["ol"], c2["ar"] + c2["or"]
        or_l, p_l = fisher_exact([[l1, r1], [l2, r2]])
        return {
            "n1": len(w1), "n2": len(w2),
            "chi2_4liq": round(float(chi2_v), 3),
            "chi2_4liq_p": float(f"{pv:.3e}"),
            "L_vs_R_within_liq_or": round(float(or_l), 3),
            "L_vs_R_within_liq_p": float(f"{p_l:.3e}"),
        }

    out = {
        "experiment": "Exp646 (勝負手): Zero-Shot Physical-Classifier Projection Onto Rosettes (<fRos>) & Cosmological Diagrams (`section == C`)",
        "cosmo_plus_fros_4liquid_heterogeneity": {
            "n_units": len(valid_units),
            "chi2": round(float(c2_c), 3),
            "dof": int(dof_c),
            "p": float(f"{p_c:.3e}"),
        },
        "rosettes_fRos_projections": fros_proj,
        "cosmo_by_hand_and_locus_projections": cosmo_loci_proj,
        "cosmo_per_folio_projections": cosmo_fol_proj,
        "same_domain_label_vs_ring_controls": {
            "fRos_Labels_vs_fRos_Rings": _pair_test(fros.get("fRos_Labels_L0", []), fros.get("fRos_Rings_CcRo", [])),
            "Cosmo_H4_Labels_vs_Cosmo_H4_Rings": _pair_test(cosmo_loci.get("Cosmo_H4_Labels", []), cosmo_loci.get("Cosmo_H4_Rings", [])),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp646()
