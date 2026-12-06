#!/usr/bin/env python3
"""
Exp586 (External Physical-Diagram Zero-Shot Probe / 勝負手):
Zero-Shot Projection of the Frozen Dual Zodiac Solstice Anchor (`V:e` x `-edy`, LOFO 91.7%)
onto Non-Zodiac Astronomical & Cosmological Diagrams (`f67–f70`, `f57v`, `f85–f86` Rosettes).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3 (testing whether MS 408's dual Zodiac solstice polarity generalizes out-of-sample
    to the manuscript's other physical astronomical & cosmological diagrams, avoiding Exp340's
    already-falsified Herbal-A root visual test).
  - Exp583 proved Anchor 1 (`V:e%`) and Anchor 2 (`-edy%`) lock at r=+0.888 (p=1.16e-4) across
    all 12 Zodiac folios and reach 11/12 (91.7%) blind LOFO solstice accuracy.

Tests strictly ZERO-SHOT on all non-Zodiac Astro (`section=='A'`, `f67r1–f70r2`) & Cosmo/Rosettes
(`section=='C'`, `f85r1–f86v6`, plus `f57v` 4-ring wheel):
  1. Out-of-Sample Dual-Anchor Lock: Do `V:e%` (core vowel) and `-edy%` (6-suffix) STILL correlate
     positively across the unseen Astro+Cosmo diagram folios?
  2. Frozen Zodiac Solstice Classifier Projection: Project each Astro (`f67–f70`), `f57v`, and
     Cosmo/Rosettes (`f85–f86`) folio onto the frozen Zodiac Pre-Solstice vs Post-Solstice axis!
     Compare Section A (Sun/Moon/Star diagrams) vs Section C (Cosmology/Rosettes) via Mann-Whitney U.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import ROT_PREFS, CLOSE_SUFS, _peel

OUT_JSON = ROOT / "results" / "exp586_zodiac_dual_solstice_anchor_zeroshot_projection_to_astro_cosmo_diagrams.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]
ZODIAC_PRE = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2"}
ZODIAC_POST = {"f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"}


def _suf6(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s if s in SUFS6 else ""
    return ""


def run_exp586() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect per-folio V:e% (peeled core a vs e) and -edy% (among 6 suffixes)
    fol_va, fol_ve = Counter(), Counter()
    fol_edy, fol_n6 = Counter(), Counter()
    fol_sec = {}
    for ln in lines_obj:
        fol = ln.folio
        sec = ln.section
        if sec not in ("Z", "A", "C") and fol != "f57v":
            continue
        fol_sec[fol] = "f57v" if fol == "f57v" else sec
        for t in ln.tokens:
            s = _suf6(t.word)
            if s:
                fol_n6[fol] += 1
                if s == "edy":
                    fol_edy[fol] += 1
            st = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            has_a, has_e = "a" in st, "e" in st
            if has_a and not has_e:
                fol_va[fol] += 1
            elif has_e and not has_a:
                fol_ve[fol] += 1

    def _feat(fol: str) -> tuple[float, float]:
        ve = 100.0 * fol_ve[fol] / max(fol_va[fol] + fol_ve[fol], 1)
        edy = 100.0 * fol_edy[fol] / max(fol_n6[fol], 1)
        return ve, edy

    # Fit frozen Zodiac Pre (0) vs Post (1) dual-anchor linear classifier on the 12 Zodiac folios ONLY
    z_fols = sorted(ZODIAC_PRE | ZODIAC_POST)
    X_z = np.array([_feat(f) for f in z_fols])
    y_z = np.array([1.0 if f in ZODIAC_POST else 0.0 for f in z_fols])
    mu, sd = X_z.mean(axis=0), np.maximum(X_z.std(axis=0), 1e-6)
    Xz_s = np.column_stack([np.ones(len(z_fols)), (X_z - mu) / sd])
    beta, *_ = np.linalg.lstsq(Xz_s, y_z, rcond=None)

    # Zero-shot projection onto all unseen Astro (A), Cosmo/Rosettes (C), and f57v folios (>= 15 6-suf tokens)
    unseen_rows = []
    for fol, sec in sorted(fol_sec.items()):
        if sec == "Z" or fol_n6[fol] < 15:
            continue
        ve, edy = _feat(fol)
        sc = float(np.concatenate([[1.0], (np.array([ve, edy]) - mu) / sd]) @ beta)
        unseen_rows.append({
            "folio": fol, "section": sec, "n_6suf": fol_n6[fol],
            "ve_pct": round(ve, 2), "edy_pct": round(edy, 2),
            "solstice_score": round(sc, 3),
            "predicted_pole": "POST_SOLSTICE" if sc >= 0.5 else "PRE_SOLSTICE",
        })

    # Test 1: Out-of-sample lock between V:e% and -edy% across unseen Astro+Cosmo+f57v folios
    r_oos, p_oos = spearmanr([r["ve_pct"] for r in unseen_rows], [r["edy_pct"] for r in unseen_rows])

    # Test 2: Section A (Sun/Moon/Star diagrams) vs Section C (Cosmology/Rosettes)
    astro_sc = [r["solstice_score"] for r in unseen_rows if r["section"] == "A"]
    cosmo_sc = [r["solstice_score"] for r in unseen_rows if r["section"] == "C"]
    _, p_ac = mannwhitneyu(astro_sc, cosmo_sc) if astro_sc and cosmo_sc else (0, 1.0)

    astro_post = sum(1 for r in unseen_rows if r["section"] == "A" and r["predicted_pole"] == "POST_SOLSTICE")
    cosmo_post = sum(1 for r in unseen_rows if r["section"] == "C" and r["predicted_pole"] == "POST_SOLSTICE")

    out = {
        "experiment": "Exp586: Zero-Shot Projection of Dual Zodiac Solstice Anchor to Astro (f67-f70), f57v & Cosmo/Rosettes (f85-f86)",
        "n_unseen_diagram_folios": len(unseen_rows),
        "oos_dual_anchor_ve_vs_edy_lock": {
            "spearman_r": round(float(r_oos), 4),
            "p": float(f"{p_oos:.3e}"),
        },
        "section_A_astro_vs_section_C_cosmo": {
            "astro_n": len(astro_sc), "astro_mean_score": round(float(np.mean(astro_sc)), 3),
            "astro_post_solstice_count": f"{astro_post}/{len(astro_sc)}",
            "cosmo_n": len(cosmo_sc), "cosmo_mean_score": round(float(np.mean(cosmo_sc)), 3),
            "cosmo_post_solstice_count": f"{cosmo_post}/{len(cosmo_sc)}",
            "mwu_p": float(f"{p_ac:.3e}"),
        },
        "projected_folios": unseen_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp586 Zero-Shot Unseen Astro+Cosmo+f57v (n={len(unseen_rows)} folios):")
    print(f"  OOS Dual-Anchor Lock (V:e% <-> -edy%): r={r_oos:+.4f} (p={p_oos:.2e})")
    print(f"  Astro (A, n={len(astro_sc)}) mean={np.mean(astro_sc):.3f} ({astro_post}/{len(astro_sc)} Post) vs "
          f"Cosmo/Rosettes (C, n={len(cosmo_sc)}) mean={np.mean(cosmo_sc):.3f} ({cosmo_post}/{len(cosmo_sc)} Post) | MW p={p_ac:.2e}")
    for r in unseen_rows:
        if r["folio"] in ("f57v", "f67r1", "f67r2", "f68r1", "f68v3", "f69r", "f85r1", "f85r2", "f86v6"):
            print(f"  {r['folio']:6s} ({r['section']:4s}): V:e={r['ve_pct']:5.1f}%, -edy={r['edy_pct']:5.1f}% -> score={r['solstice_score']:+.2f} ({r['predicted_pole']})")
    return out


if __name__ == "__main__":
    run_exp586()
