#!/usr/bin/env python3
"""
Exp583 (180-Figure Milestone / External Physical-Anchor Synthesis — 勝負手):
Integrating MS 408's Dual Zodiac Solstice Physical Anchors (`V:a <-> V:e` + `-y <-> -edy`)
and Direct Contrast Against Authentic Medieval Latin Binary Regime Splits (Apicius & Macer).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3 (confronting MS 408's two strongest physical calendar anchors directly with
    authentic medieval Latin binary regimes).
  - Anchor 1 (Exp327/485): Zodiac `@Lz` vowel flip `V:a -> V:e` Pre vs Post Solstice (null in rings, Exp336).
  - Anchor 2 (Exp574/577/580): Zodiac `-y -> -edy` Solstice Step in BOTH `@Lz` and Rings (LOO R^2=+0.571).

Two Decisive Tests:
  1. Part A — Dual-Anchor Independence & Leave-One-Folio-Out (LOFO) Solstice Classification on all
     12 Single-Scribe-4 Zodiac Folios (`f70v2`–`f73v`):
     - Anchor 1 alone (`V:e / (V:a + V:e)` on `@Lz` labels)
     - Anchor 2 alone (`-edy%` on pooled `@Lz` + Rings)
     - Combined Dual Anchor (Anchor 1 + Anchor 2)
     + Cross-anchor correlation & partial independence check!
  2. Part B — External Medieval Latin Binary Regime Contrast (Authentic *Apicius* & *Macer*):
     Compare MS 408's Zodiac Solstice effect size (Cohen's d) on **Ending/Inflection (`-edy` vs Latin
     Verb endings)** vs **Word-Internal Vowel (`a` vs `e`)**:
     In authentic Latin prose/verse, binary topic/regime splits shift **inflectional endings** far
     more than word-internal `a/e` vowel ratios, whereas MS 408's Zodiac Solstice flips BOTH!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import ROT_PREFS, CLOSE_SUFS, _peel

OUT_JSON = ROOT / "results" / "exp583_180fig_milestone_zodiac_dual_solstice_anchor_and_external_latin_regime.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]
ZODIAC_12 = [
    (1, "f70v2", "Pisces", 0), (2, "f70v1", "Aries1", 0), (3, "f71r", "Aries2", 0),
    (4, "f71v", "Taurus1", 0), (5, "f72r1", "Taurus2", 0), (6, "f72r2", "Gemini", 0),
    (7, "f72r3", "Cancer", 1), (8, "f72v3", "Leo", 1), (9, "f72v2", "Virgo", 1),
    (10, "f72v1", "Libra", 1), (11, "f73r", "Scorpio", 1), (12, "f73v", "Sagittarius", 1),
]
ZMAP = {f: (m, sg, y) for m, f, sg, y in ZODIAC_12}
LAT_VERB_SUFS = ("at", "et", "it", "nt", "re", "to", "te", "tur", "ntur", "mus", "tis")


def _suf6(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s if s in SUFS6 else ""
    return ""


def _cohens_d(a: list[float], b: list[float]) -> float:
    sa, sb = float(np.std(a, ddof=1)), float(np.std(b, ddof=1))
    sp = float(np.sqrt(0.5 * (sa * sa + sb * sb)))
    return float((np.mean(b) - np.mean(a)) / max(sp, 1e-9))


def _lofo_linear_acc(X: np.ndarray, y: np.ndarray) -> tuple[int, float]:
    n = len(y)
    correct = 0
    for i in range(n):
        mask = np.arange(n) != i
        # Standardize features on train only
        mu = X[mask].mean(axis=0)
        sd = np.maximum(X[mask].std(axis=0), 1e-6)
        Xtr = np.column_stack([np.ones(mask.sum()), (X[mask] - mu) / sd])
        Xte = np.concatenate([[1.0], (X[i] - mu) / sd])
        beta, *_ = np.linalg.lstsq(Xtr, y[mask], rcond=None)
        pred = 1 if float(Xte @ beta) >= 0.5 else 0
        if pred == int(y[i]):
            correct += 1
    return correct, round(100.0 * correct / n, 1)


def run_exp583() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lz_va, lz_ve = Counter(), Counter()
    pol_edy, pol_n6 = Counter(), Counter()
    for ln in lines_obj:
        if ln.folio not in ZMAP:
            continue
        lt = str(ln.locus_type or "")
        is_l = "L" in lt
        is_r = ("C" in lt or "R" in lt) and not is_l
        if not (is_l or is_r):
            continue
        for t in ln.tokens:
            s = _suf6(t.word)
            if s:
                pol_n6[ln.folio] += 1
                if s == "edy":
                    pol_edy[ln.folio] += 1
            if is_l:
                st = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
                # Count peeled-core a vs e (matching Exp485)
                has_a = "a" in st
                has_e = "e" in st
                if has_a and not has_e:
                    lz_va[ln.folio] += 1
                elif has_e and not has_a:
                    lz_ve[ln.folio] += 1

    rows = []
    for m, fol, sign, y in ZODIAC_12:
        ve_rate = 100.0 * lz_ve[fol] / max(lz_va[fol] + lz_ve[fol], 1)
        edy_rate = 100.0 * pol_edy[fol] / max(pol_n6[fol], 1)
        rows.append({"month": m, "folio": fol, "sign": sign, "post": y,
                     "anchor1_ve_pct": round(ve_rate, 2), "anchor2_edy_pct": round(edy_rate, 2)})

    a1 = np.array([r["anchor1_ve_pct"] for r in rows])
    a2 = np.array([r["anchor2_edy_pct"] for r in rows])
    y = np.array([r["post"] for r in rows], dtype=float)

    r_a1_a2, p_a1_a2 = spearmanr(a1, a2)
    c1, acc1 = _lofo_linear_acc(a1.reshape(-1, 1), y)
    c2, acc2 = _lofo_linear_acc(a2.reshape(-1, 1), y)
    c12, acc12 = _lofo_linear_acc(np.column_stack([a1, a2]), y)

    d_ms_vowel = _cohens_d(a1[:6].tolist(), a1[6:].tolist())
    d_ms_suffix = _cohens_d(a2[:6].tolist(), a2[6:].tolist())

    # Part B: External Authentic Latin Binary Regime Contrast (Macer Floridus & Apicius)
    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))

    def _latin_regime_contrast(words: list[str]) -> dict:
        blocks = np.array_split(words, 12)
        v_rates, e_rates = [], []
        for blk in blocks:
            ws = [re.sub(r"[^a-z]", "", str(w).lower()) for w in blk]
            ws = [w for w in ws if len(w) >= 3]
            n_v = sum(1 for w in ws if any(w.endswith(s) and len(w) > len(s) + 1 for s in LAT_VERB_SUFS))
            stems = [w[:-2] for w in ws if len(w) >= 4]
            na = sum(1 for st in stems if "a" in st and "e" not in st)
            ne = sum(1 for st in stems if "e" in st and "a" not in st)
            v_rates.append(100.0 * n_v / max(len(ws), 1))
            e_rates.append(100.0 * ne / max(na + ne, 1))
        d_end_seq = _cohens_d(v_rates[:6], v_rates[6:])
        d_vow_seq = _cohens_d(e_rates[:6], e_rates[6:])
        r_ev, p_ev = spearmanr(v_rates, e_rates)
        return {
            "d_ending_first6_vs_last6": round(d_end_seq, 2),
            "d_stem_vowel_first6_vs_last6": round(d_vow_seq, 2),
            "ending_vs_stem_vowel_12blk_r": round(float(r_ev), 3),
            "ending_vs_stem_vowel_12blk_p": float(f"{p_ev:.3e}"),
        }

    macer_words = lat_data["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"]
    apicius_words = lat_data["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"]
    lat_macer = _latin_regime_contrast(macer_words)
    lat_apic = _latin_regime_contrast(apicius_words)

    out = {
        "experiment": "Exp583 (180-Figure Milestone): Dual Zodiac Solstice Physical Anchors & External Latin Regime Contrast",
        "part_a_zodiac_dual_solstice_anchors": {
            "anchor1_ve_vs_anchor2_edy_spearman_r": round(float(r_a1_a2), 4),
            "anchor1_ve_vs_anchor2_edy_p": float(f"{p_a1_a2:.3e}"),
            "lofo_12folio_anchor1_vowel_only": {"correct": c1, "acc_pct": acc1},
            "lofo_12folio_anchor2_edy_only": {"correct": c2, "acc_pct": acc2},
            "lofo_12folio_combined_dual_anchor": {"correct": c12, "acc_pct": acc12},
            "ms408_solstice_cohens_d_vowel_Ve": round(d_ms_vowel, 2),
            "ms408_solstice_cohens_d_suffix_edy": round(d_ms_suffix, 2),
            "twelve_folio_table": rows,
        },
        "part_b_external_latin_regime_contrast": {
            "Macer_Floridus_11c_12blocks": lat_macer,
            "Apicius_Recipes_12blocks": lat_apic,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp583 (180-Fig Milestone) Part A (Zodiac Dual Solstice Anchor):")
    print(f"  Anchor1 (V:e) <-> Anchor2 (-edy): r={r_a1_a2:+.4f} (p={p_a1_a2:.2e})")
    print(f"  LOFO 12-folio Solstice Acc: Anchor1={c1}/12 ({acc1}%) | Anchor2={c2}/12 ({acc2}%) | Combined={c12}/12 ({acc12}%)")
    print(f"  MS 408 Solstice Cohen's d: Stem Vowel V:e d={d_ms_vowel:+.2f} | Suffix -edy d={d_ms_suffix:+.2f}")
    print(f"Exp583 Part B (External Latin 12-Block Contrast):")
    print(f"  Macer  : Ending d={lat_macer['d_ending_first6_vs_last6']:+.2f}, Stem Vowel d={lat_macer['d_stem_vowel_first6_vs_last6']:+.2f} | r={lat_macer['ending_vs_stem_vowel_12blk_r']:+.3f} (p={lat_macer['ending_vs_stem_vowel_12blk_p']:.2e})")
    print(f"  Apicius: Ending d={lat_apic['d_ending_first6_vs_last6']:+.2f}, Stem Vowel d={lat_apic['d_stem_vowel_first6_vs_last6']:+.2f} | r={lat_apic['ending_vs_stem_vowel_12blk_r']:+.3f} (p={lat_apic['ending_vs_stem_vowel_12blk_p']:.2e})")
    return out


if __name__ == "__main__":
    run_exp583()
