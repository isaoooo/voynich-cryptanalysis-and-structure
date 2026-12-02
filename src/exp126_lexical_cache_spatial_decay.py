#!/usr/bin/env python3
"""
Experiment 126: Lexical Cache Spatial Decay Curve — Measuring the Scribe's Working-Memory
& *Vorlage* Production Horizon (Within-Folio Line Lags `1..20`, Recto->Verso, Conjoint
Bifolio, Adjacent Non-Conjoint Folio & Cross-Quire Baselines).

Measures exact lexical recurrence excess (`P(word repeats at lag d) / P(same-dialect cross-quire null)`)
across physical codicological distances:
  1. Within-folio line lag `d = 1, 2, 3, 5, 8, 12, 18` lines
  2. Same-leaf Recto -> Verso (`fXr -> fXv`)
  3. Same-bifolio conjoint partner (`($Q, $B)` match, different leaf)
  4. Same-quire non-conjoint folio
  5. Different-quire same-dialect baseline
Fits the within-folio exponential decay half-life (in lines) to measure the scribe's working-memory
and sheet-level production horizon!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def _jaccard_rare(s1: set[str], s2: set[str]) -> float:
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / max(len(s1 | s2), 1)


def run_exp126() -> dict:
    print("=" * 72)
    print("EXP 126: LEXICAL CACHE SPATIAL DECAY CURVE & WORKING-MEMORY HORIZON")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    # Count global word frequencies; focus on content/medium words (`2 <= count <= 40`) to remove universal function words!
    w_cnt = Counter(t.word for l in lines if l.locus_class == "P" for t in l.tokens)
    content_vocab = {w for w, c in w_cnt.items() if 2 <= c <= 40}

    by_folio_lines = defaultdict(list)
    by_folio_sets = defaultdict(set)
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 2:
            cset = {t.word for t in l.tokens if t.word in content_vocab}
            by_folio_lines[l.folio].append(cset)
            by_folio_sets[l.folio].update(cset)

    # [126A] Within-folio line-lag decay (`d = 1, 2, 3, 5, 8, 12, 18`)
    lags = [1, 2, 3, 5, 8, 12, 18]
    lag_vals = {d: [] for d in lags}
    for fol, lsets in sorted(by_folio_lines.items()):
        nL = len(lsets)
        for d in lags:
            for i in range(nL - d):
                if lsets[i] and lsets[i + d]:
                    lag_vals[d].append(_jaccard_rare(lsets[i], lsets[i + d]))

    # Cross-folio same-dialect baseline for line-pair Jaccard (`3,000` random cross-quire line pairs)
    rng = np.random.default_rng(12601)
    by_lang_lines = defaultdict(list)
    for fol, lsets in by_folio_lines.items():
        lang = fmeta.get(fol, {}).get("L", "?")
        q = fmeta.get(fol, {}).get("Q", "?")
        if lang in ("A", "B") and q != "?":
            for s in lsets:
                if s:
                    by_lang_lines[lang].append((q, s))
    base_line_j = []
    for lang in ("A", "B"):
        pool = by_lang_lines[lang]
        for _ in range(1500):
            i, j = int(rng.integers(0, len(pool))), int(rng.integers(0, len(pool)))
            if pool[i][0] != pool[j][0]:
                base_line_j.append(_jaccard_rare(pool[i][1], pool[j][1]))
    base_line_mean = float(np.mean(base_line_j))

    lag_summary = {}
    xs_fit, ys_fit = [], []
    for d in lags:
        m = float(np.mean(lag_vals[d]))
        ratio = m / max(base_line_mean, 1e-8)
        excess = max(m - base_line_mean, 1e-6)
        lag_summary[f"lag_{d}"] = {
            "n_line_pairs": len(lag_vals[d]),
            "mean_content_jaccard": round(m, 5),
            "enrichment_vs_cross_quire": round(ratio, 2),
        }
        xs_fit.append(float(d))
        ys_fit.append(math.log(excess))
    r_decay, p_decay = spearmanr(xs_fit, [lag_summary[f"lag_{d}"]["mean_content_jaccard"] for d in lags])
    # Linear fit on log(excess) -> slope k -> half-life = ln(2) / (-k)
    slope = float(np.polyfit(xs_fit, ys_fit, 1)[0])
    half_life_lines = round(math.log(2.0) / max(-slope, 1e-4), 2) if slope < -1e-4 else 99.0

    # [126B] Macro Codicological Scale Decay (Folio-pair Jaccard across Recto->Verso, Conjoint Bifolio, Same-Quire, Diff-Quire)
    import re
    fols = sorted([f for f in by_folio_sets if len(by_folio_sets[f]) >= 10 and fmeta.get(f, {}).get("L") in ("A", "B")])
    rv_j, conj_j, sameq_j, diffq_j = [], [], [], []
    for i in range(len(fols)):
        f1 = fols[i]
        m1 = fmeta[f1]
        leaf1 = re.match(r"f\d+", f1).group(0) if re.match(r"f\d+", f1) else f1
        for j in range(i + 1, len(fols)):
            f2 = fols[j]
            m2 = fmeta[f2]
            if m1.get("L") != m2.get("L"):
                continue
            jac = _jaccard_rare(by_folio_sets[f1], by_folio_sets[f2])
            leaf2 = re.match(r"f\d+", f2).group(0) if re.match(r"f\d+", f2) else f2
            if leaf1 == leaf2:
                rv_j.append(jac)
            elif m1.get("Q") == m2.get("Q") and m1.get("B") == m2.get("B") and m1.get("B") not in (None, "?", ""):
                conj_j.append(jac)
            elif m1.get("Q") == m2.get("Q"):
                sameq_j.append(jac)
            else:
                diffq_j.append(jac)

    macro_scales = {
        "SameLeaf_Recto_Verso": {"n_pairs": len(rv_j), "mean_jaccard": round(float(np.mean(rv_j)), 5), "enrichment_vs_diff_quire": round(float(np.mean(rv_j)) / max(float(np.mean(diffq_j)), 1e-8), 2)},
        "SameBifolio_Conjoint_Sheet": {"n_pairs": len(conj_j), "mean_jaccard": round(float(np.mean(conj_j)), 5), "enrichment_vs_diff_quire": round(float(np.mean(conj_j)) / max(float(np.mean(diffq_j)), 1e-8), 2)},
        "SameQuire_NonConjoint": {"n_pairs": len(sameq_j), "mean_jaccard": round(float(np.mean(sameq_j)), 5), "enrichment_vs_diff_quire": round(float(np.mean(sameq_j)) / max(float(np.mean(diffq_j)), 1e-8), 2)},
        "DiffQuire_SameDialect_Baseline": {"n_pairs": len(diffq_j), "mean_jaccard": round(float(np.mean(diffq_j)), 5), "enrichment_vs_diff_quire": 1.0},
    }

    print(f"\n[126A] Within-Folio Content-Word Cache Decay (Cross-Quire Line Baseline = {base_line_mean:.5f}):")
    for d in lags:
        s = lag_summary[f"lag_{d}"]
        print(f"  Lag {d:2d} lines: Jaccard={s['mean_content_jaccard']:.5f} ({s['enrichment_vs_cross_quire']:5.2f}x null, n={s['n_line_pairs']:,})")
    print(f"  Monotonic Decay Spearman r = {r_decay:+.3f} (p={p_decay:.4f}) | Fitted Exponential Half-Life = {half_life_lines:.1f} lines")
    print(f"\n[126B] Macro Codicological Scale Decay (Same-Dialect Content Jaccard):")
    for k, v in macro_scales.items():
        print(f"  {k:32s}: Jaccard={v['mean_jaccard']:.5f} ({v['enrichment_vs_diff_quire']:4.2f}x baseline, n={v['n_pairs']})")

    out = {
        "126A_within_folio_line_lag_decay": {
            "cross_quire_line_baseline_jaccard": round(base_line_mean, 5),
            "lags": lag_summary,
            "decay_spearman_r": round(float(r_decay), 4),
            "decay_spearman_p": float(p_decay),
            "exponential_half_life_lines": half_life_lines,
        },
        "126B_codicological_scale_decay": macro_scales,
    }
    (ROOT / "results/exp126_lexical_cache_spatial_decay.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp126_lexical_cache_spatial_decay.json")
    return out


if __name__ == "__main__":
    run_exp126()
