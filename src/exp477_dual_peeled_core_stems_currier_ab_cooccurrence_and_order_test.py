#!/usr/bin/env python3
"""
Exp477: Currier A vs. Currier B Core-Stem Co-Occurrence, Line-Position Invariance,
and Directed Stem-Bigram Syntax!

Tests on Dual-Peeled Core Stems across Currier A vs Currier B prose lines:
  1. Shared Core-Stem Frequency Correlation (Top-100 stems, Spearman r) & Top-100 Jaccard
     vs Raw words (does dual-peeling unify Currier A and B vocabulary?).
  2. Line-Position Invariance: Across all core stems occurring >= 20x in BOTH Currier A
     and Currier B, do the SAME core stems occupy the exact same left-to-right line
     position (mean rel_pos in [0, 1]) in A and B?
  3. Within-Line Directed Stem-Bigram Alignment: Among top-30 shared core stems, do the
     same directed pairs (A->B > B->A) agree in direction between Currier A and Currier B?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp477_dual_peeled_core_stems_currier_ab_cooccurrence_and_order_test.json"
ROT_PREFS = ("qo", "ch", "sh", "o", "d")
CLOSE_SUFS = ("aiin", "edy", "ain", "iin", "ey", "dy", "ol", "or", "al", "ar", "in", "am", "om", "ym", "m", "g", "y", "r", "l", "n", "s")


def _dual_peel(w: str) -> str:
    s = w
    for p in ROT_PREFS:
        if s.startswith(p) and len(s) > len(p) + 2:
            s = s[len(p):]
            break
    for sf in CLOSE_SUFS:
        if s.endswith(sf) and len(s) > len(sf) + 1:
            s = s[:-len(sf)]
            break
    return s


def run_exp477() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    raw_A, raw_B = Counter(), Counter()
    pl_A, pl_B = Counter(), Counter()
    pos_A, pos_B = defaultdict(list), defaultdict(list)
    bg_A, bg_B = Counter(), Counter()

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        lang = str(ln.language or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or lang not in ("A", "B"):
            continue
        ps = [_dual_peel(w) for w in ws]
        L = len(ps)
        if lang == "A":
            raw_A.update(ws)
            pl_A.update(ps)
            for i, st in enumerate(ps):
                pos_A[st].append(i / max(L - 1, 1))
                if i + 1 < L and ps[i] != ps[i + 1]:
                    bg_A[(ps[i], ps[i + 1])] += 1
        else:
            raw_B.update(ws)
            pl_B.update(ps)
            for i, st in enumerate(ps):
                pos_B[st].append(i / max(L - 1, 1))
                if i + 1 < L and ps[i] != ps[i + 1]:
                    bg_B[(ps[i], ps[i + 1])] += 1

    # 1. Top-100 Jaccard: Raw vs Dual-Peeled
    top100_raw_A = {w for w, _ in raw_A.most_common(100)}
    top100_raw_B = {w for w, _ in raw_B.most_common(100)}
    jacc_raw = len(top100_raw_A & top100_raw_B) / len(top100_raw_A | top100_raw_B)

    top100_pl_A = {w for w, _ in pl_A.most_common(100)}
    top100_pl_B = {w for w, _ in pl_B.most_common(100)}
    jacc_pl = len(top100_pl_A & top100_pl_B) / len(top100_pl_A | top100_pl_B)

    # Frequency correlation across union of top-100 dual-peeled stems
    union_pl = sorted(top100_pl_A | top100_pl_B)
    r_freq, p_freq = spearmanr([pl_A[s] for s in union_pl], [pl_B[s] for s in union_pl])

    # 2. Line-Position Invariance across stems occurring >= 20x in BOTH A and B
    shared_ge20 = sorted(s for s in pl_A if pl_A[s] >= 20 and pl_B[s] >= 20)
    pA_means = [float(np.mean(pos_A[s])) for s in shared_ge20]
    pB_means = [float(np.mean(pos_B[s])) for s in shared_ge20]
    r_pos, p_pos = spearmanr(pA_means, pB_means)

    # 3. Directed Stem-Bigram Flux Alignment (Currier A vs Currier B) among top-30 shared stems
    top30_shared = sorted(shared_ge20, key=lambda s: -(pl_A[s] + pl_B[s]))[:30]
    flux_A, flux_B = [], []
    agree = nz = 0
    top_dir_pairs = []
    for i in range(len(top30_shared)):
        for j in range(i + 1, len(top30_shared)):
            a, b = top30_shared[i], top30_shared[j]
            ab_A, ba_A = bg_A[(a, b)], bg_A[(b, a)]
            ab_B, ba_B = bg_B[(a, b)], bg_B[(b, a)]
            if (ab_A + ba_A) >= 4 and (ab_B + ba_B) >= 4:
                fa = (ab_A - ba_A) / (ab_A + ba_A)
                fb = (ab_B - ba_B) / (ab_B + ba_B)
                flux_A.append(fa)
                flux_B.append(fb)
                if fa != 0 and fb != 0:
                    nz += 1
                    if fa * fb > 0:
                        agree += 1
                if fa * fb > 0 and abs(fa) >= 0.3 and abs(fb) >= 0.3:
                    dom = f"{a}->{b}" if fa > 0 else f"{b}->{a}"
                    top_dir_pairs.append({
                        "pair": dom,
                        "currierA": f"{max(ab_A, ba_A)}-{min(ab_A, ba_A)}",
                        "currierB": f"{max(ab_B, ba_B)}-{min(ab_B, ba_B)}",
                        "mean_asym": round(0.5 * (abs(fa) + abs(fb)), 3),
                    })
    top_dir_pairs.sort(key=lambda d: -d["mean_asym"])
    r_bg, p_bg = spearmanr(flux_A, flux_B) if len(flux_A) >= 5 else (0.0, 1.0)

    result = {
        "experiment": "Exp477",
        "currier_ab_top100_jaccard": {
            "raw_words_jaccard": round(jacc_raw, 4),
            "dual_peeled_stems_jaccard": round(jacc_pl, 4),
            "jaccard_gain_ratio": round(jacc_pl / max(jacc_raw, 1e-9), 3),
            "dual_peeled_freq_spearman_r": round(float(r_freq), 4),
            "dual_peeled_freq_p": float(p_freq),
        },
        "currier_ab_line_position_invariance": {
            "n_shared_stems_ge20": len(shared_ge20),
            "spearman_r": round(float(r_pos), 4),
            "p_value": float(p_pos),
        },
        "currier_ab_directed_stem_bigram_alignment": {
            "n_tested_pairs_ge4_each": len(flux_A),
            "spearman_r": round(float(r_bg), 4),
            "p_value": float(p_bg),
            "sign_agreement": f"{agree}/{nz}",
            "top8_universal_directed_pairs": top_dir_pairs[:8],
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp477 (Dual-Peeled Core Stems: Currier A vs B Syntax & Order) saved to {OUT_JSON}")
    j = result["currier_ab_top100_jaccard"]
    print(f"  Top-100 Jaccard: Raw={j['raw_words_jaccard']:.3f} -> Dual-Peeled={j['dual_peeled_stems_jaccard']:.3f} ({j['jaccard_gain_ratio']:.2f}x) | freq r={j['dual_peeled_freq_spearman_r']:+.4f} (p={j['dual_peeled_freq_p']:.2e})")
    lp = result["currier_ab_line_position_invariance"]
    print(f"  Line-Position Invariance (n={lp['n_shared_stems_ge20']}): r={lp['spearman_r']:+.4f} (p={lp['p_value']:.3e})")
    bg = result["currier_ab_directed_stem_bigram_alignment"]
    print(f"  Directed Stem-Bigram A vs B (n={bg['n_tested_pairs_ge4_each']} pairs): r={bg['spearman_r']:+.4f} (p={bg['p_value']:.4f}) | sign_agree={bg['sign_agreement']}")
    for d in bg["top8_universal_directed_pairs"][:5]:
        print(f"    {d['pair']:14s}: A={d['currierA']:6s} | B={d['currierB']:6s}")
    return result


if __name__ == "__main__":
    run_exp477()
