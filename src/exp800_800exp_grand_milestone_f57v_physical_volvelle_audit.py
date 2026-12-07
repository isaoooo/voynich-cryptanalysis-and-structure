#!/usr/bin/env python3
"""
Exp800 (Solid 1 — 800-Experiment Grand Milestone, Track B): Direct Forensic
Audit of MS 408's Own Physical 4-Ring Volvelle (f57v) vs Exp776 Mutation
Alphabet & Exp799 Volvelle Specifications
===========================================================================
Exp799 crowned the 15c Concentric 3-Ring Volvelle (108 entries, 1 sheet) #1
(5/6 PASS) among historical pen-and-paper instruments. Remarkably, MS 408
itself contains a physical 4-ring circular wheel diagram on folio f57v!

Here we test MS 408's actual f57v rings (Ring 1 @Cc 54 tok, Ring 2 +Cc 52
single chars = 4x13, Ring 3 +Cc 30 tok, Ring 4 +Cc 33 tok) directly against:
  1. Exp776's 1-char mutation insertion alphabet (+e/+o/+l/+d, etc.) &
     substitution chars (c/s/k/t/f/p) vs MS 408 prose character background.
  2. Ring 2's exact 4x13 quadrant periodicity (lag-13 match rate vs 1,000
     random shuffles).
  3. f57v Ring 1 & Ring 3 multi-char tokens vs MS 408 Top-100 core stems,
     W4 signature parents, and Zodiac V:a/V:e dial balance.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def run_exp800() -> dict:
    print("=== Exp800 (800-Exp Grand Milestone Solid 1 — Track B): f57v Physical 4-Ring Volvelle Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    f57v_rings = {}
    prose_chars = Counter()
    prose_stems = Counter()
    for r in lines:
        if r.folio == "f57v" and r.locus_type in ("@Cc", "+Cc"):
            f57v_rings[f"Ring{r.line_id}"] = [t.word for t in r.tokens]
        elif r.locus_class == "P" and r.tokens:
            for t in r.tokens:
                st = ms_split(t.word)[0]
                if len(st) >= 3:
                    prose_stems[st] += 1
                    for ch in st:
                        prose_chars[ch] += 1

    ring_names = sorted(f57v_rings.keys(), key=lambda x: int(x.replace("Ring", "")))
    # Map line_id 2,3,4,5 -> Ring1..Ring4
    rings = {f"R{i+1}": f57v_rings[k] for i, k in enumerate(ring_names)}
    for rk, toks in rings.items():
        single_pct = 100.0 * sum(1 for w in toks if len(w) == 1) / max(len(toks), 1)
        print(f"  f57v {rk}: n={len(toks):2d} tokens | 1-char share={single_pct:5.1f}% | sample={toks[:10]}")

    # 1. Compare f57v single-char rings (R2: 52 chars = 4x13, R4: 33 tok) vs Exp776 insertion alphabet & prose bg
    r776 = json.loads((ROOT / "results/exp776_s2_mutation_character_alphabet_hand1_vs_hand3.json").read_text(encoding="utf-8"))
    ins_map = {x["char"]: x["count"] for x in r776["top_insertions"]}

    r2_chars = Counter(ch for w in rings["R2"] for ch in w)
    r4_chars = Counter(ch for w in rings["R4"] for ch in w)
    all_f57_chars = Counter(ch for toks in rings.values() for w in toks for ch in w)

    # Check exact presence of Exp776's top 4 insertions (+e, +o, +l, +d) and top sub chars (c,s,k,t,f,p) in R2 (4x13)
    top4_ins = ["e", "o", "l", "d"]
    sub_chars = ["c", "s", "k", "t", "f", "p"]
    r2_top4_cnts = {c: r2_chars[c] for c in top4_ins}
    r2_sub_cnts = {c: r2_chars[c] for c in sub_chars}
    r4_top4_cnts = {c: r4_chars[c] for c in top4_ins}

    alpha_u = sorted(set(ins_map.keys()) | set(r2_chars.keys()) | set(prose_chars.keys()))
    r_r2_ins, p_r2_ins = spearmanr([r2_chars[c] for c in alpha_u], [ins_map.get(c, 0) for c in alpha_u])
    r_r2_bg, p_r2_bg = spearmanr([r2_chars[c] for c in alpha_u], [prose_chars[c] for c in alpha_u])
    r_r4_ins, p_r4_ins = spearmanr([r4_chars[c] for c in alpha_u], [ins_map.get(c, 0) for c in alpha_u])
    r_all_ins, p_all_ins = spearmanr([all_f57_chars[c] for c in alpha_u], [ins_map.get(c, 0) for c in alpha_u])

    print(f"  1. f57v R2 (52-char 4x13) vs Exp776 Top-4 INS (+e/+o/+l/+d): {r2_top4_cnts} | Sub chars: {r2_sub_cnts}")
    print(f"     f57v R4 (33-tok inner) vs Exp776 Top-4 INS (+e/+o/+l/+d): {r4_top4_cnts}")
    print(f"     Spearman vs Exp776 INS: R2 r={r_r2_ins:+.4f} (p={p_r2_ins:.4f}) | R4 r={r_r4_ins:+.4f} (p={p_r4_ins:.4f}) | All f57v r={r_all_ins:+.4f} (p={p_all_ins:.4f}) | R2 vs ProseBg r={r_r2_bg:+.4f}")

    # 2. Ring 2 exact 4x13 Quadrant Periodicity (lag-13 exact match vs 1,000 shuffles)
    r2_seq = rings["R2"]
    L2 = len(r2_seq)
    obs_lag13 = sum(1 for i in range(L2) if r2_seq[i] == r2_seq[(i + 13) % L2]) / max(L2, 1) * 100.0
    rng = np.random.default_rng(800)
    null_lag13 = []
    for _ in range(1000):
        sh = list(r2_seq)
        rng.shuffle(sh)
        null_lag13.append(sum(1 for i in range(L2) if sh[i] == sh[(i + 13) % L2]) / max(L2, 1) * 100.0)
    null_lag13 = np.array(null_lag13)
    lag13_z = float((obs_lag13 - null_lag13.mean()) / max(null_lag13.std(ddof=1), 1e-9))
    lag13_p = float((np.sum(null_lag13 >= obs_lag13) + 1) / 1001)
    print(f"  2. f57v R2 4x13 Quadrant Periodicity (lag-13): Obs={obs_lag13:.1f}% vs Shuf={null_lag13.mean():.1f}% (z={lag13_z:+.2f}, p={lag13_p:.4f})")

    # 3. f57v Ring 1 & Ring 3 multi-char tokens vs MS 408 Top-100 & Zodiac V:a/V:e dial
    top100 = {w for w, _ in prose_stems.most_common(100)}
    multi_toks = [w for rk in ("R1", "R3") for w in rings[rk] if len(w) >= 3]
    multi_stems = [ms_split(w)[0] for w in multi_toks]
    n_in_top100 = sum(1 for s in multi_stems if s in top100)
    na = sum(1 for w in multi_toks if ("al" in w or "ar" in w or "aiin" in w or "ain" in w) and not ("ey" in w or "ee" in w or "edy" in w))
    ne = sum(1 for w in multi_toks if ("ey" in w or "ee" in w or "edy" in w) and not ("al" in w or "ar" in w or "aiin" in w or "ain" in w))
    va_pct = 100.0 * na / max(na + ne, 1)
    print(f"  3. f57v R1+R3 Multi-Char Tokens (n={len(multi_toks)}): Top-100 stems={n_in_top100}/{len(multi_stems)} ({100*n_in_top100/max(len(multi_stems),1):.1f}%) | V:a/(V:a+V:e)={va_pct:.1f}% (na={na}, ne={ne})")

    # Honest diagnostic: Does R2 contain 'e' (the #1 Exp776 insertion at 25.5%)?
    has_e_in_r2 = r2_chars["e"] > 0
    verdict = "PARTIAL_MATCH_NO_E_IN_R2" if not has_e_in_r2 else "DIRECT_MATCH"
    print(f"  Honest Verdict: {verdict} (R2 has 'o'={r2_chars['o']}, 'l'={r2_chars['l']}, 'd'={r2_chars['d']}, 'e'={r2_chars['e']})")

    res = {
        "experiment": "Exp800_800Exp_Grand_Milestone_f57v_Physical_Volvelle_Audit",
        "ring_counts": {k: len(v) for k, v in rings.items()},
        "r2_top4_ins_counts": r2_top4_cnts,
        "r2_sub_counts": r2_sub_cnts,
        "r4_top4_ins_counts": r4_top4_cnts,
        "alphabet_correlations": {
            "r2_vs_exp776_ins_r": round(float(r_r2_ins), 4), "r2_vs_exp776_ins_p": round(float(p_r2_ins), 4),
            "r4_vs_exp776_ins_r": round(float(r_r4_ins), 4), "r4_vs_exp776_ins_p": round(float(p_r4_ins), 4),
            "all_f57v_vs_exp776_ins_r": round(float(r_all_ins), 4), "all_f57v_vs_exp776_ins_p": round(float(p_all_ins), 4),
            "r2_vs_prose_bg_r": round(float(r_r2_bg), 4),
        },
        "r2_4x13_periodicity": {
            "obs_lag13_pct": round(obs_lag13, 1),
            "null_lag13_pct": round(float(null_lag13.mean()), 1),
            "z_score": round(lag13_z, 2),
            "perm_p": round(lag13_p, 4),
        },
        "r1_r3_multichar_profile": {
            "n_tokens": len(multi_toks),
            "top100_stem_pct": round(100.0 * n_in_top100 / max(len(multi_stems), 1), 1),
            "va_pct": round(va_pct, 1),
            "na": na, "ne": ne,
        },
        "verdict": verdict,
    }
    out_p = ROOT / "results/exp800_800exp_grand_milestone_f57v_physical_volvelle_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp800()
