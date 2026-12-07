#!/usr/bin/env python3
"""
Exp854 (Solid 1 — Track B): Adjacent-Word 3x3 Ring-Transition Domino &
Line-Wrap Reset Audit on the 108-Slot (18 x 72 x 18) Volvelle
=============================================================================
Exp851 showed that all 3 physical rings carry blind Odd->Even-replicated
line-position gradients. Here we test ALL 9 adjacent-word ring transitions
(R_a(t) -> R_b(t+1), for a,b in {R1, R2, R3}) under the 108-slot volvelle:
  1. Within-Line Adjacent Pairs (w_j -> w_{j+1}) vs 100x shuffle null
     (excess MI in bits, z-score, empirical p-value).
  2. Mid-Paragraph Line-Wrap Pairs (w_last(i) -> w_0(i+1)) vs 100x shuffle
     null, plus exact Line-Wrap Retention (%).
Which exact physical ring-to-ring transition drives MS 408's famous domino
coupling and resets completely at right-margin line breaks?
Zero historical plaintext words are claimed.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    mutual_info,
    strip_with_rings,
)


def excess_mi_perm(pairs: list[tuple[str, str]], rng: np.random.Generator, n_perm: int = 100) -> dict:
    obs = mutual_info(pairs)
    xs = [a for a, _ in pairs]
    ys = np.array([b for _, b in pairs], dtype=object)
    nulls = []
    for _ in range(n_perm):
        yp = rng.permutation(ys)
        nulls.append(mutual_info(list(zip(xs, yp))))
    null_m = float(np.mean(nulls))
    null_s = float(np.std(nulls)) + 1e-9
    exc = obs - null_m
    z = exc / null_s
    p = (sum(1 for v in nulls if v >= obs) + 1) / (n_perm + 1.0)
    return {
        "n_pairs": len(pairs),
        "raw_mi": round(obs, 5),
        "null_mi": round(null_m, 5),
        "excess_mi": round(exc, 5),
        "z": round(float(z), 2),
        "p": round(float(p), 4),
    }


def run_exp854() -> dict:
    print("=== Exp854 (Solid 1 — Track B): Adjacent-Word 3x3 Ring-Transition Domino & Wrap-Reset Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_list, r2_list, r3_list, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_list if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_list if s], key=len, reverse=True)
    r2_set = set(r2_list)

    def to_triple(w: str) -> tuple[str, str, str]:
        p, st, s = strip_with_rings(w, r1_s, r3_s)
        return (p, st if st in r2_set else "<OOV>", s)

    inline_pairs = {(a, b): [] for a in range(3) for b in range(3)}
    wrap_pairs = {(a, b): [] for a in range(3) for b in range(3)}

    prev_fol = None
    prev_last = None
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            prev_last = None
            continue
        ts = [to_triple(t.word) for t in r.tokens]
        # Within-line adjacent pairs
        for j in range(len(ts) - 1):
            t1, t2 = ts[j], ts[j + 1]
            for a in range(3):
                for b in range(3):
                    inline_pairs[(a, b)].append((t1[a], t2[b]))
        # Mid-paragraph continuing line-wrap pairs
        is_cont = r.locus_type.startswith("+") and r.folio == prev_fol and prev_last is not None
        if is_cont:
            t1, t2 = prev_last, ts[0]
            for a in range(3):
                for b in range(3):
                    wrap_pairs[(a, b)].append((t1[a], t2[b]))
        prev_fol = r.folio
        prev_last = ts[-1]

    rng = np.random.default_rng(854)
    names = ["R1", "R2", "R3"]
    matrix = {}
    ranked = []
    for a in range(3):
        for b in range(3):
            key = f"{names[a]}_to_{names[b]}"
            inl = excess_mi_perm(inline_pairs[(a, b)], rng, n_perm=100)
            wrp = excess_mi_perm(wrap_pairs[(a, b)], rng, n_perm=100)
            ret = round(100.0 * wrp["excess_mi"] / max(inl["excess_mi"], 1e-6), 1) if inl["excess_mi"] > 0.005 else None
            matrix[key] = {"within_line": inl, "line_wrap": wrp, "wrap_retention_pct": ret}
            ranked.append((key, inl["excess_mi"], inl["z"], wrp["excess_mi"], wrp["p"], ret))

    ranked.sort(key=lambda x: x[1], reverse=True)
    for k, ex_i, zi, ex_w, pw, ret in ranked:
        print(
            f"  [{k:8s}] Within-Line Excess={ex_i:+.5f}b (z={zi:+6.2f}) | "
            f"Wrap Excess={ex_w:+.5f}b (p={pw:.4f}) | Retention={ret}%"
        )

    top_ch = ranked[0][0]
    seam = matrix["R3_to_R1"]
    stem = matrix["R2_to_R2"]
    print(
        f"  #1 Domino Channel: {top_ch} (Excess={ranked[0][1]:+.5f}b, z={ranked[0][2]:+.2f}, Wrap Ret={ranked[0][5]}%) | "
        f"Seam R3->R1 vs Stem R2->R2 ratio = {seam['within_line']['excess_mi'] / max(stem['within_line']['excess_mi'], 1e-6):.2f}x"
    )

    res = {
        "experiment": "Exp854_Adjacent_Word_3Ring_Transition_Domino_Mapping",
        "matrix_3x3": matrix,
        "top_channel": top_ch,
        "seam_r3_to_r1_excess_mi": seam["within_line"]["excess_mi"],
        "seam_r3_to_r1_z": seam["within_line"]["z"],
        "seam_r3_to_r1_wrap_p": seam["line_wrap"]["p"],
        "seam_r3_to_r1_wrap_ret_pct": seam["wrap_retention_pct"],
        "stem_r2_to_r2_excess_mi": stem["within_line"]["excess_mi"],
        "seam_vs_stem_ratio": round(seam["within_line"]["excess_mi"] / max(stem["within_line"]["excess_mi"], 1e-6), 2),
    }
    out_p = ROOT / "results/exp854_adjacent_word_3ring_transition_domino_mapping.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp854()
