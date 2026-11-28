#!/usr/bin/env python3
"""
Experiment 33: Vertical ("Directly Above") Visual Self-Citation Priming Test.

Adjudicates between two competing explanations for `exp17`'s cross-line `d=1` stem priming
(`z = +10.79` between adjacent lines `Line k` and `Line k+1`):
  - **Hypothesis V1 (Physical Vertical Visual Self-Citation)**: While writing word `v` at
    horizontal position `x` on `Line k+1`, the scribe glances straight UP at the word `u`
    physically above it (`|char_x(u) - char_x(v)| <= 0.12`) and copies/mutates it (`d=0` or `d=1`).
    -> Prediction: Vertically aligned pairs (`|dx| <= 0.12`) should have HIGHER exact/Lev-1/stem-4
       similarity than horizontally distant pairs (`|dx| >= 0.35`) on the EXACT SAME adjacent line pair!
  - **Hypothesis V2 (Line-Wide / Topical Lexical Memory)**: Cross-line persistence reflects
    short-term mental/topical vocabulary memory across the whole line, independent of vertical
    column alignment.
    -> Prediction: Vertically aligned pairs should match horizontally shuffled interior pairs (`p > 0.05`).

Strict Anti-Confounding Control:
  - Evaluates ONLY interior tokens (`1 <= pos <= L - 2`, excluding line-initial `pos == 0` and
    line-final `pos == L - 1` so line-start `d-/q-` and line-final `-m` NEVER create fake
    columnar similarity!).
  - Null distribution: `2,000x` **within-line interior word-order permutation** on `Line k+1`
    (holds `Line k` and `Line k+1`'s exact bag of words and cross-line similarity 100% constant,
    shuffling ONLY horizontal coordinates!).
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp17_cross_line_stem_and_lexical_priming import build_lev1_and_stem4_sets


def char_midpoints(words: list[str]) -> list[float]:
    """Returns normalized physical horizontal center `x in [0, 1]` of each word along a line."""
    tot = sum(len(w) for w in words) + max(len(words) - 1, 0)
    if tot <= 0:
        return [0.5] * len(words)
    pos = 0.0
    mids = []
    for w in words:
        mids.append((pos + 0.5 * len(w)) / tot)
        pos += len(w) + 1.0
    return mids


def run_exp33():
    print("\n=== EXP 33: VERTICAL ('DIRECTLY ABOVE') VISUAL PRIMING VS. LINE-WIDE MEMORY ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]

    all_vocab = sorted({t.word for ln in p_lines for t in ln.tokens})
    lev1_map, stem4_map = build_lev1_and_stem4_sets(all_vocab)
    w2i = {w: i for i, w in enumerate(all_vocab)}
    lev1_sets = [set(w2i[v] for v in lev1_map.get(w, set())) for w in all_vocab]
    stem4_sets = [set(w2i[v] for v in stem4_map.get(w, set())) for w in all_vocab]

    # Collect consecutive mid-paragraph line pairs `(Line k, Line k+1)` with >= 5 tokens each
    # (so interior `1..L-2` has >= 3 tokens on both lines, zero boundary confounding!)
    adj_pairs = []
    for i in range(len(p_lines) - 1):
        la, lb = p_lines[i], p_lines[i + 1]
        if la.folio != lb.folio or la.is_para_end_line or lb.is_para_start_line:
            continue
        wa = [t.word for t in la.tokens]
        wb = [t.word for t in lb.tokens]
        if len(wa) >= 5 and len(wb) >= 5:
            xa = char_midpoints(wa)[1:-1]
            xb = char_midpoints(wb)[1:-1]
            ia = [w2i[w] for w in wa[1:-1]]
            ib = [w2i[w] for w in wb[1:-1]]
            adj_pairs.append((ia, xa, ib, xb))

    # Precompute pair-level exact / lev1 / stem4 indicator matrices for ultra-fast 2,000x permutation!
    precomp = []
    for ia, xa, ib, xb in adj_pairs:
        na, nb = len(ia), len(ib)
        ex_m = np.zeros((na, nb), dtype=np.int8)
        l1_m = np.zeros((na, nb), dtype=np.int8)
        s4_m = np.zeros((na, nb), dtype=np.int8)
        for p_i, u in enumerate(ia):
            l1u = lev1_sets[u]
            s4u = stem4_sets[u]
            for p_j, v in enumerate(ib):
                if u == v:
                    ex_m[p_i, p_j] = 1
                else:
                    if v in l1u:
                        l1_m[p_i, p_j] = 1
                    if v in s4u:
                        s4_m[p_i, p_j] = 1
        dx = np.abs(np.array(xa)[:, None] - np.array(xb)[None, :])
        vert_mask = (dx <= 0.12)
        diag_mask = (dx >= 0.35)
        precomp.append((ex_m, l1_m, s4_m, vert_mask, diag_mask, nb))

    def eval_alignment(perms=None):
        v_n = d_n = 0
        v_ex = v_l1 = v_s4 = 0
        d_ex = d_l1 = d_s4 = 0
        for idx, (ex_m, l1_m, s4_m, vm, dm, nb) in enumerate(precomp):
            if perms is not None:
                p = perms[idx]
                ex_c, l1_c, s4_c = ex_m[:, p], l1_m[:, p], s4_m[:, p]
            else:
                ex_c, l1_c, s4_c = ex_m, l1_m, s4_m
            v_n += int(vm.sum())
            d_n += int(dm.sum())
            v_ex += int(ex_c[vm].sum()); v_l1 += int(l1_c[vm].sum()); v_s4 += int(s4_c[vm].sum())
            d_ex += int(ex_c[dm].sum()); d_l1 += int(l1_c[dm].sum()); d_s4 += int(s4_c[dm].sum())
        return (
            v_n, d_n,
            100.0 * v_ex / max(v_n, 1), 100.0 * d_ex / max(d_n, 1),
            100.0 * v_l1 / max(v_n, 1), 100.0 * d_l1 / max(d_n, 1),
            100.0 * v_s4 / max(v_n, 1), 100.0 * d_s4 / max(d_n, 1),
        )

    v_n, d_n, v_ex, d_ex, v_l1, d_l1, v_s4, d_s4 = eval_alignment(None)

    rng = np.random.default_rng(3301)
    n_perm = 1000
    null_v_ex = np.empty(n_perm, dtype=np.float64)
    null_v_l1 = np.empty(n_perm, dtype=np.float64)
    null_v_s4 = np.empty(n_perm, dtype=np.float64)
    for r in range(n_perm):
        perms = [rng.permutation(item[5]) for item in precomp]
        _, _, nv_ex, _, nv_l1, _, nv_s4, _ = eval_alignment(perms)
        null_v_ex[r] = nv_ex
        null_v_l1[r] = nv_l1
        null_v_s4[r] = nv_s4

    def summarize(obs_v, obs_d, nulls):
        mu = float(nulls.mean())
        sd = float(nulls.std()) + 1e-12
        z = (obs_v - mu) / sd
        p = float((1 + int(np.sum(nulls >= obs_v - 1e-12))) / (n_perm + 1))
        return {
            "vertically_aligned_dx_le_012_pct": round(obs_v, 4),
            "horizontally_distant_dx_ge_035_pct": round(obs_d, 4),
            "within_line_horiz_shuf_null_pct": round(mu, 4),
            "vertical_excess_over_null_pct": round(obs_v - mu, 4),
            "z_score": round(z, 2),
            "perm_p_vertical_gt_null": round(p, 5),
        }

    res_ex = summarize(v_ex, d_ex, null_v_ex)
    res_l1 = summarize(v_l1, d_l1, null_v_l1)
    res_s4 = summarize(v_s4, d_s4, null_v_s4)

    print(
        f"  [33] Interior Adjacent-Line Pairs (n={len(precomp)} line pairs; {v_n} vertical vs {d_n} distant word pairs):\n"
        f"       Exact Repeat: Vertical={res_ex['vertically_aligned_dx_le_012_pct']:.3f}% vs Distant={res_ex['horizontally_distant_dx_ge_035_pct']:.3f}% (null={res_ex['within_line_horiz_shuf_null_pct']:.3f}%, z={res_ex['z_score']:+.2f}, p={res_ex['perm_p_vertical_gt_null']:.4f})\n"
        f"       Lev-1 (d=1) : Vertical={res_l1['vertically_aligned_dx_le_012_pct']:.3f}% vs Distant={res_l1['horizontally_distant_dx_ge_035_pct']:.3f}% (null={res_l1['within_line_horiz_shuf_null_pct']:.3f}%, z={res_l1['z_score']:+.2f}, p={res_l1['perm_p_vertical_gt_null']:.4f})\n"
        f"       4-Char Stem : Vertical={res_s4['vertically_aligned_dx_le_012_pct']:.3f}% vs Distant={res_s4['horizontally_distant_dx_ge_035_pct']:.3f}% (null={res_s4['within_line_horiz_shuf_null_pct']:.3f}%, z={res_s4['z_score']:+.2f}, p={res_s4['perm_p_vertical_gt_null']:.4f})"
    )

    out = {
        "n_adjacent_interior_line_pairs": len(precomp),
        "n_vertical_word_pairs_dx_le_012": int(v_n),
        "n_distant_word_pairs_dx_ge_035": int(d_n),
        "exact_repeat": res_ex,
        "levenshtein_1_variant_d1": res_l1,
        "shared_4char_stem": res_s4,
    }
    (ROOT / "results/exp33_vertical_visual_priming.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp33()
