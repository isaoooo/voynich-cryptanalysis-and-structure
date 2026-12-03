#!/usr/bin/env python3
"""
Exp377: Complete 5x5 = 25-Pair Cross-Word 5-Dial Transition Matrix (`Dial_i(w_t) -> Dial_j(w_{t+1})`)
Strictly Within-Line vs. Across Mid-Paragraph Line Wraps!

Now that Exp362-Exp366 proved the 5-Dial Tuple `(P, G, V, RF, S)` is 100% causally sufficient
as MS 408's functional word unit, this experiment measures ALL 25 cross-word sequential dial
couplings `I(Dial_i(w_t); Dial_j(w_{t+1}))` (with finite-sample shuffle bias subtraction!) BOTH:
  1. Strictly Within-Line (`w_t -> w_{t+1}` on the same physical line), AND
  2. Strictly Across Mid-Paragraph Line Wraps (`last word of line L -> first word of line L+1`
     within the SAME paragraph, excluding paragraph breaks!)!

Answers two foundational questions:
  - Which exact dial-to-dial channels carry MS 408's cross-word sequential syntax?
    (e.g., `S_t -> P_{t+1}` suffix-to-prefix domino vs. `P_t -> P_{t+1}` prefix harmony vs.
    `S_t -> S_{t+1}` suffix harmony!)
  - Does EVERY SINGLE ONE of the 25 cross-word dial channels reset at mid-paragraph line wraps,
    or does ANY dial channel (like `P_t -> P_{t+1}` or `S_t -> S_{t+1}` folio/topic harmony)
    survive across line breaks?!
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp377_5dial_bigram_transition_grammar_and_markov_predictability.json"

SLOT_NAMES = ["P", "G", "V", "RF", "S"]


def _mi_bias_corrected(pairs: list[tuple[str, str]], rng: random.Random, n_shuf: int = 20) -> tuple[float, float]:
    n = len(pairs)
    if n < 10:
        return 0.0, 0.0

    def _raw_mi(ps):
        cx = Counter(x for x, _ in ps)
        cy = Counter(y for _, y in ps)
        cxy = Counter(ps)
        mi = 0.0
        for (x, y), c in cxy.items():
            p = c / n
            mi += p * math.log2(p / ((cx[x] / n) * (cy[y] / n)))
        return float(mi)

    obs = _raw_mi(pairs)
    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    nulls = []
    for _ in range(n_shuf):
        rng.shuffle(ys)
        nulls.append(_raw_mi(list(zip(xs, ys))))
    null_mean = float(np.mean(nulls))
    return max(0.0, obs - null_mean), obs


def run_exp377() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    inline_pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    wrap_pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    prev_folio = None
    prev_last_tup = None
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            prev_folio = None
            prev_last_tup = None
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        tups = [_extract_5slots(w, sub_map) for w in ws]

        # Mid-paragraph wrap: same folio, NOT a paragraph start line
        if prev_folio == ln.folio and prev_last_tup is not None and not ln.is_para_start_line:
            wrap_pairs.append((prev_last_tup, tups[0]))

        for i in range(len(tups) - 1):
            inline_pairs.append((tups[i], tups[i + 1]))

        prev_folio = ln.folio
        prev_last_tup = tups[-1]

    rng = random.Random(377)
    matrix_rows = []
    sum_inline = 0.0
    sum_wrap = 0.0

    for i, si in enumerate(SLOT_NAMES):
        for j, sj in enumerate(SLOT_NAMES):
            in_p = [(a[i], b[j]) for a, b in inline_pairs]
            wr_p = [(a[i], b[j]) for a, b in wrap_pairs]
            mi_in, raw_in = _mi_bias_corrected(in_p, rng, n_shuf=20)
            mi_wr, raw_wr = _mi_bias_corrected(wr_p, rng, n_shuf=20)
            sum_inline += mi_in
            sum_wrap += mi_wr
            ret_pct = round(100.0 * mi_wr / max(mi_in, 1e-6), 1) if mi_in > 0.002 else 0.0
            matrix_rows.append({
                "transition": f"{si}_t -> {sj}_t+1",
                "from_dial": si,
                "to_dial": sj,
                "inline_mi_bits": round(mi_in, 5),
                "wrap_mi_bits": round(mi_wr, 5),
                "wrap_retention_pct": ret_pct,
                "inline_minus_wrap_bits": round(mi_in - mi_wr, 5),
            })

    matrix_rows.sort(key=lambda x: x["inline_mi_bits"], reverse=True)
    # Identify channels that reset vs channels that survive wrap (topic harmony!)
    s_to_p = next(r for r in matrix_rows if r["transition"] == "S_t -> P_t+1")
    p_to_p = next(r for r in matrix_rows if r["transition"] == "P_t -> P_t+1")
    s_to_s = next(r for r in matrix_rows if r["transition"] == "S_t -> S_t+1")

    result = {
        "experiment": "Exp377",
        "n_inline_bigrams": len(inline_pairs),
        "n_midpara_wrap_bigrams": len(wrap_pairs),
        "total_25pair_inline_mi_bits": round(sum_inline, 4),
        "total_25pair_wrap_mi_bits": round(sum_wrap, 4),
        "overall_wrap_retention_pct": round(100.0 * sum_wrap / max(sum_inline, 1e-12), 1),
        "key_channels": {
            "S_to_P_domino": s_to_p,
            "P_to_P_harmony": p_to_p,
            "S_to_S_harmony": s_to_s,
        },
        "all_25_transitions_sorted": matrix_rows,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp377 saved to {OUT_JSON} (inline={len(inline_pairs)}, wrap={len(wrap_pairs)})")
    print(f"  Total 25-pair MI: Inline={sum_inline:.4f}b vs Wrap={sum_wrap:.4f}b (overall retention={result['overall_wrap_retention_pct']}%)")
    print("  Top 8 Cross-Word 5-Dial Transitions:")
    for r in matrix_rows[:8]:
        print(f"    {r['transition']:16s}: Inline={r['inline_mi_bits']:.4f}b | Wrap={r['wrap_mi_bits']:.4f}b (retention={r['wrap_retention_pct']:5.1f}%)")
    return result


if __name__ == "__main__":
    run_exp377()
