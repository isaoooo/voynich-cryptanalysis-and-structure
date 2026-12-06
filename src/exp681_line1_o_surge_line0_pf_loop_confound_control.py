#!/usr/bin/env python3
"""
Exp681 (堅実2・W4): Confound Control — Is `Line 1`'s `W_0 o-` Surge Driven by the Left-Margin
Vertical Prefix Loop (`Line-0 W_0 p/f -> Line-1 W_0 o-`), OR Is It Independent of `Line-0 W_0`?
===============================================================================================
Line 0 frequently starts with a gallows `p/f` word (W_0). Since Exp458/464 documented a vertical
left-margin prefix loop at W_0, we directly test whether Line 1's W_0 `o-` surge (and `qo-`
suppression) depends on whether Line 0 starts with `p/f`:
  1. `L0_W0_is_pf` (`p/f -> Line 1 W_0 o-` / `qo-`) vs `Lines 2+`
  2. `L0_W0_NOT_pf` (`non-p/f -> Line 1 W_0 o-` / `qo-`) vs `Lines 2+`
  3. Direct `L0_W0_is_pf` vs `L0_W0_NOT_pf` Interaction Test strictly inside `Line 1`!
Tested strictly on 100% non-`-m`-preceded pairs across Currier B, Currier A, and Pooled MS 408!
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def starts_pf(w: str) -> bool:
    return w.startswith(("p", "f", "cp", "cf", "tp", "tf")) or ("p" in w[:2] or "f" in w[:2])


def run_exp681() -> dict:
    print("=" * 72)
    print("EXP 681: LINE-1 o- SURGE — LINE-0 W_0 p/f LOOP CONFOUND CONTROL")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    prose_by_fol = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "P" and len(ln.tokens) >= 1:
            prose_by_fol[ln.folio].append(ln)

    # Collect (dial, is_odd, is_l1, l0_w0_pf, w0_is_o, w0_is_qo) strictly non-`-m` preceded
    recs = []
    for fol, flines in sorted(prose_by_fol.items()):
        dial = fmeta.get(fol, {}).get("L", "")
        if dial not in ("A", "B"):
            continue
        is_odd = (folio_num(fol) % 2 == 1)
        blocks, cur = [], []
        for ln in flines:
            if ln.is_para_start_line and cur:
                blocks.append(cur)
                cur = []
            cur.append(ln)
        if cur:
            blocks.append(cur)

        for blk in blocks:
            if len(blk) < 2:
                continue
            l0_pf = starts_pf(blk[0].tokens[0].word)
            for d in range(len(blk) - 1):
                if blk[d].tokens[-1].word.endswith(("m", "g")):
                    continue
                w0 = blk[d + 1].tokens[0].word
                recs.append((dial, is_odd, d == 0, l0_pf, w0.startswith("o"), w0.startswith("qo")))

    def eval_dial(sub: list[tuple], label: str) -> dict:
        l1_pf = [r for r in sub if r[2] and r[3]]
        l1_no = [r for r in sub if r[2] and not r[3]]
        l2p = [r for r in sub if not r[2]]

        def rate(lst, idx):
            h = sum(int(r[idx]) for r in lst)
            return h, len(lst), round(100.0 * h / max(1, len(lst)), 2)

        o_pf_h, o_pf_n, o_pf_p = rate(l1_pf, 4)
        o_no_h, o_no_n, o_no_p = rate(l1_no, 4)
        o_l2_h, o_l2_n, o_l2_p = rate(l2p, 4)

        q_pf_h, q_pf_n, q_pf_p = rate(l1_pf, 5)
        q_no_h, q_no_n, q_no_p = rate(l1_no, 5)
        q_l2_h, q_l2_n, q_l2_p = rate(l2p, 5)

        or_o_pf, p_o_pf = fisher_exact([[o_pf_h, o_pf_n - o_pf_h], [o_l2_h, o_l2_n - o_l2_h]])
        or_o_no, p_o_no = fisher_exact([[o_no_h, o_no_n - o_no_h], [o_l2_h, o_l2_n - o_l2_h]])
        or_o_int, p_o_int = fisher_exact([[o_pf_h, o_pf_n - o_pf_h], [o_no_h, o_no_n - o_no_h]])

        or_q_pf, p_q_pf = fisher_exact([[q_pf_h, q_pf_n - q_pf_h], [q_l2_h, q_l2_n - q_l2_h]])
        or_q_no, p_q_no = fisher_exact([[q_no_h, q_no_n - q_no_h], [q_l2_h, q_l2_n - q_l2_h]])
        or_q_int, p_q_int = fisher_exact([[q_pf_h, q_pf_n - q_pf_h], [q_no_h, q_no_n - q_no_h]])

        print(f"\n  [{label}]:")
        print(f"    W_0 o-%  : L1 after p/f={o_pf_p:5.2f}% (n={o_pf_n:3d}, vs L2+ OR={or_o_pf:.2f}, p={p_o_pf:.2e}) | L1 after non-p/f={o_no_p:5.2f}% (n={o_no_n:3d}, vs L2+ OR={or_o_no:.2f}, p={p_o_no:.2e}) | L2+={o_l2_p:5.2f}%")
        print(f"               Direct p/f vs non-p/f on L1 o-: OR={or_o_int:.3f} (p={p_o_int:.3e})")
        print(f"    W_0 qo-% : L1 after p/f={q_pf_p:5.2f}% (vs L2+ OR={or_q_pf:.2f}, p={p_q_pf:.2e}) | L1 after non-p/f={q_no_p:5.2f}% (vs L2+ OR={or_q_no:.2f}, p={p_q_no:.2e}) | L2+={q_l2_p:5.2f}%")
        print(f"               Direct p/f vs non-p/f on L1 qo-: OR={or_q_int:.3f} (p={p_q_int:.3e})")

        return {
            "o_after_pf": {"pct": o_pf_p, "n": o_pf_n, "vs_l2_or": round(float(or_o_pf), 3), "vs_l2_p": float(f"{p_o_pf:.4g}")},
            "o_after_nonpf": {"pct": o_no_p, "n": o_no_n, "vs_l2_or": round(float(or_o_no), 3), "vs_l2_p": float(f"{p_o_no:.4g}")},
            "o_l2p": {"pct": o_l2_p, "n": o_l2_n},
            "o_pf_vs_nonpf": {"or": round(float(or_o_int), 3), "p": float(f"{p_o_int:.4g}")},
            "qo_after_pf": {"pct": q_pf_p, "n": q_pf_n, "vs_l2_or": round(float(or_q_pf), 3), "vs_l2_p": float(f"{p_q_pf:.4g}")},
            "qo_after_nonpf": {"pct": q_no_p, "n": q_no_n, "vs_l2_or": round(float(or_q_no), 3), "vs_l2_p": float(f"{p_q_no:.4g}")},
            "qo_l2p": {"pct": q_l2_p, "n": q_l2_n},
            "qo_pf_vs_nonpf": {"or": round(float(or_q_int), 3), "p": float(f"{p_q_int:.4g}")},
        }

    res = {
        "Currier_B": eval_dial([r for r in recs if r[0] == "B"], "Currier B"),
        "Currier_A": eval_dial([r for r in recs if r[0] == "A"], "Currier A"),
        "Pooled_AB": eval_dial(recs, "Pooled A+B"),
        "Pooled_Odd": eval_dial([r for r in recs if r[1]], "Pooled Odd"),
        "Pooled_Even": eval_dial([r for r in recs if not r[1]], "Pooled Even"),
    }

    out = {
        "experiment": "Exp681: Confound Control — Is Line-1 W_0 o- Surge Driven by Line-0 W_0 p/f Loop?",
        "results": res,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp681_line1_o_surge_line0_pf_loop_confound_control.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp681()
