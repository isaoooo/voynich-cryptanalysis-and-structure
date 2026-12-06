#!/usr/bin/env python3
"""
Exp615: Strict Separation of Within-Paragraph Continuing Line-Final `-m` vs Cross-Paragraph
Line-Final `-m` on Next-Line `W_0` (`-qo/+in`) and `W_1` (`-edy`), with Length-Matched Control
and Blind Odd->Even Folio Replication.

Prior-check context (src/check_prior_experiments.py):
  - Directly tests the open question from Exp612 (where line-final `-m` slashed next-line
    `W_0 P:qo` from 14.28% to 6.96%, boosted `W_0 S:in` to 23.90%, AND slashed next-line
    `W_1 S:edy` from 15.68% to 8.82%, p=1.44e-4).
  - Separates all consecutive folio line pairs `(line_k, line_{k+1})` in Currier-B into:
      1. `Within_Paragraph_Continuing`: `line_{k+1}` is NOT a paragraph start (`is_para_start_line == False`)
      2. `Cross_Paragraph_Boundary`: `line_{k+1}` IS a new paragraph start (`is_para_start_line == True`)
  - Also runs a strict length-matched control (`8 <= len(line_k) <= 12`) inside
    `Within_Paragraph_Continuing` and blind Odd->Even folio replication!
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum
from exp605_currier_b_rl_constituent_4word_frame_anatomy import _morph_cat

OUT_JSON = ROOT / "results" / "exp615_continuing_vs_parafinal_m_nextline_w0_w1_separation.json"


def _eval_pairs(pairs: list[tuple[list[str], list[str]]]) -> dict:
    def _test_target(slot_idx: int, cat: str) -> dict:
        a = b = c = d = 0
        for prev_ws, nxt_ws in pairs:
            if len(nxt_ws) <= slot_idx:
                continue
            is_m = prev_ws[-1].endswith("m")
            hit = (_morph_cat(nxt_ws[slot_idx]) == cat)
            if is_m:
                if hit:
                    a += 1
                else:
                    b += 1
            else:
                if hit:
                    c += 1
                else:
                    d += 1
        orv, pv = fisher_exact([[a, b], [c, d]]) if (a + b) > 0 and (c + d) > 0 else (1.0, 1.0)
        return {
            "n_after_m": a + b,
            "n_after_non_m": c + d,
            "pct_after_m": round(100.0 * a / max(a + b, 1), 2),
            "pct_after_non_m": round(100.0 * c / max(c + d, 1), 2),
            "fisher_or": round(float(orv), 3),
            "fisher_p": float(f"{pv:.3e}"),
        }

    return {
        "n_pairs": len(pairs),
        "W0_P_qo": _test_target(0, "P:qo"),
        "W0_S_in": _test_target(0, "S:in"),
        "W1_S_edy": _test_target(1, "S:edy"),
        "W1_P_qo": _test_target(1, "P:qo"),
    }


def run_exp615() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_lines = defaultdict(list)
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "B":
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        fol_lines[ln.folio].append(([t.word for t in ln.tokens], is_start))

    cont_all, cont_len, cont_odd, cont_even, cross_para = [], [], [], [], []
    for fol, items in fol_lines.items():
        fn = _fnum(fol)
        for i in range(len(items) - 1):
            ws_k, _ = items[i]
            ws_n, nxt_is_start = items[i + 1]
            if nxt_is_start:
                cross_para.append((ws_k, ws_n))
            else:
                cont_all.append((ws_k, ws_n))
                if 8 <= len(ws_k) <= 12:
                    cont_len.append((ws_k, ws_n))
                if fn % 2 == 1:
                    cont_odd.append((ws_k, ws_n))
                else:
                    cont_even.append((ws_k, ws_n))

    out = {
        "experiment": "Exp615: Strict Separation of Within-Paragraph Continuing `-m` vs Cross-Paragraph `-m` on Next-Line `W_0` & `W_1`",
        "within_paragraph_continuing_all": _eval_pairs(cont_all),
        "within_paragraph_continuing_len8_to_12": _eval_pairs(cont_len),
        "within_paragraph_continuing_odd_folios": _eval_pairs(cont_odd),
        "within_paragraph_continuing_even_folios": _eval_pairs(cont_even),
        "cross_paragraph_boundary_new_para_Line0": _eval_pairs(cross_para),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp615()
