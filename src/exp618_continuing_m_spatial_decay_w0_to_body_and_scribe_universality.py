#!/usr/bin/env python3
"""
Exp618: Spatial Decay (`W_0 -> W_1 -> W_2 -> W_3 -> W_4+`) and Cross-Scribe (`Scribe 2 Balneo`
vs `Scribe 3 Q20 Recipes`) Universality of Within-Paragraph Continuing `-m`'s Cross-Line Switch.

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp615, which proved strictly within-paragraph continuing `-m` (even
    length-matched 8..12) drives next-line `W_0 P:qo` drop (OR=0.44, p=1.2e-4), `W_0 S:in`
    boost (OR=1.41, p=0.021), and `W_1 S:edy` drop (OR=0.53, p=0.0024).
  - Measures:
      1. Exact word-by-word spatial decay across the next line (`W_0, W_1, W_2, W_3, W_4+`)
         for `P:qo`, `S:in`, and `S:edy` — pinpointing the exact horizon of the cross-line switch!
      2. Independent replication inside Scribe 2 (`Balneo`, `sec=='B'`) vs Scribe 3
         (`Q20 Recipes`, `sec=='S'`) to test scribe universality.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp605_currier_b_rl_constituent_4word_frame_anatomy import _morph_cat

OUT_JSON = ROOT / "results" / "exp618_continuing_m_spatial_decay_w0_to_body_and_scribe_universality.json"


def _slot_test(pairs: list[tuple[list[str], list[str]]], slot_mode: str, cat: str) -> dict:
    a = b = c = d = 0
    for prev_ws, nxt_ws in pairs:
        is_m = prev_ws[-1].endswith("m")
        if slot_mode == "W4_plus":
            words = nxt_ws[4:]
        else:
            idx = int(slot_mode[1:])
            words = [nxt_ws[idx]] if len(nxt_ws) > idx else []
        for w in words:
            hit = (_morph_cat(w) == cat)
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
        "n_m": a + b,
        "n_non_m": c + d,
        "pct_after_m": round(100.0 * a / max(a + b, 1), 2),
        "pct_after_non_m": round(100.0 * c / max(c + d, 1), 2),
        "fisher_or": round(float(orv), 3),
        "fisher_p": float(f"{pv:.3e}"),
    }


def run_exp618() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_lines = defaultdict(list)
    fol_sec = {}
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "B":
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        fol_lines[ln.folio].append(([t.word for t in ln.tokens], is_start))
        fol_sec[ln.folio] = ln.section

    all_cont, bal_cont, q20_cont = [], [], []
    for fol, items in fol_lines.items():
        sec = fol_sec[fol]
        for i in range(len(items) - 1):
            ws_k, _ = items[i]
            ws_n, nxt_is_start = items[i + 1]
            if not nxt_is_start:
                all_cont.append((ws_k, ws_n))
                if sec == "B":
                    bal_cont.append((ws_k, ws_n))
                elif sec == "S":
                    q20_cont.append((ws_k, ws_n))

    decay = {}
    for slot in ("W0", "W1", "W2", "W3", "W4_plus"):
        decay[slot] = {
            "P_qo": _slot_test(all_cont, slot, "P:qo"),
            "S_in": _slot_test(all_cont, slot, "S:in"),
            "S_edy": _slot_test(all_cont, slot, "S:edy"),
        }

    by_scribe = {}
    for sname, spairs in [("Scribe2_Balneo", bal_cont), ("Scribe3_Q20_Recipes", q20_cont)]:
        by_scribe[sname] = {
            "n_continuing_pairs": len(spairs),
            "W0_P_qo": _slot_test(spairs, "W0", "P:qo"),
            "W0_S_in": _slot_test(spairs, "W0", "S:in"),
            "W1_S_edy": _slot_test(spairs, "W1", "S:edy"),
            "W4_plus_P_qo": _slot_test(spairs, "W4_plus", "P:qo"),
        }

    out = {
        "experiment": "Exp618: Spatial Decay (`W_0..W_4+`) & Cross-Scribe (`S2 Balneo` vs `S3 Q20`) Universality of Continuing `-m`'s Cross-Line Switch",
        "n_all_continuing_pairs": len(all_cont),
        "spatial_decay_W0_to_W4plus": decay,
        "by_scribe_continuing_pairs": by_scribe,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp618()
