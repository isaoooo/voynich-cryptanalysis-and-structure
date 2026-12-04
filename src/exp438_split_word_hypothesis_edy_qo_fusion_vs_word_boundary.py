#!/usr/bin/env python3
"""
Exp438: Direct Test of the Split-Word Hypothesis on [S:edy] [P:qo] Pairs!

Could [S:edy] [P:qo] actually be ONE underlying word artificially split by a space?
Tests three independent physical & statistical predictions of a split-word mechanism
across Q20 Recipes (f103r-f116r) and Balneo (f75r-f84v):
  1. Line-Wrap Reset Test: Within a line, S:edy is followed by P:qo at ~30%+. If [S:edy][P:qo]
     is a split single word (or continuous prose bigram), does line-final S:edy trigger P:qo
     at the start of the NEXT line, or does it reset to baseline (line-autonomous grammar)?
  2. Narrow-Space (Comma `,`) vs. Clear-Space (Dot `.`) Test in ZL3b-n:
     If scribes wrote [S:edy] [P:qo] closer together as one word, `,` (uncertain/narrow space)
     should be ENRICHED inside [S:edy],[P:qo] compared to all other adjacent pairs!
  3. Joint Length Anti-Correlation Test: If a fixed-length word is split into two pieces,
     longer w1 should pair with shorter w2 (negative correlation r(len1, len2) < 0)!
"""
import json
import random
import re
import sys
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp438_split_word_hypothesis_edy_qo_fusion_vs_word_boundary.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp438() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1 & 3: Line-wrap test + joint length correlation on Balneo + Q20
    inline_edy_qo, inline_edy_other = 0, 0
    wrap_edy_qo, wrap_edy_other = 0, 0
    wrap_bg_qo, wrap_bg_other = 0, 0
    len1, len2 = [], []

    prev_folio = None
    prev_last_is_edy = False
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        if "P" not in lt or not ((75 <= fn <= 84) or (103 <= fn <= 116)):
            prev_folio = None
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        slots = [_extract_5slots(w, sub_map) for w in ws]
        is_qo_0 = (slots[0][0] == "P:qo")
        # Across-line wrap within same folio & non-paragraph-start
        if prev_folio == ln.folio and not ln.is_para_start_line:
            if prev_last_is_edy:
                if is_qo_0:
                    wrap_edy_qo += 1
                else:
                    wrap_edy_other += 1
            else:
                if is_qo_0:
                    wrap_bg_qo += 1
                else:
                    wrap_bg_other += 1

        for i in range(len(ws) - 1):
            p1, _, _, _, s1 = slots[i]
            p2 = slots[i + 1][0]
            if p1 != "P:qo" and s1 == "S:edy":
                if p2 == "P:qo":
                    inline_edy_qo += 1
                    len1.append(len(ws[i]))
                    len2.append(len(ws[i + 1]))
                else:
                    inline_edy_other += 1

        prev_folio = ln.folio
        prev_last_is_edy = (slots[-1][0] != "P:qo" and slots[-1][4] == "S:edy")

    or_inline_vs_wrap, p_inline_vs_wrap = fisher_exact([
        [inline_edy_qo, inline_edy_other],
        [wrap_edy_qo, wrap_edy_other],
    ])
    or_wrap_vs_bg, p_wrap_vs_bg = fisher_exact([
        [wrap_edy_qo, wrap_edy_other],
        [wrap_bg_qo, wrap_bg_other],
    ])

    r_len, p_len = spearmanr(len1, len2)

    # 2. Raw ZL3b-n narrow-space (`,`) vs clear-space (`.`) inside [S:edy] [P:qo] vs all pairs
    raw_lines = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
    edy_qo_comma, edy_qo_dot = 0, 0
    bg_comma, bg_dot = 0, 0
    for raw in raw_lines:
        if not raw.startswith("<f"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.\d+,[^>]*P[^>]*>\s+(.*)$", raw)
        if not m:
            continue
        fn = _fnum(m.group(1))
        if not ((75 <= fn <= 84) or (103 <= fn <= 116)):
            continue
        body = re.sub(r"<[^>]*>", "", m.group(2))
        body = re.sub(r"\{[^}]*\}", "", body)
        body = body.replace("-", "").replace("=", "").strip()
        # Split keeping delimiters `.` and `,`
        parts = re.split(r"([.,])", body)
        for i in range(0, len(parts) - 2, 2):
            w1 = re.sub(r"[^a-z]", "", parts[i].strip())
            sep = parts[i + 1]
            w2 = re.sub(r"[^a-z]", "", parts[i + 2].strip())
            if not w1 or not w2:
                continue
            p1, _, _, _, s1 = _extract_5slots(w1, sub_map)
            p2 = _extract_5slots(w2, sub_map)[0]
            if p1 != "P:qo" and s1 == "S:edy" and p2 == "P:qo":
                if sep == ",":
                    edy_qo_comma += 1
                else:
                    edy_qo_dot += 1
            else:
                if sep == ",":
                    bg_comma += 1
                else:
                    bg_dot += 1

    or_comma, p_comma = fisher_exact([[edy_qo_comma, edy_qo_dot], [bg_comma, bg_dot]])

    result = {
        "experiment": "Exp438",
        "test1_line_wrap_reset": {
            "inline_edy_to_qo_pct": round(inline_edy_qo / max(inline_edy_qo + inline_edy_other, 1) * 100.0, 2),
            "wrap_edy_to_qo_pct": round(wrap_edy_qo / max(wrap_edy_qo + wrap_edy_other, 1) * 100.0, 2),
            "wrap_bg_to_qo_pct": round(wrap_bg_qo / max(wrap_bg_qo + wrap_bg_other, 1) * 100.0, 2),
            "inline_vs_wrap_OR": round(float(or_inline_vs_wrap), 3),
            "inline_vs_wrap_p": float(f"{p_inline_vs_wrap:.3e}"),
            "wrap_edy_vs_bg_OR": round(float(or_wrap_vs_bg), 3),
            "wrap_edy_vs_bg_p": round(float(p_wrap_vs_bg), 4),
        },
        "test2_narrow_comma_space_enrichment": {
            "edy_qo_comma_pct": round(edy_qo_comma / max(edy_qo_comma + edy_qo_dot, 1) * 100.0, 2),
            "bg_comma_pct": round(bg_comma / max(bg_comma + bg_dot, 1) * 100.0, 2),
            "edy_qo_comma_count": edy_qo_comma,
            "edy_qo_dot_count": edy_qo_dot,
            "odds_ratio": round(float(or_comma), 3),
            "fisher_p": float(f"{p_comma:.3e}"),
        },
        "test3_joint_length_anticorrelation": {
            "n_pairs": len(len1),
            "mean_len_edy": round(float(np.mean(len1)), 2),
            "mean_len_qo": round(float(np.mean(len2)), 2),
            "spearman_r": round(float(r_len), 4),
            "p_value": round(float(p_len), 4),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp438 (Split-Word Hypothesis Audit on [S:edy] [P:qo]) saved to {OUT_JSON}")
    print(f"  Test1 Line-Wrap : inline={result['test1_line_wrap_reset']['inline_edy_to_qo_pct']}% vs wrap={result['test1_line_wrap_reset']['wrap_edy_to_qo_pct']}% (bg wrap={result['test1_line_wrap_reset']['wrap_bg_to_qo_pct']}%, inline>wrap p={p_inline_vs_wrap:.2e}, wrap vs bg p={p_wrap_vs_bg:.4f})")
    print(f"  Test2 Comma `,` : edy,qo={result['test2_narrow_comma_space_enrichment']['edy_qo_comma_pct']}% ({edy_qo_comma}/{edy_qo_comma+edy_qo_dot}) vs bg={result['test2_narrow_comma_space_enrichment']['bg_comma_pct']}% (OR={or_comma:.3f}, p={p_comma:.2e})")
    print(f"  Test3 Length r  : r={r_len:+.4f} (p={p_len:.4f}) | mean lens={np.mean(len1):.2f} + {np.mean(len2):.2f}")
    return result


if __name__ == "__main__":
    run_exp438()
