#!/usr/bin/env python3
"""
Exp674 (堅実1・W4): Why Do Longer Paragraphs in Stars (`S`, n=292) Carry Higher `W_0 P:qo`?
(Line-Depth Ramp vs Recipe-Type Effect)
===========================================================================================
Exp673 discovered a strong positive correlation in Quire-20 Stars (`S`, n=292 paragraphs) between
paragraph length and body `W_0 P:qo` rate (r=+0.260, p=6.76e-6).

Here we cleanly separate TWO competing mechanisms:
  - Hypothesis A (Line-Depth Ramp): Deeper lines inside a paragraph (`Line 2, 3, 4+`) have higher
    `W_0 P:qo` than `Line 1` (right after `Line 0`), so longer paragraphs average higher `W_0 P:qo`.
  - Hypothesis B (Paragraph-Type / Recipe-Genre): Even at the EXACT SAME line depth (`Line 1` only,
    or `Line 2` only), longer paragraphs (`>=5` lines) ALREADY have higher `W_0 P:qo` than short
    paragraphs (`2-3` lines)!

Tested in Stars (`S`) with blind Odd/Even folio replication, plus cross-section controls in
Balneo (`B`) and Herbal-B (`H_B`)!
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def analyze_section(paras: list[dict], name: str) -> dict:
    # 1. Depth profile: Line 0, 1, 2, 3, 4, 5+
    depth_hits = defaultdict(lambda: [0, 0])
    for p in paras:
        for d, ln in enumerate(p["lines"]):
            dk = str(d) if d <= 4 else "5+"
            depth_hits[dk][0] += int(ln.tokens[0].word.startswith("qo"))
            depth_hits[dk][1] += 1

    depth_out = {}
    for dk in ["0", "1", "2", "3", "4", "5+"]:
        h, n = depth_hits[dk]
        depth_out[dk] = {"hits": h, "n": n, "pct": round(100.0 * h / max(1, n), 2)}

    # Pooled Line 2+ vs Line 1 across ALL paragraphs
    l1_all_h, l1_all_n = depth_hits["1"]
    l2p_all_h = sum(depth_hits[k][0] for k in ("2", "3", "4", "5+"))
    l2p_all_n = sum(depth_hits[k][1] for k in ("2", "3", "4", "5+"))
    or_all_l2_l1, p_all_l2_l1 = fisher_exact([
        [l2p_all_h, l2p_all_n - l2p_all_h],
        [l1_all_h, l1_all_n - l1_all_h],
    ]) if (l1_all_n > 0 and l2p_all_n > 0) else (1.0, 1.0)

    # 2. Hypothesis A test: Strictly within Long paragraphs (>=5 lines), Line 1 vs Lines 2..end
    l1_long = [0, 0]
    l2p_long = [0, 0]
    for p in paras:
        if len(p["lines"]) >= 5:
            l1_long[0] += int(p["lines"][1].tokens[0].word.startswith("qo"))
            l1_long[1] += 1
            for ln in p["lines"][2:]:
                l2p_long[0] += int(ln.tokens[0].word.startswith("qo"))
                l2p_long[1] += 1
    or_depth, p_depth = fisher_exact([
        [l2p_long[0], l2p_long[1] - l2p_long[0]],
        [l1_long[0], l1_long[1] - l1_long[0]],
    ]) if (l1_long[1] > 0 and l2p_long[1] > 0) else (1.0, 1.0)

    # 3. Hypothesis B test: Strictly at Line 1 ONLY (depth=1), Short (2-3L) vs Long (>=5L)
    l1_short = [0, 0]
    l1_med = [0, 0]
    l1_lens, l1_qos = [], []
    for p in paras:
        L = len(p["lines"])
        if L < 2:
            continue
        is_qo = int(p["lines"][1].tokens[0].word.startswith("qo"))
        l1_lens.append(L)
        l1_qos.append(is_qo)
        if L <= 3:
            l1_short[0] += is_qo
            l1_short[1] += 1
        elif L == 4:
            l1_med[0] += is_qo
            l1_med[1] += 1

    or_type_l1, p_type_l1 = fisher_exact([
        [l1_long[0], l1_long[1] - l1_long[0]],
        [l1_short[0], l1_short[1] - l1_short[0]],
    ]) if (l1_long[1] > 0 and l1_short[1] > 0) else (1.0, 1.0)
    r_l1, p_r_l1 = spearmanr(l1_lens, l1_qos) if len(l1_lens) >= 10 else (0.0, 1.0)

    # Also test Line 2 ONLY (depth=2), Short (3L) vs Long (>=5L)
    l2_short = [0, 0]
    l2_long = [0, 0]
    for p in paras:
        L = len(p["lines"])
        if L == 3:
            l2_short[0] += int(p["lines"][2].tokens[0].word.startswith("qo"))
            l2_short[1] += 1
        elif L >= 5:
            l2_long[0] += int(p["lines"][2].tokens[0].word.startswith("qo"))
            l2_long[1] += 1
    or_type_l2, p_type_l2 = fisher_exact([
        [l2_long[0], l2_long[1] - l2_long[0]],
        [l2_short[0], l2_short[1] - l2_short[0]],
    ]) if (l2_long[1] > 0 and l2_short[1] > 0) else (1.0, 1.0)

    # 4. Blind Odd vs Even check on Line-1 Short vs Long
    oe_res = {}
    for split, flag in [("odd", True), ("even", False)]:
        sh_c, lg_c = [0, 0], [0, 0]
        for p in paras:
            if p["is_odd"] != flag:
                continue
            L = len(p["lines"])
            if L < 2:
                continue
            is_qo = int(p["lines"][1].tokens[0].word.startswith("qo"))
            if L <= 3:
                sh_c[0] += is_qo
                sh_c[1] += 1
            elif L >= 5:
                lg_c[0] += is_qo
                lg_c[1] += 1
        oe_res[split] = {
            "short_pct": round(100.0 * sh_c[0] / max(1, sh_c[1]), 2),
            "long_pct": round(100.0 * lg_c[0] / max(1, lg_c[1]), 2),
        }

    print(f"\n  [{name}] (n={len(paras)} paras):")
    print("    Depth W0_qo%: " + " | ".join(f"L{k}={depth_out[k]['pct']:4.1f}%({depth_out[k]['n']})" for k in ["0", "1", "2", "3", "4", "5+"]))
    print(f"    Pooled L2+ vs L1 (ALL paras): {100*l2p_all_h/max(1,l2p_all_n):5.2f}% vs {100*l1_all_h/max(1,l1_all_n):5.2f}% | OR={or_all_l2_l1:.3f}, p={p_all_l2_l1:.3e}")
    print(f"    Hyp A (Within Long >=5L: L2+ vs L1): {100*l2p_long[0]/max(1,l2p_long[1]):5.2f}% vs {100*l1_long[0]/max(1,l1_long[1]):5.2f}% | OR={or_depth:.3f}, p={p_depth:.3e}")
    print(f"    Hyp B (At Line-1 ONLY: Long vs Short): {100*l1_long[0]/max(1,l1_long[1]):5.2f}% vs {100*l1_short[0]/max(1,l1_short[1]):5.2f}% | OR={or_type_l1:.3f}, p={p_type_l1:.3e} (r={r_l1:+.3f}, p={p_r_l1:.2e})")
    print(f"    Hyp B (At Line-2 ONLY: Long vs 3L)  : {100*l2_long[0]/max(1,l2_long[1]):5.2f}% vs {100*l2_short[0]/max(1,l2_short[1]):5.2f}% | OR={or_type_l2:.3f}, p={p_type_l2:.3e}")
    print(f"    Odd/Even Line-1 Short->Long: Odd {oe_res['odd']['short_pct']:.1f}%->{oe_res['odd']['long_pct']:.1f}% | Even {oe_res['even']['short_pct']:.1f}%->{oe_res['even']['long_pct']:.1f}%")

    return {
        "n_paras": len(paras),
        "depth_profile": depth_out,
        "pooled_L2plus_vs_L1": {
            "l1_pct": round(100.0 * l1_all_h / max(1, l1_all_n), 2),
            "l2plus_pct": round(100.0 * l2p_all_h / max(1, l2p_all_n), 2),
            "or": round(float(or_all_l2_l1), 3), "p": float(f"{p_all_l2_l1:.4g}"),
        },
        "hypA_within_long_L2plus_vs_L1": {
            "l1_pct": round(100.0 * l1_long[0] / max(1, l1_long[1]), 2),
            "l2plus_pct": round(100.0 * l2p_long[0] / max(1, l2p_long[1]), 2),
            "or": round(float(or_depth), 3), "p": float(f"{p_depth:.4g}"),
        },
        "hypB_line1_only_long_vs_short": {
            "short_pct": round(100.0 * l1_short[0] / max(1, l1_short[1]), 2),
            "med_pct": round(100.0 * l1_med[0] / max(1, l1_med[1]), 2),
            "long_pct": round(100.0 * l1_long[0] / max(1, l1_long[1]), 2),
            "or": round(float(or_type_l1), 3), "p": float(f"{p_type_l1:.4g}"),
            "spearman_r": round(float(r_l1), 4), "spearman_p": float(f"{p_r_l1:.4g}"),
        },
        "hypB_line2_only_long_vs_3L": {
            "short3_pct": round(100.0 * l2_short[0] / max(1, l2_short[1]), 2),
            "long_pct": round(100.0 * l2_long[0] / max(1, l2_long[1]), 2),
            "or": round(float(or_type_l2), 3), "p": float(f"{p_type_l2:.4g}"),
        },
        "odd_even_line1": oe_res,
    }


def run_exp674() -> dict:
    print("=" * 72)
    print("EXP 674: STARS PARAGRAPH LENGTH -> W_0 qo-: DEPTH RAMP VS RECIPE TYPE")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    prose_by_fol = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "P" and len(ln.tokens) >= 1:
            prose_by_fol[ln.folio].append(ln)

    by_sec = defaultdict(list)
    for fol, flines in sorted(prose_by_fol.items()):
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        if sec_key not in ("S", "B", "H_B"):
            continue
        is_odd = (folio_num(fol) % 2 == 1)
        cur = []
        for ln in flines:
            if ln.is_para_start_line and cur:
                if len(cur) >= 2:
                    by_sec[sec_key].append({"folio": fol, "is_odd": is_odd, "lines": cur})
                cur = []
            cur.append(ln)
        if len(cur) >= 2:
            by_sec[sec_key].append({"folio": fol, "is_odd": is_odd, "lines": cur})

    out_secs = {}
    for s in ("S", "B", "H_B"):
        out_secs[s] = analyze_section(by_sec[s], f"Section {s}")

    out = {
        "experiment": "Exp674: Why Longer Paragraphs in Stars Carry Higher W_0 P:qo — Line-Depth Ramp vs Recipe-Type Effect",
        "sections": out_secs,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp674_stars_paragraph_length_w0_qo_depth_vs_type.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp674()
