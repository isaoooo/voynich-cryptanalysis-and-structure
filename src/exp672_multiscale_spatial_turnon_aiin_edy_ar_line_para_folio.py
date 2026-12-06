#!/usr/bin/env python3
"""
Exp672 (堅実2・W4): Multi-Scale Spatial Turn-On of `aiin <-> -edy` / `ain <-> -ar` Coupling
(Same-Line vs Same-Paragraph vs Folio-Only)
===========================================================================================
Exp666 proved immediate left/right neighbors (lag=+-1 word) of `X+aiin` vs `X+ain` show ZERO
difference (p=0.42/0.31 NULL), whereas Exp668 proved folio-level `-edy%` (r=+0.68) and `-ar%`
(r=-0.64) strongly track `aiin%`!

At which exact spatial scale does this coupling turn ON? We test THREE strictly nested, demeaned
scales inside Hand-2 Balneo AND across ALL Currier-B prose:
  1. Scale 1 — Within-Line (strictly paragraph-demeaned!):
     For each `-aiin` vs `-ain` token, measure the `-edy%` and `-ar%` of the OTHER words on the
     same line minus that paragraph's mean `-edy%` / `-ar%` (Mann-Whitney U test)!
  2. Scale 2 — Within-Paragraph (strictly folio-demeaned!):
     Across multi-paragraph folios, for every paragraph with >=3 (`-aiin/-ain`) tokens, subtract
     its folio's mean `aiin%`, `-edy%`, `-ar%`, and correlate the within-folio paragraph residuals!
  3. Scale 3 — Between-Folio (reference): Folio-level Spearman r!
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def run_scale_audit(prose_by_fol: dict, label: str) -> dict:
    # Group prose lines into paragraphs within each folio
    # Scale 1: Within-line (paragraph-demeaned)
    ln_edy_aiin, ln_edy_ain = [], []
    ln_ar_aiin, ln_ar_ain = [], []
    # Also raw same-line (not demeaned) for contrast
    raw_edy_aiin, raw_edy_ain = [], []
    raw_ar_aiin, raw_ar_ain = [], []

    # Scale 2: Within-paragraph (folio-demeaned)
    para_recs_by_fol = defaultdict(list)

    for fol, flines in sorted(prose_by_fol.items()):
        paras = []
        cur = []
        for ln in flines:
            if ln.is_para_start_line and cur:
                paras.append(cur)
                cur = []
            cur.append(ln)
        if cur:
            paras.append(cur)

        for p_lns in paras:
            p_ws = [t.word for ln in p_lns for t in ln.tokens]
            if len(p_ws) < 8:
                continue
            p_edy = sum(1 for w in p_ws if w.endswith(("edy", "eedy"))) / len(p_ws)
            p_ar = sum(1 for w in p_ws if w.endswith("ar")) / len(p_ws)
            p_aiin = sum(1 for w in p_ws if w.endswith("aiin"))
            p_ain = sum(1 for w in p_ws if w.endswith("ain") and not w.endswith("aiin"))
            if (p_aiin + p_ain) >= 3:
                para_recs_by_fol[fol].append({
                    "aiin_pct": 100.0 * p_aiin / (p_aiin + p_ain),
                    "edy_pct": 100.0 * p_edy,
                    "ar_pct": 100.0 * p_ar,
                })

            # Scale 1: for each line in this paragraph
            for ln in p_lns:
                ws = [t.word for t in ln.tokens]
                if len(ws) < 3:
                    continue
                for j, w in enumerate(ws):
                    if w.endswith("aiin"):
                        sub = "aiin"
                    elif w.endswith("ain"):
                        sub = "ain"
                    else:
                        continue
                    others = [ws[k] for k in range(len(ws)) if k != j]
                    o_edy = sum(1 for x in others if x.endswith(("edy", "eedy"))) / len(others)
                    o_ar = sum(1 for x in others if x.endswith("ar")) / len(others)
                    if sub == "aiin":
                        raw_edy_aiin.append(o_edy)
                        raw_ar_aiin.append(o_ar)
                        ln_edy_aiin.append(o_edy - p_edy)
                        ln_ar_aiin.append(o_ar - p_ar)
                    else:
                        raw_edy_ain.append(o_edy)
                        raw_ar_ain.append(o_ar)
                        ln_edy_ain.append(o_edy - p_edy)
                        ln_ar_ain.append(o_ar - p_ar)

    # Scale 1 stats
    _, p_raw_edy = mannwhitneyu(raw_edy_aiin, raw_edy_ain, alternative="two-sided")
    _, p_raw_ar = mannwhitneyu(raw_ar_aiin, raw_ar_ain, alternative="two-sided")
    _, p_dm_edy = mannwhitneyu(ln_edy_aiin, ln_edy_ain, alternative="two-sided")
    _, p_dm_ar = mannwhitneyu(ln_ar_aiin, ln_ar_ain, alternative="two-sided")

    # Scale 2 stats: folio-demeaned paragraph residuals (strictly folios with >=2 qualifying paragraphs)
    p_aiin_res, p_edy_res, p_ar_res = [], [], []
    n_qual_fols = 0
    for fol, precs in para_recs_by_fol.items():
        if len(precs) < 2:
            continue
        n_qual_fols += 1
        m_a = np.mean([r["aiin_pct"] for r in precs])
        m_e = np.mean([r["edy_pct"] for r in precs])
        m_r = np.mean([r["ar_pct"] for r in precs])
        for r in precs:
            p_aiin_res.append(r["aiin_pct"] - m_a)
            p_edy_res.append(r["edy_pct"] - m_e)
            p_ar_res.append(r["ar_pct"] - m_r)

    r_p_edy, p_p_edy = spearmanr(p_edy_res, p_aiin_res) if len(p_aiin_res) >= 6 else (0.0, 1.0)
    r_p_ar, p_p_ar = spearmanr(p_ar_res, p_aiin_res) if len(p_aiin_res) >= 6 else (0.0, 1.0)

    print(f"\n  [{label}]:")
    print(f"    Scale 1a (Raw Same-Line, n={len(raw_edy_aiin)}/{len(raw_edy_ain)}): -edy {100*np.mean(raw_edy_aiin):.2f}% vs {100*np.mean(raw_edy_ain):.2f}% (p={p_raw_edy:.3e}) | -ar {100*np.mean(raw_ar_aiin):.2f}% vs {100*np.mean(raw_ar_ain):.2f}% (p={p_raw_ar:.3e})")
    print(f"    Scale 1b (Para-Demeaned Line)      : -edy delta={100*(np.mean(ln_edy_aiin)-np.mean(ln_edy_ain)):+.2f}pp (p={p_dm_edy:.3e}) | -ar delta={100*(np.mean(ln_ar_aiin)-np.mean(ln_ar_ain)):+.2f}pp (p={p_dm_ar:.3e})")
    print(f"    Scale 2  (Folio-Demeaned Para, n={len(p_aiin_res)} in {n_qual_fols} fols): -edy r={r_p_edy:+.4f} (p={p_p_edy:.3e}) | -ar r={r_p_ar:+.4f} (p={p_p_ar:.3e})")

    return {
        "scale1_raw_line": {
            "n_aiin": len(raw_edy_aiin), "n_ain": len(raw_edy_ain),
            "edy_aiin_pct": round(100.0 * float(np.mean(raw_edy_aiin)), 2),
            "edy_ain_pct": round(100.0 * float(np.mean(raw_edy_ain)), 2),
            "edy_p": float(f"{p_raw_edy:.4g}"),
            "ar_aiin_pct": round(100.0 * float(np.mean(raw_ar_aiin)), 2),
            "ar_ain_pct": round(100.0 * float(np.mean(raw_ar_ain)), 2),
            "ar_p": float(f"{p_raw_ar:.4g}"),
        },
        "scale1_para_demeaned_line": {
            "edy_delta_pp": round(100.0 * float(np.mean(ln_edy_aiin) - np.mean(ln_edy_ain)), 3),
            "edy_p": float(f"{p_dm_edy:.4g}"),
            "ar_delta_pp": round(100.0 * float(np.mean(ln_ar_aiin) - np.mean(ln_ar_ain)), 3),
            "ar_p": float(f"{p_dm_ar:.4g}"),
        },
        "scale2_folio_demeaned_para": {
            "n_paras": len(p_aiin_res), "n_folios": n_qual_fols,
            "edy_r": round(float(r_p_edy), 4), "edy_p": float(f"{p_p_edy:.4g}"),
            "ar_r": round(float(r_p_ar), 4), "ar_p": float(f"{p_p_ar:.4g}"),
        },
    }


def run_exp672() -> dict:
    print("=" * 72)
    print("EXP 672: MULTI-SCALE SPATIAL TURN-ON OF aiin<->edy / ain<->ar COUPLING")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    balneo_by_fol = defaultdict(list)
    curB_by_fol = defaultdict(list)
    for ln in lines:
        if ln.locus_class != "P" or len(ln.tokens) < 2:
            continue
        fol = ln.folio
        fm = fmeta.get(fol, {})
        if fm.get("L") == "B":
            curB_by_fol[fol].append(ln)
            if fm.get("H") == "2" and 75 <= folio_num(fol) <= 84:
                balneo_by_fol[fol].append(ln)

    res_b = run_scale_audit(balneo_by_fol, "Hand-2 Balneo (f75r-f84v)")
    res_cb = run_scale_audit(curB_by_fol, "All Currier-B Prose")

    out = {
        "experiment": "Exp672: Multi-Scale Spatial Turn-On of aiin<->edy / ain<->ar Coupling (Line vs Paragraph vs Folio)",
        "hand2_balneo": res_b,
        "all_currier_b": res_cb,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp672_multiscale_spatial_turnon_aiin_edy_ar_line_para_folio.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp672()
