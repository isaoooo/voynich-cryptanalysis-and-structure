#!/usr/bin/env python3
"""
Exp638: Zodiac 12-Month Liquid-Suffix Trajectory (`-al, -ol, -ar, -or`: `-r -> -l` & `V:a -> V:o`)
Across All 12 Single-Scribe (Hand 4) Zodiac Folios (Labels `Lz` & Circular Rings `@RC`) vs.
Established Solstice Anchors (`-edy` & `V:e`)!

Prior-check context (src/check_prior_experiments.py):
  - Directly tests the intriguing seasonal shift spotted in Exp637: while Zodiac `Lz` stays
    strongly `V:a`-dominant year-round (Pre 92.7%, Post 75.0%), its coda flips from `-r` dominant
    Pre-Solstice (58.5% -r) to `-l` dominant Post-Solstice (68.8% -l, p=0.0328).
  - Accounts for Exp336 (Zodiac ring V:a/V:e null), Exp577/580/583 (12-month -edy & V:e Solstice
    lock), and Exp589 (concentric ring solstice flip).
  - Tests:
      1. Exact 12-month trajectory (`month = 1..12`) of `-l` liquid share and `V:a` liquid share
         in Labels (`Lz`), Circular Rings (`@RC`), and Pooled (`Lz + @RC`).
      2. Pre- vs Post-Solstice Fisher exact tests + strictly within the single `f72` foldout
         (`f72r1/r2` Pre vs `f72r3/v3/v2/v1` Post).
      3. Direct 12-month Spearman correlation of `-l` share and `V:a` share against `-edy%` and
         `V:e%` across the 12 Zodiac folios!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp577_zodiac_solstice_edy_single_scribe4_foldout_and_cyclic_calendar_audit import ZODIAC_12, ZMAP

OUT_JSON = ROOT / "results" / "exp638_zodiac_12month_liquid_suffix_trajectory_vs_solstice_anchors.json"
LIQUIDS = ["al", "ol", "ar", "or"]


def _liq(w: str) -> str:
    for s in LIQUIDS:
        if w.endswith(s) and len(w) > 2:
            return s
    return "OTHER"


def run_exp638() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    by_fol_lz = defaultdict(list)
    by_fol_rc = defaultdict(list)

    for ln in lines_obj:
        if ln.folio not in ZMAP:
            continue
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if "L" in lt and lt.endswith("Lz"):
            by_fol_lz[ln.folio].extend(ws)
        elif ("R" in lt or "C" in lt) and "L" not in lt:
            by_fol_rc[ln.folio].extend(ws)

    def _fol_stats(ws: list[str]) -> dict:
        cnt = Counter(_liq(w) for w in ws)
        n = len(ws)
        nl = sum(cnt[s] for s in LIQUIDS)
        vl = cnt["al"] + cnt["ol"]
        vr = cnt["ar"] + cnt["or"]
        va = cnt["al"] + cnt["ar"]
        vo = cnt["ol"] + cnt["or"]
        edy = sum(1 for w in ws if w.endswith("edy"))
        ve = sum(1 for w in ws if "e" in w and "a" not in w)
        va_all = sum(1 for w in ws if "a" in w and "e" not in w)
        return {
            "n": n, "n_liq": nl,
            "al": cnt["al"], "ol": cnt["ol"], "ar": cnt["ar"], "or": cnt["or"],
            "L_share_pct": round(100.0 * vl / nl, 2) if nl else None,
            "Va_share_pct": round(100.0 * va / nl, 2) if nl else None,
            "edy_pct": round(100.0 * edy / max(n, 1), 2),
            "ve_over_veva_pct": round(100.0 * ve / max(ve + va_all, 1), 2),
        }

    monthly_table = []
    for m, fol, sign, phase, side in ZODIAC_12:
        lz = by_fol_lz[fol]
        rc = by_fol_rc[fol]
        monthly_table.append({
            "month": m, "folio": fol, "sign": sign, "phase": phase, "side": side,
            "Lz": _fol_stats(lz),
            "RC": _fol_stats(rc),
            "Pooled": _fol_stats(lz + rc),
        })

    def _analyze_stream(key: str) -> dict:
        ms, ls, vas, edys, ves = [], [], [], [], []
        pre_l = pre_r = post_l = post_r = 0
        pre_a = pre_o = post_a = post_o = 0
        f72_pre_l = f72_pre_r = f72_post_l = f72_post_r = 0
        for row in monthly_table:
            st = row[key]
            if st["L_share_pct"] is not None:
                ms.append(row["month"])
                ls.append(st["L_share_pct"])
                vas.append(st["Va_share_pct"])
                edys.append(st["edy_pct"])
                ves.append(st["ve_over_veva_pct"])
            l_n = st["al"] + st["ol"]
            r_n = st["ar"] + st["or"]
            a_n = st["al"] + st["ar"]
            o_n = st["ol"] + st["or"]
            if row["phase"] == "Pre":
                pre_l += l_n; pre_r += r_n; pre_a += a_n; pre_o += o_n
                if row["folio"].startswith("f72"):
                    f72_pre_l += l_n; f72_pre_r += r_n
            else:
                post_l += l_n; post_r += r_n; post_a += a_n; post_o += o_n
                if row["folio"].startswith("f72"):
                    f72_post_l += l_n; f72_post_r += r_n

        rl_m, pl_m = spearmanr(ms, ls)
        ra_m, pa_m = spearmanr(ms, vas)
        rl_edy, pl_edy = spearmanr(ls, edys)
        rl_ve, pl_ve = spearmanr(ls, ves)
        ra_edy, pa_edy = spearmanr(vas, edys)
        ra_ve, pa_ve = spearmanr(vas, ves)

        or_l, p_l = fisher_exact([[post_l, post_r], [pre_l, pre_r]])
        or_a, p_a = fisher_exact([[post_a, post_o], [pre_a, pre_o]])
        or_f72, p_f72 = fisher_exact([[f72_post_l, f72_post_r], [f72_pre_l, f72_pre_r]])

        return {
            "n_months_with_liquids": len(ms),
            "pre_L_pct": round(100.0 * pre_l / max(pre_l + pre_r, 1), 2),
            "post_L_pct": round(100.0 * post_l / max(post_l + post_r, 1), 2),
            "post_vs_pre_L_fisher_or": round(float(or_l), 3),
            "post_vs_pre_L_fisher_p": float(f"{p_l:.3e}"),
            "within_f72_foldout_L_fisher_or": round(float(or_f72), 3),
            "within_f72_foldout_L_fisher_p": float(f"{p_f72:.3e}"),
            "pre_Va_pct": round(100.0 * pre_a / max(pre_a + pre_o, 1), 2),
            "post_Va_pct": round(100.0 * post_a / max(post_a + post_o, 1), 2),
            "post_vs_pre_Va_fisher_or": round(float(or_a), 3),
            "post_vs_pre_Va_fisher_p": float(f"{p_a:.3e}"),
            "month_1to12_vs_L_spearman_r": round(float(rl_m), 4),
            "month_1to12_vs_L_spearman_p": float(f"{pl_m:.3e}"),
            "month_1to12_vs_Va_spearman_r": round(float(ra_m), 4),
            "month_1to12_vs_Va_spearman_p": float(f"{pa_m:.3e}"),
            "L_vs_edy_anchor_spearman_r": round(float(rl_edy), 4),
            "L_vs_edy_anchor_spearman_p": float(f"{pl_edy:.3e}"),
            "L_vs_Ve_anchor_spearman_r": round(float(rl_ve), 4),
            "L_vs_Ve_anchor_spearman_p": float(f"{pl_ve:.3e}"),
            "Va_vs_edy_anchor_spearman_r": round(float(ra_edy), 4),
            "Va_vs_edy_anchor_spearman_p": float(f"{pa_edy:.3e}"),
            "Va_vs_Ve_anchor_spearman_r": round(float(ra_ve), 4),
            "Va_vs_Ve_anchor_spearman_p": float(f"{pa_ve:.3e}"),
        }

    out = {
        "experiment": "Exp638: Zodiac 12-Month Liquid-Suffix Trajectory (`-r -> -l` & `V:a -> V:o`) vs Solstice Anchors (`-edy` & `V:e`)",
        "streams": {
            "Lz_Labels": _analyze_stream("Lz"),
            "RC_Rings": _analyze_stream("RC"),
            "Pooled_Lz_plus_RC": _analyze_stream("Pooled"),
        },
        "monthly_12folio_table": monthly_table,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp638()
