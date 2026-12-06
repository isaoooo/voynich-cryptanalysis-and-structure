#!/usr/bin/env python3
"""
Exp657 (堅実2・W3/W4): 2×3 Factorial Dissection of `ok-` vs `ot-` × (`-m` vs `-y_bare` vs `OTHER_non_m` vs `Liquid`)
=====================================================================================================================
Exp654 found that `Lc_Frame` (`o- + G:k + Non-Liquid`) surges 3.75x at Line-Final `W_last` (24.44% vs 7.94% Liquid).
Because `OTHER_cons` includes `-m` (known line-final marker, e.g., `okam`), we perform a strict 2 × 4 factorial audit:
  - Prefix/Gallows: `ok-` (`o-` + `G:k`) vs `ot-` (`o-` + `G:t`)
  - Suffix class: `-m`, `-y_bare` (non-`-dy`/`-ey` `-y`), `OTHER_non_m` (non-liquid, non-`-m`, non-`-y`), `Liquid` (`-al/-ol/-ar/-or`)

We test:
  1. Removing 100% of `-m` tokens, does pure `-y_bare` STILL surge at `W_last` and late line position (`rel_pos`)
     over `Liquid` in BOTH `ok-` AND `ot-` (and replicate blind Odd -> Even)?
  2. Do `ok-` and `ot-` diverge in `W_last`, `rel_pos`, section profile, or physical label classes (`Lc` vs `Lf` vs `Lz`)?
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

LIQ4 = ("al", "ol", "ar", "or")


def classify_suf4(w: str) -> str | None:
    if w.endswith("m") or w.endswith("g"):
        return "m_g"
    if w.endswith("edy") or w.endswith("eedy") or w.endswith("ey") or w.endswith("eey") or w.endswith("dy"):
        return None
    if w.endswith(LIQ4):
        return "Liquid"
    if w.endswith("in") or w.endswith("n"):
        return None
    if w.endswith("y"):
        return "y_bare"
    return "OTHER_non_m"


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def run_exp657() -> dict:
    print("=" * 72)
    print("EXP 657: 2×4 FACTORIAL DISSECTION OF ok- vs ot- × (-m / -y_bare / OTHER / Liquid)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    cells = defaultdict(list)
    lbl_ok_ot = defaultdict(Counter)

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        lt = ln.locus_type.lstrip("@+*&~=")
        ws = [t.word for t in ln.tokens]

        if ln.locus_class != "P":
            if lt.startswith(("Lc", "Lf", "Lz", "Ln", "Lt", "Ls")):
                cls = lt[:2]
                for w in ws:
                    if w.startswith("o") and "k" in w and "t" not in w:
                        lbl_ok_ot[cls]["ok"] += 1
                    elif w.startswith("o") and "t" in w and "k" not in w:
                        lbl_ok_ot[cls]["ot"] += 1
            continue

        L = len(ws)
        is_odd = (folio_num(fol) % 2 == 1)
        sec_key = f"H_{dial}" if sec == "H" else sec
        for j, w in enumerate(ws):
            if not w.startswith("o"):
                continue
            has_k = "k" in w
            has_t = "t" in w
            if has_k == has_t:
                continue  # require pure ok- or pure ot-
            pref = "ok" if has_k else "ot"
            suf = classify_suf4(w)
            if suf is None:
                continue
            rel_pos = j / (L - 1) if L > 1 else 0.5
            cells[(pref, suf)].append({
                "word": w, "rel_pos": rel_pos, "is_wlast": j == L - 1,
                "is_w0": j == 0, "is_odd": is_odd, "sec": sec_key, "dial": dial,
            })

    summary = {}
    for pref in ("ok", "ot"):
        for suf in ("m_g", "y_bare", "OTHER_non_m", "Liquid"):
            recs = cells[(pref, suf)]
            n = len(recs)
            wl = sum(r["is_wlast"] for r in recs)
            w0 = sum(r["is_w0"] for r in recs)
            odd_p = [r["rel_pos"] for r in recs if r["is_odd"]]
            even_p = [r["rel_pos"] for r in recs if not r["is_odd"]]
            odd_wl = [r["is_wlast"] for r in recs if r["is_odd"]]
            even_wl = [r["is_wlast"] for r in recs if not r["is_odd"]]
            summary[f"{pref}_{suf}"] = {
                "n": n,
                "wlast_cnt": wl,
                "wlast_pct": round(100.0 * wl / n, 2) if n else 0.0,
                "w0_pct": round(100.0 * w0 / n, 2) if n else 0.0,
                "mean_rel_pos": round(float(np.mean([r["rel_pos"] for r in recs])), 4) if n else 0.0,
                "odd_wlast_pct": round(100.0 * float(np.mean(odd_wl)), 2) if odd_wl else 0.0,
                "even_wlast_pct": round(100.0 * float(np.mean(even_wl)), 2) if even_wl else 0.0,
                "odd_pos": round(float(np.mean(odd_p)), 4) if odd_p else 0.0,
                "even_pos": round(float(np.mean(even_p)), 4) if even_p else 0.0,
            }
            d = summary[f"{pref}_{suf}"]
            print(f"  {pref:2s} + {suf:11s} (n={n:4d}): W_last={d['wlast_pct']:5.1f}% (O:{d['odd_wlast_pct']:4.1f}/E:{d['even_wlast_pct']:4.1f}) | pos={d['mean_rel_pos']:.4f}")

    # Key factorial tests:
    def fisher_wl(k1: str, k2: str) -> dict:
        d1, d2 = summary[k1], summary[k2]
        ov, pv = fisher_exact([[d1["wlast_cnt"], d1["n"] - d1["wlast_cnt"]], [d2["wlast_cnt"], d2["n"] - d2["wlast_cnt"]]])
        return {"pct1": d1["wlast_pct"], "pct2": d2["wlast_pct"], "or": round(float(ov), 3), "p": float(f"{pv:.4g}")}

    def mw_pos(p1: tuple[str, str], p2: tuple[str, str]) -> float:
        _, pv = mannwhitneyu([r["rel_pos"] for r in cells[p1]], [r["rel_pos"] for r in cells[p2]])
        return float(f"{pv:.4g}")

    tests = {
        "ok_ybare_vs_ok_Liquid_Wlast": fisher_wl("ok_y_bare", "ok_Liquid"),
        "ot_ybare_vs_ot_Liquid_Wlast": fisher_wl("ot_y_bare", "ot_Liquid"),
        "ok_OTHER_non_m_vs_ok_Liquid_Wlast": fisher_wl("ok_OTHER_non_m", "ok_Liquid"),
        "ot_OTHER_non_m_vs_ot_Liquid_Wlast": fisher_wl("ot_OTHER_non_m", "ot_Liquid"),
        "ok_vs_ot_within_ybare_Wlast": fisher_wl("ok_y_bare", "ot_y_bare"),
        "ok_vs_ot_within_Liquid_Wlast": fisher_wl("ok_Liquid", "ot_Liquid"),
        "ok_ybare_vs_ok_Liquid_pos_mwu_p": mw_pos(("ok", "y_bare"), ("ok", "Liquid")),
        "ot_ybare_vs_ot_Liquid_pos_mwu_p": mw_pos(("ot", "y_bare"), ("ot", "Liquid")),
        "ok_vs_ot_within_ybare_pos_mwu_p": mw_pos(("ok", "y_bare"), ("ot", "y_bare")),
    }

    # Physical labels ok vs ot breakdown
    lbl_summary = {}
    for cls in ("Lc", "Lf", "Lz", "Ln", "Lt", "Ls"):
        ok_c, ot_c = lbl_ok_ot[cls]["ok"], lbl_ok_ot[cls]["ot"]
        tot = ok_c + ot_c
        lbl_summary[cls] = {"ok": int(ok_c), "ot": int(ot_c), "ok_share_pct": round(100.0 * ok_c / tot, 1) if tot else 0.0}
    or_lc_lz, p_lc_lz = fisher_exact([[lbl_ok_ot["Lc"]["ok"], lbl_ok_ot["Lc"]["ot"]], [lbl_ok_ot["Lz"]["ok"], lbl_ok_ot["Lz"]["ot"]]])

    print(f"\n  Pure -y_bare (ZERO -m!) vs Liquid W_last:")
    print(f"    ok- : {tests['ok_ybare_vs_ok_Liquid_Wlast']['pct1']}% vs {tests['ok_ybare_vs_ok_Liquid_Wlast']['pct2']}% (OR={tests['ok_ybare_vs_ok_Liquid_Wlast']['or']}, p={tests['ok_ybare_vs_ok_Liquid_Wlast']['p']})")
    print(f"    ot- : {tests['ot_ybare_vs_ot_Liquid_Wlast']['pct1']}% vs {tests['ot_ybare_vs_ot_Liquid_Wlast']['pct2']}% (OR={tests['ot_ybare_vs_ot_Liquid_Wlast']['or']}, p={tests['ot_ybare_vs_ot_Liquid_Wlast']['p']})")
    print(f"  OTHER_non_m (ZERO -m!) vs Liquid W_last:")
    print(f"    ok- : {tests['ok_OTHER_non_m_vs_ok_Liquid_Wlast']['pct1']}% vs {tests['ok_OTHER_non_m_vs_ok_Liquid_Wlast']['pct2']}% (OR={tests['ok_OTHER_non_m_vs_ok_Liquid_Wlast']['or']}, p={tests['ok_OTHER_non_m_vs_ok_Liquid_Wlast']['p']})")
    print(f"    ot- : {tests['ot_OTHER_non_m_vs_ot_Liquid_Wlast']['pct1']}% vs {tests['ot_OTHER_non_m_vs_ot_Liquid_Wlast']['pct2']}% (OR={tests['ot_OTHER_non_m_vs_ot_Liquid_Wlast']['or']}, p={tests['ot_OTHER_non_m_vs_ot_Liquid_Wlast']['p']})")
    print(f"  ok- vs ot- within -y_bare: W_last p={tests['ok_vs_ot_within_ybare_Wlast']['p']}, pos p={tests['ok_vs_ot_within_ybare_pos_mwu_p']}")
    print(f"  Physical Labels ok/(ok+ot): {lbl_summary} | Lc vs Lz ok-ratio OR={or_lc_lz:.3f}, p={p_lc_lz:.4g}")

    out = {
        "experiment": "Exp657: 2×4 Factorial Dissection of ok- vs ot- × (-m / -y_bare / OTHER_non_m / Liquid)",
        "cells": summary,
        "tests": tests,
        "physical_labels_ok_vs_ot": {
            "by_class": lbl_summary,
            "Lc_vs_Lz_ok_or": round(float(or_lc_lz), 3),
            "Lc_vs_Lz_ok_p": float(f"{p_lc_lz:.4g}"),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp657_ok_vs_ot_2x3_factorial_wlast_m_vs_ybare_dissection.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp657()
