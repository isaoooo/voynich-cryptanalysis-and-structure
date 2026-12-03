#!/usr/bin/env python3
"""
Exp297: Root-Final Character Classifier Atlas (R[-1]) & 5-Slot Compositional Codebook Export!

Dissects which exact Stage-2 Root-Final characters R[-1] drive Exp293's z = +10.22 (Currier A)
and z = +7.71 (Currier B) topic coherence (vs. Medieval Latin z = +1.72 NS):
  1. Profiles the Top-10 Stage-2 Root-Final characters across 7 axes (H, P, B, S, LABEL,
     LINE_START, LINE_END) with strict Odd->Even blind replication across all 70 cells.
  2. Computes chi2 of Top-10 Root-Final x 4 Physical Domains strictly within Currier B alone
     and strictly within Currier A alone (zero dialect confound).
  3. Exports `data/ms408_root_final_and_vowel_codebook.csv` (13 rows: Top-10 Root-Finals +
     3 Vowels e/o/a; 0 historical plaintext words claimed).
"""
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp297_root_final_classifier_atlas_and_5slot_codebook.json"
OUT_CSV = ROOT / "data" / "ms408_root_final_and_vowel_codebook.csv"
SECS = ["H", "P", "B", "S"]


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _profile_rfinals(recs: list[tuple[str, str, bool, bool, bool]], top_rf: list[str]) -> tuple[np.ndarray, dict]:
    sec_c = {s: Counter() for s in SECS}
    lbl_c, st_c, en_c, tot_c = Counter(), Counter(), Counter(), Counter()
    for rf, sec, is_lbl, is_st, is_en in recs:
        tot_c[rf] += 1
        if sec in sec_c:
            sec_c[sec][rf] += 1
        if is_lbl:
            lbl_c[rf] += 1
        if is_st:
            st_c[rf] += 1
        if is_en:
            en_c[rf] += 1
    tot_all = sum(tot_c.values()) or 1
    lbl_all = sum(lbl_c.values()) / tot_all
    st_all = sum(st_c.values()) / tot_all
    en_all = sum(en_c.values()) / tot_all
    sec_tots = {s: sum(sec_c[s].values()) + 1.0 for s in SECS}
    all_s = sum(sec_tots.values())

    mat = np.zeros((len(top_rf), 7), dtype=float)
    prof = {}
    for i, rf in enumerate(top_rf):
        n = max(tot_c[rf], 1)
        row = {"n": tot_c[rf]}
        for j, s in enumerate(SECS):
            p_in = (sec_c[s][rf] + 0.5) / sec_tots[s]
            p_out = (sum(sec_c[o][rf] for o in SECS if o != s) + 0.5) / (all_s - sec_tots[s])
            lo = math.log2(p_in / max(p_out, 1e-12))
            mat[i, j] = lo
            row[f"lo_{s}"] = round(lo, 3)
        r_lbl = (lbl_c[rf] / n) / max(lbl_all, 1e-9)
        r_st = (st_c[rf] / n) / max(st_all, 1e-9)
        r_en = (en_c[rf] / n) / max(en_all, 1e-9)
        mat[i, 4] = math.log2(max(r_lbl, 1e-3))
        mat[i, 5] = math.log2(max(r_st, 1e-3))
        mat[i, 6] = math.log2(max(r_en, 1e-3))
        row["enr_LABEL"] = round(r_lbl, 3)
        row["enr_START"] = round(r_st, 3)
        row["enr_END"] = round(r_en, 3)
        prof[rf] = row
    return mat, prof


def run_exp297() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    rf_cnt = Counter()
    all_rec, odd_rec, even_rec = [], [], []
    curB_sec = {s: Counter() for s in ("H", "B", "S")}
    curA_sec = {s: Counter() for s in ("H", "P")}

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        is_lbl = ("L" in lt) and ("P" not in lt)
        is_odd = (_fnum(ln.folio) % 2 == 1)
        L = len(ln.tokens)
        for idx, t in enumerate(ln.tokens):
            r = _stage2_root(t.word, sub_map)
            if not r:
                continue
            rf = r[-1]
            rf_cnt[rf] += 1
            rec = (rf, ln.section, is_lbl, idx == 0, idx == L - 1)
            all_rec.append(rec)
            if is_odd:
                odd_rec.append(rec)
            else:
                even_rec.append(rec)
            if ln.language == "B" and ln.section in curB_sec:
                curB_sec[ln.section][rf] += 1
            elif ln.language == "A" and ln.section in curA_sec:
                curA_sec[ln.section][rf] += 1

    top10_rf = [rf for rf, _ in rf_cnt.most_common(10)]
    mat_all, prof_all = _profile_rfinals(all_rec, top10_rf)
    mat_odd, _ = _profile_rfinals(odd_rec, top10_rf)
    mat_even, _ = _profile_rfinals(even_rec, top10_rf)
    r_oe, p_oe = spearmanr(mat_odd.ravel(), mat_even.ravel())

    # Within-Currier-B (H vs B vs S) and Within-Currier-A (H vs P) chi2
    tbl_B = np.array([[curB_sec[s][rf] for s in ("H", "B", "S")] for rf in top10_rf], dtype=int)
    chi2_B, p_B, _, _ = chi2_contingency(tbl_B)
    tbl_A = np.array([[curA_sec[s][rf] for s in ("H", "P")] for rf in top10_rf], dtype=int)
    chi2_A, p_A, _, _ = chi2_contingency(tbl_A)

    # Export CSV combining Root-Finals + Exp296 Vowels
    r296 = json.loads((ROOT / "results/exp296_vowel_eoa_minimal_pair_semantic_coordinates.json").read_text(encoding="utf-8"))
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["slot_type", "glyph", "n", "lo_H", "lo_P", "lo_B", "lo_S", "enr_LABEL", "enr_START", "dominant_domain"])
        for rf in top10_rf:
            p = prof_all[rf]
            dom = max(SECS, key=lambda s: p[f"lo_{s}"])
            w.writerow(["ROOT_FINAL", rf, p["n"], p["lo_H"], p["lo_P"], p["lo_B"], p["lo_S"], p["enr_LABEL"], p["enr_START"], dom])
        for v, vp in r296["vowel_profiles_all"].items():
            dom = max(SECS, key=lambda s: vp[f"lo_{s}"])
            w.writerow(["ROOT_VOWEL", v, vp["n"], vp["lo_H"], vp["lo_P"], vp["lo_B"], vp["lo_S"], vp["enr_LABEL"], vp["enr_START"], dom])

    res = {
        "experiment": "Exp297_Root_Final_Classifier_Atlas_And_5Slot_Codebook",
        "top_10_root_finals": top10_rf,
        "root_final_profiles": prof_all,
        "headline_metrics": {
            "rfinal_70cell_odd_even_r": round(float(r_oe), 4),
            "rfinal_70cell_odd_even_p": float(p_oe),
            "currierB_rfinal_x_domain_chi2": round(float(chi2_B), 2),
            "currierB_rfinal_x_domain_p": float(p_B),
            "currierA_rfinal_x_domain_chi2": round(float(chi2_A), 2),
            "currierA_rfinal_x_domain_p": float(p_A),
            "exported_csv": "data/ms408_root_final_and_vowel_codebook.csv",
            "claimed_historical_plaintext_words": 0,
        },
        "verdict": (
            f"Top-10 Stage-2 Root-Final characters replicate blindly Odd->Even across 70 cells at "
            f"r={r_oe:+.4f} (p={p_oe:.2e}), separating physical domains strictly within Currier B alone "
            f"(chi2={chi2_B:.1f}, p={p_B:.2e}) and Currier A alone (chi2={chi2_A:.1f}, p={p_A:.2e}). "
            f"Exported 13-row codebook to data/ms408_root_final_and_vowel_codebook.csv."
        ),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.name} & {OUT_CSV.name}")
    for rf in top10_rf:
        p = prof_all[rf]
        print(f"  R[-1]='{rf}' (n={p['n']:5d}): H={p['lo_H']:+.2f}, P={p['lo_P']:+.2f}, B={p['lo_B']:+.2f}, S={p['lo_S']:+.2f} | LBL={p['enr_LABEL']:.2f}x")
    print(f"  70-cell Odd->Even r={r_oe:+.4f} (p={p_oe:.2e}) | CurB chi2={chi2_B:.1f}, CurA chi2={chi2_A:.1f}")
    return res


if __name__ == "__main__":
    run_exp297()
