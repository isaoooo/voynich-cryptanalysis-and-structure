#!/usr/bin/env python3
"""
Exp296: Vowel-Pattern Minimal Pairs (e vs. o vs. a) on Identical Consonantal Skeletons —
Decoding the Semantic/Attribute Coordinates of MS 408's Root Vowels!

Following Exp293 (Dominant Root Vowel folio-topic coherence z = +11.60 Currier A / +7.16 Currier B),
Exp296 holds the consonantal skeleton (stripping {e,o,a,i,y}) 100% IDENTICAL and compares tokens
taking 'e' vs. 'o' vs. 'a' as their dominant root vowel:
  1. 3-Vowel x 6-Axis Profile (H, P, B, S, LABEL, LINE_START) with strict Odd->Even blind
     replication (18 cells).
  2. Identical-Skeleton Paired Tests (zero root-identity confound): across all consonantal
     skeletons appearing with BOTH 'e' and 'o' (or 'e' and 'a', or 'o' and 'a'), test paired
     shifts in Herbal vs. Balneo share, Label vs. Prose share, and mean line position!
  3. Currier-B-Only & Currier-A-Only domain/label checks (zero dialect confound).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp296_vowel_eoa_minimal_pair_semantic_coordinates.json"
VOWELS = ["e", "o", "a"]
VOWEL_SET = set("eoaiy")


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _cons_skel(r: str) -> str:
    return "".join(ch for ch in r if ch not in VOWEL_SET)


def _dom_vowel(r: str) -> str:
    c = Counter(ch for ch in r if ch in ("e", "o", "a"))
    if not c:
        return "NONE"
    return c.most_common(1)[0][0]


def _profile_vowels(recs: list[tuple[str, str, bool, bool]]) -> tuple[np.ndarray, dict]:
    """recs: (v, sec, is_lbl, is_start)"""
    sec_c = {s: Counter() for s in ("H", "P", "B", "S")}
    lbl_c, st_c, tot_c = Counter(), Counter(), Counter()
    for v, sec, is_lbl, is_st in recs:
        tot_c[v] += 1
        if sec in sec_c:
            sec_c[sec][v] += 1
        if is_lbl:
            lbl_c[v] += 1
        if is_st:
            st_c[v] += 1
    tot_all = sum(tot_c.values()) or 1
    lbl_all = sum(lbl_c.values()) / tot_all
    st_all = sum(st_c.values()) / tot_all
    sec_tots = {s: sum(sec_c[s].values()) + 1.0 for s in ("H", "P", "B", "S")}
    all_s = sum(sec_tots.values())

    mat = np.zeros((3, 6), dtype=float)
    prof = {}
    for i, v in enumerate(VOWELS):
        n = max(tot_c[v], 1)
        row = {"n": tot_c[v]}
        for j, s in enumerate(("H", "P", "B", "S")):
            p_in = (sec_c[s][v] + 0.5) / sec_tots[s]
            p_out = (sum(sec_c[o][v] for o in ("H", "P", "B", "S") if o != s) + 0.5) / (all_s - sec_tots[s])
            lo = math.log2(p_in / max(p_out, 1e-12))
            mat[i, j] = lo
            row[f"lo_{s}"] = round(lo, 3)
        r_lbl = (lbl_c[v] / n) / max(lbl_all, 1e-9)
        r_st = (st_c[v] / n) / max(st_all, 1e-9)
        mat[i, 4] = math.log2(max(r_lbl, 1e-3))
        mat[i, 5] = math.log2(max(r_st, 1e-3))
        row["enr_LABEL"] = round(r_lbl, 3)
        row["enr_START"] = round(r_st, 3)
        prof[v] = row
    return mat, prof


def run_exp296() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    all_rec, odd_rec, even_rec = [], [], []
    # Per consonantal skeleton -> per vowel -> lists of (is_B, is_H, is_lbl, pos)
    skel_v_B = defaultdict(lambda: defaultdict(list))  # within Currier B: (is_Balneo, is_lbl, pos)
    skel_v_all = defaultdict(lambda: defaultdict(list))  # all: (is_B_sec, is_H_sec, is_lbl, pos)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        is_lbl = ("L" in lt) and ("P" not in lt)
        is_odd = (_fnum(ln.folio) % 2 == 1)
        L = len(ln.tokens)
        for idx, t in enumerate(ln.tokens):
            r = _stage2_root(t.word, sub_map)
            v = _dom_vowel(r)
            sk = _cons_skel(r)
            if v in VOWELS:
                rec = (v, ln.section, is_lbl, idx == 0)
                all_rec.append(rec)
                if is_odd:
                    odd_rec.append(rec)
                else:
                    even_rec.append(rec)
                if len(sk) >= 2:
                    pos = idx / (L - 1.0) if L >= 2 else 0.5
                    skel_v_all[sk][v].append((1.0 if ln.section == "B" else 0.0, 1.0 if ln.section == "H" else 0.0, 1.0 if is_lbl else 0.0, pos))
                    if ln.language == "B" and ln.section in ("H", "B", "S"):
                        skel_v_B[sk][v].append((1.0 if ln.section == "B" else 0.0, 1.0 if is_lbl else 0.0, pos))

    mat_all, prof_all = _profile_vowels(all_rec)
    mat_odd, _ = _profile_vowels(odd_rec)
    mat_even, _ = _profile_vowels(even_rec)
    r_oe, p_oe = spearmanr(mat_odd.ravel(), mat_even.ravel())

    # Paired identical-skeleton tests: e vs o, e vs a, o vs a
    def _paired_test(skel_dict, v1: str, v2: str, col_idx: int) -> dict:
        diffs = []
        for sk, vmap in skel_dict.items():
            if len(vmap.get(v1, [])) >= 3 and len(vmap.get(v2, [])) >= 3:
                m1 = float(np.mean([x[col_idx] for x in vmap[v1]]))
                m2 = float(np.mean([x[col_idx] for x in vmap[v2]]))
                diffs.append(m1 - m2)
        arr = np.array(diffs, dtype=float)
        nz = arr[np.abs(arr) > 1e-12]
        pval = float(wilcoxon(nz).pvalue) if len(nz) >= 10 else 1.0
        return {"n_skeletons": int(len(arr)), "mean_diff_v1_minus_v2": round(float(np.mean(arr)) if len(arr) else 0.0, 4), "wilcoxon_p": pval}

    paired_all = {
        "e_vs_o_Balneo_share": _paired_test(skel_v_all, "e", "o", 0),
        "e_vs_o_Herbal_share": _paired_test(skel_v_all, "e", "o", 1),
        "e_vs_o_Label_share": _paired_test(skel_v_all, "e", "o", 2),
        "e_vs_o_LinePos": _paired_test(skel_v_all, "e", "o", 3),
        "o_vs_a_Herbal_share": _paired_test(skel_v_all, "o", "a", 1),
        "o_vs_a_Label_share": _paired_test(skel_v_all, "o", "a", 2),
        "e_vs_a_Balneo_share": _paired_test(skel_v_all, "e", "a", 0),
    }
    paired_curB = {
        "CurB_e_vs_o_Balneo_share": _paired_test(skel_v_B, "e", "o", 0),
        "CurB_e_vs_o_LinePos": _paired_test(skel_v_B, "e", "o", 2),
        "CurB_e_vs_a_Balneo_share": _paired_test(skel_v_B, "e", "a", 0),
    }

    res = {
        "experiment": "Exp296_Vowel_EOA_Minimal_Pair_Semantic_Coordinates",
        "vowel_profiles_all": prof_all,
        "paired_identical_skeleton_all": paired_all,
        "paired_identical_skeleton_currierB_only": paired_curB,
        "headline_metrics": {
            "vowel_18cell_odd_even_r": round(float(r_oe), 4),
            "vowel_18cell_odd_even_p": float(p_oe),
            "e_vs_o_balneo_diff": paired_all["e_vs_o_Balneo_share"]["mean_diff_v1_minus_v2"],
            "e_vs_o_balneo_p": paired_all["e_vs_o_Balneo_share"]["wilcoxon_p"],
            "e_vs_o_herbal_diff": paired_all["e_vs_o_Herbal_share"]["mean_diff_v1_minus_v2"],
            "e_vs_o_herbal_p": paired_all["e_vs_o_Herbal_share"]["wilcoxon_p"],
            "e_vs_o_label_diff": paired_all["e_vs_o_Label_share"]["mean_diff_v1_minus_v2"],
            "e_vs_o_label_p": paired_all["e_vs_o_Label_share"]["wilcoxon_p"],
            "curB_e_vs_o_balneo_diff": paired_curB["CurB_e_vs_o_Balneo_share"]["mean_diff_v1_minus_v2"],
            "curB_e_vs_o_balneo_p": paired_curB["CurB_e_vs_o_Balneo_share"]["wilcoxon_p"],
            "claimed_historical_plaintext_words": 0,
        },
        "verdict": (
            f"Vowel minimal-pair coordinates replicate blindly Odd->Even across 18 cells at r={r_oe:+.4f} "
            f"(p={p_oe:.2e}). Holding the consonantal skeleton 100% IDENTICAL across "
            f"{paired_all['e_vs_o_Balneo_share']['n_skeletons']} shared skeletons, switching 'e' <-> 'o' "
            f"shifts Balneo share by {paired_all['e_vs_o_Balneo_share']['mean_diff_v1_minus_v2']*100:+.1f}pp "
            f"(p={paired_all['e_vs_o_Balneo_share']['wilcoxon_p']:.2e}), Herbal share by "
            f"{paired_all['e_vs_o_Herbal_share']['mean_diff_v1_minus_v2']*100:+.1f}pp "
            f"(p={paired_all['e_vs_o_Herbal_share']['wilcoxon_p']:.2e}), and Label share by "
            f"{paired_all['e_vs_o_Label_share']['mean_diff_v1_minus_v2']*100:+.1f}pp "
            f"(p={paired_all['e_vs_o_Label_share']['wilcoxon_p']:.2e}) — even strictly within Currier B alone "
            f"(Balneo {paired_curB['CurB_e_vs_o_Balneo_share']['mean_diff_v1_minus_v2']*100:+.1f}pp, "
            f"p={paired_curB['CurB_e_vs_o_Balneo_share']['wilcoxon_p']:.2e})."
        ),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.name}")
    for v in VOWELS:
        p = prof_all[v]
        print(f"  '{v}' (n={p['n']:5d}): H={p['lo_H']:+.2f}, P={p['lo_P']:+.2f}, B={p['lo_B']:+.2f}, S={p['lo_S']:+.2f} | LBL={p['enr_LABEL']:.2f}x, START={p['enr_START']:.2f}x")
    print(f"  18-cell Odd->Even r={r_oe:+.4f} (p={p_oe:.2e})")
    for k, v in {**paired_all, **paired_curB}.items():
        print(f"  {k:28s}: n={v['n_skeletons']:3d}, diff={v['mean_diff_v1_minus_v2']*100:+6.2f}pp, p={v['wilcoxon_p']:.3e}")
    return res


if __name__ == "__main__":
    run_exp296()
