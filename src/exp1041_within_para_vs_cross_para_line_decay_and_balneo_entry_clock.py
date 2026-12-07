#!/usr/bin/env python3
"""
Exp1041 (Layer-4 Pivot — Within-Paragraph Line-by-Line Decay vs Cross-Paragraph Boundary Step
& Balneo Entry-Count Clock Audit):
In Exp1038, Stars' AR(1) memory ticked by discrete paragraph-entry count rather than elapsed word
count. This experiment directly compares LINE-BY-LINE similarity INSIDE a paragraph vs ACROSS a
paragraph boundary:
  Part A (Stars 11 Full Leaves — Line-Level Resolution):
    On all physical lines (>= 4 tokens), compute within-leaf demeaned Left-18, Top-50, Right-18,
    and Persistent-12 vectors, and compare:
      1. Within-Paragraph Lag-1 lines (L_i -> L_{i+1}, same para) vs Within-Paragraph Lag-2+ lines
         (does the state stay flat inside a paragraph, or drift line-by-line?)
      2. Within-Paragraph Lag-1 lines vs Cross-Paragraph Boundary Lag-1 lines (last line of P_k ->
         first line of P_{k+1}, physically adjacent lines on the page!)
      3. Length-Matched Interior Control: Within-Paragraph Lag-2 lines (L_i -> L_{i+2}, 0 para
         boundaries) vs Cross-Paragraph Lag-2 lines (penultimate line of P_k -> Line-1 of P_{k+1},
         1 para boundary, excluding short final lines and Line-0 headers!)
  Part B (Balneo Entry-Count Clock Test):
    Run the exact Exp1038 Lag-2 intervening-paragraph-length test on Balneo (15 folios, 84 paras).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings

LEFT_8 = ["", "cho", "qok", "sh", "ok", "ch", "ot", "she"]
RIGHT_4 = ["r", "ey", "edy", "in"]


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    r, p = spearmanr(ex, ey)
    return float(r), float(p)


def run_exp1041() -> dict:
    print("=== Exp1041 (Layer-4 Pivot): Within-Para vs Cross-Para Line Decay & Balneo Entry-Count Clock ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}
    l8_idx = [p_idx[p] for p in LEFT_8]
    r4_idx = [s_idx[s] for s in RIGHT_4]

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    # Part A: Stars line-level stream per leaf
    stars_fol_lines = defaultdict(list)
    para_id_global = 0
    cur_fol = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or r.folio != cur_fol:
            para_id_global += 1
            cur_fol = r.folio
        if len(ws) < 4:
            continue
        vp, v50, vs = np.zeros(18), np.zeros(50), np.zeros(18)
        n = len(ws)
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            vp[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
            if st in t50_idx:
                v50[t50_idx[st]] += 1.0 / n
            vs[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        v12 = np.concatenate([vp[l8_idx], vs[r4_idx]])
        stars_fol_lines[r.folio].append({
            "para_id": para_id_global,
            "is_l0": r.is_para_start_line,
            "n_toks": n,
            "L18": vp,
            "T50": v50,
            "R18": vs,
            "P12": v12,
            "C86": np.concatenate([vp, v50, vs]),
        })

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in stars_fol_lines if int(re.search(r"(\d+)", f).group(1)) >= 103})
    line_decay_res = {}
    for dname in ("L18", "T50", "R18", "P12", "C86"):
        wp_lag1, wp_lag2p, xp_lag1 = [], [], []
        wp_lag2_int, xp_lag2_int = [], []
        bg_same_leaf = []
        for ln in leaf_nums:
            fr, fv = f"f{ln}r", f"f{ln}v"
            if fr not in stars_fol_lines or fv not in stars_fol_lines:
                continue
            lns = stars_fol_lines[fr] + stars_fol_lines[fv]
            V = np.array([x[dname] for x in lns], dtype=float)
            M = V - V.mean(axis=0, keepdims=True)
            pids = [x["para_id"] for x in lns]
            m = len(lns)
            for i in range(m - 1):
                c1 = cos_sim(M[i], M[i + 1])
                if pids[i] == pids[i + 1]:
                    wp_lag1.append(c1)
                else:
                    xp_lag1.append(c1)
            for i in range(m - 2):
                c2 = cos_sim(M[i], M[i + 2])
                if pids[i] == pids[i + 2]:
                    wp_lag2_int.append(c2)
                elif pids[i + 2] == pids[i] + 1 and not lns[i]["is_l0"] and not lns[i + 2]["is_l0"]:
                    xp_lag2_int.append(c2)
            # All same-para Lag-2+ pairs & distant different-para pairs
            for i in range(m):
                for j in range(i + 2, m):
                    if pids[i] == pids[j]:
                        wp_lag2p.append(cos_sim(M[i], M[j]))
                    elif abs(pids[j] - pids[i]) >= 3:
                        bg_same_leaf.append(cos_sim(M[i], M[j]))

        _, p_wp1_vs_wp2 = mannwhitneyu(wp_lag1, wp_lag2p, alternative="two-sided")
        _, p_wp1_vs_xp1 = mannwhitneyu(wp_lag1, xp_lag1, alternative="two-sided")
        _, p_wp2_vs_xp2 = mannwhitneyu(wp_lag2_int, xp_lag2_int, alternative="two-sided")
        _, p_xp1_vs_bg = mannwhitneyu(xp_lag1, bg_same_leaf, alternative="greater")

        line_decay_res[dname] = {
            "within_para_lag1_mean": round(float(np.mean(wp_lag1)), 4),
            "within_para_lag2plus_mean": round(float(np.mean(wp_lag2p)), 4),
            "p_within_lag1_vs_lag2plus": float(f"{p_wp1_vs_wp2:.4e}"),
            "cross_para_adj_lag1_mean": round(float(np.mean(xp_lag1)), 4),
            "p_within_lag1_vs_cross_lag1": float(f"{p_wp1_vs_xp1:.4e}"),
            "within_para_lag2_int_mean": round(float(np.mean(wp_lag2_int)), 4),
            "cross_para_lag2_int_mean": round(float(np.mean(xp_lag2_int)), 4),
            "p_within_lag2_vs_cross_lag2_int": float(f"{p_wp2_vs_xp2:.4e}"),
            "distant_diff_para_bg_mean": round(float(np.mean(bg_same_leaf)), 4),
            "p_cross_lag1_gt_bg": float(f"{p_xp1_vs_bg:.4e}"),
            "counts": {"wp1": len(wp_lag1), "wp2p": len(wp_lag2p), "xp1": len(xp_lag1), "wp2_int": len(wp_lag2_int), "xp2_int": len(xp_lag2_int)},
        }
        print(
            f"  [Stars Line {dname:3s}] WP_L1={np.mean(wp_lag1):+.4f} vs WP_L2+={np.mean(wp_lag2p):+.4f} (p={p_wp1_vs_wp2:.2e}) | "
            f"CrossPara_L1={np.mean(xp_lag1):+.4f} (WP1vXP1 p={p_wp1_vs_xp1:.2e}, XP1>BG p={p_xp1_vs_bg:.2e}) | "
            f"IntL2: WP={np.mean(wp_lag2_int):+.4f} vs XP={np.mean(xp_lag2_int):+.4f} (p={p_wp2_vs_xp2:.2e})"
        )

    # Part B: Balneo Entry-Count Clock Test (same as Exp1038)
    bal_by_fol = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "B":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["toks"]) >= 8:
                bal_by_fol[cur["folio"]].append(cur)
            cur = {"folio": r.folio, "toks": [], "n_lines": 0}
        cur["n_lines"] += 1
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            cur["toks"].append((p_idx[p] if p in p_idx else p_idx[""], t50_idx.get(st, -1), s_idx[s] if s in s_idx else s_idx[""]))
    if cur is not None and len(cur["toks"]) >= 8:
        bal_by_fol[cur["folio"]].append(cur)

    bal_clock = {}
    for dname in ("L18", "T50", "R18", "C86"):
        sims_l2, mid_toks, end_toks = [], [], []
        for f, plist in sorted(bal_by_fol.items()):
            if len(plist) < 3:
                continue
            rows = []
            for pr in plist:
                vp, v50, vs = np.zeros(18), np.zeros(50), np.zeros(18)
                n = len(pr["toks"])
                for pi, s50, si in pr["toks"]:
                    vp[pi] += 1.0 / n
                    if 0 <= s50 < 50:
                        v50[s50] += 1.0 / n
                    vs[si] += 1.0 / n
                rows.append(vp if dname == "L18" else (v50 if dname == "T50" else (vs if dname == "R18" else np.concatenate([vp, v50, vs]))))
            M = np.array(rows) - np.mean(rows, axis=0, keepdims=True)
            tl = [len(pr["toks"]) for pr in plist]
            for i in range(len(M) - 2):
                sims_l2.append(cos_sim(M[i], M[i + 2]))
                mid_toks.append(tl[i + 1])
                end_toks.append(tl[i] + tl[i + 2])
        s_arr, mt_arr, et_arr = map(np.array, (sims_l2, mid_toks, end_toks))
        med = float(np.median(mt_arr))
        short_s, long_s = s_arr[mt_arr <= med], s_arr[mt_arr > med]
        _, p_mw = mannwhitneyu(short_s, long_s, alternative="two-sided")
        r_pt, p_pt = partial_spearman(s_arr, mt_arr, et_arr)
        bal_clock[dname] = {
            "n_lag2_pairs": len(s_arr),
            "short_mid_cos": round(float(short_s.mean()), 4),
            "long_mid_cos": round(float(long_s.mean()), 4),
            "mw_p": float(f"{p_mw:.4e}"),
            "partial_rho_tokens": round(r_pt, 4),
            "partial_p_tokens": float(f"{p_pt:.4e}"),
        }
        print(f"  [Balneo Clock {dname:3s} n={len(s_arr)}] Short={short_s.mean():+.4f} vs Long={long_s.mean():+.4f} (MW p={p_mw:.3f}) | Partial rho={r_pt:+.4f} (p={p_pt:.3f})")

    out = {
        "experiment": "Exp1041",
        "title": "Stars Within-Paragraph vs Cross-Paragraph Line-by-Line Decay & Balneo Entry-Count Clock",
        "stars_line_level_decay": line_decay_res,
        "balneo_entry_clock": bal_clock,
    }
    out_path = ROOT / "results/exp1041_within_para_vs_cross_para_line_decay_and_balneo_entry_clock.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1041()
