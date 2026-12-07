#!/usr/bin/env python3
"""
Exp1043 (Layer-4 Pivot — Balneo Line-by-Line Decay vs Paragraph Boundary &
Authentic Latin Prose Celsus/Apicius Variable-Length Word-Count Clock Control):
In Exp1041, Balneo ran on a strong ELAPSED WORD-COUNT CLOCK (4/4 partial rho=-0.31..-0.44,
p=0.001..0.023), opposite to Stars' discrete PARAGRAPH-ENTRY CLOCK (Exp1038: 4/4 p=0.41..0.90 NULL).

Part A (Balneo Line-by-Line Decay vs Paragraph Boundary):
  Tests whether Balneo drops sharply at paragraph boundaries (like Stars Left-18) or flows
  continuously across paragraph breaks without a sharp boundary cliff.

Part B (Authentic Latin Prose Word-Count Clock Control):
  Slices Celsus De Medicina and Apicius De Re Coquinaria into the EXACT SAME variable paragraph
  lengths as MS 408 Balneo (and also MS 408 Stars!) and runs the exact Exp1038/1041 Lag-2
  intervening-paragraph-length test (endpoint-controlled partial Spearman rho & Short vs Long MW)
  on Left-18, Top-50 Stems, Right-18, Combined 86D, and Raw Top-50 Words.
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


def eval_clock_on_folios(folios_vecs: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """folios_vecs: list of (M_demeaned [n_paras x D], tok_lens [n_paras])."""
    sims_l2, mid_toks, end_toks = [], [], []
    for M, tl in folios_vecs:
        if len(M) < 3:
            continue
        for i in range(len(M) - 2):
            sims_l2.append(cos_sim(M[i], M[i + 2]))
            mid_toks.append(tl[i + 1])
            end_toks.append(tl[i] + tl[i + 2])
    s_arr, mt_arr, et_arr = map(np.array, (sims_l2, mid_toks, end_toks))
    med = float(np.median(mt_arr))
    short_s, long_s = s_arr[mt_arr <= med], s_arr[mt_arr > med]
    _, p_mw = mannwhitneyu(short_s, long_s, alternative="two-sided")
    r_pt, p_pt = partial_spearman(s_arr, mt_arr, et_arr)
    return {
        "n_lag2_pairs": len(s_arr),
        "short_mid_cos": round(float(short_s.mean()), 4),
        "long_mid_cos": round(float(long_s.mean()), 4),
        "mw_p": float(f"{p_mw:.4e}"),
        "partial_rho_tokens": round(r_pt, 4),
        "partial_p_tokens": float(f"{p_pt:.4e}"),
    }


def run_exp1043() -> dict:
    print("=== Exp1043 (Layer-4 Pivot): Balneo Line Decay & Authentic Latin Variable-Length Word-Clock Control ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    # Part A: Balneo line-by-line decay vs paragraph boundary drop
    bal_fol_lines = defaultdict(list)
    bal_para_lens_by_fol = defaultdict(list)
    stars_para_lens_by_fol = defaultdict(list)
    pid = 0
    cur_fol = None
    cur_p_len = 0
    cur_sec = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or r.folio != cur_fol:
            if cur_fol is not None and cur_p_len >= 8:
                if cur_sec == "B":
                    bal_para_lens_by_fol[cur_fol].append(cur_p_len)
                elif cur_sec == "S":
                    stars_para_lens_by_fol[cur_fol].append(cur_p_len)
            pid += 1
            cur_fol = r.folio
            cur_sec = r.section
            cur_p_len = 0
        cur_p_len += len(ws)
        if r.section == "B" and len(ws) >= 4:
            vp, v50, vs = np.zeros(18), np.zeros(50), np.zeros(18)
            n = len(ws)
            for w in ws:
                p, rem, s = strip_with_rings(w, r1_s, r3_s)
                st = rem if rem else w
                vp[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
                if st in t50_idx:
                    v50[t50_idx[st]] += 1.0 / n
                vs[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
            bal_fol_lines[r.folio].append({
                "para_id": pid,
                "is_l0": r.is_para_start_line,
                "L18": vp,
                "T50": v50,
                "R18": vs,
                "C86": np.concatenate([vp, v50, vs]),
            })
    if cur_fol is not None and cur_p_len >= 8:
        if cur_sec == "B":
            bal_para_lens_by_fol[cur_fol].append(cur_p_len)
        elif cur_sec == "S":
            stars_para_lens_by_fol[cur_fol].append(cur_p_len)

    bal_line_res = {}
    for dname in ("L18", "T50", "R18", "C86"):
        wp1, wp2p, xp1, wp2_int, xp2_int, bg = [], [], [], [], [], []
        for f, lns in sorted(bal_fol_lines.items()):
            if len(lns) < 5:
                continue
            V = np.array([x[dname] for x in lns], dtype=float)
            M = V - V.mean(axis=0, keepdims=True)
            pids = [x["para_id"] for x in lns]
            m = len(lns)
            for i in range(m - 1):
                c1 = cos_sim(M[i], M[i + 1])
                if pids[i] == pids[i + 1]:
                    wp1.append(c1)
                else:
                    xp1.append(c1)
            for i in range(m - 2):
                c2 = cos_sim(M[i], M[i + 2])
                if pids[i] == pids[i + 2]:
                    wp2_int.append(c2)
                elif pids[i + 2] == pids[i] + 1 and not lns[i]["is_l0"] and not lns[i + 2]["is_l0"]:
                    xp2_int.append(c2)
            for i in range(m):
                for j in range(i + 2, m):
                    if pids[i] == pids[j]:
                        wp2p.append(cos_sim(M[i], M[j]))
                    elif abs(pids[j] - pids[i]) >= 2:
                        bg.append(cos_sim(M[i], M[j]))
        _, p_wp1_wp2 = mannwhitneyu(wp1, wp2p, alternative="two-sided")
        _, p_wp1_xp1 = mannwhitneyu(wp1, xp1, alternative="two-sided")
        _, p_xp1_bg = mannwhitneyu(xp1, bg, alternative="greater")
        bal_line_res[dname] = {
            "within_para_lag1": round(float(np.mean(wp1)), 4),
            "within_para_lag2plus": round(float(np.mean(wp2p)), 4),
            "p_wp1_vs_wp2p": float(f"{p_wp1_wp2:.4e}"),
            "cross_para_lag1": round(float(np.mean(xp1)), 4),
            "p_wp1_vs_xp1": float(f"{p_wp1_xp1:.4e}"),
            "bg_diff_para": round(float(np.mean(bg)), 4),
            "p_xp1_gt_bg": float(f"{p_xp1_bg:.4e}"),
        }
        print(
            f"  [Balneo Line {dname:3s}] WP_L1={np.mean(wp1):+.4f} vs WP_L2+={np.mean(wp2p):+.4f} (p={p_wp1_wp2:.2e}) | "
            f"Cross_L1={np.mean(xp1):+.4f} (WP1vXP1 p={p_wp1_xp1:.2e}, XP1>BG p={p_xp1_bg:.2e})"
        )

    # Part B: Authentic Latin Celsus & Apicius Variable-Length Word-Count Clock Control
    # Match exact Balneo paragraph-length templates (and Stars paragraph-length templates!)
    bal_templates = [v for _, v in sorted(bal_para_lens_by_fol.items()) if len(v) >= 3]
    stars_templates = [v for _, v in sorted(stars_para_lens_by_fol.items()) if len(v) >= 4]

    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if re.match(r"^[a-z]+$", w)]
    med_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_ws = [w.lower() for w in med_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-z]+$", w.lower())]

    latin_clock = {}
    for cname, ws in [("Latin_Celsus", celsus_ws), ("Latin_Apicius", apicius_ws)]:
        lr1, _, lr3, _ = extract_volvelle_108(ws, 18, 72, 18)
        lr1_s = sorted([p for p in lr1 if p], key=len, reverse=True)
        lr3_s = sorted([s for s in lr3 if s], key=len, reverse=True)
        lpl = sorted(list(lr1), key=lambda x: (x == "", x))
        lsl = sorted(list(lr3), key=lambda x: (x == "", x))
        lpi, lsi = {p: i for i, p in enumerate(lpl)}, {s: i for i, s in enumerate(lsl)}
        lsc = Counter()
        parsed = []
        for w in ws:
            p, rem, s = strip_with_rings(w, lr1_s, lr3_s)
            st = rem if rem else w
            lsc[st] += 1
            parsed.append((lpi[p] if p in lpi else lpi[""], st, lsi[s] if s in lsi else lsi[""], w))
        lt50 = {st: i for i, (st, _) in enumerate(lsc.most_common(50))}
        rw50 = {w: i for i, (w, _) in enumerate(Counter(ws).most_common(50))}

        for tname, tmpls in [("BalneoLen", bal_templates), ("StarsLen", stars_templates)]:
            f_l18, f_t50, f_r18, f_c86, f_raw50 = [], [], [], [], []
            pos = 0
            for tlens in tmpls:
                tot = sum(tlens)
                if pos + tot > len(parsed):
                    break
                r_l, r_50, r_r, r_86, r_rw = [], [], [], [], []
                for plen in tlens:
                    chunk = parsed[pos:pos + plen]
                    pos += plen
                    vp, v50, vs, vrw = np.zeros(18), np.zeros(50), np.zeros(18), np.zeros(50)
                    for pi, st, si, w in chunk:
                        vp[pi] += 1.0 / plen
                        if st in lt50:
                            v50[lt50[st]] += 1.0 / plen
                        vs[si] += 1.0 / plen
                        if w in rw50:
                            vrw[rw50[w]] += 1.0 / plen
                    r_l.append(vp); r_50.append(v50); r_r.append(vs)
                    r_86.append(np.concatenate([vp, v50, vs])); r_rw.append(vrw)
                tl_arr = np.array(tlens, dtype=float)
                f_l18.append((np.array(r_l) - np.mean(r_l, axis=0), tl_arr))
                f_t50.append((np.array(r_50) - np.mean(r_50, axis=0), tl_arr))
                f_r18.append((np.array(r_r) - np.mean(r_r, axis=0), tl_arr))
                f_c86.append((np.array(r_86) - np.mean(r_86, axis=0), tl_arr))
                f_raw50.append((np.array(r_rw) - np.mean(r_rw, axis=0), tl_arr))

            key_lbl = f"{cname}_{tname}"
            latin_clock[key_lbl] = {
                "L18": eval_clock_on_folios(f_l18),
                "T50": eval_clock_on_folios(f_t50),
                "R18": eval_clock_on_folios(f_r18),
                "C86": eval_clock_on_folios(f_c86),
                "RawTop50": eval_clock_on_folios(f_raw50),
            }
            c86 = latin_clock[key_lbl]["C86"]
            rw = latin_clock[key_lbl]["RawTop50"]
            print(
                f"  [Latin Clock {key_lbl:23s} n={c86['n_lag2_pairs']:3d}] "
                f"C86 rho={c86['partial_rho_tokens']:+.3f} (p={c86['partial_p_tokens']:.3f}) | "
                f"Raw50 rho={rw['partial_rho_tokens']:+.3f} (p={rw['partial_p_tokens']:.3f})"
            )

    out = {
        "experiment": "Exp1043",
        "title": "Balneo Line-by-Line Decay vs Paragraph Boundary & Authentic Latin Variable-Length Word-Count Clock Control",
        "balneo_line_level_decay": bal_line_res,
        "latin_variable_length_clock_controls": latin_clock,
    }
    out_path = ROOT / "results/exp1043_balneo_line_decay_boundary_and_latin_word_clock_control.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1043()
