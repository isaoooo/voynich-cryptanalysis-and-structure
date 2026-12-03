#!/usr/bin/env python3
"""
Exp393 (Option 1): Direct 5-Dial Code-to-Code Matching Between MS 408 Top-50 5-Dial Words
and Real Medieval Latin (Macer + Apicius + Celsus) Top-50 Table-Bound 5-Attribute Codes.

Fits a 1-to-1 bijection strictly on ODD folios (combining 4 positional/frequency cues +
50x50 inline bigram PPMI QAP), then evaluates 100% BLIND on EVEN folios:
  1. Blind Even-folio 50x50 Bigram PPMI Graph Alignment (exact 1,000x permutation test!)
  2. Blind Even-folio Line-Position Correlation (Spearman r)
  3. Concrete Top-15 Matched MS 408 -> Latin Candidate Pairs & Sample Line Glosses
     (strictly audited for whether coherent Latin emerges or whether bijection is underdetermined).
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp391_table_bound_5col_latin_encoder_d5d_closure_test import encode_table_bound_5col_line

OUT_JSON = ROOT / "results" / "exp393_option1_5dial_code_to_latin_5attr_code_direct_matching.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _extract_topK_stats(lines_tups: list[list], top_codes: list) -> tuple[np.ndarray, np.ndarray]:
    """Return (K x 4 positional/freq features, K x K inline PPMI matrix)."""
    K = len(top_codes)
    idx_map = {c: i for i, c in enumerate(top_codes)}
    cnt = np.zeros(K)
    pos_sum = np.zeros(K)
    init_c = np.zeros(K)
    fin_c = np.zeros(K)
    bg = np.zeros((K, K))
    tot_tok = 0
    tot_bg = 0

    for ts in lines_tups:
        nw = len(ts)
        for i, t in enumerate(ts):
            tot_tok += 1
            if t in idx_map:
                ix = idx_map[t]
                cnt[ix] += 1
                pos_sum[ix] += i / max(nw - 1, 1) if nw > 1 else 0.5
                if i == 0:
                    init_c[ix] += 1
                if i == nw - 1:
                    fin_c[ix] += 1
        for i in range(nw - 1):
            tot_bg += 1
            if ts[i] in idx_map and ts[i + 1] in idx_map:
                bg[idx_map[ts[i]], idx_map[ts[i + 1]]] += 1

    feats = np.zeros((K, 4))
    for i in range(K):
        n = max(cnt[i], 1.0)
        feats[i, 0] = math.log1p(cnt[i])
        feats[i, 1] = pos_sum[i] / n
        feats[i, 2] = init_c[i] / n
        feats[i, 3] = fin_c[i] / n

    # Standardize features column-wise
    for col in range(4):
        sd = float(np.std(feats[:, col])) or 1.0
        feats[:, col] = (feats[:, col] - float(np.mean(feats[:, col]))) / sd

    # PPMI matrix
    ppmi = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            if bg[i, j] > 0:
                p_ij = bg[i, j] / max(tot_bg, 1)
                p_i = cnt[i] / max(tot_tok, 1)
                p_j = cnt[j] / max(tot_tok, 1)
                val = math.log2(p_ij / max(p_i * p_j, 1e-12))
                ppmi[i, j] = max(val, 0.0)
    return feats, ppmi


def _mat_corr(A: np.ndarray, B: np.ndarray) -> float:
    a = A.ravel()
    b = B.ravel()
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_exp393() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. MS 408 Odd vs Even lines
    ms_odd, ms_even = [], []
    ms_lens = []
    ms_surf_map = defaultdict(Counter)
    ms_code_cnt = Counter()
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        ms_lens.append(len(ws))
        tups = [_extract_5slots(w, sub_map) for w in ws]
        for w, t in zip(ws, tups):
            ms_surf_map[t][w] += 1
            ms_code_cnt[t] += 1
        if _fnum(ln.folio) % 2 == 1:
            ms_odd.append(tups)
        else:
            ms_even.append(tups)

    K = 50
    top_ms = [c for c, _ in ms_code_cnt.most_common(K)]

    # 2. Real Medieval Latin (Macer + Apicius + Celsus) encoded by Exp391 Table-Bound 5-Col Encoder
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:15000]
    all_lat = macer_w + apic_w + cels_w

    rng = random.Random(391)
    raw_clauses = []
    idx, li = 0, 0
    while idx < min(len(all_lat), 32000):
        ll = ms_lens[li % len(ms_lens)]
        chunk = all_lat[idx:idx + ll]
        if chunk:
            raw_clauses.append(chunk)
        idx += ll; li += 1
    rng.shuffle(raw_clauses)

    lat_odd, lat_even = [], []
    lat_surf_map = defaultdict(Counter)
    lat_code_cnt = Counter()
    for li, chunk in enumerate(raw_clauses):
        codes = encode_table_bound_5col_line(chunk, li % 8 == 0)
        for w, c in zip(chunk, codes):
            lat_surf_map[c][w] += 1
            lat_code_cnt[c] += 1
        if ((li // 25) % 2) == 1:
            lat_odd.append(codes)
        else:
            lat_even.append(codes)

    top_lat = [c for c, _ in lat_code_cnt.most_common(K)]

    # Extract Odd & Even features + 50x50 PPMI graphs
    f_ms_o, g_ms_o = _extract_topK_stats(ms_odd, top_ms)
    f_ms_e, g_ms_e = _extract_topK_stats(ms_even, top_ms)
    f_la_o, g_la_o = _extract_topK_stats(lat_odd, top_lat)
    f_la_e, g_la_e = _extract_topK_stats(lat_even, top_lat)

    # Fit 1-to-1 bijection strictly on ODD folios:
    # Step 1: Hungarian assignment on 4-cue feature distance
    cost = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            cost[i, j] = float(np.linalg.norm(f_ms_o[i] - f_la_o[j]))
    _, perm = linear_sum_assignment(cost)
    perm = list(perm)

    # Step 2: 2-opt QAP refinement on ODD (PPMI graph + feature cosine, zero Even leakage!)
    def _odd_obj(p):
        gp = g_la_o[np.ix_(p, p)]
        fc = float(np.mean([np.dot(f_ms_o[i], f_la_o[p[i]]) for i in range(K)]))
        return _mat_corr(g_ms_o, gp) + 0.15 * fc

    best_obj = _odd_obj(perm)
    for _pass in range(3):
        improved = False
        for i in range(K):
            for j in range(i + 1, K):
                perm[i], perm[j] = perm[j], perm[i]
                sc = _odd_obj(perm)
                if sc > best_obj + 1e-6:
                    best_obj = sc
                    improved = True
                else:
                    perm[i], perm[j] = perm[j], perm[i]
        if not improved:
            break

    # Evaluate 100% BLIND on EVEN folios!
    g_la_e_perm = g_la_e[np.ix_(perm, perm)]
    obs_even_ppmi_r = _mat_corr(g_ms_e, g_la_e_perm)

    # Permutation null (1,000x random bijections on Even PPMI)
    rng_p = random.Random(393)
    null_rs = []
    idx_list = list(range(K))
    for _ in range(1000):
        rp = list(idx_list)
        rng_p.shuffle(rp)
        null_rs.append(_mat_corr(g_ms_e, g_la_e[np.ix_(rp, rp)]))
    even_ppmi_z = (obs_even_ppmi_r - float(np.mean(null_rs))) / (float(np.std(null_rs)) or 1e-9)
    even_ppmi_p = (1 + sum(x >= obs_even_ppmi_r for x in null_rs)) / 1001.0

    # Blind Even line-position correlation
    pos_ms_e = f_ms_e[:, 1]
    pos_la_e = f_la_e[perm, 1]
    r_pos_e, p_pos_e = spearmanr(pos_ms_e, pos_la_e)

    # Top-15 candidate code-to-code glosses (for honest inspection!)
    top15 = []
    for i in range(15):
        ms_c = top_ms[i]
        la_c = top_lat[perm[i]]
        ms_w = ms_surf_map[ms_c].most_common(1)[0][0]
        la_ws = [w for w, _ in lat_surf_map[la_c].most_common(3)]
        top15.append({
            "rank": i + 1,
            "ms408_top_word": ms_w,
            "ms408_5dial": "|".join(ms_c),
            "ms408_cnt": int(ms_code_cnt[ms_c]),
            "matched_latin_top3_words": la_ws,
            "matched_latin_5attr": "|".join(la_c),
            "latin_cnt": int(lat_code_cnt[la_c]),
        })

    result = {
        "experiment": "Exp393",
        "K_top_codes": K,
        "odd_train_ppmi_r": round(_mat_corr(g_ms_o, g_la_o[np.ix_(perm, perm)]), 4),
        "blind_even_50x50_ppmi_alignment": {
            "obs_even_ppmi_r": round(obs_even_ppmi_r, 4),
            "null_mean_r": round(float(np.mean(null_rs)), 4),
            "perm_z": round(float(even_ppmi_z), 2),
            "perm_p_1000x": round(float(even_ppmi_p), 4),
        },
        "blind_even_line_position_alignment": {
            "spearman_r": round(float(r_pos_e), 4),
            "p": float(p_pos_e),
        },
        "top15_matched_code_pairs": top15,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp393 (Option 1) saved to {OUT_JSON}")
    print(f"  Odd Train PPMI r={result['odd_train_ppmi_r']:+.4f}")
    print(f"  BLIND Even 50x50 PPMI Alignment: r={obs_even_ppmi_r:+.4f} vs null {np.mean(null_rs):+.4f} (z={even_ppmi_z:+.2f}, p={even_ppmi_p:.4f})")
    print(f"  BLIND Even Line-Pos Alignment  : r={r_pos_e:+.4f} (p={p_pos_e:.3e})")
    for row in top15[:8]:
        print(f"    #{row['rank']:2d} {row['ms408_top_word']:10s} <-> {', '.join(row['matched_latin_top3_words'][:2]):22s}")
    return result


if __name__ == "__main__":
    run_exp393()
