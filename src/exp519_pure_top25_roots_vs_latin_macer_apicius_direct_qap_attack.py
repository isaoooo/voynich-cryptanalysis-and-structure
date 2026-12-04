#!/usr/bin/env python3
"""
Exp519: Direct Blind QAP + Position-Anchored Alignment of MS 408's Top-25
Wrapper-Stripped Pure Roots vs Authentic Latin Macer Floridus (1-Line Verse),
Latin Apicius (1-Line Recipes) & Vitruvius (Negative Control)!

Exp518 showed MS 408's pure 68-root inline grammar sits directly between Latin
Macer (#1, dist=1.175) and Latin Apicius (#2, dist=1.376).
Here we test whether individual MS 408 Top-25 pure roots map onto individual
Latin Top-25 stems better than chance using:
  - Double-centered, zero-diagonal 25x25 transition PMI matrices (defeating Exp482's
    frequency-margin mirage) + 1-line mean position vectors.
  - Strict Odd-fit -> Blind Even-holdout evaluation (500x permutation null).
  - Positive Control: Blind Encrypted Macer (Odd vs Even Macer with shuffled IDs)
    to verify the exact solver recovers true 1:1 root correspondences.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp519_pure_top25_roots_vs_latin_macer_apicius_direct_qap_attack.json"


def _stem_lat(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    return w[:4] if len(w) >= 4 else w


def _build_top25_matrices(lines_toks: list[list[str]], top25: list[str]):
    tset = set(top25)
    idx = {w: i for i, w in enumerate(top25)}
    k = len(top25)

    def _from_subset(sub_lines):
        pos_l = [[] for _ in range(k)]
        pairs = Counter()
        ca, cb = Counter(), Counter()
        tot = 0
        for ln in sub_lines:
            n = len(ln)
            if n < 3:
                continue
            seq = []
            for j, w in enumerate(ln):
                if w in tset:
                    ii = idx[w]
                    seq.append(ii)
                    pos_l[ii].append(j / (n - 1))
            for m in range(len(seq) - 1):
                a, b = seq[m], seq[m + 1]
                pairs[(a, b)] += 1
                ca[a] += 1
                cb[b] += 1
                tot += 1
        pmi = np.zeros((k, k), dtype=float)
        tot = max(tot, 1)
        for i in range(k):
            for j in range(k):
                pab = (pairs[(i, j)] + 0.5) / (tot + 0.5 * k * k)
                pa = (ca[i] + 0.5) / (tot + 0.5 * k)
                pb = (cb[j] + 0.5) / (tot + 0.5 * k)
                pmi[i, j] = math.log2(pab / (pa * pb))
        # Double-center and zero-diagonal to prevent frequency/self-loop mirages (Exp482)
        np.fill_diagonal(pmi, 0.0)
        pmi -= pmi.mean(axis=1, keepdims=True)
        pmi -= pmi.mean(axis=0, keepdims=True)
        np.fill_diagonal(pmi, 0.0)
        std = float(np.std(pmi)) + 1e-9
        pmi /= std
        pvec = np.array([float(np.mean(pl)) if pl else 0.5 for pl in pos_l], dtype=float)
        pvec = (pvec - pvec.mean()) / (pvec.std() + 1e-9)
        return pmi, pvec

    odd_l = [ln for i, ln in enumerate(lines_toks) if i % 2 == 1]
    even_l = [ln for i, ln in enumerate(lines_toks) if i % 2 == 0]
    return _from_subset(odd_l), _from_subset(even_l)


def _qap_align_2opt(A: np.ndarray, B: np.ndarray, pa: np.ndarray, pb: np.ndarray, seed: int, n_restarts: int = 20, pos_weight: float = 4.0) -> np.ndarray:
    k = A.shape[0]
    rng = np.random.default_rng(seed)

    def _score(perm):
        Bp = B[np.ix_(perm, perm)]
        return float(np.sum(A * Bp)) + pos_weight * float(np.dot(pa, pb[perm]))

    # Start from position-anchored LAP (if pos_weight > 0) + random restarts
    if pos_weight > 0:
        cost0 = -np.outer(pa, pb)
        _, best_p = linear_sum_assignment(cost0)
        best_p = np.array(best_p, dtype=int)
    else:
        best_p = rng.permutation(k)
    best_s = _score(best_p)

    for r in range(n_restarts):
        p = best_p.copy() if r == 0 else rng.permutation(k)
        s = _score(p)
        improved = True
        while improved:
            improved = False
            for i in range(k):
                for j in range(i + 1, k):
                    p[i], p[j] = p[j], p[i]
                    ns = _score(p)
                    if ns > s + 1e-9:
                        s = ns
                        improved = True
                    else:
                        p[i], p[j] = p[j], p[i]
        if s > best_s:
            best_s = s
            best_p = p.copy()
    return best_p


def _blind_eval(A_odd, pa_odd, A_even, pa_even, B_odd, pb_odd, B_even, pb_even, seed: int, ground_truth: np.ndarray | None = None, pos_weight: float = 4.0) -> dict:
    perm = _qap_align_2opt(A_odd, B_odd, pa_odd, pb_odd, seed=seed, n_restarts=15, pos_weight=pos_weight)
    # Blind Even holdout score: pure double-centered PMI correlation (no pos inflation)
    k = A_even.shape[0]
    mask = ~np.eye(k, dtype=bool)
    a_flat = A_even[mask]
    b_perm_flat = B_even[np.ix_(perm, perm)][mask]
    real_pmi_r = float(np.corrcoef(a_flat, b_perm_flat)[0, 1])
    real_pos_r = float(np.corrcoef(pa_even, pb_even[perm])[0, 1])

    rng = np.random.default_rng(seed + 999)
    null_pmi = []
    for _ in range(500):
        rp = rng.permutation(k)
        bf = B_even[np.ix_(rp, rp)][mask]
        null_pmi.append(float(np.corrcoef(a_flat, bf)[0, 1]))
    mu, sd = float(np.mean(null_pmi)), float(np.std(null_pmi)) + 1e-9
    z_pmi = (real_pmi_r - mu) / sd
    p_pmi = float((1 + sum(1 for x in null_pmi if x >= real_pmi_r)) / (len(null_pmi) + 1))

    res = {
        "blind_even_pmi_r": round(real_pmi_r, 4),
        "blind_even_pmi_z": round(z_pmi, 3),
        "blind_even_pmi_perm_p_500x": round(p_pmi, 4),
        "blind_even_pos_r": round(real_pos_r, 4),
        "perm": perm.tolist(),
    }
    if ground_truth is not None:
        acc = 100.0 * float(np.mean(perm == ground_truth))
        res["exact_top1_recovery_pct"] = round(acc, 2)
    return res


def run_exp519() -> dict:
    # 1. MS 408 Pure 68-root lines -> Top-25 pure roots
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    ms_parsed = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        tb = []
        for t in ln.tokens:
            blks = _split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)
            tb.append(blks)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        ms_parsed.append(tb)

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))
    ms_lines = []
    ms_rfreq = Counter()
    for tb in ms_parsed:
        row = []
        for blks in tb:
            cands = [b for b in blks if b in roots68]
            if cands:
                row.append(cands[-1])
                ms_rfreq[cands[-1]] += 1
            else:
                row.append("__OTHER__")
        ms_lines.append(row)
    ms_top25 = [r for r, _ in ms_rfreq.most_common(25)]
    (ms_o, ms_po), (ms_e, ms_pe) = _build_top25_matrices(ms_lines, ms_top25)

    # 2. Latin Macer, Apicius, Vitruvius (Negative Control)
    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]

    def _lines_from_list(raw_list):
        out_l = []
        for ln in raw_list:
            ws = [_stem_lat(w) for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", str(ln))) if len(_stem_lat(w)) >= 2]
            if len(ws) >= 3:
                out_l.append(ws)
        return out_l

    macer_lines = _lines_from_list(lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"])
    macer_top25 = [w for w, _ in Counter(w for ln in macer_lines for w in ln).most_common(25)]
    (mac_o, mac_po), (mac_e, mac_pe) = _build_top25_matrices(macer_lines, macer_top25)

    apic_lines = _lines_from_list(lat_data["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"])
    apic_top25 = [w for w, _ in Counter(w for ln in apic_lines for w in ln).most_common(25)]
    (api_o, api_po), (api_e, api_pe) = _build_top25_matrices(apic_lines, apic_top25)

    vit_words = [_stem_lat(w) for w in lat_data["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"] if len(_stem_lat(w)) >= 2]
    vit_lines = [vit_words[i:i + 9] for i in range(0, len(vit_words), 9) if len(vit_words[i:i + 9]) >= 3]
    vit_top25 = [w for w, _ in Counter(w for ln in vit_lines for w in ln).most_common(25)]
    (vit_o, vit_po), (vit_e, vit_pe) = _build_top25_matrices(vit_lines, vit_top25)

    # Positive Control: Strictly Disjoint-Quarters Encrypted Macer (Zero same-line overlap!)
    mac_first_half = macer_lines[: len(macer_lines) // 2]
    mac_second_half = macer_lines[len(macer_lines) // 2 :]
    (mac1_o, mac1_po), (mac1_e, mac1_pe) = _build_top25_matrices(mac_first_half, macer_top25)
    (mac2_o, mac2_po), (mac2_e, mac2_pe) = _build_top25_matrices(mac_second_half, macer_top25)
    rng_key = np.random.default_rng(519)
    secret_key = rng_key.permutation(25)
    enc_mac1_o = mac1_o[np.ix_(secret_key, secret_key)]
    enc_mac1_po = mac1_po[secret_key]
    enc_mac1_e = mac1_e[np.ix_(secret_key, secret_key)]
    enc_mac1_pe = mac1_pe[secret_key]

    pos_ctrl = _blind_eval(enc_mac1_o, enc_mac1_po, enc_mac1_e, enc_mac1_pe, mac2_o, mac2_po, mac2_e, mac2_pe, seed=5190, ground_truth=secret_key, pos_weight=4.0)
    pos_ctrl_nopos = _blind_eval(enc_mac1_o, enc_mac1_po, enc_mac1_e, enc_mac1_pe, mac2_o, mac2_po, mac2_e, mac2_pe, seed=5195, ground_truth=secret_key, pos_weight=0.0)
    att_macer = _blind_eval(ms_o, ms_po, ms_e, ms_pe, mac_o, mac_po, mac_e, mac_pe, seed=5191, pos_weight=4.0)
    att_macer_nopos = _blind_eval(ms_o, ms_po, ms_e, ms_pe, mac_o, mac_po, mac_e, mac_pe, seed=5196, pos_weight=0.0)
    att_apicius = _blind_eval(ms_o, ms_po, ms_e, ms_pe, api_o, api_po, api_e, api_pe, seed=5192, pos_weight=4.0)
    att_apicius_nopos = _blind_eval(ms_o, ms_po, ms_e, ms_pe, api_o, api_po, api_e, api_pe, seed=5197, pos_weight=0.0)
    neg_vitruv = _blind_eval(ms_o, ms_po, ms_e, ms_pe, vit_o, vit_po, vit_e, vit_pe, seed=5193, pos_weight=4.0)

    # Strip raw perm arrays from JSON output to keep it compact
    for d in (pos_ctrl, pos_ctrl_nopos, att_macer, att_macer_nopos, att_apicius, att_apicius_nopos, neg_vitruv):
        d.pop("perm", None)

    out = {
        "experiment": "Exp519",
        "ms408_top25_pure_roots": ms_top25,
        "PosCtrl_Disjoint_EncMacer_PosAnchored": pos_ctrl,
        "PosCtrl_Disjoint_EncMacer_ZeroPos": pos_ctrl_nopos,
        "AttackA_MS408_vs_Macer_PosAnchored": att_macer,
        "AttackA_MS408_vs_Macer_ZeroPos": att_macer_nopos,
        "AttackB_MS408_vs_Apicius_PosAnchored": att_apicius,
        "AttackB_MS408_vs_Apicius_ZeroPos": att_apicius_nopos,
        "NegCtrl_MS408_vs_Vitruvius_PosAnchored": neg_vitruv,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp519 (Pure Top-25 Roots vs Latin Macer/Apicius Direct Blind QAP) saved to {OUT_JSON}")
    print(f"  PosCtrl Disjoint (PosW=4): Top1={pos_ctrl['exact_top1_recovery_pct']}% | PMI r={pos_ctrl['blind_even_pmi_r']:+.4f} (z={pos_ctrl['blind_even_pmi_z']:+.2f}, p={pos_ctrl['blind_even_pmi_perm_p_500x']})")
    print(f"  PosCtrl Disjoint (PosW=0): Top1={pos_ctrl_nopos['exact_top1_recovery_pct']}% | PMI r={pos_ctrl_nopos['blind_even_pmi_r']:+.4f} (z={pos_ctrl_nopos['blind_even_pmi_z']:+.2f}, p={pos_ctrl_nopos['blind_even_pmi_perm_p_500x']})")
    print(f"  AttackA Macer    (PosW=4): PMI r={att_macer['blind_even_pmi_r']:+.4f} (z={att_macer['blind_even_pmi_z']:+.2f}, p={att_macer['blind_even_pmi_perm_p_500x']}) | (PosW=0): z={att_macer_nopos['blind_even_pmi_z']:+.2f} (p={att_macer_nopos['blind_even_pmi_perm_p_500x']})")
    print(f"  AttackB Apicius  (PosW=4): PMI r={att_apicius['blind_even_pmi_r']:+.4f} (z={att_apicius['blind_even_pmi_z']:+.2f}, p={att_apicius['blind_even_pmi_perm_p_500x']}) | (PosW=0): z={att_apicius_nopos['blind_even_pmi_z']:+.2f} (p={att_apicius_nopos['blind_even_pmi_perm_p_500x']})")
    print(f"  NegCtrl Vitruvius(PosW=4): PMI r={neg_vitruv['blind_even_pmi_r']:+.4f} (z={neg_vitruv['blind_even_pmi_z']:+.2f}, p={neg_vitruv['blind_even_pmi_perm_p_500x']})")
    return out


if __name__ == "__main__":
    run_exp519()
