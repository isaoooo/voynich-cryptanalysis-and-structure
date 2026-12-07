#!/usr/bin/env python3
"""
Exp998 ([Hole L3-1 / L4-1]): Conjoint-Bifolium-Locked 4-Component Model —
Simultaneous Closure on 3-Tier Physical Units (Bifolium vs Facing NULL),
3D Parametric Plane & 8D Horizontal+Vertical Benchmark
=========================================================================
Exp996 proved a codex-wide physical law across MS 408:
  - Same-Leaf R/V mode concordance:     88.5% (p=7.07e-9)
  - Conjoint Bifolium concordance:      88.3% (p=1.93e-13)
  - Facing Spread concordance:          65.1% (p=0.228 NULL!)

Here we upgrade Exp991's LeafMode_4Comp_Model so that discrete modes are
assigned per 4-PAGE CONJOINT BIFOLIUM inside nested 8-leaf quires (pairing
leaf i with leaf 7-i), and evaluate it simultaneously on:
  1. Exp996's 3-Tier Physical Unit Hierarchy (Same-Leaf R/V, Conjoint Bifolium,
     Facing Spread vs Baseline) using the exact same Ward K=2 clustering!
  2. Exp987's 3D Parametric Plane (Top-50%, Atomic%, PR60 -> d_3D)
  3. Exp954's 8D Horizontal+Vertical Plane (d_8D, wrap_ret%) & Joint 11D!

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp954_external_historical_genre_and_synthetic_cipher_8d_showdown import (
    eval_8d_profile,
)
from exp987_lowdim_parametric_plane_showdown_ms408_vs_ciphers_generators_and_languages import (
    eval_stream_3d,
)


def generate_bifolium_4comp(
    paras_ll: list[list[int]],
    real_stems: list[str],
    r1_list: list[str],
    r3_list: list[str],
    n_modes: int = 2,
    mode_strength: float = 0.90,
    seed: int = 998,
):
    """
    64 folio sides = 32 leaves = 4 standard 8-leaf quires (16 conjoint bifolia).
    Inside each quire q (leaves 0..7): bifolium b in {0..3} links leaf b and leaf 7-b.
    All 4 folio sides of a conjoint bifolium share discrete mode m in {0..n_modes-1}!
    """
    rng = np.random.default_rng(seed)
    cnt = Counter(real_stems)
    vocab = [w for w, _ in cnt.most_common()]
    base_p = np.array([cnt[w] for w in vocab], dtype=float)
    base_p /= base_p.sum()

    n_top50 = min(50, len(vocab))
    mode_stem_p = []
    for _ in range(n_modes):
        p = base_p.copy()
        p[:n_top50] *= np.exp(rng.normal(0.0, mode_strength, size=n_top50))
        p /= p.sum()
        mode_stem_p.append(p)

    prefs = [""] + r1_list[:15]
    sufs = [""] + r3_list[:15]
    wrappers = [f"{p}|{s}" for p in prefs[:8] for s in sufs[:6]]
    w_base = np.exp(-0.08 * np.arange(len(wrappers)))
    w_base /= w_base.sum()
    mode_wrap_p = []
    for _ in range(n_modes):
        wp = w_base.copy()
        wp *= np.exp(rng.normal(0.0, mode_strength * 0.9, size=len(wrappers)))
        wp /= wp.sum()
        mode_wrap_p.append(wp)

    stem_slot = {vocab[i]: (i % 5) / 4.0 for i in range(n_top50)}
    local_succ = {vocab[i]: vocab[(i + 1) % n_top50] for i in range(n_top50)}
    prev_char_pref = {ch: rng.choice(len(wrappers), size=4, replace=False) for ch in "abcdefghijklmnopqrstuvwxyz"}

    # 4 quires x 8 leaves = 32 leaves = 64 folio sides
    n_quires = 4
    n_folios = 64
    bif_modes = [[int(rng.integers(0, n_modes)) for _ in range(4)] for _ in range(n_quires)]
    folio_mode_true = []
    folio_names = []
    conjoint_pairs = set()
    for q in range(n_quires):
        for lf in range(8):
            b_idx = min(lf, 7 - lf)
            m = bif_modes[q][b_idx]
            f_num = q * 8 + lf + 1
            folio_names.extend([f"f{f_num:02d}r", f"f{f_num:02d}v"])
            folio_mode_true.extend([m, m])
        for b in range(4):
            l1 = f"f{q * 8 + b + 1:02d}"
            l2 = f"f{q * 8 + (7 - b) + 1:02d}"
            conjoint_pairs.add(tuple(sorted([l1, l2])))

    fol_st = {fn: [] for fn in folio_names}
    fol_wr = {fn: [] for fn in folio_names}
    out_paras_w, out_paras_s = [], []
    all_stems_flat, all_wraps_flat = [], []

    n_paras = len(paras_ll)
    for p_idx, ll in enumerate(paras_ll):
        fol_idx = min(n_folios - 1, int(p_idx * n_folios / max(1, n_paras)))
        fn = folio_names[fol_idx]
        m = folio_mode_true[fol_idx]
        sp, wp = mode_stem_p[m], mode_wrap_p[m]

        para_w, para_s = [], []
        prev_body = []
        for l_idx, nw in enumerate(ll):
            lw, ls = [], []
            prev_end = None
            prev_st = None
            for w_idx in range(nw):
                if l_idx == 0 and rng.random() < 0.25:
                    st = vocab[int(rng.integers(n_top50, min(len(vocab), n_top50 + 500)))]
                elif l_idx >= 2 and prev_body and rng.random() < 0.055:
                    st = prev_body[int(rng.integers(0, len(prev_body)))]
                elif prev_st in local_succ and rng.random() < 0.13:
                    st = local_succ[prev_st]
                else:
                    cand = rng.choice(len(vocab), size=2, p=sp)
                    pos = w_idx / max(1, nw - 1)
                    if cand[0] < n_top50 and cand[1] < n_top50 and rng.random() < 0.35:
                        st = vocab[cand[0] if abs(stem_slot[vocab[cand[0]]] - pos) <= abs(stem_slot[vocab[cand[1]]] - pos) else cand[1]]
                    else:
                        st = vocab[cand[0]]

                if prev_end is not None and prev_end in prev_char_pref and rng.random() < 0.42:
                    w_choice = wrappers[int(rng.choice(prev_char_pref[prev_end]))]
                else:
                    w_choice = wrappers[int(rng.choice(len(wrappers), p=wp))]
                pref, suf = w_choice.split("|")
                word = (pref + st + suf) or st
                lw.append(word)
                ls.append(st)
                fol_st[fn].append(st)
                fol_wr[fn].append(w_choice)
                all_stems_flat.append(st)
                all_wraps_flat.append(w_choice)
                prev_end = word[-1]
                prev_st = st

            para_w.append(lw)
            para_s.append(ls)
            if l_idx >= 1:
                prev_body = ls
        out_paras_w.append(para_w)
        out_paras_s.append(para_s)

    return folio_names, conjoint_pairs, fol_st, fol_wr, out_paras_w, out_paras_s, all_stems_flat, all_wraps_flat


def run_exp998() -> dict:
    print("=== Exp998 ([Hole L3-1/L4-1]): Conjoint-Bifolium-Locked 4-Component Model Joint Closure ===")
    r954 = json.loads((ROOT / "results/exp954_external_historical_genre_and_synthetic_cipher_8d_showdown.json").read_text(encoding="utf-8"))
    r987 = json.loads((ROOT / "results/exp987_lowdim_parametric_plane_showdown_ms408_vs_ciphers_generators_and_languages.json").read_text(encoding="utf-8"))

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    paras_ll, cur_p, real_stems = [], [], []
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        for w in ws:
            _, rem, _ = strip_with_rings(w, r1_s, r3_s)
            real_stems.append(rem if rem else w)
        if r.is_para_start_line and cur_p:
            paras_ll.append(cur_p)
            cur_p = []
        cur_p.append(len(ws))
    if cur_p:
        paras_ll.append(cur_p)

    fols, conj_pairs, fol_st, fol_wr, gen_pw, gen_ps, gen_st, gen_wr = generate_bifolium_4comp(
        paras_ll, real_stems, r1_s, r3_s, n_modes=2, mode_strength=0.90, seed=998
    )

    # 1. 3-Tier Physical Unit Mode Lock Test (exact Exp996 Ward K=2 protocol!)
    tot_s = Counter(w for f in fols for w in fol_st[f])
    tot_w = Counter(w for f in fols for w in fol_wr[f])
    top50_s = [w for w, _ in tot_s.most_common(50)]
    top30_w = [w for w, _ in tot_w.most_common(30)]
    X = np.array([
        [fol_st[f].count(k) / max(1, len(fol_st[f])) for k in top50_s]
        + [fol_wr[f].count(k) / max(1, len(fol_wr[f])) for k in top30_w]
        for f in fols
    ], dtype=float)
    X = (X - X.mean(axis=0, keepdims=True)) / np.maximum(X.std(axis=0, keepdims=True), 1e-9)
    lab = fcluster(linkage(pdist(X, metric="euclidean"), method="ward"), 2, criterion="maxclust")
    fmode = {f: int(c) for f, c in zip(fols, lab)}

    counts = {k: [0, 0] for k in ["same_leaf_rv", "conjoint_bif", "facing_spread", "baseline_diff"]}
    for i in range(len(fols)):
        for j in range(i + 1, len(fols)):
            fa, fb = fols[i], fols[j]
            la, lb = fa[:-1], fb[:-1]
            same_c = 1 if (fmode[fa] == fmode[fb]) else 0
            na, nb = int(la[1:]), int(lb[1:])
            is_conj = tuple(sorted([la, lb])) in conj_pairs
            is_facing = (na + 1 == nb and fa.endswith("v") and fb.endswith("r"))
            if la == lb:
                cat = "same_leaf_rv"
            elif is_conj:
                cat = "conjoint_bif"
            elif is_facing:
                cat = "facing_spread"
            else:
                cat = "baseline_diff"
            counts[cat][0] += same_c
            counts[cat][1] += 1

    bm, bt = counts["baseline_diff"]
    tier3 = {}
    for k in ["same_leaf_rv", "conjoint_bif", "facing_spread", "baseline_diff"]:
        m, t = counts[k]
        pv = 1.0 if k == "baseline_diff" else float(fisher_exact([[m, t - m], [bm, bt - bm]], alternative="greater")[1])
        tier3[k] = {"match": m, "total": t, "pct": round(100.0 * m / max(1, t), 1), "fisher_p": float(f"{pv:.4g}")}

    # 2. 3D Parametric Plane (exact Exp987 stds)
    gen_3d = eval_stream_3d("Bifolium_4Comp_Model", gen_st[:18000], gen_wr[:18000], seed=998)
    ref_models = [dict(x) for x in r987["ranked_models"]]
    ms_3d = ref_models[0]
    keys_3d = ["top50_topic_share_pct", "atomic_topic_share_pct", "svd_pr_60"]
    stds_3d = [max(float(np.std([m[k] for m in ref_models])), 1e-6) for k in keys_3d]
    gen_3d["d_3d"] = round(float(np.sqrt(np.mean([((gen_3d[k] - ms_3d[k]) / s) ** 2 for k, s in zip(keys_3d, stds_3d)]))), 3)

    # 3. 8D Horizontal+Vertical Plane (exact Exp954 tolerances)
    gen_8d = eval_8d_profile("Bifolium_4Comp_Model", gen_ps, seed=998)
    gen_8d_w = eval_8d_profile("Bifolium_4Comp_Words", gen_pw, seed=999)
    gen_8d["M7_wrap_ret_pct"] = gen_8d_w["M7_wrap_ret_pct"]
    ms_8d = r954["ms408_target_8d"]
    tols_8d = r954["tolerances_8d"]
    d8_gen = round(float(np.sqrt(np.mean([((gen_8d[k] - ms_8d[k]) / tols_8d[k]) ** 2 for k in tols_8d]))), 3)
    d11_gen = round(math.sqrt((8.0 * d8_gen * d8_gen + 3.0 * gen_3d["d_3d"] ** 2) / 11.0), 3)

    print(f"  3-Tier Mode Lock: RV={tier3['same_leaf_rv']['pct']}% (p={tier3['same_leaf_rv']['fisher_p']}) | Bif={tier3['conjoint_bif']['pct']}% (p={tier3['conjoint_bif']['fisher_p']}) | Facing={tier3['facing_spread']['pct']}% (p={tier3['facing_spread']['fisher_p']}) | Base={tier3['baseline_diff']['pct']}%")
    print(f"  3D Parametric   : Top50={gen_3d['top50_topic_share_pct']}% Atomic={gen_3d['atomic_topic_share_pct']}% PR60={gen_3d['svd_pr_60']} -> d_3D={gen_3d['d_3d']}")
    print(f"  8D H+V Reset    : d_8D={d8_gen} (wrap_ret={gen_8d['M7_wrap_ret_pct']}%) | Joint d_11D={d11_gen}")

    out = {
        "experiment": "Exp998_Bifolium_Locked_4Comp_Model_12D_Spatial_and_Parametric_Closure",
        "tier3_physical_lock": tier3,
        "parametric_3d": gen_3d,
        "hv_8d": gen_8d,
        "d_8d": d8_gen,
        "d_11d_joint": d11_gen,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp998_bifolium_locked_4comp_model_12d_spatial_and_parametric_closure.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp998()
