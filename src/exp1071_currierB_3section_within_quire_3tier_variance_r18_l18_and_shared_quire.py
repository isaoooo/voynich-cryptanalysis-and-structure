#!/usr/bin/env python3
"""
Exp1071 (Layer-4 Pivot — Currier B 3-Section Within-Quire 3-Tier Variance Decomposition
[Right-18 ZodiacSummer & Left-18 IndepAR1] & Shared Multi-Scribe Quire Polarity Test):
In Exp1069, Herbal-B Hand-2's Summer/Winter split was 63.9% Between-Quire vs 2.4%
Bifolium-in-Quire (NULL). Meanwhile Stars (Quire 20) and Balneo (Quire 13) are each
single quires.

Here we establish an exact apples-to-apples comparison across ALL 3 major Currier B sections:
  Part A (Within-Quire 3-Tier Variance Decomposition: Bifolium-in-Quire | Leaf-in-Bif | R/V-in-Leaf):
    Removes quire means first (100% within-quire variance) so single-quire Stars Q20 (n=24)
    and Balneo Q13 (n=20) compare directly against Herbal-B All (n=32) and Herbal-B Hand-2 (n=20),
    evaluated on BOTH:
      1) Frozen Right-18 ZodiacSummer axis (`u_zod`), AND
      2) Frozen Left-18 Independent AR(1) axis (`u_l18`, Exp1058)!
  Part B (Shared Multi-Scribe Quire Polarity Test — Quire F & All Multi-Scribe Currier B Quires):
    Tests whether different scribes sharing the SAME physical quire (notably Herbal-B Quire F:
    Hand 5 [f41, f48] + Hand 2 [f43, f46]) share the same ZodiacSummer polarity, comparing
    within-quire different-scribe absolute differences vs cross-quire same-scribe differences
    (testing 'Quire/Vorlage unit' vs 'Scribe session').
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import (
    leaf_num,
    nested_variance_decomp,
)


def within_quire_3tier(folios: list[str], scores: dict[str, float], fmeta: dict, n_perm: int = 2000, seed: int = 1071) -> dict:
    """Compute both full 4-tier and normalized within-quire 3-tier shares (Bif-in-Q + Leaf-in-Bif + R/V = 100%)."""
    vd = nested_variance_decomp(folios, scores, fmeta, n_perm=n_perm, seed=seed)
    wq_tot = max(1e-12, vd["pct_within_quire_between_bifolium"] + vd["pct_within_bifolium_between_leaf"] + vd["pct_within_leaf_rv"])
    vd["wq_norm_pct_bifolium"] = round(100.0 * vd["pct_within_quire_between_bifolium"] / wq_tot, 2)
    vd["wq_norm_pct_leaf_in_bif"] = round(100.0 * vd["pct_within_bifolium_between_leaf"] / wq_tot, 2)
    vd["wq_norm_pct_rv_in_leaf"] = round(100.0 * vd["pct_within_leaf_rv"] / wq_tot, 2)
    return vd


def run_exp1071() -> dict:
    print("=== Exp1071 (Layer-4 Pivot): Currier-B 3-Section Within-Quire 3-Tier Variance (R18 & L18) & Shared-Quire Test ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    def vec_l18(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            pr, _, _ = strip_with_rings(w, r1_s, r3_s)
            v[p_idx[pr] if pr in p_idx else p_idx[""]] += 1.0 / n
        return v

    def vec_r18(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            _, _, sf = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[sf] if sf in s_idx else s_idx[""]] += 1.0 / n
        return v

    # Freeze Right-18 ZodiacSummer axis
    zodiac_months = [
        ("Pisces", ["f70v2"], -4.0), ("Aries", ["f70v1", "f71r"], +8.0), ("Taurus", ["f71v"], +18.0),
        ("Gemini", ["f72r1"], +23.0), ("Cancer", ["f72r2"], +21.5), ("Leo", ["f72r3"], +14.0),
        ("Virgo", ["f72v3"], +3.0), ("Libra", ["f72v2"], -8.5), ("Scorpio", ["f72v1"], -18.5),
        ("Sagittarius", ["f73r"], -23.0), ("Capricorn", ["f73v"], -21.0),
    ]
    z_vecs, z_decls = [], []
    for _, fols, decl in zodiac_months:
        ws_m = [t.word for r in lines if r.folio in fols and r.locus_class == "L" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws_m:
            z_vecs.append(vec_r18(ws_m))
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    z_decl = np.array(z_decls)
    u_zod = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod /= max(1e-12, float(np.linalg.norm(u_zod)))

    # Collect per-folio words & Stars paragraphs to freeze Left-18 IndepAR1 axis
    fol_ws = defaultdict(list)
    fol_sec = {}
    fol_lang = {}
    stars_fol_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        fol_ws[r.folio].extend(ws)
        fol_sec[r.folio] = r.section
        fol_lang[r.folio] = r.language
        if r.section == "S":
            if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
                if cur is not None and len(cur["ws"]) >= 8:
                    stars_fol_paras[cur["folio"]].append(cur["ws"])
                cur = {"folio": r.folio, "ws": []}
            cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        stars_fol_paras[cur["folio"]].append(cur["ws"])

    stars_leaves = defaultdict(list)
    for f in sorted(stars_fol_paras.keys()):
        m = re.match(r"^f(\d+)[rv]", f)
        if m and int(m.group(1)) >= 103:
            stars_leaves[int(m.group(1))].extend(stars_fol_paras[f])
    l18_dms = []
    for lf in sorted(stars_leaves.keys()):
        if len(stars_leaves[lf]) >= 12:
            M = np.array([vec_l18(p) for p in stars_leaves[lf]])
            l18_dms.append(M - M.mean(0, keepdims=True))
    C1_l18 = sum(0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) for M in l18_dms)
    _, ev_l = np.linalg.eigh(C1_l18)
    u_l18 = ev_l[:, -1] if ev_l[p_idx[""], -1] >= 0 else -ev_l[:, -1]

    # Global centering across all Currier B prose folios for clean scores
    curB_fols = sorted([f for f in fol_ws if fol_lang.get(f) == "B" and len(fol_ws[f]) >= 20], key=lambda f: (leaf_num(f), f))
    mu_r18 = np.mean([vec_r18(fol_ws[f]) for f in curB_fols], axis=0)
    mu_l18 = np.mean([vec_l18(fol_ws[f]) for f in curB_fols], axis=0)

    r18_sc = {f: float(np.dot(vec_r18(fol_ws[f]) - mu_r18, u_zod)) for f in curB_fols}
    l18_sc = {f: float(np.dot(vec_l18(fol_ws[f]) - mu_l18, u_l18)) for f in curB_fols}

    groups = {
        "Stars_Q20": [f for f in curB_fols if fol_sec[f] == "S" and fmeta[f].get("Q") == "T"],
        "Balneo_Q13": [f for f in curB_fols if fol_sec[f] == "B" and fmeta[f].get("Q") == "M"],
        "HerbalB_All": [f for f in curB_fols if fol_sec[f] == "H"],
        "HerbalB_Hand2": [f for f in curB_fols if fol_sec[f] == "H" and fmeta[f].get("H") == "2"],
    }
    # Check Q codes if Stars Q20 or Balneo Q13 are empty (fallback to section)
    if len(groups["Stars_Q20"]) < 10:
        groups["Stars_Q20"] = [f for f in curB_fols if fol_sec[f] == "S" and leaf_num(f) >= 103]
    if len(groups["Balneo_Q13"]) < 10:
        groups["Balneo_Q13"] = [f for f in curB_fols if fol_sec[f] == "B"]

    part_a = {"Right18_ZodiacSummer": {}, "Left18_IndepAR1": {}}
    for ax_name, sc_map in [("Right18_ZodiacSummer", r18_sc), ("Left18_IndepAR1", l18_sc)]:
        print(f"  [Part A: {ax_name}]")
        for gname, flist in groups.items():
            res = within_quire_3tier(flist, sc_map, fmeta, n_perm=2000, seed=1071)
            part_a[ax_name][gname] = res
            print(
                f"    {gname:14s} (n={len(flist):2d}, Q={res['n_quires']}, B={res['n_bifolia']:2d}): "
                f"FullQ={res['pct_between_quire']:4.1f}% | WQ-Norm: Bif={res['wq_norm_pct_bifolium']:5.1f}% (p={res['within_quire_bifolium_perm_p']:.3e}) | "
                f"Leaf={res['wq_norm_pct_leaf_in_bif']:5.1f}% | R/V={res['wq_norm_pct_rv_in_leaf']:4.1f}% | "
                f"Conj_qdm_r={res['conjoint_quire_demeaned_r']:+.3f}, R/V_r={res['same_leaf_rv_r']:+.3f}"
            )

    # Part B: Multi-Scribe Shared Quire Polarity Audit across ALL Currier B quires
    by_q = defaultdict(list)
    for f in curB_fols:
        by_q[fmeta[f].get("Q", "?")].append(f)

    shared_quires = {}
    for q, flist in sorted(by_q.items()):
        hands = defaultdict(list)
        for f in flist:
            hands[fmeta[f].get("H", "?")].append(f)
        if len(hands) >= 2:
            h_summ = {}
            for h, hfs in sorted(hands.items()):
                vals = [r18_sc[f] for f in hfs]
                h_summ[f"Hand_{h}"] = {
                    "n_folios": len(hfs),
                    "folios": hfs,
                    "r18_zodiac_mean": round(float(np.mean(vals)), 4),
                    "r18_zodiac_sd": round(float(np.std(vals)), 4),
                    "polarity": "Summer(+)" if float(np.mean(vals)) >= 0 else "Winter(-)",
                }
            pols = {v["polarity"] for v in h_summ.values()}
            shared_quires[f"Quire_{q}"] = {
                "n_folios": len(flist),
                "sections": sorted({fol_sec[f] for f in flist}),
                "same_polarity_across_hands": len(pols) == 1,
                "by_hand": h_summ,
            }
            print(f"  [Part B Shared Quire {q}] same_pol={len(pols)==1} | " + ", ".join(f"{hk}:{hv['r18_zodiac_mean']:+.4f}({hv['polarity']})" for hk, hv in h_summ.items()))

    # Direct comparison in Herbal-B: Within-Quire Different-Scribe |diff| vs Cross-Quire Same-Scribe |diff|
    hb_fols = groups["HerbalB_All"]
    wq_diff_h, xq_same_h, wq_same_h, xq_diff_h = [], [], [], []
    for i in range(len(hb_fols)):
        for j in range(i + 1, len(hb_fols)):
            fi, fj = hb_fols[i], hb_fols[j]
            diff = abs(r18_sc[fi] - r18_sc[fj])
            sq = fmeta[fi].get("Q") == fmeta[fj].get("Q")
            sh = fmeta[fi].get("H") == fmeta[fj].get("H")
            if sq and not sh:
                wq_diff_h.append(diff)
            elif (not sq) and sh:
                xq_same_h.append(diff)
            elif sq and sh:
                wq_same_h.append(diff)
            else:
                xq_diff_h.append(diff)

    mw_p = float(mannwhitneyu(wq_diff_h, xq_same_h, alternative="less").pvalue) if (wq_diff_h and xq_same_h) else 1.0

    # Quire-label permutation tests (eliminating pair-level pseudo-replication):
    # 1) Folio-level quire-label permutation (5,000x): permute Quire labels across 32 Herbal-B folios
    # 2) Leaf-block quire-label permutation (5,000x): permute Quire labels across physical leaves (keeping R/V together)
    obs_diff_stat = float(np.mean(wq_diff_h) - np.mean(xq_same_h))
    hb_scores = np.array([r18_sc[f] for f in hb_fols], dtype=float)
    hb_hands = [fmeta[f].get("H", "?") for f in hb_fols]
    hb_quires = [fmeta[f].get("Q", "?") for f in hb_fols]
    n_hb = len(hb_fols)
    # Precompute pair indices and |diff|
    pair_i, pair_j, pair_diff, pair_same_h = [], [], [], []
    for i in range(n_hb):
        for j in range(i + 1, n_hb):
            pair_i.append(i)
            pair_j.append(j)
            pair_diff.append(abs(hb_scores[i] - hb_scores[j]))
            pair_same_h.append(hb_hands[i] == hb_hands[j])
    pair_i = np.array(pair_i)
    pair_j = np.array(pair_j)
    pair_diff = np.array(pair_diff)
    pair_same_h = np.array(pair_same_h)

    rng_q = np.random.default_rng(10712)
    n_qperm = 5000
    # Folio-level quire-label permutation
    q_arr = np.array(hb_quires)
    valid_f, le_f = 0, 0
    for _ in range(n_qperm):
        qp = rng_q.permutation(q_arr)
        same_q = qp[pair_i] == qp[pair_j]
        m_wq_dh = same_q & (~pair_same_h)
        m_xq_sh = (~same_q) & pair_same_h
        if m_wq_dh.any() and m_xq_sh.any():
            valid_f += 1
            if (pair_diff[m_wq_dh].mean() - pair_diff[m_xq_sh].mean()) <= obs_diff_stat:
                le_f += 1
    quire_perm_folio_p = (le_f + 1) / (valid_f + 1)

    # Leaf-block quire-label permutation (keeps R/V of same leaf in same quire)
    leaf_to_idx = defaultdict(list)
    for idx, f in enumerate(hb_fols):
        leaf_to_idx[leaf_num(f)].append(idx)
    leaf_keys = sorted(leaf_to_idx.keys())
    leaf_q = np.array([hb_quires[leaf_to_idx[lk][0]] for lk in leaf_keys])
    valid_l, le_l = 0, 0
    for _ in range(n_qperm):
        lqp = rng_q.permutation(leaf_q)
        qp = np.empty(n_hb, dtype=object)
        for lk, qv in zip(leaf_keys, lqp):
            for idx in leaf_to_idx[lk]:
                qp[idx] = qv
        same_q = qp[pair_i] == qp[pair_j]
        m_wq_dh = same_q & (~pair_same_h)
        m_xq_sh = (~same_q) & pair_same_h
        if m_wq_dh.any() and m_xq_sh.any():
            valid_l += 1
            if (pair_diff[m_wq_dh].mean() - pair_diff[m_xq_sh].mean()) <= obs_diff_stat:
                le_l += 1
    quire_perm_leaf_p = (le_l + 1) / (valid_l + 1)

    # Breakdown of Herbal-B by quire and hand
    hb_q_hand_counts = {}
    for f in hb_fols:
        key = f"Q{fmeta[f].get('Q','?')}_H{fmeta[f].get('H','?')}"
        hb_q_hand_counts[key] = hb_q_hand_counts.get(key, 0) + 1

    hb_pair_contrast = {
        "within_quire_diff_scribe": {"n_pairs": len(wq_diff_h), "mean_abs_diff": round(float(np.mean(wq_diff_h)), 4) if wq_diff_h else None},
        "cross_quire_same_scribe": {"n_pairs": len(xq_same_h), "mean_abs_diff": round(float(np.mean(xq_same_h)), 4) if xq_same_h else None},
        "within_quire_same_scribe": {"n_pairs": len(wq_same_h), "mean_abs_diff": round(float(np.mean(wq_same_h)), 4) if wq_same_h else None},
        "cross_quire_diff_scribe": {"n_pairs": len(xq_diff_h), "mean_abs_diff": round(float(np.mean(xq_diff_h)), 4) if xq_diff_h else None},
        "obs_diff_withinQ_diffScribe_minus_crossQ_sameScribe": round(obs_diff_stat, 4),
        "mw_p_within_quire_diff_scribe_lt_cross_quire_same_scribe": float(f"{mw_p:.4e}"),
        "quire_label_perm_folio_5000x_p": float(f"{quire_perm_folio_p:.4e}"),
        "quire_label_perm_leaf_block_5000x_p": float(f"{quire_perm_leaf_p:.4e}"),
        "n_herbalB_leaves": len(leaf_keys),
        "herbalB_quire_hand_counts": dict(sorted(hb_q_hand_counts.items())),
    }
    print(
        f"  [Part B Herbal-B Pair Contrast] WithinQ-DiffScribe={hb_pair_contrast['within_quire_diff_scribe']['mean_abs_diff']} (n={len(wq_diff_h)}) "
        f"vs CrossQ-SameScribe={hb_pair_contrast['cross_quire_same_scribe']['mean_abs_diff']} (n={len(xq_same_h)}) | "
        f"MW p={mw_p:.4e} | QuirePerm(folio 5000x) p={quire_perm_folio_p:.4e} | QuirePerm(leaf 5000x) p={quire_perm_leaf_p:.4e}"
    )

    out = {
        "experiment": "Exp1071",
        "title": "Currier-B 3-Section Within-Quire 3-Tier Variance (Right-18 & Left-18) & Multi-Scribe Shared-Quire Test",
        "part_a_within_quire_3tier": part_a,
        "part_b_shared_multi_scribe_quires": {
            "shared_quires": shared_quires,
            "herbalB_quire_vs_scribe_pair_contrast": hb_pair_contrast,
        },
    }
    out_path = ROOT / "results/exp1071_currierB_3section_within_quire_3tier_variance_r18_l18_and_shared_quire.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1071()
