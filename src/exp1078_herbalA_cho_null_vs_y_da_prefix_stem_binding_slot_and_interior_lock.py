#!/usr/bin/env python3
"""
Exp1078 (Layer-4 Pivot — Herbal-A cho-/<NULL> vs y-/da- Prefix Opposition:
Pure Interior-Token 4p Bifolium Lock [Excluding P0 & W0], Line-Slot Profile & Shared-Stem Allomorphy):
In Exp1073, Scribe-1 Herbal-A's (n=95) post-5-confound Left-18 4-page bifolium lock (54.5%, p=0.0010)
was driven by cho- (+0.606, q=0.0090) & <NULL> (+0.241, q=0.0450) vs y- (-0.432) & da- (-0.351).
This experiment tests whether this opposition is a boundary/header artifact or a genuine interior-text
prefix alternation:
  Part A (Pure Interior-Token 4p Bifolium Lock — Zero P0 & Zero W0):
    Removes ALL paragraph-initial tokens (P0) AND ALL line-initial tokens (W0) — plus an even stricter
    regime removing W_last as well — then recomputes Left-18 (Raw & Post-5-Confound) and tests whether
    PC1 and cho-/<NULL>/y-/da- retain significant Bifolium-in-Quire variance (2,000x leaf-block perm).
  Part B (Line-Slot Profile & Shared-Stem Allomorphy Test):
    1) Compares exact positional distributions (P0%, W0%, Interior%, W_last%, mean relative line pos)
       across cho-, <NULL>, y-, da- in Scribe-1 Herbal-A.
    2) Measures stem-vocabulary overlap (weighted cosine & Jaccard) between {cho-, <NULL>} and {y-, da-},
       and tests whether the prefix choice ratio strictly ON SHARED STEMS (stems attested with BOTH
       prefix poles) still exhibits 4-page Bifolium-in-Quire locking!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import (
    leaf_num,
    nested_variance_decomp,
)


def residualize(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    C_std = (C - C.mean(axis=0)) / (C.std(axis=0) + 1e-12)
    Xd = np.column_stack([np.ones(len(X)), C_std])
    beta, _, _, _ = np.linalg.lstsq(Xd, X, rcond=None)
    return X - Xd @ beta


def run_exp1078() -> dict:
    print("=== Exp1078 (Layer-4 Pivot): Herbal-A cho-/<NULL> vs y-/da- Pure Interior Lock, Slot Profile & Shared-Stem Allomorphy ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([pr for pr in r1_set if pr], key=len, reverse=True)
    r3_s = sorted([sf for sf in r3_set if sf], key=len, reverse=True)
    left_ring = sorted(list(r1_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(left_ring)}

    # Collect per-folio tokens with slot tags for Scribe-1 Herbal-A
    fol_all = defaultdict(list)       # (word, is_p0, is_w0, is_wlast, rel_pos)
    for rec in lines:
        if rec.locus_class != "P":
            continue
        f = rec.folio
        if not (fmeta[f].get("L") == "A" and fmeta[f].get("I") == "H" and fmeta[f].get("H") == "1"):
            continue
        ws = [t.word for t in rec.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        m = len(ws)
        for j, w in enumerate(ws):
            is_w0 = (j == 0)
            is_p0 = bool(rec.is_para_start_line and j == 0)
            is_wlast = (j == m - 1) and (m >= 2)
            rel_pos = j / max(m - 1, 1)
            fol_all[f].append((w, is_p0, is_w0, is_wlast, rel_pos))

    ha_fols = sorted(
        [f for f in fol_all if len(fol_all[f]) >= 20],
        key=lambda f: (leaf_num(f), 0 if f.endswith("r") else 1),
    )

    # Top-50 stems in Herbal-A
    ha_stems = Counter()
    for f in ha_fols:
        for w, *_ in fol_all[f]:
            _, st, _ = strip_with_rings(w, r1_s, r3_s)
            ha_stems[st] += 1
    top50_set = {s for s, _ in ha_stems.most_common(50)}

    def eval_regime(reg_name: str, filt_fn, seed_base: int):
        n = len(ha_fols)
        X = np.zeros((n, 18), dtype=float)
        C = np.zeros((n, 5), dtype=float)
        tot_toks = 0
        for i, f in enumerate(ha_fols):
            ws = [w for (w, p0, w0, wl, _) in fol_all[f] if filt_fn(p0, w0, wl)]
            tot_toks += len(ws)
            nt = max(len(ws), 1)
            lc = Counter()
            rare_cnt = 0
            for w in ws:
                pr, st, _ = strip_with_rings(w, r1_s, r3_s)
                lc[pr] += 1
                if st not in top50_set:
                    rare_cnt += 1
            for j, pr in enumerate(left_ring):
                X[i, j] = lc[pr] / nt
            wc = Counter(ws)
            hap = sum(1 for c in wc.values() if c == 1) / max(len(wc), 1)
            C[i, 0] = float(np.mean([len(w) for w in ws])) if ws else 0.0
            C[i, 1] = hap
            C[i, 2] = rare_cnt / nt
            C[i, 3] = float(np.log(nt))
            C[i, 4] = len(wc) / nt

        X_post = residualize(X, C)
        Xc = X_post - X_post.mean(axis=0)
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        w1 = Vt[0].copy()
        if w1[p_idx["cho"]] < 0:
            w1 = -w1
        sc_post = Xc @ w1

        vd_pc1 = nested_variance_decomp(ha_fols, {f: float(sc_post[i]) for i, f in enumerate(ha_fols)}, fmeta, n_perm=2000, seed=seed_base)
        key_prefs = {}
        for k_pr in ["cho", "", "y", "da"]:
            j = p_idx[k_pr]
            lbl = k_pr if k_pr else "<NULL>"
            vd_k = nested_variance_decomp(ha_fols, {f: float(X_post[i, j]) for i, f in enumerate(ha_fols)}, fmeta, n_perm=2000, seed=seed_base + 1 + j)
            key_prefs[lbl] = {
                "loading_post": round(float(w1[j]), 4),
                "mean_freq": round(float(X[:, j].mean()), 4),
                "pct_bif_in_q": vd_k["pct_within_quire_between_bifolium"],
                "p_bif_in_q": vd_k["within_quire_bifolium_perm_p"],
                "conjoint_qdm_r": vd_k["conjoint_quire_demeaned_r"],
                "same_leaf_rv_r": vd_k["same_leaf_rv_r"],
            }
        print(
            f"  [Part A {reg_name:24s} toks={tot_toks:5d}] PC1 Bif-in-Q={vd_pc1['pct_within_quire_between_bifolium']:5.1f}% (p={vd_pc1['within_quire_bifolium_perm_p']:.4f}) | "
            f"cho-={key_prefs['cho']['pct_bif_in_q']:4.1f}% (p={key_prefs['cho']['p_bif_in_q']:.4f}), "
            f"<NULL>={key_prefs['<NULL>']['pct_bif_in_q']:4.1f}% (p={key_prefs['<NULL>']['p_bif_in_q']:.4f}), "
            f"y-={key_prefs['y']['pct_bif_in_q']:4.1f}% (p={key_prefs['y']['p_bif_in_q']:.4f}), "
            f"da-={key_prefs['da']['pct_bif_in_q']:4.1f}% (p={key_prefs['da']['p_bif_in_q']:.4f})"
        )
        return {
            "n_folios": n,
            "n_tokens": tot_toks,
            "pc1_var_exp_post": round(float((S[0] ** 2) / (np.sum(S ** 2) + 1e-12)), 4),
            "pc1_vd_post_5conf": vd_pc1,
            "key_4_prefixes_post_5conf": key_prefs,
        }

    part_a = {
        "All_Tokens": eval_regime("All_Tokens", lambda p0, w0, wl: True, 10780),
        "No_P0_No_W0_Interior": eval_regime("No_P0_No_W0_Interior", lambda p0, w0, wl: (not p0) and (not w0), 10790),
        "Strict_Interior_No_Wlast": eval_regime("Strict_Interior_No_Wlast", lambda p0, w0, wl: (not p0) and (not w0) and (not wl), 10800),
    }

    # Part B1: Slot Profile of cho-, <NULL>, y-, da-
    slot_counts = {k: Counter() for k in ["cho", "<NULL>", "y", "da"]}
    slot_pos = {k: [] for k in ["cho", "<NULL>", "y", "da"]}
    stem_by_pref = {k: Counter() for k in ["cho", "<NULL>", "y", "da"]}

    for f in ha_fols:
        for w, p0, w0, wl, rpos in fol_all[f]:
            pr, st, _ = strip_with_rings(w, r1_s, r3_s)
            lbl = pr if pr else "<NULL>"
            if lbl in slot_counts:
                if p0:
                    slot_counts[lbl]["P0"] += 1
                elif w0:
                    slot_counts[lbl]["W0_cont"] += 1
                elif wl:
                    slot_counts[lbl]["W_last"] += 1
                else:
                    slot_counts[lbl]["Interior"] += 1
                slot_pos[lbl].append(rpos)
                stem_by_pref[lbl][st] += 1

    slot_profile = {}
    cont_mat = []
    for lbl in ["cho", "<NULL>", "y", "da"]:
        sc = slot_counts[lbl]
        tot = sum(sc.values())
        cont_mat.append([sc["P0"], sc["W0_cont"], sc["Interior"], sc["W_last"]])
        slot_profile[lbl] = {
            "n_tokens": tot,
            "pct_P0": round(100.0 * sc["P0"] / max(tot, 1), 2),
            "pct_W0_cont": round(100.0 * sc["W0_cont"] / max(tot, 1), 2),
            "pct_Interior": round(100.0 * sc["Interior"] / max(tot, 1), 2),
            "pct_W_last": round(100.0 * sc["W_last"] / max(tot, 1), 2),
            "mean_rel_line_pos": round(float(np.mean(slot_pos[lbl])), 4),
        }
        print(
            f"  [Part B1 Slot {lbl:6s} n={tot:4d}] P0={slot_profile[lbl]['pct_P0']:4.1f}% | W0={slot_profile[lbl]['pct_W0_cont']:4.1f}% | "
            f"Int={slot_profile[lbl]['pct_Interior']:4.1f}% | Wlast={slot_profile[lbl]['pct_W_last']:4.1f}% | mean_pos={slot_profile[lbl]['mean_rel_line_pos']:.3f}"
        )
    chi2_slot, p_chi2_slot, _, _ = chi2_contingency(cont_mat)

    # Part B2: Shared-Stem Allomorphy Test ({cho-, <NULL>} vs {y-, da-})
    pos_stems = stem_by_pref["cho"] + stem_by_pref["<NULL>"]
    neg_stems = stem_by_pref["y"] + stem_by_pref["da"]
    # Also strict non-empty cho- vs {y-, da-}
    cho_stems = stem_by_pref["cho"]
    shared_all = set(pos_stems.keys()) & set(neg_stems.keys())
    shared_cho_yda = set(cho_stems.keys()) & set(neg_stems.keys())
    union_all = set(pos_stems.keys()) | set(neg_stems.keys())
    jacc_all = len(shared_all) / max(len(union_all), 1)
    # Weighted cosine on shared+union stem space
    all_u = sorted(union_all)
    vp = np.array([pos_stems[s] for s in all_u], dtype=float)
    vn = np.array([neg_stems[s] for s in all_u], dtype=float)
    cos_stems = float(np.dot(vp, vn) / (np.linalg.norm(vp) * np.linalg.norm(vn) + 1e-12))

    # Folio-level prefix choice ratio STRICTLY on shared stems (excluding P0/W0 interior tokens only!)
    # ratio(f) = count(stem in shared_all & pref in {cho, <NULL>}) / count(stem in shared_all & pref in {cho, <NULL>, y, da})
    sh_ratios = {}
    sh_n_toks = 0
    for f in ha_fols:
        n_pos, n_neg = 0, 0
        for w, p0, w0, _, _ in fol_all[f]:
            if p0 or w0:
                continue
            pr, st, _ = strip_with_rings(w, r1_s, r3_s)
            if st in shared_all:
                if pr in ("cho", ""):
                    n_pos += 1
                elif pr in ("y", "da"):
                    n_neg += 1
        sh_n_toks += n_pos + n_neg
        sh_ratios[f] = n_pos / max(n_pos + n_neg, 1)

    vd_shared_interior = nested_variance_decomp(ha_fols, sh_ratios, fmeta, n_perm=2000, seed=10810)
    print(
        f"  [Part B2 Shared-Stem Allomorphy] shared_stems={len(shared_all)}/{len(union_all)} (Jaccard={jacc_all:.3f}, StemCos={cos_stems:+.3f}) | "
        f"Strict-Shared-Stem Interior Ratio (toks={sh_n_toks}): Bif-in-Q={vd_shared_interior['pct_within_quire_between_bifolium']:.1f}% "
        f"(p={vd_shared_interior['within_quire_bifolium_perm_p']:.4f}), Conj_r={vd_shared_interior['conjoint_quire_demeaned_r']:+.3f}"
    )

    out = {
        "experiment": "Exp1078",
        "title": "Herbal-A cho-/<NULL> vs y-/da- Pure Interior 4p Bifolium Lock, Line-Slot Profile & Shared-Stem Allomorphy",
        "part_a_interior_lock_regimes": part_a,
        "part_b_slot_and_allomorphy": {
            "slot_profiles": slot_profile,
            "slot_chi2": round(float(chi2_slot), 2),
            "slot_chi2_p": float(f"{p_chi2_slot:.4e}"),
            "n_pos_pole_stem_types": len(pos_stems),
            "n_neg_pole_stem_types": len(neg_stems),
            "n_shared_stem_types": len(shared_all),
            "n_shared_cho_vs_yda_stem_types": len(shared_cho_yda),
            "stem_jaccard_pos_vs_neg": round(jacc_all, 4),
            "stem_weighted_cosine_pos_vs_neg": round(cos_stems, 4),
            "shared_stem_interior_ratio_n_tokens": sh_n_toks,
            "shared_stem_interior_ratio_vd": vd_shared_interior,
        },
    }
    out_path = ROOT / "results/exp1078_herbalA_cho_null_vs_y_da_prefix_stem_binding_slot_and_interior_lock.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1078()
