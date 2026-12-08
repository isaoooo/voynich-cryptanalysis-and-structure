#!/usr/bin/env python3
"""
Exp1068 (Layer-4 Pivot — Herbal-A Orthogonal Right-18 Axis (<NULL> vs -in/-iin/-hy/-y):
Within-Folio AR(1) vs Static Bifolium/Quire Variance Decomposition & Length/Density Confound Audit):
In Exp1066, Scribe-1 Herbal-A's (n=95) K=2 mode was 99.1% Right-18 (<NULL> vs -in/-iin/-hy/-y),
strictly orthogonal (88.5 deg) to Currier B's ZodiacSummer axis, NULL in Pharma & 16D visuals,
and structured by Quire (KW p=9.40e-3).

Here we dissect Herbal-A's orthogonal Right-18 axis across 3 fronts:
  Part A (Within-Folio Paragraph AR(1) Memory vs Static Folio/Bifolium Setting):
    Runs 2,000x Hurwicz order-permutation AR(1) calibration on Herbal-A's own frozen Right-18
    mode axis `u_ha_r18` across multi-paragraph Herbal-A folios (K>=3 and K>=4).
  Part B (Hierarchical Variance Decomposition: Between-Quire Drift vs Within-Quire Bifolium
          Switching vs Within-Bifolium Residual + Conjoint Bifolio Concordance):
    Uses canonical ZL3b-n Quire ($Q) and Bifolio ($B) metadata across all 95 Herbal-A folios
    to separate exact variance shares: Between-Quire (Q1..Q8), Within-Quire Between-Bifolium,
    Within-Bifolium Between-Leaf, and Within-Leaf Recto/Verso — plus raw & quire-demeaned
    conjoint bifolio concordance!
  Part C (Confound Audit: Mean Word Length, Folio Token Count / Density, Rare Stem Rate):
    Tests whether the <NULL> vs -in/-iin/-hy/-y axis is confounded by mean word length,
    folio token count (writing density), words/line, or rare stem rate (Rank 51+), and checks
    whether K=2 bimodality & within-quire bifolio lock survive 100% after linear residualization
    against ALL confounds!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, kruskal, mannwhitneyu, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1063_balneo_zodiac_vs_stars_mode_suffix_decomposition_and_hurwicz_audit import eval_axis_hurwicz


def leaf_num(folio: str) -> int:
    m = re.match(r"^f(\d+)[rv]", folio)
    return int(m.group(1)) if m else -1


def ashman_d_1d(x: np.ndarray) -> dict:
    """Simple 1D 2-component EM Gaussian mixture vs 1-component Gaussian BIC & Ashman D."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    mu0, var0 = float(x.mean()), max(1e-12, float(x.var()))
    ll1 = float(-0.5 * n * (np.log(2 * np.pi * var0) + 1.0))
    bic1 = -2 * ll1 + 2 * np.log(n)

    # 2-component EM initialized at 25th / 75th percentiles
    m1, m2 = float(np.percentile(x, 25)), float(np.percentile(x, 75))
    v1, v2 = var0 * 0.5, var0 * 0.5
    w1 = 0.5
    for _ in range(100):
        p1 = w1 * np.exp(-0.5 * (x - m1) ** 2 / max(1e-12, v1)) / np.sqrt(2 * np.pi * max(1e-12, v1))
        p2 = (1 - w1) * np.exp(-0.5 * (x - m2) ** 2 / max(1e-12, v2)) / np.sqrt(2 * np.pi * max(1e-12, v2))
        tot = np.maximum(1e-300, p1 + p2)
        g1 = p1 / tot
        g2 = 1.0 - g1
        s1, s2 = float(g1.sum()), float(g2.sum())
        if s1 < 1.5 or s2 < 1.5:
            break
        w1 = s1 / n
        m1 = float(np.sum(g1 * x) / s1)
        m2 = float(np.sum(g2 * x) / s2)
        v1 = max(1e-8, float(np.sum(g1 * (x - m1) ** 2) / s1))
        v2 = max(1e-8, float(np.sum(g2 * (x - m2) ** 2) / s2))
    p1 = w1 * np.exp(-0.5 * (x - m1) ** 2 / max(1e-12, v1)) / np.sqrt(2 * np.pi * max(1e-12, v1))
    p2 = (1 - w1) * np.exp(-0.5 * (x - m2) ** 2 / max(1e-12, v2)) / np.sqrt(2 * np.pi * max(1e-12, v2))
    ll2 = float(np.sum(np.log(np.maximum(1e-300, p1 + p2))))
    bic2 = -2 * ll2 + 5 * np.log(n)
    ash_d = float(abs(m1 - m2) / np.sqrt(0.5 * (v1 + v2)))
    return {
        "n": int(n),
        "ashman_d": round(ash_d, 3),
        "dbic_1_minus_2": round(bic1 - bic2, 2),
        "mu1": round(min(m1, m2), 4),
        "mu2": round(max(m1, m2), 4),
        "sd1": round(float(np.sqrt(v1 if m1 <= m2 else v2)), 4),
        "sd2": round(float(np.sqrt(v2 if m1 <= m2 else v1)), 4),
    }


def nested_variance_decomp(folios: list[str], scores: dict[str, float], fmeta: dict, n_perm: int = 2000, seed: int = 1068) -> dict:
    """Exact 4-level nested SS decomposition: Quire -> Bifolio-in-Quire -> Leaf-in-Bifolio -> Side(R/V)-in-Leaf."""
    y_all = np.array([scores[f] for f in folios])
    grand = float(y_all.mean())
    ss_tot = float(np.sum((y_all - grand) ** 2))

    by_q = defaultdict(list)
    by_qb = defaultdict(list)
    by_qbl = defaultdict(list)
    for f in folios:
        q = fmeta[f].get("Q", "?")
        b = fmeta[f].get("B", "?")
        lf = leaf_num(f)
        by_q[q].append(scores[f])
        by_qb[(q, b)].append(scores[f])
        by_qbl[(q, b, lf)].append(scores[f])

    mu_q = {k: float(np.mean(v)) for k, v in by_q.items()}
    mu_qb = {k: float(np.mean(v)) for k, v in by_qb.items()}
    mu_qbl = {k: float(np.mean(v)) for k, v in by_qbl.items()}

    ss_q = sum(len(v) * (mu_q[k] - grand) ** 2 for k, v in by_q.items())
    ss_b_in_q = sum(len(v) * (mu_qb[k] - mu_q[k[0]]) ** 2 for k, v in by_qb.items())
    ss_l_in_b = sum(len(v) * (mu_qbl[k] - mu_qb[(k[0], k[1])]) ** 2 for k, v in by_qbl.items())
    ss_rv_in_l = sum((scores[f] - mu_qbl[(fmeta[f].get("Q", "?"), fmeta[f].get("B", "?"), leaf_num(f))]) ** 2 for f in folios)

    # Permutation test for Within-Quire Bifolio Effect (permute leaf-level scores across bifolia within each Quire)
    rng = np.random.default_rng(seed)
    # Group leaves within each quire
    q_leaves = defaultdict(list)
    for (q, b, lf), vals in by_qbl.items():
        q_leaves[q].append((b, lf, vals))

    obs_ratio_b = ss_b_in_q / max(1e-12, ss_b_in_q + ss_l_in_b)
    null_ratios = []
    for _ in range(n_perm):
        ss_b_p, ss_l_p = 0.0, 0.0
        for q, llist in q_leaves.items():
            bs = [x[0] for x in llist]
            perm_idx = rng.permutation(len(llist))
            by_bp = defaultdict(list)
            for b_new, idx in zip(bs, perm_idx):
                by_bp[b_new].extend(llist[idx][2])
            mq = mu_q[q]
            mb_p = {b: float(np.mean(vs)) for b, vs in by_bp.items()}
            ss_b_p += sum(len(vs) * (mb_p[b] - mq) ** 2 for b, vs in by_bp.items())
            for b_new, idx in zip(bs, perm_idx):
                vs = llist[idx][2]
                ss_l_p += len(vs) * (float(np.mean(vs)) - mb_p[b_new]) ** 2
        null_ratios.append(ss_b_p / max(1e-12, ss_b_p + ss_l_p))
    null_ratios = np.array(null_ratios)
    p_bif_in_q = float((np.sum(null_ratios >= obs_ratio_b) + 1) / (n_perm + 1))

    # Conjoint bifolio leaf-pair correlation (raw and quire-demeaned)
    conj_x, conj_y, conj_dx, conj_dy = [], [], [], []
    by_qb_leaf = defaultdict(dict)
    for (q, b, lf), vals in by_qbl.items():
        by_qb_leaf[(q, b)][lf] = float(np.mean(vals))
    for (q, b), lmap in sorted(by_qb_leaf.items()):
        lfs = sorted(lmap.keys())
        if len(lfs) == 2:
            v1, v2 = lmap[lfs[0]], lmap[lfs[1]]
            conj_x.append(v1)
            conj_y.append(v2)
            conj_dx.append(v1 - mu_q[q])
            conj_dy.append(v2 - mu_q[q])
    r_conj_raw, p_conj_raw = pearsonr(conj_x, conj_y) if len(conj_x) >= 3 else (0.0, 1.0)
    r_conj_qdm, p_conj_qdm = pearsonr(conj_dx, conj_dy) if len(conj_dx) >= 3 else (0.0, 1.0)

    # Same-leaf R/V correlation
    rv_r, rv_v = [], []
    by_leaf_rv = defaultdict(dict)
    for f in folios:
        side = "r" if f.endswith("r") else ("v" if f.endswith("v") else "?")
        by_leaf_rv[leaf_num(f)][side] = scores[f]
    for lf, smap in sorted(by_leaf_rv.items()):
        if "r" in smap and "v" in smap:
            rv_r.append(smap["r"])
            rv_v.append(smap["v"])
    r_rv, p_rv = pearsonr(rv_r, rv_v) if len(rv_r) >= 3 else (0.0, 1.0)

    return {
        "n_folios": len(folios),
        "n_quires": len(by_q),
        "n_bifolia": len(by_qb),
        "n_leaves": len(by_qbl),
        "pct_between_quire": round(100.0 * ss_q / max(1e-12, ss_tot), 2),
        "pct_within_quire_between_bifolium": round(100.0 * ss_b_in_q / max(1e-12, ss_tot), 2),
        "pct_within_bifolium_between_leaf": round(100.0 * ss_l_in_b / max(1e-12, ss_tot), 2),
        "pct_within_leaf_rv": round(100.0 * ss_rv_in_l / max(1e-12, ss_tot), 2),
        "within_quire_bifolium_share_of_leaf_var_obs": round(obs_ratio_b, 4),
        "within_quire_bifolium_share_null": round(float(null_ratios.mean()), 4),
        "within_quire_bifolium_perm_p": float(f"{p_bif_in_q:.4e}"),
        "n_conjoint_leaf_pairs": len(conj_x),
        "conjoint_raw_r": round(float(r_conj_raw), 4),
        "conjoint_raw_p": float(f"{p_conj_raw:.4e}"),
        "conjoint_quire_demeaned_r": round(float(r_conj_qdm), 4),
        "conjoint_quire_demeaned_p": float(f"{p_conj_qdm:.4e}"),
        "n_same_leaf_rv_pairs": len(rv_r),
        "same_leaf_rv_r": round(float(r_rv), 4),
        "same_leaf_rv_p": float(f"{p_rv:.4e}"),
    }


def run_exp1068() -> dict:
    print("=== Exp1068 (Layer-4 Pivot): Herbal-A Orthogonal Right-18 Axis — AR(1), Quire vs Bifolium Variance & Confounds ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50_set = {st for st, _ in stem_cnt.most_common(50)}

    def vec_r18(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        return v

    ha_ws = defaultdict(list)
    ha_lines = defaultdict(int)
    ha_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "H" and r.language == "A":
            ha_ws[r.folio].extend(ws)
            ha_lines[r.folio] += 1
            if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
                if cur is not None and len(cur["ws"]) >= 8:
                    ha_paras[cur["folio"]].append(cur["ws"])
                cur = {"folio": r.folio, "ws": []}
            cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        ha_paras[cur["folio"]].append(cur["ws"])

    ha_fols = sorted(ha_ws.keys(), key=lambda f: (leaf_num(f), f))
    R_mat = np.array([vec_r18(ha_ws[f]) for f in ha_fols])
    _, _, Vt = np.linalg.svd(R_mat - R_mat.mean(0), full_matrices=False)
    u_ha_r18 = Vt[0]
    # Orient so <NULL> is negative and -in/-iin/-hy/-y are positive (matching Exp1066)
    if u_ha_r18[s_idx[""]] > 0:
        u_ha_r18 = -u_ha_r18
    scores_raw = {f: float(np.dot(vec_r18(ha_ws[f]) - R_mat.mean(0), u_ha_r18)) for f in ha_fols}

    # Part A: Within-Folio Paragraph AR(1) Memory on Herbal-A's own u_ha_r18
    blks_k3 = [np.array([vec_r18(p) for p in ha_paras[f]]) for f in ha_fols if len(ha_paras[f]) >= 3]
    blks_k4 = [np.array([vec_r18(p) for p in ha_paras[f]]) for f in ha_fols if len(ha_paras[f]) >= 4]
    ar1_k3 = eval_axis_hurwicz(blks_k3, u_ha_r18, n_perm=2000, seed=10681)
    ar1_k4 = eval_axis_hurwicz(blks_k4, u_ha_r18, n_perm=2000, seed=10682) if len(blks_k4) >= 2 else None
    print(f"  [Part A] Herbal-A own Right-18 AR(1): K>=3 (B={len(blks_k3)}, N={sum(len(b) for b in blks_k3)}) FolExc={ar1_k3['folio_demean_on']['hurwicz_excess_phi']:+.4f} (p={ar1_k3['folio_demean_on']['perm_p']:.4e}), SecExc={ar1_k3['section_demean_on']['excess_phi']:+.4f} (p={ar1_k3['section_demean_on']['perm_p']:.4e})")
    if ar1_k4:
        print(f"    K>=4 (B={len(blks_k4)}, N={sum(len(b) for b in blks_k4)}) FolExc={ar1_k4['folio_demean_on']['hurwicz_excess_phi']:+.4f} (p={ar1_k4['folio_demean_on']['perm_p']:.4e})")

    # Part B: Hierarchical Variance Decomposition (Quire vs Within-Quire Bifolium vs Within-Bifolium Leaf vs R/V)
    vdecomp_raw = nested_variance_decomp(ha_fols, scores_raw, fmeta, n_perm=2000, seed=10683)
    bimod_raw = ashman_d_1d(np.array([scores_raw[f] for f in ha_fols]))
    # Per-quire summary
    per_quire = {}
    q_groups = defaultdict(list)
    for f in ha_fols:
        q_groups[fmeta[f].get("Q", "?")].append(f)
    for q in sorted(q_groups.keys()):
        fs = q_groups[q]
        sc = [scores_raw[f] for f in fs]
        per_quire[q] = {
            "n_folios": len(fs),
            "mean": round(float(np.mean(sc)), 4),
            "sd": round(float(np.std(sc)), 4),
            "n_pos": int(sum(v >= 0 for v in sc)),
            "n_neg": int(sum(v < 0 for v in sc)),
        }
    print(f"  [Part B] Variance Decomp (n={len(ha_fols)}): Quire={vdecomp_raw['pct_between_quire']:.1f}% | Bifolium-in-Quire={vdecomp_raw['pct_within_quire_between_bifolium']:.1f}% (perm p={vdecomp_raw['within_quire_bifolium_perm_p']:.4e}) | Leaf-in-Bif={vdecomp_raw['pct_within_bifolium_between_leaf']:.1f}% | R/V={vdecomp_raw['pct_within_leaf_rv']:.1f}%")
    print(f"    Conjoint r: raw={vdecomp_raw['conjoint_raw_r']:+.4f} (p={vdecomp_raw['conjoint_raw_p']:.4e}), quire-demeaned={vdecomp_raw['conjoint_quire_demeaned_r']:+.4f} (p={vdecomp_raw['conjoint_quire_demeaned_p']:.4e}) | Same-Leaf R/V r={vdecomp_raw['same_leaf_rv_r']:+.4f}")

    # Part C: Confound Audit (Word Length, Folio Token Count, Words/Line, Rare Stem Rate)
    feats = {}
    for f in ha_fols:
        ws = ha_ws[f]
        stems = [strip_with_rings(w, r1_s, r3_s)[1] or w for w in ws]
        st_c = Counter(stems)
        feats[f] = {
            "mean_word_len": float(np.mean([len(w) for w in ws])),
            "n_tokens": float(len(ws)),
            "words_per_line": float(len(ws) / max(1, ha_lines[f])),
            "rare_stem_rate": float(sum(st not in top50_set for st in stems) / max(1, len(stems))),
            "folio_hapax_rate": float(sum(1 for st, c in st_c.items() if c == 1) / max(1, len(st_c))),
        }

    y_vec = np.array([scores_raw[f] for f in ha_fols])
    conf_names = ["mean_word_len", "n_tokens", "words_per_line", "rare_stem_rate", "folio_hapax_rate"]
    conf_tests = {}
    X_conf = np.column_stack([[feats[f][cn] for f in ha_fols] for cn in conf_names])
    for j, cn in enumerate(conf_names):
        r_p, p_p = pearsonr(y_vec, X_conf[:, j])
        r_s, p_s = spearmanr(y_vec, X_conf[:, j])
        conf_tests[cn] = {
            "pearson_r": round(float(r_p), 4),
            "pearson_p": float(f"{p_p:.4e}"),
            "spearman_rho": round(float(r_s), 4),
            "spearman_p": float(f"{p_s:.4e}"),
        }
        print(f"  [Part C] Confound {cn:18s}: r={r_p:+.4f} (p={p_p:.4e}), rho={r_s:+.4f}")

    # Residualize y_vec on ALL 5 confounds simultaneously
    A = np.column_stack([np.ones(len(y_vec)), X_conf])
    beta, _, _, _ = np.linalg.lstsq(A, y_vec, rcond=None)
    yhat = A @ beta
    r2_conf = float(1.0 - np.sum((y_vec - yhat) ** 2) / np.sum((y_vec - y_vec.mean()) ** 2))
    y_resid = y_vec - yhat
    scores_resid = {f: float(y_resid[i]) for i, f in enumerate(ha_fols)}
    vdecomp_resid = nested_variance_decomp(ha_fols, scores_resid, fmeta, n_perm=2000, seed=10684)
    bimod_resid = ashman_d_1d(y_resid)
    print(f"  [Part C] Joint 5-Confound R^2={r2_conf:.4f} | Post-Confound Residual: Ashman D={bimod_resid['ashman_d']} (raw {bimod_raw['ashman_d']}), Bifolium-in-Quire={vdecomp_resid['pct_within_quire_between_bifolium']:.1f}% (p={vdecomp_resid['within_quire_bifolium_perm_p']:.4e}), Conjoint q-dm r={vdecomp_resid['conjoint_quire_demeaned_r']:+.4f} (p={vdecomp_resid['conjoint_quire_demeaned_p']:.4e})")

    out = {
        "experiment": "Exp1068",
        "title": "Herbal-A Orthogonal Right-18 Axis — AR(1), Quire vs Bifolium Variance & Confound Audit",
        "part_a_within_folio_ar1": {
            "k_ge_3": {
                "n_blocks": len(blks_k3),
                "n_paras": sum(len(b) for b in blks_k3),
                "folio_demean": ar1_k3["folio_demean_on"],
                "section_demean": ar1_k3["section_demean_on"],
            },
            "k_ge_4": {
                "n_blocks": len(blks_k4),
                "n_paras": sum(len(b) for b in blks_k4),
                "folio_demean": ar1_k4["folio_demean_on"] if ar1_k4 else None,
            },
        },
        "part_b_variance_decomposition_raw": vdecomp_raw,
        "part_b_bimodality_raw": bimod_raw,
        "part_b_per_quire": per_quire,
        "part_c_confound_audit": {
            "individual_confounds": conf_tests,
            "joint_5confound_r2": round(r2_conf, 4),
            "post_confound_bimodality": bimod_resid,
            "post_confound_variance_decomp": vdecomp_resid,
        },
    }
    out_path = ROOT / "results/exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1068()
