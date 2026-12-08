#!/usr/bin/env python3
"""
Exp1070 (Layer-4 Pivot — Stars Post-Affix Residual Stem Information Budget vs Latin Recipes
& Heavy-Tail Confound Audit):
In Exp1067, linearly removing Right-18 & Left-18 trajectories collapsed Drop_e_49 within-leaf
AR(1) continuity completely to NULL (1D z=-0.76 p=0.781; 49D z=-0.23 p=0.599), leaving only
the two affix dials carrying paragraph-to-paragraph AR(1) memory.

Here we quantify what information STILL resides in the stem layer (Top-50, Drop_e_49, Rare 51+)
and test the Exp1067 Part C heavy-tail signal (ExKurt z=+5.52) across 2 fronts:
  Part A (Leaf Static Topic MI vs Within-Leaf Paragraph Echo MI & Post-Affix Residual — MS 408
          Stars vs Length-Matched Authentic Latin Recipes [Celsus & Apicius]):
    Using identical 11-leaf x 277-paragraph token-length templates for MS 408 Stars, Celsus,
    and Apicius:
      1) Bias-corrected Leaf Static Topic MI I_excess(Stem; Leaf) [500x leaf-label shuffles]
         and Within-Leaf Paragraph Echo MI I_excess(Stem; Para | Leaf) [500x within-leaf token
         shuffles] across All_Stems, Top50, Drop_e_49, and Rare_51plus.
      2) Post-Affix Residual Leaf Variance Share R^2(Leaf | R18, L18) in 50D / 49D stem space
         after linearly projecting out ALL 18 Right-18 + 18 Left-18 affix dimensions!
  Part B (Heavy-Tail Ablation of Exp1067 Drop_e_49 1D Steps):
    Compares 4 regimes against 2,000x matched Gaussian AR(1) surrogates:
      S0_Raw (Exp1067 baseline),
      S1_AffixResid (within-leaf R18/L18 linearly removed),
      S2_ParaLenStd (variance-stabilized by sqrt(n_tok) + log(n_tok) linear removal),
      S3_Joint_Affix_And_Len (both affix removal AND sqrt(n_tok) variance stabilization).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def mutual_info_bits(x: np.ndarray, y: np.ndarray) -> float:
    """Exact empirical MI I(X; Y) in bits for integer-coded 1D arrays x, y."""
    n = len(x)
    if n == 0:
        return 0.0
    nx = int(x.max()) + 1
    ny = int(y.max()) + 1
    joint = np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny).astype(float)
    px = joint.sum(axis=1, keepdims=True) / n
    py = joint.sum(axis=0, keepdims=True) / n
    pxy = joint / n
    mask = pxy > 0
    return float(np.sum(pxy[mask] * np.log2(pxy[mask] / (px * py)[mask])))


def eval_leaf_and_para_mi(leaf_para_stems: list[list[list[str]]], top50_set: set[str], e_stem: str, n_perm: int = 300, seed: int = 1070) -> dict:
    """Compute bias-corrected I_excess(Stem; Leaf) and I_excess(Stem; Para | Leaf) across stem bands."""
    rng = np.random.default_rng(seed)
    bands = {
        "All_Stems": lambda s: True,
        "Top50_Stems": lambda s: s in top50_set,
        "Drop_e_49": lambda s: (s in top50_set) and (s != e_stem),
        "Rare_51plus": lambda s: s not in top50_set,
    }
    out = {}
    for bname, pred in bands.items():
        # Flatten tokens with leaf_id and para_id
        stems_all, leaf_ids, para_ids = [], [], []
        p_global = 0
        leaf_slices = []
        for l_idx, paras in enumerate(leaf_para_stems):
            l_start = len(stems_all)
            for p in paras:
                for st in p:
                    if pred(st):
                        stems_all.append(st)
                        leaf_ids.append(l_idx)
                        para_ids.append(p_global)
                p_global += 1
            leaf_slices.append((l_start, len(stems_all)))
        n_tok = len(stems_all)
        if n_tok < 50:
            out[bname] = {"n_tokens": n_tok, "leaf_mi_excess_bits": 0.0, "para_within_leaf_mi_excess_bits": 0.0}
            continue
        uniq = {s: i for i, s in enumerate(sorted(set(stems_all)))}
        x = np.array([uniq[s] for s in stems_all], dtype=np.int64)
        l_arr = np.array(leaf_ids, dtype=np.int64)
        p_arr = np.array(para_ids, dtype=np.int64)

        # 1) Leaf static topic MI: permute leaf assignments at the paragraph level?
        # Standard token-level null for Miller-Madow-free excess MI: shuffle tokens across leaves
        obs_leaf_mi = mutual_info_bits(x, l_arr)
        null_leaf = np.array([mutual_info_bits(x, rng.permutation(l_arr)) for _ in range(n_perm)])
        leaf_exc = obs_leaf_mi - float(null_leaf.mean())
        leaf_z = leaf_exc / max(1e-12, float(null_leaf.std()))

        # 2) Within-leaf paragraph echo MI: weighted average of I(Stem; Para) inside each leaf
        def within_leaf_para_mi(x_vec: np.ndarray) -> float:
            tot = 0.0
            for a, b in leaf_slices:
                if b - a < 10:
                    continue
                sub_x = x_vec[a:b]
                sub_p = p_arr[a:b]
                _, sub_xi = np.unique(sub_x, return_inverse=True)
                _, sub_pi = np.unique(sub_p, return_inverse=True)
                tot += (b - a) * mutual_info_bits(sub_xi, sub_pi)
            return tot / max(1, n_tok)

        obs_para_mi = within_leaf_para_mi(x)
        null_para = []
        for _ in range(n_perm):
            x_shuf = x.copy()
            for a, b in leaf_slices:
                if b - a > 1:
                    x_shuf[a:b] = rng.permutation(x_shuf[a:b])
            null_para.append(within_leaf_para_mi(x_shuf))
        null_para = np.array(null_para)
        para_exc = obs_para_mi - float(null_para.mean())
        para_z = para_exc / max(1e-12, float(null_para.std()))

        out[bname] = {
            "n_tokens": int(n_tok),
            "n_types": int(len(uniq)),
            "leaf_mi_obs_bits": round(obs_leaf_mi, 4),
            "leaf_mi_excess_bits": round(leaf_exc, 4),
            "leaf_mi_z": round(leaf_z, 2),
            "para_within_leaf_mi_obs_bits": round(obs_para_mi, 4),
            "para_within_leaf_mi_excess_bits": round(para_exc, 4),
            "para_within_leaf_mi_z": round(para_z, 2),
        }
    return out


def post_affix_leaf_r2(M_stem: np.ndarray, M_affix: np.ndarray, leaf_labels: np.ndarray, n_perm: int = 1000, seed: int = 1070) -> dict:
    """Compute multivariate variance share R^2(Leaf) on stem matrix BEFORE and AFTER removing all 36 affix dims."""
    rng = np.random.default_rng(seed)

    def mv_leaf_r2(Y: np.ndarray, labs: np.ndarray) -> float:
        Yc = Y - Y.mean(axis=0, keepdims=True)
        ss_tot = float(np.sum(Yc * Yc))
        if ss_tot < 1e-12:
            return 0.0
        ss_bet = 0.0
        for lf in np.unique(labs):
            sub = Yc[labs == lf]
            ss_bet += len(sub) * float(np.sum(sub.mean(axis=0) ** 2))
        return ss_bet / ss_tot

    # Raw leaf R^2
    r2_raw = mv_leaf_r2(M_stem, leaf_labels)
    null_raw = np.array([mv_leaf_r2(M_stem, rng.permutation(leaf_labels)) for _ in range(n_perm)])

    # Residualize M_stem on M_affix (36 dims + intercept) globally
    A = np.column_stack([np.ones(len(M_stem)), M_affix])
    beta, _, _, _ = np.linalg.lstsq(A, M_stem, rcond=None)
    R = M_stem - A @ beta
    r2_res = mv_leaf_r2(R, leaf_labels)
    null_res = np.array([mv_leaf_r2(R, rng.permutation(leaf_labels)) for _ in range(n_perm)])

    return {
        "raw_leaf_r2": round(r2_raw, 4),
        "raw_leaf_r2_excess": round(r2_raw - float(null_raw.mean()), 4),
        "raw_perm_p": float(f"{(np.sum(null_raw >= r2_raw) + 1) / (n_perm + 1):.4e}"),
        "post_36affix_leaf_r2": round(r2_res, 4),
        "post_36affix_leaf_r2_excess": round(r2_res - float(null_res.mean()), 4),
        "post_36affix_perm_p": float(f"{(np.sum(null_res >= r2_res) + 1) / (n_perm + 1):.4e}"),
        "retention_pct": round(100.0 * (r2_res - float(null_res.mean())) / max(1e-12, r2_raw - float(null_raw.mean())), 1),
    }


def eval_heavy_tail(series_list: list[np.ndarray], n_sim: int = 2000, seed: int = 10709) -> dict:
    dx = np.concatenate([np.diff(s) for s in series_list])
    obs_ek = float(kurtosis(dx, fisher=True))
    obs_sk = float(skew(dx))
    obs_cv = float(np.std(np.abs(dx)) / max(1e-12, float(np.mean(np.abs(dx)))))
    k10 = max(1, int(0.10 * len(dx)))
    obs_t10 = float(np.sum(np.sort(dx ** 2)[-k10:]) / max(1e-12, float(np.sum(dx ** 2))))
    obs_tr = float(np.mean(np.concatenate([s[:-1] ** 2 * s[1:] - s[:-1] * s[1:] ** 2 for s in series_list])))

    # Estimate lag-1 phi
    cov = sum(float(np.dot(s[:-1], s[1:])) for s in series_list)
    var = sum(float(np.dot(s, s)) for s in series_list)
    phi_hat = max(0.0, min(0.95, cov / max(1e-12, var) + 0.04))

    rng = np.random.default_rng(seed)
    lens = [len(s) for s in series_list]
    sim_ek, sim_cv, sim_t10, sim_tr = [], [], [], []
    for _ in range(n_sim):
        dxs, trs = [], []
        for L in lens:
            x = np.zeros(L)
            x[0] = rng.normal()
            sig = np.sqrt(1.0 - phi_hat ** 2)
            for t in range(1, L):
                x[t] = phi_hat * x[t - 1] + sig * rng.normal()
            x -= x.mean()
            dxs.append(np.diff(x))
            trs.append(x[:-1] ** 2 * x[1:] - x[:-1] * x[1:] ** 2)
        da = np.concatenate(dxs)
        sim_ek.append(float(kurtosis(da, fisher=True)))
        sim_cv.append(float(np.std(np.abs(da)) / max(1e-12, float(np.mean(np.abs(da))))))
        sim_t10.append(float(np.sum(np.sort(da ** 2)[-k10:]) / max(1e-12, float(np.sum(da ** 2)))))
        sim_tr.append(float(np.mean(np.concatenate(trs))))

    def stat(obs, arr):
        a = np.array(arr)
        mu, sd = float(a.mean()), float(a.std())
        p2 = float((np.sum(np.abs(a - mu) >= abs(obs - mu)) + 1) / (len(a) + 1))
        return {"obs": round(obs, 4), "null": round(mu, 4), "z": round((obs - mu) / max(1e-12, sd), 2), "p_two": float(f"{p2:.4e}")}

    return {
        "excess_kurtosis": stat(obs_ek, sim_ek),
        "step_abs_cv": stat(obs_cv, sim_cv),
        "top10_energy": stat(obs_t10, sim_t10),
        "time_reversal": stat(obs_tr, sim_tr),
        "skewness": round(obs_sk, 4),
    }


def run_exp1070() -> dict:
    print("=== Exp1070 (Layer-4 Pivot): Post-Affix Stem Info Budget vs Latin & Heavy-Tail Ablation ===")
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
    top50_set = set(top50)
    stems49 = [st for st in top50 if st != "e"]
    t50_idx = {st: i for i, st in enumerate(top50)}
    s49_idx = {st: i for i, st in enumerate(stems49)}

    # Collect Stars 11 full leaves
    stars_fol_paras = defaultdict(list)
    stars_fol_ws = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for r in [r] for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        stars_fol_ws[r.folio].extend(ws)
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["ws"]) >= 8:
                stars_fol_paras[cur["folio"]].append(cur["ws"])
            cur = {"folio": r.folio, "ws": []}
        cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        stars_fol_paras[cur["folio"]].append(cur["ws"])

    stars_leaves_ws = defaultdict(list)
    for f in sorted(stars_fol_paras.keys()):
        m = re.match(r"^f(\d+)[rv]", f)
        if m and int(m.group(1)) >= 103:
            stars_leaves_ws[int(m.group(1))].extend(stars_fol_paras[f])
    leaf_ids = [lf for lf in sorted(stars_leaves_ws.keys()) if len(stars_leaves_ws[lf]) >= 12]
    templates = [[len(p) for p in stars_leaves_ws[lf]] for lf in leaf_ids]

    def build_corpus_bundle(leaf_para_words: list[list[list[str]]], r1_l, r3_l, pl_idx, sl_idx, t50_l, e_st: str):
        t50_i = {st: i for i, st in enumerate(t50_l)}
        stems_lp = []
        M_s50, M_aff, l_labs = [], [], []
        for l_idx, paras in enumerate(leaf_para_words):
            p_stems = []
            for p in paras:
                n = max(1, len(p))
                vs = np.zeros(len(t50_l))
                vl = np.zeros(18)
                vr = np.zeros(18)
                sts = []
                for w in p:
                    pr, rem, sf = strip_with_rings(w, r1_l, r3_l)
                    st = rem if rem else w
                    sts.append(st)
                    if st in t50_i:
                        vs[t50_i[st]] += 1.0 / n
                    vl[pl_idx[pr] if pr in pl_idx else pl_idx[""]] += 1.0 / n
                    vr[sl_idx[sf] if sf in sl_idx else sl_idx[""]] += 1.0 / n
                p_stems.append(sts)
                M_s50.append(vs)
                M_aff.append(np.concatenate([vl, vr]))
                l_labs.append(l_idx)
            stems_lp.append(p_stems)
        return stems_lp, np.array(M_s50), np.array(M_aff), np.array(l_labs)

    ms_lp_ws = [stars_leaves_ws[lf] for lf in leaf_ids]
    ms_stems, ms_M50, ms_Maff, ms_labs = build_corpus_bundle(ms_lp_ws, r1_s, r3_s, p_idx, s_idx, top50, "e")

    # Load Celsus & Apicius and slice to exact 11-leaf x 277-paragraph templates
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if re.match(r"^[a-z]+$", w)]
    med_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_ws = [w.lower() for w in med_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-z]+$", w.lower())]

    def slice_to_templates(words: list[str], tmpls: list[list[int]]) -> list[list[list[str]]]:
        total_need = sum(sum(t) for t in tmpls)
        # If Apicius is slightly shorter than total_need, wrap cleanly across leaves (or take as many full leaves as fit)
        res, pos = [], 0
        for t in tmpls:
            if pos + sum(t) > len(words):
                break
            lp = []
            for n in t:
                lp.append(words[pos:pos + n])
                pos += n
            res.append(lp)
        return res

    def prep_latin(words: list[str], name: str):
        lr1, _, lr3, _ = extract_volvelle_108(words, 18, 72, 18)
        lr1_s = sorted([p for p in lr1 if p], key=len, reverse=True)
        lr3_s = sorted([s for s in lr3 if s], key=len, reverse=True)
        lpl = {p: i for i, p in enumerate(sorted(list(lr1), key=lambda x: (x == "", x)))}
        lsl = {s: i for i, s in enumerate(sorted(list(lr3), key=lambda x: (x == "", x)))}
        sc = Counter()
        for w in words:
            _, rem, _ = strip_with_rings(w, lr1_s, lr3_s)
            sc[rem if rem else w] += 1
        lt50 = [st for st, _ in sc.most_common(50)]
        lp_ws = slice_to_templates(words, templates)
        stems_lp, M50, Maff, labs = build_corpus_bundle(lp_ws, lr1_s, lr3_s, lpl, lsl, lt50, lt50[0])
        mi_res = eval_leaf_and_para_mi(stems_lp, set(lt50), lt50[0], n_perm=300, seed=1070)
        r2_res = post_affix_leaf_r2(M50, Maff, labs, n_perm=1000, seed=1070)
        print(
            f"  [Part A {name:14s} L={len(lp_ws):2d}] "
            f"All LeafMI={mi_res['All_Stems']['leaf_mi_excess_bits']:.4f}b / ParaEcho={mi_res['All_Stems']['para_within_leaf_mi_excess_bits']:.4f}b | "
            f"Rare LeafMI={mi_res['Rare_51plus']['leaf_mi_excess_bits']:.4f}b / ParaEcho={mi_res['Rare_51plus']['para_within_leaf_mi_excess_bits']:.4f}b | "
            f"Post-36Affix LeafR2={r2_res['post_36affix_leaf_r2_excess']:.4f} ({r2_res['retention_pct']:.1f}% ret, p={r2_res['post_36affix_perm_p']:.2e})"
        )
        return {"n_leaves": len(lp_ws), "n_paras": int(len(labs)), "mi_budget": mi_res, "post_affix_50d_leaf_r2": r2_res}

    ms_mi = eval_leaf_and_para_mi(ms_stems, top50_set, "e", n_perm=300, seed=1070)
    ms_r2 = post_affix_leaf_r2(ms_M50, ms_Maff, ms_labs, n_perm=1000, seed=1070)
    print(
        f"  [Part A {'MS408_Stars':14s} L={len(ms_lp_ws):2d}] "
        f"All LeafMI={ms_mi['All_Stems']['leaf_mi_excess_bits']:.4f}b / ParaEcho={ms_mi['All_Stems']['para_within_leaf_mi_excess_bits']:.4f}b | "
        f"Rare LeafMI={ms_mi['Rare_51plus']['leaf_mi_excess_bits']:.4f}b / ParaEcho={ms_mi['Rare_51plus']['para_within_leaf_mi_excess_bits']:.4f}b | "
        f"Post-36Affix LeafR2={ms_r2['post_36affix_leaf_r2_excess']:.4f} ({ms_r2['retention_pct']:.1f}% ret, p={ms_r2['post_36affix_perm_p']:.2e})"
    )

    part_a = {
        "MS408_Stars": {"n_leaves": len(ms_lp_ws), "n_paras": int(len(ms_labs)), "mi_budget": ms_mi, "post_affix_50d_leaf_r2": ms_r2},
        "Latin_Celsus": prep_latin(celsus_ws, "Latin_Celsus"),
        "Latin_Apicius": prep_latin(apicius_ws, "Latin_Apicius"),
    }

    # Part B: Heavy-Tail Ablation of Drop_e_49 1D LOLO PC1 Steps (Affix removal + Para-length variance stabilization)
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

    def vec_s49(ws: list[str]) -> np.ndarray:
        v = np.zeros(49)
        n = max(1, len(ws))
        for w in ws:
            _, rem, _ = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            if st in s49_idx:
                v[s49_idx[st]] += 1.0 / n
        return v

    # Freeze ZodiacSummer, StarsMode, Left18 AR1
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
    u_zod = np.array([np.corrcoef(Z_mat[:, d], z_decl)[0, 1] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod /= max(1e-12, float(np.linalg.norm(u_zod)))

    s_fols = sorted(stars_fol_ws.keys())
    S_r18 = np.array([vec_r18(stars_fol_ws[f]) for f in s_fols])
    _, _, Vt_s = np.linalg.svd(S_r18 - S_r18.mean(0), full_matrices=False)
    u_mode = Vt_s[0] if float(np.dot(Vt_s[0], u_zod)) >= 0 else -Vt_s[0]

    blocks_s49 = [np.array([vec_s49(p) for p in stars_leaves_ws[lf]]) for lf in leaf_ids]
    blocks_r18 = [np.array([vec_r18(p) for p in stars_leaves_ws[lf]]) for lf in leaf_ids]
    blocks_l18 = [np.array([vec_l18(p) for p in stars_leaves_ws[lf]]) for lf in leaf_ids]
    blocks_len = [np.array([len(p) for p in stars_leaves_ws[lf]], dtype=float) for lf in leaf_ids]

    dms_s49 = [M - M.mean(0, keepdims=True) for M in blocks_s49]
    dms_l18 = [M - M.mean(0, keepdims=True) for M in blocks_l18]
    C1_l18 = sum(0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) for M in dms_l18)
    _, ev_l = np.linalg.eigh(C1_l18)
    u_l18 = ev_l[:, -1] if ev_l[p_idx[""], -1] >= 0 else -ev_l[:, -1]

    C1_s49 = sum(0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) for M in dms_s49)
    _, ev_s = np.linalg.eigh(C1_s49)
    u_s49 = ev_s[:, -1]
    if u_s49[np.argmax(np.abs(u_s49))] < 0:
        u_s49 = -u_s49

    s0_list, s1_list, s2_list, s3_list = [], [], [], []
    for idx in range(len(dms_s49)):
        C1_tr = sum(0.5 * (dms_s49[j][:-1].T @ dms_s49[j][1:] + dms_s49[j][1:].T @ dms_s49[j][:-1]) for j in range(len(dms_s49)) if j != idx)
        _, ev_tr = np.linalg.eigh(C1_tr)
        u_tr = ev_tr[:, -1]
        if float(np.dot(u_tr, u_s49)) < 0:
            u_tr = -u_tr
        y = dms_s49[idx] @ u_tr
        s0_list.append(y - y.mean())

        # S1: Affix residualized within leaf
        Xi = np.column_stack([
            (blocks_r18[idx] - blocks_r18[idx].mean(0)) @ u_zod,
            (blocks_r18[idx] - blocks_r18[idx].mean(0)) @ u_mode,
            (blocks_l18[idx] - blocks_l18[idx].mean(0)) @ u_l18,
        ])
        Ai = np.column_stack([np.ones(len(y)), Xi])
        y_aff = y - Ai @ np.linalg.lstsq(Ai, y, rcond=None)[0]
        s1_list.append(y_aff - y_aff.mean())

        # S2: Paragraph-length variance stabilization (multiply demeaned proportion by sqrt(n_tok) + remove log(n_tok))
        ln_v = np.log(blocks_len[idx])
        Al = np.column_stack([np.ones(len(y)), ln_v])
        y_ln = y - Al @ np.linalg.lstsq(Al, y, rcond=None)[0]
        y_vstab = y_ln * np.sqrt(blocks_len[idx])
        s2_list.append(y_vstab - y_vstab.mean())

        # S3: Joint Affix + Paragraph-length variance stabilization
        Aj = np.column_stack([np.ones(len(y)), Xi, ln_v])
        y_j = y - Aj @ np.linalg.lstsq(Aj, y, rcond=None)[0]
        y_jv = y_j * np.sqrt(blocks_len[idx])
        s3_list.append(y_jv - y_jv.mean())

    part_b = {
        "S0_Raw_Drop_e_49": eval_heavy_tail(s0_list, n_sim=2000, seed=10701),
        "S1_Affix_Residualized": eval_heavy_tail(s1_list, n_sim=2000, seed=10702),
        "S2_ParaLen_VarStabilized": eval_heavy_tail(s2_list, n_sim=2000, seed=10703),
        "S3_Joint_Affix_And_LenStd": eval_heavy_tail(s3_list, n_sim=2000, seed=10704),
    }
    for k, d in part_b.items():
        print(
            f"  [Part B {k:26s}] ExKurt z={d['excess_kurtosis']['z']:+.2f} (p={d['excess_kurtosis']['p_two']}), "
            f"StepCV z={d['step_abs_cv']['z']:+.2f}, Top10E z={d['top10_energy']['z']:+.2f}, TimeRev z={d['time_reversal']['z']:+.2f}"
        )

    out = {
        "experiment": "Exp1070",
        "title": "Stars Post-Affix Residual Stem Information Budget vs Latin Recipes & Heavy-Tail Ablation",
        "part_a_stem_info_budget_vs_latin": part_a,
        "part_b_heavy_tail_ablation": part_b,
    }
    out_path = ROOT / "results/exp1070_stars_post_affix_residual_stem_info_budget_latin_and_heavytail.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1070()
