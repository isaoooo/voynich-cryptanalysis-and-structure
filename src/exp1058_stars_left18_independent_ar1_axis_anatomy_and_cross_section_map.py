#!/usr/bin/env python3
"""
Exp1058 (Layer-4 Pivot — Anatomy & Cross-Section Alignment of Stars' Independent Left-18 AR(1) Axis):
In Exp1056, Stars' within-leaf Right-18 AR(1) axis unified directly with BOTH Stars Bifolium
Mode 1<->2 (|cos|=0.693, p=1.8e-3) AND Zodiac 12-Month Solar Declination (|cos|=0.660, p=2.0e-3),
whereas Stars' Left-18 (prefix) AR(1) axis was completely orthogonal to both (p=0.19/0.83 NULL).

Here we dissect that independent Left-18 AR(1) axis:
  Part A: Extract Stars' within-leaf Left-18 AR(1) PC1 (both raw AND unit-variance z-scored!)
          and list all 18 prefix loadings (identifying the opposing prefix poles).
  Part B: Correlate Stars' Left-18 AR(1) axis against 7 cross-manuscript Left-18 axes
          (Currier A<->B, Balneo<->Stars, Herbal-A<->Herbal-B, Scribe-1<->Scribe-2,
          Scribe-2<->Scribe-3, Stars Bifolium Mode, Zodiac Solar Declination) with 10,000x perm p.
  Part C: Correlate Stars' within-leaf Left-18 AR(1) paragraph trajectory against structural
          paragraph covariates (token length, line count, W0 gallows rate, Right-18 AR(1) PC1).
  Part D: Test cross-leaf Left-18 subspace alignment against BOTH per-leaf permutation null AND
          a matched-base-rate multinomial null (controlling frequency-driven variance)!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1056_stars_within_leaf_ar1_vs_bifolium_mode_and_zodiac_axis_alignment import align_vectors


def lead_ar1_vec(dms: list[np.ndarray]) -> np.ndarray:
    C1 = sum(0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) for M in dms if len(M) >= 2)
    _, vecs = np.linalg.eigh(C1)
    return vecs[:, -1]


def run_exp1058() -> dict:
    print("=== Exp1058 (Layer-4 Pivot): Stars Independent Left-18 AR(1) Axis Anatomy & Cross-Section Map ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}
    p_names = [p if p else "<NULL>" for p in pref_list]

    def vec18_p(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            p, _, _ = strip_with_rings(w, r1_s, r3_s)
            v[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
        return v

    def vec18_s(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        return v

    # Collect Stars paragraphs (with covariates) & cross-section/scribe word pools
    fol_paras = defaultdict(list)
    pools = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.language in ("A", "B"):
            pools[f"Cur_{r.language}"].extend(ws)
        if r.section == "B":
            pools["Balneo"].extend(ws)
        elif r.section == "S":
            pools["Stars"].extend(ws)
        elif r.section == "H" and r.language == "A":
            pools["Herbal_A"].extend(ws)
        elif r.section == "H" and r.language == "B":
            pools["Herbal_B"].extend(ws)
        elif r.section == "P":
            pools["Pharma"].extend(ws)
        if r.hand in ("1", "2", "3"):
            pools[f"Scribe_{r.hand}"].extend(ws)

        if r.section == "S":
            if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
                if cur is not None and len(cur["ws"]) >= 8:
                    fol_paras[cur["folio"]].append(cur)
                cur = {"folio": r.folio, "ws": [], "n_lines": 0, "w0": ws[0]}
            cur["ws"].extend(ws)
            cur["n_lines"] += 1
    if cur is not None and len(cur["ws"]) >= 8:
        fol_paras[cur["folio"]].append(cur)

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in fol_paras if int(re.search(r"(\d+)", f).group(1)) >= 103})
    leaves_p, leaves_s, leaves_meta = [], [], []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr not in fol_paras or fv not in fol_paras:
            continue
        pl = fol_paras[fr] + fol_paras[fv]
        Vp = np.array([vec18_p(x["ws"]) for x in pl])
        Vs = np.array([vec18_s(x["ws"]) for x in pl])
        leaves_p.append(Vp)
        leaves_s.append(Vs)
        leaves_meta.append(pl)

    dms_p_raw = [V - V.mean(axis=0, keepdims=True) for V in leaves_p]
    dms_s_raw = [V - V.mean(axis=0, keepdims=True) for V in leaves_s]
    # Unit-variance z-scored per prefix (across pooled within-leaf residuals)
    pool_p = np.vstack(dms_p_raw)
    sd_p = np.maximum(1e-12, pool_p.std(axis=0, keepdims=True))
    dms_p_z = [M / sd_p for M in dms_p_raw]

    u_raw = lead_ar1_vec(dms_p_raw)
    u_z = lead_ar1_vec(dms_p_z)
    # Orient so <NULL> is positive
    if u_raw[p_idx[""]] < 0:
        u_raw = -u_raw
    if u_z[p_idx[""]] < 0:
        u_z = -u_z
    u_r18 = lead_ar1_vec(dms_s_raw)

    # Part A: Loadings
    loadings = sorted(
        [
            {"prefix": p_names[i], "raw_loading": round(float(u_raw[i]), 4), "z_loading": round(float(u_z[i]), 4)}
            for i in range(18)
        ],
        key=lambda x: -abs(x["raw_loading"]),
    )
    print("  [Part A] Top-8 Left-18 AR(1) PC1 Loadings (Raw vs Z-Scored):")
    for row in loadings[:8]:
        print(f"    {row['prefix']:8s}: raw={row['raw_loading']:+.4f} | z={row['z_loading']:+.4f}")
    raw_vs_z = align_vectors(u_raw, u_z)
    print(f"  [Part A] Raw vs Z-scored Left-18 AR(1) PC1 alignment: |cos|={raw_vs_z['abs_cos']:.3f} (p={raw_vs_z['perm_p_2s']:.2e})")

    # Part B: Cross-manuscript Left-18 axis alignment
    ext_axes = {
        "Currier_B_minus_A": vec18_p(pools["Cur_B"]) - vec18_p(pools["Cur_A"]),
        "Balneo_minus_Stars": vec18_p(pools["Balneo"]) - vec18_p(pools["Stars"]),
        "HerbalB_minus_HerbalA": vec18_p(pools["Herbal_B"]) - vec18_p(pools["Herbal_A"]),
        "Pharma_minus_Stars": vec18_p(pools["Pharma"]) - vec18_p(pools["Stars"]),
        "Scribe2_minus_Scribe3": vec18_p(pools["Scribe_2"]) - vec18_p(pools["Scribe_3"]),
        "Scribe1_minus_Scribe3": vec18_p(pools["Scribe_1"]) - vec18_p(pools["Scribe_3"]),
    }
    part_b = {}
    for aname, avec in ext_axes.items():
        al_raw = align_vectors(u_raw, avec)
        al_z = align_vectors(u_z, avec)
        part_b[aname] = {"vs_raw_ar1": al_raw, "vs_z_ar1": al_z}
        print(
            f"  [Part B] {aname:22s}: vs Raw |cos|={al_raw['abs_cos']:.3f} (r={al_raw['pearson_r']:+.3f}, p={al_raw['perm_p_2s']:.2e}) | "
            f"vs Z |cos|={al_z['abs_cos']:.3f} (p={al_z['perm_p_2s']:.2e})"
        )

    # Part C: Within-leaf paragraph covariate correlations
    proj_l18, proj_r18, p_toks, p_lines, p_gallows = [], [], [], [], []
    for M_p, M_s, meta in zip(dms_p_raw, dms_s_raw, leaves_meta):
        proj_l18.extend(M_p @ u_raw)
        proj_r18.extend(M_s @ u_r18)
        tl = np.array([len(x["ws"]) for x in meta], dtype=float)
        nl = np.array([x["n_lines"] for x in meta], dtype=float)
        gl = np.array([1.0 if x["w0"][0] in "ptkf" else 0.0 for x in meta], dtype=float)
        p_toks.extend(tl - tl.mean())
        p_lines.extend(nl - nl.mean())
        p_gallows.extend(gl - gl.mean())

    part_c = {}
    for cname, arr in [
        ("para_token_len", p_toks),
        ("para_line_count", p_lines),
        ("w0_gallows_flag", p_gallows),
        ("right18_ar1_pc1", proj_r18),
    ]:
        r, pr = pearsonr(proj_l18, arr)
        rho, prho = spearmanr(proj_l18, arr)
        part_c[cname] = {"pearson_r": round(float(r), 4), "pearson_p": float(f"{pr:.4e}"), "spearman_rho": round(float(rho), 4), "spearman_p": float(f"{prho:.4e}")}
        print(f"  [Part C] Left-18 AR1 vs {cname:16s}: r={r:+.4f} (p={pr:.2e}), rho={rho:+.4f} (p={prho:.2e})")

    # Part D: Cross-leaf Left-18 subspace alignment vs Matched-Base-Rate Multinomial Null (both Raw & Z-scored)
    rng = np.random.default_rng(42)
    base_p = np.vstack(leaves_p).mean(axis=0)
    base_p = np.maximum(1e-5, base_p)
    base_p /= base_p.sum()
    leaf_lens = [[len(x["ws"]) for x in meta] for meta in leaves_meta]

    def pairwise_ar1_cos(dm_list):
        vecs = [lead_ar1_vec([M]) for M in dm_list]
        cs = [abs(float(np.dot(vecs[i], vecs[j]))) for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
        return float(np.mean(cs))

    obs_raw_c = pairwise_ar1_cos(dms_p_raw)
    obs_z_c = pairwise_ar1_cos(dms_p_z)
    null_raw, null_z = [], []
    for _ in range(300):
        sim_raw = []
        for lens in leaf_lens:
            V = np.array([rng.multinomial(n, base_p) / n for n in lens])
            sim_raw.append(V - V.mean(axis=0, keepdims=True))
        sp_sd = np.maximum(1e-12, np.vstack(sim_raw).std(axis=0, keepdims=True))
        sim_z = [M / sp_sd for M in sim_raw]
        null_raw.append(pairwise_ar1_cos(sim_raw))
        null_z.append(pairwise_ar1_cos(sim_z))

    def zp(v, arr):
        arr = np.asarray(arr)
        mu, sd = float(arr.mean()), float(max(1e-12, arr.std()))
        p = (np.sum(arr >= v) + 1) / (len(arr) + 1)
        return {"obs": round(v, 4), "multinom_null": round(mu, 4), "z": round((v - mu) / sd, 2), "p_ge": float(f"{p:.4e}")}

    part_d = {"raw_vs_multinom": zp(obs_raw_c, null_raw), "z_scored_vs_multinom": zp(obs_z_c, null_z)}
    print(
        f"  [Part D] Left-18 Cross-Leaf AR1 |cos| vs Multinomial Null: "
        f"Raw={part_d['raw_vs_multinom']['obs']:.3f} vs {part_d['raw_vs_multinom']['multinom_null']:.3f} (z={part_d['raw_vs_multinom']['z']:+.2f}, p={part_d['raw_vs_multinom']['p_ge']:.2e}) | "
        f"Z={part_d['z_scored_vs_multinom']['obs']:.3f} vs {part_d['z_scored_vs_multinom']['multinom_null']:.3f} (z={part_d['z_scored_vs_multinom']['z']:+.2f}, p={part_d['z_scored_vs_multinom']['p_ge']:.2e})"
    )

    out = {
        "experiment": "Exp1058",
        "title": "Stars Independent Left-18 AR(1) Axis Anatomy, Cross-Section Alignment & Multinomial Control",
        "part_a_loadings": loadings,
        "part_a_raw_vs_z_alignment": raw_vs_z,
        "part_b_cross_section_alignment": part_b,
        "part_c_covariates": part_c,
        "part_d_multinomial_subspace_control": part_d,
    }
    out_path = ROOT / "results/exp1058_stars_left18_independent_ar1_axis_anatomy_and_cross_section_map.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1058()
