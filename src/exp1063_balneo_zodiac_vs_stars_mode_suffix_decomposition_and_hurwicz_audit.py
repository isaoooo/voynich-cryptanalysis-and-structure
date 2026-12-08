#!/usr/bin/env python3
"""
Exp1063 (Layer-4 Pivot — Hurwicz Small-K Bias Calibration & 18-Suffix Decomposition of Balneo's
Zodiac-Axis vs Stars-Mode Divergence):
In Exp1059 Part C, Balneo showed significant AR(1) continuity on the frozen Zodiac Solar
Declination axis (phi=+0.084 vs orth -0.165, perm p=7.0e-3), yet tested NULL on Stars Mode
(phi=-0.217, p=0.653), while its orthogonal complement was strongly negative (-0.165).

Here we resolve BOTH questions cleanly:
  Part A (Hurwicz / Kendall Small-K Demeaning Bias Calibration, 2,000x Order-Permutation):
    On short folios (K=3..6 paragraphs), per-folio demeaning introduces a mechanical negative
    Lag-1 bias ~ -1/(K-1). For Balneo, Stars, Herbal-B, Herbal-A, and Pharma, we compute:
      - Per-folio demeaned obs_phi, empirical Hurwicz null_phi, hurwicz_excess_phi = obs - null,
        and exact perm_p for OnZodiac, OnStarsMode, AND Orthogonal Complement!
      - Section-demeaned phi (ZERO per-folio Hurwicz bias!) vs 2,000x order-permutation null!
  Part B (18-Suffix Individual Decomposition in Balneo vs Stars):
    Computes Hurwicz-corrected excess_phi for ALL 18 Right-18 suffixes in Balneo & Stars,
    identifying the exact suffix drivers (e.g., -in/-iin/-r vs -edy/-ey) that make Balneo
    positive on ZodiacDecl yet null on StarsMode!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def eval_axis_hurwicz(raw_blocks: list[np.ndarray], axis: np.ndarray, n_perm: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    u = axis / max(1e-12, float(np.linalg.norm(axis)))
    sec_mu = np.vstack(raw_blocks).mean(axis=0, keepdims=True)

    def calc(blocks, use_folio: bool):
        c_on = v_on = c_or = v_or = 0.0
        for V in blocks:
            if len(V) < 2:
                continue
            M = V - (V.mean(axis=0, keepdims=True) if use_folio else sec_mu)
            p = M @ u
            o = M - np.outer(p, u)
            c_on += float(np.dot(p[:-1], p[1:]))
            v_on += float(np.dot(p, p))
            c_or += float(np.sum(o[:-1] * o[1:]))
            v_or += float(np.sum(o * o))
        return c_on / max(1e-12, v_on), c_or / max(1e-12, v_or)

    obs_f_on, obs_f_or = calc(raw_blocks, True)
    obs_s_on, obs_s_or = calc(raw_blocks, False)

    nf_on, nf_or, ns_on = [], [], []
    for _ in range(n_perm):
        shuf = [V[rng.permutation(len(V))] for V in raw_blocks]
        fo, fr = calc(shuf, True)
        so, _ = calc(shuf, False)
        nf_on.append(fo)
        nf_or.append(fr)
        ns_on.append(so)
    nf_on, nf_or, ns_on = map(np.array, (nf_on, nf_or, ns_on))

    return {
        "folio_demean_on": {
            "obs_phi": round(obs_f_on, 4),
            "hurwicz_null_phi": round(float(nf_on.mean()), 4),
            "hurwicz_excess_phi": round(obs_f_on - float(nf_on.mean()), 4),
            "perm_p": float(f"{(np.sum(nf_on >= obs_f_on) + 1) / (n_perm + 1):.4e}"),
        },
        "folio_demean_orth": {
            "obs_phi": round(obs_f_or, 4),
            "hurwicz_null_phi": round(float(nf_or.mean()), 4),
            "hurwicz_excess_phi": round(obs_f_or - float(nf_or.mean()), 4),
            "perm_p": float(f"{(np.sum(nf_or >= obs_f_or) + 1) / (n_perm + 1):.4e}"),
        },
        "section_demean_on": {
            "obs_phi": round(obs_s_on, 4),
            "null_phi": round(float(ns_on.mean()), 4),
            "excess_phi": round(obs_s_on - float(ns_on.mean()), 4),
            "perm_p": float(f"{(np.sum(ns_on >= obs_s_on) + 1) / (n_perm + 1):.4e}"),
        },
    }


def run_exp1063() -> dict:
    print("=== Exp1063 (Layer-4 Pivot): Hurwicz Bias Calibration & Balneo 18-Suffix Decomposition ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    s_idx = {s: i for i, s in enumerate(suf_list)}
    s_names = [s if s else "<NULL>" for s in suf_list]

    def vec18_s(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        return v

    # Collect section paragraphs
    sec_fol_paras = defaultdict(lambda: defaultdict(list))
    stars_fol_ws = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "S":
            sec5 = "Stars"
            stars_fol_ws[r.folio].extend(ws)
        elif r.section == "B":
            sec5 = "Balneo"
        elif r.section == "H" and r.language == "A":
            sec5 = "Herbal_A"
        elif r.section == "H" and r.language == "B":
            sec5 = "Herbal_B"
        elif r.section == "P":
            sec5 = "Pharma"
        else:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["ws"]) >= 8:
                sec_fol_paras[cur["sec5"]][cur["folio"]].append(cur["ws"])
            cur = {"folio": r.folio, "sec5": sec5, "ws": []}
        cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        sec_fol_paras[cur["sec5"]][cur["folio"]].append(cur["ws"])

    # Frozen ZodiacDecl & StarsMode axes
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
            z_vecs.append(vec18_s(ws_m))
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    z_decl = np.array(z_decls)
    u_zod = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod /= max(1e-12, float(np.linalg.norm(u_zod)))

    stars_fols = sorted(stars_fol_ws.keys())
    F_mat = np.array([vec18_s(stars_fol_ws[f]) for f in stars_fols])
    F_dm = F_mat - F_mat.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(F_dm, full_matrices=False)
    sc = F_dm @ Vt[0]
    if Vt[0, s_idx["edy"]] < 0:
        sc = -sc
    m1 = sc >= 0
    u_mode = F_mat[~m1].mean(axis=0) - F_mat[m1].mean(axis=0)  # Oriented Summer (+) == Mode2 - Mode1!
    u_mode /= max(1e-12, float(np.linalg.norm(u_mode)))

    # Build raw blocks per section (Stars = 11 full leaves; others = folios with >=3 paras)
    raw_by_sec = {}
    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in sec_fol_paras["Stars"] if int(re.search(r"(\d+)", f).group(1)) >= 103})
    raw_by_sec["Stars"] = [
        np.array([vec18_s(ws) for ws in (sec_fol_paras["Stars"][f"f{ln}r"] + sec_fol_paras["Stars"][f"f{ln}v"])])
        for ln in leaf_nums
        if f"f{ln}r" in sec_fol_paras["Stars"] and f"f{ln}v" in sec_fol_paras["Stars"]
    ]
    for sec in ("Balneo", "Herbal_B", "Herbal_A", "Pharma"):
        raw_by_sec[sec] = [np.array([vec18_s(ws) for ws in pl]) for _, pl in sorted(sec_fol_paras[sec].items()) if len(pl) >= 3]

    # Part A: Hurwicz-calibrated axis evaluation
    part_a = {}
    for sec in ("Stars", "Balneo", "Herbal_B", "Herbal_A", "Pharma"):
        blks = raw_by_sec[sec]
        mean_k = float(np.mean([len(V) for V in blks]))
        rz = eval_axis_hurwicz(blks, u_zod, n_perm=2000, seed=42)
        rm = eval_axis_hurwicz(blks, u_mode, n_perm=2000, seed=42)
        part_a[sec] = {"n_blocks": len(blks), "mean_K": round(mean_k, 2), "on_zodiac": rz, "on_stars_mode": rm}
        print(
            f"  [Part A {sec:8s} K={mean_k:4.1f}] "
            f"Zodiac: FolExc={rz['folio_demean_on']['hurwicz_excess_phi']:+.3f} (obs={rz['folio_demean_on']['obs_phi']:+.3f}, null={rz['folio_demean_on']['hurwicz_null_phi']:+.3f}, p={rz['folio_demean_on']['perm_p']:.2e}) | "
            f"SecExc={rz['section_demean_on']['excess_phi']:+.3f} (p={rz['section_demean_on']['perm_p']:.2e}) | "
            f"Mode: FolExc={rm['folio_demean_on']['hurwicz_excess_phi']:+.3f} (p={rm['folio_demean_on']['perm_p']:.2e}) | "
            f"OrthExc={rz['folio_demean_orth']['hurwicz_excess_phi']:+.3f} (p={rz['folio_demean_orth']['perm_p']:.2e})"
        )

    # Part B: 18-Suffix Individual Hurwicz-Corrected Excess Phi in Balneo vs Stars
    def per_suffix_hurwicz(blks: list[np.ndarray], n_perm: int = 1000, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        dms = [V - V.mean(axis=0, keepdims=True) for V in blks]

        def lag1(mats):
            cov = sum(np.sum(M[:-1] * M[1:], axis=0) for M in mats)
            var = sum(np.sum(M * M, axis=0) for M in mats)
            return cov / np.where(var > 1e-12, var, 1.0)

        obs = lag1(dms)
        nulls = np.array([lag1([M[rng.permutation(len(M))] for M in dms]) for _ in range(n_perm)])
        exc = obs - nulls.mean(axis=0)
        ps = (np.sum(nulls >= obs[None, :], axis=0) + 1) / (n_perm + 1)
        return obs, exc, ps

    b_obs, b_exc, b_p = per_suffix_hurwicz(raw_by_sec["Balneo"])
    s_obs, s_exc, s_p = per_suffix_hurwicz(raw_by_sec["Stars"])

    suf_rows = []
    for i in range(18):
        suf_rows.append({
            "suffix": s_names[i],
            "u_zod": round(float(u_zod[i]), 3),
            "u_mode": round(float(u_mode[i]), 3),
            "balneo_obs_phi": round(float(b_obs[i]), 4),
            "balneo_hurwicz_exc": round(float(b_exc[i]), 4),
            "balneo_p": float(f"{b_p[i]:.3e}"),
            "stars_hurwicz_exc": round(float(s_exc[i]), 4),
            "stars_p": float(f"{s_p[i]:.3e}"),
            "zod_weight_sq": round(float(u_zod[i] ** 2), 4),
            "mode_weight_sq": round(float(u_mode[i] ** 2), 4),
        })
    suf_sorted = sorted(suf_rows, key=lambda x: -x["balneo_hurwicz_exc"])
    print("  [Part B] Top-8 Balneo Hurwicz-Corrected Suffixes (vs u_zod & u_mode weights):")
    for row in suf_sorted[:8]:
        print(
            f"    {row['suffix']:7s}: BalExc={row['balneo_hurwicz_exc']:+.3f} (p={row['balneo_p']:.2e}) | "
            f"StarsExc={row['stars_hurwicz_exc']:+.3f} (p={row['stars_p']:.2e}) | u_zod={row['u_zod']:+.3f} vs u_mode={row['u_mode']:+.3f}"
        )

    out = {
        "experiment": "Exp1063",
        "title": "Hurwicz Small-K Bias Calibration & 18-Suffix Decomposition of Balneo's Zodiac vs Stars-Mode Divergence",
        "part_a_hurwicz_calibrated_axes": part_a,
        "part_b_18suffix_balneo_vs_stars": suf_sorted,
    }
    out_path = ROOT / "results/exp1063_balneo_zodiac_vs_stars_mode_suffix_decomposition_and_hurwicz_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1063()
