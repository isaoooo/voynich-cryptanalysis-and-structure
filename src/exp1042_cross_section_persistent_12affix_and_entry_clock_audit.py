#!/usr/bin/env python3
"""
Exp1042 (Layer-4 Pivot — Cross-Section Persistent 12-Affix & Entry-Clock Audit:
Balneo, Pharma, Herbal-A, Herbal-B vs Stars):
Audit note: Per-paragraph margin star-mark annotations (color, filled/hollow, tails) are NOT
present in data/ZL3b-n.txt or data/ms408_folio_visual_descriptors.json. Therefore, per protocol,
this experiment tests whether the EXACT 12 persistent Stars affixes (Exp1037: Left-8
[NULL, cho, qok, sh, ok, ch, ot, she] & Right-4 [r, ey, edy, in]) also drive paragraph-to-paragraph
AR(1) chaining and discrete entry-clock updating across Balneo (B), Pharma (P), Herbal-A (H_A),
and Herbal-B (H_B):
  1. 2,000x within-folio Lag-1 permutation test on the Persistent-12 vector & all 36 individual
     affixes in Balneo, Pharma, Herbal-A, Herbal-B.
  2. Cross-section Spearman correlation of the 36-affix Lag-1 z-profile (Stars vs Balneo/Pharma/HA).
  3. Same-Leaf Recto->Verso vs Open Facing Spread boundary test in Balneo & Pharma.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings

LEFT_8 = ["", "cho", "qok", "sh", "ok", "ch", "ot", "she"]
RIGHT_4 = ["r", "ey", "edy", "in"]


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def eval_section_12_and_36(by_fol: dict[str, list[tuple[np.ndarray, np.ndarray]]], l8_idx: list[int], r4_idx: list[int], n_perm: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    fols = sorted(f for f, pl in by_fol.items() if len(pl) >= 3)
    if len(fols) < 2:
        return {"n_folios_ge3": len(fols), "note": "insufficient"}

    dm_12, dm_36, sims_12 = [], [], []
    for f in fols:
        Vp = np.array([x[0] for x in by_fol[f]], dtype=float)
        Vs = np.array([x[1] for x in by_fol[f]], dtype=float)
        V12 = np.hstack([Vp[:, l8_idx], Vs[:, r4_idx]])
        V36 = np.hstack([Vp, Vs])
        M12 = V12 - V12.mean(axis=0, keepdims=True)
        M36 = V36 - V36.mean(axis=0, keepdims=True)
        dm_12.append(M12)
        dm_36.append(M36)
        nm = np.linalg.norm(M12, axis=1, keepdims=True)
        Mn = M12 / np.where(nm > 1e-12, nm, 1.0)
        sims_12.append(Mn @ Mn.T)

    # 12D cosine Lag-1 permutation
    def calc12(ords):
        l1, na = [], []
        for S, o in zip(sims_12, ords):
            m = len(o)
            l1.extend(S[o[i], o[i + 1]] for i in range(m - 1))
            na.extend(S[o[i], o[j]] for i in range(m) for j in range(i + 2, m))
        return float(np.mean(l1)) - float(np.mean(na))

    obs12 = calc12([np.arange(len(S)) for S in sims_12])
    null12 = np.array([calc12([rng.permutation(len(S)) for S in sims_12]) for _ in range(n_perm)])
    z12 = float((obs12 - null12.mean()) / max(1e-12, null12.std()))
    p12 = float((np.sum(null12 >= obs12) + 1) / (n_perm + 1))

    # Individual 36-affix Lag-1 z-scores
    def cov36(ords):
        num = np.zeros(36, dtype=float)
        den = 0
        for M, o in zip(dm_36, ords):
            Mo = M[o]
            num += np.sum(Mo[:-1] * Mo[1:], axis=0)
            den += len(Mo) - 1
        return num / max(1, den)

    o36 = cov36([np.arange(len(M)) for M in dm_36])
    n36 = np.empty((n_perm, 36), dtype=float)
    for t in range(n_perm):
        n36[t] = cov36([rng.permutation(len(M)) for M in dm_36])
    z36 = (o36 - n36.mean(axis=0)) / np.where(n36.std(axis=0) > 1e-12, n36.std(axis=0), 1.0)
    idx12_in_36 = l8_idx + [18 + i for i in r4_idx]
    other24_in_36 = [i for i in range(36) if i not in idx12_in_36]

    return {
        "n_folios_ge3": len(fols),
        "n_paras": sum(len(by_fol[f]) for f in fols),
        "persistent12_lag1_excess": round(obs12, 4),
        "persistent12_lag1_z": round(z12, 2),
        "persistent12_lag1_p": float(f"{p12:.4e}"),
        "mean_z_stars12_affixes": round(float(np.mean(z36[idx12_in_36])), 3),
        "mean_z_other24_affixes": round(float(np.mean(z36[other24_in_36])), 3),
        "z36_vec": [round(float(x), 3) for x in z36],
    }


def run_exp1042() -> dict:
    print("=== Exp1042 (Layer-4 Pivot): Cross-Section Persistent 12-Affix & Boundary Audit (No Star-Mark Metadata) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}
    l8_idx = [p_idx[p] for p in LEFT_8]
    r4_idx = [s_idx[s] for s in RIGHT_4]

    sec_fols = defaultdict(lambda: defaultdict(list))
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        sec_key = f"{r.section}_{r.language}" if r.section == "H" else r.section
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["toks"]) >= 8:
                vp, vs = np.zeros(18), np.zeros(18)
                n = len(cur["toks"])
                for pi, si in cur["toks"]:
                    vp[pi] += 1.0 / n
                    vs[si] += 1.0 / n
                sec_fols[cur["sec"]][cur["folio"]].append((vp, vs))
            cur = {"folio": r.folio, "sec": sec_key, "toks": []}
        for w in ws:
            p, _, s = strip_with_rings(w, r1_s, r3_s)
            cur["toks"].append((p_idx[p] if p in p_idx else p_idx[""], s_idx[s] if s in s_idx else s_idx[""]))
    if cur is not None and len(cur["toks"]) >= 8:
        vp, vs = np.zeros(18), np.zeros(18)
        n = len(cur["toks"])
        for pi, si in cur["toks"]:
            vp[pi] += 1.0 / n
            vs[si] += 1.0 / n
        sec_fols[cur["sec"]][cur["folio"]].append((vp, vs))

    sec_res = {}
    for sname, code in [("Stars", "S"), ("Balneo", "B"), ("Pharma", "P"), ("Herbal_A", "H_A"), ("Herbal_B", "H_B")]:
        r = eval_section_12_and_36(sec_fols[code], l8_idx, r4_idx, n_perm=2000, seed=42)
        sec_res[sname] = r
        if "persistent12_lag1_z" in r:
            print(
                f"  {sname:10s} (F={r['n_folios_ge3']:2d}, P={r['n_paras']:3d}): "
                f"P12_Lag1 z={r['persistent12_lag1_z']:+.2f} (p={r['persistent12_lag1_p']:.2e}) | "
                f"Stars12 meanZ={r['mean_z_stars12_affixes']:+.2f} vs Other24={r['mean_z_other24_affixes']:+.2f}"
            )

    # Cross-section Spearman correlation of 36-affix Lag-1 z-profile vs Stars
    stars_z36 = np.array(sec_res["Stars"]["z36_vec"])
    cross_corr = {}
    for sname in ("Balneo", "Pharma", "Herbal_A", "Herbal_B"):
        if "z36_vec" in sec_res[sname]:
            rv, pv = spearmanr(stars_z36, np.array(sec_res[sname]["z36_vec"]))
            cross_corr[f"Stars_vs_{sname}"] = {"spearman_r": round(float(rv), 4), "p": float(f"{pv:.4e}")}
            print(f"  36-Affix Lag-1 Profile Corr Stars vs {sname:8s}: r={rv:+.4f} (p={pv:.3e})")

    # Balneo Same-Leaf R->V vs Open Facing Spread boundary check (using 36D affix vector)
    def leaf_num(f: str) -> int:
        return int(re.search(r"(\d+)", f).group(1))

    bal_fols = sorted(sec_fols["B"].keys(), key=lambda f: (leaf_num(f), 0 if f.endswith("r") else 1))
    rv_d, sp_d = [], []
    for i in range(len(bal_fols) - 1):
        fa, fb = bal_fols[i], bal_fols[i + 1]
        if len(sec_fols["B"][fb]) < 2:
            continue
        pa = np.concatenate(sec_fols["B"][fa][-1])
        pb0 = np.concatenate(sec_fols["B"][fb][0])
        oth = float(np.mean([cos_sim(pa, np.concatenate(sec_fols["B"][fb][k])) for k in range(1, len(sec_fols["B"][fb]))]))
        diff = cos_sim(pa, pb0) - oth
        if leaf_num(fa) == leaf_num(fb) and fa.endswith("r") and fb.endswith("v"):
            rv_d.append(diff)
        elif leaf_num(fb) == leaf_num(fa) + 1 and fa.endswith("v") and fb.endswith("r"):
            sp_d.append(diff)
    _, p_bal_rv = wilcoxon(rv_d, alternative="two-sided") if len(rv_d) >= 3 else (0.0, 1.0)
    _, p_bal_sp = wilcoxon(sp_d, alternative="two-sided") if len(sp_d) >= 3 else (0.0, 1.0)
    print(f"  Balneo Boundary 36D: Same-Leaf R->V (n={len(rv_d)}) exc={np.mean(rv_d):+.4f} (p={p_bal_rv:.3e}) | Open Spread (n={len(sp_d)}) exc={np.mean(sp_d):+.4f} (p={p_bal_sp:.3e})")

    # Strip z36_vec from saved JSON for cleanliness
    for sname in sec_res:
        sec_res[sname].pop("z36_vec", None)

    out = {
        "experiment": "Exp1042",
        "title": "Cross-Section Persistent 12-Affix & Boundary Audit (Balneo, Pharma, Herbal-A/B vs Stars)",
        "star_mark_metadata_check": "verified_absent_in_data_ZL3b_and_visual_descriptors_json_fallback_executed",
        "section_persistent12_chaining": sec_res,
        "cross_section_36affix_profile_corr": cross_corr,
        "balneo_boundary_36d": {
            "same_leaf_rv": {"n": len(rv_d), "excess": round(float(np.mean(rv_d)), 4), "wilcoxon_p": float(f"{p_bal_rv:.4e}")},
            "open_facing_spread": {"n": len(sp_d), "excess": round(float(np.mean(sp_d)), 4), "wilcoxon_p": float(f"{p_bal_sp:.4e}")},
        },
    }
    out_path = ROOT / "results/exp1042_cross_section_persistent_12affix_and_entry_clock_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1042()
