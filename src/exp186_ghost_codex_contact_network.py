#!/usr/bin/env python3
"""
Exp186: Project GHOST CODEX — Full 164-Leaf Shift-Tolerant Mirror-Offset Contact Network,
Directed Transfer Asymmetry, Missing-Leaf Boundary Check & Ghost-Contact Anomalies.

Consumes `data/ms408_ghost_codex_network_v790.json` and runs:
  1. Global 81x83 (6,642 cross-leaf `(verso, recto)` pairs) facing-opening detection
     using exact global recto-label block permutation (3,000x) + Top-1 / Top-5 retrieval.
  2. Known Historical Missing-Leaf Boundaries (`f11v<->f13r` [f12 missing],
     `f58v<->f65r` [f59-f64 missing], `f108v<->f111r` [f109-f110 missing]): tests whether
     leaves that became adjacent AFTER leaf removal show physical contact transfer.
  3. Directed Transfer Asymmetry (`|v->r - r->v|`) and Top-10 Ghost Contact Candidates
     (non-adjacent cross-quire pairs with highest mirror-offset scores) + Bottom-10 Weakest
     Current Openings (potential rebinding/anomaly candidates).
  4. 3-Layer Network Integration: correlates GHOST CODEX contact strength with Exp181/183
     pure-parchment substrate similarity across all facing openings.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GHOST_JSON = ROOT / "data" / "ms408_ghost_codex_network_v790.json"
PARCH_JSON = ROOT / "data" / "ms408_colab_gpu_v770_suite.json"
OUT_JSON = ROOT / "results" / "exp186_ghost_codex_contact_network.json"

KNOWN_MISSING_GAPS = [
    ("f11v", "f13r", "f12_missing"),
    ("f58v", "f65r", "f59_f64_missing"),
    ("f108v", "f111r", "f109_f110_missing"),
]


def run_exp186() -> dict:
    raw = json.loads(GHOST_JSON.read_text(encoding="utf-8"))
    versos = raw["versos"]
    rectos = raw["rectos"]
    C_v2r = np.array(raw["C_v2r"], dtype=np.float64)
    C_r2v = np.array(raw["C_r2v"], dtype=np.float64)
    C_sym = np.array(raw["C_sym"], dtype=np.float64)

    Nv, Nr = C_sym.shape
    v_nums = np.array([v["num"] for v in versos])
    r_nums = np.array([r["num"] for r in rectos])
    v_idx_by_fol = {v["folio"]: i for i, v in enumerate(versos)}
    r_idx_by_fol = {r["folio"]: j for j, r in enumerate(rectos)}

    # Identify all contiguous facing openings (r_num == v_num + 1) and cross-leaf non-facing pairs
    facing_ij = []
    nonfacing_vals = []
    ghost_candidates = []
    for i in range(Nv):
        for j in range(Nr):
            if v_nums[i] == r_nums[j]:
                continue  # same physical leaf
            val = float(C_sym[i, j])
            if r_nums[j] == v_nums[i] + 1:
                facing_ij.append((i, j, val))
            else:
                nonfacing_vals.append(val)
                if versos[i]["quire"] != rectos[j]["quire"]:
                    ghost_candidates.append((val, versos[i]["folio"], rectos[j]["folio"], versos[i]["quire"], rectos[j]["quire"], float(C_v2r[i, j]), float(C_r2v[i, j])))

    facing_vals = np.array([x[2] for x in facing_ij])
    obs_f = float(facing_vals.mean())
    obs_nf = float(np.mean(nonfacing_vals))
    obs_diff = obs_f - obs_nf

    # Global recto-label block permutation (3,000x)
    rng = np.random.default_rng(42)
    null_diffs = []
    for _ in range(3000):
        perm_r = rng.permutation(Nr)
        f_sim = [float(C_sym[i, perm_r[j]]) for i, j, _ in facing_ij if v_nums[i] != r_nums[perm_r[j]]]
        null_diffs.append(float(np.mean(f_sim)) - obs_nf)
    null_arr = np.array(null_diffs)
    p_global = float((np.sum(null_arr >= obs_diff) + 1) / (len(null_arr) + 1))
    z_global = (obs_diff - float(null_arr.mean())) / max(float(null_arr.std()), 1e-9)

    # Retrieval accuracy: for each facing opening verso i, rank true facing recto j among all Nr-1 other rectos
    top1_hits = 0
    top5_hits = 0
    ranks = []
    for i, j, val in facing_ij:
        row_scores = [(float(C_sym[i, jj]), jj) for jj in range(Nr) if r_nums[jj] != v_nums[i]]
        row_scores.sort(key=lambda t: -t[0])
        rk = [t[1] for t in row_scores].index(j) + 1
        ranks.append(rk)
        if rk == 1:
            top1_hits += 1
        if rk <= 5:
            top5_hits += 1

    # Known missing-leaf boundaries
    missing_gap_results = []
    for fv, fr, lbl in KNOWN_MISSING_GAPS:
        if fv in v_idx_by_fol and fr in r_idx_by_fol:
            i, j = v_idx_by_fol[fv], r_idx_by_fol[fr]
            val = float(C_sym[i, j])
            pct_rank = float(np.mean(np.array(nonfacing_vals) <= val)) * 100.0
            missing_gap_results.append({
                "gap": lbl, "verso": fv, "recto": fr,
                "mirror_corr": round(val, 4),
                "v2r": round(float(C_v2r[i, j]), 4),
                "r2v": round(float(C_r2v[i, j]), 4),
                "percentile_vs_nonfacing": round(pct_rank, 1),
            })

    # Strongest & Weakest current openings
    opening_rows = [
        {
            "verso": versos[i]["folio"], "recto": rectos[j]["folio"],
            "quire_v": versos[i]["quire"], "quire_r": rectos[j]["quire"],
            "mirror_corr": round(val, 4),
            "v2r": round(float(C_v2r[i, j]), 4),
            "r2v": round(float(C_r2v[i, j]), 4),
            "dir_asym_abs": round(abs(float(C_v2r[i, j]) - float(C_r2v[i, j])), 4),
        }
        for i, j, val in facing_ij
    ]
    opening_rows.sort(key=lambda r: -r["mirror_corr"])

    ghost_candidates.sort(key=lambda t: -t[0])
    top_ghosts = [
        {
            "verso": fv, "recto": fr, "quire_v": qv, "quire_r": qr,
            "mirror_corr": round(val, 4), "v2r": round(v2r, 4), "r2v": round(r2v, 4),
        }
        for val, fv, fr, qv, qr, v2r, r2v in ghost_candidates[:10]
    ]

    # 3-Layer check: correlation between facing-opening contact strength and parchment similarity (Exp181)
    parch = json.loads(PARCH_JSON.read_text(encoding="utf-8"))["exp181_parchment_dinov2"]["dinov2_embeddings_384d"]
    ov_contact, ov_parch = [], []
    for i, j, val in facing_ij:
        fv, fr = versos[i]["folio"], rectos[j]["folio"]
        if fv in parch and fr in parch:
            a, b = np.array(parch[fv]), np.array(parch[fr])
            cos_p = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
            ov_contact.append(val)
            ov_parch.append(cos_p)
    r_contact_parch = round(float(np.corrcoef(ov_contact, ov_parch)[0, 1]), 4) if len(ov_contact) > 10 else 0.0

    out = {
        "experiment": "Exp186_Project_GHOST_CODEX_Full_Mirror_Contact_Network",
        "n_versos": Nv,
        "n_rectos": Nr,
        "n_facing_openings": len(facing_ij),
        "n_nonfacing_cross_leaf_pairs": len(nonfacing_vals),
        "global_facing_vs_nonfacing": {
            "mean_facing_corr": round(obs_f, 5),
            "mean_nonfacing_corr": round(obs_nf, 5),
            "delta": round(obs_diff, 5),
            "global_block_z": round(z_global, 3),
            "global_block_perm_p": round(p_global, 5),
            "top1_retrieval_pct": round(100.0 * top1_hits / max(len(facing_ij), 1), 2),
            "top5_retrieval_pct": round(100.0 * top5_hits / max(len(facing_ij), 1), 2),
            "random_top1_pct": round(100.0 / max(Nr - 1, 1), 2),
            "median_rank_of_true_partner": float(np.median(ranks)),
        },
        "known_missing_leaf_boundaries": missing_gap_results,
        "top5_strongest_openings": opening_rows[:5],
        "bottom5_weakest_openings": opening_rows[-5:],
        "top10_cross_quire_ghost_contacts": top_ghosts,
        "facing_contact_vs_parchment_r": r_contact_parch,
        "headline_metrics": {
            "n_facing_openings": len(facing_ij),
            "global_block_z": round(z_global, 3),
            "global_block_perm_p": round(p_global, 5),
            "top1_retrieval_pct": round(100.0 * top1_hits / max(len(facing_ij), 1), 2),
            "top5_retrieval_pct": round(100.0 * top5_hits / max(len(facing_ij), 1), 2),
            "median_rank_of_true_partner": float(np.median(ranks)),
            "mean_missing_gap_percentile": round(float(np.mean([g["percentile_vs_nonfacing"] for g in missing_gap_results])), 1) if missing_gap_results else 0.0,
            "facing_contact_vs_parchment_r": r_contact_parch,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp186 saved ->", OUT_JSON.name)
    print(json.dumps(out["headline_metrics"], indent=2))
    print("Missing gaps:", missing_gap_results)
    print("Top 3 Ghost Contacts:", top_ghosts[:3])
    return out


if __name__ == "__main__":
    run_exp186()
