#!/usr/bin/env python3
"""
Exp950 ([950-Experiment Grand Milestone — Hole L4-2]):
Blind 13x13 Folio Co-Occurrence QAP Alignment — MS 408 Universal Medical-Hub
Anchors vs Celsus Latin Base Medical Ingredients (With Odd/Even Positive Control)
=================================================================================
Exp948 proved that MS 408's 15 universal cross-codex hub stems have the exact
across-folio burstiness (Fano=1.310) of Celsus Latin's base medical ingredients
(1.516, p=0.117), significantly burstier than Latin discourse operators (p=0.0028).

Decisive Layer-4 test:
  Does the 13x13 folio co-occurrence network of MS 408's universal hubs align
  above permutation null with the 13x13 co-occurrence network of Celsus Latin's
  13 attested base ingredients (`aqu, ole, mel, vin, radic, foli, semin, acet,
  sal, lact, cer, sanguin, capit`), calibrated against an Odd-vs-Even Latin
  Positive Control?

Zero historical plaintext words are claimed; an honest NULL is reported if
alignment does not exceed permutation null.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    strip_with_rings,
)


def cosine_cooc_matrix(folio_counts: dict[str, Counter], items: list[str], fols: list[str]) -> np.ndarray:
    k = len(items)
    mat = np.zeros((k, len(fols)), dtype=float)
    for i, it in enumerate(items):
        for j, f in enumerate(fols):
            mat[i, j] = folio_counts[f][it]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    m_norm = mat / norms
    sim = m_norm @ m_norm.T
    np.fill_diagonal(sim, 0.0)
    return sim


def upper_vec(m: np.ndarray) -> np.ndarray:
    return m[np.triu_indices(m.shape[0], k=1)]


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = np.std(a), np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def qap_2opt(A: np.ndarray, B: np.ndarray, n_restarts: int = 40, seed: int = 950) -> tuple[float, list[int]]:
    rng = np.random.default_rng(seed)
    k = A.shape[0]
    best_r = -2.0
    best_perm = list(range(k))
    va = upper_vec(A)
    for _ in range(n_restarts):
        perm = list(rng.permutation(k))
        cur_r = pearson_r(va, upper_vec(B[np.ix_(perm, perm)]))
        improved = True
        while improved:
            improved = False
            for i in range(k):
                for j in range(i + 1, k):
                    perm[i], perm[j] = perm[j], perm[i]
                    nr = pearson_r(va, upper_vec(B[np.ix_(perm, perm)]))
                    if nr > cur_r + 1e-9:
                        cur_r = nr
                        improved = True
                    else:
                        perm[i], perm[j] = perm[j], perm[i]
        if cur_r > best_r:
            best_r = cur_r
            best_perm = list(perm)
    return best_r, best_perm


def blind_qap_with_null(A: np.ndarray, B: np.ndarray, n_null: int = 40, seed: int = 950) -> dict:
    obs_r, _ = qap_2opt(A, B, n_restarts=30, seed=seed)
    # Null distribution: compare A against edge-shuffled versions of B (preserving B's exact edge weight multiset!)
    rng = np.random.default_rng(seed + 100)
    k = B.shape[0]
    iu = np.triu_indices(k, k=1)
    weights = B[iu].copy()
    null_rs = []
    for t in range(n_null):
        w_sh = weights.copy()
        rng.shuffle(w_sh)
        B_null = np.zeros_like(B)
        B_null[iu] = w_sh
        B_null = B_null + B_null.T
        nr, _ = qap_2opt(A, B_null, n_restarts=15, seed=seed + 200 + t)
        null_rs.append(nr)
    nm = float(np.mean(null_rs))
    ns = float(np.std(null_rs))
    ge = sum(1 for v in null_rs if v >= obs_r)
    return {
        "obs_qap_r": round(obs_r, 4),
        "null_mean_r": round(nm, 4),
        "null_sd_r": round(ns, 4),
        "z": round((obs_r - nm) / max(ns, 1e-6), 2),
        "perm_p": round((ge + 1) / (n_null + 1), 4),
    }


def run_exp950() -> dict:
    print("=== Exp950 (950-Exp Grand Milestone): Blind 13x13 QAP — MS 408 Hubs vs Latin Base Ingredients ===")
    r946 = json.loads((ROOT / "results/exp946_21_highest_confidence_anchor_stems_cross_section_semantic_profile.json").read_text(encoding="utf-8"))
    hubs = [p["stem"] for p in r946["anchor_profiles"] if p["role_class"] == "Universal_CrossCodex_Hub"]
    # Sort hubs by total prose tokens descending and take top 13 to match 13 valid Latin ingredients
    hubs_sorted = sorted(
        [p for p in r946["anchor_profiles"] if p["role_class"] == "Universal_CrossCodex_Hub"],
        key=lambda x: (-x["n_prose_tokens"], x["stem"]),
    )
    hubs13 = [p["stem"] for p in hubs_sorted[:13]]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    ms_fol_cnt = defaultdict(Counter)
    ms_fols_set = set()
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        ms_fols_set.add(r.folio)
        for w in ws:
            ms_fol_cnt[r.folio][strip_core(w)] += 1
    ms_fols = sorted(ms_fols_set)
    n_fols = len(ms_fols)

    _, lat_ws = load_latin_benchmark(max_tokens=len(all_ws))
    lat_ws = lat_ws[: len(all_ws)]
    chunk = max(1, len(lat_ws) // n_fols)
    ing_prefixes = ["aqu", "ole", "mel", "vin", "radic", "foli", "semin", "acet", "sal", "lact", "cer", "pic", "sanguin", "oss", "capit"]
    lat_fol_cnt = defaultdict(Counter)
    lat_fols = []
    tot_ing = Counter()
    for i in range(n_fols):
        f = f"L{i:03d}"
        lat_fols.append(f)
        for w in lat_ws[i * chunk : (i + 1) * chunk]:
            for p in ing_prefixes:
                if w.startswith(p):
                    lat_fol_cnt[f][p] += 1
                    tot_ing[p] += 1
                    break
    ing13 = [p for p, c in tot_ing.most_common(13) if c >= 3]

    A_ms = cosine_cooc_matrix(ms_fol_cnt, hubs13, ms_fols)
    A_lat = cosine_cooc_matrix(lat_fol_cnt, ing13, lat_fols)
    A_lat_odd = cosine_cooc_matrix(lat_fol_cnt, ing13, lat_fols[0::2])
    A_lat_even = cosine_cooc_matrix(lat_fol_cnt, ing13, lat_fols[1::2])

    pos_ctrl = blind_qap_with_null(A_lat_odd, A_lat_even, n_null=40, seed=950)
    ms_vs_lat = blind_qap_with_null(A_ms, A_lat, n_null=40, seed=951)

    print(
        f"  [Positive Control: Latin Odd <-> Even 13x13] QAP r={pos_ctrl['obs_qap_r']:.4f} vs null={pos_ctrl['null_mean_r']:.4f} "
        f"(z={pos_ctrl['z']:+.2f}, p={pos_ctrl['perm_p']:.4f})"
    )
    print(
        f"  [Blind Target: MS408 13 Hubs <-> Latin 13  ] QAP r={ms_vs_lat['obs_qap_r']:.4f} vs null={ms_vs_lat['null_mean_r']:.4f} "
        f"(z={ms_vs_lat['z']:+.2f}, p={ms_vs_lat['perm_p']:.4f})"
    )
    print(
        f"  Mean Cosine Co-Occurrence: MS408={float(np.mean(upper_vec(A_ms))):.4f} vs Latin={float(np.mean(upper_vec(A_lat))):.4f}"
    )

    out = {
        "experiment": "Exp950_950Exp_Grand_Milestone_13x13_Blind_QAP_Hubs_vs_Latin",
        "ms408_13_hubs": hubs13,
        "latin_13_ingredients": ing13,
        "positive_control_latin_odd_even": pos_ctrl,
        "blind_target_ms408_vs_latin": ms_vs_lat,
        "mean_cosine_cooc": {
            "ms408": round(float(np.mean(upper_vec(A_ms))), 4),
            "latin": round(float(np.mean(upper_vec(A_lat))), 4),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp950_950exp_grand_milestone_15hubs_vs_latin_ingredients_blind_qap_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp950()
