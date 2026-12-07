#!/usr/bin/env python3
"""
Exp968 ([Hole L4-2]): Real MS 408 29x29 Blind & Random-Seeded QAP
vs Celsus 29 Medical Stems
=================================================================
Exp964 proved that MS 408's 29 prose-attested Pharma+Zodiac physical anchors
share one integrated folio co-occurrence graph. Exp966 showed that on Celsus
Odd<->Even positive control at 29x29 scale, blind k=0 QAP remains NULL
(z=-0.37) while k=5 true external cribs reaches 100% power (7.75x chance).

Direct real-manuscript check at 29x29 scale:
  1. Does blind (k=0) 29x29 QAP between MS 408's 29 integrated anchors and
     Celsus's 29 medical stems remain cleanly NULL (no false-positive inflation
     from expanding 13x13 -> 29x29)?
  2. Do k=5 random (unverified) seeds between MS 408 and Celsus stay <= null?

Zero historical plaintext words are claimed.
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
from exp950_950exp_grand_milestone_15hubs_vs_latin_ingredients_blind_qap_test import (
    cosine_cooc_matrix,
)
from exp955_seeded_crib_power_and_minimum_bilingual_anchor_threshold_13x13 import (
    seeded_qap_2opt,
)
from exp966_29x29_seeded_qap_scaling_test_celsus_posctrl import MED_29_PREFIXES


def run_exp968() -> dict:
    print("=== Exp968 ([Hole L4-2]): Real MS 408 29x29 Blind & Random-Seeded QAP vs Celsus ===")
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    stems_29 = [a["stem"] for a in r961["anchors"] if a["prose_tokens"] >= 1]
    assert len(stems_29) == 29, f"Expected 29 prose-attested anchors, got {len(stems_29)}"

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    v_fol_cnt = defaultdict(Counter)
    v_fol_sec = {}
    v_fols = set()
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        v_fols.add(r.folio)
        v_fol_sec[r.folio] = r.section
        for w in ws:
            v_fol_cnt[r.folio][strip_core(w)] += 1
    M_ms408 = cosine_cooc_matrix(v_fol_cnt, stems_29, sorted(v_fols))

    # Build Celsus 29x29 matrix across all 150 chunks
    _, lat_ws = load_latin_benchmark(max_tokens=35000)
    lat_ws = lat_ws[:34826]
    n_fols = 150
    chunk = max(1, len(lat_ws) // n_fols)
    lat_fol_cnt = defaultdict(Counter)
    lat_fols = []
    tot_c = Counter()
    for i in range(n_fols):
        f = f"L{i:03d}"
        lat_fols.append(f)
        for w in lat_ws[i * chunk : (i + 1) * chunk]:
            for p in MED_29_PREFIXES:
                if w.startswith(p):
                    lat_fol_cnt[f][p] += 1
                    tot_c[p] += 1
                    break
    med29 = [p for p, _ in tot_c.most_common(29)]
    M_celsus = cosine_cooc_matrix(lat_fol_cnt, med29, lat_fols)

    # 1. Blind k=0 QAP with IDENTICAL n_restarts=8 for obs and BOTH nulls:
    #    Null A: Global folio permutation (breaks section blocks + local co-occ)
    #    Null B: Section-stratified folio permutation (preserves section/dialect blocks,
    #            breaks within-section topic co-occurrence)
    rng = np.random.default_rng(968)
    n_rest = 8
    obs_r_blind, _ = seeded_qap_2opt(M_ms408, M_celsus, [], n_restarts=n_rest, seed=96800)

    v_fol_list = sorted(v_fols)
    n_vf = len(v_fol_list)
    sec_indices = defaultdict(list)
    for fi, f in enumerate(v_fol_list):
        sec_indices[v_fol_sec[f]].append(fi)

    stem_vecs = np.zeros((29, n_vf), dtype=float)
    for si, s in enumerate(stems_29):
        for fi, f in enumerate(v_fol_list):
            stem_vecs[si, fi] = v_fol_cnt[f][s]

    null_global = []
    null_secstrat = []
    n_null_blind = 25
    for nt in range(n_null_blind):
        # Null A: global folio permutation
        shuf_g = np.zeros_like(stem_vecs)
        for si in range(29):
            shuf_g[si] = stem_vecs[si, rng.permutation(n_vf)]
        ng = np.linalg.norm(shuf_g, axis=1, keepdims=True)
        ng[ng == 0] = 1.0
        M_ng = (shuf_g @ shuf_g.T) / (ng @ ng.T)
        np.fill_diagonal(M_ng, 0.0)
        rg, _ = seeded_qap_2opt(M_ng, M_celsus, [], n_restarts=n_rest, seed=96810 + nt)
        null_global.append(rg)

        # Null B: section-stratified folio permutation
        shuf_s = np.zeros_like(stem_vecs)
        for si in range(29):
            for idxs in sec_indices.values():
                arr_idx = np.array(idxs)
                shuf_s[si, arr_idx] = stem_vecs[si, rng.permutation(arr_idx)]
        ns_norm = np.linalg.norm(shuf_s, axis=1, keepdims=True)
        ns_norm[ns_norm == 0] = 1.0
        M_ns = (shuf_s @ shuf_s.T) / (ns_norm @ ns_norm.T)
        np.fill_diagonal(M_ns, 0.0)
        rs, _ = seeded_qap_2opt(M_ns, M_celsus, [], n_restarts=n_rest, seed=96850 + nt)
        null_secstrat.append(rs)

    ng_m, ng_s = float(np.mean(null_global)), float(np.std(null_global))
    z_glob = (obs_r_blind - ng_m) / max(ng_s, 1e-6)
    p_glob = (int(np.sum(np.array(null_global) >= obs_r_blind)) + 1) / (n_null_blind + 1)

    ns_m, ns_s = float(np.mean(null_secstrat)), float(np.std(null_secstrat))
    z_sec = (obs_r_blind - ns_m) / max(ns_s, 1e-6)
    p_sec = (int(np.sum(np.array(null_secstrat) >= obs_r_blind)) + 1) / (n_null_blind + 1)

    # 2. Random k=5 seeds on MS 408 <-> Celsus (12 trials) vs Exp966 Celsus PosCtrl
    obs_k5 = []
    for tr in range(12):
        fixed = sorted(rng.choice(29, size=5, replace=False).tolist())
        p_rand = rng.permutation(29)
        M_c_shuf = M_celsus[np.ix_(p_rand, p_rand)]
        r_v, _ = seeded_qap_2opt(M_ms408, M_c_shuf, fixed, n_restarts=6, seed=96900 + tr)
        obs_k5.append(r_v)
    k5_m, k5_s = float(np.mean(obs_k5)), float(np.std(obs_k5))

    r966 = json.loads((ROOT / "results/exp966_29x29_seeded_qap_scaling_test_celsus_posctrl.json").read_text(encoding="utf-8"))
    pos_k5 = [c for c in r966["crib_power_curve_29x29"] if c["k_cribs"] == 5][0]

    u_ms = M_ms408[np.triu_indices(29, 1)]
    u_ce = M_celsus[np.triu_indices(29, 1)]
    verdict = (
        "HONEST_NULL_AFTER_SECTION_CONTROL (global diff is section-block confound; no blind plaintext alignment)"
        if p_sec >= 0.05
        else "SIGNIFICANT_EVEN_AFTER_SECTION_CONTROL"
    )

    print(f"  Graph stats (406 pairs): MS408 mean_cos={np.mean(u_ms):.4f} (nonzero={np.mean(u_ms>0)*100:.1f}%) | Celsus mean_cos={np.mean(u_ce):.4f} (nonzero={np.mean(u_ce>0)*100:.1f}%)")
    print(f"  Blind k=0 QAP (29x29, n_restarts={n_rest}): r_obs={obs_r_blind:.4f}")
    print(f"    vs Global Folio-Perm Null  = {ng_m:.4f}+/-{ng_s:.4f} (z={z_glob:+.2f}, p={p_glob:.4f})")
    print(f"    vs Section-Stratified Null = {ns_m:.4f}+/-{ns_s:.4f} (z={z_sec:+.2f}, p={p_sec:.4f})")
    print(f"  Random k=5 seeds (MS408<->Celsus): mean_r={k5_m:.4f}+/-{k5_s:.4f} vs Celsus PosCtrl k=5 r={pos_k5['pos_ctrl_mean_r']:.4f} (z={pos_k5['z_vs_null']:+.2f}, Power=100%)")
    print(f"  Verdict: {verdict}")

    out = {
        "experiment": "Exp968_Real_MS408_29x29_Blind_QAP_vs_Celsus_29_Stems",
        "n_nodes": 29,
        "n_restarts_matched": n_rest,
        "ms408_stems": stems_29,
        "celsus_stems": med29,
        "graph_density": {
            "ms408_mean_cosine": round(float(np.mean(u_ms)), 4),
            "ms408_nonzero_pct": round(float(np.mean(u_ms > 0) * 100.0), 1),
            "celsus_mean_cosine": round(float(np.mean(u_ce)), 4),
            "celsus_nonzero_pct": round(float(np.mean(u_ce > 0) * 100.0), 1),
        },
        "blind_k0_qap": {
            "r_obs": round(float(obs_r_blind), 4),
            "global_folio_perm_null_mean": round(ng_m, 4),
            "global_folio_perm_null_std": round(ng_s, 4),
            "z_vs_global_null": round(float(z_glob), 2),
            "p_vs_global_null": round(float(p_glob), 4),
            "section_stratified_null_mean": round(ns_m, 4),
            "section_stratified_null_std": round(ns_s, 4),
            "z_vs_section_null": round(float(z_sec), 2),
            "p_vs_section_null": round(float(p_sec), 4),
            "n_null": n_null_blind,
        },
        "random_k5_seeds_ms408_vs_celsus": {
            "mean_r": round(k5_m, 4),
            "std_r": round(k5_s, 4),
            "celsus_posctrl_k5_r": pos_k5["pos_ctrl_mean_r"],
            "celsus_posctrl_k5_z": pos_k5["z_vs_null"],
        },
        "verdict": verdict,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp968_real_ms408_29x29_blind_qap_vs_celsus_29_stems.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp968()
