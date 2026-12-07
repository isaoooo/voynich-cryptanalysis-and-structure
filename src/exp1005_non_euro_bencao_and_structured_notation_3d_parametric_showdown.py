#!/usr/bin/env python3
"""
Exp1005 ([Hole L4-1 / L4-2]): Non-European Herbal (Classical Chinese Bencao
2-Char Words) & Structured 15c Tabular Notation Probes on the 3D Parametric Plane
=================================================================================
Exp1002 proved that 7/7 authentic European historical corpora (Pliny, Apicius,
Celsus, Macer, Vitruvius, Isidore, Old Italian) fail MS 408's 3D Parametric-Code
Plane (Atomic Rare 38%-70%, PR60 22.6-29.9 vs MS 408 <=0.6% / 16.82).

Here we test two completely different external classes on the EXACT same 3D plane:
  1. Classical Chinese Materia Medica (`bencao_train.txt`, 2-char CJK words) —
     an authentic non-European herbal corpus!
  2. Two structured non-prose formal probes:
     - `Probe_15c_Tabular_Almanac`: closed 40-symbol core + structured column
       modifiers + discrete sheet-level mode switches (K=3).
     - `Probe_Closed_Apothecary_Ledger`: 50 standardized ingredient/action codes
       + 10% rare tail + discrete bifolium-level modes (K=4).

Zero historical plaintext words are claimed.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp987_lowdim_parametric_plane_showdown_ms408_vs_ciphers_generators_and_languages import (
    eval_stream_3d,
)


def gen_structured_probe(n_tokens: int, n_core: int, n_rare: int, p_rare: float, n_modes: int, mode_sd: float, seed: int):
    rng = np.random.default_rng(seed)
    core = [f"c{i:02d}" for i in range(n_core)]
    # Make rare tokens >= 4 chars and mutually distant so they are Pure Atomic Rare
    rare = [f"r{i:04d}x" for i in range(n_rare)]
    vocab = core + rare
    base_core = np.exp(-0.07 * np.arange(n_core))
    base_core = (1.0 - p_rare) * base_core / base_core.sum()
    base_rare = np.full(n_rare, p_rare / max(1, n_rare))
    base_p = np.concatenate([base_core, base_rare])

    mode_p = []
    for _ in range(n_modes):
        p = base_p.copy()
        p[:n_core] *= np.exp(rng.normal(0.0, mode_sd, size=n_core))
        p /= p.sum()
        mode_p.append(p)

    wraps = [f"p{i}|s{j}" for i in range(6) for j in range(6)]
    w_base = np.exp(-0.08 * np.arange(len(wraps)))
    w_base /= w_base.sum()
    mode_wp = []
    for _ in range(n_modes):
        wp = w_base.copy()
        wp *= np.exp(rng.normal(0.0, mode_sd * 0.85, size=len(wraps)))
        wp /= wp.sum()
        mode_wp.append(wp)

    stems, wr_out = [], []
    chunk = n_tokens // 60
    for f_i in range(60):
        m = int(rng.integers(0, n_modes))
        idx_s = rng.choice(len(vocab), size=chunk, p=mode_p[m])
        idx_w = rng.choice(len(wraps), size=chunk, p=mode_wp[m])
        stems.extend(vocab[k] for k in idx_s)
        wr_out.extend(wraps[k] for k in idx_w)
    return stems, wr_out


def run_exp1005() -> dict:
    print("=== Exp1005 ([Hole L4-1/L4-2]): Chinese Bencao (Non-Euro) & Structured Notation Probes 3D Showdown ===")
    r987 = json.loads((ROOT / "results/exp987_lowdim_parametric_plane_showdown_ms408_vs_ciphers_generators_and_languages.json").read_text(encoding="utf-8"))
    ref_models = [dict(x) for x in r987["ranked_models"]]
    ms_3d = ref_models[0]
    keys_3d = ["top50_topic_share_pct", "atomic_topic_share_pct", "svd_pr_60"]
    stds_3d = [max(float(np.std([m[k] for m in ref_models])), 1e-6) for k in keys_3d]

    # 1. Classical Chinese Bencao (2-char CJK words -> multi-char stems with true atomic rare tail!)
    bencao_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8", errors="ignore")
    cjk = [ch for ch in bencao_txt if "\u4e00" <= ch <= "\u9fff"]
    bc_words = [cjk[i] + cjk[i + 1] for i in range(0, len(cjk) - 1, 2)][:18000]
    bc_wr = [f"{w[0]}|{w[1]}" for w in bc_words]
    r_bc = eval_stream_3d("Chinese_Bencao_2Char_Herbal", bc_words, bc_wr, seed=1005)

    # 2. Structured 15c Tabular Almanac Probe (K=3 modes, 40 core symbols, 5% rare)
    al_st, al_wr = gen_structured_probe(18000, n_core=40, n_rare=600, p_rare=0.05, n_modes=3, mode_sd=0.75, seed=10051)
    r_al = eval_stream_3d("Probe_15c_Tabular_Almanac", al_st, al_wr, seed=10051)

    # 3. Closed Apothecary Ledger Probe (K=4 modes, 55 core symbols so Lev<=1 stratum is populated, 8% rare)
    ap_st, ap_wr = gen_structured_probe(18000, n_core=55, n_rare=800, p_rare=0.08, n_modes=4, mode_sd=0.65, seed=10052)
    r_ap = eval_stream_3d("Probe_Closed_Apoth_Ledger", ap_st, ap_wr, seed=10052)

    new_res = [r_bc, r_al, r_ap]
    for r in new_res:
        r["d_3d"] = round(float(np.sqrt(np.mean([((r[k] - ms_3d[k]) / s) ** 2 for k, s in zip(keys_3d, stds_3d)]))), 3)

    ranked = sorted([ms_3d] + new_res + [ref_models[1], ref_models[2], ref_models[-1]], key=lambda x: x["d_3d"])
    for row in ranked:
        print(
            f"  {row['name']:28s}: d_3D={row['d_3d']:5.3f} | Top50={row['top50_topic_share_pct']:5.1f}% "
            f"| Atomic={row['atomic_topic_share_pct']:5.1f}% | PR60={row['svd_pr_60']:5.2f} | MI={row['total_topic_mi_bits']:.4f}b"
        )

    out = {
        "experiment": "Exp1005_NonEuro_Bencao_and_Structured_Notation_3D_Parametric_Showdown",
        "evaluated": new_res,
        "comparison_leaderboard": ranked,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp1005_non_euro_bencao_and_structured_notation_3d_parametric_showdown.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp1005()
