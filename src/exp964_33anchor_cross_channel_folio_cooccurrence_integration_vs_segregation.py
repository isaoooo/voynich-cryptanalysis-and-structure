#!/usr/bin/env python3
"""
Exp964 ([Hole L4-1 / L4-2]): Cross-Channel Folio Co-Occurrence Graph Test
on the 33-Anchor Layer-4 Benchmark (Pharma-Only vs Zodiac-Only Integration
vs Specialist Segregation)
===========================================================================
Exp961 froze 33 priority physical anchor stems (`7` Pharma-only, `21`
Zodiac-only, `5` Dual-channel).

Direct network-structure test:
  On the 33x33 codex-prose folio cosine co-occurrence matrix, do Pharma-only
  and Zodiac-only anchors segregate into separate folio clusters (within-
  channel cosine > cross-channel cosine), OR do they co-occur freely in a
  single integrated codex vocabulary?

Tested via 2,000x node-label permutation of the 28 single-channel anchors.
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
    strip_with_rings,
)
from exp950_950exp_grand_milestone_15hubs_vs_latin_ingredients_blind_qap_test import (
    cosine_cooc_matrix,
)


def run_exp964() -> dict:
    print("=== Exp964 ([Hole L4-1/L4-2]): 33-Anchor Cross-Channel Folio Co-Occurrence Test ===")
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    anchors = r961["anchors"]
    # Filter to anchors with >=1 prose token so cosine is well-defined
    att = [a for a in anchors if a["prose_tokens"] >= 1]
    stems = [a["stem"] for a in att]
    ch_map = {a["stem"]: a["channel"] for a in att}

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    fol_cnt = defaultdict(Counter)
    fols_set = set()
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        fols_set.add(r.folio)
        for w in ws:
            fol_cnt[r.folio][strip_core(w)] += 1
    fols = sorted(fols_set)

    M = cosine_cooc_matrix(fol_cnt, stems, fols)
    idx_p = [i for i, s in enumerate(stems) if ch_map[s] == "Pharma_12"]
    idx_z = [i for i, s in enumerate(stems) if ch_map[s] == "Zodiac_26"]
    idx_b = [i for i, s in enumerate(stems) if ch_map[s] == "Both_Pharma_Zodiac"]

    def mean_block(ia: list[int], ib: list[int], same: bool) -> float:
        vals = []
        for i in ia:
            for j in ib:
                if same and j <= i:
                    continue
                vals.append(M[i, j])
        return float(np.mean(vals)) if vals else 0.0

    m_pp = mean_block(idx_p, idx_p, True)
    m_zz = mean_block(idx_z, idx_z, True)
    m_pz = mean_block(idx_p, idx_z, False)
    m_within = float(np.mean([M[i, j] for i in idx_p for j in idx_p if j > i] + [M[i, j] for i in idx_z for j in idx_z if j > i]))
    m_dual_to_all = mean_block(idx_b, idx_p + idx_z, False)
    obs_diff = m_within - m_pz

    # 2,000x node-label permutation on the single-channel nodes (idx_p + idx_z)
    single = idx_p + idx_z
    n_p = len(idx_p)
    rng = np.random.default_rng(964)
    null_diffs = []
    for _ in range(2000):
        perm = rng.permutation(single)
        gp = list(perm[:n_p])
        gz = list(perm[n_p:])
        w_m = float(np.mean([M[i, j] for i in gp for j in gp if j > i] + [M[i, j] for i in gz for j in gz if j > i]))
        c_m = mean_block(gp, gz, False)
        null_diffs.append(w_m - c_m)
    null_arr = np.array(null_diffs)
    nm, ns = float(np.mean(null_arr)), float(np.std(null_arr))
    p_seg = (int(np.sum(null_arr >= obs_diff)) + 1) / 2001.0
    p_two = (int(np.sum(np.abs(null_arr - nm) >= abs(obs_diff - nm))) + 1) / 2001.0

    verdict = "SEGREGATED" if p_seg < 0.05 else "INTEGRATED_UNIFIED_VOCAB (NULL segregation)"
    print(f"  Attested Anchors: Pharma_only={len(idx_p)}, Zodiac_only={len(idx_z)}, Dual={len(idx_b)} (Total={len(stems)})")
    print(f"  Mean Cosine Co-Occ: P<->P={m_pp:.4f}, Z<->Z={m_zz:.4f}, Within={m_within:.4f} vs Cross(P<->Z)={m_pz:.4f} | Dual<->All={m_dual_to_all:.4f}")
    print(f"  Within - Cross = {obs_diff:+.4f} vs Null={nm:+.4f} (z={(obs_diff-nm)/max(ns,1e-6):+.2f}, p_seg={p_seg:.4f}, p_two={p_two:.4f}) -> {verdict}")

    out = {
        "experiment": "Exp964_33Anchor_Cross_Channel_Folio_CoOccurrence_Integration_vs_Segregation",
        "counts_in_prose": {"pharma_only": len(idx_p), "zodiac_only": len(idx_z), "dual_channel": len(idx_b), "total": len(stems)},
        "mean_cosine": {
            "pharma_within": round(m_pp, 4),
            "zodiac_within": round(m_zz, 4),
            "within_combined": round(m_within, 4),
            "cross_pharma_zodiac": round(m_pz, 4),
            "dual_to_single": round(m_dual_to_all, 4),
        },
        "segregation_test": {
            "obs_within_minus_cross": round(obs_diff, 4),
            "null_mean": round(nm, 4),
            "null_sd": round(ns, 4),
            "z": round((obs_diff - nm) / max(ns, 1e-6), 2),
            "perm_p_segregation": round(p_seg, 4),
            "perm_p_two_sided": round(p_two, 4),
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp964_33anchor_cross_channel_folio_cooccurrence_integration_vs_segregation.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp964()
