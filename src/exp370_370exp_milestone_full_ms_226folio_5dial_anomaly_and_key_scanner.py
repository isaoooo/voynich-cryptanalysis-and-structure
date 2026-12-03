#!/usr/bin/env python3
"""
Exp370: 370-EXPERIMENT MILESTONE — Full-Manuscript 226-Folio 5-Dial Anomaly & Key-Page Scanner!

Scans EVERY folio in Yale Beinecke MS 408 (`f1r..f116v`, `>= 10` tokens) in 22D 5-Dial space
to automatically detect structural outlier / key / index pages:
  1. Part A — Global 22D 5-Dial Z-Score Anomaly Ranking across all ~225 folios:
     Computes each folio's Euclidean distance from the global manuscript 5-dial centroid AND
     from its own section centroid!
  2. Part B — Do Known Codicological Key / Landmark Folios (`f57v`, `f1r`, `f66r`, `f85v2`,
     `f116v`, `f67r1..f70r2`) Rank Significantly Higher in 5-Dial Anomaly Than Ordinary Folios?
     (Exact Mann-Whitney test!)
  3. Part C — Top-15 Most Anomalous Folios in MS 408 with Exact Driving 5-Dial Signature
     (e.g., `f57v` Consonant/V:NONE key spike, `f70v-f73v` Zodiac extremes, `f66r` margin key)!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp370_370exp_milestone_full_ms_226folio_5dial_anomaly_and_key_scanner.json"


def run_exp370() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    feat_keys = sorted(r[1] for r in RULEBOOK_22)

    fol_toks: dict[str, list[str]] = defaultdict(list)
    for ln in lines_obj:
        ws = [t.word for t in ln.tokens]
        if ws:
            fol_toks[ln.folio].extend(ws)

    folios = sorted(f for f in fol_toks if len(fol_toks[f]) >= 10)
    X = np.zeros((len(folios), len(feat_keys)), dtype=float)
    for i, f in enumerate(folios):
        c = Counter()
        for w in fol_toks[f]:
            for ft in _extract_5slots(w, sub_map):
                c[ft] += 1
        tot = max(len(fol_toks[f]), 1)
        for j, k in enumerate(feat_keys):
            X[i, j] = c[k] / tot

    # Global z-scored 22D anomaly distance
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
    Z = (X - mu) / sd
    global_anom = np.linalg.norm(Z, axis=1)

    # Within-section anomaly distance
    sec_by_i = [fmeta.get(f, {}).get("I", "?") for f in folios]
    sec_indices = defaultdict(list)
    for i, s in enumerate(sec_by_i):
        sec_indices[s].append(i)
    sec_anom = np.zeros(len(folios), dtype=float)
    for s, idxs in sec_indices.items():
        if len(idxs) < 3:
            for i in idxs:
                sec_anom[i] = global_anom[i]
            continue
        Xs = X[idxs]
        ms = Xs.mean(axis=0)
        ss = np.where(Xs.std(axis=0) > 1e-12, Xs.std(axis=0), 1.0)
        for i in idxs:
            sec_anom[i] = float(np.linalg.norm((X[i] - ms) / ss))

    rows = []
    for i, f in enumerate(folios):
        # Find top 2 extreme z-features for this folio
        top_j = np.argsort(np.abs(Z[i]))[::-1][:2]
        drivers = [f"{feat_keys[j]}({Z[i, j]:+.1f}z)" for j in top_j]
        rows.append({
            "folio": f,
            "section": sec_by_i[i],
            "currier_lang": fmeta.get(f, {}).get("L", "?"),
            "n_tokens": len(fol_toks[f]),
            "global_22d_anomaly": round(float(global_anom[i]), 3),
            "within_section_anomaly": round(float(sec_anom[i]), 3),
            "top_drivers": drivers,
        })

    rows_global = sorted(rows, key=lambda x: x["global_22d_anomaly"], reverse=True)
    rows_sec = sorted(rows, key=lambda x: x["within_section_anomaly"], reverse=True)

    # Known codicological key / diagram / landmark folios test
    key_folios = {"f57v", "f1r", "f66r", "f85v2", "f86v4", "f86v6", "f67r1", "f67r2", "f68r1", "f68r2", "f68r3", "f69r", "f70r1", "f70r2"}
    key_scores = [r["global_22d_anomaly"] for r in rows if r["folio"] in key_folios]
    ord_scores = [r["global_22d_anomaly"] for r in rows if r["folio"] not in key_folios]
    _, p_key_gt_ord = mannwhitneyu(key_scores, ord_scores, alternative="greater")

    # Find exact rank of f57v, f1r, f66r, f85v2
    rank_map = {r["folio"]: idx + 1 for idx, r in enumerate(rows_global)}
    landmarks = {
        f: {
            "global_rank": rank_map[f],
            "out_of": len(rows_global),
            **next(r for r in rows if r["folio"] == f),
        }
        for f in ("f57v", "f1r", "f66r", "f85v2") if f in rank_map
    }

    result = {
        "experiment": "Exp370",
        "n_folios_scanned": len(folios),
        "partA_key_vs_ordinary_folios": {
            "n_key_landmark_folios": len(key_scores),
            "key_mean_anomaly": round(float(np.mean(key_scores)), 3),
            "ordinary_mean_anomaly": round(float(np.mean(ord_scores)), 3),
            "key_gt_ordinary_mw_p": float(p_key_gt_ord),
        },
        "partB_landmark_ranks": landmarks,
        "partC_top_15_global_anomalous_folios": rows_global[:15],
        "partD_top_10_within_section_anomalous_folios": rows_sec[:10],
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp370 saved to {OUT_JSON} (scanned {len(folios)} folios)")
    print(f"  Key/Landmark folios mean={np.mean(key_scores):.3f} vs Ordinary={np.mean(ord_scores):.3f} (MW p={p_key_gt_ord:.3e})")
    for f, d in landmarks.items():
        print(f"  Landmark {f:6s}: rank #{d['global_rank']:3d}/{d['out_of']} | anom={d['global_22d_anomaly']:.2f} | drivers={d['top_drivers']}")
    print("  Top 8 Global Anomalous Folios:")
    for r in rows_global[:8]:
        print(f"    {r['folio']:6s} ({r['section']}/{r['currier_lang']}, n={r['n_tokens']:3d}): anom={r['global_22d_anomaly']:5.2f} | {r['top_drivers']}")
    return result


if __name__ == "__main__":
    run_exp370()
