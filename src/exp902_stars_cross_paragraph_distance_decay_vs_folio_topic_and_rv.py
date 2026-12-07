#!/usr/bin/env python3
"""
Exp902 ([Hole L4-1]): Stars Cross-Paragraph Rare-Stem Cohesion —
True Folio Topic Unity vs Adjacent-Paragraph Short-Term Spillover & Page-Boundary Drop
======================================================================================
Exp899 found that in Stars (Quire 20, n = 1,709 same-folio cross-paragraph pairs),
two DIFFERENT paragraphs on the same folio share rare stems at 1.34x (Drop Top-20,
p = 1.3e-9) and 1.53x (Drop Top-50, p = 0.0020) — matching Celsus Latin (1.43x-1.71x).

Crucial diagnostic test:
  Is this 1.53x driven by:
    (A) Short-term scribal memory spillover (only adjacent paragraphs |p_i - p_j| = 1
        share rare stems, collapsing to baseline at |p_i - p_j| >= 3)?
    (B) True folio-level topic unity (even non-adjacent paragraphs |p_i - p_j| >= 3
        on the SAME page remain significantly elevated above distant folios)?
    (C) Smooth multi-page linear drift (same-leaf r/v or facing spreads share just as
        much as same-folio)?

We measure rare-stem Jaccard (Drop Top-20 & Drop Top-50) across 6 spatial strata:
  1. SameFolio_Dist1      (|i - j| == 1)
  2. SameFolio_Dist2      (|i - j| == 2)
  3. SameFolio_Dist3plus  (|i - j| >= 3)
  4. SameLeaf_RV          (fKr vs fKv)
  5. FacingSpread         (fKv vs f(K+1)r)
  6. DistantFolio         (|folio_idx_1 - folio_idx_2| >= 3)

Compared directly with Celsus Latin (10-paragraph chapters).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    split_latin_3ring,
    strip_with_rings,
)
from exp882_illustration_collision_gap_and_shortline_physical_constraint_audit import (
    clean_toks,
)


def jacc(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def folio_num_side(fol: str) -> tuple[int, str]:
    m = re.match(r"^f(\d+)([rv])", fol)
    if not m:
        return (-1, "")
    return (int(m.group(1)), m.group(2))


def run_exp902() -> dict:
    print("=== Exp902 ([Hole L4-1]): Stars Cross-Paragraph Distance Decay vs Folio Topic & Page Boundary ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(ms_stem(w) for w in all_ws)
    top20 = {s for s, _ in stem_freq.most_common(20)}
    top50 = {s for s, _ in stem_freq.most_common(50)}

    stars_fols_set = {
        r.folio for r in lines if r.locus_class == "P" and r.section == "S" and r.tokens
    }

    by_fol = defaultdict(list)
    for ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if fol not in stars_fols_set or (",@P" not in loc and ",+P" not in loc):
            continue
        ws = clean_toks(body)
        if not ws:
            continue
        is_new = ("<%>" in body) or (",@P" in loc)
        by_fol[fol].append((is_new, ws))

    fol_paras = {}
    for fol in sorted(by_fol.keys(), key=lambda f: (folio_num_side(f)[0], folio_num_side(f)[1], f)):
        cur = []
        ps = []
        for is_new, ws in by_fol[fol]:
            if is_new and cur:
                if len(cur) >= 12:
                    ps.append(cur)
                cur = []
            cur.extend(ws)
        if len(cur) >= 12:
            ps.append(cur)
        if len(ps) >= 2:
            fol_paras[fol] = ps

    ordered_fols = list(fol_paras.keys())
    fol_idx = {f: idx for idx, f in enumerate(ordered_fols)}

    ms_results = {}
    for label, drop_set in [("Drop_Top20", top20), ("Drop_Top50", top50)]:
        sets_by_fol = {
            f: [{ms_stem(w) for w in p if ms_stem(w) not in drop_set} for p in ps]
            for f, ps in fol_paras.items()
        }
        strata = {
            "SameFolio_Dist1": [],
            "SameFolio_Dist2": [],
            "SameFolio_Dist3plus": [],
            "SameLeaf_RV": [],
            "FacingSpread": [],
            "DistantFolio": [],
        }

        for f, psets in sets_by_fol.items():
            for i in range(len(psets)):
                for j in range(i + 1, len(psets)):
                    d = j - i
                    val = jacc(psets[i], psets[j])
                    if d == 1:
                        strata["SameFolio_Dist1"].append(val)
                    elif d == 2:
                        strata["SameFolio_Dist2"].append(val)
                    else:
                        strata["SameFolio_Dist3plus"].append(val)

        for idx1, f1 in enumerate(ordered_fols):
            n1, s1 = folio_num_side(f1)
            for idx2 in range(idx1 + 1, len(ordered_fols)):
                f2 = ordered_fols[idx2]
                n2, s2 = folio_num_side(f2)
                if n1 == n2 and s1 == "r" and s2 == "v":
                    bucket = "SameLeaf_RV"
                elif n2 == n1 + 1 and s1 == "v" and s2 == "r":
                    bucket = "FacingSpread"
                elif abs(idx2 - idx1) >= 4:
                    bucket = "DistantFolio"
                else:
                    continue
                for a in sets_by_fol[f1]:
                    for b in sets_by_fol[f2]:
                        strata[bucket].append(jacc(a, b))

        dist_mean = float(np.mean(strata["DistantFolio"]))
        out = {}
        for k, arr in strata.items():
            m_val = float(np.mean(arr)) if arr else 0.0
            ratio = m_val / max(dist_mean, 1e-9)
            p_vs_dist = (
                float(mannwhitneyu(arr, strata["DistantFolio"], alternative="greater").pvalue)
                if arr and k != "DistantFolio"
                else 1.0
            )
            out[k] = {
                "n_pairs": len(arr),
                "mean_jacc": round(m_val, 5),
                "ratio_vs_distant": round(ratio, 3),
                "p_vs_distant": p_vs_dist,
            }

        p_d1_vs_d3 = float(
            mannwhitneyu(strata["SameFolio_Dist1"], strata["SameFolio_Dist3plus"], alternative="greater").pvalue
        )
        p_d3_vs_rv = float(
            mannwhitneyu(strata["SameFolio_Dist3plus"], strata["SameLeaf_RV"], alternative="greater").pvalue
        )
        p_rv_vs_dist = out["SameLeaf_RV"]["p_vs_distant"]
        out["contrasts"] = {
            "dist1_vs_dist3plus_ratio": round(
                out["SameFolio_Dist1"]["mean_jacc"] / max(out["SameFolio_Dist3plus"]["mean_jacc"], 1e-9), 3
            ),
            "dist1_vs_dist3plus_p": p_d1_vs_d3,
            "dist3plus_vs_sameleaf_rv_ratio": round(
                out["SameFolio_Dist3plus"]["mean_jacc"] / max(out["SameLeaf_RV"]["mean_jacc"], 1e-9), 3
            ),
            "dist3plus_vs_sameleaf_rv_p": p_d3_vs_rv,
            "sameleaf_rv_vs_distant_p": p_rv_vs_dist,
        }
        ms_results[label] = out
        print(
            f"  [Stars {label}] D1={out['SameFolio_Dist1']['ratio_vs_distant']:.2f}x (p={out['SameFolio_Dist1']['p_vs_distant']:.2e}) | "
            f"D2={out['SameFolio_Dist2']['ratio_vs_distant']:.2f}x | "
            f"D3+={out['SameFolio_Dist3plus']['ratio_vs_distant']:.2f}x (p={out['SameFolio_Dist3plus']['p_vs_distant']:.2e}) | "
            f"RV={out['SameLeaf_RV']['ratio_vs_distant']:.2f}x (p={p_rv_vs_dist:.2e}) | "
            f"Spread={out['FacingSpread']['ratio_vs_distant']:.2f}x | "
            f"D1>D3+ p={p_d1_vs_d3:.3f} | D3+>RV p={p_d3_vs_rv:.3f}"
        )

    # Celsus Latin positive control (25 chapters x 10 paragraphs)
    _, lat_ws = load_latin_benchmark(max_tokens=18000)
    lat_stems = [split_latin_3ring(w)[1] for w in lat_ws]
    lat_freq = Counter(lat_stems)
    lat_top20 = {s for s, _ in lat_freq.most_common(20)}
    lat_top50 = {s for s, _ in lat_freq.most_common(50)}
    lat_chaps = {}
    for ch in range(25):
        lat_chaps[ch] = [lat_stems[(ch * 10 + p) * 55 : (ch * 10 + p + 1) * 55] for p in range(10)]

    lat_results = {}
    for label, drop_set in [("Drop_Top20", lat_top20), ("Drop_Top50", lat_top50)]:
        csets = {c: [{s for s in p if s not in drop_set} for p in ps] for c, ps in lat_chaps.items()}
        d1, d2, d3p, adj_ch, dist_ch = [], [], [], [], []
        for c, ps in csets.items():
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    v = jacc(ps[i], ps[j])
                    if j - i == 1:
                        d1.append(v)
                    elif j - i == 2:
                        d2.append(v)
                    else:
                        d3p.append(v)
        for c1 in range(25):
            for c2 in range(c1 + 1, 25):
                for a in csets[c1]:
                    for b in csets[c2]:
                        if c2 == c1 + 1:
                            adj_ch.append(jacc(a, b))
                        elif c2 - c1 >= 4:
                            dist_ch.append(jacc(a, b))
        dm = float(np.mean(dist_ch))
        lat_results[label] = {
            "Dist1_ratio": round(float(np.mean(d1)) / dm, 3),
            "Dist2_ratio": round(float(np.mean(d2)) / dm, 3),
            "Dist3plus_ratio": round(float(np.mean(d3p)) / dm, 3),
            "AdjChap_ratio": round(float(np.mean(adj_ch)) / dm, 3),
            "Dist3plus_p": float(mannwhitneyu(d3p, dist_ch, alternative="greater").pvalue),
            "Dist1_vs_Dist3plus_p": float(mannwhitneyu(d1, d3p, alternative="greater").pvalue),
        }
        print(
            f"  [Celsus {label}] D1={lat_results[label]['Dist1_ratio']:.2f}x | "
            f"D2={lat_results[label]['Dist2_ratio']:.2f}x | "
            f"D3+={lat_results[label]['Dist3plus_ratio']:.2f}x | "
            f"AdjCh={lat_results[label]['AdjChap_ratio']:.2f}x"
        )

    res = {
        "experiment": "Exp902_Stars_CrossParagraph_Distance_Decay_vs_Folio_Topic_and_RV",
        "n_stars_folios": len(ordered_fols),
        "ms408_stars": ms_results,
        "celsus_latin": lat_results,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp902_stars_cross_paragraph_distance_decay_vs_folio_topic_and_rv.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp902()
