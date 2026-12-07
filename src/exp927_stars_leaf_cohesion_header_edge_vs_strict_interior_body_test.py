#!/usr/bin/env python3
"""
Exp927 ([Hole L4-1]): Does Stars' Leaf-Locked Rare-Stem Topic Cohesion Live
Only in Headers/Line-Edges, or Independently Inside Strictly Interior Body?
===========================================================================
Exp924 showed that Rare Lev>=2 core stems heavily pack W_0 (26.5%, OR=3.51),
W_last (21.0%, OR=2.44), and Paragraph Line 0 (37.1%, OR=3.06).

Crucial localization test on Quire 20 Stars (25 folios):
  Stratify cross-paragraph Drop-Top-50 core-stem cohesion across:
    1. All_Positions (baseline)
    2. Edge_and_Line0_Only (Line 0 OR W_0 OR W_last)
    3. Body_Lines_Only (L1+, dropping Line 0)
    4. Strict_Interior_Body_Only (L1+ AND W_1..W_{n-2}, dropping Line 0, W_0, W_last)
  And test Cross-Slot sharing (Edge/Line0 of Para A <-> Strict Interior Body of
  Para B on the same folio vs different folios).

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
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import (
    subset_cohesion,
)


def run_exp927() -> dict:
    print("=== Exp927 ([Hole L4-1]): Stars Topic Cohesion — Headers/Edges vs Strict Interior Body ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    all_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    cnt = Counter(strip_core(w) for w in all_ws)
    top50 = {s for s, _ in cnt.most_common(50)}
    rare_all = {s for s in cnt if s not in top50}

    # Build Stars paragraphs preserving line index & token index
    stars_raw = defaultdict(list)  # fol -> list of paragraphs, each para is list of lines (list[str])
    cur_fol = None
    cur_p = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_p and cur_fol:
                stars_raw[cur_fol].append(cur_p)
                cur_p = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "S":
            if r.folio != cur_fol or r.is_para_start_line:
                if cur_p and cur_fol:
                    stars_raw[cur_fol].append(cur_p)
                cur_p = [ws]
                cur_fol = r.folio
            else:
                cur_p.append(ws)
        else:
            if cur_p and cur_fol:
                stars_raw[cur_fol].append(cur_p)
                cur_p = []
                cur_fol = None
    if cur_p and cur_fol:
        stars_raw[cur_fol].append(cur_p)

    views = {
        "01_All_Positions": defaultdict(list),
        "02_Edge_and_Line0_Only": defaultdict(list),
        "03_Body_Lines_Only": defaultdict(list),
        "04_Strict_Interior_Body": defaultdict(list),
    }

    for fol, paras in stars_raw.items():
        for para in paras:
            v_all, v_edge, v_body, v_int = [], [], [], []
            for li, ws in enumerate(para):
                nw = len(ws)
                for wi, w in enumerate(ws):
                    st = strip_core(w)
                    v_all.append(st)
                    is_edge = (li == 0) or (wi == 0) or (wi == nw - 1)
                    if is_edge:
                        v_edge.append(st)
                    if li >= 1:
                        v_body.append(st)
                        if 0 < wi < nw - 1:
                            v_int.append(st)
            views["01_All_Positions"][fol].append(v_all)
            views["02_Edge_and_Line0_Only"][fol].append(v_edge)
            views["03_Body_Lines_Only"][fol].append(v_body)
            views["04_Strict_Interior_Body"][fol].append(v_int)

    res_views = {}
    for vname, fp in views.items():
        c = subset_cohesion(fp, rare_all, n_perm=300, seed=927)
        res_views[vname] = c
        print(
            f"  [{vname:24s}] same={c['same_jaccard']:.5f} vs cross={c['cross_jaccard']:.5f} "
            f"-> ratio={c['ratio']:.3f}x (perm p={c['perm_p']:.4f}, pairs={c['n_same_pairs']})"
        )

    # Cross-slot bridge: Edge/Line0 of Para i <-> Strict Interior Body of Para j (i != j)
    edge_sets = {}
    int_sets = {}
    for fol in sorted(stars_raw.keys()):
        es, ins = [], []
        for pe, pi in zip(views["02_Edge_and_Line0_Only"][fol], views["04_Strict_Interior_Body"][fol]):
            se = {w for w in pe if w in rare_all}
            si = {w for w in pi if w in rare_all}
            if se and si:
                es.append(se)
                ins.append(si)
        if len(es) >= 2:
            edge_sets[fol] = es
            int_sets[fol] = ins

    def jacc(a: set[str], b: set[str]) -> float:
        u = len(a | b)
        return len(a & b) / u if u else 0.0

    same_cs = []
    for fol in edge_sets:
        k = len(edge_sets[fol])
        for i in range(k):
            for j in range(k):
                if i != j:
                    same_cs.append(jacc(edge_sets[fol][i], int_sets[fol][j]))
    fols = sorted(edge_sets.keys())
    rng = np.random.default_rng(929)
    cross_cs = []
    for _ in range(4000):
        f1, f2 = rng.choice(fols, size=2, replace=False)
        s1 = edge_sets[f1][int(rng.integers(0, len(edge_sets[f1])))]
        s2 = int_sets[f2][int(rng.integers(0, len(int_sets[f2])))]
        cross_cs.append(jacc(s1, s2))

    obs_s = float(np.mean(same_cs))
    obs_c = float(np.mean(cross_cs))
    cs_ratio = obs_s / max(obs_c, 1e-9)

    # Permutation p-value for cross-slot bridge
    flat_e = [s for f in fols for s in edge_sets[f]]
    flat_i = [s for f in fols for s in int_sets[f]]
    sizes = [len(edge_sets[f]) for f in fols]
    ge = 0
    for _ in range(300):
        perm = rng.permutation(len(flat_e))
        idx = 0
        vals = []
        for sz in sizes:
            ge_grp = [flat_e[perm[idx + t]] for t in range(sz)]
            gi_grp = [flat_i[perm[idx + t]] for t in range(sz)]
            idx += sz
            for i in range(sz):
                for j in range(sz):
                    if i != j:
                        vals.append(jacc(ge_grp[i], gi_grp[j]))
        if float(np.mean(vals)) >= obs_s:
            ge += 1
    cs_p = (ge + 1) / 301.0
    print(
        f"  [Cross-Slot Edge(Pi)<->Interior(Pj)] same={obs_s:.5f} vs cross={obs_c:.5f} "
        f"-> ratio={cs_ratio:.3f}x (perm p={cs_p:.4f})"
    )

    out = {
        "experiment": "Exp927_Stars_Leaf_Cohesion_HeaderEdge_vs_Strict_Interior_Body",
        "slot_stratified_cohesion": res_views,
        "cross_slot_edge_to_interior_bridge": {
            "n_same_pairs": len(same_cs),
            "same_jaccard": round(obs_s, 5),
            "cross_jaccard": round(obs_c, 5),
            "ratio": round(cs_ratio, 3),
            "perm_p": round(cs_p, 4),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp927_stars_leaf_cohesion_header_edge_vs_strict_interior_body_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp927()
