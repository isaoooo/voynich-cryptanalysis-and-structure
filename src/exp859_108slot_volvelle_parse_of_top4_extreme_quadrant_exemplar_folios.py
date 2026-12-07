#!/usr/bin/env python3
"""
Exp859 (Core Bet — Track A + Track B): Full 108-Slot Concentric Volvelle
Parse of the Top-4 Extreme Quadrant Exemplar Folios (f40r, f22v, f102r2,
f85r2) + Same-Leaf Partners (f40v, f102v2)
=============================================================================
Exp855 identified the extreme exemplar folios in each of the 4 orthogonal
D1 x D2 quadrants:
  - Q1 Dry+Compound:  f40r (and same-leaf f40v, Herbal_B/H2)
  - Q2 Dry+Raw:       f22v (Herbal_A/H1, D1=100.0%)
  - Q3 Wet+Compound:  f102r2 (and same-leaf f102v2, Pharma/H1)
  - Q4 Wet+Raw:       f85r2 (Q14/H2, D2=9.1%)

Here we parse EVERY SINGLE TOKEN on these 6 exemplar folios through the
single 108-slot (18x72x18) physical volvelle (trained strictly on ALL OTHER
folios — zero self-leakage!), measuring:
  1. Zero-shot Exact, <=Lev1, and +2-Part Compound reach (%).
  2. 68-Slot Invariant Core token share (%).
  3. Dominant Ring-1 prefixes, Ring-2 stems, and Ring-3 suffixes per folio.
  4. Within-folio R3(t)->R1(t+1) seam PMI compliance vs 200x shuffled lines.
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings

TARGETS = [
    ("Q1_Dry_Compound", "f40r"),
    ("Q1_SameLeaf_Partner", "f40v"),
    ("Q2_Dry_Raw", "f22v"),
    ("Q3_Wet_Compound", "f102r2"),
    ("Q3_SameLeaf_Partner", "f102v2"),
    ("Q4_Wet_Raw", "f85r2"),
]


def run_exp859() -> dict:
    print("=== Exp859 (Core Bet — Track A+B): Zero-Shot 108-Slot Volvelle Parse of 6 Quadrant Exemplar Folios ===")
    r842 = json.loads((ROOT / "results/exp842_ring_by_ring_h1_h2_h3_k108_volvelle_slot_overlap.json").read_text(encoding="utf-8"))
    c_r1 = set(r842["rings"]["R1"]["core3_slots"])
    c_r2 = set(r842["rings"]["R2"]["core3_slots"])
    c_r3 = set(r842["rings"]["R3"]["core3_slots"])
    core_gv = {p + st + s for p in c_r1 for st in c_r2 for s in c_r3}

    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    target_set = {f for _, f in TARGETS}

    # Train 108-slot wheel & R3->R1 seam PMI strictly EXCLUDING all 6 target folios (zero self-leakage!)
    train_ws = [t.word for r in lines if r.folio not in target_set for t in r.tokens]
    r1_list, r2_list, r3_list, gv = extract_volvelle_108(train_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_list if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_list if s], key=len, reverse=True)
    left_p = {p + st for p in r1_list for st in r2_list if len(p + st) >= 2}
    right_p = {st + s for st in r2_list for s in r3_list if len(st + s) >= 2}
    alpha_str = "".join(sorted({c for w in train_ws for c in w}))

    # Seam PMI on training lines
    tr_pair, tr_r3, tr_r1, tr_n = Counter(), Counter(), Counter(), 0
    for r in lines:
        if r.folio in target_set or r.locus_class != "P" or len(r.tokens) < 2:
            continue
        ts = [strip_with_rings(t.word, r1_s, r3_s) for t in r.tokens]
        for j in range(len(ts) - 1):
            tr_pair[(ts[j][2], ts[j + 1][0])] += 1
            tr_r3[ts[j][2]] += 1
            tr_r1[ts[j + 1][0]] += 1
            tr_n += 1

    def seam_pmi(s_cur: str, p_nxt: str) -> float:
        exp = (tr_r3[s_cur] * tr_r1[p_nxt]) / max(tr_n, 1)
        return math.log2((tr_pair[(s_cur, p_nxt)] + 0.5) / (exp + 0.5))

    def is_2part(w: str) -> bool:
        for i in range(2, len(w) - 1):
            a, b = w[:i], w[i:]
            if (a in gv and b in gv) or (a in left_p and b in right_p):
                return True
        return False

    rng = np.random.default_rng(859)
    folio_reports = {}
    for q_lbl, fol in TARGETS:
        flines = [r for r in lines if r.folio == fol and r.tokens]
        ws = [t.word for r in flines for t in r.tokens]
        n = max(len(ws), 1)
        ex_n = sum(1 for w in ws if w in gv)
        l1_n = sum(1 for w in ws if w not in gv and has_lev1_in_set(w, gv, alpha_str))
        c2_n = sum(1 for w in ws if w not in gv and not has_lev1_in_set(w, gv, alpha_str) and is_2part(w))
        unexp = [w for w in ws if w not in gv and not has_lev1_in_set(w, gv, alpha_str) and not is_2part(w)]
        core_n = sum(1 for w in ws if w in core_gv)

        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        ok = sum(1 for w in ws if w.startswith("ok") and len(w) >= 3)
        ot = sum(1 for w in ws if w.startswith("ot") and len(w) >= 3)

        c1, c2, c3 = Counter(), Counter(), Counter()
        for w in ws:
            p, st, s = strip_with_rings(w, r1_s, r3_s)
            c1[p or "<bare>"] += 1
            c2[st] += 1
            c3[s or "<bare>"] += 1

        # Within-folio seam PMI vs 200x within-line word shuffle
        line_triples = [[strip_with_rings(t.word, r1_s, r3_s) for t in r.tokens] for r in flines if len(r.tokens) >= 2]
        obs_scores = [seam_pmi(lt[j][2], lt[j + 1][0]) for lt in line_triples for j in range(len(lt) - 1)]
        obs_m = float(np.mean(obs_scores)) if obs_scores else 0.0
        null_ms = []
        for _ in range(200):
            sc = []
            for lt in line_triples:
                perm = [lt[i] for i in rng.permutation(len(lt))]
                for j in range(len(perm) - 1):
                    sc.append(seam_pmi(perm[j][2], perm[j + 1][0]))
            null_ms.append(float(np.mean(sc)) if sc else 0.0)
        z_seam = (obs_m - float(np.mean(null_ms))) / (float(np.std(null_ms)) + 1e-9)

        rep = {
            "quadrant_role": q_lbl,
            "folio": fol,
            "scribe": f"H{meta.get(fol, {}).get('H', '?')}",
            "quire": str(meta.get(fol, {}).get("Q", "?")),
            "n_tok": len(ws),
            "d1_pct": round(100.0 * va / max(va + ve, 1), 1),
            "d2_pct": round(100.0 * ok / max(ok + ot, 1), 1),
            "exact_pct": round(100.0 * ex_n / n, 1),
            "lev1_pct": round(100.0 * (ex_n + l1_n) / n, 1),
            "with_2part_pct": round(100.0 * (ex_n + l1_n + c2_n) / n, 1),
            "core68_exact_pct": round(100.0 * core_n / n, 1),
            "n_unexplained": len(unexp),
            "unexplained_words": unexp[:8],
            "top3_r1": [k for k, _ in c1.most_common(3)],
            "top3_r2": [k for k, _ in c2.most_common(3)],
            "top3_r3": [k for k, _ in c3.most_common(3)],
            "seam_pmi_mean": round(obs_m, 3),
            "seam_pmi_z": round(float(z_seam), 2),
        }
        folio_reports[fol] = rep
        print(
            f"  [{fol:6s} {q_lbl:19s}] n={len(ws):3d} | D1={rep['d1_pct']:5.1f}% D2={rep['d2_pct']:5.1f}% | "
            f"<=L1={rep['lev1_pct']:5.1f}% +2P={rep['with_2part_pct']:5.1f}% (unexp={len(unexp)}) | Seam z={z_seam:+.2f}"
        )

    mean_2p = round(float(np.mean([v["with_2part_pct"] for v in folio_reports.values()])), 2)
    mean_l1 = round(float(np.mean([v["lev1_pct"] for v in folio_reports.values()])), 2)
    n_seam_pos = sum(1 for v in folio_reports.values() if v["seam_pmi_z"] > 0)
    print(f"  Zero-Shot 6-Folio Summary: Mean <=L1={mean_l1:.2f}% | Mean +2-Part={mean_2p:.2f}% | Positive Seam z={n_seam_pos}/6")

    res = {
        "experiment": "Exp859_108Slot_Volvelle_Parse_of_Top4_Extreme_Quadrant_Exemplar_Folios",
        "folio_reports": folio_reports,
        "summary": {
            "mean_zeroshot_lev1_pct": mean_l1,
            "mean_zeroshot_with_2part_pct": mean_2p,
            "n_folios_positive_seam_z": n_seam_pos,
            "historical_plaintext_words_claimed": 0,
        },
    }
    out_p = ROOT / "results/exp859_108slot_volvelle_parse_of_top4_extreme_quadrant_exemplar_folios.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp859()
