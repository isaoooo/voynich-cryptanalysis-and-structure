#!/usr/bin/env python3
"""
Exp891 ([Hole L2-3 Balneo]): Balneo (f75r-f84v) Physical Figure/Label Counts
& Same-Folio Label (@Ln Nymphs / @Lt Tubes) -> Prose Stem Bridge Audit
=============================================================================
Previously untouched Hole L2-3 in Balneo (20 folios, f75r-f84v):
  1. Same-Folio Label (@Ln/@Lt) -> Prose (@P0) stem matching (exact same
     1,000x folio permutation test as Pharma Exp884): All Stems vs Drop Top-20
     content stems. Does Balneo share local rare stems between its nymph/tube
     labels and the prose on the SAME folio, or is it NULL unlike Pharma?
  2. Physical Illustration Complexity (n_Ln nymph labels, n_Lt tube labels,
     n_paragraphs) vs Folio-Level Prose Variables (D1 V:a%, D2 ok-%, -edy%,
     -ain%, mean_word_len) across all 20 Balneo folios (Spearman + BH-FDR).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp870_870exp_milestone_label_vs_prose_108slot_sector_specialization import bh_fdr


def run_exp891() -> dict:
    print("=== Exp891 ([Hole L2-3 Balneo]): Balneo Figure/Label Counts & Same-Folio Label->Prose Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def get_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(get_stem(w) for w in all_ws)
    top20 = {s for s, _ in stem_freq.most_common(20)}

    bal_fols = sorted({r.folio for r in lines if r.section == "B"})
    by_fol = {f: {"Ln": [], "Lt": [], "P": [], "n_para": 0} for f in bal_fols}

    for r in lines:
        if r.section != "B" or not r.tokens:
            continue
        lc = re.sub(r"^[@+*=~&]+", "", r.locus_type)
        ws = [t.word for t in r.tokens]
        if r.locus_class == "L" and lc == "Ln":
            by_fol[r.folio]["Ln"].extend(ws)
        elif r.locus_class == "L" and lc == "Lt":
            by_fol[r.folio]["Lt"].extend(ws)
        elif r.locus_class == "P":
            by_fol[r.folio]["P"].extend(ws)
            if r.locus_type.startswith("@"):
                by_fol[r.folio]["n_para"] += 1

    # 1. Same-Folio Label -> Prose stem bridge on Balneo folios with labels
    lab_fols = [f for f in bal_fols if (by_fol[f]["Ln"] or by_fol[f]["Lt"]) and by_fol[f]["P"]]
    print(f"  Balneo folios: {len(bal_fols)} total, {len(lab_fols)} with @Ln/@Lt labels.")

    rng = np.random.default_rng(891)

    def eval_bal_bridge(drop_set: set[str], label: str) -> dict:
        ll = [[get_stem(w) for w in (by_fol[f]["Ln"] + by_fol[f]["Lt"]) if get_stem(w) not in drop_set] for f in lab_fols]
        ps = [{get_stem(w) for w in by_fol[f]["P"] if get_stem(w) not in drop_set} for f in lab_fols]

        def score(perm):
            h = t = 0
            for i, pj in enumerate(perm):
                for st in ll[i]:
                    t += 1
                    if st in ps[pj]:
                        h += 1
            return 100.0 * h / max(t, 1), t

        n = len(lab_fols)
        obs, n_tok = score(list(range(n)))
        nulls = [score(rng.permutation(n).tolist())[0] for _ in range(1000)]
        mu = float(np.mean(nulls))
        sd = max(float(np.std(nulls)), 1e-6)
        z = (obs - mu) / sd
        p = (sum(1 for v in nulls if v >= obs) + 1) / 1001.0
        print(f"  [Bridge {label:12s} n={n_tok:3d}] SameFolio: {obs:5.2f}% vs Null {mu:5.2f}% ({obs-mu:+5.2f}pp, z={z:+5.2f}, p={p:.4f})")
        return {"n_label_tokens": n_tok, "obs_pct": round(obs, 2), "null_pct": round(mu, 2), "excess_pp": round(obs - mu, 2), "z": round(z, 2), "p": round(p, 5)}

    b_all = eval_bal_bridge(set(), "All_Stems")
    b_nt20 = eval_bal_bridge(top20, "Drop_Top20")

    # 2. 3 Layout/Figure Counts x 5 Prose Variables across all 20 Balneo folios (15 tests + BH-FDR)
    x_feats = {
        "n_Ln_nymphs": [len(by_fol[f]["Ln"]) for f in bal_fols],
        "n_Lt_tubes": [len(by_fol[f]["Lt"]) for f in bal_fols],
        "n_paragraphs": [by_fol[f]["n_para"] for f in bal_fols],
    }

    y_feats = {"d1_va_pct": [], "d2_ok_pct": [], "edy_pct": [], "ain_ratio": [], "mean_len": []}
    for f in bal_fols:
        ws = by_fol[f]["P"]
        n = max(len(ws), 1)
        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        ok = sum(1 for w in ws if w.startswith("ok") and len(w) >= 3)
        ot = sum(1 for w in ws if w.startswith("ot") and len(w) >= 3)
        edy = sum(1 for w in ws if w.endswith("edy"))
        aiin = sum(1 for w in ws if w.endswith("aiin"))
        ain = sum(1 for w in ws if w.endswith("ain") and not w.endswith("aiin"))
        y_feats["d1_va_pct"].append(100.0 * va / max(va + ve, 1))
        y_feats["d2_ok_pct"].append(100.0 * ok / max(ok + ot, 1))
        y_feats["edy_pct"].append(100.0 * edy / n)
        y_feats["ain_ratio"].append(100.0 * aiin / max(aiin + ain, 1))
        y_feats["mean_len"].append(float(np.mean([len(w) for w in ws])) if ws else 0.0)

    corr_rows = []
    pvals = []
    for xn, xv in x_feats.items():
        for yn, yv in y_feats.items():
            if len(set(xv)) < 2 or len(set(yv)) < 2:
                rv, pv = 0.0, 1.0
            else:
                res = spearmanr(xv, yv)
                rv, pv = float(res.statistic), float(res.pvalue)
            pvals.append(pv)
            corr_rows.append({"x": xn, "y": yn, "r": round(rv, 4), "p": round(pv, 5)})

    qs = bh_fdr(pvals)
    n_fdr = 0
    for row, qv in zip(corr_rows, qs):
        row["q_bh"] = round(qv, 5)
        if qv < 0.05:
            n_fdr += 1
    corr_rows.sort(key=lambda x: x["p"])
    print(f"  Balneo 3 Figure Counts x 5 Prose Vars (15 tests): {n_fdr}/15 survive BH-FDR < 0.05 (min q={min(qs):.4f})")
    for row in corr_rows[:5]:
        print(f"    {row['x']:14s} vs {row['y']:10s}: r={row['r']:+.4f}, p={row['p']:.4f}, q={row['q_bh']:.4f}")

    out = {
        "experiment": "Exp891_Balneo_f75_f84_Physical_Figure_Counts_and_Label_to_Prose_Audit",
        "n_balneo_folios": len(bal_fols),
        "n_labeled_folios": len(lab_fols),
        "same_folio_bridge": {"all_stems": b_all, "drop_top20": b_nt20},
        "n_figure_x_prose_fdr_survivors": n_fdr,
        "min_q_bh": round(min(qs), 5),
        "top_correlations": corr_rows[:8],
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp891_balneo_f75_f84_physical_figure_counts_and_label_to_prose_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp891()
