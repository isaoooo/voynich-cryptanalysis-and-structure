#!/usr/bin/env python3
"""
Exp582: Full 12-Feature Top-to-Bottom Co-Variation Scan on Verso vs Recto Pages (Q20 & Balneo).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (determining whether Exp578's cross-scribe Verso sawtooth r~-0.45 is specific
    to -edy -> -ey OR part of a broader page-layout/word-length/prefix shift).
  - Exp578 proved BOTH Q20 Verso (Scribe 3, r=-0.460, p=1.2e-6) and Balneo Verso (Scribe 2,
    r=-0.439, p=0.0029) drop in -edy/(edy+ey) from top to bottom of the page, resetting upward
    across facing openings (p=0.036).

Tests on Q20 + Balneo multi-paragraph folios (folio-centered, Verso vs Recto):
  Scan 12 structural features from Top -> Bottom of Verso pages (and compare with Recto pages):
    - Suffixes: -edy%, -ey%, -ol%, -or%, -in%, -y%
    - Prefixes: qo-%, ch/sh%, ok/ot%
    - Layout: mean word length, mean line length (words/line), paragraph length (lines)
  Apply BH-FDR across all 12 Verso tests and check Q20 vs Balneo directional agreement.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS

OUT_JSON = ROOT / "results" / "exp582_verso_sawtooth_full_feature_covary_scan_q20_and_balneo.json"
FEATURES = [
    "edy_pct", "ey_pct", "ol_pct", "or_pct", "in_pct", "y_pct",
    "qo_pct", "chsh_pct", "okot_pct",
    "mean_word_len", "mean_line_len", "para_n_lines",
]


def _suf(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s
    return "other"


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.zeros(m)
    prev = 1.0
    for rank_rev, idx in enumerate(reversed(order)):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def run_exp582() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    paras_by_fol = defaultdict(list)
    fol_meta = {}
    cur, cur_fol, cur_sec = [], None, ""
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 2 and cur_sec in ("S", "B"):
                paras_by_fol[cur_fol].append(cur)
            cur, cur_fol, cur_sec = [], ln.folio, ln.section
            fol_meta[cur_fol] = {
                "sec": "Q20" if ln.section == "S" else ("Balneo" if ln.section == "B" else "Other"),
                "side": "r" if cur_fol.endswith("r") else ("v" if cur_fol.endswith("v") else "o"),
            }
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 2 and cur_sec in ("S", "B"):
        paras_by_fol[cur_fol].append(cur)

    recs = []
    for fol, plist in sorted(paras_by_fol.items()):
        if len(plist) < 2:
            continue
        meta = fol_meta[fol]
        raw_p = []
        for pidx, pl in enumerate(plist):
            bd = [w for ln_ in pl[1:] for w in ln_]
            if len(bd) < 6:
                continue
            n = len(bd)
            sufs = [_suf(w) for w in bd]
            feats = {
                "edy_pct": 100.0 * sum(1 for s in sufs if s == "edy") / n,
                "ey_pct": 100.0 * sum(1 for s in sufs if s == "ey") / n,
                "ol_pct": 100.0 * sum(1 for s in sufs if s == "ol") / n,
                "or_pct": 100.0 * sum(1 for s in sufs if s == "or") / n,
                "in_pct": 100.0 * sum(1 for s in sufs if s == "in") / n,
                "y_pct": 100.0 * sum(1 for s in sufs if s == "y") / n,
                "qo_pct": 100.0 * sum(1 for w in bd if w.startswith("qo")) / n,
                "chsh_pct": 100.0 * sum(1 for w in bd if w.startswith("ch") or w.startswith("sh")) / n,
                "okot_pct": 100.0 * sum(1 for w in bd if w.startswith("ok") or w.startswith("ot")) / n,
                "mean_word_len": float(np.mean([len(w) for w in bd])),
                "mean_line_len": float(np.mean([len(ln_) for ln_ in pl[1:]])),
                "para_n_lines": float(len(pl)),
            }
            raw_p.append({"fol": fol, **meta, "vpos": pidx / max(len(plist) - 1, 1), "feats": feats})
        if len(raw_p) < 2:
            continue
        for f in FEATURES:
            fm = float(np.mean([p["feats"][f] for p in raw_p]))
            for p in raw_p:
                p.setdefault("cfeats", {})[f] = p["feats"][f] - fm
        recs.extend(raw_p)

    verso = [r for r in recs if r["side"] == "v"]
    recto = [r for r in recs if r["side"] == "r"]
    v_q20 = [r for r in verso if r["sec"] == "Q20"]
    v_bal = [r for r in verso if r["sec"] == "Balneo"]

    scan = []
    vp_list = []
    for f in FEATURES:
        rv, pv = spearmanr([r["vpos"] for r in verso], [r["cfeats"][f] for r in verso])
        rr, pr = spearmanr([r["vpos"] for r in recto], [r["cfeats"][f] for r in recto])
        rq, pq = spearmanr([r["vpos"] for r in v_q20], [r["cfeats"][f] for r in v_q20])
        rb, pb = spearmanr([r["vpos"] for r in v_bal], [r["cfeats"][f] for r in v_bal])
        vp_list.append(float(pv))
        scan.append({
            "feature": f,
            "verso_r": round(float(rv), 4), "verso_p": float(f"{pv:.3e}"),
            "recto_r": round(float(rr), 4), "recto_p": float(f"{pr:.3e}"),
            "q20_verso_r": round(float(rq), 4), "balneo_verso_r": round(float(rb), 4),
        })
    qs = _bh_fdr(vp_list)
    for row, q in zip(scan, qs):
        row["verso_bh_q"] = round(q, 5)
    scan.sort(key=lambda x: x["verso_p"])

    # Cross-section Q20 vs Balneo Verso 12-feature profile agreement
    r_qb, p_qb = spearmanr([x["q20_verso_r"] for x in scan], [x["balneo_verso_r"] for x in scan])
    n_fdr = sum(1 for x in scan if x["verso_bh_q"] < 0.05)

    out = {
        "experiment": "Exp582: Full 12-Feature Top-to-Bottom Co-Variation Scan on Verso vs Recto Pages (Q20 & Balneo)",
        "n_verso_paras": len(verso),
        "n_recto_paras": len(recto),
        "n_features_surviving_verso_bh_fdr_005": n_fdr,
        "q20_vs_balneo_verso_12feat_spearman_r": round(float(r_qb), 4),
        "q20_vs_balneo_verso_12feat_p": float(f"{p_qb:.3e}"),
        "feature_scan_ranked": scan,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp582 (n_verso={len(verso)}, n_recto={len(recto)}): {n_fdr}/12 features survive Verso BH-FDR<0.05 | Q20<->Balneo 12-feat r={r_qb:+.4f} (p={p_qb:.2e})")
    for row in scan[:8]:
        print(f"  {row['feature']:14s}: Verso r={row['verso_r']:+.3f} (p={row['verso_p']:.2e}, q={row['verso_bh_q']:.4f}) | Recto r={row['recto_r']:+.3f} | Q20={row['q20_verso_r']:+.3f}, Bal={row['balneo_verso_r']:+.3f}")
    return out


if __name__ == "__main__":
    run_exp582()
