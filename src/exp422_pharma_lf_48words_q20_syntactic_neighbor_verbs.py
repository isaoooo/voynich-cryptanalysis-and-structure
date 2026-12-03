#!/usr/bin/env python3
"""
Exp422: Q20 Syntactic Context (Left & Right Neighbors) of the 48 Pharma Plant-Part (Lf)
Words Inside Quire-20 Recipes (With Blind Odd -> Even Replication).

Following Exp421's discovery that 39.3% (48/122) of Pharma plant-part labels (Lf) reappear
in Q20 recipes at mid-to-late paragraph positions (p=6.11e-6), tests:
  1. Which exact Q20 words and 5-dial features immediately precede (left neighbor w_{t-1})
     and immediately follow (right neighbor w_{t+1}) Lf words vs non-Lf background words?
  2. Fisher Exact attraction/repulsion tests for key Q20 procedural markers (-edy, qo-,
     ch-/sh-, daiin, ol, or, ar).
  3. Blind Odd -> Even folio replication (Spearman r) of the 5-dial Left & Right neighbor
     enrichment profile around Lf words!
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp422_pharma_lf_48words_q20_syntactic_neighbor_verbs.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp422() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    q20_lines = []
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif 103 <= fn <= 116 and "P" in lt:
            q20_lines.append((fn % 2 == 1, ws))

    # Collect left & right neighbors (within-line) for Lf vs Background in All, Odd, Even
    left_lf, left_bg = Counter(), Counter()
    right_lf, right_bg = Counter(), Counter()
    left_feat_odd_lf, left_feat_odd_bg = Counter(), Counter()
    left_feat_even_lf, left_feat_even_bg = Counter(), Counter()
    right_feat_odd_lf, right_feat_odd_bg = Counter(), Counter()
    right_feat_even_lf, right_feat_even_bg = Counter(), Counter()

    def _feats(w: str) -> list[str]:
        p, g, v, rf, s = _extract_5slots(w, sub_map)
        return [f"P:{p}", f"G:{g}", f"V:{v}", f"S:{s}"]

    for is_odd, ws in q20_lines:
        for i, w in enumerate(ws):
            is_lf = w in lf_set
            if i > 0:
                lw = ws[i - 1]
                (left_lf if is_lf else left_bg)[lw] += 1
                for ft in _feats(lw):
                    if is_odd:
                        (left_feat_odd_lf if is_lf else left_feat_odd_bg)[ft] += 1
                    else:
                        (left_feat_even_lf if is_lf else left_feat_even_bg)[ft] += 1
            if i + 1 < len(ws):
                rw = ws[i + 1]
                (right_lf if is_lf else right_bg)[rw] += 1
                for ft in _feats(rw):
                    if is_odd:
                        (right_feat_odd_lf if is_lf else right_feat_odd_bg)[ft] += 1
                    else:
                        (right_feat_even_lf if is_lf else right_feat_even_bg)[ft] += 1

    # Helper for Fisher Exact enrichment of specific neighbor features
    def _feature_table(c_lf: Counter, c_bg: Counter) -> list[dict]:
        tot_lf = sum(c_lf.values())
        tot_bg = sum(c_bg.values())
        all_keys = sorted(set(c_lf.keys()) | set(c_bg.keys()))
        rows = []
        for k in all_keys:
            a = c_lf[k]
            b = tot_lf - a
            c = c_bg[k]
            d = tot_bg - c
            if a + c < 30:
                continue
            or_v, pv = fisher_exact([[a, b], [c, d]])
            rows.append({
                "feature": k,
                "lf_count": a,
                "lf_rate_pct": round(a / max(tot_lf, 1) * 100.0, 2),
                "bg_rate_pct": round(c / max(tot_bg, 1) * 100.0, 2),
                "odds_ratio": round(float(or_v), 3),
                "fisher_p": float(f"{pv:.3e}"),
            })
        rows.sort(key=lambda x: x["fisher_p"])
        return rows

    left_feat_all_lf = left_feat_odd_lf + left_feat_even_lf
    left_feat_all_bg = left_feat_odd_bg + left_feat_even_bg
    right_feat_all_lf = right_feat_odd_lf + right_feat_even_lf
    right_feat_all_bg = right_feat_odd_bg + right_feat_even_bg

    left_feats_ranked = _feature_table(left_feat_all_lf, left_feat_all_bg)
    right_feats_ranked = _feature_table(right_feat_all_lf, right_feat_all_bg)

    # Blind Odd -> Even replication of log-OR profile across shared 5-dial neighbor features
    def _odd_even_rep(olf, obg, elf, ebg) -> dict:
        keys = [k for k in (set(olf) | set(obg)) if (olf[k] + obg[k] >= 20 and elf[k] + ebg[k] >= 20)]
        t_olf, t_obg = sum(olf.values()), sum(obg.values())
        t_elf, t_ebg = sum(elf.values()), sum(ebg.values())
        o_vec, e_vec = [], []
        for k in keys:
            o_lr = math.log((olf[k] + 0.5) / (t_olf + 1.0)) - math.log((obg[k] + 0.5) / (t_obg + 1.0))
            e_lr = math.log((elf[k] + 0.5) / (t_elf + 1.0)) - math.log((ebg[k] + 0.5) / (t_ebg + 1.0))
            o_vec.append(o_lr); e_vec.append(e_lr)
        r, p = spearmanr(o_vec, e_vec)
        return {"n_features": len(keys), "spearman_r": round(float(r), 4), "p_value": float(f"{p:.3e}")}

    rep_left = _odd_even_rep(left_feat_odd_lf, left_feat_odd_bg, left_feat_even_lf, left_feat_even_bg)
    rep_right = _odd_even_rep(right_feat_odd_lf, right_feat_odd_bg, right_feat_even_lf, right_feat_even_bg)

    # Top exact words preceding/following Lf
    top_left_words = [{"word": w, "count": c} for w, c in left_lf.most_common(10)]
    top_right_words = [{"word": w, "count": c} for w, c in right_lf.most_common(10)]

    result = {
        "experiment": "Exp422",
        "n_lf_left_contexts_q20": sum(left_lf.values()),
        "n_lf_right_contexts_q20": sum(right_lf.values()),
        "blind_odd_even_replication": {
            "left_neighbor_5dial_profile": rep_left,
            "right_neighbor_5dial_profile": rep_right,
        },
        "top8_left_neighbor_5dial_shifts": left_feats_ranked[:8],
        "top8_right_neighbor_5dial_shifts": right_feats_ranked[:8],
        "top10_exact_left_words_before_Lf": top_left_words,
        "top10_exact_right_words_after_Lf": top_right_words,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp422 (Pharma Lf 48-Word Q20 Syntactic Neighbor Context) saved to {OUT_JSON}")
    print(f"  Blind Odd->Even Rep : Left r={rep_left['spearman_r']:+.4f} (p={rep_left['p_value']:.3e}) | Right r={rep_right['spearman_r']:+.4f} (p={rep_right['p_value']:.3e})")
    print(f"  Top-3 Left shifts   : {[(x['feature'], x['odds_ratio'], x['fisher_p']) for x in left_feats_ranked[:3]]}")
    print(f"  Top-3 Right shifts  : {[(x['feature'], x['odds_ratio'], x['fisher_p']) for x in right_feats_ranked[:3]]}")
    return result


if __name__ == "__main__":
    run_exp422()
