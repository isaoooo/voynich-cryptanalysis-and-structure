#!/usr/bin/env python3
"""
Exp331: Blind Cross-Section & Cross-Dialect Validation of Exp328's Herbal-A Root-vs-Canopy
Exact Slot Markers (ROOT_HEAVY: RF:t, G:t vs. CANOPY_HEAVY: RF:h, P:ch).

Zero-parameter, zero-refitting blind validation across THREE completely independent unseen domains:
  1. Test A — Zandbergen Archival Pharmaceutical Labels (@Lf):
     `f88r` ("# labelled roots") vs. `f89r2 + f89v2` ("# small, complete plants").
  2. Test B — Objective Scan 15 Pharmaceutical Tiers (`f88r, f99r, f99v, f100r, f100v`):
     Root-Dominant Tiers (`green / (green + root) < 0.25`) vs. Green-Leafy Tiers (`>= 0.25`),
     plus continuous Spearman correlation across all tiers with `n_lf >= 3`.
  3. Test C — Unseen Currier-B Herbal-B (`n ~ 26` folios, Scribes 2 & 3, different dialect!):
     Tests whether the frozen Scribe-1 Herbal-A Root-vs-Canopy Score
     `score_rc = RF:t + G:t - RF:h - P:ch` correlates positively with `vertical_paint_centroid`
     and `root_to_canopy_ratio` on Currier-B Herbal-B folios!
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp61_pharma_jar_plant_cooccurrence_and_scans import _extract_pharma_folios_and_rows
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp331_herbal_t_root_markers_blind_pharma_lf_cross_validation.json"


def _token_rc_metrics(ws: list[str], sub_map: dict) -> dict:
    n = max(1, len(ws))
    c = defaultdict(int)
    any_t = 0
    any_canopy = 0
    scores = []
    for w in ws:
        fts = set(_extract_5slots(w, sub_map))
        for k in ("RF:t", "G:t", "RF:h", "P:ch", "V:o", "V:a", "V:e"):
            if k in fts:
                c[k] += 1
        ht = int(("RF:t" in fts) or ("G:t" in fts))
        hc = int(("RF:h" in fts) or ("P:ch" in fts))
        any_t += ht
        any_canopy += hc
        scores.append(int("RF:t" in fts) + int("G:t" in fts) - int("RF:h" in fts) - int("P:ch" in fts))
    return {
        "n_tokens": len(ws),
        "RF_t_pct": round(100.0 * c["RF:t"] / n, 2),
        "G_t_pct": round(100.0 * c["G:t"] / n, 2),
        "any_t_pct": round(100.0 * any_t / n, 2),
        "RF_h_pct": round(100.0 * c["RF:h"] / n, 2),
        "P_ch_pct": round(100.0 * c["P:ch"] / n, 2),
        "any_canopy_pct": round(100.0 * any_canopy / n, 2),
        "mean_rc_score": round(float(np.mean(scores)) if scores else 0.0, 4),
        "counts": {
            "RF:t": c["RF:t"],
            "G:t": c["G:t"],
            "any_t": any_t,
            "RF:h": c["RF:h"],
            "P:ch": c["P:ch"],
            "any_canopy": any_canopy,
        },
        "scores": scores,
    }


def _contrast(name_root: str, ws_root: list[str], name_leaf: str, ws_leaf: list[str], sub_map: dict) -> dict:
    mr = _token_rc_metrics(ws_root, sub_map)
    ml = _token_rc_metrics(ws_leaf, sub_map)
    feats = {}
    for k in ("RF:t", "G:t", "any_t", "RF:h", "P:ch", "any_canopy"):
        nr, nl = mr["counts"][k], ml["counts"][k]
        or_val, fp = fisher_exact([[nr, mr["n_tokens"] - nr], [nl, ml["n_tokens"] - nl]])
        feats[k] = {
            f"{name_root}_pct": round(100.0 * nr / max(1, mr["n_tokens"]), 2),
            f"{name_leaf}_pct": round(100.0 * nl / max(1, ml["n_tokens"]), 2),
            "diff_pp": round(100.0 * (nr / max(1, mr["n_tokens"]) - nl / max(1, ml["n_tokens"])), 2),
            "odds_ratio": round(float(or_val), 3) if np.isfinite(or_val) else 999.0,
            "fisher_p": float(fp),
        }
    _, mw_p_one = mannwhitneyu(mr["scores"], ml["scores"], alternative="greater")
    _, mw_p_two = mannwhitneyu(mr["scores"], ml["scores"], alternative="two-sided")
    return {
        f"{name_root}_n": mr["n_tokens"],
        f"{name_leaf}_n": ml["n_tokens"],
        f"{name_root}_mean_rc_score": mr["mean_rc_score"],
        f"{name_leaf}_mean_rc_score": ml["mean_rc_score"],
        "score_diff_root_minus_leaf": round(mr["mean_rc_score"] - ml["mean_rc_score"], 4),
        "mw_p_one_sided_root_gt_leaf": float(mw_p_one),
        "mw_p_two_sided": float(mw_p_two),
        "per_feature": feats,
    }


def run_exp331() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    f_recs = _extract_pharma_folios_and_rows()
    rec_by_fol = {r["folio"]: r for r in f_recs}

    # Test A: Zandbergen archival # labelled roots (f88r) vs # small, complete plants (f89r2 + f89v2)
    ws_f88r = rec_by_fol["f88r"]["lf_words"] if "f88r" in rec_by_fol else []
    ws_complete = []
    for fol in ("f89r2", "f89v2"):
        if fol in rec_by_fol:
            ws_complete.extend(rec_by_fol[fol]["lf_words"])
    test_a = _contrast("f88r_roots", ws_f88r, "f89_complete_plants", ws_complete, sub_map)

    # Test B: Objective 15 Scan Tiers (f88r, f99r, f99v, f100r, f100v)
    root_tier_ws, leafy_tier_ws = [], []
    tier_green, tier_score, tier_anyt = [], [], []
    for fol in ("f88r", "f99r", "f99v", "f100r", "f100v"):
        v_tiers = vis_db["folios"].get(fol, {}).get("pharma_tiers", [])
        t_recs = rec_by_fol.get(fol, {}).get("tiers", [])
        for tidx, vt in enumerate(v_tiers):
            tr = t_recs[tidx] if tidx < len(t_recs) else {"lf": []}
            g_share = float(vt["plant_green_over_green_plus_root"])
            if g_share < 0.25:
                root_tier_ws.extend(tr["lf"])
            else:
                leafy_tier_ws.extend(tr["lf"])
            if len(tr["lf"]) >= 3:
                m = _token_rc_metrics(tr["lf"], sub_map)
                tier_green.append(g_share)
                tier_score.append(m["mean_rc_score"])
                tier_anyt.append(m["any_t_pct"])

    test_b = _contrast("root_dominant_tiers", root_tier_ws, "green_leafy_tiers", leafy_tier_ws, sub_map)
    r_tg, p_tg = spearmanr(tier_green, tier_score)
    r_at, p_at = spearmanr(tier_green, tier_anyt)
    test_b["continuous_tier_spearman"] = {
        "n_tiers_ge3_lf": len(tier_green),
        "green_share_vs_rc_score_r": round(float(r_tg), 4),
        "green_share_vs_rc_score_p": float(p_tg),
        "green_share_vs_any_t_r": round(float(r_at), 4),
        "green_share_vs_any_t_p": float(p_at),
    }

    # Test C: Unseen Currier-B Herbal-B folios (different dialect & Scribes 2/3!)
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    hb_words = defaultdict(list)
    for ln in lines_obj:
        if ln.section == "H" and str(ln.language) == "B" and "P" in str(ln.locus_type or ""):
            hb_words[ln.folio].extend(t.word for t in ln.tokens)

    v_folios = vis_db.get("folios", {})
    hb_folios = sorted(f for f in hb_words if f in v_folios and len(hb_words[f]) >= 20)
    hb_scores, hb_anyt, hb_rft, hb_gt, hb_vert, hb_rc = [], [], [], [], [], []
    for f in hb_folios:
        m = _token_rc_metrics(hb_words[f], sub_map)
        f16 = v_folios[f]["features_16d"]
        hb_scores.append(m["mean_rc_score"])
        hb_anyt.append(m["any_t_pct"])
        hb_rft.append(m["RF_t_pct"])
        hb_gt.append(m["G_t_pct"])
        hb_vert.append(float(f16["vertical_paint_centroid"]))
        hb_rc.append(float(f16["root_to_canopy_ratio"]))

    def _sp(a, b):
        r, p = spearmanr(a, b)
        return {"spearman_r": round(float(r), 4), "p": float(p)}

    test_c = {
        "n_herbalB_folios": len(hb_folios),
        "rc_score_vs_vert_centroid": _sp(hb_scores, hb_vert),
        "rc_score_vs_root_to_canopy": _sp(hb_scores, hb_rc),
        "any_t_vs_vert_centroid": _sp(hb_anyt, hb_vert),
        "any_t_vs_root_to_canopy": _sp(hb_anyt, hb_rc),
        "RF_t_vs_vert_centroid": _sp(hb_rft, hb_vert),
        "G_t_vs_root_to_canopy": _sp(hb_gt, hb_rc),
    }

    out = {
        "experiment": "Exp331_Herbal_t_Root_Markers_Blind_Pharma_Lf_And_HerbalB_Cross_Validation",
        "testA_zandbergen_f88r_roots_vs_f89_complete_plants": test_a,
        "testB_objective_15_pharma_scan_tiers": test_b,
        "testC_unseen_currierB_herbalB_folios": test_c,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print("\n=== TEST A: Pharma f88r (roots) vs f89r2+v2 (complete plants) ===")
    print(f"  n={test_a['f88r_roots_n']} vs {test_a['f89_complete_plants_n']} | rc_score={test_a['f88r_roots_mean_rc_score']:+.4f} vs {test_a['f89_complete_plants_mean_rc_score']:+.4f} (diff={test_a['score_diff_root_minus_leaf']:+.4f}, MW p1={test_a['mw_p_one_sided_root_gt_leaf']:.4f})")
    for k, v in test_a["per_feature"].items():
        print(f"    {k:10s}: roots={v['f88r_roots_pct']:5.1f}% vs plants={v['f89_complete_plants_pct']:5.1f}% (diff={v['diff_pp']:+5.1f}pp, p={v['fisher_p']:.4f})")
    print("\n=== TEST B: Objective 15 Pharma Scan Tiers (Root-Dom vs Green-Leafy) ===")
    print(f"  n={test_b['root_dominant_tiers_n']} vs {test_b['green_leafy_tiers_n']} | rc_score={test_b['root_dominant_tiers_mean_rc_score']:+.4f} vs {test_b['green_leafy_tiers_mean_rc_score']:+.4f} (diff={test_b['score_diff_root_minus_leaf']:+.4f}, MW p1={test_b['mw_p_one_sided_root_gt_leaf']:.4f})")
    for k, v in test_b["per_feature"].items():
        print(f"    {k:10s}: root_t={v['root_dominant_tiers_pct']:5.1f}% vs leafy_t={v['green_leafy_tiers_pct']:5.1f}% (diff={v['diff_pp']:+5.1f}pp, p={v['fisher_p']:.4f})")
    print(f"  Continuous tier Spearman (n={test_b['continuous_tier_spearman']['n_tiers_ge3_lf']}): green vs rc_score r={test_b['continuous_tier_spearman']['green_share_vs_rc_score_r']:+.4f} (p={test_b['continuous_tier_spearman']['green_share_vs_rc_score_p']:.4f})")
    print(f"\n=== TEST C: Unseen Currier-B Herbal-B (n={test_c['n_herbalB_folios']}) ===")
    for k, v in test_c.items():
        if isinstance(v, dict):
            print(f"    {k:28s}: r={v['spearman_r']:+.4f} (p={v['p']:.4f})")
    return out


if __name__ == "__main__":
    run_exp331()
