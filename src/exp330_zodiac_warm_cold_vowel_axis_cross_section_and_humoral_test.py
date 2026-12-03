#!/usr/bin/env python3
"""
Exp330: Cross-Section & Humoral Audit of Exp327's Zodiac Solar-Seasonal Vowel Dial
(V:a = Warm/Spring-Summer, peak mid-April, p = 1.97e-9 vs. V:e = Cold/Autumn-Winter, peak late Oct, p = 3.93e-12).

Tests whether the frozen Zodiac Warm-vs-Cold dial generalizes across the entire Voynich MS:
  1. All 8 Manuscript Sections (H_A, H_B, B Balneo, P Pharma, S Recipes, Z Zodiac, A Astro, C Cosmo):
     Computes exact V:a, V:e, V:o, S:edy, G:k rates and Warm-Cold Index (V:a - V:e).
     Tests medieval humoral prediction: does Balneo (water/baths = Cold/Wet) surge in V:e and drop in V:a?
  2. Strict Within-Currier-B Control (same dialect!):
     Compares Balneo (B) vs. Herbal-B (H_B) vs. Recipes (S) on V:a, V:e, and (V:a - V:e)
     with folio-level Mann-Whitney U + token-level Fisher exact tests.
  3. Within Scribe-1 Herbal-A (n = 87, Quire + Layout controlled):
     Tests whether folio-level (V:a - V:e) correlates with any 16D botanical visual features
     (color pigments, canopy/root geometry) with BH-FDR.
  4. Celestial Labels Placement: Where do Astronomical Stars (Ls) sit on the Zodiac Warm-Cold dial?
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
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp305_all_label_types_5slot_physical_taxonomy import _bh_fdr

OUT_JSON = ROOT / "results" / "exp330_zodiac_warm_cold_vowel_axis_cross_section_and_humoral_test.json"


def _resid(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def run_exp330() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Section-level & folio-level token extraction
    sec_tokens = defaultdict(list)
    folio_tokens = defaultdict(list)
    ls_tokens, lz_tokens = [], []

    for ln in lines_obj:
        m = fmeta.get(ln.folio, {})
        sec = m.get("I", "?")
        lang = m.get("L", "?")
        ltype = str(ln.locus_type or "")
        if sec == "H":
            skey = "H_A" if lang == "A" else ("H_B" if lang == "B" else "H_other")
        else:
            skey = sec
        ws = [t.word for t in ln.tokens]
        if "P" in ltype:
            sec_tokens[skey].extend(ws)
            folio_tokens[(skey, ln.folio)].extend(ws)
        elif sec in ("Z", "A", "C", "P"):
            sec_tokens[f"{skey}_labels"].extend(ws)
        if "Ls" in ltype:
            ls_tokens.extend(ws)
        elif "Lz" in ltype:
            lz_tokens.extend(ws)

    def _profile(ws: list[str]) -> dict:
        n = max(1, len(ws))
        c = defaultdict(int)
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                c[ft] += 1
        va = c["V:a"] / n
        ve = c["V:e"] / n
        vo = c["V:o"] / n
        vn = c["V:NONE"] / n
        sedy = c["S:edy"] / n
        gk = c["G:k"] / n
        return {
            "n_tokens": len(ws),
            "V_a_pct": round(va * 100.0, 2),
            "V_e_pct": round(ve * 100.0, 2),
            "V_o_pct": round(vo * 100.0, 2),
            "V_NONE_pct": round(vn * 100.0, 2),
            "S_edy_pct": round(sedy * 100.0, 2),
            "G_k_pct": round(gk * 100.0, 2),
            "warm_cold_index_a_minus_e_pp": round((va - ve) * 100.0, 2),
            "e_over_a_ratio": round(ve / max(va, 1e-6), 2),
            "n_Va": c["V:a"],
            "n_Ve": c["V:e"],
        }

    section_order = ["H_A", "P", "P_labels", "H_B", "S", "B", "Z_labels", "A_labels", "C_labels"]
    section_profiles = {}
    for sk in section_order:
        if len(sec_tokens[sk]) >= 30:
            section_profiles[sk] = _profile(sec_tokens[sk])

    celestial_comparison = {
        "Astro_Stars_Ls": _profile(ls_tokens),
        "Zodiac_Nymphs_Lz": _profile(lz_tokens),
    }

    # 2. Strict Within-Currier-B Control: Balneo (B) vs Herbal-B (H_B) vs Recipes (S)
    def _folio_idx_list(skey: str) -> list[tuple[str, float, float, float]]:
        out = []
        for (sk, fol), ws in sorted(folio_tokens.items()):
            if sk == skey and len(ws) >= 30:
                p = _profile(ws)
                out.append((fol, p["V_a_pct"], p["V_e_pct"], p["warm_cold_index_a_minus_e_pp"]))
        return out

    b_fols = _folio_idx_list("B")
    hb_fols = _folio_idx_list("H_B")
    s_fols = _folio_idx_list("S")
    ha_fols = _folio_idx_list("H_A")

    def _compare_groups(name1: str, g1: list, name2: str, g2: list, ws1: list, ws2: list) -> dict:
        v1 = [x[3] for x in g1]
        v2 = [x[3] for x in g2]
        u_stat, mw_p = mannwhitneyu(v1, v2, alternative="two-sided")
        p1, p2 = _profile(ws1), _profile(ws2)
        _, fp_e = fisher_exact([[p1["n_Ve"], p1["n_tokens"] - p1["n_Ve"]], [p2["n_Ve"], p2["n_tokens"] - p2["n_Ve"]]])
        _, fp_a = fisher_exact([[p1["n_Va"], p1["n_tokens"] - p1["n_Va"]], [p2["n_Va"], p2["n_tokens"] - p2["n_Va"]]])
        return {
            f"{name1}_n_folios": len(g1),
            f"{name2}_n_folios": len(g2),
            f"{name1}_mean_a_minus_e_pp": round(float(np.mean(v1)), 2),
            f"{name2}_mean_a_minus_e_pp": round(float(np.mean(v2)), 2),
            "diff_pp": round(float(np.mean(v1) - np.mean(v2)), 2),
            "folio_mw_p": float(mw_p),
            "token_Ve_fisher_p": float(fp_e),
            "token_Va_fisher_p": float(fp_a),
        }

    within_currier_b = {
        "Balneo_B_vs_Herbal_B": _compare_groups("B", b_fols, "H_B", hb_fols, sec_tokens["B"], sec_tokens["H_B"]),
        "Balneo_B_vs_Recipes_S": _compare_groups("B", b_fols, "S", s_fols, sec_tokens["B"], sec_tokens["S"]),
        "Herbal_B_vs_Recipes_S": _compare_groups("H_B", hb_fols, "S", s_fols, sec_tokens["H_B"], sec_tokens["S"]),
        "Balneo_B_vs_Herbal_A": _compare_groups("B", b_fols, "H_A", ha_fols, sec_tokens["B"], sec_tokens["H_A"]),
    }

    # 3. Within Scribe-1 Herbal-A (n = 87, Quire + Layout controlled): V:a - V:e vs 16D visual features
    vis_raw = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    vis_map = vis_raw.get("folios", {})
    s1_folios = sorted(
        fol for (sk, fol), ws in folio_tokens.items()
        if sk == "H_A" and fmeta.get(fol, {}).get("H") == "1" and fol in vis_map and len(ws) >= 20
    )
    sample_v = vis_map[s1_folios[0]]["features_16d"]
    vis_keys = sorted(sample_v.keys())

    # Build Quire + Layout design matrix
    quires = sorted({fmeta[f].get("Q", "?") for f in s1_folios})
    q2i = {q: i for i, q in enumerate(quires)}
    n_s1 = len(s1_folios)
    X_ctrl = np.zeros((n_s1, len(quires) + 2), dtype=float)
    y_wc = np.zeros(n_s1, dtype=float)
    y_va = np.zeros(n_s1, dtype=float)
    y_ve = np.zeros(n_s1, dtype=float)
    for i, f in enumerate(s1_folios):
        X_ctrl[i, q2i[fmeta[f].get("Q", "?")]] = 1.0
        ws = folio_tokens[("H_A", f)]
        p = _profile(ws)
        y_wc[i] = p["warm_cold_index_a_minus_e_pp"]
        y_va[i] = p["V_a_pct"]
        y_ve[i] = p["V_e_pct"]
        X_ctrl[i, len(quires)] = float(len(ws))
        X_ctrl[i, len(quires) + 1] = float(vis_map[f]["features_16d"].get("total_illustration_pct", 0.0))

    y_wc_r = _resid(y_wc, X_ctrl)
    herbal_vis_tests = []
    for vk in vis_keys:
        xv = np.array([float(vis_map[f]["features_16d"].get(vk, 0.0)) for f in s1_folios], dtype=float)
        if np.std(xv) < 1e-12:
            continue
        xv_r = _resid(xv, X_ctrl)
        r_val, p_val = spearmanr(y_wc_r, xv_r)
        herbal_vis_tests.append({
            "visual_feature": vk,
            "r_wc_quire_layout_ctrl": round(float(r_val), 4),
            "p": float(p_val),
        })
    qs = _bh_fdr([t["p"] for t in herbal_vis_tests])
    for t, q in zip(herbal_vis_tests, qs):
        t["q_bh"] = float(q)
    herbal_vis_tests.sort(key=lambda x: x["p"])

    out = {
        "experiment": "Exp330_Zodiac_Warm_Cold_Vowel_Axis_Cross_Section_And_Humoral_Test",
        "section_profiles": section_profiles,
        "celestial_labels_comparison": celestial_comparison,
        "within_currier_b_controls": within_currier_b,
        "scribe1_herbalA_n_folios": n_s1,
        "scribe1_herbalA_wc_vs_visual_n_fdr_005": sum(1 for t in herbal_vis_tests if t["q_bh"] < 0.05),
        "scribe1_herbalA_wc_vs_visual_top5": herbal_vis_tests[:5],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print("\n=== SECTION PROFILES (V:a Warm vs V:e Cold) ===")
    for k, v in section_profiles.items():
        print(f"  {k:12s} (n={v['n_tokens']:5d}): V:a={v['V_a_pct']:5.1f}% | V:e={v['V_e_pct']:5.1f}% | (a-e)={v['warm_cold_index_a_minus_e_pp']:+6.1f} pp | e/a={v['e_over_a_ratio']:.2f} | S:edy={v['S_edy_pct']:4.1f}%")
    print("\n=== WITHIN CURRIER-B CONTROLS ===")
    for k, v in within_currier_b.items():
        print(f"  {k:24s}: diff={v['diff_pp']:+6.2f} pp | folio MW p={v['folio_mw_p']:.2e} | Ve p={v['token_Ve_fisher_p']:.2e} | Va p={v['token_Va_fisher_p']:.2e}")
    print("\n=== CELESTIAL LABELS ===")
    for k, v in celestial_comparison.items():
        print(f"  {k:20s} (n={v['n_tokens']:4d}): V:a={v['V_a_pct']:5.1f}% | V:e={v['V_e_pct']:5.1f}% | (a-e)={v['warm_cold_index_a_minus_e_pp']:+6.1f} pp")
    print(f"\n=== SCRIBE-1 HERBAL-A (V:a-V:e) vs VISUAL (n={n_s1}, FDR hits={out['scribe1_herbalA_wc_vs_visual_n_fdr_005']}) ===")
    for t in herbal_vis_tests[:5]:
        print(f"  {t['visual_feature']:24s}: r={t['r_wc_quire_layout_ctrl']:+.4f}, p={t['p']:.4f}, q={t['q_bh']:.4f}")
    return out


if __name__ == "__main__":
    run_exp330()
