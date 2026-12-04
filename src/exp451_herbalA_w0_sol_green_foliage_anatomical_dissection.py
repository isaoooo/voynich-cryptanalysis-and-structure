#!/usr/bin/env python3
"""
Exp451: Anatomical & Lexical Dissection of Exp446's Confound-Controlled Visual-Text Anchor:
Herbal-A Line-Opening `w0 S:ol` vs. Objective Beinecke PDF `green_foliage_pct` (n=87 Scribe-1 Folios).

Directly inspects:
  1. Which exact `w0 S:ol` surface words drive the signal (chol, shol, tol, dol, pol, sol, ol, qol...)?
  2. Comparing the Top-20 Highest `w0 S:ol` Herbal-A folios vs. the `0%` `w0 S:ol` Herbal-A folios
     across ALL 16 objective Beinecke visual descriptors (Mann-Whitney U + Cohen's d) — what
     botanical visual profile characterizes High-`w0 S:ol` plants vs. Low-`w0 S:ol` plants?
  3. Exact folio roster of Top-8 High-`w0 S:ol` (low-green) vs. Top-8 Zero-`w0 S:ol` (high-green) folios.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp451_herbalA_w0_sol_green_foliage_anatomical_dissection.json"


def _cohens_d(a: list[float], b: list[float]) -> float:
    aa, bb = np.array(a, dtype=float), np.array(b, dtype=float)
    v = ((len(aa) - 1) * np.var(aa, ddof=1) + (len(bb) - 1) * np.var(bb, ddof=1)) / max(len(aa) + len(bb) - 2, 1)
    return float((np.mean(aa) - np.mean(bb)) / np.sqrt(v)) if v > 1e-12 else 0.0


def run_exp451() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc.get("folios", {})
    feat_names = vdesc["feature_names_16d"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    s1_w0 = defaultdict(list)
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "H" and "P" in lt and str(ln.language) == "A" and str(ln.hand) == "1" and len(ws) >= 4:
            s1_w0[ln.folio].append(ws[0])

    folios = sorted(f for f in s1_w0 if f in v_folios and len(s1_w0[f]) >= 5)
    sol_rates = {}
    sol_word_cnt = Counter()
    for f in folios:
        ws = s1_w0[f]
        sol_ws = [w for w in ws if _extract_5slots(w, sub_map)[4] == "S:ol"]
        sol_rates[f] = len(sol_ws) / len(ws)
        sol_word_cnt.update(sol_ws)

    # Split into Top-20 High w0 S:ol vs Zero w0 S:ol folios
    sorted_f = sorted(folios, key=lambda f: sol_rates[f], reverse=True)
    high20 = sorted_f[:20]
    zero_f = [f for f in folios if sol_rates[f] == 0.0]

    # Compare across ALL 16 objective visual descriptors
    trait_profile = []
    for tr in feat_names:
        all_r, all_p = spearmanr([sol_rates[f] for f in folios], [float(v_folios[f]["features_16d"][tr]) for f in folios])
        h_vals = [float(v_folios[f]["features_16d"][tr]) for f in high20]
        z_vals = [float(v_folios[f]["features_16d"][tr]) for f in zero_f]
        _, mw_p = mannwhitneyu(h_vals, z_vals, alternative="two-sided")
        trait_profile.append({
            "trait": tr,
            "spearman_r_all87": round(float(all_r), 4),
            "spearman_p_all87": round(float(all_p), 5),
            "high20_mean": round(float(np.mean(h_vals)), 3),
            "zero_mean": round(float(np.mean(z_vals)), 3),
            "cohens_d_high_vs_zero": round(_cohens_d(h_vals, z_vals), 3),
            "mw_p_high_vs_zero": round(float(mw_p), 5),
        })
    trait_profile.sort(key=lambda x: abs(x["spearman_r_all87"]), reverse=True)

    # Exact top-8 high-w0-S:ol folios & top-8 zero-w0-S:ol folios (sorted by green_foliage_pct)
    top8_high = [
        {"folio": f, "w0_sol_pct": round(sol_rates[f] * 100.0, 1), "green_foliage_pct": round(float(v_folios[f]["features_16d"]["green_foliage_pct"]), 2), "sol_words": [w for w in s1_w0[f] if _extract_5slots(w, sub_map)[4] == "S:ol"]}
        for f in high20[:8]
    ]
    top8_zero = [
        {"folio": f, "w0_sol_pct": 0.0, "green_foliage_pct": round(float(v_folios[f]["features_16d"]["green_foliage_pct"]), 2)}
        for f in sorted(zero_f, key=lambda f: float(v_folios[f]["features_16d"]["green_foliage_pct"]), reverse=True)[:8]
    ]

    result = {
        "experiment": "Exp451",
        "n_scribe1_herbalA_folios": len(folios),
        "n_high20_folios": len(high20),
        "n_zero_sol_folios": len(zero_f),
        "top12_w0_sol_words": [{"word": w, "count": c} for w, c in sol_word_cnt.most_common(12)],
        "all_16d_visual_profile_ranked": trait_profile,
        "top8_high_w0_sol_folios": top8_high,
        "top8_zero_w0_sol_green_folios": top8_zero,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp451 (Anatomical Dissection of w0 S:ol vs Green Foliage) saved to {OUT_JSON}")
    print(f"  Top w0 S:ol words: {[(w, c) for w, c in sol_word_cnt.most_common(8)]}")
    print(f"  High-20 vs Zero ({len(zero_f)} folios) top visual contrasts:")
    for row in trait_profile[:5]:
        print(f"    {row['trait']:28s}: r={row['spearman_r_all87']:+.4f} (p={row['spearman_p_all87']:.5f}) | High20={row['high20_mean']:.2f} vs Zero={row['zero_mean']:.2f} (d={row['cohens_d_high_vs_zero']:+.2f}, MW p={row['mw_p_high_vs_zero']:.4f})")
    return result


if __name__ == "__main__":
    run_exp451()
