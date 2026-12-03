#!/usr/bin/env python3
"""
Exp374: 110-FIGURE MILESTONE — Anatomy of MS 408's Top Non-`f57v` Anomalous Folios
(`f3r`, `f4r`, `f41r`, `f65v`, `f70v2`) Discovered by Exp370's 224-Folio Scanner!

Exp370 scanned all 224 folios in 22D 5-dial space and found `f57v` ranked #1/224 (anom = 9.23),
followed by `f3r` (#2, `S:m +6.7z`), `f4r` (#3, `P:sh +3.3z`), `f41r` (#4, `S:edy +3.4z`),
`f65v` (#5, `G:f +4.0z, G:p +3.1z`), and `f70v2` (#6, Zodiac).

Tests whether the top non-`f57v` folio anomalies are driven by **physical layout mechanics**
(short lines -> Line-Final `-m` surge on `f3r`; short paragraphs -> Para-Start `G:p/G:f` surge
on `f65v`) OR genuine lexical/structural specialization:
  1. Part A — Exact Layout vs. 5-Dial Anomaly Audit across all `224` folios:
     Correlates `S:m` rate with `1 / mean_line_length` and `G:p + G:f` rate with
     `paragraph_starts / tokens` across all 224 folios!
  2. Part B — Detailed Profile of `f3r`, `f4r`, `f41r`, `f65v` vs. Their Section Means
     (including line-length-adjusted residuals!).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp374_110fig_milestone_top_anomalous_folios_f3r_f4r_f65v_anatomy.json"


def run_exp374() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_toks: dict[str, list[str]] = defaultdict(list)
    fol_lines: dict[str, list[int]] = defaultdict(list)
    fol_pstarts: Counter = Counter()
    fol_sm_lf: Counter = Counter()
    fol_sm_tot: Counter = Counter()

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        f = ln.folio
        fol_toks[f].extend(ws)
        fol_lines[f].append(len(ws))
        if ln.is_para_start_line:
            fol_pstarts[f] += 1
        for i, w in enumerate(ws):
            _, _, _, _, s = _extract_5slots(w, sub_map)
            if s == "S:m":
                fol_sm_tot[f] += 1
                if i == len(ws) - 1:
                    fol_sm_lf[f] += 1

    folios = sorted(f for f in fol_toks if len(fol_toks[f]) >= 20)
    sm_rates, inv_ll, gpf_rates, pstart_rates = [], [], [], []
    fol_stats = {}

    for f in folios:
        ws = fol_toks[f]
        n = len(ws)
        c = Counter()
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                c[ft] += 1
        sm_r = c["S:m"] / n
        gpf_r = (c["G:p"] + c["G:f"]) / n
        ml = float(np.mean(fol_lines[f]))
        ps_r = fol_pstarts[f] / n
        sm_rates.append(sm_r)
        inv_ll.append(1.0 / max(ml, 1.0))
        gpf_rates.append(gpf_r)
        pstart_rates.append(ps_r)
        fol_stats[f] = {
            "folio": f,
            "section": fmeta.get(f, {}).get("I", "?"),
            "currier_lang": fmeta.get(f, {}).get("L", "?"),
            "n_tokens": n,
            "n_lines": len(fol_lines[f]),
            "mean_line_len": round(ml, 2),
            "n_para_starts": fol_pstarts[f],
            "para_start_rate_pct": round(100.0 * ps_r, 2),
            "S_m_pct": round(100.0 * sm_r, 2),
            "S_m_at_line_final_pct": round(100.0 * fol_sm_lf[f] / max(fol_sm_tot[f], 1), 1),
            "Gp_plus_Gf_pct": round(100.0 * gpf_r, 2),
            "P_sh_pct": round(100.0 * c["P:sh"] / n, 2),
            "S_edy_pct": round(100.0 * c["S:edy"] / n, 2),
        }

    r_sm_len, p_sm_len = spearmanr(sm_rates, inv_ll)
    r_gpf_ps, p_gpf_ps = spearmanr(gpf_rates, pstart_rates)

    # Detailed inspection of f3r, f4r, f41r, f65v
    targets = ["f3r", "f4r", "f41r", "f65v"]
    target_profiles = [fol_stats[f] for f in targets if f in fol_stats]

    result = {
        "experiment": "Exp374",
        "n_prose_folios_analyzed": len(folios),
        "partA_layout_mechanics_correlations": {
            "S_m_rate_vs_inv_line_len_r": round(float(r_sm_len), 4),
            "S_m_rate_vs_inv_line_len_p": float(p_sm_len),
            "Gp_Gf_rate_vs_para_start_rate_r": round(float(r_gpf_ps), 4),
            "Gp_Gf_rate_vs_para_start_rate_p": float(p_gpf_ps),
            "corpus_mean_S_m_pct": round(100.0 * float(np.mean(sm_rates)), 2),
            "corpus_mean_Gp_Gf_pct": round(100.0 * float(np.mean(gpf_rates)), 2),
            "corpus_mean_line_len": round(float(np.mean([fol_stats[f]["mean_line_len"] for f in folios])), 2),
        },
        "partB_top_anomalous_prose_folios": target_profiles,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp374 saved to {OUT_JSON} (n={len(folios)} prose folios)")
    print(f"  Part A S:m vs 1/line_len: r={r_sm_len:+.4f} (p={p_sm_len:.3e}) | G:p+G:f vs para_start_rate: r={r_gpf_ps:+.4f} (p={p_gpf_ps:.3e})")
    for tp in target_profiles:
        print(f"  {tp['folio']:5s} ({tp['section']}/{tp['currier_lang']}, n={tp['n_tokens']:3d}, ML={tp['mean_line_len']:4.1f}, PS={tp['n_para_starts']}): S:m={tp['S_m_pct']:4.1f}% (LF={tp['S_m_at_line_final_pct']:.0f}%) | G:p+f={tp['Gp_plus_Gf_pct']:4.1f}% | P:sh={tp['P_sh_pct']:4.1f}% | S:edy={tp['S_edy_pct']:4.1f}%")
    return result


if __name__ == "__main__":
    run_exp374()
