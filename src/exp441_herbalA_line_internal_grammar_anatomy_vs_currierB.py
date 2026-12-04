#!/usr/bin/env python3
"""
Exp441: What IS Herbal-A's Line-Internal Structure (Since It Has Zero Period-2 Rhythm)?

Exp439 proved Herbal-A (n=782 lines) has ZERO period-2 alternating rhythm (all 3 markers NULL).
Dissects Herbal-A prose lines (f1r-f57r, L >= 5) across 3 axes:
  1. Line-Slot Positional Profile (w0 Line-Start vs Medial vs w_last Line-End) across all
     major 5-dial features, with Blind Odd -> Even folio replication of Start-vs-End log-ORs!
  2. Line-Start (w0) vs. Medial vs. Line-End (w_last) Lexical Openness (TTR@300) & Folio
     Specificity (IDF): Is Herbal-A w0 a fixed boilerplate opener or a folio-specific header?
  3. Within-Line Repetition vs. Avoidance: Do Herbal-A lines repeat prefixes/words within a line
     (like a list) or avoid repeating them (like a descriptive catalog entry)?
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp441_herbalA_line_internal_grammar_anatomy_vs_currierB.json"
FEATS = ["P:o", "P:ch", "P:sh", "P:d", "P:qo", "G:p", "G:t", "G:k", "V:a", "V:o", "V:e", "S:y", "S:ol", "S:or", "S:aiin", "S:ar", "S:al", "S:m"]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp441() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ha_lines = []
    folio_docs = defaultdict(set)
    all_folios = set()
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "H" and "P" in lt and str(ln.language) == "A" and len(ws) >= 5:
            ha_lines.append((ln.folio, _fnum(ln.folio) % 2 == 1, ws))
            all_folios.add(ln.folio)
            for w in ws:
                folio_docs[w].add(ln.folio)

    n_f = max(len(all_folios), 1)
    # 1. Start (w0) vs Medial vs End (w_last) 5-dial shifts + Blind Odd->Even replication
    c_start, c_med, c_end = Counter(), Counter(), Counter()
    c_so, c_eo, c_se, c_ee = Counter(), Counter(), Counter(), Counter()
    n_start = n_med = n_end = 0
    n_so = n_eo = n_se = n_ee = 0
    w0_list, med_list, wlast_list = [], [], []
    same_pref_adj, total_adj = 0, 0

    for f, is_o, ws in ha_lines:
        slots = [_extract_5slots(w, sub_map) for w in ws]
        w0_list.append(ws[0])
        wlast_list.append(ws[-1])
        med_list.extend(ws[1:-1])

        for s in slots[0]:
            c_start[s] += 1
            if is_o:
                c_so[s] += 1
            else:
                c_se[s] += 1
        n_start += 1
        if is_o:
            n_so += 1
        else:
            n_se += 1

        for s in slots[-1]:
            c_end[s] += 1
            if is_o:
                c_eo[s] += 1
            else:
                c_ee[s] += 1
        n_end += 1
        if is_o:
            n_eo += 1
        else:
            n_ee += 1

        for sl in slots[1:-1]:
            for s in sl:
                c_med[s] += 1
            n_med += 1

        for i in range(len(slots) - 1):
            total_adj += 1
            if slots[i][0] == slots[i + 1][0]:
                same_pref_adj += 1

    lor_o, lor_e = [], []
    shifts = []
    for feat in FEATS:
        or_se, pv_se = fisher_exact([[c_start[feat], n_start - c_start[feat]], [c_end[feat], n_end - c_end[feat]]])
        po = ((c_so[feat] + 0.5) / (n_so + 1.0)) / ((c_eo[feat] + 0.5) / (n_eo + 1.0))
        pe = ((c_se[feat] + 0.5) / (n_se + 1.0)) / ((c_ee[feat] + 0.5) / (n_ee + 1.0))
        lor_o.append(math.log2(po))
        lor_e.append(math.log2(pe))
        shifts.append({
            "feature": feat,
            "start_pct": round(c_start[feat] / max(n_start, 1) * 100.0, 2),
            "medial_pct": round(c_med[feat] / max(n_med, 1) * 100.0, 2),
            "end_pct": round(c_end[feat] / max(n_end, 1) * 100.0, 2),
            "start_vs_end_OR": round(float(or_se), 3),
            "fisher_p": float(f"{pv_se:.3e}"),
        })

    r_oe, p_oe = spearmanr(lor_o, lor_e)
    shifts.sort(key=lambda x: abs(math.log2(max(x["start_vs_end_OR"], 1e-4))), reverse=True)

    # 2. TTR@300 & mean IDF of w0 vs Medial vs w_last
    def _zone_openness(wlist: list[str], seed: int) -> dict:
        rng = random.Random(seed)
        k = min(300, len(wlist))
        ttrs = [len(set(wlist[rng.randrange(len(wlist))] for _ in range(k))) / k for _ in range(200)]
        idfs = [math.log2(n_f / len(folio_docs[w])) for w in wlist]
        return {
            "n_tokens": len(wlist),
            "ttr_at_300": round(float(np.mean(ttrs)), 4),
            "mean_idf_bits": round(float(np.mean(idfs)), 3),
            "_ttrs": ttrs,
            "_idfs": idfs,
        }

    z_w0 = _zone_openness(w0_list, 4411)
    z_med = _zone_openness(med_list, 4412)
    z_end = _zone_openness(wlast_list, 4413)
    _, p_idf_w0_vs_med = mannwhitneyu(z_w0["_idfs"], z_med["_idfs"], alternative="two-sided")
    _, p_ttr_w0_vs_med = mannwhitneyu(z_w0["_ttrs"], z_med["_ttrs"], alternative="two-sided")

    result = {
        "experiment": "Exp441",
        "n_herbalA_lines_ge5": len(ha_lines),
        "blind_odd_even_start_vs_end_18feat": {
            "spearman_r": round(float(r_oe), 4),
            "p_value": float(f"{p_oe:.3e}"),
        },
        "top8_start_vs_end_shifts": shifts[:8],
        "zone_openness_and_specificity": {
            "w0_LineStart": {k: v for k, v in z_w0.items() if not k.startswith("_")},
            "Medial": {k: v for k, v in z_med.items() if not k.startswith("_")},
            "wLast_LineEnd": {k: v for k, v in z_end.items() if not k.startswith("_")},
            "w0_vs_medial_idf_mw_p": float(f"{p_idf_w0_vs_med:.3e}"),
            "w0_vs_medial_ttr300_mw_p": float(f"{p_ttr_w0_vs_med:.3e}"),
        },
        "adjacent_same_prefix_rate_pct": round(same_pref_adj / max(total_adj, 1) * 100.0, 2),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp441 (Herbal-A Line-Internal Structure vs Currier-B) saved to {OUT_JSON}")
    print(f"  n={len(ha_lines)} lines | Blind Odd->Even Start/End 18-feat: r={r_oe:+.4f} (p={p_oe:.3e})")
    print(f"  Openness/IDF: w0 TTR={z_w0['ttr_at_300']:.3f} IDF={z_w0['mean_idf_bits']:.2f}b | Med TTR={z_med['ttr_at_300']:.3f} IDF={z_med['mean_idf_bits']:.2f}b | End TTR={z_end['ttr_at_300']:.3f} IDF={z_end['mean_idf_bits']:.2f}b (w0 vs med IDF p={p_idf_w0_vs_med:.2e})")
    for row in shifts[:4]:
        print(f"    {row['feature']:7s}: Start={row['start_pct']:5.2f}% | Med={row['medial_pct']:5.2f}% | End={row['end_pct']:5.2f}% (OR={row['start_vs_end_OR']:.2f}, p={row['fisher_p']:.1e})")
    return result


if __name__ == "__main__":
    run_exp441()
