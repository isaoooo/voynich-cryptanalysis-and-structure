#!/usr/bin/env python3
"""
Exp368: Line-Length Confound Control on Exp365's 7-Section Zodiac Solstice Polarity Map!

Exp365 found an extraordinary 7-section separation on the Zodiac Solstice Polarity axis
(`KW = 94.41, p = 3.66e-18`), with Herbal-A (+0.208) & Cosmo (+0.165) warmest (`V:a`) and
Astro (-0.647) & Balneo (-0.730) coldest (`V:e`).

CRITICAL CONFOUND AUDIT:
Because Exp351 proved `V:a` surges at Line-Final (`OR = 3.51, p = 2.10e-113`), could Exp365's
7-section Solstice Polarity be a mere **line-length artifact** (shorter lines in Herbal-A ->
higher fraction of Line-Final tokens -> more `V:a`)?!

  1. Part A — Strictly Line-Medial-Only 7-Section Solstice Polarity (`idx > 0` and `idx < len - 1`,
     100% ZERO Line-Final and ZERO Line-Initial tokens!):
     Re-computes every folio's Zodiac Pre-vs-Post LLR using ONLY interior Line-Medial tokens!
  2. Part B — Explicit Line-Length Residualization Across All Folios:
     Regresses out `1 / mean_line_length` (exact theoretical Line-Final fraction!) from each
     folio's Solstice Polarity LLR and re-runs the 7-section Kruskal-Wallis & Herbal-A vs. Balneo
     Mann-Whitney test!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import kruskal, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp368_7section_solstice_polarity_line_medial_only_confound_control.json"


def _train_5dial_nb(samples: list[tuple[tuple[str, ...], str]]) -> dict:
    cls_counts = Counter()
    dial_counts: dict[str, list[Counter]] = defaultdict(lambda: [Counter() for _ in range(5)])
    vocab_per_dial = [set() for _ in range(5)]
    for tup, cls in samples:
        cls_counts[cls] += 1
        for i in range(5):
            dial_counts[cls][i][tup[i]] += 1
            vocab_per_dial[i].add(tup[i])
    return {"cls_counts": cls_counts, "dial_counts": dial_counts, "vocab_sizes": [len(v) for v in vocab_per_dial]}


def _log_prob_5dial(nb: dict, tup: tuple[str, ...], cls: str) -> float:
    tot_c = nb["cls_counts"][cls]
    lp = 0.0
    for i in range(5):
        vsz = max(nb["vocab_sizes"][i], 1)
        c = nb["dial_counts"][cls][i][tup[i]]
        lp += math.log((c + 1.0) / (tot_c + vsz))
    return lp


def run_exp368() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pre_folios = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    zod_train = []

    sec_med_tups: dict[str, dict[str, list[tuple[str, ...]]]] = defaultdict(lambda: defaultdict(list))
    sec_all_tups: dict[str, dict[str, list[tuple[str, ...]]]] = defaultdict(lambda: defaultdict(list))
    folio_line_lens: dict[str, list[int]] = defaultdict(list)

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        f = ln.folio
        m = fmeta.get(f, {})
        sec, lang = m.get("I", "?"), m.get("L", "?")
        tups = [_extract_5slots(w, sub_map) for w in ws]

        if f in ZODIAC_CALENDAR and "L" in loc:
            cls = "Pre" if f in pre_folios else "Post"
            for tup in tups:
                zod_train.append((tup, cls))

        if "P" in loc or (sec in ("A", "C", "P") and ("P" in loc or "C" in loc)):
            if sec == "H" and lang == "A" and "P" in loc:
                skey = "Herbal-A"
            elif sec == "H" and lang == "B" and "P" in loc:
                skey = "Herbal-B"
            elif sec == "B" and "P" in loc:
                skey = "Balneo"
            elif sec == "S" and str(ln.quire) == "T" and "P" in loc:
                skey = "Q20-Recipes"
            elif sec == "P":
                skey = "Pharma"
            elif sec == "C":
                skey = "Cosmo"
            elif sec == "A":
                skey = "Astro"
            else:
                continue
            sec_all_tups[skey][f].extend(tups)
            folio_line_lens[f].append(len(tups))
            if len(tups) >= 3:
                sec_med_tups[skey][f].extend(tups[1:-1])

    nb_zod = _train_5dial_nb(zod_train)

    # Part A: Strictly Line-Medial-Only 7-Section Solstice Polarity
    sec_order = ["Herbal-A", "Cosmo", "Herbal-B", "Q20-Recipes", "Pharma", "Astro", "Balneo"]
    med_scores_by_sec = {}
    kw_med_groups = []
    all_rows = []

    for skey in sec_order:
        f_med_list = []
        for f, mtups in sorted(sec_med_tups[skey].items()):
            if len(mtups) < 15:
                continue
            med_llr = float(np.mean([_log_prob_5dial(nb_zod, t, "Pre") - _log_prob_5dial(nb_zod, t, "Post") for t in mtups]))
            all_llr = float(np.mean([_log_prob_5dial(nb_zod, t, "Pre") - _log_prob_5dial(nb_zod, t, "Post") for t in sec_all_tups[skey][f]]))
            inv_len = 1.0 / max(float(np.mean(folio_line_lens[f])), 1.0)
            f_med_list.append(med_llr)
            all_rows.append({"folio": f, "section": skey, "med_llr": med_llr, "all_llr": all_llr, "inv_line_len": inv_len})
        if f_med_list:
            med_scores_by_sec[skey] = {
                "n_folios": len(f_med_list),
                "mean_medial_only_llr": round(float(np.mean(f_med_list)), 4),
                "mean_all_tokens_llr": round(float(np.mean([r["all_llr"] for r in all_rows if r["section"] == skey])), 4),
            }
            kw_med_groups.append(f_med_list)

    kw_med_stat, kw_med_p = kruskal(*kw_med_groups)
    ha_med = [r["med_llr"] for r in all_rows if r["section"] == "Herbal-A"]
    bal_med = [r["med_llr"] for r in all_rows if r["section"] == "Balneo"]
    _, p_ha_gt_bal_med = mannwhitneyu(ha_med, bal_med, alternative="greater")

    # Part B: Regress out `1 / mean_line_length` across all folios
    x_inv = np.array([r["inv_line_len"] for r in all_rows])
    y_all = np.array([r["all_llr"] for r in all_rows])
    y_med = np.array([r["med_llr"] for r in all_rows])
    r_len_all, p_len_all = spearmanr(x_inv, y_all)
    r_len_med, p_len_med = spearmanr(x_inv, y_med)

    # Linear residual of y_med on x_inv
    slope, intercept = np.polyfit(x_inv, y_med, 1)
    resid = y_med - (slope * x_inv + intercept)
    resid_by_sec = defaultdict(list)
    for r, rv in zip(all_rows, resid):
        resid_by_sec[r["section"]].append(float(rv))
    kw_res_stat, kw_res_p = kruskal(*[resid_by_sec[s] for s in sec_order if resid_by_sec[s]])

    ranked_med = sorted(
        [{"section": k, **v} for k, v in med_scores_by_sec.items()],
        key=lambda x: x["mean_medial_only_llr"],
        reverse=True,
    )

    result = {
        "experiment": "Exp368",
        "n_folios_total": len(all_rows),
        "partA_strictly_line_medial_only": {
            "kruskal_stat": round(float(kw_med_stat), 2),
            "kruskal_p": float(kw_med_p),
            "herbalA_gt_balneo_medial_mw_p": float(p_ha_gt_bal_med),
            "sections_ranked_medial_only": ranked_med,
        },
        "partB_line_length_residualization": {
            "inv_line_len_vs_all_llr_r": round(float(r_len_all), 4),
            "inv_line_len_vs_all_llr_p": float(p_len_all),
            "inv_line_len_vs_med_llr_r": round(float(r_len_med), 4),
            "inv_line_len_vs_med_llr_p": float(p_len_med),
            "residualized_7section_kruskal_stat": round(float(kw_res_stat), 2),
            "residualized_7section_kruskal_p": float(kw_res_p),
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp368 saved to {OUT_JSON} (n_folios={len(all_rows)})")
    print(f"  Part A Strictly Line-Medial-Only: KW={kw_med_stat:.2f} (p={kw_med_p:.2e}) | Herbal-A > Balneo p={p_ha_gt_bal_med:.2e}")
    for row in ranked_med:
        print(f"    {row['section']:12s} (n={row['n_folios']:2d}f): Medial-Only={row['mean_medial_only_llr']:+.4f} | All={row['mean_all_tokens_llr']:+.4f}")
    print(f"  Part B Line-Len Ctrl: inv_len vs all_llr r={r_len_all:+.3f} | Residualized 7-section KW={kw_res_stat:.2f} (p={kw_res_p:.2e})")
    return result


if __name__ == "__main__":
    run_exp368()
