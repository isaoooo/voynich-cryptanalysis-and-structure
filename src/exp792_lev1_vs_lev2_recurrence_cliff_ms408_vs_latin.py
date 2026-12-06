#!/usr/bin/env python3
"""
Exp792 (Solid 2): The Lev==1 vs Lev==2 Recurrence Cliff in MS 408 vs
Length-Matched Abjad Medieval Latin
====================================================================
Exp790's W1 failure (Hoax10 7.48% vs MS 408 0.81%) exposed a sharp
architectural hypothesis: in MS 408, ONLY Lev==1 variants recur within
a folio, whereas Lev==2 and Lev>2 variants almost NEVER repeat within
a folio!

Here we measure BOTH Within-Folio Repeat Rate (cnt_folio >= 2) AND
Cross-Folio Repeat Rate (df >= 2) separately across all 4 tiers:
  - S1    (Ranks 31..100)
  - S2_L1 (Lev == 1 from Top-100)
  - S2_L2 (Lev == 2 from Top-100)
  - S3    (Lev > 2 from Top-100)
comparing MS 408 Peeled (4.22c) directly against Length-Matched Abjad
Medieval Latin (4.19c), with Fisher exact tests on the L1->L2 cliff.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev
from exp770_770exp_milestone_length_matched_abjad_latin_and_lev1_control import to_abjad


def eval_4tier_cliff(docs_lines: list[tuple[str, list[list[str]]]], label: str) -> dict:
    all_cnt = Counter(w for _, lns in docs_lines for ln in lns for w in ln if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}

    tier = {}
    for w in all_cnt:
        if w in top30:
            continue
        if w in top100:
            tier[w] = "S1"
        elif any(lev(w, t) == 1 for t in top100):
            tier[w] = "S2_L1"
        elif any(lev(w, t) == 2 for t in top100):
            tier[w] = "S2_L2"
        else:
            tier[w] = "S3"

    wf_rep = Counter()
    wf_tot = Counter()
    df_map = defaultdict(set)
    for fi, (_, lns) in enumerate(docs_lines):
        fc = Counter(w for ln in lns for w in ln if w in tier)
        for w, cnt in fc.items():
            t = tier[w]
            wf_tot[t] += 1
            if cnt >= 2:
                wf_rep[t] += 1
            df_map[w].add(fi)

    tiers_out = {}
    for t in ("S1", "S2_L1", "S2_L2", "S3"):
        ws_t = [w for w, tr in tier.items() if tr == t]
        n_types = len(ws_t)
        df2 = sum(1 for w in ws_t if len(df_map[w]) >= 2)
        wf_pct = 100.0 * wf_rep[t] / max(wf_tot[t], 1)
        df2_pct = 100.0 * df2 / max(n_types, 1)
        tiers_out[t] = {
            "n_types": n_types,
            "wf_instances": wf_tot[t],
            "wf_repeated": wf_rep[t],
            "wf_repeat_pct": round(wf_pct, 2),
            "cross_folio_df2_pct": round(df2_pct, 1),
        }

    # Fisher test on L1 -> L2 within-folio repeat cliff
    l1_r, l1_nr = wf_rep["S2_L1"], wf_tot["S2_L1"] - wf_rep["S2_L1"]
    l2_r, l2_nr = wf_rep["S2_L2"], wf_tot["S2_L2"] - wf_rep["S2_L2"]
    or_cliff, p_cliff = fisher_exact([[l1_r, l1_nr], [l2_r, l2_nr]])
    ratio_l1_l2 = tiers_out["S2_L1"]["wf_repeat_pct"] / max(tiers_out["S2_L2"]["wf_repeat_pct"], 0.01)

    print(f"  --- {label} ---")
    for t in ("S1", "S2_L1", "S2_L2", "S3"):
        v = tiers_out[t]
        print(f"    {t:5s}: types={v['n_types']:4d} | WF-Repeat={v['wf_repeat_pct']:5.2f}% ({v['wf_repeated']:3d}/{v['wf_instances']:4d}) | CrossFol df>=2={v['cross_folio_df2_pct']:5.1f}%")
    print(f"    L1->L2 Cliff: Ratio={ratio_l1_l2:.2f}x | OR={or_cliff:.2f} (Fisher p={p_cliff:.2e})")

    return {
        "tiers": tiers_out,
        "l1_to_l2_wf_ratio": round(ratio_l1_l2, 2),
        "l1_to_l2_fisher_or": round(float(or_cliff), 2),
        "l1_to_l2_fisher_p": float(p_cliff),
    }


def run_exp792() -> dict:
    print("=== Exp792 (Solid 2): Lev==1 vs Lev==2 Recurrence Cliff (MS 408 vs Abjad Latin) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lines = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    valid_fols = [f for f in sorted(fol_lines.keys()) if len(fol_lines[f]) >= 6 and sum(len(l) for l in fol_lines[f]) >= 40]
    ms_docs = [(fol_sec[f], fol_lines[f]) for f in valid_fols]

    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_ws = [to_abjad(w) for w in lat_json["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and to_abjad(w)]
    apicius_ws = [to_abjad(w) for w in lat_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha() and to_abjad(w)]
    celsus_ws = [to_abjad(w) for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and to_abjad(w)]
    lat_docs = []
    for sec, ws in [("Macer", macer_ws), ("Apicius", apicius_ws), ("Celsus", celsus_ws)]:
        for i in range(0, min(len(ws) - 160, 50 * 160), 160):
            blk = ws[i : i + 160]
            lns = [blk[j : j + 8] for j in range(0, len(blk), 8)]
            lat_docs.append((sec, lns))

    ms_r = eval_4tier_cliff(ms_docs, "MS 408 Peeled (4.22c)")
    lt_r = eval_4tier_cliff(lat_docs, "Abjad Latin (4.19c)")

    res = {
        "experiment": "Exp792_Lev1_vs_Lev2_Recurrence_Cliff_MS408_vs_Latin",
        "ms408": ms_r,
        "abjad_latin": lt_r,
    }
    out_p = ROOT / "results/exp792_lev1_vs_lev2_recurrence_cliff_ms408_vs_latin.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp792()
