#!/usr/bin/env python3
"""
Exp735 (Solid 2): 3-Timescale Decay Curve Benchmark — MS 408 vs Latin vs Timm-Schinner
======================================================================================
Exp732 isolated two distinct stem decay half-lives in MS 408: 1-line orthographic echo
(t1/2 = 0.37-0.64L, d2 NULL) vs multi-line exact stem repeat (t1/2 = 1.30-2.49L, CurB d1-d3
significant). Here we run the EXACT same >=6-line paragraph decay curve benchmark on:
  1. MS 408 Currier B & Currier A
  2. Authentic Latin Apicius (Recipes) & Macer Floridus (Herbal)
  3. Timm-Schinner Self-Citation (Exp712 generator)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp712_710exp_milestone_zero_interior_order_vs_topic_reset_paradox import gen_mech2_selfcitation_linereset
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps
from exp724_24_bridge_hubs_vs_medieval_latin_materia_medica_structure import lat_stem
from exp732_multiline_decay_halflife_of_stem_echo_and_exact_repeat import decay_curve


def run_exp735() -> dict:
    print("=== Exp735: 3-Timescale Decay Curve — MS 408 vs Latin vs Timm-Schinner ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    para_B = defaultdict(list)
    ms_all_lines = []
    for pid, fol, toks, seps in recs:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            ms_all_lines.append(ws)
            if fol_dial.get(fol) == "B":
                para_B[pid].append([ms_split(w)[0] for w in ws[1:-1]])
    para_B = {k: v for k, v in para_B.items() if len(v) >= 6}

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    ap_lns = [[lat_stem(w) for w in ln[1:-1] if len(lat_stem(w)) >= 2] for ln in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"] if len(ln) >= 5]
    ma_lns = [[lat_stem(w) for w in ln[1:-1] if len(lat_stem(w)) >= 2] for ln in lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"] if len(ln) >= 5]
    para_ap = {f"ap_{i // 10}": ap_lns[i : i + 10] for i in range(0, len(ap_lns) - 10, 10)}
    para_ma = {f"ma_{i // 10}": ma_lns[i : i + 10] for i in range(0, len(ma_lns) - 10, 10)}

    ts_raw = gen_mech2_selfcitation_linereset(ms_all_lines, n_lines=1000, seed=735)
    ts_st = [[ms_split(w)[0] for w in ln[1:-1]] for ln in ts_raw if len(ln) >= 5]
    para_ts = {f"ts_{i // 10}": ts_st[i : i + 10] for i in range(0, len(ts_st) - 10, 10)}

    rB = decay_curve("MS408_CurB", para_B, n_shuf=60, seed=7351)
    rAp = decay_curve("Lat_Apicius", para_ap, n_shuf=60, seed=7352)
    rMa = decay_curve("Lat_Macer", para_ma, n_shuf=60, seed=7353)
    rTS = decay_curve("TimmSchinner", para_ts, n_shuf=60, seed=7354)

    out = {
        "experiment": "Exp735_3Timescale_Decay_Curve_vs_Latin_and_TimmSchinner",
        "systems": {"MS408_CurB": rB, "Latin_Apicius": rAp, "Latin_Macer": rMa, "TimmSchinner": rTS},
        "summary": {
            "ms408_close_hl": rB["halflife_lines_close"],
            "ms408_rep_hl": rB["halflife_lines_rep"],
            "ms408_d1_close_z": rB["lags"]["d1"]["close_z"],
            "ms408_d1_rep_z": rB["lags"]["d1"]["rep_z"],
            "apicius_d1_close_z": rAp["lags"]["d1"]["close_z"],
            "apicius_d1_rep_z": rAp["lags"]["d1"]["rep_z"],
            "macer_d1_close_z": rMa["lags"]["d1"]["close_z"],
            "macer_d1_rep_z": rMa["lags"]["d1"]["rep_z"],
            "ts_d1_close_z": rTS["lags"]["d1"]["close_z"],
            "ts_d1_rep_z": rTS["lags"]["d1"]["rep_z"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp735_3timescale_decay_curve_vs_latin_and_timm_schinner.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp735()
