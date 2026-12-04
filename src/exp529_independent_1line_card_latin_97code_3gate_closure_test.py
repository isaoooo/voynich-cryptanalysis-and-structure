#!/usr/bin/env python3
"""
Exp529: Independent 1-Line Card Closure Test — Does Formatting C3 97-Code Latin
Notation as Independent 1-Line Ledger Entries Close ALL 3 Gates Against MS 408?

In Exp526, C3_Latin_97Code_Notation won #1 (dist_3d = 0.917), leaving ONLY ONE
gap: continuous Macer hexameter line-wrap retention was +21.52% vs MS 408's -0.52%.
Here we test what happens when authentic Latin 97-Code lines (Macer + Apicius)
are written as INDEPENDENT 1-line cards (preserving 100% of every line's authentic
internal word sequence while breaking cross-line poem continuity):
  - Does 3D distance to MS 408 collapse dramatically across ALL 3 axes
    (Cross-Domain Stability + Top-25x25 PMI + Line-Wrap Reset ~0%)?
  - Benchmark across 5 systems on the exact same 3 axes!
"""
import json
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic
from exp521_latin_3compression_mechanisms_vs_ms408_97blocks_showdown import _c3_cluster97_lines
from exp526_cross_system_notation_showdown_stability_pmi_and_reset import _eval_3axes

OUT_JSON = ROOT / "results" / "exp529_independent_1line_card_latin_97code_3gate_closure_test.json"


def run_exp529() -> dict:
    # 1. MS 408
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    ms_h, ms_q, ms_raw = [], [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        ms_raw.append([t.word for t in ln.tokens])
        seq = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)[-1] for t in ln.tokens]
        if ln.section == "H" and str(ln.language) == "A":
            ms_h.append(seq)
        elif 103 <= fn <= 116:
            ms_q.append(seq)

    # 2. Authentic Latin (Macer + Apicius) continuous vs independent 1-line cards
    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    def _ll(key, fld):
        res = []
        for ln in lat_data[key][fld]:
            ws = [re.sub(r"[^a-z]", "", w.lower()) for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", str(ln)))]
            ws = [w for w in ws if len(w) >= 2]
            if len(ws) >= 3:
                res.append(ws)
        return res

    mac_l = _ll("Macer_Floridus_DeViribusHerbarum_11c", "authentic_hexameter_lines")
    api_l = _ll("Apicius_DeReCoquinaria_LibriI_III", "authentic_recipe_clause_lines")
    mac_st = [[w[:4] for w in ln] for ln in mac_l]
    api_st = [[w[:4] for w in ln] for ln in api_l]

    c3_all = _c3_cluster97_lines(mac_l + api_l, k_clusters=97, seed=529)
    c3_mac, c3_api = c3_all[:len(mac_l)], c3_all[len(mac_l):]

    # Independent 1-line cards: shuffle line ORDER (100% intact within-line word sequences!)
    rng = np.random.default_rng(529)
    ind_raw = list(mac_l + api_l)
    rng.shuffle(ind_raw)

    # Timm-Schinner baseline
    ts_lines = [
        [w for w in re.findall(r"[a-z]+", ln.lower()) if len(w) >= 2]
        for ln in (ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
    ]
    ts_lines = [ln for ln in ts_lines if len(ln) >= 3]
    ts_a, ts_b = ts_lines[:len(ts_lines) // 2], ts_lines[len(ts_lines) // 2:]

    systems = {
        "MS408_Real_Voynich": _eval_3axes(ms_h, ms_q, ms_raw, seed=5291),
        "C3_Latin_97Code_Independent_1Line_Cards": _eval_3axes(c3_mac, c3_api, ind_raw, seed=5292),
        "C3_Latin_97Code_Continuous_Poem": _eval_3axes(c3_mac, c3_api, mac_l + api_l, seed=5293),
        "Latin_Uncompressed_Independent_Cards": _eval_3axes(mac_st, api_st, ind_raw, seed=5294),
        "Timm_Schinner_2020_SelfCite": _eval_3axes(ts_a, ts_b, ts_lines, seed=5295),
    }

    keys3 = ["cross_domain_ctx_cos", "top25x25_pmi_r", "line_wrap_retention_pct"]
    mat = {k: np.array([systems[k][m] for m in keys3], dtype=float) for k in systems}
    stds = np.std(np.vstack(list(mat.values())), axis=0) + 1e-9
    ranked = []
    for k in systems:
        if k == "MS408_Real_Voynich":
            continue
        d = float(np.linalg.norm((mat[k] - mat["MS408_Real_Voynich"]) / stds))
        ranked.append({"system": k, "dist_3d": round(d, 3)})
    ranked.sort(key=lambda x: x["dist_3d"])

    # Compute % distance reduction from Continuous Poem -> Independent 1-Line Cards
    d_cont = next(x["dist_3d"] for x in ranked if x["system"] == "C3_Latin_97Code_Continuous_Poem")
    d_card = next(x["dist_3d"] for x in ranked if x["system"] == "C3_Latin_97Code_Independent_1Line_Cards")
    red_pct = round(100.0 * (d_cont - d_card) / max(d_cont, 1e-9), 1)

    out = {
        "experiment": "Exp529",
        "systems": systems,
        "ranked_closest_to_ms408": ranked,
        "card_vs_continuous_distance_reduction_pct": red_pct,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp529 (Independent 1-Line Card Closure Test) saved to {OUT_JSON}")
    for k, d in systems.items():
        print(f"  {k:40s}: cos={d['cross_domain_ctx_cos']:.4f} | PMI={d['top25x25_pmi_r']:+.4f} | wrap={d['line_wrap_retention_pct']:+.2f}%")
    print(f"  Ranked: {ranked} | Card dist reduction: -{red_pct}%")
    return out


if __name__ == "__main__":
    run_exp529()
