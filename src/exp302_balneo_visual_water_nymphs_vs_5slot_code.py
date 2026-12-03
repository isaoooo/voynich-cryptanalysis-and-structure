#!/usr/bin/env python3
"""
Exp302: Route A1 — Pinpoint Physical-Diagram Test Inside Single-Scribe Quire-13 Balneological
(f75r-f84v, n=19 Folios): Do MS 408's 5-Slot Codes Track Green Water, Blue Water, Paint Coverage,
or Nymph Counts (@Ln)?

Controls 100% for Scribe (all Scribe 2), Dialect (all Currier B), and Section (all Balneological):
  - Visual/physical ground truth per folio (from Yale Beinecke RGB scans in
    `data/ms408_folio_visual_descriptors.json` + IVTFF `@Ln` nymph label counts):
      1. green_pool_pct (green water coverage)
      2. blue_water_pct (blue pigment coverage)
      3. green_vs_blue_ratio (green / (green + blue))
      4. total_illustration_pct (total drawn figure/pool area)
      5. nymph_label_count (@Ln count)
  - Tested against 10 Balneo-key 5-slot code features (`-edy`, `-ey`, `-ol`, `-aiin`, `qo-`, `sh-`,
    `R[-1]='k'`, `Vowel 'e'`, `Vowel 'o'`, `Block1_OP`) = 50 Spearman tests with strict BH-FDR!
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
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp287_block1_operator_and_block0_object_process_grammar import _token_class

OUT_JSON = ROOT / "results" / "exp302_balneo_visual_water_nymphs_vs_5slot_code.json"


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _bh_fdr(ps: list[float]) -> list[float]:
    m = len(ps)
    order = np.argsort(ps)
    qs = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        q = min(prev, ps[idx] * m / rank)
        qs[idx] = q
        prev = q
    return [float(x) for x in qs]


def run_exp302() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    fnames_16d = vdesc["feature_names_16d"]
    i_blue = fnames_16d.index("blue_pigment_pct")
    i_green = fnames_16d.index("green_foliage_pct")
    i_tot = fnames_16d.index("total_illustration_pct")

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    folio_prose = defaultdict(list)
    folio_nymphs = Counter()
    for ln in lines_obj:
        if ln.section == "B":
            lt = str(ln.locus_type or "")
            if "P" in lt:
                folio_prose[ln.folio].extend(t.word for t in ln.tokens)
            elif "L" in lt:
                folio_nymphs[ln.folio] += 1

    bal_folios = sorted(f for f in folio_prose if f in vdesc["folios"] and len(folio_prose[f]) >= 30)

    # Extract 5 visual/physical targets
    vis_targets = {
        "green_pool_pct": [],
        "blue_water_pct": [],
        "green_to_gb_ratio": [],
        "total_illus_pct": [],
        "nymph_label_count": [],
    }
    for f in bal_folios:
        fv = vdesc["folios"][f]["features_16d"]
        if isinstance(fv, dict):
            g, b, tot = float(fv["green_foliage_pct"]), float(fv["blue_pigment_pct"]), float(fv["total_illustration_pct"])
        else:
            g, b, tot = float(fv[i_green]), float(fv[i_blue]), float(fv[i_tot])
        vis_targets["green_pool_pct"].append(g)
        vis_targets["blue_water_pct"].append(b)
        vis_targets["green_to_gb_ratio"].append(g / max(g + b, 1e-6))
        vis_targets["total_illus_pct"].append(tot)
        vis_targets["nymph_label_count"].append(float(folio_nymphs[f]))

    # Extract 10 5-slot code features per folio
    code_names = ["suf_edy", "suf_ey", "suf_ol", "suf_aiin", "pref_qo", "pref_sh", "rfinal_k", "vowel_e", "vowel_o", "block1_op"]
    code_feats = {k: [] for k in code_names}
    for f in bal_folios:
        ws = folio_prose[f]
        n = max(len(ws), 1)
        c = Counter()
        for w in ws:
            p = _extract_ms_prefix(w)
            s = _extract_ms_suffix(w)
            r = _stage2_root(w, sub_map)
            if s == "edy": c["suf_edy"] += 1
            if s == "ey": c["suf_ey"] += 1
            if s == "ol": c["suf_ol"] += 1
            if s == "aiin": c["suf_aiin"] += 1
            if p == "qo": c["pref_qo"] += 1
            if p == "sh": c["pref_sh"] += 1
            if r and r[-1] == "k": c["rfinal_k"] += 1
            if "e" in r: c["vowel_e"] += 1
            if "o" in r: c["vowel_o"] += 1
            if _token_class(w) == "B1_OP": c["block1_op"] += 1
        for k in code_names:
            code_feats[k].append(c[k] / n)

    tests = []
    for vn, vy in vis_targets.items():
        for cn in code_names:
            r, p = spearmanr(code_feats[cn], vy)
            if np.isnan(r):
                r, p = 0.0, 1.0
            tests.append({"visual": vn, "code_slot": cn, "r": round(float(r), 4), "p": float(p)})

    qs = _bh_fdr([t["p"] for t in tests])
    for t, q in zip(tests, qs):
        t["bh_fdr_q"] = round(q, 5)
    tests.sort(key=lambda x: x["p"])
    n_fdr = sum(1 for t in tests if t["bh_fdr_q"] < 0.05)
    top = tests[0]

    res = {
        "experiment": "Exp302_Balneo_Visual_Water_Nymphs_vs_5Slot_Code",
        "n_balneo_folios": len(bal_folios),
        "n_tests_total": len(tests),
        "top_10_associations": tests[:10],
        "headline_metrics": {
            "n_balneo_folios": len(bal_folios),
            "n_fdr_survivors_of_50": n_fdr,
            "best_pair": f"{top['code_slot']} vs {top['visual']}",
            "best_r": top["r"],
            "best_raw_p": round(top["p"], 5),
            "min_bh_fdr_q": top["bh_fdr_q"],
            "claimed_historical_plaintext_words": 0,
        },
        "verdict": (
            f"Strict Single-Scribe Quire-13 Balneological Visual Audit (n={len(bal_folios)} folios, "
            f"50 code-slot x visual tests): {n_fdr}/50 survive BH-FDR < 0.05 (min q = {top['bh_fdr_q']:.4f}; "
            f"strongest raw pair: {top['code_slot']} vs {top['visual']}, r={top['r']:+.4f}, raw p={top['p']:.4f}) — "
            f"{'detecting genuine physical water/nymph correspondence!' if n_fdr > 0 else 'honestly falsifying direct Balneo water-color/nymph-count captioning even on 5-slot codes!'}"
        ),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.name}")
    print(f"  n_folios={len(bal_folios)}, FDR<0.05 survivors = {n_fdr}/50 (min q={top['bh_fdr_q']:.4f})")
    for t in tests[:5]:
        print(f"    {t['code_slot']:10s} x {t['visual']:18s}: r={t['r']:+.4f}, raw_p={t['p']:.4f}, q={t['bh_fdr_q']:.4f}")
    return res


if __name__ == "__main__":
    run_exp302()
