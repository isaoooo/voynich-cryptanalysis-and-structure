#!/usr/bin/env python3
"""
Exp443: Testing Herbal-A's High-IDF Line-Opening Headers (w0) Against Pharma Lf Labels
and Objective 16D Beinecke PDF Plant Visual Descriptors!

Exp441 revealed that Herbal-A w0 line-openers are massively more page-specific than medial
words (IDF 4.24b vs 3.29b, p=7.4e-35). Stripping away all medial/line-final words, tests:
  1. Do Herbal-A w0 headers overlap with Pharma Lf plant-part labels (f88r-f102v) MORE or
     LESS than Herbal-A medial words? (Fisher exact OR + p on both unique types & tokens).
  2. Within Scribe-1 Currier-A Herbal (n=87 folios), do w0-only 5-dial header features
     (P:o, P:ch, P:sh, S:or, S:ol, G:t, G:k, G:p) correlate with 8 core objective visual
     traits (root_to_canopy_ratio, vertical_paint_centroid, bot_root_paint_pct,
     top_canopy_paint_pct, green_foliage_pct, blue_pigment_pct, red_crimson_pct,
     canopy_blossom_color_pct) after BH-FDR across all 64 pairs?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp443_herbalA_w0_headers_vs_pharma_lf_and_16d_visuals.json"

W0_FEATS = ["P:o", "P:ch", "P:sh", "S:or", "S:ol", "G:t", "G:k", "G:p"]
VIS_TRAITS = [
    "root_to_canopy_ratio",
    "vertical_paint_centroid",
    "bot_root_paint_pct",
    "top_canopy_paint_pct",
    "green_foliage_pct",
    "blue_pigment_pct",
    "red_crimson_pct",
    "canopy_blossom_color_pct",
]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rev_i, idx in enumerate(order[::-1]):
        rank = m - rev_i
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def run_exp443() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc.get("folios", {})
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    w0_toks, med_toks = [], []
    s1_w0_by_f = defaultdict(list)

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif ln.section == "H" and "P" in lt and str(ln.language) == "A" and len(ws) >= 4:
            w0_toks.append(ws[0])
            med_toks.extend(ws[1:-1])
            if str(ln.hand) == "1":
                s1_w0_by_f[ln.folio].append(ws[0])

    # 1. Pharma Lf overlap: w0 vs Medial (tokens AND unique types)
    w0_lf_tok = sum(1 for w in w0_toks if w in lf_set)
    med_lf_tok = sum(1 for w in med_toks if w in lf_set)
    or_tok, p_tok = fisher_exact([[w0_lf_tok, len(w0_toks) - w0_lf_tok], [med_lf_tok, len(med_toks) - med_lf_tok]])

    w0_types, med_types = set(w0_toks), set(med_toks)
    w0_lf_typ = len(w0_types & lf_set)
    med_lf_typ = len(med_types & lf_set)
    or_typ, p_typ = fisher_exact([[w0_lf_typ, len(w0_types) - w0_lf_typ], [med_lf_typ, len(med_types) - med_lf_typ]])

    # 2. w0-only 8 features x 8 visual traits across Scribe-1 Herbal-A folios (n >= 5 lines)
    folios = sorted(f for f in s1_w0_by_f if f in v_folios and len(s1_w0_by_f[f]) >= 5)
    pairs = []
    for feat in W0_FEATS:
        f_vals = []
        for f in folios:
            ws = s1_w0_by_f[f]
            rate = sum(1 for w in ws if feat in _extract_5slots(w, sub_map)) / len(ws)
            f_vals.append(rate)
        for tr in VIS_TRAITS:
            t_vals = [float(v_folios[f]["features_16d"][tr]) for f in folios]
            rv, pv = spearmanr(f_vals, t_vals)
            pairs.append({
                "w0_feature": feat,
                "visual_trait": tr,
                "spearman_r": round(float(rv), 4),
                "p_value": round(float(pv), 5),
            })

    qvals = _bh_fdr([p["p_value"] for p in pairs])
    for p, qv in zip(pairs, qvals):
        p["bh_q"] = round(qv, 4)
    pairs.sort(key=lambda x: x["p_value"])
    n_fdr = sum(1 for p in pairs if p["bh_q"] < 0.05)
    n_raw = sum(1 for p in pairs if p["p_value"] < 0.05)

    result = {
        "experiment": "Exp443",
        "w0_vs_medial_pharma_Lf_overlap": {
            "w0_token_Lf_pct": round(w0_lf_tok / max(len(w0_toks), 1) * 100.0, 2),
            "medial_token_Lf_pct": round(med_lf_tok / max(len(med_toks), 1) * 100.0, 2),
            "token_OR": round(float(or_tok), 3),
            "token_fisher_p": float(f"{p_tok:.3e}"),
            "w0_type_Lf_pct": round(w0_lf_typ / max(len(w0_types), 1) * 100.0, 2),
            "medial_type_Lf_pct": round(med_lf_typ / max(len(med_types), 1) * 100.0, 2),
            "type_OR": round(float(or_typ), 3),
            "type_fisher_p": round(float(p_typ), 4),
        },
        "w0_8feat_x_8visual_scan_scribe1_herbalA": {
            "n_folios": len(folios),
            "n_pairs": len(pairs),
            "raw_p_lt_005": n_raw,
            "bh_fdr_lt_005": n_fdr,
            "min_bh_q": pairs[0]["bh_q"] if pairs else 1.0,
            "top6_pairs": pairs[:6],
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp443 (Herbal-A w0 Headers vs Pharma Lf & 16D Visuals) saved to {OUT_JSON}")
    ol = result["w0_vs_medial_pharma_Lf_overlap"]
    print(f"  Pharma Lf overlap: w0 tok={ol['w0_token_Lf_pct']}% vs med={ol['medial_token_Lf_pct']}% (OR={ol['token_OR']:.3f}, p={ol['token_fisher_p']:.2e}) | types {ol['w0_type_Lf_pct']}% vs {ol['medial_type_Lf_pct']}% (p={ol['type_fisher_p']:.4f})")
    vs = result["w0_8feat_x_8visual_scan_scribe1_herbalA"]
    print(f"  w0 x 8 Visuals (n={vs['n_folios']} folios, 64 pairs): raw p<0.05={n_raw}/64 | BH-FDR<0.05={n_fdr}/64 (min q={vs['min_bh_q']:.4f})")
    for row in vs["top6_pairs"][:3]:
        print(f"    {row['w0_feature']:5s} x {row['visual_trait']:24s}: r={row['spearman_r']:+.4f} (p={row['p_value']:.5f}, q={row['bh_q']:.4f})")
    return result


if __name__ == "__main__":
    run_exp443()
