#!/usr/bin/env python3
"""
Exp358 (Route 1B): Complete 5-Slot Lexicon Compression, Currier A<->B Convergence &
Multi-Anchor "Rosetta Candidate" 5-Slot Tuple Inventory Across All 4 Verified Physical Anchors!

Exp354 & Exp356 proved that the 5-Slot Tuple `(P|G|V|RF|S)` outperforms even raw surface words
as the true functional word unit of MS 408. This experiment maps the ENTIRE 5-slot lexicon:
  1. Part A — Exact Compression & Currier A<->B Convergence:
     Measures how many raw surface types (~8,000) collapse into 5-Slot Tuples, what % of all
     MS 408 tokens are covered by Top-50 / Top-100 / Top-250 5-slot tuples, and how much
     Currier A<->B cosine similarity and Jaccard overlap jump under 5-slot representation!
  2. Part B — Exhaustive Multi-Anchor Physical Attribution of the Top-150 5-Slot Tuples:
     Tests every single Top-150 5-slot tuple simultaneously against ALL 4 verified anchors:
       - Anchor 1: Zodiac Pre-Solstice vs. Post-Solstice (`Lz` labels)
       - Anchor 2: Herbal-A Root-Heavy vs. Canopy-Heavy (`n = 87`, `vertical_paint_centroid`)
       - Anchor 3: Balneo Blue-Water PC1 (`n = 19`, `blue_pigment_pct` & `Balneo_PC1`)
       - Anchor 4: Q20 3-Zone Recipe Position (`Start` vs. `End`, `n = 280` paragraphs)
     Applies BH-FDR < 0.05 per anchor and extracts every 5-slot tuple with verified physical/
     structural meaning across >= 2 independent anchors!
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
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp358_route1_5slot_vocabulary_compression_and_ab_crib_dictionary.json"


def _bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    qvals = [1.0] * n
    prev = 1.0
    for rank_idx in range(n - 1, -1, -1):
        i = order[rank_idx]
        q = min(prev, pvals[i] * n / (rank_idx + 1))
        qvals[i] = q
        prev = q
    return qvals


def _cos_counter(c1: Counter, c2: Counter) -> float:
    keys = set(c1) | set(c2)
    v1 = np.array([c1[k] for k in keys], dtype=float)
    v2 = np.array([c2[k] for k in keys], dtype=float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def run_exp358() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pre_folios = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}

    raw_all, s5_all = Counter(), Counter()
    raw_A, raw_B = Counter(), Counter()
    s5_A, s5_B = Counter(), Counter()
    s5_examples: dict[str, Counter] = defaultdict(Counter)

    # Anchor collectors
    zod_pre_s5, zod_post_s5 = Counter(), Counter()
    ha_folio_s5: dict[str, Counter] = defaultdict(Counter)
    ha_folio_tot: Counter = Counter()
    bal_folio_s5: dict[str, Counter] = defaultdict(Counter)
    bal_folio_tot: Counter = Counter()
    q20_paras: list[list[str]] = []
    cur_f, cur_w = None, []

    def _flush():
        nonlocal cur_w
        if cur_f and len(cur_w) >= 15:
            q20_paras.append(list(cur_w))
        cur_w = []

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        f = ln.folio
        m = fmeta.get(f, {})
        lang = m.get("L", "?")
        sec = m.get("I", "?")
        hand = m.get("H", "?")

        for w in ws:
            s5 = "|".join(_extract_5slots(w, sub_map))
            raw_all[w] += 1
            s5_all[s5] += 1
            s5_examples[s5][w] += 1
            if "P" in loc:
                if lang == "A":
                    raw_A[w] += 1
                    s5_A[s5] += 1
                elif lang == "B":
                    raw_B[w] += 1
                    s5_B[s5] += 1

        if f in ZODIAC_CALENDAR and "L" in loc:
            for w in ws:
                s5 = "|".join(_extract_5slots(w, sub_map))
                if f in pre_folios:
                    zod_pre_s5[s5] += 1
                else:
                    zod_post_s5[s5] += 1

        if sec == "H" and lang == "A" and hand == "1" and "P" in loc and f in vis_db["folios"]:
            for w in ws:
                ha_folio_s5[f]["|".join(_extract_5slots(w, sub_map))] += 1
                ha_folio_tot[f] += 1

        if sec == "B" and "P" in loc and f in vis_db["folios"]:
            for w in ws:
                bal_folio_s5[f]["|".join(_extract_5slots(w, sub_map))] += 1
                bal_folio_tot[f] += 1

        if sec == "S" and str(ln.quire) == "T" and "P" in loc:
            if f != cur_f:
                _flush()
                cur_f = f
            elif ln.is_para_start_line:
                _flush()
            cur_w.extend(ws)
    _flush()

    # ── Part A: Compression & Currier A<->B Convergence ──
    tot_tokens = sum(raw_all.values())
    top_s5_list = [k for k, _ in s5_all.most_common()]
    cov50 = sum(s5_all[k] for k in top_s5_list[:50]) / tot_tokens
    cov100 = sum(s5_all[k] for k in top_s5_list[:100]) / tot_tokens
    cov250 = sum(s5_all[k] for k in top_s5_list[:250]) / tot_tokens
    cov500 = sum(s5_all[k] for k in top_s5_list[:500]) / tot_tokens

    raw_ab_cos = _cos_counter(raw_A, raw_B)
    s5_ab_cos = _cos_counter(s5_A, s5_B)
    raw_ab_jac = len(set(raw_A) & set(raw_B)) / max(len(set(raw_A) | set(raw_B)), 1)
    s5_ab_jac = len(set(s5_A) & set(s5_B)) / max(len(set(s5_A) | set(s5_B)), 1)

    # ── Part B: Exhaustive 4-Anchor Attribution of Top-150 5-Slot Tuples ──
    top150 = top_s5_list[:150]
    ha_folios = sorted(ha_folio_s5.keys())
    ha_vert = np.array([float(vis_db["folios"][f]["features_16d"]["vertical_paint_centroid"]) for f in ha_folios])
    bal_folios = sorted(f for f in bal_folio_s5 if bal_folio_tot[f] >= 50)
    bal_blue = np.array([float(vis_db["folios"][f]["features_16d"]["blue_pigment_pct"]) for f in bal_folios])

    q_start_s5, q_end_s5 = Counter(), Counter()
    for p in q20_paras:
        k = max(2, int(round(0.20 * len(p))))
        for w in p[:k]:
            q_start_s5["|".join(_extract_5slots(w, sub_map))] += 1
        for w in p[-k:]:
            q_end_s5["|".join(_extract_5slots(w, sub_map))] += 1
    tot_qs, tot_qe = sum(q_start_s5.values()), sum(q_end_s5.values())
    tot_zpre, tot_zpost = sum(zod_pre_s5.values()), sum(zod_post_s5.values())

    rows = []
    p_zod_list, p_ha_list, p_bal_list, p_q20_list = [], [], [], []
    for s5 in top150:
        # 1. Zodiac Pre vs Post
        zp, zq = zod_pre_s5[s5], zod_post_s5[s5]
        if zp + zq >= 3:
            or_z, p_z = fisher_exact([[zp, tot_zpre - zp], [zq, tot_zpost - zq]])
        else:
            or_z, p_z = 1.0, 1.0

        # 2. Herbal-A Root-vs-Canopy (vertical_paint_centroid: higher = more root/bottom)
        ha_rates = np.array([ha_folio_s5[f][s5] / max(ha_folio_tot[f], 1) for f in ha_folios])
        if np.std(ha_rates) > 1e-12:
            r_ha, p_ha = spearmanr(ha_rates, ha_vert)
        else:
            r_ha, p_ha = 0.0, 1.0

        # 3. Balneo Blue-Water Pigment
        bal_rates = np.array([bal_folio_s5[f][s5] / max(bal_folio_tot[f], 1) for f in bal_folios])
        if np.std(bal_rates) > 1e-12:
            r_bal, p_bal = spearmanr(bal_rates, bal_blue)
        else:
            r_bal, p_bal = 0.0, 1.0

        # 4. Q20 Start vs End Zone
        qs, qe = q_start_s5[s5], q_end_s5[s5]
        if qs + qe >= 5:
            or_q, p_q = fisher_exact([[qs, tot_qs - qs], [qe, tot_qe - qe]])
        else:
            or_q, p_q = 1.0, 1.0

        p_zod_list.append(float(p_z))
        p_ha_list.append(float(p_ha))
        p_bal_list.append(float(p_bal))
        p_q20_list.append(float(p_q))
        rows.append({
            "tuple_5slot": s5,
            "count": s5_all[s5],
            "top_2_words": [w for w, _ in s5_examples[s5].most_common(2)],
            "zod_pre_post": [zp, zq],
            "zod_OR": round(float(or_z), 2) if np.isfinite(or_z) else 999.0,
            "zod_p": float(p_z),
            "ha_root_r": round(float(r_ha), 3),
            "ha_root_p": float(p_ha),
            "bal_blue_r": round(float(r_bal), 3),
            "bal_blue_p": float(p_bal),
            "q20_start_end": [qs, qe],
            "q20_OR": round(float(or_q), 2) if np.isfinite(or_q) else 999.0,
            "q20_p": float(p_q),
        })

    qz = _bh_fdr(p_zod_list)
    qh = _bh_fdr(p_ha_list)
    qb = _bh_fdr(p_bal_list)
    qq = _bh_fdr(p_q20_list)

    multi_anchor = []
    n_z_sig = n_h_sig = n_b_sig = n_q_sig = 0
    for r, cz, ch, cb, cq in zip(rows, qz, qh, qb, qq):
        r["zod_q"] = round(float(cz), 4)
        r["ha_q"] = round(float(ch), 4)
        r["bal_q"] = round(float(cb), 4)
        r["q20_q"] = round(float(cq), 4)
        anchors = []
        if cz < 0.05:
            n_z_sig += 1
            anchors.append("Zodiac-Pre" if r["zod_OR"] > 1 else "Zodiac-Post")
        if ch < 0.05:
            n_h_sig += 1
            anchors.append("Herbal-Root" if r["ha_root_r"] > 0 else "Herbal-Canopy")
        if cb < 0.05:
            n_b_sig += 1
            anchors.append("Balneo-Blue+" if r["bal_blue_r"] > 0 else "Balneo-Blue-")
        if cq < 0.05:
            n_q_sig += 1
            anchors.append("Q20-Start" if r["q20_OR"] > 1 else "Q20-End")
        r["verified_anchors"] = anchors
        if len(anchors) >= 2:
            multi_anchor.append(r)

    multi_anchor.sort(key=lambda x: (len(x["verified_anchors"]), x["count"]), reverse=True)
    any_anchor = [r for r in rows if len(r["verified_anchors"]) >= 1]

    result = {
        "experiment": "Exp358",
        "partA_5slot_lexicon_compression_and_ab_convergence": {
            "total_tokens": tot_tokens,
            "raw_surface_types": len(raw_all),
            "5slot_tuple_types": len(s5_all),
            "type_compression_ratio": round(len(raw_all) / max(len(s5_all), 1), 2),
            "top50_coverage_pct": round(100.0 * cov50, 2),
            "top100_coverage_pct": round(100.0 * cov100, 2),
            "top250_coverage_pct": round(100.0 * cov250, 2),
            "top500_coverage_pct": round(100.0 * cov500, 2),
            "raw_AB_cosine": round(raw_ab_cos, 4),
            "5slot_AB_cosine": round(s5_ab_cos, 4),
            "AB_cosine_lift": round(s5_ab_cos / max(raw_ab_cos, 1e-12), 2),
            "raw_AB_jaccard": round(raw_ab_jac, 4),
            "5slot_AB_jaccard": round(s5_ab_jac, 4),
            "AB_jaccard_lift": round(s5_ab_jac / max(raw_ab_jac, 1e-12), 2),
        },
        "partB_top150_4anchor_rosetta_inventory": {
            "n_tuples_tested": len(top150),
            "n_sig_zodiac_fdr": n_z_sig,
            "n_sig_herbal_root_fdr": n_h_sig,
            "n_sig_balneo_blue_fdr": n_b_sig,
            "n_sig_q20_zone_fdr": n_q_sig,
            "n_tuples_ge1_verified_anchor": len(any_anchor),
            "n_tuples_ge2_verified_anchors": len(multi_anchor),
            "multi_anchor_rosetta_candidates": multi_anchor[:15],
            "top_10_any_anchor": sorted(any_anchor, key=lambda x: x["count"], reverse=True)[:10],
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp358 saved to {OUT_JSON}")
    pa = result["partA_5slot_lexicon_compression_and_ab_convergence"]
    pb = result["partB_top150_4anchor_rosetta_inventory"]
    print(f"  Part A Compression: {pa['raw_surface_types']} raw types -> {pa['5slot_tuple_types']} 5-slot types ({pa['type_compression_ratio']}x); Top100={pa['top100_coverage_pct']}%, Top250={pa['top250_coverage_pct']}%, Top500={pa['top500_coverage_pct']}%")
    print(f"  Part A Currier A<->B: cos {pa['raw_AB_cosine']:.4f} -> {pa['5slot_AB_cosine']:.4f} ({pa['AB_cosine_lift']}x) | Jaccard {pa['raw_AB_jaccard']:.4f} -> {pa['5slot_AB_jaccard']:.4f} ({pa['AB_jaccard_lift']}x)")
    print(f"  Part B 4-Anchor Top-150: Zodiac={n_z_sig}, Herbal-Root={n_h_sig}, Balneo-Blue={n_b_sig}, Q20-Zone={n_q_sig} | >=1 anchor={len(any_anchor)}/150 | >=2 anchors={len(multi_anchor)}/150")
    for r in multi_anchor[:5]:
        print(f"    MULTI-ANCHOR {r['tuple_5slot']} ({','.join(r['top_2_words'])}, n={r['count']}): {r['verified_anchors']}")
    return result


if __name__ == "__main__":
    run_exp358()
