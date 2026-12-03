#!/usr/bin/env python3
"""
Exp340: 340-EXPERIMENT MILESTONE — Linking Zodiac Pre-Solstice (Warm/V:a) vs. Post-Solstice (Cold/V:e)
Label Vocabularies to Herbal-A/B Folios, Pharma Ingredients & Quire-20 Recipe Archetypes!

Tests the medieval astrological-botanical hypothesis ("plants & recipes grouped by zodiac/season"):
  1. Part A — Exact Surface & Peeled-Root Bridge From Zodiac Pre-Solstice (M03-M07, n=191)
     vs. Post-Solstice (M08-M12, n=153) Lz Labels into All Manuscript Prose Sections
     (Herbal-A, Herbal-B, Balneo, Pharma, Quire-20 Recipes):
     Do Pre-Solstice (V:a-rich) Zodiac roots vs. Post-Solstice (V:e-rich) Zodiac roots
     differentially land in Herbal-A vs. Balneo vs. Recipes?
  2. Part B — Quire-20 3 Recipe Archetypes (Arch0 Balneo-Fluid, Arch1 Nominal/Astro,
     Arch2 Botanical/Pharma from Exp318) on the Zodiac Warm-Cold Vowel Axis (`V:a - V:e`):
     Which Q20 recipe archetype is Warmest (highest V:a) and which is Coldest (highest V:e / S:edy)?
  3. Part C — Herbal-A Root-Heavy vs. Canopy-Heavy Folios on Zodiac Warm-Cold Root Overlap:
     Tests whether Root-Heavy Herbal-A folios (Exp328 `t`-root) preferentially share roots
     with Post-Solstice (Autumn/Winter harvest!) vs. Pre-Solstice (Spring/Summer) Zodiac labels!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, kruskal, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp340_340exp_milestone_zodiac_warm_cold_bridge_to_herbal_and_q20.json"


def run_exp340() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pre_folios = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    post_folios = {"f72v3", "f72v2", "f72v1", "f73r", "f73v"}

    def _skel(w: str) -> str:
        return _skeletonize_core(_peel_voynich_core(w), sub_map)

    pre_ws, post_ws = [], []
    sec_skels = defaultdict(Counter)
    ha_folio_skels = defaultdict(Counter)
    q20_paras = []
    cur_para = []

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.folio in ZODIAC_CALENDAR and "L" in lt:
            if ln.folio in pre_folios:
                pre_ws.extend(ws)
            elif ln.folio in post_folios:
                post_ws.extend(ws)
        if "P" in lt:
            m = fmeta.get(ln.folio, {})
            sec = m.get("I", "?")
            lang = m.get("L", "?")
            skey = "H_A" if (sec == "H" and lang == "A") else ("H_B" if (sec == "H" and lang == "B") else sec)
            for w in ws:
                sk = _skel(w)
                if len(sk) >= 2:
                    sec_skels[skey][sk] += 1
                    if skey == "H_A" and m.get("H") == "1":
                        ha_folio_skels[ln.folio][sk] += 1
            if sec == "S" and str(ln.quire) == "T":
                if lt.startswith("@P") and cur_para:
                    q20_paras.append(cur_para)
                    cur_para = []
                cur_para.extend(ws)
    if cur_para:
        q20_paras.append(cur_para)

    # Exclusive Pre-Solstice vs Exclusive Post-Solstice Zodiac Lz peeled skeletons (len >= 2)
    pre_sk_set = {_skel(w) for w in pre_ws if len(_skel(w)) >= 2}
    post_sk_set = {_skel(w) for w in post_ws if len(_skel(w)) >= 2}
    excl_pre = pre_sk_set - post_sk_set
    excl_post = post_sk_set - pre_sk_set

    # Part A: Where do Exclusive Pre-Solstice vs Exclusive Post-Solstice Zodiac roots land in Prose?
    part_a = {}
    for skey in ("H_A", "H_B", "B", "P", "S"):
        tot_s = sum(sec_skels[skey].values())
        n_pre_hits = sum(sec_skels[skey][sk] for sk in excl_pre)
        n_post_hits = sum(sec_skels[skey][sk] for sk in excl_post)
        part_a[skey] = {
            "n_prose_tokens_len2": tot_s,
            "excl_pre_zodiac_hits": n_pre_hits,
            "excl_post_zodiac_hits": n_post_hits,
            "pre_rate_pct": round(100.0 * n_pre_hits / max(1, tot_s), 2),
            "post_rate_pct": round(100.0 * n_post_hits / max(1, tot_s), 2),
            "pre_over_post_ratio": round((n_pre_hits / max(1, len(excl_pre))) / max(1e-6, (n_post_hits / max(1, len(excl_post)))), 2),
        }

    # Fisher exact: Herbal-A vs Balneo on (Pre-Solstice vs Post-Solstice Zodiac root hits)
    or_hb, fp_hb = fisher_exact([
        [part_a["H_A"]["excl_pre_zodiac_hits"], part_a["H_A"]["excl_post_zodiac_hits"]],
        [part_a["B"]["excl_pre_zodiac_hits"], part_a["B"]["excl_post_zodiac_hits"]],
    ])
    or_hs, fp_hs = fisher_exact([
        [part_a["H_A"]["excl_pre_zodiac_hits"], part_a["H_A"]["excl_post_zodiac_hits"]],
        [part_a["S"]["excl_pre_zodiac_hits"], part_a["S"]["excl_post_zodiac_hits"]],
    ])

    # Part B: Quire-20 Recipes (n >= 15 words) — V:a, V:e, S:edy & Pre/Post Zodiac Root Affinity
    # Classify each Q20 recipe into its closest Exp318 archetype via its 3-marker signature:
    # Arch0 (Balneo-Fluid): high S:edy + P:qo; Arch1 (Nominal/Astro): high P:o + S:y/S:r/V:a; Arch2 (Botanical): high P:ch/P:sh + RF:h
    q20_rows = []
    for para in q20_paras:
        if len(para) < 15:
            continue
        c = Counter()
        pre_h, post_h = 0, 0
        for w in para:
            for ft in _extract_5slots(w, sub_map):
                c[ft] += 1
            sk = _skel(w)
            if sk in excl_pre:
                pre_h += 1
            elif sk in excl_post:
                post_h += 1
        n = len(para)
        s0 = (c["S:edy"] + c["P:qo"]) / n
        s1 = (c["P:o"] + c["S:ar"] + c["S:al"]) / n
        s2 = (c["P:ch"] + c["P:sh"] + c["RF:h"]) / n
        arch = int(np.argmax([s0, s1, s2]))
        q20_rows.append({
            "arch": arch,
            "V_a": 100.0 * c["V:a"] / n,
            "V_e": 100.0 * c["V:e"] / n,
            "a_minus_e": 100.0 * (c["V:a"] - c["V:e"]) / n,
            "S_edy": 100.0 * c["S:edy"] / n,
            "pre_rate": 100.0 * pre_h / n,
            "post_rate": 100.0 * post_h / n,
        })

    arch_names = {0: "Arch0_Balneo_Fluid", 1: "Arch1_Nominal_Astro", 2: "Arch2_Botanical_Pharma"}
    part_b = {}
    groups_ae = []
    for a_id in (0, 1, 2):
        sub = [r for r in q20_rows if r["arch"] == a_id]
        groups_ae.append([r["a_minus_e"] for r in sub])
        part_b[arch_names[a_id]] = {
            "n_recipes": len(sub),
            "mean_Va_pct": round(float(np.mean([r["V_a"] for r in sub])), 2),
            "mean_Ve_pct": round(float(np.mean([r["V_e"] for r in sub])), 2),
            "mean_a_minus_e_pp": round(float(np.mean([r["a_minus_e"] for r in sub])), 2),
            "mean_S_edy_pct": round(float(np.mean([r["S_edy"] for r in sub])), 2),
            "mean_pre_zodiac_pct": round(float(np.mean([r["pre_rate"] for r in sub])), 2),
            "mean_post_zodiac_pct": round(float(np.mean([r["post_rate"] for r in sub])), 2),
        }
    kw_h, kw_p = kruskal(*groups_ae)

    # Part C: Scribe-1 Herbal-A Root-Heavy vs Canopy-Heavy on Pre- vs Post-Solstice Zodiac Root Overlap
    v_folios = vis_db.get("folios", {})
    s1_fols = sorted(f for f in ha_folio_skels if f in v_folios and sum(ha_folio_skels[f].values()) >= 20)
    pre_r, post_r, vert_c, root_c = [], [], [], []
    for f in s1_fols:
        tot = sum(ha_folio_skels[f].values())
        pre_r.append(sum(ha_folio_skels[f][sk] for sk in excl_pre) / tot)
        post_r.append(sum(ha_folio_skels[f][sk] for sk in excl_post) / tot)
        vert_c.append(float(v_folios[f]["features_16d"]["vertical_paint_centroid"]))
        root_c.append(float(v_folios[f]["features_16d"]["root_to_canopy_ratio"]))
    diff_pp = np.array(pre_r) - np.array(post_r)
    r_v, p_v = spearmanr(diff_pp, vert_c)
    r_rc, p_rc = spearmanr(diff_pp, root_c)

    out = {
        "experiment": "Exp340_340Exp_Milestone_Zodiac_Warm_Cold_Bridge_To_Herbal_And_Q20",
        "n_excl_pre_zodiac_roots": len(excl_pre),
        "n_excl_post_zodiac_roots": len(excl_post),
        "partA_zodiac_pre_vs_post_roots_in_prose_sections": part_a,
        "partA_herbalA_vs_balneo_pre_post_fisher": {"odds_ratio": round(float(or_hb), 3), "p": float(fp_hb)},
        "partA_herbalA_vs_recipes_pre_post_fisher": {"odds_ratio": round(float(or_hs), 3), "p": float(fp_hs)},
        "partB_q20_archetypes_on_zodiac_vowel_axis": part_b,
        "partB_q20_kruskal_a_minus_e": {"H": round(float(kw_h), 2), "p": float(kw_p)},
        "partC_herbalA_pre_minus_post_zodiac_vs_root_visuals": {
            "n_folios": len(s1_fols),
            "vs_vert_centroid_r": round(float(r_v), 4),
            "vs_vert_centroid_p": float(p_v),
            "vs_root_to_canopy_r": round(float(r_rc), 4),
            "vs_root_to_canopy_p": float(p_rc),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== PART A: EXCLUSIVE PRE ({len(excl_pre)}) vs POST ({len(excl_post)}) ZODIAC ROOTS IN PROSE ===")
    for k, v in part_a.items():
        print(f"  {k:4s}: Pre={v['pre_rate_pct']:5.2f}% ({v['excl_pre_zodiac_hits']:4d}) | Post={v['post_rate_pct']:5.2f}% ({v['excl_post_zodiac_hits']:4d}) | norm Pre/Post={v['pre_over_post_ratio']:.2f}x")
    print(f"  Herbal-A vs Balneo  Pre/Post Fisher: OR={or_hb:.3f}, p={fp_hb:.2e}")
    print(f"  Herbal-A vs Recipes Pre/Post Fisher: OR={or_hs:.3f}, p={fp_hs:.2e}")
    print(f"\n=== PART B: Q20 ARCHETYPES ON ZODIAC (V:a - V:e) AXIS (Kruskal H={kw_h:.2f}, p={kw_p:.2e}) ===")
    for k, v in part_b.items():
        print(f"  {k:24s} (n={v['n_recipes']:3d}): V:a={v['mean_Va_pct']:5.1f}% | V:e={v['mean_Ve_pct']:5.1f}% | (a-e)={v['mean_a_minus_e_pp']:+6.1f} | PreZ={v['mean_pre_zodiac_pct']:4.1f}% vs PostZ={v['mean_post_zodiac_pct']:4.1f}%")
    print(f"\n=== PART C: HERBAL-A (Pre-Post Zodiac) vs ROOT VISUALS (n={len(s1_fols)}) ===")
    print(f"  vert_centroid r={r_v:+.4f} (p={p_v:.4f}) | root_to_canopy r={r_rc:+.4f} (p={p_rc:.4f})")
    return out


if __name__ == "__main__":
    run_exp340()
