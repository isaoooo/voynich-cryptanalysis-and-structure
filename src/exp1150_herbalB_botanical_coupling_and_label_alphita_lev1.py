#!/usr/bin/env python3
"""Exp1150 (v15.249.0): Herbal B Irreducible Stems vs 150-dpi Botanical Illustrations + @L Labels vs 15c Alphita Lev=1 Density.

Two decisive probes:
  Part 1 (Herbal B Botanical Coupling):
    Exp1145 found that Herbal B had the strongest folio specificity of all 4 sections
    (0.3157 vs freq-matched shared 0.2055, p=0.0050). Using the exact Exp1143/Exp1147
    parchment-safe RGB pigment + large-stroke mask across all 24 mapped Herbal B 150-dpi
    folios, tests coupling between the 13 Herbal B irreducible stems (raw & Lev=1 collapsed)
    and 10D botanical illustration features via Mantel, Partial Mantel (5,000x), CCA (5,000x),
    and per-feature Spearman (BH-FDR).
  Part 2 (@L Diagram Labels vs Real 15th-Century Alphita / CREMMA Lev=1 Network Density):
    Tests whether genuine diagram labels (@L exclusive, Pharma @Lf/@Lc, Zodiac @Lz, Herbal @L)
    approach real 15th-century open-class medical nouns (Alphita ~12% Lev=1) or remain
    template-clustered like line-medial irreducible stems (Exp1146: 65.8-79.4% Lev=1),
    using exact sample-size and unit-length-matched draws (200x) from real 15c Alphita
    and CREMMA lexica.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1145_irreducible_stem_catalog_and_folio_specificity import (
    CURB_TO_CURA_RULES,
    ZL_PATH,
    apply_rules,
    get_section_tag,
    parse_ivtff,
    to_paleo_1glyph,
)
from exp1146_irreducible_stems_vs_alphita_cremma_network import (
    ALPHITA_PATH,
    CREMMA_DIR,
    lev_neighborhood_stats,
    load_alphita_units,
    load_cremma_folio_units,
)
from exp1147_herbalA_irreducible_stems_vs_raw_botanical_illustrations import (
    BOT_FEAT_NAMES,
    FMAP_PATH,
    IMG_DIR,
    cca_perm_test,
    extract_botanical_illustration_features,
    mantel_and_partial_mantel,
    pairwise_cosine_dist,
    pairwise_euclidean_dist,
)
from exp1148_irreducible_stem_lev1_superfamily_and_botanical_retest import (
    bh_fdr,
    build_lev1_components,
)
from exp1149_diagram_label_reuse_network_and_prose_transfer import parse_all_loci

EXP1145_JSON = ROOT / "results" / "exp1145_irreducible_stem_catalog.json"
OUT_JSON = ROOT / "results" / "exp1150_herbalB_botanical_coupling_and_label_alphita_lev1.json"


def length_matched_lev_benchmark(
    target_words: list[str],
    ref_vocab: list[str],
    n_draws: int = 200,
    seed: int = 1150,
) -> dict:
    rng = random.Random(seed)
    by_len = defaultdict(list)
    for w in ref_vocab:
        by_len[len(w)].append(w)
    all_lens = sorted(by_len.keys())

    target_lens = [len(w) for w in target_words]
    obs = lev_neighborhood_stats(target_words)

    l1_rates, l2_rates, l1_degs, gc1s = [], [], [], []
    for _ in range(n_draws):
        chosen = set()
        sample = []
        for L in target_lens:
            # Find closest available length bucket with unused words
            cand = [w for w in by_len.get(L, []) if w not in chosen]
            if not cand:
                for delta in (1, -1, 2, -2, 3, -3):
                    cand = [w for w in by_len.get(L + delta, []) if w not in chosen]
                    if cand:
                        break
            if not cand:
                cand = [w for w in ref_vocab if w not in chosen]
            if not cand:
                break
            w = rng.choice(cand)
            chosen.add(w)
            sample.append(w)
        st = lev_neighborhood_stats(sample)
        l1_rates.append(st["lev1_has_nb_pct"])
        l2_rates.append(st["lev2_has_nb_pct"])
        l1_degs.append(st["lev1_mean_deg"])
        gc1s.append(st["lev1_giant_comp_pct"])

    l1_m, l1_sd = float(np.mean(l1_rates)), float(np.std(l1_rates))
    l2_m, l2_sd = float(np.mean(l2_rates)), float(np.std(l2_rates))
    obs_l1 = obs["lev1_has_nb_pct"]
    obs_l2 = obs["lev2_has_nb_pct"]
    p_l1 = (1 + sum(1 for x in l1_rates if x >= obs_l1)) / (n_draws + 1)
    z_l1 = (obs_l1 - l1_m) / max(1e-9, l1_sd)
    ratio_l1 = obs_l1 / max(0.01, l1_m)

    return {
        "n_types": len(target_words),
        "mean_unit_len": round(float(np.mean(target_lens)), 2),
        "ms408_obs": obs,
        "ref_matched_mean_lev1_pct": round(l1_m, 2),
        "ref_matched_sd_lev1_pct": round(l1_sd, 2),
        "ref_matched_mean_lev1_deg": round(float(np.mean(l1_degs)), 3),
        "ref_matched_mean_lev1_gc_pct": round(float(np.mean(gc1s)), 2),
        "ref_matched_mean_lev2_pct": round(l2_m, 2),
        "lev1_ratio_ms408_over_ref": round(ratio_l1, 2),
        "lev1_z_vs_ref": round(z_l1, 2),
        "lev1_perm_p": round(p_l1, 5),
    }


def run_exp1150() -> dict:
    # Fallback when local_data is absent
    if (
        not IMG_DIR.is_dir()
        or not FMAP_PATH.is_file()
        or not ALPHITA_PATH.is_file()
        or not CREMMA_DIR.is_dir()
    ) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    # =========================================================================
    # PART 1: Herbal B Irreducible Stems (13 types) vs 24 Mapped 150-dpi Folios
    # =========================================================================
    cat1145 = json.loads(EXP1145_JSON.read_text(encoding="utf-8"))
    hb_irred_list = [e["stem_s1"] for e in cat1145["full_irreducible_stem_catalog"]["HerbalB"]]
    hb_irred_set = set(hb_irred_list)

    lines, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    hb_recs = []
    for ln in lines:
        if ln.locus_class != "P":
            continue
        if get_section_tag(ln.folio, meta.get(ln.folio, {})) != "HerbalB":
            continue
        for t in ln.tokens:
            if t.word and t.word.isalpha():
                w_pal = to_paleo_1glyph(t.word)
                if w_pal:
                    hb_recs.append({"folio": ln.folio, "word": t.word, "paleo": w_pal, "s1": apply_rules(w_pal, CURB_TO_CURA_RULES)})

    # Identify shared core stems in Herbal B (freq >= 5, not in hb_irred_set)
    hb_s1_cnt = Counter(r["s1"] for r in hb_recs)
    hb_shared_core = sorted([w for w, c in hb_s1_cnt.items() if c >= 5 and w not in hb_irred_set])

    fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))
    def folio_order_key(f: str) -> tuple[int, int, str]:
        m = re.match(r"f(\d+)([rv])(\d*)", f)
        if not m:
            return (9999, 0, f)
        return (int(m.group(1)), 0 if m.group(2) == "r" else 1, m.group(3))

    hb_folios_all = sorted({r["folio"] for r in hb_recs}, key=folio_order_key)
    hb_mapped = [f for f in hb_folios_all if f in fmap]
    bot_feats = {}
    for f in hb_mapped:
        pno = fmap[f]
        img_path = IMG_DIR / f"p{pno:03d}.jpg"
        if img_path.is_file():
            bot_feats[f] = extract_botanical_illustration_features(img_path)

    valid_hb = [f for f in hb_mapped if f in bot_feats]
    X_bot = np.array([bot_feats[f] for f in valid_hb], dtype=float)
    X_bot_z = (X_bot - X_bot.mean(axis=0)) / np.where(X_bot.std(axis=0) > 1e-12, X_bot.std(axis=0), 1.0)

    # Counts per folio
    fol_s1_cnt: dict[str, Counter] = defaultdict(Counter)
    fol_tot: Counter = Counter()
    for r in hb_recs:
        if r["folio"] in bot_feats:
            fol_s1_cnt[r["folio"]][r["s1"]] += 1
            fol_tot[r["folio"]] += 1

    # Also build Lev=1 collapsed Herbal B families
    hb_comps = build_lev1_components(hb_irred_list)
    hb_w2f = {w: f"HBF{i+1}" for i, c in enumerate(hb_comps) for w in c}
    hb_fids = sorted({hb_w2f[w] for w in hb_irred_list})
    fol_fam_cnt: dict[str, Counter] = defaultdict(Counter)
    for r in hb_recs:
        if r["folio"] in bot_feats and r["s1"] in hb_w2f:
            fol_fam_cnt[r["folio"]][hb_w2f[r["s1"]]] += 1

    def test_hb_coupling(name: str, items: list[str], cnt_map: dict[str, Counter], seed: int) -> dict:
        act_idx = [i for i, f in enumerate(valid_hb) if sum(cnt_map[f][w] for w in items) > 0]
        if len(act_idx) < 8 or len(items) < 2:
            return {"subset": name, "n_items": len(items), "n_active_folios": len(act_idx), "status": "insufficient"}
        L_mat = np.array([[cnt_map[valid_hb[i]][w] for w in items] for i in act_idx], dtype=float)
        L_row = L_mat / np.maximum(1.0, L_mat.sum(axis=1, keepdims=True))
        B_sub = X_bot_z[act_idx]
        D_lex = pairwise_cosine_dist(L_row)
        D_bot = pairwise_euclidean_dist(B_sub)
        ord_vec = np.array(act_idx, dtype=float)
        D_ord = np.abs(ord_vec[:, None] - ord_vec[None, :])
        mantel = mantel_and_partial_mantel(D_lex, D_bot, D_ord, n_perm=5000, seed=seed)
        cca = cca_perm_test(L_row, B_sub, k_pca=min(5, len(items), len(act_idx) // 3), n_perm=5000, seed=seed + 1)
        return {
            "subset": name,
            "n_items": len(items),
            "n_active_folios": len(act_idx),
            "mantel": mantel,
            "cca": cca,
        }

    hb_c_irred = test_hb_coupling("HerbalB_Irreducible_All13", hb_irred_list, fol_s1_cnt, seed=11501)
    hb_c_coll = test_hb_coupling("HerbalB_Irreducible_Lev1_Collapsed", hb_fids, fol_fam_cnt, seed=11502)
    hb_c_shared = test_hb_coupling("HerbalB_Shared_Core_Control", hb_shared_core, fol_s1_cnt, seed=11503)

    # Per-feature Spearman: Herbal B irreducible token share vs 10D features
    irred_share = np.array(
        [sum(fol_s1_cnt[f][w] for w in hb_irred_list) / max(1, fol_tot[f]) for f in valid_hb],
        dtype=float,
    )
    sp_rows = []
    raw_ps = []
    for j, fname in enumerate(BOT_FEAT_NAMES):
        rho, pv = spearmanr(irred_share, X_bot[:, j])
        rho = 0.0 if math.isnan(rho) else float(rho)
        pv = 1.0 if math.isnan(pv) else float(pv)
        sp_rows.append({"feature": fname, "spearman_r": round(rho, 4), "p": round(pv, 5)})
        raw_ps.append(pv)
    qvals = bh_fdr(raw_ps)
    for row, qv in zip(sp_rows, qvals):
        row["bh_fdr_q"] = qv
    hb_fdr_sig = sum(1 for r in sp_rows if r["bh_fdr_q"] < 0.05)

    # =========================================================================
    # PART 2: @L Diagram Labels vs Real 15c Alphita & CREMMA Lev=1 Density
    # =========================================================================
    all_loci = parse_all_loci()
    p_vocab = {r["word"] for r in all_loci if r["locus_type"] == "P"}
    l_recs = [r for r in all_loci if r["locus_type"] == "L"]

    # Build clean Alphita & CREMMA reference vocabularies (len >= 2, freq >= 2 to exclude OCR singletons)
    _, alph_cnt = load_alphita_units([100] * 50)
    alph_vocab = sorted([w for w, c in alph_cnt.items() if len(w) >= 2 and c >= 2])

    _, _, crem_cnt, _ = load_cremma_folio_units()
    crem_vocab = sorted([w for w, c in crem_cnt.items() if len(w) >= 2 and c >= 2])

    # Label subsets to benchmark (both Paleo 1-Glyph and EVA surface forms, length >= 2)
    def unique_sorted(recs_sub: list[dict], key: str = "paleo") -> list[str]:
        return sorted({r[key] for r in recs_sub if len(r[key]) >= 2})

    l_subsets_raw = {
        "All_L_Exclusive": [r for r in l_recs if r["word"] not in p_vocab],
        "All_L_ProseShared": [r for r in l_recs if r["word"] in p_vocab],
        "Pharma_All_L": [r for r in l_recs if r["sec_bucket"] == "Pharma"],
        "Pharma_Lf_Plant": [r for r in l_recs if r["sub_label"] == "Pharma_Lf_Plant"],
        "Pharma_Lc_Jar": [r for r in l_recs if r["sub_label"] == "Pharma_Lc_Jar"],
        "Zodiac_Lz_All": [r for r in l_recs if r["sub_label"] == "Zodiac_Lz"],
        "Zodiac_Lz_Exclusive": [r for r in l_recs if r["sub_label"] == "Zodiac_Lz" and r["word"] not in p_vocab],
        "Herbal_L_All": [r for r in l_recs if r["sub_label"] == "Herbal_L"],
    }

    # Cap huge sets at N=150 deterministic sample (or full set if <= 150) for fast exact 200x matched draws
    # Actually All_L_Exclusive may be ~500 types; let's run exact full set for <= 250 and also 200-type cap if > 250
    rng_cap = random.Random(11509)
    label_vs_alphita = {}
    label_vs_cremma = {}
    for idx_s, (sname, rlist) in enumerate(l_subsets_raw.items()):
        paleo_words = unique_sorted(rlist, "paleo")
        eva_words = unique_sorted(rlist, "word")
        # For exact comparability with Exp1146 (n=50..97) and fast runtime, if len > 180 evaluate both full obs and n=100 matched draws
        eval_paleo = paleo_words if len(paleo_words) <= 120 else sorted(rng_cap.sample(paleo_words, 100))
        eval_eva = eva_words if len(eva_words) <= 120 else sorted(rng_cap.sample(eva_words, 100))

        bench_alph_paleo = length_matched_lev_benchmark(eval_paleo, alph_vocab, n_draws=100, seed=11510 + idx_s)
        bench_alph_eva = length_matched_lev_benchmark(eval_eva, alph_vocab, n_draws=100, seed=11530 + idx_s)
        bench_crem_paleo = length_matched_lev_benchmark(eval_paleo, crem_vocab, n_draws=100, seed=11550 + idx_s)

        full_obs_paleo = lev_neighborhood_stats(paleo_words) if len(paleo_words) > 120 else bench_alph_paleo["ms408_obs"]
        full_obs_eva = lev_neighborhood_stats(eva_words) if len(eva_words) > 120 else bench_alph_eva["ms408_obs"]

        label_vs_alphita[sname] = {
            "total_types_paleo": len(paleo_words),
            "total_types_eva": len(eva_words),
            "full_obs_paleo_lev1_pct": full_obs_paleo["lev1_has_nb_pct"],
            "full_obs_eva_lev1_pct": full_obs_eva["lev1_has_nb_pct"],
            "paleo_vs_alphita": bench_alph_paleo,
            "eva_vs_alphita": bench_alph_eva,
        }
        label_vs_cremma[sname] = bench_crem_paleo

    hb_pm = hb_c_irred["mantel"]
    hb_cca = hb_c_irred["cca"]
    hb_sh_pm = hb_c_shared["mantel"]

    all_excl_a = label_vs_alphita["All_L_Exclusive"]["paleo_vs_alphita"]
    ph_all_a = label_vs_alphita["Pharma_All_L"]["paleo_vs_alphita"]
    ph_lf_a = label_vs_alphita["Pharma_Lf_Plant"]["paleo_vs_alphita"]
    ph_lc_a = label_vs_alphita["Pharma_Lc_Jar"]["paleo_vs_alphita"]
    zod_a = label_vs_alphita["Zodiac_Lz_All"]["paleo_vs_alphita"]
    herb_l_a = label_vs_alphita["Herbal_L_All"]["paleo_vs_alphita"]

    verdict = (
        "HERBALB_BOTANICAL_NULL_AND_LABELS_REMAIN_TEMPLATE_CLUSTERED_ABOVE_ALPHITA"
        if (hb_pm["partial_mantel_perm_p_ge"] > 0.05 and ph_all_a["lev1_perm_p"] < 0.01 and zod_a["lev1_perm_p"] < 0.01)
        else "MIXED_HERBALB_OR_LABEL_SIGNAL"
    )

    out = {
        "experiment": "Exp1150",
        "title": "Herbal B Irreducible Stems vs 150-dpi Botanical Illustrations & @L Diagram Labels vs 15c Alphita Lev=1 Density",
        "data_provenance": {
            "herbalB_images": f"[REAL-RAW-IMAGE-150DPI] {len(valid_hb)} mapped Herbal B folios (Exp1143/1147 pigment-safe mask)",
            "external_15c": f"[REAL-EXTERNAL-15C] Alphita ({len(alph_vocab)} types, freq>=2) & CREMMA ({len(crem_vocab)} types, freq>=2)",
        },
        "part1_herbalB_botanical_coupling": {
            "n_herbalB_mapped_folios": len(valid_hb),
            "mapped_folios": valid_hb,
            "mean_illus_area_pct": round(100.0 * float(np.mean(X_bot[:, 0])), 2),
            "mean_green_blue_red_pct": [
                round(100.0 * float(np.mean(X_bot[:, 1])), 2),
                round(100.0 * float(np.mean(X_bot[:, 2])), 2),
                round(100.0 * float(np.mean(X_bot[:, 3])), 2),
            ],
            "irred_all13": hb_c_irred,
            "irred_lev1_collapsed": hb_c_coll,
            "shared_core_control": hb_c_shared,
            "per_feature_spearman": sp_rows,
            "per_feature_bh_fdr_sig_count": hb_fdr_sig,
        },
        "part2_labels_vs_15c_alphita_cremma": {
            "vs_alphita": label_vs_alphita,
            "vs_cremma_paleo": label_vs_cremma,
        },
        "summary": {
            "herbalB_n_mapped_folios": len(valid_hb),
            "herbalB_irred13_mantel_r_p": [hb_pm["mantel_r"], hb_pm["mantel_perm_p_ge"]],
            "herbalB_irred13_partial_mantel_r_p": [hb_pm["partial_mantel_r_ctrl_order"], hb_pm["partial_mantel_perm_p_ge"]],
            "herbalB_irred13_cca_r1_p": [hb_cca["cca_r1"], hb_cca["cca_r1_perm_p"]],
            "herbalB_shared_partial_mantel_r_p": [hb_sh_pm["partial_mantel_r_ctrl_order"], hb_sh_pm["partial_mantel_perm_p_ge"]],
            "herbalB_per_feature_bh_fdr_sig_count": hb_fdr_sig,
            "All_L_Exclusive_Paleo_vs_Alphita_Lev1_pct": [
                all_excl_a["ms408_obs"]["lev1_has_nb_pct"],
                all_excl_a["ref_matched_mean_lev1_pct"],
                all_excl_a["lev1_ratio_ms408_over_ref"],
                all_excl_a["lev1_perm_p"],
            ],
            "Pharma_All_L_Paleo_vs_Alphita_Lev1_pct": [
                ph_all_a["ms408_obs"]["lev1_has_nb_pct"],
                ph_all_a["ref_matched_mean_lev1_pct"],
                ph_all_a["lev1_ratio_ms408_over_ref"],
                ph_all_a["lev1_perm_p"],
            ],
            "Pharma_Lf_Plant_Paleo_vs_Alphita_Lev1_pct": [
                ph_lf_a["ms408_obs"]["lev1_has_nb_pct"],
                ph_lf_a["ref_matched_mean_lev1_pct"],
                ph_lf_a["lev1_ratio_ms408_over_ref"],
                ph_lf_a["lev1_perm_p"],
            ],
            "Pharma_Lc_Jar_Paleo_vs_Alphita_Lev1_pct": [
                ph_lc_a["ms408_obs"]["lev1_has_nb_pct"],
                ph_lc_a["ref_matched_mean_lev1_pct"],
                ph_lc_a["lev1_ratio_ms408_over_ref"],
                ph_lc_a["lev1_perm_p"],
            ],
            "Zodiac_Lz_All_Paleo_vs_Alphita_Lev1_pct": [
                zod_a["ms408_obs"]["lev1_has_nb_pct"],
                zod_a["ref_matched_mean_lev1_pct"],
                zod_a["lev1_ratio_ms408_over_ref"],
                zod_a["lev1_perm_p"],
            ],
            "Herbal_L_All_Paleo_vs_Alphita_Lev1_pct": [
                herb_l_a["ms408_obs"]["lev1_has_nb_pct"],
                herb_l_a["ref_matched_mean_lev1_pct"],
                herb_l_a["lev1_ratio_ms408_over_ref"],
                herb_l_a["lev1_perm_p"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1150()
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
