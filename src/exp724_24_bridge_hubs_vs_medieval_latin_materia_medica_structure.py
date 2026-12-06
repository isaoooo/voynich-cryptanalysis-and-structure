#!/usr/bin/env python3
"""
Exp724 (Core Bet): 24 Pharma @Lf Bridge Hubs vs Authentic Medieval Latin Materia Medica
=======================================================================================
Since Exp721 showed statistical gates alone are nearly saturated (adversarial hoaxes hit 6/7),
we pivot to cross-section physical-anchor geometry: compare the 3-section bridge signature of
MS 408's 24 Pharma @Lf pure-content stems (Herbal-A <-> Q20 Recipes) directly against:
  1. Authentic Medieval Latin Materia Medica (Macer Floridus 77 herbal chapters <-> Apicius recipes)
     using generic materia-medica ingredients (water, wine, oil, honey, root, leaf, seed, salt, etc.)
  2. Negative Control: Macer Floridus Herbal <-> Vitruvius Architecture (unrelated technical treatise)
  3. Procedural Null: Flat Zipf Topic-Free Bag matched in vocabulary & folio counts
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def lat_stem(w: str) -> str:
    w = "".join(c for c in w.lower() if c.isalpha())
    for suf in ("ibus", "orum", "arum", "tur", "tis", "nt", "is", "us", "um", "am", "em", "ae", "as", "os", "es", "a", "e", "i", "o", "u"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def gini_coeff(vals: list[float]) -> float:
    a = np.sort(np.array(vals, dtype=float))
    if len(a) == 0 or a.sum() == 0:
        return 0.0
    idx = np.arange(1, len(a) + 1)
    return float((2.0 * np.sum(idx * a) / (len(a) * np.sum(a))) - (len(a) + 1) / len(a))


def bridge_profile(name: str, sec1_docs: list[list[str]], sec2_docs: list[list[str]], bridge_stems: list[str], bg_stems: list[str]) -> dict:
    n1, n2 = len(sec1_docs), len(sec2_docs)
    df1, df2 = Counter(), Counter()
    tf1, tf2 = Counter(), Counter()
    for d in sec1_docs:
        tf1.update(d)
        for w in set(d):
            df1[w] += 1
    for d in sec2_docs:
        tf2.update(d)
        for w in set(d):
            df2[w] += 1

    b_df1_pct = [100.0 * df1[w] / max(n1, 1) for w in bridge_stems]
    b_df2_pct = [100.0 * df2[w] / max(n2, 1) for w in bridge_stems]
    bg_df1_pct = [100.0 * df1[w] / max(n1, 1) for w in bg_stems]
    bg_df2_pct = [100.0 * df2[w] / max(n2, 1) for w in bg_stems]

    _, p_df1 = mannwhitneyu(b_df1_pct, bg_df1_pct, alternative="greater") if (b_df1_pct and bg_df1_pct) else (0.0, 1.0)
    _, p_df2 = mannwhitneyu(b_df2_pct, bg_df2_pct, alternative="greater") if (b_df2_pct and bg_df2_pct) else (0.0, 1.0)

    # Cross-section frequency correlation among bridge stems
    v1 = [np.log1p(tf1[w]) for w in bridge_stems]
    v2 = [np.log1p(tf2[w]) for w in bridge_stems]
    if len(v1) >= 5 and np.std(v1) > 0 and np.std(v2) > 0:
        r_cs, p_cs = spearmanr(v1, v2)
    else:
        r_cs, p_cs = 0.0, 1.0

    # Per-doc burstiness / Gini across sec1 docs for bridge stems
    ginis = []
    for w in bridge_stems:
        cnts = [d.count(w) for d in sec1_docs]
        if sum(cnts) >= 2:
            ginis.append(gini_coeff(cnts))

    return {
        "name": name,
        "n_bridge": len(bridge_stems),
        "n_sec1_docs": n1,
        "n_sec2_docs": n2,
        "bridge_mean_df1_pct": round(float(np.mean(b_df1_pct)), 2) if b_df1_pct else 0.0,
        "bg_mean_df1_pct": round(float(np.mean(bg_df1_pct)), 2) if bg_df1_pct else 0.0,
        "df1_lift": round(float(np.mean(b_df1_pct) / max(np.mean(bg_df1_pct), 1e-6)), 2) if b_df1_pct else 0.0,
        "df1_mw_p": float(p_df1),
        "bridge_mean_df2_pct": round(float(np.mean(b_df2_pct)), 2) if b_df2_pct else 0.0,
        "bg_mean_df2_pct": round(float(np.mean(bg_df2_pct)), 2) if bg_df2_pct else 0.0,
        "df2_lift": round(float(np.mean(b_df2_pct) / max(np.mean(bg_df2_pct), 1e-6)), 2) if b_df2_pct else 0.0,
        "df2_mw_p": float(p_df2),
        "cross_sec_tf_spearman_r": round(float(r_cs), 4),
        "cross_sec_tf_p": float(p_cs),
        "mean_sec1_gini": round(float(np.mean(ginis)), 4) if ginis else 0.0,
    }


def run_exp724() -> dict:
    print("=== Exp724 (Core Bet): 24 Pharma @Lf Bridge Hubs vs Medieval Latin Materia Medica ===")
    # 1. MS 408 Real (Herbal-A folios vs Q20/Stars folios, anchored by Pharma @Lf)
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    ha_by_fol, q20_by_fol = defaultdict(list), defaultdict(list)
    prose_cnt = Counter()
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        sts = [ms_split(w)[0] for w in ws]
        prose_cnt.update(sts)
        s = fol_sec.get(fol, "Other")
        if s == "Herbal_A":
            ha_by_fol[fol].extend(sts)
        elif s == "Stars":
            q20_by_fol[fol].extend(sts)

    top30 = {w for w, _ in prose_cnt.most_common(30)}
    lf_stems = {ms_split(tok.word)[0] for r in meta_lines if r.section == "P" and r.locus_type.endswith("Lf") for tok in r.tokens if ms_split(tok.word)[0] not in top30 and len(ms_split(tok.word)[0]) >= 2}
    univ = {w for w, c in prose_cnt.items() if w not in top30 and 2 <= c <= 50}
    ha_set = {w for d in ha_by_fol.values() for w in d}
    q20_set = {w for d in q20_by_fol.values() for w in d}
    ms_bridge24 = sorted(w for w in (lf_stems & univ) if w in ha_set and w in q20_set)
    ms_bg = sorted(univ - lf_stems)

    ms_prof = bridge_profile("MS408_24_Pharma_Bridge", list(ha_by_fol.values()), list(q20_by_fol.values()), ms_bridge24, ms_bg)

    # 2. Authentic Medieval Latin Materia Medica: Macer Floridus (Herbal chapters) <-> Apicius (Recipes)
    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_w = [lat_stem(w) for w in lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if len(lat_stem(w)) >= 2]
    apicius_w = [lat_stem(w) for w in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["words"] if len(lat_stem(w)) >= 2]
    vitr_w = [lat_stem(w) for w in lat_data["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"] if len(lat_stem(w)) >= 2]

    # Chunk into folio-sized docs (~120 words for Herbal, ~300 words for Recipes/Architecture)
    macer_docs = [macer_w[i : i + 120] for i in range(0, len(macer_w) - 60, 120)]
    apicius_docs = [apicius_w[i : i + 300] for i in range(0, len(apicius_w) - 100, 300)]
    vitr_docs = [vitr_w[i : i + 300] for i in range(0, len(vitr_w) - 100, 300)]

    # Authentic Medieval Materia Medica generic ingredient/plant-part stems (pre-registered standard Latin botanical/pharma terms)
    mm_raw = [
        "aqua", "vinum", "oleum", "mel", "acetum", "sal", "piper", "radix", "folia", "semen",
        "herba", "sucus", "pulvis", "cortex", "flos", "fructus", "lac", "butyrum", "cera", "ruta",
        "mentha", "anethum", "apium", "foeniculum", "allium", "cepa", "sinapis", "cuminum", "coriandrum", "origanum",
    ]
    mm_stems = sorted({lat_stem(w) for w in mm_raw})
    lat_all_cnt = Counter(macer_w) + Counter(apicius_w)
    lat_top30 = {w for w, _ in lat_all_cnt.most_common(30)}
    lat_univ = {w for w, c in lat_all_cnt.items() if w not in lat_top30 and 2 <= c <= 50}
    m_set, a_set, v_set = set(macer_w), set(apicius_w), set(vitr_w)
    lat_mm_bridge = sorted(w for w in mm_stems if w in m_set and w in a_set)
    lat_bg = sorted(lat_univ - set(mm_stems))

    lat_mm_prof = bridge_profile("Latin_Macer_Apicius_MateriaMedica", macer_docs, apicius_docs, lat_mm_bridge, lat_bg)

    # 3. Negative Control: Macer Herbal <-> Vitruvius Architecture (same mm_stems vs background)
    lat_neg_bridge = sorted(w for w in mm_stems if w in m_set and w in v_set)
    lat_neg_prof = bridge_profile("NegCtrl_Macer_Vitruvius_Arch", macer_docs, vitr_docs, lat_neg_bridge, lat_bg)

    # 4. Procedural Null: Random Zipf Bag with 24 random stems selected from mid-freq pool (2..50)
    rng = np.random.default_rng(724)
    v_sz = 1200
    zipf_w = 1.0 / np.arange(1, v_sz + 1)
    zipf_w /= zipf_w.sum()
    vocab = [f"z{i:04d}" for i in range(v_sz)]
    z_s1 = [list(rng.choice(vocab, size=110, p=zipf_w)) for _ in range(len(ha_by_fol))]
    z_s2 = [list(rng.choice(vocab, size=320, p=zipf_w)) for _ in range(len(q20_by_fol))]
    z_cnt = Counter(w for d in z_s1 + z_s2 for w in d)
    z_top30 = {w for w, _ in z_cnt.most_common(30)}
    z_univ = sorted(w for w, c in z_cnt.items() if w not in z_top30 and 2 <= c <= 50)
    z_both = [w for w in z_univ if any(w in d for d in z_s1) and any(w in d for d in z_s2)]
    z_b24 = list(rng.choice(z_both, size=min(24, len(z_both)), replace=False))
    z_bg = [w for w in z_univ if w not in set(z_b24)]
    zipf_prof = bridge_profile("Null_FlatZipf_24RandomBridge", z_s1, z_s2, z_b24, z_bg)

    rows = [ms_prof, lat_mm_prof, lat_neg_prof, zipf_prof]
    # Compute 4D standardized distance to MS 408 across (df1_lift, df2_lift, cross_sec_tf_r, mean_sec1_gini)
    keys4 = ["df1_lift", "df2_lift", "cross_sec_tf_spearman_r", "mean_sec1_gini"]
    mat = np.array([[r[k] for k in keys4] for r in rows], dtype=float)
    sds = np.maximum(mat.std(axis=0), 1e-6)
    zmat = (mat - mat.mean(axis=0)) / sds
    for i, r in enumerate(rows):
        r["dist_4d_to_ms408"] = round(float(np.linalg.norm(zmat[i] - zmat[0])), 3)
        print(
            f"  {r['name']:34s}: n={r['n_bridge']:2d} | df1={r['bridge_mean_df1_pct']:5.1f}% ({r['df1_lift']:4.2f}x, p={r['df1_mw_p']:.1e}) | "
            f"df2={r['bridge_mean_df2_pct']:5.1f}% ({r['df2_lift']:4.2f}x) | r_cs={r['cross_sec_tf_spearman_r']:+.3f} | Gini={r['mean_sec1_gini']:.3f} | d4D={r['dist_4d_to_ms408']:.3f}"
        )

    ranked = sorted(rows[1:], key=lambda x: x["dist_4d_to_ms408"])
    out = {
        "experiment": "Exp724_24_Bridge_Hubs_vs_Medieval_Latin_Materia_Medica_Structure",
        "systems": rows,
        "closest_to_ms408": ranked[0]["name"],
        "closest_d4d": ranked[0]["dist_4d_to_ms408"],
        "latin_mm_d4d": lat_mm_prof["dist_4d_to_ms408"],
        "zipf_null_d4d": zipf_prof["dist_4d_to_ms408"],
        "summary": {
            "ms408_df1_lift": ms_prof["df1_lift"],
            "ms408_df2_lift": ms_prof["df2_lift"],
            "ms408_cross_sec_r": ms_prof["cross_sec_tf_spearman_r"],
            "latin_mm_df1_lift": lat_mm_prof["df1_lift"],
            "latin_mm_df2_lift": lat_mm_prof["df2_lift"],
            "closest_system": ranked[0]["name"],
            "closest_d4d": ranked[0]["dist_4d_to_ms408"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp724_24_bridge_hubs_vs_medieval_latin_materia_medica_structure.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp724()
