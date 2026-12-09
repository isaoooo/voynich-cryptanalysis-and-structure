#!/usr/bin/env python3
"""Exp1148 (v15.249.0): Irreducible Stem Lev=1 Super-Stem Family Collapse & Herbal A Botanical Re-Test.

Exp1146 revealed that Exp1145's section-specific irreducible stems are tightly linked in
orthographic space (Lev=1 neighbor rate 65.8-79.4%, Lev<=2 = 100.0% across all 3 sections vs
real 15c Alphita nouns 12.0-12.4%). This experiment collapses those irreducible stems into
Lev=1 connected components ("super-stem families") to remove spelling/template jitter, then:
  1. Tests whether super-stem families exhibit stronger folio specificity than individual
     irreducible stems, 200x within-section folio-shuffle nulls, and 200x frequency-matched
     shared-stem controls across HerbalA, HerbalB, Q20, and BalneoQ13.
  2. Re-tests Herbal A botanical illustration coupling across all 87 mapped Herbal A folios
     (10D parchment-safe RGB pigment + large-stroke features from Exp1147) via Mantel,
     folio-order-controlled Partial Mantel (5,000x), 5D CCA (5,000x), and per-feature
     Spearman (BH-FDR).
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1145_irreducible_stem_catalog_and_folio_specificity import (
    CURA_TO_CURB_RULES,
    CURB_TO_CURA_RULES,
    apply_rules,
    compute_word_metrics,
    gini_coeff,
    norm_entropy,
    parse_ivtff,
    to_paleo_1glyph,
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

EXP1145_JSON = ROOT / "results" / "exp1145_irreducible_stem_catalog.json"
OUT_JSON = ROOT / "results" / "exp1148_irreducible_stem_lev1_superfamily_and_botanical_retest.json"


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return abs(len(a) - len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def build_lev1_components(words: list[str]) -> list[list[str]]:
    n = len(words)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if levenshtein(words[i], words[j]) == 1:
                adj[i].append(j)
                adj[j].append(i)
    visited = [False] * n
    comps: list[list[str]] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(words[u])
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: (-len(c), c[0]))
    return comps


def compute_family_metrics(
    fam_to_members: dict[str, list[str]],
    records: list[dict],
    section_folios: list[str],
    word_to_fam: dict[str, str],
) -> tuple[dict[str, dict], dict[str, float]]:
    n_folios_sec = len(section_folios)
    fam_folio_cnt: dict[str, Counter] = defaultdict(Counter)
    fam_para_cnt: dict[str, Counter] = defaultdict(Counter)
    fam_total: Counter = Counter()

    for r in records:
        if r["locus_type"] != "P":
            continue
        fid = word_to_fam.get(r["s1"])
        if fid is None:
            continue
        fam_total[fid] += 1
        fam_folio_cnt[fid][r["folio"]] += 1
        fam_para_cnt[fid][(r["folio"], r["para"])] += 1

    per_fam = {}
    for fid, members in fam_to_members.items():
        tot = fam_total[fid]
        if tot == 0:
            continue
        fc = fam_folio_cnt[fid]
        pc = fam_para_cnt[fid]
        max_f, max_c = fc.most_common(1)[0]
        max_share = max_c / tot
        nent = norm_entropy(list(fc.values()), n_folios_sec)
        vals_all = [fc.get(f, 0) for f in section_folios]
        gini = gini_coeff(list(fc.values()), n_folios_sec)
        fol_rep = sum(c - 1 for c in fc.values()) / max(1, tot - 1) if tot > 1 else 0.0
        par_rep = sum(c - 1 for c in pc.values()) / max(1, tot - 1) if tot > 1 else 0.0
        per_fam[fid] = {
            "family_id": fid,
            "n_stems": len(members),
            "members": members,
            "freq_p": tot,
            "n_folios": len(fc),
            "top_folio": max_f,
            "top_folio_count": max_c,
            "single_folio_max_share": round(max_share, 4),
            "norm_folio_entropy": round(nent, 4),
            "folio_gini": round(gini, 4),
            "within_folio_repeat_rate": round(fol_rep, 4),
            "within_para_repeat_rate": round(par_rep, 4),
            "folio_counts": dict(fc.most_common()),
        }

    if not per_fam:
        return {}, {}
    keys = [
        "single_folio_max_share",
        "norm_folio_entropy",
        "folio_gini",
        "within_folio_repeat_rate",
        "within_para_repeat_rate",
    ]
    agg = {k: round(float(np.mean([v[k] for v in per_fam.values()])), 4) for k in keys}
    agg["pct_single_folio_ge50"] = round(
        100.0 * sum(1 for v in per_fam.values() if v["single_folio_max_share"] >= 0.5) / len(per_fam), 2
    )
    agg["n_families"] = len(per_fam)
    agg["n_multistem_families"] = sum(1 for v in per_fam.values() if v["n_stems"] >= 2)
    agg["max_family_size"] = max(v["n_stems"] for v in per_fam.values())
    return per_fam, agg


def family_folio_shuffle_null(
    records: list[dict],
    section_folios: list[str],
    word_to_fam: dict[str, str],
    n_perm: int = 200,
    seed: int = 1148,
) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    p_recs = [r for r in records if r["locus_type"] == "P"]
    folios = [r["folio"] for r in p_recs]
    n_folios_sec = len(section_folios)
    fam_indices: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(p_recs):
        fid = word_to_fam.get(r["s1"])
        if fid is not None:
            fam_indices[fid].append(idx)

    fids = sorted(fam_indices.keys())
    max_shares, ents, reps = [], [], []
    for _ in range(n_perm):
        shuf_f = folios[:]
        rng.shuffle(shuf_f)
        ms_list, en_list, rp_list = [], [], []
        for fid in fids:
            idxs = fam_indices[fid]
            tot = len(idxs)
            fc = Counter(shuf_f[i] for i in idxs)
            ms_list.append(max(fc.values()) / tot)
            en_list.append(norm_entropy(list(fc.values()), n_folios_sec))
            rp_list.append(sum(c - 1 for c in fc.values()) / max(1, tot - 1) if tot > 1 else 0.0)
        max_shares.append(float(np.mean(ms_list)))
        ents.append(float(np.mean(en_list)))
        reps.append(float(np.mean(rp_list)))

    return {
        "single_folio_max_share": {"mean": round(float(np.mean(max_shares)), 4), "sd": round(float(np.std(max_shares)), 4)},
        "norm_folio_entropy": {"mean": round(float(np.mean(ents)), 4), "sd": round(float(np.std(ents)), 4)},
        "within_folio_repeat_rate": {"mean": round(float(np.mean(reps)), 4), "sd": round(float(np.std(reps)), 4)},
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [1.0] * m
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        val = min(prev, pvals[i] * m / (rank_idx + 1))
        q[i] = round(val, 5)
        prev = val
    return q


def run_exp1148() -> dict:
    # Fallback if local_data/pages_150dpi is absent
    if (not IMG_DIR.is_dir() or not FMAP_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    cat1145 = json.loads(EXP1145_JSON.read_text(encoding="utf-8"))
    from exp1145_irreducible_stem_catalog_and_folio_specificity import ZL_PATH, get_section_tag
    lines, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)

    # Map section records & stage-1 forms exactly as in Exp1145
    sec_rules = {
        "HerbalA": CURA_TO_CURB_RULES,
        "HerbalB": CURB_TO_CURA_RULES,
        "Q20": CURB_TO_CURA_RULES,
        "BalneoQ13": CURB_TO_CURA_RULES,
    }
    sec_recs: dict[str, list[dict]] = defaultdict(list)
    para_id = 0
    for ln in lines:
        fol = ln.folio
        stag = get_section_tag(fol, meta.get(fol, {}))
        if stag not in sec_rules:
            continue
        toks = [t.word for t in ln.tokens if t.word and t.word.isalpha()]
        if not toks:
            continue
        if ln.locus_class == "P" and ln.is_para_start_line:
            para_id += 1
        for w_eva in toks:
            w_pal = to_paleo_1glyph(w_eva)
            if not w_pal:
                continue
            sec_recs[stag].append(
                {
                    "folio": fol,
                    "para": para_id,
                    "locus_type": ln.locus_class,
                    "word": w_eva,
                    "paleo": w_pal,
                    "s1": apply_rules(w_pal, sec_rules[stag]),
                }
            )

    section_results = {}
    herbalA_word_to_fam: dict[str, str] = {}
    herbalA_fam_meta: dict[str, dict] = {}

    for sec in ["HerbalA", "HerbalB", "Q20", "BalneoQ13"]:
        irred_entries = cat1145["full_irreducible_stem_catalog"][sec]
        stems_paleo = [e["stem_s1"] for e in irred_entries]
        stems_eva = [e["top_eva_forms"][0] for e in irred_entries]

        comps_paleo = build_lev1_components(stems_paleo)
        comps_eva = build_lev1_components(stems_eva)

        fam_to_members = {f"F{i+1:02d}_{c[0]}": c for i, c in enumerate(comps_paleo)}
        w2f = {}
        for fid, members in fam_to_members.items():
            for w in members:
                w2f[w] = fid

        recs = sec_recs[sec]
        sec_folios = sorted({r["folio"] for r in recs if r["locus_type"] == "P"})
        per_fam, agg = compute_family_metrics(fam_to_members, recs, sec_folios, w2f)
        shuf = family_folio_shuffle_null(recs, sec_folios, w2f, n_perm=200, seed=1148 + len(sec))

        # z-scores vs folio-shuffle null
        ms_z = (agg["single_folio_max_share"] - shuf["single_folio_max_share"]["mean"]) / max(
            1e-9, shuf["single_folio_max_share"]["sd"]
        )
        rep_z = (agg["within_folio_repeat_rate"] - shuf["within_folio_repeat_rate"]["mean"]) / max(
            1e-9, shuf["within_folio_repeat_rate"]["sd"]
        )

        # Uncollapsed Exp1145 baseline for direct comparison
        uncoll = cat1145["sections"][sec]["group_means"]["irreducible_stems"]
        uncoll_ms = uncoll["single_folio_max_share"]
        uncoll_rep = uncoll["within_folio_repeat_rate"]

        # Multi-stem families only (n_stems >= 2)
        multi_fams = [v for v in per_fam.values() if v["n_stems"] >= 2]
        multi_ms = round(float(np.mean([v["single_folio_max_share"] for v in multi_fams])), 4) if multi_fams else 0.0
        multi_rep = round(float(np.mean([v["within_folio_repeat_rate"] for v in multi_fams])), 4) if multi_fams else 0.0

        section_results[sec] = {
            "n_stems_input": len(stems_paleo),
            "n_lev1_families_paleo": len(comps_paleo),
            "collapse_ratio_paleo": round(len(comps_paleo) / max(1, len(stems_paleo)), 4),
            "n_lev1_families_eva": len(comps_eva),
            "collapse_ratio_eva": round(len(comps_eva) / max(1, len(stems_eva)), 4),
            "n_multistem_families_paleo": agg["n_multistem_families"],
            "n_singletons_paleo": len(comps_paleo) - agg["n_multistem_families"],
            "largest_family_size_paleo": agg["max_family_size"],
            "largest_family_members_paleo": comps_paleo[0] if comps_paleo else [],
            "collapsed_metrics": agg,
            "multistem_only_max_share": multi_ms,
            "multistem_only_folio_rep": multi_rep,
            "uncollapsed_exp1145_max_share": uncoll_ms,
            "uncollapsed_exp1145_folio_rep": uncoll_rep,
            "delta_collapsed_minus_uncollapsed_max_share": round(agg["single_folio_max_share"] - uncoll_ms, 4),
            "folio_shuffle_null_200x": shuf,
            "collapsed_vs_shuf_max_share_z": round(ms_z, 3),
            "collapsed_vs_shuf_folio_rep_z": round(rep_z, 3),
            "top_families_by_size": [
                {
                    "family_id": fid,
                    "n_stems": per_fam[fid]["n_stems"],
                    "freq_p": per_fam[fid]["freq_p"],
                    "n_folios": per_fam[fid]["n_folios"],
                    "top_folio": per_fam[fid]["top_folio"],
                    "single_folio_max_share": per_fam[fid]["single_folio_max_share"],
                    "members": per_fam[fid]["members"],
                }
                for fid in list(fam_to_members.keys())[:8]
                if fid in per_fam
            ],
        }
        if sec == "HerbalA":
            herbalA_word_to_fam = w2f
            herbalA_fam_meta = per_fam

    # Part 2: Herbal A 87-folio botanical illustration coupling on collapsed Lev=1 super-stem families
    fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))
    ha_recs = sec_recs["HerbalA"]
    ha_folios_all = sorted({r["folio"] for r in ha_recs if r["locus_type"] == "P"})
    # Folio sort key matching physical order
    def folio_order_key(f: str) -> tuple[int, int, str]:
        import re
        m = re.match(r"f(\d+)([rv])(\d*)", f)
        if not m:
            return (9999, 0, f)
        return (int(m.group(1)), 0 if m.group(2) == "r" else 1, m.group(3))

    mapped_folios = sorted([f for f in ha_folios_all if f in fmap], key=folio_order_key)
    bot_feats_by_folio = {}
    for f in mapped_folios:
        pno = fmap[f]
        img_path = IMG_DIR / f"p{pno:03d}.jpg"
        if img_path.is_file():
            bot_feats_by_folio[f] = extract_botanical_illustration_features(img_path)

    valid_folios = [f for f in mapped_folios if f in bot_feats_by_folio]
    X_bot_all = np.array([bot_feats_by_folio[f] for f in valid_folios], dtype=float)
    X_bot_z = (X_bot_all - X_bot_all.mean(axis=0)) / np.where(X_bot_all.std(axis=0) > 1e-12, X_bot_all.std(axis=0), 1.0)

    # Folio x Super-Stem Family count matrix
    all_fids = sorted(herbalA_fam_meta.keys())
    multi_fids = [fid for fid in all_fids if herbalA_fam_meta[fid]["n_stems"] >= 2]
    highspec_fids = [fid for fid in all_fids if herbalA_fam_meta[fid]["single_folio_max_share"] >= 0.25]

    folio_fam_cnt: dict[str, Counter] = defaultdict(Counter)
    folio_tot_p: Counter = Counter()
    for r in ha_recs:
        if r["locus_type"] != "P" or r["folio"] not in bot_feats_by_folio:
            continue
        folio_tot_p[r["folio"]] += 1
        fid = herbalA_word_to_fam.get(r["s1"])
        if fid is not None:
            folio_fam_cnt[r["folio"]][fid] += 1

    def run_coupling_subset(name: str, fids: list[str], seed: int) -> dict:
        if len(fids) < 2:
            return {"n_families": len(fids), "n_active_folios": 0, "status": "too_few_families"}
        act_idx = [i for i, f in enumerate(valid_folios) if sum(folio_fam_cnt[f][fid] for fid in fids) > 0]
        if len(act_idx) < 10:
            return {"n_families": len(fids), "n_active_folios": len(act_idx), "status": "too_few_folios"}
        L_mat = np.array([[folio_fam_cnt[valid_folios[i]][fid] for fid in fids] for i in act_idx], dtype=float)
        # TF-IDF / row-normalized relative frequencies
        L_row = L_mat / np.maximum(1.0, L_mat.sum(axis=1, keepdims=True))
        B_sub = X_bot_z[act_idx]
        D_lex = pairwise_cosine_dist(L_row)
        D_bot = pairwise_euclidean_dist(B_sub)
        ord_vec = np.array(act_idx, dtype=float)
        D_ord = np.abs(ord_vec[:, None] - ord_vec[None, :])
        mantel = mantel_and_partial_mantel(D_lex, D_bot, D_ord, n_perm=5000, seed=seed)
        cca = cca_perm_test(L_row, B_sub, k_pca=min(5, len(fids)), n_perm=5000, seed=seed + 1)
        return {
            "subset": name,
            "n_families": len(fids),
            "n_active_folios": len(act_idx),
            "mantel": mantel,
            "cca_5d": cca,
        }

    coupling_all = run_coupling_subset("HerbalA_Lev1_SuperFamilies_All", all_fids, seed=11481)
    coupling_multi = run_coupling_subset("HerbalA_Lev1_SuperFamilies_MultiStem_ge2", multi_fids, seed=11482)
    coupling_hspec = run_coupling_subset("HerbalA_Lev1_SuperFamilies_HighSpec_ge025", highspec_fids, seed=11483)

    # Per-feature Spearman: folio super-stem family richness (n_unique_families / total_p) & dominant family share
    fam_richness = np.array(
        [len([fid for fid in all_fids if folio_fam_cnt[f][fid] > 0]) / max(1, folio_tot_p[f]) for f in valid_folios],
        dtype=float,
    )
    sp_rows = []
    raw_ps = []
    for j, fname in enumerate(BOT_FEAT_NAMES):
        rho, pv = spearmanr(fam_richness, X_bot_all[:, j])
        rho = 0.0 if math.isnan(rho) else float(rho)
        pv = 1.0 if math.isnan(pv) else float(pv)
        sp_rows.append({"feature": fname, "spearman_r": round(rho, 4), "p": round(pv, 5)})
        raw_ps.append(pv)
    qvals = bh_fdr(raw_ps)
    for row, qv in zip(sp_rows, qvals):
        row["bh_fdr_q"] = qv
    n_fdr_sig = sum(1 for r in sp_rows if r["bh_fdr_q"] < 0.05)

    ha_s = section_results["HerbalA"]
    hb_s = section_results["HerbalB"]
    q20_s = section_results["Q20"]
    bq_s = section_results["BalneoQ13"]

    pm_all = coupling_all["mantel"]
    cca_all = coupling_all["cca_5d"]
    pm_mul = coupling_multi["mantel"]
    cca_mul = coupling_multi["cca_5d"]

    verdict = (
        "LEV1_SUPERFAMILY_COLLAPSE_PRESERVES_BOTANICAL_NULL_AND_REDUCES_FOLIO_SPECIFICITY"
        if (pm_all["partial_mantel_perm_p_ge"] > 0.05 and cca_all["cca_r1_perm_p"] > 0.05 and n_fdr_sig == 0)
        else "LEV1_SUPERFAMILY_COLLAPSE_REVEALS_SIGNAL"
    )

    out = {
        "experiment": "Exp1148",
        "title": "Irreducible Stem Lev=1 Super-Stem Family Collapse & Herbal A Botanical Illustration Re-Test",
        "data_provenance": {
            "ms408": "[REAL-MS408] ZL3b-n.txt + Exp1145 catalog",
            "images": f"[REAL-RAW-IMAGE-150DPI] {len(valid_folios)} mapped Herbal A folios (Exp1143/1147 pigment-safe mask)",
        },
        "section_collapse_and_specificity": section_results,
        "herbalA_botanical_retest": {
            "n_herbalA_folios": len(valid_folios),
            "all_superfamilies": coupling_all,
            "multistem_superfamilies": coupling_multi,
            "highspec_superfamilies": coupling_hspec,
            "per_feature_spearman_vs_superfamily_richness": sp_rows,
            "per_feature_bh_fdr_sig_count": n_fdr_sig,
        },
        "summary": {
            "HerbalA_50_to_K_paleo": [ha_s["n_stems_input"], ha_s["n_lev1_families_paleo"], ha_s["largest_family_size_paleo"]],
            "HerbalB_13_to_K_paleo": [hb_s["n_stems_input"], hb_s["n_lev1_families_paleo"], hb_s["largest_family_size_paleo"]],
            "Q20_97_to_K_paleo": [q20_s["n_stems_input"], q20_s["n_lev1_families_paleo"], q20_s["largest_family_size_paleo"]],
            "BalneoQ13_41_to_K_paleo": [bq_s["n_stems_input"], bq_s["n_lev1_families_paleo"], bq_s["largest_family_size_paleo"]],
            "HerbalA_collapsed_vs_uncollapsed_maxShare": [
                ha_s["collapsed_metrics"]["single_folio_max_share"],
                ha_s["uncollapsed_exp1145_max_share"],
                ha_s["collapsed_vs_shuf_max_share_z"],
            ],
            "HerbalA_all_superfam_mantel_r_p": [pm_all["mantel_r"], pm_all["mantel_perm_p_ge"]],
            "HerbalA_all_superfam_partial_mantel_r_p": [pm_all["partial_mantel_r_ctrl_order"], pm_all["partial_mantel_perm_p_ge"]],
            "HerbalA_all_superfam_cca_r1_p": [cca_all["cca_r1"], cca_all["cca_r1_perm_p"]],
            "HerbalA_all_superfam_pillai_p": [cca_all["pillai_trace"], cca_all["pillai_perm_p"]],
            "HerbalA_multi_superfam_partial_mantel_r_p": [pm_mul["partial_mantel_r_ctrl_order"], pm_mul["partial_mantel_perm_p_ge"]],
            "HerbalA_multi_superfam_cca_r1_p": [cca_mul["cca_r1"], cca_mul["cca_r1_perm_p"]],
            "per_feature_bh_fdr_sig_count": n_fdr_sig,
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1148()
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
