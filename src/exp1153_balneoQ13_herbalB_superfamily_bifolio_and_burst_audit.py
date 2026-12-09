#!/usr/bin/env python3
"""Exp1153 (v15.250.0): Physical Decomposition of Surviving Super-Stem Folio Specificity
in BalneoQ13 (z=+4.68) and HerbalB (z=+3.18) — Within-Paragraph Burstiness, Same-Leaf r/v,
Conjoint Bifolio & Quire Clustering Audit.

In Exp1148, collapsing irreducible stems into Lev=1 super-stem families eliminated folio
specificity in HerbalA (z=+0.55 NS) and Q20 (z=+0.87 NS), yet BalneoQ13 (23 families,
max_share=0.3305, z=+4.68) and HerbalB (9 families, max_share=0.3275, z=+3.18) remained
strongly folio-concentrated.

This experiment decomposes the surviving specificity into three orthogonal physical sources:
  1. Within-paragraph local repeat burstiness: deduplicating each family to at most 1
     occurrence per (folio, paragraph) and testing against a 1,000x paragraph-to-folio
     shuffle null (preserving paragraph counts per folio).
  2. Physical codicological clustering:
     - Same-leaf recto/verso (r/v) pair co-occurrence enrichment (1,000x page shuffle)
     - Conjoint bifolio co-occurrence enrichment in BalneoQ13 (Quire 13 exact 5 bifolios:
       f75/f84, f76/f83, f77/f82, f78/f81, f79/f80) excluding same-leaf r/v
     - Same-quire co-occurrence enrichment in HerbalB (1,000x page shuffle)
     - Adjacent-folio page-order autocorrelation (1,000x page shuffle)
  3. Direct comparison across all 4 sections (BalneoQ13, HerbalB, HerbalA, Q20) plus
     per-family breakdown of the top concentrated BalneoQ13 and HerbalB families.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1145_irreducible_stem_catalog_and_folio_specificity import (
    CURA_TO_CURB_RULES,
    CURB_TO_CURA_RULES,
    ZL_PATH,
    apply_rules,
    get_section_tag,
    parse_ivtff,
    to_paleo_1glyph,
)
from exp1148_irreducible_stem_lev1_superfamily_and_botanical_retest import build_lev1_components

EXP1145_JSON = ROOT / "results" / "exp1145_irreducible_stem_catalog.json"
OUT_JSON = ROOT / "results" / "exp1153_balneoQ13_herbalB_superfamily_bifolio_and_burst_audit.json"

# Exact physical bifolio structure of Quire 13 (Balneo f75r..f84v: 5 nested bifolios = 10 leaves = 20 pages)
Q13_BIFOLIO_MAP = {
    75: 0, 84: 0,
    76: 1, 83: 1,
    77: 2, 82: 2,
    78: 3, 81: 3,
    79: 4, 80: 4,
}


def folio_num_side(f: str) -> tuple[int, str]:
    m = re.match(r"f(\d+)([rv])", f)
    if not m:
        return (-1, "?")
    return (int(m.group(1)), m.group(2))


def folio_sort_key(f: str) -> tuple[int, int, str]:
    n, s = folio_num_side(f)
    return (n, 0 if s == "r" else 1, f)


def compute_para_dedup_specificity(
    recs: list[dict],
    word_to_fam: dict[str, str],
    n_perm: int = 1000,
    seed: int = 115301,
) -> dict:
    """Compare raw token folio max_share vs paragraph-deduplicated (unique paragraphs) max_share,
    testing paragraph-dedup max_share against a 1,000x paragraph-to-folio shuffle null."""
    p_recs = [r for r in recs if r["locus_type"] == "P"]

    # Map every paragraph in this section to its folio
    para_to_folio: dict[int, str] = {}
    fam_raw_fol: dict[str, Counter] = defaultdict(Counter)
    fam_paras: dict[str, set[int]] = defaultdict(set)
    fam_raw_total: Counter = Counter()

    for r in p_recs:
        para_to_folio[r["para"]] = r["folio"]
        fid = word_to_fam.get(r["s1"])
        if fid is not None:
            fam_raw_total[fid] += 1
            fam_raw_fol[fid][r["folio"]] += 1
            fam_paras[fid].add(r["para"])

    fids = sorted(fam_paras.keys())
    if not fids:
        return {}

    # Observed raw vs para-dedup max_share & burst ratio
    raw_ms = []
    dedup_ms = []
    burst_ratios = []
    per_fam_rows = []
    for fid in fids:
        tot_raw = fam_raw_total[fid]
        ps = fam_paras[fid]
        tot_p = len(ps)
        r_max_f, r_max_c = fam_raw_fol[fid].most_common(1)[0]
        p_fol_cnt = Counter(para_to_folio[p] for p in ps)
        d_max_f, d_max_c = p_fol_cnt.most_common(1)[0]
        rms = r_max_c / tot_raw
        dms = d_max_c / tot_p
        br = tot_raw / tot_p
        raw_ms.append(rms)
        dedup_ms.append(dms)
        burst_ratios.append(br)
        per_fam_rows.append(
            {
                "family_id": fid,
                "raw_tokens": tot_raw,
                "unique_paras": tot_p,
                "burst_ratio": round(br, 3),
                "n_folios": len(p_fol_cnt),
                "top_folio": d_max_f,
                "raw_max_share": round(rms, 4),
                "para_dedup_max_share": round(dms, 4),
                "folio_para_counts": dict(p_fol_cnt.most_common()),
            }
        )

    obs_raw_mean = float(np.mean(raw_ms))
    obs_dedup_mean = float(np.mean(dedup_ms))

    # 1,000x paragraph-to-folio shuffle null (preserves # paragraphs per folio AND # paragraphs per family)
    all_paras = sorted(para_to_folio.keys())
    para_folios = [para_to_folio[p] for p in all_paras]
    para_idx_map = {p: i for i, p in enumerate(all_paras)}
    fam_p_indices = {fid: [para_idx_map[p] for p in fam_paras[fid]] for fid in fids}

    rng = random.Random(seed)
    null_dedup_means = []
    for _ in range(n_perm):
        shuf_f = para_folios[:]
        rng.shuffle(shuf_f)
        ms_list = []
        for fid in fids:
            idxs = fam_p_indices[fid]
            fc = Counter(shuf_f[i] for i in idxs)
            ms_list.append(max(fc.values()) / len(idxs))
        null_dedup_means.append(float(np.mean(ms_list)))

    null_m = float(np.mean(null_dedup_means))
    null_sd = float(np.std(null_dedup_means))
    dedup_z = (obs_dedup_mean - null_m) / max(1e-9, null_sd)
    dedup_p = float((1 + sum(1 for x in null_dedup_means if x >= obs_dedup_mean)) / (n_perm + 1))

    # Also compute raw token-shuffle null for direct side-by-side comparison
    tok_folios = [r["folio"] for r in p_recs]
    fam_tok_idxs: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(p_recs):
        fid = word_to_fam.get(r["s1"])
        if fid is not None:
            fam_tok_idxs[fid].append(i)
    null_raw_means = []
    for _ in range(500):
        sf = tok_folios[:]
        rng.shuffle(sf)
        ms_list = []
        for fid in fids:
            idxs = fam_tok_idxs[fid]
            fc = Counter(sf[i] for i in idxs)
            ms_list.append(max(fc.values()) / len(idxs))
        null_raw_means.append(float(np.mean(ms_list)))
    raw_z = (obs_raw_mean - float(np.mean(null_raw_means))) / max(1e-9, float(np.std(null_raw_means)))

    # Fraction of excess z-score (or excess max_share over null) explained by within-paragraph burstiness
    raw_excess = obs_raw_mean - float(np.mean(null_raw_means))
    dedup_excess = obs_dedup_mean - null_m
    burst_explained_pct = (
        round(100.0 * (raw_excess - dedup_excess) / max(1e-9, raw_excess), 2) if raw_excess > 0.005 else 0.0
    )

    per_fam_rows.sort(key=lambda x: (-x["para_dedup_max_share"], -x["raw_tokens"]))
    return {
        "n_families": len(fids),
        "n_section_paras": len(all_paras),
        "mean_burst_ratio_tok_per_para": round(float(np.mean(burst_ratios)), 3),
        "raw_max_share": round(obs_raw_mean, 4),
        "raw_null_mean": round(float(np.mean(null_raw_means)), 4),
        "raw_z": round(raw_z, 3),
        "para_dedup_max_share": round(obs_dedup_mean, 4),
        "para_dedup_null_mean": round(null_m, 4),
        "para_dedup_null_sd": round(null_sd, 4),
        "para_dedup_z_1000x": round(dedup_z, 3),
        "para_dedup_perm_p_1000x": round(dedup_p, 5),
        "burst_explained_pct_of_excess_max_share": burst_explained_pct,
        "top_families": per_fam_rows[:10],
    }


def codicological_clustering_audit(
    sec: str,
    recs: list[dict],
    word_to_fam: dict[str, str],
    meta: dict[str, dict],
    n_perm: int = 1000,
    seed: int = 115310,
) -> dict:
    """Test pairwise folio cosine similarity of super-stem families (paragraph-deduplicated)
    for: (a) same-leaf r/v pairs, (b) conjoint bifolio pairs (BalneoQ13), (c) same-quire pairs
    (HerbalB), and (d) adjacent-folio page-order pairs, vs 1,000x folio-order permutations."""
    p_recs = [r for r in recs if r["locus_type"] == "P"]
    sec_folios = sorted({r["folio"] for r in p_recs}, key=folio_sort_key)
    nf = len(sec_folios)
    fids = sorted(set(word_to_fam.values()))

    # Paragraph-deduplicated folio x family count matrix
    fol_fam_paras: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    for r in p_recs:
        fid = word_to_fam.get(r["s1"])
        if fid is not None:
            fol_fam_paras[r["folio"]][fid].add(r["para"])

    M = np.zeros((nf, len(fids)), dtype=float)
    for i, fol in enumerate(sec_folios):
        for j, fid in enumerate(fids):
            M[i, j] = float(len(fol_fam_paras[fol][fid]))

    # Cosine similarity matrix between folios
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    Mn = M / norms
    S = Mn @ Mn.T

    # Build pair masks (upper triangle only)
    same_leaf_pairs = []
    conjoint_bifolio_pairs = []
    same_quire_pairs = []
    adjacent_pairs = []
    all_pairs = []

    for i in range(nf):
        ni, _ = folio_num_side(sec_folios[i])
        qi = meta.get(sec_folios[i], {}).get("Q", "?")
        bi = Q13_BIFOLIO_MAP.get(ni, -1)
        for j in range(i + 1, nf):
            nj, _ = folio_num_side(sec_folios[j])
            qj = meta.get(sec_folios[j], {}).get("Q", "?")
            bj = Q13_BIFOLIO_MAP.get(nj, -1)
            all_pairs.append((i, j))
            if ni == nj and ni > 0:
                same_leaf_pairs.append((i, j))
            elif sec == "BalneoQ13" and bi >= 0 and bi == bj:
                conjoint_bifolio_pairs.append((i, j))
            if qi != "?" and qi == qj and ni != nj:
                same_quire_pairs.append((i, j))
            if j == i + 1:
                adjacent_pairs.append((i, j))

    rng = np.random.default_rng(seed)

    def perm_test_pair_set(pairs: list[tuple[int, int]], label: str) -> dict:
        if len(pairs) < 2:
            return {"label": label, "n_pairs": len(pairs), "status": "too_few_pairs"}
        obs = float(np.mean([S[i, j] for i, j in pairs]))
        nulls = np.empty(n_perm, dtype=float)
        for k in range(n_perm):
            p = rng.permutation(nf)
            Sp = S[np.ix_(p, p)]
            nulls[k] = float(np.mean([Sp[i, j] for i, j in pairs]))
        nm = float(nulls.mean())
        nsd = float(nulls.std(ddof=1))
        z = (obs - nm) / max(1e-9, nsd)
        pv = float((1 + np.sum(nulls >= obs)) / (n_perm + 1))
        return {
            "label": label,
            "n_pairs": len(pairs),
            "obs_mean_cosine": round(obs, 4),
            "null_mean_cosine": round(nm, 4),
            "z_1000x": round(z, 3),
            "perm_p_ge_1000x": round(pv, 5),
        }

    # Folio-order Mantel correlation (similarity vs -|i - j|)
    iu = np.triu_indices(nf, k=1)
    idx_vec = np.arange(nf, dtype=float)
    D_ord = np.abs(idx_vec[:, None] - idx_vec[None, :])
    sv = S[iu]
    ov = -D_ord[iu]  # positive r means nearby folios are more similar
    r_ord = float(np.corrcoef(sv, ov)[0, 1]) if np.std(sv) > 0 else 0.0
    null_ord = np.empty(n_perm, dtype=float)
    for k in range(n_perm):
        p = rng.permutation(nf)
        svp = S[np.ix_(p, p)][iu]
        null_ord[k] = float(np.corrcoef(svp, ov)[0, 1]) if np.std(svp) > 0 else 0.0
    p_ord = float((1 + np.sum(null_ord >= r_ord)) / (n_perm + 1))

    res = {
        "n_folios": nf,
        "same_leaf_rv": perm_test_pair_set(same_leaf_pairs, "same_leaf_rv"),
        "adjacent_folio": perm_test_pair_set(adjacent_pairs, "adjacent_folio"),
        "folio_order_mantel": {
            "mantel_r_proximity": round(r_ord, 4),
            "perm_p_ge_1000x": round(p_ord, 5),
        },
    }
    if sec == "BalneoQ13":
        res["conjoint_bifolio_excl_rv"] = perm_test_pair_set(conjoint_bifolio_pairs, "conjoint_bifolio_excl_rv")
    if sec in ("HerbalB", "HerbalA"):
        res["same_quire_excl_rv"] = perm_test_pair_set(same_quire_pairs, "same_quire_excl_rv")
    return res


def run_exp1153() -> dict:
    cat1145 = json.loads(EXP1145_JSON.read_text(encoding="utf-8"))
    lines, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)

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

    results_by_sec = {}
    for idx_s, sec in enumerate(["BalneoQ13", "HerbalB", "HerbalA", "Q20"]):
        irred_entries = cat1145["full_irreducible_stem_catalog"][sec]
        stems_paleo = [e["stem_s1"] for e in irred_entries]
        comps = build_lev1_components(stems_paleo)
        w2f = {}
        for i, c in enumerate(comps):
            fid = f"F{i+1:02d}_{c[0]}"
            for w in c:
                w2f[w] = fid

        burst = compute_para_dedup_specificity(sec_recs[sec], w2f, n_perm=1000, seed=115301 + idx_s)
        codic = codicological_clustering_audit(sec, sec_recs[sec], w2f, meta, n_perm=1000, seed=115310 + idx_s)
        results_by_sec[sec] = {
            "paragraph_burst_decomposition": burst,
            "codicological_clustering": codic,
        }

    bq = results_by_sec["BalneoQ13"]
    hb = results_by_sec["HerbalB"]
    bq_b = bq["paragraph_burst_decomposition"]
    hb_b = hb["paragraph_burst_decomposition"]
    bq_c = bq["codicological_clustering"]
    hb_c = hb["codicological_clustering"]

    if bq_b["para_dedup_perm_p_1000x"] < 0.01 and hb_b["para_dedup_perm_p_1000x"] < 0.01:
        verdict = "GENUINE_CROSS_PARAGRAPH_FOLIO_SPECIFICITY_SURVIVES_IN_BOTH_BALNEO_AND_HERBALB"
    elif bq_b["para_dedup_perm_p_1000x"] < 0.01 or hb_b["para_dedup_perm_p_1000x"] < 0.01:
        verdict = "PARTIAL_SURVIVAL_AFTER_PARAGRAPH_BURST_REMOVAL_WITH_CODICOLOGICAL_LOCALITY"
    else:
        verdict = "FOLIO_SPECIFICITY_DRIVEN_BY_WITHIN_PARAGRAPH_REPEAT_BURSTINESS"

    out = {
        "experiment": "Exp1153",
        "title": "Physical Decomposition of BalneoQ13 (z=+4.68) & HerbalB (z=+3.18) Super-Stem Folio Specificity: Burstiness, r/v, Bifolio & Quire Audit",
        "data_provenance": {"ms408": "[REAL-MS408] ZL3b-n.txt + Exp1145/1148 Lev=1 super-stem families"},
        "sections": results_by_sec,
        "summary": {
            "BalneoQ13_raw_vs_paradedup_maxShare_z_p": [
                bq_b["raw_max_share"],
                bq_b["raw_z"],
                bq_b["para_dedup_max_share"],
                bq_b["para_dedup_z_1000x"],
                bq_b["para_dedup_perm_p_1000x"],
            ],
            "BalneoQ13_burst_ratio_and_explained_pct": [
                bq_b["mean_burst_ratio_tok_per_para"],
                bq_b["burst_explained_pct_of_excess_max_share"],
            ],
            "BalneoQ13_same_leaf_rv_z_p": [bq_c["same_leaf_rv"]["z_1000x"], bq_c["same_leaf_rv"]["perm_p_ge_1000x"]],
            "BalneoQ13_conjoint_bifolio_z_p": [
                bq_c["conjoint_bifolio_excl_rv"]["z_1000x"],
                bq_c["conjoint_bifolio_excl_rv"]["perm_p_ge_1000x"],
            ],
            "BalneoQ13_folio_order_mantel_r_p": [
                bq_c["folio_order_mantel"]["mantel_r_proximity"],
                bq_c["folio_order_mantel"]["perm_p_ge_1000x"],
            ],
            "HerbalB_raw_vs_paradedup_maxShare_z_p": [
                hb_b["raw_max_share"],
                hb_b["raw_z"],
                hb_b["para_dedup_max_share"],
                hb_b["para_dedup_z_1000x"],
                hb_b["para_dedup_perm_p_1000x"],
            ],
            "HerbalB_burst_ratio_and_explained_pct": [
                hb_b["mean_burst_ratio_tok_per_para"],
                hb_b["burst_explained_pct_of_excess_max_share"],
            ],
            "HerbalB_same_leaf_rv_z_p": [hb_c["same_leaf_rv"]["z_1000x"], hb_c["same_leaf_rv"]["perm_p_ge_1000x"]],
            "HerbalB_same_quire_z_p": [
                hb_c["same_quire_excl_rv"]["z_1000x"],
                hb_c["same_quire_excl_rv"]["perm_p_ge_1000x"],
            ],
            "HerbalB_folio_order_mantel_r_p": [
                hb_c["folio_order_mantel"]["mantel_r_proximity"],
                hb_c["folio_order_mantel"]["perm_p_ge_1000x"],
            ],
            "HerbalA_paradedup_z_p": [
                results_by_sec["HerbalA"]["paragraph_burst_decomposition"]["para_dedup_z_1000x"],
                results_by_sec["HerbalA"]["paragraph_burst_decomposition"]["para_dedup_perm_p_1000x"],
            ],
            "Q20_paradedup_z_p": [
                results_by_sec["Q20"]["paragraph_burst_decomposition"]["para_dedup_z_1000x"],
                results_by_sec["Q20"]["paragraph_burst_decomposition"]["para_dedup_perm_p_1000x"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1153()
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
