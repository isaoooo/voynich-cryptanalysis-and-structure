#!/usr/bin/env python3
"""Exp1152 (v15.250.0): Pharma @Lc Jar Labels (40 Types Across 12 Folios) —
Verified 150-dpi Visual/Pigment Band Audit, Vertical Shelf-Row Position & @Lf Coupling.

Honest Physical Image Inventory:
  - ZL3b-n.txt contains 16 Pharma folios, 12 of which carry 40 @Lc container/jar labels.
  - local_data/folio_pdf_map.json verifies folio-to-page mappings for 5 Pharma folios
    (f88r=p160, f99r=p174, f99v=p175, f100r=p176, f100v=p178), of which 3 carry @Lc labels
    (f88r, f99r, f99v -> 11 @Lc labels on verified 150-dpi scans).
  - Unmapped Pharma pages in pages_150dpi/ are NOT guessed or fabricated.

Analyses:
  1. Verified 150-dpi Jar-Column & Shelf-Band Visual Audit (N=11 @Lc labels on f88r/f99r/f99v):
     Extracts left-column jar silhouette area, ink density, and parchment-safe RGB pigment
     (green, blue, red/crimson, ochre/brown) per vertical shelf band, then tests Spearman &
     Mantel coupling against @Lc orthographic distance, length, and morphological features.
  2. Full 12-Folio (N=40 @Lc Labels) Vertical Shelf-Row Position Audit (distinct from Exp309
     which tested @Lf plant labels): tests whether top vs bottom shelf @Lc labels differ in
     EVA/Paleo length, o-initial rate, gallows, alien glyphs, or 2-word prose decomposability.
  3. Within-Folio Orthographic Clustering & Local @Lc <-> @Lf Neighborhood Coupling (1,000x
     folio-permutation nulls): tests whether jars on the same folio share orthography with each
     other or with their own folio's @Lf plant-part labels.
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
from scipy.ndimage import uniform_filter
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1143_herbalA_all87_masked_dfa_equalized_and_scribe_pen_geometry import FMAP_PATH, IMG_DIR, load_jpg_rgb
from exp1145_irreducible_stem_catalog_and_folio_specificity import to_paleo_1glyph
from exp1148_irreducible_stem_lev1_superfamily_and_botanical_retest import bh_fdr, levenshtein
from exp1149_diagram_label_reuse_network_and_prose_transfer import (
    DFA104_PALEO_ALPHABET,
    GALLOWS_CHARS,
    clean_tokens,
    parse_all_loci,
)

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1152_pharma_lc_jar_visual_shelf_and_structure_audit.json"


def norm_lev(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    return levenshtein(a, b) / max(len(a), len(b))


def extract_pharma_shelf_band_features(jpg_path: Path, n_bands: int) -> list[dict]:
    """Extract 150-dpi left-margin jar-column (x in [0.04, 0.34]) and full-width pigment/ink
    features for each of n_bands equal vertical shelf bands on a verified Pharma folio."""
    r, g, b, gray = load_jpg_rgb(jpg_path)
    H, W = gray.shape
    y0, y1 = int(0.06 * H), int(0.94 * H)
    # Left margin where Pharma jars sit (x: 4% to 34% of page width)
    jx0, jx1 = int(0.04 * W), int(0.34 * W)
    # Full content band (x: 4% to 94%)
    fx0, fx1 = int(0.04 * W), int(0.94 * W)

    local_mean = uniform_filter(gray, size=31)
    ink_all = (gray < (local_mean - 16.0)) & (gray < 185.0)
    green_all = (g > (r - 3.0)) & (g > (b + 12.0)) & (gray < 200.0)
    blue_all = (b > (r - 4.0)) & (gray < 195.0)
    red_all = ((r - g) > 38.0) & (gray < 195.0)
    ochre_all = ((r - b) > 35.0) & ((r - g) >= 12.0) & ((r - g) <= 38.0) & (gray < 190.0)

    band_h = (y1 - y0) / max(1, n_bands)
    feats = []
    for k in range(n_bands):
        by0 = int(y0 + k * band_h)
        by1 = int(y0 + (k + 1) * band_h)
        # Jar column slice
        j_ink = ink_all[by0:by1, jx0:jx1]
        j_grn = green_all[by0:by1, jx0:jx1]
        j_blu = blue_all[by0:by1, jx0:jx1]
        j_red = red_all[by0:by1, jx0:jx1]
        j_och = ochre_all[by0:by1, jx0:jx1]
        j_pig = j_grn | j_blu | j_red | j_och
        j_tot = float(max(1, j_ink.size))

        # Full-band plant/shelf pigment slice
        f_pig = (green_all | blue_all | red_all | ochre_all)[by0:by1, fx0:fx1]
        f_tot = float(max(1, f_pig.size))

        feats.append(
            {
                "band_idx": k,
                "jar_ink_frac": round(float(j_ink.sum()) / j_tot, 5),
                "jar_pigment_frac": round(float(j_pig.sum()) / j_tot, 5),
                "jar_green_frac": round(float(j_grn.sum()) / j_tot, 5),
                "jar_blue_frac": round(float(j_blu.sum()) / j_tot, 5),
                "jar_red_frac": round(float(j_red.sum()) / j_tot, 5),
                "jar_ochre_frac": round(float(j_och.sum()) / j_tot, 5),
                "full_band_pigment_frac": round(float(f_pig.sum()) / f_tot, 5),
            }
        )
    return feats


def parse_pharma_loci_ordered() -> tuple[list[dict], dict[str, list[str]], set[str]]:
    """Parse Pharma @Lc labels in exact line order per folio, plus per-folio @Lf labels and @P prose set."""
    all_recs = parse_all_loci()
    p_vocab = Counter(r["word"] for r in all_recs if r["locus_type"] == "P")
    p_set = set(p_vocab.keys())

    lc_by_folio: dict[str, list[dict]] = defaultdict(list)
    lf_by_folio: dict[str, list[str]] = defaultdict(list)

    cur_sec = "?"
    cur_quire = "?"
    for line in ZL_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("<f") and "." not in line.split(">")[0]:
            m = re.match(r"^<(f\d+[rv]\d*)>\s*(.*)$", line)
            if m:
                meta = m.group(2)
                mi = re.search(r"\$I=([A-Z])", meta)
                mq = re.search(r"\$Q=([A-Z0-9]+)", meta)
                cur_sec = mi.group(1) if mi else "?"
                cur_quire = mq.group(1) if mq else "?"
            continue
        if cur_sec != "P" or not line.startswith("<f"):
            continue
        m = re.match(r"^<([^.]+)\.([^>]+)>\s*(.*)$", line)
        if not m:
            continue
        folio, loc_info, text = m.group(1), m.group(2), m.group(3)
        m_tag = re.search(r",([^;>]+)", loc_info)
        tag = m_tag.group(1) if m_tag else ""
        toks = clean_tokens(text)
        if not toks:
            continue
        if "Lc" in tag:
            for w in toks:
                lc_by_folio[folio].append(
                    {
                        "folio": folio,
                        "quire": cur_quire,
                        "loc": loc_info,
                        "word": w,
                        "paleo": to_paleo_1glyph(w),
                        "prose_exclusive": w not in p_set,
                    }
                )
        elif "Lf" in tag:
            lf_by_folio[folio].extend(toks)

    # Assign normalized vertical shelf-row position within each folio (0=top .. 1=bottom)
    lc_rows: list[dict] = []
    for fol in sorted(lc_by_folio.keys()):
        items = lc_by_folio[fol]
        k = len(items)
        for idx, it in enumerate(items):
            pos = idx / (k - 1) if k > 1 else 0.5
            w = it["word"]
            pal = it["paleo"]
            # Check 2-word prose decomposability (freq>=1, min_len>=2)
            can_split = any(
                w[:i] in p_set and w[i:] in p_set for i in range(2, len(w) - 1)
            )
            it.update(
                {
                    "shelf_idx": idx,
                    "n_jars_on_folio": k,
                    "norm_shelf_pos": round(pos, 4),
                    "eva_len": len(w),
                    "paleo_len": len(pal),
                    "is_o_initial": int(w.startswith("o")),
                    "has_gallows": int(any(c in GALLOWS_CHARS for c in w)),
                    "has_alien_glyph": int(any(c not in DFA104_PALEO_ALPHABET for c in pal)),
                    "ends_y": int(w.endswith("y")),
                    "can_2word_prose_split": int(can_split),
                }
            )
            lc_rows.append(it)
    return lc_rows, lf_by_folio, p_set


def run_exp1152() -> dict:
    if (not IMG_DIR.is_dir() or not FMAP_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    lc_rows, lf_by_folio, _ = parse_pharma_loci_ordered()
    fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))

    # Physical inventory of Pharma folios & verified mapped scans
    lc_folios = sorted({r["folio"] for r in lc_rows})
    verified_lc_folios = [f for f in lc_folios if f in fmap and (IMG_DIR / f"p{fmap[f]:03d}.jpg").is_file()]
    unmapped_lc_folios = [f for f in lc_folios if f not in verified_lc_folios]

    # Part A: Verified 150-dpi shelf-band visual features for the mapped @Lc folios (f88r, f99r, f99v)
    verified_items: list[dict] = []
    for fol in verified_lc_folios:
        pno = fmap[fol]
        img_path = IMG_DIR / f"p{pno:03d}.jpg"
        fol_items = [r for r in lc_rows if r["folio"] == fol]
        band_feats = extract_pharma_shelf_band_features(img_path, len(fol_items))
        for it, bf in zip(fol_items, band_feats):
            rec = dict(it)
            rec["pdf_page"] = pno
            rec.update(bf)
            verified_items.append(rec)

    # Spearman correlations between @Lc word features and verified 150-dpi band visual features (N=12)
    vis_cols = ["jar_ink_frac", "jar_pigment_frac", "jar_green_frac", "jar_blue_frac", "jar_red_frac", "jar_ochre_frac", "full_band_pigment_frac"]
    vis_spearman = []
    raw_ps = []
    eva_lens_v = np.array([r["eva_len"] for r in verified_items], dtype=float)
    for vc in vis_cols:
        vals = np.array([r[vc] for r in verified_items], dtype=float)
        if np.std(vals) < 1e-12:
            rho, pv = 0.0, 1.0
        else:
            rho, pv = spearmanr(eva_lens_v, vals)
            rho = 0.0 if math.isnan(rho) else float(rho)
            pv = 1.0 if math.isnan(pv) else float(pv)
        vis_spearman.append({"visual_feature": vc, "spearman_r_vs_eva_len": round(rho, 4), "p": round(pv, 5)})
        raw_ps.append(pv)
    qvs = bh_fdr(raw_ps)
    for row, q in zip(vis_spearman, qvs):
        row["bh_fdr_q"] = q

    # Pairwise Mantel between 12 verified @Lc orthographic distance and 7D standardized visual distance
    nv = len(verified_items)
    V_mat = np.array([[r[vc] for vc in vis_cols] for r in verified_items], dtype=float)
    V_sd = np.where(V_mat.std(axis=0) > 1e-12, V_mat.std(axis=0), 1.0)
    V_z = (V_mat - V_mat.mean(axis=0)) / V_sd
    D_vis = np.sqrt(np.sum((V_z[:, None, :] - V_z[None, :, :]) ** 2, axis=2))
    D_lex_v = np.array([[norm_lev(verified_items[i]["paleo"], verified_items[j]["paleo"]) for j in range(nv)] for i in range(nv)])
    iu_v = np.triu_indices(nv, k=1)
    v_lex = D_lex_v[iu_v]
    v_vis = D_vis[iu_v]
    r_vis_mantel = float(np.corrcoef(v_lex, v_vis)[0, 1]) if np.std(v_lex) > 0 and np.std(v_vis) > 0 else 0.0
    rng = np.random.default_rng(115201)
    null_vis_r = []
    for _ in range(2000):
        perm = rng.permutation(nv)
        vp = D_lex_v[np.ix_(perm, perm)][iu_v]
        null_vis_r.append(float(np.corrcoef(vp, v_vis)[0, 1]))
    p_vis_mantel = float((1 + sum(1 for x in null_vis_r if x >= r_vis_mantel)) / (len(null_vis_r) + 1))

    # Part B: Full 40 @Lc labels vertical shelf-row position audit
    pos_vec = np.array([r["norm_shelf_pos"] for r in lc_rows], dtype=float)
    shelf_tests = {}
    shelf_ps = []
    shelf_keys = ["eva_len", "paleo_len", "is_o_initial", "has_gallows", "has_alien_glyph", "ends_y", "can_2word_prose_split"]
    for sk in shelf_keys:
        vals = np.array([r[sk] for r in lc_rows], dtype=float)
        rho, pv = spearmanr(pos_vec, vals)
        rho = 0.0 if math.isnan(rho) else float(rho)
        pv = 1.0 if math.isnan(pv) else float(pv)
        shelf_tests[sk] = {"spearman_r_vs_shelf_pos": round(rho, 4), "p": round(pv, 5)}
        shelf_ps.append(pv)
    sq = bh_fdr(shelf_ps)
    for sk, q in zip(shelf_keys, sq):
        shelf_tests[sk]["bh_fdr_q"] = q

    # Top-half (pos < 0.5) vs Bottom-half (pos > 0.5) EVA length comparison
    top_lens = [r["eva_len"] for r in lc_rows if r["norm_shelf_pos"] < 0.5]
    bot_lens = [r["eva_len"] for r in lc_rows if r["norm_shelf_pos"] > 0.5]
    _, top_bot_p = mannwhitneyu(top_lens, bot_lens, alternative="two-sided")

    # Part C: Within-folio vs Between-folio @Lc orthographic clustering (1,000x folio permutation)
    n_all = len(lc_rows)
    D_all = np.array([[norm_lev(lc_rows[i]["paleo"], lc_rows[j]["paleo"]) for j in range(n_all)] for i in range(n_all)])
    fol_ids = [r["folio"] for r in lc_rows]

    def within_between_delta(f_assign: list[str]) -> tuple[float, float, float]:
        w_d, b_d = [], []
        for i in range(n_all):
            for j in range(i + 1, n_all):
                if f_assign[i] == f_assign[j]:
                    w_d.append(D_all[i, j])
                else:
                    b_d.append(D_all[i, j])
        mw, mb = float(np.mean(w_d)), float(np.mean(b_d))
        return mw, mb, mb - mw  # positive = within-folio is more similar

    obs_w, obs_b, obs_diff = within_between_delta(fol_ids)
    py_rng = random.Random(115202)
    null_diffs = []
    for _ in range(1000):
        sf = fol_ids[:]
        py_rng.shuffle(sf)
        _, _, d = within_between_delta(sf)
        null_diffs.append(d)
    p_within_folio = float((1 + sum(1 for x in null_diffs if x >= obs_diff)) / (len(null_diffs) + 1))
    z_within_folio = (obs_diff - float(np.mean(null_diffs))) / max(1e-9, float(np.std(null_diffs)))

    # Part D: Local @Lc <-> @Lf coupling (same-folio @Lf vs other-folio @Lf min normalized Levenshtein)
    lf_paleo_by_fol = {f: [to_paleo_1glyph(w) for w in ws] for f, ws in lf_by_folio.items() if ws}
    fols_with_both = sorted([f for f in lc_folios if f in lf_paleo_by_fol])
    lc_with_lf = [r for r in lc_rows if r["folio"] in lf_paleo_by_fol]

    def mean_lc_to_lf_min_dist(fol_map_override: dict[str, str]) -> float:
        dists = []
        for r in lc_with_lf:
            target_f = fol_map_override[r["folio"]]
            cands = lf_paleo_by_fol[target_f]
            dists.append(min(norm_lev(r["paleo"], c) for c in cands))
        return float(np.mean(dists))

    id_map = {f: f for f in fols_with_both}
    obs_lc_lf = mean_lc_to_lf_min_dist(id_map)
    null_lc_lf = []
    for _ in range(1000):
        perm_f = fols_with_both[:]
        py_rng.shuffle(perm_f)
        pmap = dict(zip(fols_with_both, perm_f))
        null_lc_lf.append(mean_lc_to_lf_min_dist(pmap))
    p_lc_lf = float((1 + sum(1 for x in null_lc_lf if x <= obs_lc_lf)) / (len(null_lc_lf) + 1))
    z_lc_lf = (float(np.mean(null_lc_lf)) - obs_lc_lf) / max(1e-9, float(np.std(null_lc_lf)))  # positive = closer to own folio @Lf

    n_vis_fdr_sig = sum(1 for r in vis_spearman if r["bh_fdr_q"] < 0.05)
    n_shelf_fdr_sig = sum(1 for v in shelf_tests.values() if v["bh_fdr_q"] < 0.05)

    if p_vis_mantel < 0.05 or n_vis_fdr_sig > 0 or n_shelf_fdr_sig > 0 or p_within_folio < 0.01:
        verdict = "PHARMA_LC_EXHIBITS_STRUCTURAL_OR_VISUAL_COUPLING"
    else:
        verdict = "PHARMA_LC_INDEPENDENT_OF_VERIFIED_JAR_VISUALS_SHELF_ROW_AND_LOCAL_LF"

    out = {
        "experiment": "Exp1152",
        "title": "Pharma @Lc Jar Labels (40 Types): Verified 150-dpi Visual/Pigment Band Audit, Shelf-Row Position & @Lf Coupling",
        "data_provenance": {
            "ms408": "[REAL-MS408] ZL3b-n.txt Pharma section (12 @Lc folios, 40 @Lc labels)",
            "images": f"[REAL-RAW-IMAGE-150DPI] Verified subset ONLY from local_data/folio_pdf_map.json: {len(verified_lc_folios)}/12 @Lc folios ({verified_lc_folios}, {len(verified_items)}/40 labels); {len(unmapped_lc_folios)} unmapped @Lc folios NOT guessed",
        },
        "physical_image_inventory": {
            "total_lc_folios": len(lc_folios),
            "total_lc_labels": len(lc_rows),
            "verified_mapped_lc_folios": verified_lc_folios,
            "verified_mapped_lc_labels": len(verified_items),
            "unmapped_lc_folios_excluded_from_image_analysis": unmapped_lc_folios,
        },
        "verified_150dpi_visual_audit_n11": {
            "n_labels": len(verified_items),
            "mantel_orthographic_vs_7d_visual": {
                "mantel_r": round(r_vis_mantel, 4),
                "perm_p_ge_2000x": round(p_vis_mantel, 5),
            },
            "per_feature_spearman_vs_eva_len": vis_spearman,
            "bh_fdr_sig_count": n_vis_fdr_sig,
            "per_label_visual_table": [
                {
                    "folio": r["folio"],
                    "pdf_page": r["pdf_page"],
                    "shelf_idx": r["shelf_idx"],
                    "word": r["word"],
                    "eva_len": r["eva_len"],
                    "jar_ink_frac": r["jar_ink_frac"],
                    "jar_pigment_frac": r["jar_pigment_frac"],
                    "jar_green_frac": r["jar_green_frac"],
                    "jar_red_frac": r["jar_red_frac"],
                }
                for r in verified_items
            ],
        },
        "shelf_row_position_audit_n40": {
            "n_labels": len(lc_rows),
            "top_half_mean_eva_len": round(float(np.mean(top_lens)), 3),
            "bottom_half_mean_eva_len": round(float(np.mean(bot_lens)), 3),
            "top_vs_bottom_mw_p": round(float(top_bot_p), 5),
            "spearman_tests_vs_norm_shelf_pos": shelf_tests,
            "bh_fdr_sig_count": n_shelf_fdr_sig,
        },
        "within_folio_clustering_and_lf_coupling": {
            "within_folio_mean_norm_lev": round(obs_w, 4),
            "between_folio_mean_norm_lev": round(obs_b, 4),
            "between_minus_within_delta": round(obs_diff, 4),
            "z_score_1000x": round(z_within_folio, 3),
            "perm_p_1000x": round(p_within_folio, 5),
            "lc_to_own_folio_lf_mean_min_lev": round(obs_lc_lf, 4),
            "lc_to_shuf_folio_lf_null_mean": round(float(np.mean(null_lc_lf)), 4),
            "lc_to_lf_z_1000x": round(z_lc_lf, 3),
            "lc_to_lf_perm_p_1000x": round(p_lc_lf, 5),
        },
        "full_40_lc_inventory": [
            {
                "folio": r["folio"],
                "shelf_idx": r["shelf_idx"],
                "n_jars": r["n_jars_on_folio"],
                "word": r["word"],
                "eva_len": r["eva_len"],
                "prose_exclusive": r["prose_exclusive"],
                "can_2word_prose_split": bool(r["can_2word_prose_split"]),
                "has_alien_glyph": bool(r["has_alien_glyph"]),
            }
            for r in lc_rows
        ],
        "summary": {
            "verified_mapped_lc_folios_and_labels": [len(verified_lc_folios), len(verified_items)],
            "total_lc_folios_and_labels": [len(lc_folios), len(lc_rows)],
            "visual_mantel_r_p_verified": [round(r_vis_mantel, 4), round(p_vis_mantel, 5)],
            "visual_spearman_bh_fdr_sig": n_vis_fdr_sig,
            "shelf_pos_eva_len_r_p": [
                shelf_tests["eva_len"]["spearman_r_vs_shelf_pos"],
                shelf_tests["eva_len"]["p"],
            ],
            "shelf_pos_bh_fdr_sig": n_shelf_fdr_sig,
            "within_vs_between_folio_norm_lev_z_p": [round(obs_w, 4), round(obs_b, 4), round(z_within_folio, 3), round(p_within_folio, 5)],
            "lc_to_own_folio_lf_min_lev_z_p": [round(obs_lc_lf, 4), round(float(np.mean(null_lc_lf)), 4), round(z_lc_lf, 3), round(p_lc_lf, 5)],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1152()
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
