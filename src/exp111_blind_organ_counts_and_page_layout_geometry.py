#!/usr/bin/env python3
"""
Experiment 111: Text-Blind Botanical Organ Counts (`Leaves`, `Flowers`, `Roots`)
and Page-Layout Geometry (`Text-to-Plant Distance & Wrap%`) Across `111` Herbal Scans.

Tests two independent visual-to-structural hypotheses using zero-text morphological
segmentation extracted on Colab (`data/ms408_colab_ink_dip_and_vision_objects.json`):
  [111A] Blind Organ Counts (`n_leaf_blobs`, `n_flower_blobs`, `n_root_blobs`) vs.
         Text Volume & Dialect-Stratified Stem Enrichment (`80` Frequent Herbal Stems):
    - Tests whether the **discrete count of drawn plant organs** on a Herbal page predicts
      `(i)` page prose word count / line count / paragraph count (controlling Currier A/B), or
      `(ii)` frequency of any top-`80` Herbal stem (`BH-FDR < 0.05`).

  [111B] Page Layout Geometry (`text_close_wrap_pct` & `text_to_plant_mean_dist_norm`):
    - Tests whether Herbal pages where handwriting tightly wraps around botanical cutouts
      (`top tercile of close-wrap %`) differ structurally in mean line length, `-m` line-end
      closure rate, or `5-role` balance from pages with unobstructed block prose.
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
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler


def _bh_fdr(ps: list[float]) -> list[float]:
    m = len(ps)
    if m == 0:
        return []
    order = np.argsort(ps)
    qs = np.ones(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = int(order[rank_rev])
        q = min(prev, ps[idx] * m / (rank_rev + 1))
        qs[idx] = q
        prev = q
    return qs.tolist()


def run_exp111() -> dict:
    print("=" * 72)
    print("EXP 111: BLIND BOTANICAL ORGAN COUNTS & PAGE-LAYOUT GEOMETRY AUDIT")
    print("=" * 72)

    colab_db = json.loads((ROOT / "data/ms408_colab_ink_dip_and_vision_objects.json").read_text(encoding="utf-8"))
    objs = colab_db["herbal_blind_organ_objects"]

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    fol_lines = defaultdict(list)
    for l in lines:
        if l.locus_class == "P" and l.tokens:
            fol_lines[l.folio].append(l)

    # Restrict to verified Herbal-A (`Scribe 1`, `Currier A`) to eliminate Currier A/B pigment & dialect confound!
    ha_fols = sorted(f for f in objs if f in fol_lines and fmeta.get(f, {}).get("I") == "H" and fmeta.get(f, {}).get("L") == "A")
    all_h_fols = sorted(f for f in objs if f in fol_lines and fmeta.get(f, {}).get("I") == "H")

    # Compute folio text stats & stem frequencies
    fol_stats = {}
    fol_stem_c = defaultdict(Counter)
    glob_ha_st = Counter()
    for f in all_h_fols:
        ls = fol_lines[f]
        n_lns = len(ls)
        n_toks = sum(len(l.tokens) for l in ls)
        n_paras = sum(1 for l in ls if l.is_para_start_line)
        n_end_m = sum(1 for l in ls if l.tokens[-1].word.endswith(("m", "g")))
        for l in ls:
            ws = [t.word for t in l.tokens]
            L = len(ws)
            for j, w in enumerate(ws):
                st = peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1)
                fol_stem_c[f][st] += 1
                if f in ha_fols:
                    glob_ha_st[st] += 1
        fol_stats[f] = {
            "n_lines": n_lns,
            "n_tokens": n_toks,
            "mean_words_per_line": n_toks / max(n_lns, 1),
            "n_paras": max(n_paras, 1),
            "end_m_rate": n_end_m / max(n_lns, 1),
        }

    # [111A] Within Homogeneous Herbal-A (`zero dialect/scribe confound`): Organ Counts vs Text Volume & Top-80 Stems
    org_tot = np.array([objs[f]["total_organ_blobs"] for f in ha_fols], dtype=np.float64)
    org_leaf = np.array([objs[f]["n_leaf_blobs"] for f in ha_fols], dtype=np.float64)
    org_root = np.array([objs[f]["n_root_blobs"] for f in ha_fols], dtype=np.float64)
    org_flow = np.array([objs[f]["n_flower_blobs"] for f in ha_fols], dtype=np.float64)
    tok_vec = np.array([fol_stats[f]["n_tokens"] for f in ha_fols], dtype=np.float64)
    para_vec = np.array([fol_stats[f]["n_paras"] for f in ha_fols], dtype=np.float64)

    r_org_tok, p_org_tok = spearmanr(org_tot, tok_vec)
    r_org_para, p_org_para = spearmanr(org_tot, para_vec)

    top80 = [s for s, _ in sorted(glob_ha_st.items(), key=lambda kv: (-kv[1], kv[0]))[:80]]
    raw_ps = []
    best_hits = []
    for st in top80:
        rates = np.array([fol_stem_c[f][st] / max(fol_stats[f]["n_tokens"], 1) for f in ha_fols], dtype=np.float64)
        for oname, ovec in (("leaf_count", org_leaf), ("root_count", org_root), ("flower_count", org_flow)):
            r_v, p_v = spearmanr(rates, ovec)
            p_clean = 1.0 if np.isnan(p_v) else float(p_v)
            raw_ps.append(p_clean)
            best_hits.append((p_clean, float(0.0 if np.isnan(r_v) else r_v), st, oname))
    qs = _bh_fdr(raw_ps)
    n_fdr_surv = sum(1 for q in qs if q < 0.05)
    min_q = float(min(qs)) if qs else 1.0
    best_hits.sort(key=lambda x: x[0])

    # [111B] Page Layout Geometry (`text_close_wrap_pct` vs Mean Line Length & `-m` Closure Rate)
    wrap_vec = np.array([objs[f]["text_close_wrap_pct"] for f in ha_fols], dtype=np.float64)
    wpl_vec = np.array([fol_stats[f]["mean_words_per_line"] for f in ha_fols], dtype=np.float64)
    endm_vec = np.array([fol_stats[f]["end_m_rate"] for f in ha_fols], dtype=np.float64)
    r_wrap_wpl, p_wrap_wpl = spearmanr(wrap_vec, wpl_vec)
    r_wrap_endm, p_wrap_endm = spearmanr(wrap_vec, endm_vec)

    print(f"\n[111A] Blind Visual Organ Counts on {len(ha_fols)} Homogeneous Herbal-A Folios (Currier A, Scribe 1):")
    print(f"  Total Organ Count <-> Folio Tokens r={r_org_tok:+.4f} (p={p_org_tok:.4f}) | <-> Paragraphs r={r_org_para:+.4f} (p={p_org_para:.4f})")
    print(f"  Top-80 Stems x 3 Organ Counts (240 tests): {n_fdr_surv}/240 survive BH-FDR < 0.05 (min q={min_q:.4f}; top raw: '{best_hits[0][2]}' vs {best_hits[0][3]} r={best_hits[0][1]:+.3f}, p={best_hits[0][0]:.4f})")
    print(f"\n[111B] Physical Page-Layout Geometry (Text-Close-Wrap % Around Plant Drawing):")
    print(f"  Close-Wrap % <-> Mean Words/Line r={r_wrap_wpl:+.4f} (p={p_wrap_wpl:.4f}) | <-> Line-Final -m Rate r={r_wrap_endm:+.4f} (p={p_wrap_endm:.4f})")

    out = {
        "111A_blind_herbal_organ_counts": {
            "n_herbal_a_folios": len(ha_fols),
            "total_organ_count_vs_tokens_r": round(float(r_org_tok), 4),
            "total_organ_count_vs_tokens_p": float(p_org_tok),
            "total_organ_count_vs_paras_r": round(float(r_org_para), 4),
            "total_organ_count_vs_paras_p": float(p_org_para),
            "n_stem_x_organ_tests": len(raw_ps),
            "n_surviving_bh_fdr_005": int(n_fdr_surv),
            "min_bh_fdr_q": round(min_q, 4),
        },
        "111B_page_layout_geometry": {
            "close_wrap_vs_words_per_line_r": round(float(r_wrap_wpl), 4),
            "close_wrap_vs_words_per_line_p": float(p_wrap_wpl),
            "close_wrap_vs_line_final_m_r": round(float(r_wrap_endm), 4),
            "close_wrap_vs_line_final_m_p": float(p_wrap_endm),
        },
    }
    out_path = ROOT / "results/exp111_blind_organ_counts_and_layout.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp111()
