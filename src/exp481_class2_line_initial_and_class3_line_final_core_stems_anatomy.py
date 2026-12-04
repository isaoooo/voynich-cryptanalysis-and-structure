#!/usr/bin/env python3
"""
Exp481: Dissecting Class 2 (Universal Line-Initial Openers: sa, y, so, sho, yke...)
and Class 3 (Universal Line-Final Closers: ta, da, al, lk, dy, ra...) Across ALL 5 Sections!

Tests:
  1. Cross-Section Universality: Do Class 2 (early) and Class 3 (late) maintain their
     exact positional gap (Class 3 mean_pos > Class 2 mean_pos) in ALL 5 prose sections
     (Herbal-A, Balneo, Q20, Herbal-B, Pharma Prose)?
  2. Paragraph-Start (P0) vs Body-Line-Start (w0) Enrichment of Class 2:
     Are Class 2 stems paragraph headers OR every-line openers?
  3. Grammatical-Bracket vs Content-Word Test: Compare Mean Folio-IDF (page specificity)
     across all 4 classes (C0, C1, C2, C3) — are C2/C3 low-IDF universal grammatical
     brackets or high-IDF page-specific content stems?
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _build_context_matrix, _kmeans_det, _fnum,
)

OUT_JSON = ROOT / "results" / "exp481_class2_line_initial_and_class3_line_final_core_stems_anatomy.json"


def run_exp481() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_seqs = []
    all_cnt = Counter()
    folio_stems = defaultdict(set)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 4:
            continue
        ps = [_peel(t.word, ROT_PREFS, CLOSE_SUFS) for t in ln.tokens]
        all_cnt.update(ps)
        folio_stems[ln.folio].update(ps)
        if _fnum(ln.folio) % 2 == 1:
            odd_seqs.append(ps)

    top100 = [s for s, _ in all_cnt.most_common(100)]
    M_odd = _build_context_matrix(odd_seqs, top100, top100[:30])
    U, S, _ = np.linalg.svd(M_odd - M_odd.mean(axis=0), full_matrices=False)
    labels = _kmeans_det(U[:, :6] * S[:6], k=4, seed=478)
    s2c = {top100[i]: int(labels[i]) for i in range(100)}

    # Folio-IDF of each stem
    N_f = len(folio_stems)
    df = Counter()
    for st_set in folio_stems.values():
        for s in st_set:
            df[s] += 1
    idf = {s: math.log2(N_f / max(df[s], 1)) for s in top100}
    idf_by_class = {
        f"Class_{c}": {
            "n_stems": sum(1 for i in range(100) if labels[i] == c),
            "mean_folio_idf_bits": round(float(np.mean([idf[top100[i]] for i in range(100) if labels[i] == c])), 3),
        }
        for c in range(4)
    }

    # Cross-section positional gap (Class 2 vs Class 3) + P0 vs body-w0 check for Class 2
    sec_pos = {s: {2: [], 3: []} for s in ("Herbal_A", "Balneo", "Q20_Recipes", "Herbal_B", "Pharma_Prose")}
    c2_p0 = c2_p0_tot = c2_body_w0 = c2_body_w0_tot = 0

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        sec = None
        if ln.section == "H" and str(ln.language) == "A":
            sec = "Herbal_A"
        elif 75 <= fn <= 84:
            sec = "Balneo"
        elif 103 <= fn <= 116:
            sec = "Q20_Recipes"
        elif ln.section == "H" and str(ln.language) == "B":
            sec = "Herbal_B"
        elif ln.section == "P":
            sec = "Pharma_Prose"

        ps = [_peel(w, ROT_PREFS, CLOSE_SUFS) for w in ws]
        L = len(ps)
        if sec:
            for i, st in enumerate(ps):
                c = s2c.get(st)
                if c in (2, 3):
                    sec_pos[sec][c].append(i / max(L - 1, 1))

        # P0 w0 vs body w0 for Class 2
        if ps[0] in s2c:
            if ln.is_para_start_line:
                c2_p0_tot += 1
                if s2c[ps[0]] == 2:
                    c2_p0 += 1
            else:
                c2_body_w0_tot += 1
                if s2c[ps[0]] == 2:
                    c2_body_w0 += 1

    sec_out = {}
    n_sig_sections = 0
    for sec, d in sec_pos.items():
        m2 = float(np.mean(d[2])) if d[2] else 0.5
        m3 = float(np.mean(d[3])) if d[3] else 0.5
        _, p_mw = mannwhitneyu(d[3], d[2], alternative="greater") if (d[2] and d[3]) else (0.0, 1.0)
        if p_mw < 0.01:
            n_sig_sections += 1
        sec_out[sec] = {
            "n_c2": len(d[2]),
            "n_c3": len(d[3]),
            "class2_mean_pos": round(m2, 3),
            "class3_mean_pos": round(m3, 3),
            "gap_c3_minus_c2": round(m3 - m2, 3),
            "mw_p_c3_gt_c2": float(p_mw),
        }

    or_p0, p_p0 = fisher_exact([[c2_p0, c2_p0_tot - c2_p0], [c2_body_w0, c2_body_w0_tot - c2_body_w0]])

    result = {
        "experiment": "Exp481",
        "n_sections_c3_gt_c2_sig_001": f"{n_sig_sections}/5",
        "by_section_class2_vs_class3_pos": sec_out,
        "class2_para_start_P0_vs_body_w0": {
            "P0_w0_class2_pct": round(100.0 * c2_p0 / max(c2_p0_tot, 1), 2),
            "body_w0_class2_pct": round(100.0 * c2_body_w0 / max(c2_body_w0_tot, 1), 2),
            "odds_ratio_P0_over_body": round(float(or_p0), 3),
            "fisher_p": round(float(p_p0), 5),
        },
        "folio_idf_by_class": idf_by_class,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp481 (Class 2 Line-Initial & Class 3 Line-Final Anatomy) saved to {OUT_JSON}")
    print(f"  Sections with Class3 > Class2 (p<0.01): {n_sig_sections}/5")
    for sec, d in sec_out.items():
        print(f"    {sec:13s}: C2={d['class2_mean_pos']:.3f} vs C3={d['class3_mean_pos']:.3f} (gap=+{d['gap_c3_minus_c2']:.3f}, p={d['mw_p_c3_gt_c2']:.2e})")
    p0d = result["class2_para_start_P0_vs_body_w0"]
    print(f"  Class 2 at P0 vs Body w0: P0={p0d['P0_w0_class2_pct']}% vs Body={p0d['body_w0_class2_pct']}% (OR={p0d['odds_ratio_P0_over_body']}, p={p0d['fisher_p']})")
    print(f"  Mean Folio-IDF by class: { {k: v['mean_folio_idf_bits'] for k, v in idf_by_class.items()} }")
    return result


if __name__ == "__main__":
    run_exp481()
