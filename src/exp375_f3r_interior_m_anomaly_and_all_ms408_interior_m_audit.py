#!/usr/bin/env python3
"""
Exp375: Full-Manuscript Audit of Interior-Line `-m` Tokens (`f3r` 79% Interior `S:m` Anomaly)
& Direct Clause-Reset Test on the Immediately Following Token `w_{i+1}`!

Exp374 discovered that `f3r` (#2/224 most anomalous folio) has `S:m = 12.3%`, with 79% occurring
INSIDE the line (non-final!) rather than at Line-Final.
Does an interior-line `-m` token act as a **mid-line clause/record terminator** that resets the
following word `w_{i+1}` toward Line-Initial 5-dial statistics (or is it a lexical/scribal quirk)?

  1. Part A — Full-MS Distribution of Line-Final vs. Interior `-m` (`w.endswith('m')`) across
     all prose folios (ranking the top interior-`-m` folios, testing `f3r`'s exact binomial/Fisher
     singularity!).
  2. Part B — Direct Clause-Reset Test on `w_{i+1}` Immediately Following an Interior `-m` Token:
     Compares the 5-dial profile of `Post-Interior-m` tokens (`w_{i+1}`) against (i) `Ordinary
     Line-Medial` tokens and (ii) `Line-Initial` tokens (cosine similarity + Fisher tests on
     Line-Initial markers `P:o`, `G:p`, `G:t`, `P:d`, `P:qo`!).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp375_f3r_interior_m_anomaly_and_all_ms408_interior_m_audit.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_exp375() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    feat_keys = sorted(r[1] for r in RULEBOOK_22)

    fol_m_int, fol_m_lf, fol_tot = Counter(), Counter(), Counter()
    post_m_toks, ord_med_toks, line_init_toks = [], [], []
    f3r_m_examples = []

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if len(ws) < 2:
            continue
        f = ln.folio
        fol_tot[f] += len(ws)
        line_init_toks.append(ws[0])
        for i, w in enumerate(ws):
            is_m = w.endswith("m")
            if is_m:
                if i == len(ws) - 1:
                    fol_m_lf[f] += 1
                else:
                    fol_m_int[f] += 1
                    post_m_toks.append(ws[i + 1])
                    if f == "f3r":
                        f3r_m_examples.append((w, ws[i + 1]))
            elif i < len(ws) - 1:
                ord_med_toks.append(ws[i + 1])

    tot_int = sum(fol_m_int.values())
    tot_lf = sum(fol_m_lf.values())
    # Top interior-m folios
    fol_rows = []
    for f, ci in fol_m_int.most_common(15):
        cl = fol_m_lf[f]
        fol_rows.append({
            "folio": f,
            "section": fmeta.get(f, {}).get("I", "?"),
            "currier_lang": fmeta.get(f, {}).get("L", "?"),
            "m_interior": ci,
            "m_line_final": cl,
            "pct_interior": round(100.0 * ci / max(ci + cl, 1), 1),
            "m_int_per_100tok": round(100.0 * ci / max(fol_tot[f], 1), 2),
        })

    # Exact Fisher test: f3r interior-m rate vs rest of manuscript
    f3r_int, f3r_lf = fol_m_int["f3r"], fol_m_lf["f3r"]
    or_f3r, p_f3r = fisher_exact([[f3r_int, f3r_lf], [tot_int - f3r_int, tot_lf - f3r_lf]])

    # Part B: 22D 5-slot profile comparison (Post-Interior-m vs Ordinary Medial vs Line-Initial)
    def _vec22(words):
        c = Counter()
        for w in words:
            for ft in _extract_5slots(w, sub_map):
                c[ft] += 1
        n = max(len(words), 1)
        return np.array([c[k] / n for k in feat_keys], dtype=float), c

    v_pm, c_pm = _vec22(post_m_toks)
    v_om, c_om = _vec22(ord_med_toks)
    v_li, c_li = _vec22(line_init_toks)

    # Centered cosine against Line-Initial vs Ordinary Medial
    mu = (v_pm + v_om + v_li) / 3.0
    cos_pm_to_li = _cos(v_pm - mu, v_li - mu)
    cos_pm_to_om = _cos(v_pm - mu, v_om - mu)
    l2_pm_to_li = float(np.linalg.norm(v_pm - v_li))
    l2_pm_to_om = float(np.linalg.norm(v_pm - v_om))

    # Key Line-Initial markers check on Post-Interior-m vs Ordinary Medial
    n_pm, n_om, n_li = len(post_m_toks), len(ord_med_toks), len(line_init_toks)
    marker_tests = {}
    for mk in ("P:o", "P:qo", "P:ch", "P:d", "G:p", "G:t", "V:a", "V:e"):
        a, b = c_pm[mk], n_pm - c_pm[mk]
        c_, d = c_om[mk], n_om - c_om[mk]
        or_v, p_v = fisher_exact([[a, b], [c_, d]])
        marker_tests[mk] = {
            "post_m_pct": round(100.0 * a / max(n_pm, 1), 2),
            "ord_med_pct": round(100.0 * c_ / max(n_om, 1), 2),
            "line_init_pct": round(100.0 * c_li[mk] / max(n_li, 1), 2),
            "post_m_vs_ord_OR": round(float(or_v), 3),
            "fisher_p": float(p_v),
        }

    result = {
        "experiment": "Exp375",
        "partA_interior_m_distribution": {
            "total_m_interior": tot_int,
            "total_m_line_final": tot_lf,
            "corpus_pct_m_interior": round(100.0 * tot_int / max(tot_int + tot_lf, 1), 2),
            "f3r_m_interior": f3r_int,
            "f3r_m_line_final": f3r_lf,
            "f3r_vs_rest_interior_OR": round(float(or_f3r), 2),
            "f3r_vs_rest_fisher_p": float(p_f3r),
            "f3r_sample_pairs": f3r_m_examples[:10],
            "top_10_interior_m_folios": fol_rows[:10],
        },
        "partB_clause_reset_test_post_interior_m": {
            "n_post_interior_m": n_pm,
            "n_ord_medial": n_om,
            "n_line_initial": n_li,
            "centered_cos_post_m_to_line_init": round(cos_pm_to_li, 4),
            "centered_cos_post_m_to_ord_med": round(cos_pm_to_om, 4),
            "l2_dist_post_m_to_line_init": round(l2_pm_to_li, 4),
            "l2_dist_post_m_to_ord_med": round(l2_pm_to_om, 4),
            "closer_to_line_init_than_medial": bool(l2_pm_to_li < l2_pm_to_om),
            "marker_comparisons": marker_tests,
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp375 saved to {OUT_JSON}")
    print(f"  Part A Corpus interior -m: {tot_int}/{tot_int+tot_lf} ({result['partA_interior_m_distribution']['corpus_pct_m_interior']}%) | f3r: {f3r_int}/{f3r_int+f3r_lf} (OR={or_f3r:.2f}, p={p_f3r:.3e})")
    print(f"  Part B Post-Interior-m (n={n_pm}): L2 to Line-Init={l2_pm_to_li:.4f} vs L2 to Ord-Med={l2_pm_to_om:.4f} (closer to Init={l2_pm_to_li < l2_pm_to_om})")
    for mk, d in marker_tests.items():
        if d["fisher_p"] < 0.05:
            print(f"    {mk:6s}: Post-m={d['post_m_pct']:5.2f}% vs Med={d['ord_med_pct']:5.2f}% (Init={d['line_init_pct']:5.2f}%, OR={d['post_m_vs_ord_OR']}, p={d['fisher_p']:.2e})")
    return result


if __name__ == "__main__":
    run_exp375()
