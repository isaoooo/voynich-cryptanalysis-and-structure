#!/usr/bin/env python3
"""
Exp612: Complete Currier-B Clause-Boundary Architecture — Post-`qo-` Right Context (`W_{qo+1}`),
Internal Structure of Line-Final `-m` Lines, and Cross-Line Post-`-m` Opening (`W_0, W_1`)
with Blind Odd->Even Folio Replication and Shuffled Negative Control.

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp608, which unified Currier-B `qo-` control (Odd->Even r=+0.922, p=2.2e-11):
    inline `-edy/-ey` launch `qo-` (31-39%), `[R+L]/aiin/-or/-in` block `qo-` (2-7%), and
    cross-line ONLY line-final `-m` blocks `qo-` (6.96% vs 12.94%, p=1.67e-5).
  - Completes the clause-boundary cycle by testing:
      1. What immediately follows `qo-` (`W_{qo+1}` morphological classes + `LINE_END`) vs
         Currier-B background, with blind Odd->Even replication and shuffled control.
      2. Whether line-final `-m` lines have distinct internal composition (length, `-edy`, `-ey`,
         `qo-`, `[R+L]` density) vs non-`-m` lines, and what classes REPLACE `qo-` at `W_0`
         (and `W_1`) on the immediately following line!
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum
from exp605_currier_b_rl_constituent_4word_frame_anatomy import _morph_cat, R_HEADS, L_POST

OUT_JSON = ROOT / "results" / "exp612_qo_post_context_and_line_final_m_clause_boundary_anatomy.json"


def _post_qo_table(lines: list[list[str]]) -> list[dict]:
    tc, bg = Counter(), Counter()
    for ws in lines:
        L = len(ws)
        for i, w in enumerate(ws):
            nxt = "LINE_END" if i + 1 >= L else ws[i + 1]
            c = _morph_cat(nxt)
            bg[c] += 1
            if w.startswith("qo"):
                tc[c] += 1
    tot_t = sum(tc.values())
    tot_b = sum(bg.values()) - tot_t
    rows = []
    for k in sorted(bg):
        a = tc[k]
        b = tot_t - a
        c = bg[k] - a
        d = tot_b - c
        if tot_t == 0 or (a + c) < 20:
            continue
        orv, pv = fisher_exact([[a, b], [c, d]])
        lor = math.log2(((a + 0.5) / (tot_t + 1.0)) / ((c + 0.5) / (tot_b + 1.0)))
        rows.append({
            "cat": k,
            "n_after_qo": a,
            "pct_after_qo": round(100.0 * a / tot_t, 2),
            "pct_bg": round(100.0 * c / max(tot_b, 1), 2),
            "fisher_or": round(float(orv), 3),
            "log2_or": round(lor, 3),
            "fisher_p": float(f"{pv:.3e}"),
        })
    return sorted(rows, key=lambda x: x["log2_or"], reverse=True)


def _m_line_audit(fol_lines: dict[str, list[list[str]]]) -> dict:
    m_lens, nm_lens = [], []
    m_edy, nm_edy = [], []
    m_qo, nm_qo = [], []
    next_w0_m, next_w0_nm = Counter(), Counter()
    next_w1_m, next_w1_nm = Counter(), Counter()

    for fol, lines in fol_lines.items():
        for li, ws in enumerate(lines):
            is_m = ws[-1].endswith("m")
            body = ws[:-1]
            L = len(ws)
            edy_r = sum(1 for w in body if w.endswith("edy")) / max(len(body), 1)
            qo_r = sum(1 for w in body if w.startswith("qo")) / max(len(body), 1)
            if is_m:
                m_lens.append(L)
                m_edy.append(edy_r)
                m_qo.append(qo_r)
            else:
                nm_lens.append(L)
                nm_edy.append(edy_r)
                nm_qo.append(qo_r)

            if li + 1 < len(lines) and len(lines[li + 1]) >= 2:
                w0_cat = _morph_cat(lines[li + 1][0])
                w1_cat = _morph_cat(lines[li + 1][1])
                if is_m:
                    next_w0_m[w0_cat] += 1
                    next_w1_m[w1_cat] += 1
                else:
                    next_w0_nm[w0_cat] += 1
                    next_w1_nm[w1_cat] += 1

    def _next_table(cm: Counter, cnm: Counter) -> list[dict]:
        tm, tnm = sum(cm.values()), sum(cnm.values())
        rows = []
        for k in sorted(set(cm) | set(cnm)):
            a, b = cm[k], tm - cm[k]
            c, d = cnm[k], tnm - cnm[k]
            if (a + c) < 20:
                continue
            orv, pv = fisher_exact([[a, b], [c, d]])
            lor = math.log2(((a + 0.5) / (tm + 1.0)) / ((c + 0.5) / (tnm + 1.0)))
            rows.append({
                "cat": k,
                "pct_after_m": round(100.0 * a / max(tm, 1), 2),
                "pct_after_non_m": round(100.0 * c / max(tnm, 1), 2),
                "fisher_or": round(float(orv), 3),
                "log2_or": round(lor, 3),
                "fisher_p": float(f"{pv:.3e}"),
            })
        return sorted(rows, key=lambda x: x["log2_or"], reverse=True)

    return {
        "n_m_lines": len(m_lens),
        "n_non_m_lines": len(nm_lens),
        "line_length": {
            "m_mean": round(float(np.mean(m_lens)), 2),
            "non_m_mean": round(float(np.mean(nm_lens)), 2),
            "mwu_p": float(f"{mannwhitneyu(m_lens, nm_lens, alternative='two-sided').pvalue:.3e}"),
        },
        "body_edy_rate_pct": {
            "m_mean": round(100.0 * float(np.mean(m_edy)), 2),
            "non_m_mean": round(100.0 * float(np.mean(nm_edy)), 2),
            "mwu_p": float(f"{mannwhitneyu(m_edy, nm_edy, alternative='two-sided').pvalue:.3e}"),
        },
        "body_qo_rate_pct": {
            "m_mean": round(100.0 * float(np.mean(m_qo)), 2),
            "non_m_mean": round(100.0 * float(np.mean(nm_qo)), 2),
            "mwu_p": float(f"{mannwhitneyu(m_qo, nm_qo, alternative='two-sided').pvalue:.3e}"),
        },
        "next_line_W0_after_m": _next_table(next_w0_m, next_w0_nm),
        "next_line_W1_after_m": _next_table(next_w1_m, next_w1_nm),
    }


def run_exp612() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_all, fol_odd, fol_even = defaultdict(list), defaultdict(list), defaultdict(list)
    l_all, l_odd, l_even = [], [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "B":
            continue
        ws = [t.word for t in ln.tokens]
        l_all.append(ws)
        fol_all[ln.folio].append(ws)
        if _fnum(ln.folio) % 2 == 1:
            l_odd.append(ws)
            fol_odd[ln.folio].append(ws)
        else:
            l_even.append(ws)
            fol_even[ln.folio].append(ws)

    pq_all = _post_qo_table(l_all)
    pq_odd = _post_qo_table(l_odd)
    pq_even = _post_qo_table(l_even)
    mo = {r["cat"]: r["log2_or"] for r in pq_odd}
    me = {r["cat"]: r["log2_or"] for r in pq_even}
    common_pq = sorted(set(mo) & set(me))
    r_pq, p_pq = spearmanr([mo[k] for k in common_pq], [me[k] for k in common_pq])

    # Shuffled negative control for post-qo
    rng = random.Random(42)
    l_shuf = [rng.sample(ws, len(ws)) for ws in l_all]
    pq_shuf = _post_qo_table(l_shuf)

    m_all = _m_line_audit(fol_all)
    m_odd = _m_line_audit(fol_odd)
    m_even = _m_line_audit(fol_even)
    mo0 = {r["cat"]: r["log2_or"] for r in m_odd["next_line_W0_after_m"]}
    me0 = {r["cat"]: r["log2_or"] for r in m_even["next_line_W0_after_m"]}
    c0 = sorted(set(mo0) & set(me0))
    r_m0, p_m0 = spearmanr([mo0[k] for k in c0], [me0[k] for k in c0])

    out = {
        "experiment": "Exp612: Complete Currier-B Clause-Boundary Architecture (`W_{qo+1}` Right Context + Line-Final `-m` Internal & Cross-Line `W_0/W_1` Anatomy)",
        "post_qo_W_plus_1_full": pq_all,
        "post_qo_odd_even_replication": {
            "n_cats": len(common_pq),
            "spearman_r": round(float(r_pq), 4),
            "spearman_p": float(f"{p_pq:.3e}"),
        },
        "post_qo_shuffled_negctrl_top_and_bottom": {
            "top": pq_shuf[0],
            "bottom": pq_shuf[-1],
        },
        "line_final_m_anatomy": m_all,
        "next_line_W0_after_m_odd_even_replication": {
            "n_cats": len(c0),
            "spearman_r": round(float(r_m0), 4),
            "spearman_p": float(f"{p_m0:.3e}"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp612()
