#!/usr/bin/env python3
"""
Exp627: Blind Prediction of Within-Folio Paragraph 2-Register Body Score (`Comm A` vs `Comm B`)
From Line-0 Header Features (`p/f` Gallows, Line-0 Register Score, Line-0 Length, Paragraph Length),
Controlling for Folio Mean (Within-Folio Demeaned!) & Replicated Odd->Even.

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp623, which proved 20.47% of Currier-B's 2-register variance lives
    between paragraphs on the SAME folio (vs 13.36% null, z=+7.95, p=0.005).
  - Tests on Currier-B multi-line paragraphs (>=3 lines, n_body >= 2) whether Line-0 header
    properties predict the paragraph body's register score `R_body` (strictly excluding Line 0!),
    BOTH raw AND strictly within-folio demeaned (`R_body - folio_mean_R_body`), with blind
    Odd->Even replication and shuffled-Line-0 within-folio negative control!
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum
from exp621_two_register_line_score_autocorrelation_and_continuing_m_flip import _reg_score_morph

OUT_JSON = ROOT / "results" / "exp627_line0_header_predicts_within_folio_paragraph_2register_body.json"


def _has_pf(ws: list[str]) -> bool:
    return any("p" in w or "f" in w for w in ws)


def _w0_pf(ws: list[str]) -> bool:
    return ws[0].startswith(("p", "f")) if ws else False


def run_exp627() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_paras = defaultdict(list)
    cur_fol = None
    cur_p = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "B":
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        ws = [t.word for t in ln.tokens]
        if ln.folio != cur_fol or (is_start and cur_p):
            if cur_fol and len(cur_p) >= 3:
                fol_paras[cur_fol].append(cur_p)
            cur_fol = ln.folio
            cur_p = [ws]
        else:
            cur_p.append(ws)
    if cur_fol and len(cur_p) >= 3:
        fol_paras[cur_fol].append(cur_p)

    # Extract paragraph records (strictly requiring >=2 paragraphs on same folio for within-folio demeaning)
    recs = []
    for fol, plist in sorted(fol_paras.items()):
        if len(plist) < 2:
            continue
        fn = _fnum(fol)
        body_scores = [float(np.mean([_reg_score_morph(ws) for ws in p[1:]])) for p in plist]
        l0_scores = [_reg_score_morph(p[0]) for p in plist]
        fm_body = float(np.mean(body_scores))
        fm_l0 = float(np.mean(l0_scores))
        for p, rb, r0 in zip(plist, body_scores, l0_scores):
            recs.append({
                "folio": fol,
                "fnum": fn,
                "l0_reg": r0,
                "l0_reg_dm": r0 - fm_l0,
                "body_reg": rb,
                "body_reg_dm": rb - fm_body,
                "l0_len": len(p[0]),
                "n_lines": len(p),
                "w0_is_pf": _w0_pf(p[0]),
                "w0_is_p": p[0][0].startswith("p"),
                "w0_is_f": p[0][0].startswith("f"),
                "l0_pf_rate": sum(1 for w in p[0] if "p" in w or "f" in w) / len(p[0]),
            })

    def _eval_sub(sub: list[dict]) -> dict:
        rb = np.array([x["body_reg"] for x in sub])
        rb_dm = np.array([x["body_reg_dm"] for x in sub])
        r0 = np.array([x["l0_reg"] for x in sub])
        r0_dm = np.array([x["l0_reg_dm"] for x in sub])
        l0_len = np.array([x["l0_len"] for x in sub])
        n_lns = np.array([x["n_lines"] for x in sub])
        pf_rate = np.array([x["l0_pf_rate"] for x in sub])

        p_yes = [x["body_reg_dm"] for x in sub if x["w0_is_p"]]
        f_yes = [x["body_reg_dm"] for x in sub if x["w0_is_f"]]
        pf_no = [x["body_reg_dm"] for x in sub if not x["w0_is_pf"]]

        return {
            "n_paragraphs": len(sub),
            "raw_l0_reg_vs_body_reg": {
                "spearman_r": round(float(spearmanr(r0, rb)[0]), 4),
                "spearman_p": float(f"{spearmanr(r0, rb)[1]:.3e}"),
            },
            "within_folio_demeaned_l0_reg_vs_body_reg": {
                "spearman_r": round(float(spearmanr(r0_dm, rb_dm)[0]), 4),
                "spearman_p": float(f"{spearmanr(r0_dm, rb_dm)[1]:.3e}"),
                "pearson_r": round(float(pearsonr(r0_dm, rb_dm)[0]), 4),
                "pearson_p": float(f"{pearsonr(r0_dm, rb_dm)[1]:.3e}"),
            },
            "within_folio_demeaned_n_lines_vs_body_reg": {
                "spearman_r": round(float(spearmanr(n_lns, rb_dm)[0]), 4),
                "spearman_p": float(f"{spearmanr(n_lns, rb_dm)[1]:.3e}"),
            },
            "within_folio_demeaned_l0_len_vs_body_reg": {
                "spearman_r": round(float(spearmanr(l0_len, rb_dm)[0]), 4),
                "spearman_p": float(f"{spearmanr(l0_len, rb_dm)[1]:.3e}"),
            },
            "within_folio_demeaned_l0_pf_rate_vs_body_reg": {
                "spearman_r": round(float(spearmanr(pf_rate, rb_dm)[0]), 4),
                "spearman_p": float(f"{spearmanr(pf_rate, rb_dm)[1]:.3e}"),
            },
            "w0_p_vs_non_pf_body_dm_mwu_p": float(f"{mannwhitneyu(p_yes, pf_no, alternative='two-sided').pvalue:.3e}") if len(p_yes) >= 5 and len(pf_no) >= 5 else 1.0,
            "w0_p_vs_w0_f_body_dm_mwu_p": float(f"{mannwhitneyu(p_yes, f_yes, alternative='two-sided').pvalue:.3e}") if len(p_yes) >= 5 and len(f_yes) >= 5 else 1.0,
        }

    # Negative control: shuffle Line-0 <-> Body pairing strictly within each folio (200x)
    rng = random.Random(42)
    by_f = defaultdict(list)
    for x in recs:
        by_f[x["folio"]].append(x)
    obs_dm_r = float(spearmanr([x["l0_reg_dm"] for x in recs], [x["body_reg_dm"] for x in recs])[0])
    null_rs = []
    for _ in range(200):
        xs, ys = [], []
        for fol, items in by_f.items():
            b_sh = [it["body_reg_dm"] for it in items]
            rng.shuffle(b_sh)
            for it, bs in zip(items, b_sh):
                xs.append(it["l0_reg_dm"])
                ys.append(bs)
        null_rs.append(float(spearmanr(xs, ys)[0]))
    arr_n = np.array(null_rs)
    p_perm = (int(np.sum(arr_n >= obs_dm_r)) + 1) / 201.0

    out = {
        "experiment": "Exp627: Blind Prediction of Within-Folio Paragraph 2-Register Body Score From Line-0 Header Features",
        "all_multi_para_folios": _eval_sub(recs),
        "odd_folios": _eval_sub([x for x in recs if x["fnum"] % 2 == 1]),
        "even_folios": _eval_sub([x for x in recs if x["fnum"] % 2 == 0]),
        "within_folio_line0_shuffle_negctrl_200x": {
            "obs_demeaned_spearman_r": round(obs_dm_r, 4),
            "null_mean_r": round(float(arr_n.mean()), 4),
            "perm_p_200x": round(float(p_perm), 4),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp627()
