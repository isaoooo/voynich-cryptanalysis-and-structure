#!/usr/bin/env python3
"""
Exp593: Root-Cause Dissection of the Manuscript-Wide Verso-Only Top->Bottom Gradient
(Herbal-B & Astro Same-Leaf Extension, Physical Facing-Opening vs Same-Leaf Test,
Single-Paragraph vs Multi-Paragraph Stratification, and Shuffled Line Negative Control).

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp588 (Q20/Balneo Verso `-edy` Top->Bottom slope 3.2x steeper, 16/21 leaves, p=0.0127)
    and Exp591 (Currier-A 50 leaves: Verso-only `qo-` drop -0.0843, p=3.82e-6, paired p=0.00673;
    Verso-only `ch/sh-` rise +0.0719, p=0.00912, paired p=0.0390).
  - Answers four root-cause questions:
    1. Does the Verso-only gradient also appear in Herbal-B and Astro/Cosmo same-leaf pairs?
    2. Facing Opening (`fNv` left page vs `f(N+1)r` right page) vs Same Leaf (`fNr` vs `fNv`):
       Does Verso still differ from its physically facing Recto on the exact same open spread?
    3. Single-Paragraph vs Multi-Paragraph Verso pages: Does the Verso-only gradient hold EVEN
       inside single-paragraph Verso pages (ruling out a multi-paragraph count artifact)?
    4. Within-page line-order shuffle negative control (200x): collapses Verso-vs-Recto slope diff to 0.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp593_verso_only_gradient_root_cause_herbalB_astro_and_facing_opening.json"


def _line_slope(lines: list[list[str]], pred) -> float:
    if len(lines) < 3:
        return 0.0
    xs = np.linspace(0.0, 1.0, len(lines))
    ys = np.array([sum(1 for w in ln if pred(w)) / max(len(ln), 1) for ln in lines])
    return float(np.polyfit(xs, ys, 1)[0])


def _wilcoxon_pair(a_vals: list[float], b_vals: list[float]) -> dict:
    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    nz = [d for d in diffs if abs(d) > 1e-9]
    pv = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
    nz_a = [x for x in a_vals if abs(x) > 1e-9]
    nz_b = [x for x in b_vals if abs(x) > 1e-9]
    pa0 = float(wilcoxon(nz_a).pvalue) if len(nz_a) >= 5 else 1.0
    pb0 = float(wilcoxon(nz_b).pvalue) if len(nz_b) >= 5 else 1.0
    return {
        "n_pairs": len(a_vals),
        "a_mean": round(float(np.mean(a_vals)), 4) if a_vals else 0.0,
        "b_mean": round(float(np.mean(b_vals)), 4) if b_vals else 0.0,
        "diff_b_minus_a": round(float(np.mean(diffs)), 4) if diffs else 0.0,
        "n_b_gt_a": sum(1 for d in diffs if d > 0),
        "wilcoxon_p": float(f"{pv:.3e}"),
        "a_vs_zero_p": float(f"{pa0:.3e}"),
        "b_vs_zero_p": float(f"{pb0:.3e}"),
    }


def run_exp593() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lines_by_fol = defaultdict(list)
    paras_by_fol = defaultdict(int)
    fol_sec = {}
    fol_lang = {}
    para_blocks_by_fol = defaultdict(list)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        fol = ln.folio
        ws = [t.word for t in ln.tokens]
        lines_by_fol[fol].append(ws)
        fol_sec[fol] = ln.section
        fol_lang[fol] = str(ln.language)
        if bool(getattr(ln, "is_para_start_line", False)) or not para_blocks_by_fol[fol]:
            paras_by_fol[fol] += 1
            para_blocks_by_fol[fol].append([ws])
        else:
            para_blocks_by_fol[fol][-1].append(ws)

    preds = {
        "slope_edy": lambda w: w.endswith("edy"),
        "slope_ey": lambda w: w.endswith("ey") and not w.endswith("edy"),
        "slope_qo": lambda w: w.startswith("qo"),
        "slope_ch_sh": lambda w: w.startswith(("ch", "sh")),
    }

    page = {}
    for fol, lns in sorted(lines_by_fol.items()):
        if fol[-1:] not in ("r", "v") or len(lns) < 4:
            continue
        fn, sd = _fnum(fol), fol[-1]
        body = lns[1:]
        d = {
            "folio": fol,
            "sec": fol_sec[fol],
            "lang": fol_lang[fol],
            "n_lines": len(lns),
            "n_paras": max(paras_by_fol[fol], 1),
            "body_lines": body,
        }
        for k, fn_pred in preds.items():
            d[k] = _line_slope(body, fn_pred)
            # Also within-paragraph mean slope (for paragraphs with >= 4 lines)
            p_slopes = [
                _line_slope(blk[1:], fn_pred)
                for blk in para_blocks_by_fol[fol]
                if len(blk) >= 4
            ]
            d[f"within_para_{k}"] = float(np.mean(p_slopes)) if p_slopes else None
        page[(fn, sd)] = d

    # 1. Herbal-B and Astro/Cosmo same-leaf paired tests
    herbal_b_leaves = sorted({
        fn for (fn, _) in page
        if (fn, "r") in page and (fn, "v") in page
        and page[(fn, "r")]["sec"] == "H" and page[(fn, "v")]["sec"] == "H"
        and page[(fn, "r")]["lang"] == "B" and page[(fn, "v")]["lang"] == "B"
    })
    astro_leaves = sorted({
        fn for (fn, _) in page
        if (fn, "r") in page and (fn, "v") in page
        and page[(fn, "r")]["sec"] in ("A", "C", "Z") and page[(fn, "v")]["sec"] in ("A", "C", "Z")
    })
    herbal_b_res = {
        k: _wilcoxon_pair([page[(fn, "r")][k] for fn in herbal_b_leaves],
                          [page[(fn, "v")][k] for fn in herbal_b_leaves])
        for k in preds
    }
    astro_res = {
        k: _wilcoxon_pair([page[(fn, "r")][k] for fn in astro_leaves],
                          [page[(fn, "v")][k] for fn in astro_leaves])
        for k in preds
    }

    # 2. Physical Facing Opening (fNv left page vs f(N+1)r right page) in Currier-A and Currier-B (Q20/Balneo)
    cur_a_openings = sorted({
        fn for (fn, sd) in page
        if sd == "v" and (fn + 1, "r") in page
        and page[(fn, "v")]["lang"] == "A" and page[(fn + 1, "r")]["lang"] == "A"
        and page[(fn, "v")]["sec"] == page[(fn + 1, "r")]["sec"]
    })
    cur_b_openings = sorted({
        fn for (fn, sd) in page
        if sd == "v" and (fn + 1, "r") in page
        and page[(fn, "v")]["sec"] in ("S", "B") and page[(fn + 1, "r")]["sec"] == page[(fn, "v")]["sec"]
    })
    # Note: a = f(N+1)r (facing Recto), b = fNv (facing Verso), so diff_b_minus_a = Verso - FacingRecto
    facing_cur_a = {
        k: _wilcoxon_pair([page[(fn + 1, "r")][k] for fn in cur_a_openings],
                          [page[(fn, "v")][k] for fn in cur_a_openings])
        for k in ("slope_qo", "slope_ch_sh")
    }
    facing_cur_b = {
        k: _wilcoxon_pair([page[(fn + 1, "r")][k] for fn in cur_b_openings],
                          [page[(fn, "v")][k] for fn in cur_b_openings])
        for k in ("slope_edy", "slope_ey", "slope_qo")
    }

    # 3. Single-Paragraph vs Multi-Paragraph stratification (Currier-A Verso qo-/ch_sh- & Currier-B Q20/Balneo -edy)
    cur_a_leaves = sorted({
        fn for (fn, _) in page
        if (fn, "r") in page and (fn, "v") in page
        and page[(fn, "r")]["lang"] == "A" and page[(fn, "v")]["lang"] == "A"
        and page[(fn, "r")]["sec"] == page[(fn, "v")]["sec"]
    })
    cur_a_single_p_verso = [fn for fn in cur_a_leaves if page[(fn, "v")]["n_paras"] == 1]
    cur_a_multi_p_verso = [fn for fn in cur_a_leaves if page[(fn, "v")]["n_paras"] >= 2]
    cur_a_strat = {
        "single_para_verso_qo": _wilcoxon_pair(
            [page[(fn, "r")]["slope_qo"] for fn in cur_a_single_p_verso],
            [page[(fn, "v")]["slope_qo"] for fn in cur_a_single_p_verso],
        ),
        "multi_para_verso_qo": _wilcoxon_pair(
            [page[(fn, "r")]["slope_qo"] for fn in cur_a_multi_p_verso],
            [page[(fn, "v")]["slope_qo"] for fn in cur_a_multi_p_verso],
        ),
        "single_para_verso_ch_sh": _wilcoxon_pair(
            [page[(fn, "r")]["slope_ch_sh"] for fn in cur_a_single_p_verso],
            [page[(fn, "v")]["slope_ch_sh"] for fn in cur_a_single_p_verso],
        ),
        "multi_para_verso_ch_sh": _wilcoxon_pair(
            [page[(fn, "r")]["slope_ch_sh"] for fn in cur_a_multi_p_verso],
            [page[(fn, "v")]["slope_ch_sh"] for fn in cur_a_multi_p_verso],
        ),
    }

    # Within-paragraph mean slope paired Recto vs Verso (Currier-A qo-, Currier-B Q20/Balneo -edy)
    cur_a_wp_leaves = [
        fn for fn in cur_a_leaves
        if page[(fn, "r")]["within_para_slope_qo"] is not None
        and page[(fn, "v")]["within_para_slope_qo"] is not None
    ]
    cur_b_leaves = sorted({
        fn for (fn, _) in page
        if (fn, "r") in page and (fn, "v") in page
        and page[(fn, "r")]["sec"] in ("S", "B") and page[(fn, "v")]["sec"] == page[(fn, "r")]["sec"]
    })
    cur_b_wp_leaves = [
        fn for fn in cur_b_leaves
        if page[(fn, "r")]["within_para_slope_edy"] is not None
        and page[(fn, "v")]["within_para_slope_edy"] is not None
    ]
    within_para_res = {
        "currier_a_within_para_qo": _wilcoxon_pair(
            [page[(fn, "r")]["within_para_slope_qo"] for fn in cur_a_wp_leaves],
            [page[(fn, "v")]["within_para_slope_qo"] for fn in cur_a_wp_leaves],
        ),
        "currier_a_within_para_ch_sh": _wilcoxon_pair(
            [page[(fn, "r")]["within_para_slope_ch_sh"] for fn in cur_a_wp_leaves],
            [page[(fn, "v")]["within_para_slope_ch_sh"] for fn in cur_a_wp_leaves],
        ),
        "currier_b_q20_balneo_within_para_edy": _wilcoxon_pair(
            [page[(fn, "r")]["within_para_slope_edy"] for fn in cur_b_wp_leaves],
            [page[(fn, "v")]["within_para_slope_edy"] for fn in cur_b_wp_leaves],
        ),
    }

    # 4. Within-page line-order shuffle negative control (200x)
    rng = random.Random(42)
    shuf_a_diffs, shuf_b_diffs = [], []
    for _ in range(200):
        da = [
            _line_slope(rng.sample(page[(fn, "v")]["body_lines"], len(page[(fn, "v")]["body_lines"])), preds["slope_qo"])
            - _line_slope(rng.sample(page[(fn, "r")]["body_lines"], len(page[(fn, "r")]["body_lines"])), preds["slope_qo"])
            for fn in cur_a_leaves
        ]
        shuf_a_diffs.append(float(np.mean(da)))
        db = [
            _line_slope(rng.sample(page[(fn, "v")]["body_lines"], len(page[(fn, "v")]["body_lines"])), preds["slope_edy"])
            - _line_slope(rng.sample(page[(fn, "r")]["body_lines"], len(page[(fn, "r")]["body_lines"])), preds["slope_edy"])
            for fn in cur_b_leaves
        ]
        shuf_b_diffs.append(float(np.mean(db)))

    obs_a_diff = float(np.mean([page[(fn, "v")]["slope_qo"] - page[(fn, "r")]["slope_qo"] for fn in cur_a_leaves]))
    obs_b_diff = float(np.mean([page[(fn, "v")]["slope_edy"] - page[(fn, "r")]["slope_edy"] for fn in cur_b_leaves]))

    out = {
        "experiment": "Exp593: Root-Cause Dissection of Manuscript-Wide Verso-Only Top->Bottom Gradient",
        "herbal_b_same_leaf": {"n_leaves": len(herbal_b_leaves), "metrics": herbal_b_res},
        "astro_cosmo_same_leaf": {"n_leaves": len(astro_leaves), "metrics": astro_res},
        "physical_facing_opening_fNv_vs_fN1r": {
            "currier_a": facing_cur_a,
            "currier_b_q20_balneo": facing_cur_b,
        },
        "currier_a_paragraph_count_stratification": cur_a_strat,
        "within_paragraph_slope_paired": within_para_res,
        "line_shuffle_negative_control_200x": {
            "currier_a_qo_obs_diff": round(obs_a_diff, 4),
            "currier_a_qo_shuf_mean": round(float(np.mean(shuf_a_diffs)), 4),
            "currier_a_qo_shuf_std": round(float(np.std(shuf_a_diffs)), 4),
            "currier_a_qo_perm_p": round(float(np.mean([x <= obs_a_diff for x in shuf_a_diffs])), 4),
            "currier_b_edy_obs_diff": round(obs_b_diff, 4),
            "currier_b_edy_shuf_mean": round(float(np.mean(shuf_b_diffs)), 4),
            "currier_b_edy_shuf_std": round(float(np.std(shuf_b_diffs)), 4),
            "currier_b_edy_perm_p": round(float(np.mean([x <= obs_b_diff for x in shuf_b_diffs])), 4),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp593()
