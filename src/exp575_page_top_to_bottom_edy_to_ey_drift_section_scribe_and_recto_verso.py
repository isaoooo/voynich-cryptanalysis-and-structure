#!/usr/bin/env python3
"""
Exp575: Dissecting Exp572's Within-Folio Top-to-Bottom `-edy -> -ey` Vertical Drift
by Section, Davis Scribe, Recto/Verso Sawtooth Reset, and Line-Level Granularity.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (explaining why -edy drops and -ey rises from top to bottom of a folio).
  - Exp572 discovered within-folio Top->Bottom drift r=-0.1755 (p=3.44e-4), boosting blind
    Odd->Even OOS R^2 from 0.2085 to 0.2705.
  - Exp52/465 ruled out scribal fatigue on glyph uncertainty and vertical left-margin loops.

Tests:
  1. Section & Scribe Breakdown: Q20 (Scribe 3), Balneo (Scribe 2), Herbal-B, Other Prose, Odd vs Even.
  2. Recto vs Verso & Sawtooth Reset Test:
     Does the drift occur on BOTH recto and verso independently? And at the recto->verso page turn
     (recto bottom paragraph -> verso top paragraph of the same leaf), does `-edy` RESET upward
     (sawtooth per-page layout) or continue downward (continuous writing session)?
  3. Within-Paragraph Line-Level Check: Does `-edy/(edy+ey)` also drift Top->Bottom across lines
     INSIDE a single paragraph, or ONLY across paragraphs on a page?
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp575_page_top_to_bottom_edy_to_ey_drift_section_scribe_and_recto_verso.json"


def _edy_ratio(words: list[str]) -> tuple[float | None, int]:
    ne = sum(1 for w in words if w.endswith("edy") and len(w) > 4)
    ny = sum(1 for w in words if w.endswith("ey") and not w.endswith("edy") and len(w) > 3)
    tot = ne + ny
    return (ne / tot if tot >= 1 else None), tot


def _sec_grp(sec: str, lang: str) -> str:
    if sec == "S":
        return "Q20"
    if sec == "B":
        return "Balneo"
    if sec == "H" and str(lang) == "B":
        return "HerbalB"
    return "Other"


def run_exp575() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    paras_by_fol = defaultdict(list)
    fol_meta = {}
    cur, cur_fol, cur_ok = [], None, False
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 2 and cur_ok:
                paras_by_fol[cur_fol].append(cur)
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
            fol_meta[cur_fol] = {
                "sec": _sec_grp(ln.section, str(ln.language)),
                "hand": str(getattr(ln, "hand", "?")),
                "odd": _fnum(cur_fol) % 2 == 1,
                "side": "r" if cur_fol.endswith("r") else ("v" if cur_fol.endswith("v") else "o"),
                "leaf": cur_fol[:-1] if cur_fol[-1:] in ("r", "v") else cur_fol,
            }
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 2 and cur_ok:
        paras_by_fol[cur_fol].append(cur)

    recs = []
    leaf_ends = defaultdict(dict)  # leaf -> {"r_top", "r_bot", "v_top", "v_bot"}
    within_para_vpos, within_para_r = [], []

    for fol, plist in sorted(paras_by_fol.items()):
        meta = fol_meta[fol]
        valid_p = []
        for pidx, pl in enumerate(plist):
            bd_words = [w for ln_ in pl[1:] for w in ln_]
            bd_r, bd_n = _edy_ratio(bd_words)
            if bd_n >= 3 and bd_r is not None:
                valid_p.append({
                    "fol": fol, **meta,
                    "vpos": pidx / max(len(plist) - 1, 1),
                    "bd_r": bd_r, "pl": pl,
                })
        if len(valid_p) < 2:
            continue
        fmean = float(np.mean([p["bd_r"] for p in valid_p]))
        for p in valid_p:
            p["bd_centered"] = p["bd_r"] - fmean
            recs.append(p)
            # Also check within-paragraph line-level Top->Bottom drift (body lines 1..N)
            bd_lines = p["pl"][1:]
            if len(bd_lines) >= 3:
                lr = []
                for li, lw in enumerate(bd_lines):
                    rv, rn = _edy_ratio(lw)
                    if rn >= 2 and rv is not None:
                        lr.append((li / max(len(bd_lines) - 1, 1), rv))
                if len(lr) >= 3:
                    pm = float(np.mean([x[1] for x in lr]))
                    for lp_, rv_ in lr:
                        within_para_vpos.append(lp_)
                        within_para_r.append(rv_ - pm)

        if meta["side"] in ("r", "v"):
            leaf_ends[meta["leaf"]][f"{meta['side']}_top"] = valid_p[0]["bd_r"]
            leaf_ends[meta["leaf"]][f"{meta['side']}_bot"] = valid_p[-1]["bd_r"]

    def _corr(sub: list[dict]) -> dict:
        if len(sub) < 10:
            return {"n": len(sub)}
        r, p = spearmanr([x["vpos"] for x in sub], [x["bd_centered"] for x in sub])
        return {"n": len(sub), "r": round(float(r), 4), "p": float(f"{p:.3e}")}

    by_sec = {s: _corr([x for x in recs if x["sec"] == s]) for s in ["Q20", "Balneo", "HerbalB", "Other"]}
    by_odd = {"Odd": _corr([x for x in recs if x["odd"]]), "Even": _corr([x for x in recs if not x["odd"]])}
    by_side = {"Recto": _corr([x for x in recs if x["side"] == "r"]), "Verso": _corr([x for x in recs if x["side"] == "v"])}

    # Sawtooth reset check: paired recto_bot vs verso_top on the same physical leaf
    rv_pairs = [(d["r_bot"], d["v_top"]) for d in leaf_ends.values() if "r_bot" in d and "v_top" in d]
    diffs_rv = [vt - rb for rb, vt in rv_pairs]
    p_rv = float(wilcoxon([d for d in diffs_rv if abs(d) > 1e-9]).pvalue) if len(diffs_rv) >= 5 else 1.0

    # Within-paragraph line-level drift
    r_wp, p_wp = spearmanr(within_para_vpos, within_para_r)

    out = {
        "experiment": "Exp575: Dissecting Within-Folio Top-to-Bottom -edy -> -ey Drift by Section, Recto/Verso & Sawtooth Reset",
        "overall_all": _corr(recs),
        "by_section": by_sec,
        "by_odd_even": by_odd,
        "by_recto_verso": by_side,
        "sawtooth_recto_bottom_to_verso_top": {
            "n_leaves": len(rv_pairs),
            "mean_recto_bot": round(float(np.mean([x[0] for x in rv_pairs])), 4),
            "mean_verso_top": round(float(np.mean([x[1] for x in rv_pairs])), 4),
            "mean_jump_vtop_minus_rbot": round(float(np.mean(diffs_rv)), 4),
            "n_upward_reset": sum(1 for d in diffs_rv if d > 0),
            "wilcoxon_p": float(f"{p_rv:.3e}"),
        },
        "within_paragraph_line_level_drift": {
            "n_lines": len(within_para_vpos),
            "r": round(float(r_wp), 4),
            "p": float(f"{p_wp:.3e}"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp575 Overall: {out['overall_all']} | Odd={by_odd['Odd']} | Even={by_odd['Even']}")
    for s in ["Q20", "Balneo", "HerbalB", "Other"]:
        print(f"  {s:8s}: {by_sec[s]}")
    print(f"  Recto={by_side['Recto']} | Verso={by_side['Verso']}")
    st = out["sawtooth_recto_bottom_to_verso_top"]
    print(f"  Sawtooth Recto-Bot -> Verso-Top (n={st['n_leaves']}): {st['mean_recto_bot']} -> {st['mean_verso_top']} (jump {st['mean_jump_vtop_minus_rbot']:+.4f}, {st['n_upward_reset']}/{st['n_leaves']} up, p={st['wilcoxon_p']})")
    print(f"  Within-Paragraph Line-Level (n={len(within_para_vpos)}): r={r_wp:+.4f} (p={p_wp:.3e})")
    return out


if __name__ == "__main__":
    run_exp575()
