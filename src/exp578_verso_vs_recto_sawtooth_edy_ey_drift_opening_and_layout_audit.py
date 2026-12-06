#!/usr/bin/env python3
"""
Exp578: Why Is the Top-to-Bottom `-edy -> -ey` Sawtooth Drift 7x Stronger on Verso Pages?
(Facing-Opening Continuity, Section x Recto/Verso, Paragraph Count & Line-0 Audit).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (mechanistic cause of Exp575's Verso-concentrated Top->Bottom -edy -> -ey drift).
  - Exp575 found Verso r=-0.3638 (p=1.00e-6) vs Recto r=-0.0549 (p=0.440 NULL), with an upward
    sawtooth reset at Recto-Bot -> Verso-Top (+0.136, p=0.015).

Tests:
  1. Section x Recto/Verso 2x2 Breakdown: Q20 Recto vs Verso, Balneo Recto vs Verso.
  2. Facing-Opening Continuity (`fNv` Bottom -> facing `f(N+1)r` Top) vs Page-Turn (`fNr` Bottom -> `fNv` Top).
  3. Top vs Bottom Mean `-edy` on Recto vs Verso (do Verso pages start higher, end lower, or both?)
     + Paragraph-count & line-length controls.
  4. Line-0 Header Top->Bottom `-edy` drift on Recto vs Verso.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp578_verso_vs_recto_sawtooth_edy_ey_drift_opening_and_layout_audit.json"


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


def run_exp578() -> dict:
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
                "fnum": _fnum(cur_fol),
                "side": "r" if cur_fol.endswith("r") else ("v" if cur_fol.endswith("v") else "o"),
            }
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 2 and cur_ok:
        paras_by_fol[cur_fol].append(cur)

    recs = []
    fol_ends = {}  # (fnum, side) -> (top_r, bot_r, n_paras, mean_line_len, sec)
    for fol, plist in sorted(paras_by_fol.items()):
        meta = fol_meta[fol]
        valid_p = []
        for pidx, pl in enumerate(plist):
            l0_r, l0_n = _edy_ratio(pl[0])
            bd_words = [w for ln_ in pl[1:] for w in ln_]
            bd_r, bd_n = _edy_ratio(bd_words)
            if bd_n >= 3 and bd_r is not None:
                valid_p.append({
                    "fol": fol, **meta,
                    "vpos": pidx / max(len(plist) - 1, 1),
                    "bd_r": bd_r, "l0_r": l0_r if l0_n >= 2 else None,
                    "n_paras_on_fol": len(plist),
                    "mean_ll": float(np.mean([len(ln_) for ln_ in pl[1:]])),
                })
        if len(valid_p) < 2:
            continue
        fmean = float(np.mean([p["bd_r"] for p in valid_p]))
        for p in valid_p:
            p["bd_centered"] = p["bd_r"] - fmean
            recs.append(p)
        if meta["side"] in ("r", "v"):
            fol_ends[(meta["fnum"], meta["side"])] = (
                valid_p[0]["bd_r"], valid_p[-1]["bd_r"], len(valid_p),
                float(np.mean([p["mean_ll"] for p in valid_p])), meta["sec"],
            )

    def _corr(sub: list[dict], ykey: str = "bd_centered") -> dict:
        s2 = [x for x in sub if x.get(ykey) is not None]
        if len(s2) < 10:
            return {"n": len(s2)}
        r, p = spearmanr([x["vpos"] for x in s2], [x[ykey] for x in s2])
        return {"n": len(s2), "r": round(float(r), 4), "p": float(f"{p:.3e}")}

    sec_side = {}
    for sec in ("Q20", "Balneo"):
        for sd, nm in (("r", "Recto"), ("v", "Verso")):
            sec_side[f"{sec}_{nm}"] = _corr([x for x in recs if x["sec"] == sec and x["side"] == sd])

    # Facing-opening check: fNv bottom -> f(N+1)r top (same section!)
    open_pairs = []
    for (fn, sd), (vtop, vbot, _, _, sec) in fol_ends.items():
        if sd == "v" and (fn + 1, "r") in fol_ends and fol_ends[(fn + 1, "r")][4] == sec:
            rtop = fol_ends[(fn + 1, "r")][0]
            open_pairs.append((vbot, rtop))
    open_diffs = [rt - vb for vb, rt in open_pairs]
    p_open = float(wilcoxon([d for d in open_diffs if abs(d) > 1e-9]).pvalue) if len(open_diffs) >= 5 else 1.0

    # Compare Recto vs Verso top/bottom levels & layout stats
    r_tops = [v[0] for (_, sd), v in fol_ends.items() if sd == "r"]
    r_bots = [v[1] for (_, sd), v in fol_ends.items() if sd == "r"]
    v_tops = [v[0] for (_, sd), v in fol_ends.items() if sd == "v"]
    v_bots = [v[1] for (_, sd), v in fol_ends.items() if sd == "v"]
    _, p_vtop_vs_rtop = mannwhitneyu(v_tops, r_tops)
    _, p_vbot_vs_rbot = mannwhitneyu(v_bots, r_bots)
    r_np = [v[2] for (_, sd), v in fol_ends.items() if sd == "r"]
    v_np = [v[2] for (_, sd), v in fol_ends.items() if sd == "v"]
    _, p_np = mannwhitneyu(v_np, r_np)

    # Line-0 header Top->Bottom drift on Recto vs Verso
    l0_recto = _corr([x for x in recs if x["side"] == "r"], "l0_r")
    l0_verso = _corr([x for x in recs if x["side"] == "v"], "l0_r")

    out = {
        "experiment": "Exp578: Why Verso Pages Drive the Top-to-Bottom -edy -> -ey Sawtooth Drift",
        "section_x_side_2x2": sec_side,
        "facing_opening_verso_bot_to_next_recto_top": {
            "n_openings": len(open_pairs),
            "mean_verso_bot": round(float(np.mean([x[0] for x in open_pairs])), 4),
            "mean_next_recto_top": round(float(np.mean([x[1] for x in open_pairs])), 4),
            "mean_jump": round(float(np.mean(open_diffs)), 4),
            "n_upward": sum(1 for d in open_diffs if d > 0),
            "wilcoxon_p": float(f"{p_open:.3e}"),
        },
        "recto_vs_verso_endpoint_levels": {
            "recto_top_mean": round(float(np.mean(r_tops)), 4),
            "recto_bot_mean": round(float(np.mean(r_bots)), 4),
            "verso_top_mean": round(float(np.mean(v_tops)), 4),
            "verso_bot_mean": round(float(np.mean(v_bots)), 4),
            "verso_top_vs_recto_top_mwu_p": float(f"{p_vtop_vs_rtop:.3e}"),
            "verso_bot_vs_recto_bot_mwu_p": float(f"{p_vbot_vs_rbot:.3e}"),
            "mean_n_paras_recto_vs_verso": [round(float(np.mean(r_np)), 2), round(float(np.mean(v_np)), 2)],
            "n_paras_mwu_p": float(f"{p_np:.3e}"),
        },
        "line0_header_top_to_bottom_drift": {"Recto": l0_recto, "Verso": l0_verso},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Exp578 Section x Side 2x2:")
    for k, v in sec_side.items():
        print(f"  {k:14s}: {v}")
    fo = out["facing_opening_verso_bot_to_next_recto_top"]
    el = out["recto_vs_verso_endpoint_levels"]
    print(f"  Facing Opening Verso-Bot -> Next-Recto-Top (n={fo['n_openings']}): {fo['mean_verso_bot']} -> {fo['mean_next_recto_top']} (jump {fo['mean_jump']:+.4f}, p={fo['wilcoxon_p']})")
    print(f"  Endpoints: Recto {el['recto_top_mean']}->{el['recto_bot_mean']} | Verso {el['verso_top_mean']}->{el['verso_bot_mean']} (vTop vs rTop p={el['verso_top_vs_recto_top_mwu_p']}, vBot vs rBot p={el['verso_bot_vs_recto_bot_mwu_p']})")
    print(f"  Line-0 Drift: Recto={l0_recto} | Verso={l0_verso}")
    return out


if __name__ == "__main__":
    run_exp578()
