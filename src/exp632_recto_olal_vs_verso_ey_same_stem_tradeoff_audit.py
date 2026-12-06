#!/usr/bin/env python3
"""
Exp632: Same-Stem Suffix Tradeoff Audit (`X+ol/al` on Recto Bottom vs `X+ey` on Verso Bottom)
in Currier-B — Do the EXACT Same Stems Switch Suffixes Between Recto and Verso, or Do Distinct
Lexical Stem Families Drive Each Side?

Prior-check context (src/check_prior_experiments.py):
  - Directly resolves Exp629's 100%-closed zero-sum budget: BOTH Recto and Verso drop
    `P:qo + S:edy` (-8.17 / -10.82 pp) and raise `S:in` (+3.17 / +2.65 pp), while the secondary
    receiver cleanly bifurcates into `S:ol/al` on Recto (+3.91 pp, p=0.022) vs `S:ey` on Verso
    (+6.67 pp, p=3.58e-11, Recto flat p=0.856).
  - Tests whether:
      1. The SAME stems `X` (appearing with both `-ol/al` and `-ey`) shift toward `X+ol/al` on
         Recto bottom (`Q5`) and toward `X+ey` on Verso bottom (`Q5`) (same-stem suffix switch), OR
      2. DISTINCT stem families (e.g., `ch/sh`-stems for `-ey` vs `ok/ot/d/s`-stems for `-ol/al`)
         drive the two sides!
  - Includes exact Fisher tests, within-shared-stem paired Wilcoxon & correlation, and blind
    Odd->Even folio replication.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp632_recto_olal_vs_verso_ey_same_stem_tradeoff_audit.json"


def _strip_suffix(w: str) -> tuple[str, str]:
    """Return (stem, suffix_class) for non-qo tokens."""
    if w.startswith("qo"):
        return (w, "P:qo")
    for suf, cls in (
        ("edy", "S:edy"),
        ("ey", "S:ey"),
        ("aiin", "S:in"),
        ("ain", "S:in"),
        ("in", "S:in"),
        ("ol", "S:ol/al"),
        ("al", "S:ol/al"),
        ("or", "S:or/ar"),
        ("ar", "S:or/ar"),
        ("y", "S:y_other"),
    ):
        if w.endswith(suf) and len(w) > len(suf):
            return (w[:-len(suf)], cls)
    return (w, "OTHER")


def run_exp632() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_lines = defaultdict(list)
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2 or str(ln.language) != "B":
            continue
        fol_lines[ln.folio].append([t.word for t in ln.tokens])

    # Collect tokens by (side, zone, parity)
    # zone: Q1 (rel < 0.2), Q5 (rel >= 0.8), MID (0.2 <= rel < 0.8)
    toks_q1 = {"r": [], "v": []}
    toks_q5 = {"r": [], "v": []}
    toks_q1_par = {("r", 1): [], ("r", 0): [], ("v", 1): [], ("v", 0): []}
    toks_q5_par = {("r", 1): [], ("r", 0): [], ("v", 1): [], ("v", 0): []}
    all_toks = []

    for fol, lns in sorted(fol_lines.items()):
        if fol[-1:] not in ("r", "v") or len(lns) < 6:
            continue
        sd = fol[-1]
        par = _fnum(fol) % 2
        body = lns[1:]
        nb = len(body)
        for idx, ws in enumerate(body):
            rel = idx / max(nb - 1, 1)
            parsed = [_strip_suffix(w) for w in ws]
            all_toks.extend(parsed)
            if rel < 0.2:
                toks_q1[sd].extend(parsed)
                toks_q1_par[(sd, par)].extend(parsed)
            elif rel >= 0.8:
                toks_q5[sd].extend(parsed)
                toks_q5_par[(sd, par)].extend(parsed)

    # Identify stem inventories for S:ol/al and S:ey globally in Currier-B body
    stems_olal = Counter(st for st, c in all_toks if c == "S:ol/al")
    stems_ey = Counter(st for st, c in all_toks if c == "S:ey")
    stems_edy = Counter(st for st, c in all_toks if c == "S:edy")

    # Shared stems: appear >= 5 times in S:ol/al AND >= 5 times in S:ey
    shared_stems = sorted(st for st in stems_olal if stems_olal[st] >= 5 and stems_ey.get(st, 0) >= 5)
    shared_set = set(shared_stems)
    olal_only_set = {st for st in stems_olal if st not in shared_set}
    ey_only_set = {st for st in stems_ey if st not in shared_set}

    def _share_breakdown(sd: str, t1: list, t5: list) -> dict:
        n1, n5 = len(t1), len(t5)
        res = {}
        for label, pred in (
            ("all_olal", lambda st, c: c == "S:ol/al"),
            ("shared_stem_olal", lambda st, c: c == "S:ol/al" and st in shared_set),
            ("exclusive_stem_olal", lambda st, c: c == "S:ol/al" and st not in shared_set),
            ("all_ey", lambda st, c: c == "S:ey"),
            ("shared_stem_ey", lambda st, c: c == "S:ey" and st in shared_set),
            ("exclusive_stem_ey", lambda st, c: c == "S:ey" and st not in shared_set),
            ("shared_stem_edy", lambda st, c: c == "S:edy" and st in shared_set),
            ("exclusive_stem_edy", lambda st, c: c == "S:edy" and st not in shared_set),
        ):
            c1 = sum(1 for st, c in t1 if pred(st, c))
            c5 = sum(1 for st, c in t5 if pred(st, c))
            p1 = 100.0 * c1 / max(n1, 1)
            p5 = 100.0 * c5 / max(n5, 1)
            orv, pv = fisher_exact([[c5, n5 - c5], [c1, n1 - c1]])
            res[label] = {
                "Q1_n": c1, "Q1_pct": round(p1, 2),
                "Q5_n": c5, "Q5_pct": round(p5, 2),
                "Q5_minus_Q1_pp": round(p5 - p1, 2),
                "fisher_or": round(float(orv), 3),
                "fisher_p": float(f"{pv:.3e}"),
            }
        return {"n_Q1": n1, "n_Q5": n5, "breakdown": res}

    recto_bd = _share_breakdown("r", toks_q1["r"], toks_q5["r"])
    verso_bd = _share_breakdown("v", toks_q1["v"], toks_q5["v"])

    # Within-shared-stem exact ratio: ey / (ey + ol/al) at Q1 vs Q5 on Recto vs Verso
    def _within_shared_ratio(t1: list, t5: list) -> dict:
        ey1 = sum(1 for st, c in t1 if c == "S:ey" and st in shared_set)
        ol1 = sum(1 for st, c in t1 if c == "S:ol/al" and st in shared_set)
        ey5 = sum(1 for st, c in t5 if c == "S:ey" and st in shared_set)
        ol5 = sum(1 for st, c in t5 if c == "S:ol/al" and st in shared_set)
        orv, pv = fisher_exact([[ey5, ol5], [ey1, ol1]])
        return {
            "Q1_ey": ey1, "Q1_olal": ol1, "Q1_ey_share_pct": round(100.0 * ey1 / max(ey1 + ol1, 1), 2),
            "Q5_ey": ey5, "Q5_olal": ol5, "Q5_ey_share_pct": round(100.0 * ey5 / max(ey5 + ol5, 1), 2),
            "delta_ey_share_pp": round(100.0 * ey5 / max(ey5 + ol5, 1) - 100.0 * ey1 / max(ey1 + ol1, 1), 2),
            "fisher_or": round(float(orv), 3),
            "fisher_p": float(f"{pv:.3e}"),
        }

    # Direct Q5 comparison between Verso and Recto within shared stems
    r_ey5 = sum(1 for st, c in toks_q5["r"] if c == "S:ey" and st in shared_set)
    r_ol5 = sum(1 for st, c in toks_q5["r"] if c == "S:ol/al" and st in shared_set)
    v_ey5 = sum(1 for st, c in toks_q5["v"] if c == "S:ey" and st in shared_set)
    v_ol5 = sum(1 for st, c in toks_q5["v"] if c == "S:ol/al" and st in shared_set)
    rv_q5_or, rv_q5_p = fisher_exact([[v_ey5, v_ol5], [r_ey5, r_ol5]])

    # Per-stem Q5-Q1 shifts for all shared stems + top exclusive stems
    def _stem_deltas(t1: list, t5: list, cls: str, stems: list[str]) -> dict[str, float]:
        n1, n5 = max(len(t1), 1), max(len(t5), 1)
        c1 = Counter(st for st, c in t1 if c == cls)
        c5 = Counter(st for st, c in t5 if c == cls)
        return {st: 100.0 * c5[st] / n5 - 100.0 * c1[st] / n1 for st in stems}

    sh_r_olal = _stem_deltas(toks_q1["r"], toks_q5["r"], "S:ol/al", shared_stems)
    sh_v_ey = _stem_deltas(toks_q1["v"], toks_q5["v"], "S:ey", shared_stems)
    sh_r_ey = _stem_deltas(toks_q1["r"], toks_q5["r"], "S:ey", shared_stems)
    sh_v_olal = _stem_deltas(toks_q1["v"], toks_q5["v"], "S:ol/al", shared_stems)

    # Correlation across shared stems: do the exact same stems gain +ol/al on Recto AND +ey on Verso?
    vec_r_olal = [sh_r_olal[st] for st in shared_stems]
    vec_v_ey = [sh_v_ey[st] for st in shared_stems]
    corr_r, corr_p = spearmanr(vec_r_olal, vec_v_ey)

    # Paired Wilcoxon across shared stems: (Verso ey delta - Recto ey delta) vs (Recto olal delta - Verso olal delta)
    ey_diff = [sh_v_ey[st] - sh_r_ey[st] for st in shared_stems]
    olal_diff = [sh_r_olal[st] - sh_v_olal[st] for st in shared_stems]
    _, p_wil_ey = wilcoxon(ey_diff) if any(x != 0 for x in ey_diff) else (0.0, 1.0)
    _, p_wil_ol = wilcoxon(olal_diff) if any(x != 0 for x in olal_diff) else (0.0, 1.0)

    # Top individual stems driving Recto S:ol/al surge vs Verso S:ey surge (across ALL stems)
    all_olal_stems = sorted(stems_olal.keys())
    all_ey_stems = sorted(stems_ey.keys())
    d_r_olal_all = _stem_deltas(toks_q1["r"], toks_q5["r"], "S:ol/al", all_olal_stems)
    d_v_ey_all = _stem_deltas(toks_q1["v"], toks_q5["v"], "S:ey", all_ey_stems)

    top_recto_olal = [
        {
            "stem": st,
            "is_shared": st in shared_set,
            "recto_olal_delta_pp": round(d_r_olal_all[st], 3),
            "verso_ey_delta_pp": round(d_v_ey_all.get(st, 0.0), 3),
            "global_olal_n": stems_olal[st],
            "global_ey_n": stems_ey.get(st, 0),
        }
        for st in sorted(all_olal_stems, key=lambda s: d_r_olal_all[s], reverse=True)[:12]
    ]
    top_verso_ey = [
        {
            "stem": st,
            "is_shared": st in shared_set,
            "verso_ey_delta_pp": round(d_v_ey_all[st], 3),
            "recto_olal_delta_pp": round(d_r_olal_all.get(st, 0.0), 3),
            "global_ey_n": stems_ey[st],
            "global_olal_n": stems_olal.get(st, 0),
        }
        for st in sorted(all_ey_stems, key=lambda s: d_v_ey_all[s], reverse=True)[:12]
    ]

    # Top shared stems table
    shared_table = [
        {
            "stem": st,
            "global_olal": stems_olal[st],
            "global_ey": stems_ey[st],
            "global_edy": stems_edy.get(st, 0),
            "recto_olal_delta_pp": round(sh_r_olal[st], 3),
            "verso_olal_delta_pp": round(sh_v_olal[st], 3),
            "recto_ey_delta_pp": round(sh_r_ey[st], 3),
            "verso_ey_delta_pp": round(sh_v_ey[st], 3),
        }
        for st in sorted(shared_stems, key=lambda s: stems_olal[s] + stems_ey[s], reverse=True)[:15]
    ]

    # Blind Odd vs Even folio replication of within-shared-stem ratio
    odd_even = {
        "recto_odd": _within_shared_ratio(toks_q1_par[("r", 1)], toks_q5_par[("r", 1)]),
        "recto_even": _within_shared_ratio(toks_q1_par[("r", 0)], toks_q5_par[("r", 0)]),
        "verso_odd": _within_shared_ratio(toks_q1_par[("v", 1)], toks_q5_par[("v", 1)]),
        "verso_even": _within_shared_ratio(toks_q1_par[("v", 0)], toks_q5_par[("v", 0)]),
    }

    # Check ch/sh-initial vs non-ch/sh-initial stems in S:ey vs S:ol/al
    chsh_ey_pct = round(100.0 * sum(n for st, n in stems_ey.items() if st.startswith(("ch", "sh"))) / max(sum(stems_ey.values()), 1), 2)
    chsh_olal_pct = round(100.0 * sum(n for st, n in stems_olal.items() if st.startswith(("ch", "sh"))) / max(sum(stems_olal.values()), 1), 2)

    out = {
        "experiment": "Exp632: Same-Stem Suffix Tradeoff Audit (`X+ol/al` on Recto Bottom vs `X+ey` on Verso Bottom) in Currier-B",
        "stem_inventory": {
            "n_olal_stems": len(stems_olal),
            "n_ey_stems": len(stems_ey),
            "n_shared_stems_ge5_each": len(shared_stems),
            "shared_stems_share_of_all_olal_tokens_pct": round(100.0 * sum(stems_olal[s] for s in shared_stems) / max(sum(stems_olal.values()), 1), 2),
            "shared_stems_share_of_all_ey_tokens_pct": round(100.0 * sum(stems_ey[s] for s in shared_stems) / max(sum(stems_ey.values()), 1), 2),
            "ch_sh_prefix_share_in_S_ey_pct": chsh_ey_pct,
            "ch_sh_prefix_share_in_S_olal_pct": chsh_olal_pct,
        },
        "recto_Q1_to_Q5": recto_bd,
        "verso_Q1_to_Q5": verso_bd,
        "within_shared_stems_ey_vs_olal_ratio": {
            "recto_Q1_to_Q5": _within_shared_ratio(toks_q1["r"], toks_q5["r"]),
            "verso_Q1_to_Q5": _within_shared_ratio(toks_q1["v"], toks_q5["v"]),
            "verso_Q5_vs_recto_Q5_fisher_or": round(float(rv_q5_or), 3),
            "verso_Q5_vs_recto_Q5_fisher_p": float(f"{rv_q5_p:.3e}"),
            "odd_even_replication": odd_even,
        },
        "shared_stem_vector_tests": {
            "n_shared_stems": len(shared_stems),
            "spearman_r_recto_olal_vs_verso_ey": round(float(corr_r), 4),
            "spearman_p_recto_olal_vs_verso_ey": float(f"{corr_p:.3e}"),
            "wilcoxon_p_verso_minus_recto_ey": float(f"{p_wil_ey:.3e}"),
            "wilcoxon_p_recto_minus_verso_olal": float(f"{p_wil_ol:.3e}"),
        },
        "top_shared_stems": shared_table,
        "top_recto_olal_drivers": top_recto_olal,
        "top_verso_ey_drivers": top_verso_ey,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp632()
