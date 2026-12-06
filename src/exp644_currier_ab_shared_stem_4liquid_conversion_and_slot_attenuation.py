#!/usr/bin/env python3
"""
Exp644: Cross-Dialect (`Currier-A` <-> `Currier-B`) Shared-Stem Tracking of `-al / -ol / -ar / -or` —
Why Does Currier-A Exhibit 4/6 Significant Same-Stem Line-Position Shifts While Currier-B Exhibits
0/6 Yet Strong Right-Neighbor Launching (`-l -> -edy/qo-`)?

Prior-check context (src/check_prior_experiments.py):
  - Directly resolves the striking A-vs-B contrast from Exp640/641/643: Currier-A shows 4/6
    significant same-stem line-position pairs (max |Δpos| = 0.192), whereas Currier-B shows 0/6
    on line position yet massive right-neighbor launching on stemmed nouns (Exp641: -l -> qo-
    OR=1.72, p=4.5e-6; -l -> -edy OR=1.43, p=1.5e-4).
  - Tracks the EXACT same stems `X` (`len >= 2`) shared between Currier-A and Currier-B across:
      1. Suffix migration: on identical stems `X`, does Currier-A `X+ol/or` shift to `X+al/ar`
         and/or `X+edy/ey` in Currier-B?
      2. Line-position attenuation: on identical stems `X` having BOTH `V:a` (`-al/-ar`) and
         `V:o` (`-ol/-or`) in BOTH Currier-A and Currier-B, compare `pos(X+Va) - pos(X+Vo)` in A
         vs B (paired Wilcoxon), AND test whether Currier-A's higher boundary rate (`W_0`/`W_last`)
         or shorter line length explains the A>B positional gap!
      3. Interior-only line-position control (strictly excluding `W_0` and `W_last`!).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp644_currier_ab_shared_stem_4liquid_conversion_and_slot_attenuation.json"
LIQUIDS = ["al", "ol", "ar", "or"]


def _split_all(w: str):
    if w.startswith("qo"):
        return None, "qo"
    for s in ("edy", "ey", "al", "ol", "ar", "or"):
        if w.endswith(s) and len(w) > len(s) + 1:
            return w[:-len(s)], s
    return None, "other"


def run_exp644() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect per (lang, stem, suffix): list of (rel_pos, is_interior, next_qo)
    recs = {"A": defaultdict(lambda: defaultdict(list)), "B": defaultdict(lambda: defaultdict(list))}
    line_lens = {"A": [], "B": []}

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 4:
            continue
        lang = str(ln.language)
        if lang not in ("A", "B"):
            continue
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        line_lens[lang].append(L)
        for j, w in enumerate(ws):
            st, s = _split_all(w)
            if st is None or s == "other":
                continue
            rel = j / max(L - 1, 1)
            is_int = (0 < j < L - 1)
            nxt_qo = (1 if ws[j + 1].startswith("qo") else 0) if j + 1 < L else None
            recs[lang][st][s].append((rel, is_int, nxt_qo))

    # 1. Shared stems appearing >=5x in 4-liquids in BOTH A and B
    def _liq_tot(d):
        return sum(len(d[s]) for s in LIQUIDS)

    shared_stems = sorted(st for st in recs["A"] if _liq_tot(recs["A"][st]) >= 5 and _liq_tot(recs["B"][st]) >= 5)

    # Aggregate suffix migration across shared stems
    mig = {"A": Counter(), "B": Counter()}
    for st in shared_stems:
        for lang in ("A", "B"):
            for s in ("al", "ol", "ar", "or", "edy", "ey"):
                mig[lang][s] += len(recs[lang][st][s])

    def _mig_pcts(cnt: Counter) -> dict:
        tot6 = sum(cnt[s] for s in ("al", "ol", "ar", "or", "edy", "ey"))
        tot4 = sum(cnt[s] for s in LIQUIDS)
        return {
            "n_6suf": tot6, "n_4liq": tot4,
            "pct_of_6suf": {f"-{s}": round(100.0 * cnt[s] / max(tot6, 1), 2) for s in ("al", "ol", "ar", "or", "edy", "ey")},
            "pct_within_4liq": {f"-{s}": round(100.0 * cnt[s] / max(tot4, 1), 2) for s in LIQUIDS},
            "Va_within_4liq_pct": round(100.0 * (cnt["al"] + cnt["ar"]) / max(tot4, 1), 2),
        }

    # Exact Fisher test on Va vs Vo migration on identical shared stems (A vs B)
    a_va = mig["A"]["al"] + mig["A"]["ar"]
    a_vo = mig["A"]["ol"] + mig["A"]["or"]
    b_va = mig["B"]["al"] + mig["B"]["ar"]
    b_vo = mig["B"]["ol"] + mig["B"]["or"]
    or_va_ab, p_va_ab = fisher_exact([[b_va, b_vo], [a_va, a_vo]])

    # 2. Paired same-stem V:a vs V:o line-position shift in BOTH A and B (stems with >=3 Va and >=3 Vo in BOTH A and B)
    dual_va_vo_stems = []
    for st in shared_stems:
        a_a = [r[0] for s in ("al", "ar") for r in recs["A"][st][s]]
        a_o = [r[0] for s in ("ol", "or") for r in recs["A"][st][s]]
        b_a = [r[0] for s in ("al", "ar") for r in recs["B"][st][s]]
        b_o = [r[0] for s in ("ol", "or") for r in recs["B"][st][s]]
        if len(a_a) >= 3 and len(a_o) >= 3 and len(b_a) >= 3 and len(b_o) >= 3:
            da = float(np.mean(a_a) - np.mean(a_o))
            db = float(np.mean(b_a) - np.mean(b_o))
            dual_va_vo_stems.append({"stem": st, "n_A": len(a_a) + len(a_o), "n_B": len(b_a) + len(b_o), "delta_A": round(da, 4), "delta_B": round(db, 4)})

    das = [x["delta_A"] for x in dual_va_vo_stems]
    dbs = [x["delta_B"] for x in dual_va_vo_stems]
    _, p_a_vs_0 = wilcoxon(das) if len(das) >= 6 else (0.0, 1.0)
    _, p_b_vs_0 = wilcoxon(dbs) if len(dbs) >= 6 else (0.0, 1.0)
    _, p_a_gt_b = wilcoxon([a - b for a, b in zip(das, dbs)]) if len(das) >= 6 else (0.0, 1.0)
    r_ab_delta, p_ab_delta = spearmanr(das, dbs) if len(das) >= 6 else (0.0, 1.0)

    # 3. Boundary-stripped (STRICTLY INTERIOR tokens: 0 < j < L - 1) V:a vs V:o line position in A vs B
    int_ctrl = {}
    for lang in ("A", "B"):
        va_all = [r[0] for st in recs[lang] for s in ("al", "ar") for r in recs[lang][st][s]]
        vo_all = [r[0] for st in recs[lang] for s in ("ol", "or") for r in recs[lang][st][s]]
        va_int = [r[0] for st in recs[lang] for s in ("al", "ar") for r in recs[lang][st][s] if r[1]]
        vo_int = [r[0] for st in recs[lang] for s in ("ol", "or") for r in recs[lang][st][s] if r[1]]
        _, p_all = mannwhitneyu(va_all, vo_all)
        _, p_int = mannwhitneyu(va_int, vo_int)
        int_ctrl[lang] = {
            "mean_line_len": round(float(np.mean(line_lens[lang])), 2),
            "all_tokens_Va_minus_Vo": round(float(np.mean(va_all) - np.mean(vo_all)), 4),
            "all_tokens_p": float(f"{p_all:.3e}"),
            "strictly_interior_Va_minus_Vo": round(float(np.mean(va_int) - np.mean(vo_int)), 4),
            "strictly_interior_p": float(f"{p_int:.3e}"),
            "interior_retention_pct": round(100.0 * (float(np.mean(va_int) - np.mean(vo_int))) / max(float(np.mean(va_all) - np.mean(vo_all)), 1e-6), 1),
        }

    # 4. Shared-stem next P:qo launching (-l vs -r) in A vs B
    qo_ctrl = {}
    for lang in ("A", "B"):
        l_qo = [r[2] for st in shared_stems for s in ("al", "ol") for r in recs[lang][st][s] if r[2] is not None]
        r_qo = [r[2] for st in shared_stems for s in ("ar", "or") for r in recs[lang][st][s] if r[2] is not None]
        a1, b1 = sum(l_qo), len(l_qo) - sum(l_qo)
        c1, d1 = sum(r_qo), len(r_qo) - sum(r_qo)
        orv, pv = fisher_exact([[a1, b1], [c1, d1]])
        qo_ctrl[lang] = {
            "L_next_qo_pct": round(100.0 * a1 / max(len(l_qo), 1), 2),
            "R_next_qo_pct": round(100.0 * c1 / max(len(r_qo), 1), 2),
            "fisher_or": round(float(orv), 3),
            "fisher_p": float(f"{pv:.3e}"),
        }

    out = {
        "experiment": "Exp644: Cross-Dialect (`Currier-A` <-> `Currier-B`) Shared-Stem Tracking of `-al / -ol / -ar / -or`",
        "n_shared_liquid_stems_ge5_each": len(shared_stems),
        "suffix_migration_on_identical_stems": {
            "Currier_A": _mig_pcts(mig["A"]),
            "Currier_B": _mig_pcts(mig["B"]),
            "B_vs_A_Va_over_Vo_fisher_or": round(float(or_va_ab), 3),
            "B_vs_A_Va_over_Vo_fisher_p": float(f"{p_va_ab:.3e}"),
        },
        "dual_dialect_same_stem_Va_vs_Vo_position": {
            "n_dual_stems": len(dual_va_vo_stems),
            "mean_delta_A": round(float(np.mean(das)), 4) if das else 0.0,
            "A_vs_0_wilcoxon_p": float(f"{p_a_vs_0:.3e}"),
            "mean_delta_B": round(float(np.mean(dbs)), 4) if dbs else 0.0,
            "B_vs_0_wilcoxon_p": float(f"{p_b_vs_0:.3e}"),
            "A_minus_B_wilcoxon_p": float(f"{p_a_gt_b:.3e}"),
            "A_vs_B_stem_delta_spearman_r": round(float(r_ab_delta), 4),
            "A_vs_B_stem_delta_spearman_p": float(f"{p_ab_delta:.3e}"),
            "stems": dual_va_vo_stems,
        },
        "boundary_vs_interior_position_control": int_ctrl,
        "shared_stem_L_vs_R_next_qo_launching": qo_ctrl,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp644()
