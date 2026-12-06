#!/usr/bin/env python3
"""
Exp590: 590-EXPERIMENT MILESTONE — Currier-A Left-Context Trigger Dissection of
`[or/ar/ol/al/s + aiin]` vs Single-Word `daiin` (Cross-Dialect Test of Exp587).

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp587 (Currier-B/Other: blind Odd->Even left-trigger log-OR r=+0.9286,
    p=8.63e-4; LINE_START OR=0.17, bare/other OR=3.08, qo- OR=0.41, -edy OR=0.25) to
    Currier-A (Herbal-A & Pharma prose) to test whether the exact same left-trigger grammar
    holds across the Currier A/B boundary or diverges by dialect.
  - Controls: blind Odd->Even replication within Currier-A, particle-by-particle consistency
    (`or`, `s`, `ar`, `ol/al`), and direct 8-category Spearman correlation against Currier-B.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp590_currier_a_left_context_trigger_daiin_vs_pair_aiin.json"
PARTICLES = {"or", "ar", "ol", "al", "s"}
SUF_CATS = ["LINE_START", "edy", "ey", "in", "or", "ol", "y", "other"]


def _suf_cat(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s if s in ("edy", "ey", "in", "or", "ol", "y") else "other"
    return "other"


def _collect_subset(lines_obj, is_currier_a: bool):
    c_pair, c_daiin = Counter(), Counter()
    c_pair_o, c_daiin_o = Counter(), Counter()
    c_pair_e, c_daiin_e = Counter(), Counter()
    p_qo_pair, p_qo_daiin = [0, 0], [0, 0]
    p_ch_pair, p_ch_daiin = [0, 0], [0, 0]
    by_particle = {p: Counter() for p in ("or", "s", "ar", "ol_al")}

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        lang_a = (str(ln.language) == "A")
        if is_currier_a and not lang_a:
            continue
        if (not is_currier_a) and (ln.section == "H" and lang_a):
            continue
        odd = _fnum(ln.folio) % 2 == 1
        words = [t.word for t in ln.tokens]
        for i, w in enumerate(words):
            if w == "daiin":
                cat = "LINE_START" if i == 0 else _suf_cat(words[i - 1])
                c_daiin[cat] += 1
                (c_daiin_o if odd else c_daiin_e)[cat] += 1
                if i > 0:
                    p_qo_daiin[0 if words[i - 1].startswith("qo") else 1] += 1
                    p_ch_daiin[0 if words[i - 1].startswith(("ch", "sh")) else 1] += 1
            elif w == "aiin" and i > 0 and words[i - 1] in PARTICLES:
                pt = words[i - 1]
                cat = "LINE_START" if i == 1 else _suf_cat(words[i - 2])
                c_pair[cat] += 1
                (c_pair_o if odd else c_pair_e)[cat] += 1
                pk = "ol_al" if pt in ("ol", "al") else pt
                by_particle[pk][cat] += 1
                if i >= 2:
                    p_qo_pair[0 if words[i - 2].startswith("qo") else 1] += 1
                    p_ch_pair[0 if words[i - 2].startswith(("ch", "sh")) else 1] += 1

    return c_pair, c_daiin, c_pair_o, c_daiin_o, c_pair_e, c_daiin_e, p_qo_pair, p_qo_daiin, p_ch_pair, p_ch_daiin, by_particle


def _log_or_vec(cp: Counter, cd: Counter) -> list[float]:
    tp, td = sum(cp.values()), sum(cd.values())
    return [
        float(np.log2(((cp[cat] + 0.5) / (tp + 4.0)) / ((cd[cat] + 0.5) / (td + 4.0))))
        for cat in SUF_CATS
    ]


def run_exp590() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    (cp_a, cd_a, cpo_a, cdo_a, cpe_a, cde_a,
     qo_pa, qo_da, ch_pa, ch_da, byp_a) = _collect_subset(lines_obj, is_currier_a=True)
    (cp_b, cd_b, *_rest) = _collect_subset(lines_obj, is_currier_a=False)

    tot_pa, tot_da = sum(cp_a.values()), sum(cd_a.values())
    rows_a = []
    for cat in SUF_CATS:
        a, b = cp_a[cat], tot_pa - cp_a[cat]
        c, d = cd_a[cat], tot_da - cd_a[cat]
        or_v, pv = fisher_exact([[a, b], [c, d]])
        rows_a.append({
            "left_category": cat,
            "pair_pct": round(100.0 * a / max(tot_pa, 1), 2),
            "daiin_pct": round(100.0 * c / max(tot_da, 1), 2),
            "pair_n": a, "daiin_n": c,
            "fisher_or_pair_over_daiin": round(float(or_v), 3),
            "fisher_p": float(f"{pv:.3e}"),
        })
    rows_a.sort(key=lambda x: x["fisher_p"])

    lor_ao = _log_or_vec(cpo_a, cdo_a)
    lor_ae = _log_or_vec(cpe_a, cde_a)
    r_oe_a, p_oe_a = spearmanr(lor_ao, lor_ae)

    lor_a = _log_or_vec(cp_a, cd_a)
    lor_b = _log_or_vec(cp_b, cd_b)
    r_ab, p_ab = spearmanr(lor_a, lor_b)
    # Also exclude -edy (virtually absent in Currier-A)
    idx_no_edy = [i for i, c in enumerate(SUF_CATS) if c != "edy"]
    r_ab_no_edy, p_ab_no_edy = spearmanr([lor_a[i] for i in idx_no_edy], [lor_b[i] for i in idx_no_edy])

    or_qo, p_qo = fisher_exact([qo_pa, qo_da])
    or_ch, p_ch = fisher_exact([ch_pa, ch_da])

    part_summary = {}
    for pk, cnt in byp_a.items():
        t = max(sum(cnt.values()), 1)
        part_summary[pk] = {
            "n": sum(cnt.values()),
            "line_start_pct": round(100.0 * cnt["LINE_START"] / t, 1),
            "other_pct": round(100.0 * cnt["other"] / t, 1),
            "y_pct": round(100.0 * cnt["y"] / t, 1),
        }

    out = {
        "experiment": "Exp590: 590-Exp Milestone — Currier-A Left-Context Trigger Dissection of [or/ar/ol/al/s + aiin] vs daiin",
        "currier_a_n_pair_aiin": tot_pa,
        "currier_a_n_daiin": tot_da,
        "currier_a_blind_odd_even_r": round(float(r_oe_a), 4),
        "currier_a_blind_odd_even_p": float(f"{p_oe_a:.3e}"),
        "cross_dialect_currier_a_vs_b_all8_r": round(float(r_ab), 4),
        "cross_dialect_currier_a_vs_b_all8_p": float(f"{p_ab:.3e}"),
        "cross_dialect_currier_a_vs_b_no_edy_r": round(float(r_ab_no_edy), 4),
        "cross_dialect_currier_a_vs_b_no_edy_p": float(f"{p_ab_no_edy:.3e}"),
        "currier_a_log_or_by_cat": {c: round(v, 3) for c, v in zip(SUF_CATS, lor_a)},
        "currier_b_log_or_by_cat": {c: round(v, 3) for c, v in zip(SUF_CATS, lor_b)},
        "currier_a_preceding_qo": {
            "pair_pct": round(100.0 * qo_pa[0] / max(sum(qo_pa), 1), 2),
            "daiin_pct": round(100.0 * qo_da[0] / max(sum(qo_da), 1), 2),
            "fisher_or": round(float(or_qo), 3),
            "fisher_p": float(f"{p_qo:.3e}"),
        },
        "currier_a_preceding_ch_sh": {
            "pair_pct": round(100.0 * ch_pa[0] / max(sum(ch_pa), 1), 2),
            "daiin_pct": round(100.0 * ch_da[0] / max(sum(ch_da), 1), 2),
            "fisher_or": round(float(or_ch), 3),
            "fisher_p": float(f"{p_ch:.3e}"),
        },
        "currier_a_left_trigger_table": rows_a,
        "currier_a_particle_breakdown": part_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp590()
