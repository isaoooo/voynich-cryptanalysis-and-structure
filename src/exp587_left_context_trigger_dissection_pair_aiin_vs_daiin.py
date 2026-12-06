#!/usr/bin/env python3
"""
Exp587: Left-Context Trigger Dissection of `[or/ar/ol/al/s + aiin]` vs Single-Word `daiin`.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (identifying the exact syntactic left-trigger that selects `[P + aiin]` vs `daiin`).
  - Exp584 proved `[P + aiin]` matches `daiin` in line position (0.448 vs 0.416, p=0.162) and
    right-hand continuation (cos=0.945, p=0.052), while differing sharply on the LEFT (JSD=0.103b, p=0.002).

Tests across Currier-B/Other prose:
  1. Exact Fisher OR for each preceding suffix (`line_start`, `-edy`, `-ey`, `-in`, `-or`, `-ol`, `-y`, `other`)
     before `[P + aiin]` vs before `daiin` (+ blind Odd -> Even log-OR Spearman replication!).
  2. Preceding prefix (`qo-`, `ch/sh-`, `ok/ot-`, `da-`) comparison before `[P + aiin]` vs `daiin`.
  3. Particle-by-particle consistency (`or aiin`, `s aiin`, `ar aiin`, `ol/al aiin`).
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

OUT_JSON = ROOT / "results" / "exp587_left_context_trigger_dissection_pair_aiin_vs_daiin.json"
PARTICLES = {"or", "ar", "ol", "al", "s"}
SUF_CATS = ["LINE_START", "edy", "ey", "in", "or", "ol", "y", "other"]


def _suf_cat(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s if s in ("edy", "ey", "in", "or", "ol", "y") else "other"
    return "other"


def run_exp587() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    c_pair, c_daiin = Counter(), Counter()
    c_pair_o, c_daiin_o = Counter(), Counter()
    c_pair_e, c_daiin_e = Counter(), Counter()
    p_qo_pair, p_qo_daiin = [0, 0], [0, 0]  # [yes, no]
    by_particle = {p: Counter() for p in ("or", "s", "ar", "ol_al")}

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        if ln.section == "H" and str(ln.language) == "A":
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
            elif w == "aiin" and i > 0 and words[i - 1] in PARTICLES:
                pt = words[i - 1]
                cat = "LINE_START" if i == 1 else _suf_cat(words[i - 2])
                c_pair[cat] += 1
                (c_pair_o if odd else c_pair_e)[cat] += 1
                pk = "ol_al" if pt in ("ol", "al") else pt
                by_particle[pk][cat] += 1
                if i >= 2:
                    p_qo_pair[0 if words[i - 2].startswith("qo") else 1] += 1

    tot_p, tot_d = sum(c_pair.values()), sum(c_daiin.values())
    rows = []
    lor_o, lor_e = [], []
    tot_po, tot_do = sum(c_pair_o.values()), sum(c_daiin_o.values())
    tot_pe, tot_de = sum(c_pair_e.values()), sum(c_daiin_e.values())

    for cat in SUF_CATS:
        a, b = c_pair[cat], tot_p - c_pair[cat]
        c, d = c_daiin[cat], tot_d - c_daiin[cat]
        or_v, pv = fisher_exact([[a, b], [c, d]])
        rows.append({
            "left_category": cat,
            "pair_pct": round(100.0 * a / max(tot_p, 1), 2),
            "daiin_pct": round(100.0 * c / max(tot_d, 1), 2),
            "pair_n": a, "daiin_n": c,
            "fisher_or_pair_over_daiin": round(float(or_v), 3),
            "fisher_p": float(f"{pv:.3e}"),
        })
        lo = float(np.log2(((c_pair_o[cat] + 0.5) / (tot_po + 4.0)) / ((c_daiin_o[cat] + 0.5) / (tot_do + 4.0))))
        le = float(np.log2(((c_pair_e[cat] + 0.5) / (tot_pe + 4.0)) / ((c_daiin_e[cat] + 0.5) / (tot_de + 4.0))))
        lor_o.append(lo)
        lor_e.append(le)

    rows.sort(key=lambda x: x["fisher_p"])
    r_oe, p_oe = spearmanr(lor_o, lor_e)
    or_qo, p_qo = fisher_exact([p_qo_pair, p_qo_daiin])

    # Particle consistency: check top trigger (`LINE_START` and `-edy` and `-ey`) across or/s/ar/ol_al
    part_summary = {}
    for pk, cnt in by_particle.items():
        t = max(sum(cnt.values()), 1)
        part_summary[pk] = {
            "n": sum(cnt.values()),
            "line_start_pct": round(100.0 * cnt["LINE_START"] / t, 1),
            "edy_pct": round(100.0 * cnt["edy"] / t, 1),
            "y_pct": round(100.0 * cnt["y"] / t, 1),
        }

    out = {
        "experiment": "Exp587: Left-Context Trigger Dissection of [or/ar/ol/al/s + aiin] vs Single-Word daiin",
        "n_pair_aiin": tot_p,
        "n_daiin": tot_d,
        "blind_odd_even_left_log_or_r": round(float(r_oe), 4),
        "blind_odd_even_left_log_or_p": float(f"{p_oe:.3e}"),
        "preceding_qo_pair_vs_daiin": {
            "pair_pct": round(100.0 * p_qo_pair[0] / max(sum(p_qo_pair), 1), 2),
            "daiin_pct": round(100.0 * p_qo_daiin[0] / max(sum(p_qo_daiin), 1), 2),
            "fisher_or": round(float(or_qo), 3),
            "fisher_p": float(f"{p_qo:.3e}"),
        },
        "left_categories_ranked": rows,
        "by_particle_consistency": part_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp587 (n_pair={tot_p}, n_daiin={tot_d}): Blind Odd->Even left log-OR r={r_oe:+.4f} (p={p_oe:.2e}) | Prev qo- OR={or_qo:.2f} (p={p_qo:.2e})")
    for r in rows[:6]:
        print(f"  {r['left_category']:11s}: [P+aiin]={r['pair_pct']:5.1f}% vs daiin={r['daiin_pct']:5.1f}% | OR={r['fisher_or_pair_over_daiin']:.2f} (p={r['fisher_p']:.2e})")
    print("  By particle:", part_summary)
    return out


if __name__ == "__main__":
    run_exp587()
