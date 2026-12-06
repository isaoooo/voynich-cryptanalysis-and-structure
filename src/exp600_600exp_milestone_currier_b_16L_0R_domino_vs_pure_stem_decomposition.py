#!/usr/bin/env python3
"""
Exp600 (600-EXPERIMENT GRAND MILESTONE):
Decomposing MS 408 Currier-B's Extreme `16 Left / 0 Right` Asymmetry —
Seam-Proximity Character Domino (`Exp13`) vs Intrinsic Directional Syntax!

Prior-check context (src/check_prior_experiments.py):
  - Exp594 & Exp598 discovered that under the `2-char ending` metric (`w_{i-1}[-2:]` vs
    `w_{i+1}[-2:]`), MS 408 Currier-B exhibits 16/20 LEFT_TRIGGERED and 0/20 RIGHT_GOVERNING
    (mean asym = +0.0881b), unmatched by 6/6 historical corpora.
  - CRITICAL CONFOUND CHECK: `w_{i-1}[-2:]` is physically ADJACENT to `w_i`'s onset (the
    exact seam of Exp13's `Ending -> Onset` character domino!), whereas `w_{i+1}[-2:]` is on
    the FAR side of `w_{i+1}`!
  - Exp600 runs ALL 5 SEAM-CONTROLLED ABLATIONS on the exact same Top-20 Currier-B words:
      1. `Ending_vs_Ending` (`w_{i-1}[-2:]` vs `w_{i+1}[-2:]`) — Exp594/598 baseline (Near-L vs Far-R)
      2. `Onset_vs_Onset`   (`w_{i-1}[:2]`  vs `w_{i+1}[:2]`)  — Flips seam to Right (Far-L vs Near-R)!
      3. `NearSeam_Symmetric` (`w_{i-1}[-2:]` vs `w_{i+1}[:2]`) — 100% symmetric adjacent seam!
      4. `FarSide_DominoFree` (`w_{i-1}[:2]`  vs `w_{i+1}[-2:]`) — 100% domino-free far sides!
      5. `WholeWord_Symmetric` (Top-60 full words + OTHER on L vs R) — 100% symmetric word identity!
  - Decisive Diagnostic:
      * If `16L / 0R` is purely a character-domino seam artifact, `Onset_vs_Onset` will FLIP to
        strong `Right >> Left` (`0L / ~16R`), and `NearSeam_Symmetric` / `WholeWord_Symmetric`
        will collapse to symmetric (~0).
      * If MS 408 has genuine directional syntax beyond character domino, `NearSeam_Symmetric`
        and `WholeWord_Symmetric` will retain strong asymmetry!
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp600_600exp_milestone_currier_b_16L_0R_domino_vs_pure_stem_decomposition.json"


def _jsd_bits(c1: Counter, c2: Counter) -> float:
    keys = set(c1) | set(c2)
    t1, t2 = sum(c1.values()), sum(c2.values())
    if t1 == 0 or t2 == 0:
        return 0.0
    jsd = 0.0
    for k in keys:
        p = c1[k] / t1
        q = c2[k] / t2
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return jsd


def _run_ablation(lines: list[list[str]], top20: list[str], left_fn, right_fn, name: str, n_boot: int = 300, seed: int = 42) -> dict:
    bg_l, bg_r = Counter(), Counter()
    occ_by_w = {w: [] for w in top20}
    top20_set = set(top20)
    for ws in lines:
        L = len(ws)
        if L < 3:
            continue
        for i, w in enumerate(ws):
            lc = "LINE_START" if i == 0 else left_fn(ws[i - 1])
            rc = "LINE_END" if i + 1 >= L else right_fn(ws[i + 1])
            bg_l[lc] += 1
            bg_r[rc] += 1
            if w in top20_set:
                occ_by_w[w].append((lc, rc))

    rng = random.Random(seed)
    rows = []
    for w in top20:
        occ = occ_by_w[w]
        n = len(occ)
        cl = Counter(o[0] for o in occ)
        cr = Counter(o[1] for o in occ)
        jl = _jsd_bits(cl, bg_l)
        jr = _jsd_bits(cr, bg_r)
        asym = jl - jr
        boots = []
        for _ in range(n_boot):
            samp = rng.choices(occ, k=n)
            boots.append(_jsd_bits(Counter(o[0] for o in samp), bg_l) - _jsd_bits(Counter(o[1] for o in samp), bg_r))
        pl = float(np.mean([x <= 0.0 for x in boots]))
        pr = float(np.mean([x >= 0.0 for x in boots]))
        role = "LEFT_TRIGGERED" if (pl < 0.05 and asym > 0.01) else ("RIGHT_GOVERNING" if (pr < 0.05 and asym < -0.01) else "SYMMETRIC")
        rows.append({"word": w, "n": n, "jsd_l": round(jl, 4), "jsd_r": round(jr, 4), "asym": round(asym, 4), "role": role})

    rows_s = sorted(rows, key=lambda x: x["asym"], reverse=True)
    n_l = sum(1 for r in rows if r["role"] == "LEFT_TRIGGERED")
    n_r = sum(1 for r in rows if r["role"] == "RIGHT_GOVERNING")
    n_s = sum(1 for r in rows if r["role"] == "SYMMETRIC")
    return {
        "ablation": name,
        "n_left": n_l,
        "n_right": n_r,
        "n_symmetric": n_s,
        "mean_jsd_l": round(float(np.mean([r["jsd_l"] for r in rows])), 4),
        "mean_jsd_r": round(float(np.mean([r["jsd_r"] for r in rows])), 4),
        "mean_asym": round(float(np.mean([r["asym"] for r in rows])), 4),
        "median_asym": round(float(np.median([r["asym"] for r in rows])), 4),
        "top3_left": [f"{r['word']}({r['asym']:+.3f})" for r in rows_s[:3]],
        "top3_right": [f"{r['word']}({r['asym']:+.3f})" for r in rows_s[-3:][::-1]],
        "per_word": rows_s,
    }


def run_exp600() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [
        [t.word for t in ln.tokens]
        for ln in lines_obj
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"
    ]
    wc = Counter(w for ws in ms_b for w in ws)
    top20 = [w for w, _ in wc.most_common(20)]
    top60 = {w for w, _ in wc.most_common(60)}

    end2 = lambda w: w[-2:] if len(w) >= 2 else w
    ons2 = lambda w: w[:2] if len(w) >= 2 else w
    w60 = lambda w: w if w in top60 else "OTHER"

    ablations = [
        _run_ablation(ms_b, top20, end2, end2, "1_Ending_vs_Ending (Exp594_Ref: NearL vs FarR)"),
        _run_ablation(ms_b, top20, ons2, ons2, "2_Onset_vs_Onset (FlippedSeam: FarL vs NearR)"),
        _run_ablation(ms_b, top20, end2, ons2, "3_NearSeam_Symmetric (NearL_End vs NearR_Onset)"),
        _run_ablation(ms_b, top20, ons2, end2, "4_FarSide_DominoFree (FarL_Onset vs FarR_End)"),
        _run_ablation(ms_b, top20, w60, w60, "5_WholeWord_Symmetric (Top60_Word L vs R)"),
    ]

    summary = [
        {k: v for k, v in a.items() if k != "per_word"}
        for a in ablations
    ]
    out = {
        "experiment": "Exp600 (600-Experiment Grand Milestone): Seam-Controlled Decomposition of Currier-B 16L/0R Asymmetry (Character Domino vs Pure Syntax)",
        "summary": summary,
        "ablations_detail": ablations,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp600()
