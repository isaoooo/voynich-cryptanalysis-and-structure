#!/usr/bin/env python3
"""
Exp619 (External Decipherment Confrontation / 勝負手):
Local Parallel-List Word-Order Freedom (`p_swap = 0.00..0.50`) on Authentic Latin `Apicius`,
`Celsus`, and `Old Italian` vs MS 408 Currier-B in 3D `(Antisymmetry %, r_S, r_A)` Space.

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp614 & Exp616, which ruled out homophonic/allomorphic splitting as the
    cause of MS 408 Currier-B's `(A=38.21%, r_S=+0.693, r_A=+0.589)` coordinate and left
    unmodified `Latin Apicius` as #1 (d_3D=0.916).
  - Tests the exact alternative mechanism: local parallel-constituent word-order freedom
    (swapping adjacent word pairs inside each line with probability `p_swap in {0.0, 0.1, 0.2,
    0.3, 0.4, 0.5}`, 10 seeds each) on `Latin Apicius`, `Latin Celsus`, and `Old Italian`.
  - Measures whether local parallel-list order flexibility quantitatively converges onto MS 408's
    exact 3D coordinate `(A=38.21%, r_S=+0.693, r_A=+0.589)` — beating Exp616's homophonic splits!
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp604_external_top15_function_word_transition_network_qap_showdown import _chunk_words
from exp616_external_apicius_celsus_homophonic_split_3d_convergence_showdown import _dist3d, _metrics

OUT_JSON = ROOT / "results" / "exp619_external_local_parallel_window_swap_3d_convergence_showdown.json"


def _local_swap(lines: list[list[str]], p_swap: float, seed: int) -> list[list[str]]:
    if p_swap <= 0.0:
        return lines
    rng = random.Random(seed)
    out = []
    for ws in lines:
        arr = ws[:]
        i = 0
        while i + 1 < len(arr):
            if rng.random() < p_swap:
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
                i += 2
            else:
                i += 1
        out.append(arr)
    return out


def run_exp619() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"][:2200]
    ms_ref = _metrics(ms_b)

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())["corpora"]
    ap_l = _chunk_words([w.lower() for w in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()], 9)
    ce_w = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text())]
    ce_l = _chunk_words(ce_w, 9)[:2200]
    it_w = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text())]
    it_l = _chunk_words(it_w, 9)[:2200]

    rows = []
    for cname, clines in [("Latin_Apicius_Recipes", ap_l), ("Latin_Celsus_Prose", ce_l), ("Old_Italian_Prose", it_l)]:
        for ps in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            n_seeds = 1 if ps == 0.0 else 10
            vals = [_metrics(_local_swap(clines, ps, seed=200 + s)) for s in range(n_seeds)]
            ma = float(np.mean([v[0] for v in vals]))
            mrs = float(np.mean([v[1] for v in vals]))
            mra = float(np.mean([v[2] for v in vals]))
            d3 = _dist3d(ma, mrs, mra, ms_ref)
            rows.append({
                "corpus": cname,
                "p_swap": ps,
                "mean_antisym_pct": round(ma, 2),
                "mean_odd_even_S_r": round(mrs, 4),
                "mean_odd_even_A_r": round(mra, 4),
                "dist_3d_to_ms408": round(d3, 3),
            })

    ranked = sorted(rows, key=lambda x: x["dist_3d_to_ms408"])
    out = {
        "experiment": "Exp619 (External Decipherment Confrontation): Local Parallel-List Word-Order Freedom (`p_swap=0..0.5`) 3D Convergence Showdown",
        "ms408_currier_b_target": {
            "antisym_var_pct": round(ms_ref[0], 2),
            "odd_even_S_r": round(ms_ref[1], 4),
            "odd_even_A_r": round(ms_ref[2], 4),
        },
        "all_conditions": rows,
        "top5_closest_to_ms408_3d": ranked[:5],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp619()
