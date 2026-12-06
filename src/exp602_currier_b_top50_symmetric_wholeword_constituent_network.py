#!/usr/bin/env python3
"""
Exp602: Currier-B Top-50 Function-Word 100%-Symmetric Whole-Word Directional Atlas
& Right-Governing -> Left-Triggered Constituent Phrase Network.

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp600's seam-free, 100%-symmetric Whole-Word JSD (Top-100 full words + OTHER)
    across the Top-50 most frequent Currier-B words:
      1. Classifies all 50 words into LEFT_TRIGGERED (postpositives), RIGHT_GOVERNING (heads),
         and SYMMETRIC (300x bootstrap, zero seam bias).
      2. Tests Blind Odd->Even folio replication AND Cross-Section Q20 vs Balneo replication
         of the 50-word directional asymmetry vector.
      3. Tests whether RIGHT_GOVERNING heads preferentially precede LEFT_TRIGGERED postpositives
         at Lag-1 (immediate constituent bigram) vs within-line shuffled negative control.
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp602_currier_b_top50_symmetric_wholeword_constituent_network.json"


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


def _eval_top50(lines: list[list[str]], top50: list[str], top100_set: set[str], n_boot: int = 300, seed: int = 42) -> list[dict]:
    bg_l, bg_r = Counter(), Counter()
    occ_by_w = {w: [] for w in top50}
    tset = set(top50)
    for ws in lines:
        L = len(ws)
        if L < 3:
            continue
        for i, w in enumerate(ws):
            lc = "LINE_START" if i == 0 else (ws[i - 1] if ws[i - 1] in top100_set else "OTHER")
            rc = "LINE_END" if i + 1 >= L else (ws[i + 1] if ws[i + 1] in top100_set else "OTHER")
            bg_l[lc] += 1
            bg_r[rc] += 1
            if w in tset:
                occ_by_w[w].append((lc, rc))

    rng = random.Random(seed)
    rows = []
    for w in top50:
        occ = occ_by_w[w]
        n = len(occ)
        if n < 15:
            rows.append({"word": w, "n": n, "jsd_l": 0.0, "jsd_r": 0.0, "asym": 0.0, "role": "UNDERPOWERED"})
            continue
        jl = _jsd_bits(Counter(o[0] for o in occ), bg_l)
        jr = _jsd_bits(Counter(o[1] for o in occ), bg_r)
        asym = jl - jr
        pl = pr = 1.0
        if n_boot > 0:
            boots = [
                _jsd_bits(Counter(o[0] for o in s), bg_l) - _jsd_bits(Counter(o[1] for o in s), bg_r)
                for s in (rng.choices(occ, k=n) for _ in range(n_boot))
            ]
            pl = float(np.mean([x <= 0.0 for x in boots]))
            pr = float(np.mean([x >= 0.0 for x in boots]))
        role = "LEFT_TRIGGERED" if (pl < 0.05 and asym > 0.01) else ("RIGHT_GOVERNING" if (pr < 0.05 and asym < -0.01) else "SYMMETRIC")
        rows.append({
            "word": w, "n": n, "jsd_l": round(jl, 4), "jsd_r": round(jr, 4),
            "asym": round(asym, 4), "boot_p_l": round(pl, 4), "boot_p_r": round(pr, 4), "role": role,
        })
    return rows


def run_exp602() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    b_all, b_odd, b_even, b_q20, b_bal = [], [], [], [], []
    wc = Counter()
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "B":
            continue
        ws = [t.word for t in ln.tokens]
        b_all.append(ws)
        wc.update(ws)
        if _fnum(ln.folio) % 2 == 1:
            b_odd.append(ws)
        else:
            b_even.append(ws)
        if ln.section == "S":
            b_q20.append(ws)
        elif ln.section == "B":
            b_bal.append(ws)

    top50 = [w for w, _ in wc.most_common(50)]
    top100_set = {w for w, _ in wc.most_common(100)}

    full_r = _eval_top50(b_all, top50, top100_set, n_boot=300, seed=42)
    odd_r = {x["word"]: x for x in _eval_top50(b_odd, top50, top100_set, n_boot=0)}
    even_r = {x["word"]: x for x in _eval_top50(b_even, top50, top100_set, n_boot=0)}
    q20_r = {x["word"]: x for x in _eval_top50(b_q20, top50, top100_set, n_boot=0)}
    bal_r = {x["word"]: x for x in _eval_top50(b_bal, top50, top100_set, n_boot=0)}

    oe_pairs = [(odd_r[w]["asym"], even_r[w]["asym"]) for w in top50 if odd_r[w]["n"] >= 15 and even_r[w]["n"] >= 15]
    r_oe, p_oe = pearsonr([p[0] for p in oe_pairs], [p[1] for p in oe_pairs])
    rho_oe, prho_oe = spearmanr([p[0] for p in oe_pairs], [p[1] for p in oe_pairs])

    qb_pairs = [(q20_r[w]["asym"], bal_r[w]["asym"]) for w in top50 if q20_r[w]["n"] >= 15 and bal_r[w]["n"] >= 15]
    r_qb, p_qb = pearsonr([p[0] for p in qb_pairs], [p[1] for p in qb_pairs])
    rho_qb, prho_qb = spearmanr([p[0] for p in qb_pairs], [p[1] for p in qb_pairs])

    left_set = {x["word"] for x in full_r if x["role"] == "LEFT_TRIGGERED"}
    right_set = {x["word"] for x in full_r if x["role"] == "RIGHT_GOVERNING"}

    # Constituent Bigram Coupling: RIGHT_GOVERNING -> LEFT_TRIGGERED vs shuffled negative control
    rl_bg = Counter()
    r_to_l = r_to_other = other_to_l = other_to_other = 0
    for ws in b_all:
        for i in range(len(ws) - 1):
            is_r = ws[i] in right_set
            is_l = ws[i + 1] in left_set
            if is_r and is_l:
                r_to_l += 1
                rl_bg[(ws[i], ws[i + 1])] += 1
            elif is_r:
                r_to_other += 1
            elif is_l:
                other_to_l += 1
            else:
                other_to_other += 1

    or_rl, p_rl = fisher_exact([[r_to_l, r_to_other], [other_to_l, other_to_other]]) if right_set and left_set else (1.0, 1.0)

    # Shuffled negative control for R -> L bigrams
    rng = random.Random(42)
    shuf_lines = [rng.sample(ws, len(ws)) for ws in b_all]
    s_rl = s_ro = s_ol = s_oo = 0
    for ws in shuf_lines:
        for i in range(len(ws) - 1):
            is_r = ws[i] in right_set
            is_l = ws[i + 1] in left_set
            if is_r and is_l:
                s_rl += 1
            elif is_r:
                s_ro += 1
            elif is_l:
                s_ol += 1
            else:
                s_oo += 1
    or_shuf, p_shuf = fisher_exact([[s_rl, s_ro], [s_ol, s_oo]]) if right_set and left_set else (1.0, 1.0)

    full_sorted = sorted(full_r, key=lambda x: x["asym"], reverse=True)
    out = {
        "experiment": "Exp602: Currier-B Top-50 100%-Symmetric Whole-Word Directional Atlas & Constituent Network",
        "role_counts": dict(Counter(x["role"] for x in full_r)),
        "left_triggered_words": [x["word"] for x in full_sorted if x["role"] == "LEFT_TRIGGERED"],
        "right_governing_words": [x["word"] for x in reversed(full_sorted) if x["role"] == "RIGHT_GOVERNING"],
        "blind_odd_even_replication": {
            "n_words": len(oe_pairs),
            "pearson_r": round(float(r_oe), 4),
            "pearson_p": float(f"{p_oe:.3e}"),
            "spearman_rho": round(float(rho_oe), 4),
            "spearman_p": float(f"{prho_oe:.3e}"),
        },
        "cross_section_q20_vs_balneo": {
            "n_words": len(qb_pairs),
            "pearson_r": round(float(r_qb), 4),
            "pearson_p": float(f"{p_qb:.3e}"),
            "spearman_rho": round(float(rho_qb), 4),
            "spearman_p": float(f"{prho_qb:.3e}"),
        },
        "constituent_coupling_R_to_L": {
            "obs_R_to_L": r_to_l,
            "obs_R_total": r_to_l + r_to_other,
            "pct_L_after_R": round(100.0 * r_to_l / max(r_to_l + r_to_other, 1), 2),
            "pct_L_after_other": round(100.0 * other_to_l / max(other_to_l + other_to_other, 1), 2),
            "fisher_or": round(float(or_rl), 3),
            "fisher_p": float(f"{p_rl:.3e}"),
            "shuf_negctrl_or": round(float(or_shuf), 3),
            "shuf_negctrl_p": float(f"{p_shuf:.3e}"),
            "top10_R_to_L_bigrams": [[f"{a} {b}", c] for (a, b), c in rl_bg.most_common(10)],
        },
        "top10_left_triggered": full_sorted[:10],
        "top10_right_governing": full_sorted[-10:][::-1],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp602()
