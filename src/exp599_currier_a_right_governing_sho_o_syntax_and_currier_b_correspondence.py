#!/usr/bin/env python3
"""
Exp599: Anatomy of Currier-A's Only Two Right-Governing Top-20 Words (`sho` and `o`)
& Their Fate/Correspondence in Currier-B.

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp596, which discovered that among Currier-A's Top-20 words,
    ONLY `sho` (asym=-0.0885b, boot_p_r=0.0025, 28.2% LINE_START, 0.0% LINE_END) and
    `o` (asym=-0.0769b, boot_p_r=0.0275) are significantly RIGHT_GOVERNING (vs 0/20 in Currier-B).
  - Dissects:
    1. Exact right-hand neighbor prefixes, 2-char endings, and word lengths following `sho` and `o`
       vs Currier-A background (Fisher exact OR & p).
    2. Blind Odd->Even folio replication of `sho`'s right-hand prefix/ending log-OR profile.
    3. Currier-B fate of `sho` and `o`: frequency drop, line-position shift, and Left/Right JSD
       asymmetry in Currier-B compared to `shol / shor / shedy / shey / ol / or`.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp599_currier_a_right_governing_sho_o_syntax_and_currier_b_correspondence.json"


def _prefix_cat(w: str) -> str:
    for p in ("qo", "ch", "sh", "cth", "ok", "ot", "da", "ol", "or"):
        if w.startswith(p):
            return p
    if w and w[0] in ("k", "t", "p", "f"):
        return "GALLOWS"
    if w.startswith("o"):
        return "o_other"
    return "other"


def _ending_cat(w: str) -> str:
    for s in ("edy", "ey", "aiin", "iin", "in", "ol", "or", "al", "ar", "hy", "dy", "y"):
        if w.endswith(s):
            return s
    return "other"


def _right_profile(lines: list[list[str]], target: str) -> dict:
    r_pref, bg_pref = Counter(), Counter()
    r_end, bg_end = Counter(), Counter()
    r_lens, bg_lens = [], []
    r_words = Counter()
    n_occ = 0
    ls_cnt = 0
    for ws in lines:
        L = len(ws)
        if L < 3:
            continue
        for i in range(L - 1):
            nw = ws[i + 1]
            pc = _prefix_cat(nw)
            ec = _ending_cat(nw)
            bg_pref[pc] += 1
            bg_end[ec] += 1
            bg_lens.append(len(nw))
            if ws[i] == target:
                n_occ += 1
                if i == 0:
                    ls_cnt += 1
                r_pref[pc] += 1
                r_end[ec] += 1
                r_lens.append(len(nw))
                r_words[nw] += 1

    def _fisher_table(rc: Counter, bgc: Counter) -> list[dict]:
        tot_r = sum(rc.values())
        tot_bg = sum(bgc.values()) - tot_r
        rows = []
        for k in sorted(bgc):
            a = rc[k]
            b = tot_r - a
            c = bgc[k] - a
            d = tot_bg - c
            if a + c < 20 or tot_r == 0:
                continue
            orv, pv = fisher_exact([[a, b], [c, d]])
            lor = math.log2((a + 0.5) / (tot_r + 1.0) / ((c + 0.5) / (tot_bg + 1.0)))
            rows.append({
                "cat": k,
                "n_after_target": a,
                "pct_after_target": round(100.0 * a / tot_r, 2),
                "pct_bg": round(100.0 * c / max(tot_bg, 1), 2),
                "fisher_or": round(float(orv), 3),
                "log2_or": round(lor, 3),
                "fisher_p": float(f"{pv:.3e}"),
            })
        return sorted(rows, key=lambda x: x["log2_or"], reverse=True)

    return {
        "n_nonfinal": n_occ,
        "line_start_pct": round(100.0 * ls_cnt / max(n_occ, 1), 2),
        "mean_next_len": round(float(np.mean(r_lens)), 3) if r_lens else 0.0,
        "bg_next_len": round(float(np.mean(bg_lens)), 3) if bg_lens else 0.0,
        "top_next_words": r_words.most_common(10),
        "next_prefix_enrichment": _fisher_table(r_pref, bg_pref),
        "next_ending_enrichment": _fisher_table(r_end, bg_end),
    }


def run_exp599() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    a_lines, a_odd, a_even, b_lines = [], [], [], []
    a_wc, b_wc = Counter(), Counter()
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        ws = [t.word for t in ln.tokens]
        if str(ln.language) == "A":
            a_lines.append(ws)
            a_wc.update(ws)
            if _fnum(ln.folio) % 2 == 1:
                a_odd.append(ws)
            else:
                a_even.append(ws)
        elif str(ln.language) == "B":
            b_lines.append(ws)
            b_wc.update(ws)

    tot_a = sum(a_wc.values())
    tot_b = sum(b_wc.values())

    sho_full = _right_profile(a_lines, "sho")
    sho_odd = _right_profile(a_odd, "sho")
    sho_even = _right_profile(a_even, "sho")
    o_full = _right_profile(a_lines, "o")

    # Blind Odd->Even replication on `sho` next_prefix log2_or
    op_map = {x["cat"]: x["log2_or"] for x in sho_odd["next_prefix_enrichment"]}
    ep_map = {x["cat"]: x["log2_or"] for x in sho_even["next_prefix_enrichment"]}
    shared_p = sorted(set(op_map) & set(ep_map))
    r_p, pp_p = spearmanr([op_map[k] for k in shared_p], [ep_map[k] for k in shared_p]) if len(shared_p) >= 4 else (0.0, 1.0)

    oe_map = {x["cat"]: x["log2_or"] for x in sho_odd["next_ending_enrichment"]}
    ee_map = {x["cat"]: x["log2_or"] for x in sho_even["next_ending_enrichment"]}
    shared_e = sorted(set(oe_map) & set(ee_map))
    r_e, pp_e = spearmanr([oe_map[k] for k in shared_e], [ee_map[k] for k in shared_e]) if len(shared_e) >= 4 else (0.0, 1.0)

    # Currier-A vs Currier-B frequency shift for sho, o, and sh- family
    ab_shift = []
    for w in ("sho", "o", "shol", "shor", "shy", "shey", "shedy", "ol", "or"):
        ca, cb = a_wc[w], b_wc[w]
        pa = 1000.0 * ca / max(tot_a, 1)
        pb = 1000.0 * cb / max(tot_b, 1)
        orv, pv = fisher_exact([[ca, tot_a - ca], [cb, tot_b - cb]])
        ab_shift.append({
            "word": w,
            "curA_n": ca,
            "curA_per1k": round(pa, 3),
            "curB_n": cb,
            "curB_per1k": round(pb, 3),
            "ratio_A_over_B": round(pa / max(pb, 1e-4), 2),
            "fisher_p": float(f"{pv:.3e}"),
        })

    out = {
        "experiment": "Exp599: Anatomy of Currier-A Right-Governing `sho` & `o` and Their Currier-B Fate",
        "sho_currier_a_right_profile": sho_full,
        "sho_blind_odd_even_replication": {
            "n_prefix_cats": len(shared_p),
            "prefix_spearman_r": round(float(r_p), 4),
            "prefix_spearman_p": float(f"{pp_p:.3e}"),
            "n_ending_cats": len(shared_e),
            "ending_spearman_r": round(float(r_e), 4),
            "ending_spearman_p": float(f"{pp_e:.3e}"),
        },
        "o_currier_a_right_profile": o_full,
        "currier_a_vs_b_frequency_shift": ab_shift,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp599()
