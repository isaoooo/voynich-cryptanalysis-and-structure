#!/usr/bin/env python3
"""
Exp527: Section Specialization & Paragraph-Header (P0) vs Body vs Final-Line
Anatomy of MS 408's 1-Line Canonical Templates!

Exp525 showed that 16 canonical E/M/L 1-line templates cover 50% of Blind Even
lines (Odd->Even r=+0.8642) with a 10.94x forward E->L arrow.
Here we test on strictly Blind Even lines:
  1. Do Herbal-A, Balneo, and Q20 use significantly different 1-line template
     distributions (JSD permutation test 500x + Top-3 templates per section)?
  2. Do Paragraph-Initial header lines (@P0) differ from Paragraph-Body lines
     in template distribution, E-start rate, and L-end rate (Fisher + JSD perm)?
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic
from exp525_97block_1line_template_grammar_and_entropy_compression import _rle_template

OUT_JSON = ROOT / "results" / "exp527_1line_templates_by_section_and_paragraph_header_vs_body.json"


def _jsd(c1: Counter, c2: Counter) -> float:
    keys = set(c1.keys()) | set(c2.keys())
    n1, n2 = max(sum(c1.values()), 1), max(sum(c2.values()), 1)
    jsd = 0.0
    for k in keys:
        p = c1[k] / n1
        q = c2[k] / n2
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return float(jsd)


def _perm_jsd_p(items_a: list[str], items_b: list[str], seed: int, n_perm: int = 500) -> tuple[float, float]:
    obs = _jsd(Counter(items_a), Counter(items_b))
    pool = list(items_a) + list(items_b)
    na = len(items_a)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if _jsd(Counter(pool[:na]), Counter(pool[na:])) >= obs - 1e-12:
            ge += 1
    return obs, float((ge + 1) / (n_perm + 1))


def run_exp527() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    parsed = []
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        if "P" not in lt or len(ln.tokens) < 4:
            continue
        fn = _fnum(ln.folio)
        sec = "Herbal_A" if (ln.section == "H" and str(ln.language) == "A") else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        is_p0 = bool(getattr(ln, "is_para_start_line", False))
        tb = []
        for t in ln.tokens:
            blks = _split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)
            tb.append(blks)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        parsed.append((sec, fn % 2 == 1, is_p0, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))

    odd_pos = defaultdict(list)
    for _, is_odd, _, tb in parsed:
        if not is_odd:
            continue
        n = len(tb)
        for j, blks in enumerate(tb):
            cands = [b for b in blks if b in roots68]
            if cands:
                odd_pos[cands[-1]].append(j / (n - 1))
    r_zone = {r: ("E" if float(np.mean(odd_pos[r])) < 0.44 else ("L" if float(np.mean(odd_pos[r])) >= 0.56 else "M")) for r in roots68}

    sec_tpls = defaultdict(list)
    p0_tpls, body_tpls = [], []
    p0_starts, body_starts = Counter(), Counter()
    p0_ends, body_ends = Counter(), Counter()

    for sec, is_odd, is_p0, tb in parsed:
        if is_odd:
            continue  # Strictly Blind Even evaluation!
        seq = [r_zone[cands[-1]] for blks in tb if (cands := [b for b in blks if b in roots68])]
        if len(seq) < 3:
            continue
        tpl = _rle_template(seq)
        if sec in ("Herbal_A", "Balneo", "Q20"):
            sec_tpls[sec].append(tpl)
        if is_p0:
            p0_tpls.append(tpl)
            p0_starts[seq[0]] += 1
            p0_ends[seq[-1]] += 1
        else:
            body_tpls.append(tpl)
            body_starts[seq[0]] += 1
            body_ends[seq[-1]] += 1

    jsd_hq, p_hq = _perm_jsd_p(sec_tpls["Herbal_A"], sec_tpls["Q20"], seed=5271)
    jsd_bq, p_bq = _perm_jsd_p(sec_tpls["Balneo"], sec_tpls["Q20"], seed=5272)
    jsd_hb, p_hb = _perm_jsd_p(sec_tpls["Herbal_A"], sec_tpls["Balneo"], seed=5273)
    jsd_p0, p_p0 = _perm_jsd_p(p0_tpls, body_tpls, seed=5274)

    # Fisher test: P0 vs Body E-start rate and L-end rate
    _, p_estart = fisher_exact([[p0_starts["E"], len(p0_tpls) - p0_starts["E"]], [body_starts["E"], len(body_tpls) - body_starts["E"]]])
    _, p_lend = fisher_exact([[p0_ends["L"], len(p0_tpls) - p0_ends["L"]], [body_ends["L"], len(body_tpls) - body_ends["L"]]])

    sec_summary = {}
    for s in ("Herbal_A", "Balneo", "Q20"):
        c = Counter(sec_tpls[s])
        n = max(len(sec_tpls[s]), 1)
        sec_summary[s] = {
            "n_even_lines": len(sec_tpls[s]),
            "top3_templates": [{"template": t, "pct": round(100.0 * k / n, 1)} for t, k in c.most_common(3)],
        }

    out = {
        "experiment": "Exp527",
        "section_template_specialization": {
            "HerbalA_vs_Q20": {"jsd_bits": round(jsd_hq, 4), "perm_p_500x": round(p_hq, 4)},
            "Balneo_vs_Q20": {"jsd_bits": round(jsd_bq, 4), "perm_p_500x": round(p_bq, 4)},
            "HerbalA_vs_Balneo": {"jsd_bits": round(jsd_hb, 4), "perm_p_500x": round(p_hb, 4)},
            "by_section": sec_summary,
        },
        "paragraph_header_P0_vs_body": {
            "n_P0_even_lines": len(p0_tpls),
            "n_body_even_lines": len(body_tpls),
            "jsd_bits": round(jsd_p0, 4),
            "perm_p_500x": round(p_p0, 4),
            "P0_E_start_pct": round(100.0 * p0_starts["E"] / max(len(p0_tpls), 1), 2),
            "body_E_start_pct": round(100.0 * body_starts["E"] / max(len(body_tpls), 1), 2),
            "fisher_p_E_start": float(f"{p_estart:.3e}") if p_estart < 1e-4 else round(float(p_estart), 5),
            "P0_L_end_pct": round(100.0 * p0_ends["L"] / max(len(p0_tpls), 1), 2),
            "body_L_end_pct": round(100.0 * body_ends["L"] / max(len(body_tpls), 1), 2),
            "fisher_p_L_end": float(f"{p_lend:.3e}") if p_lend < 1e-4 else round(float(p_lend), 5),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp527 (1-Line Templates by Section & P0 Header vs Body) saved to {OUT_JSON}")
    print(f"  Section JSD: H-vs-Q20={jsd_hq:.4f}b (p={p_hq}) | B-vs-Q20={jsd_bq:.4f}b (p={p_bq}) | H-vs-B={jsd_hb:.4f}b (p={p_hb})")
    pb = out["paragraph_header_P0_vs_body"]
    print(f"  P0 vs Body (n={pb['n_P0_even_lines']}/{pb['n_body_even_lines']}): JSD={jsd_p0:.4f}b (p={p_p0}) | E-start {pb['P0_E_start_pct']}% vs {pb['body_E_start_pct']}% (p={pb['fisher_p_E_start']}) | L-end {pb['P0_L_end_pct']}% vs {pb['body_L_end_pct']}% (p={pb['fisher_p_L_end']})")
    return out


if __name__ == "__main__":
    run_exp527()
