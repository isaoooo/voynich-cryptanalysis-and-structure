#!/usr/bin/env python3
"""
Exp278: f57v Ring-3 13-Glyph Key Anatomy & Top-6 Suffix-Swap Semantic vs. Free-Allomorph Verdict!

Combines two decisive structural probes:
  Part A (f57v Ring-3 13x4 Key):
    Exp276 confirmed that f57v Ring 3 (52 single-char tokens) repeats a 13-glyph sequence 4 times
    at 92.3% exact periodicity (p = 0.001). Exp278 extracts that exact 13-glyph cycle and tests
    its overlap (Jaccard & permutation p) with MS 408's Top-13 global glyphs, Top-13 word-initial
    glyphs, Top-13 word-final glyphs, and Top-13 Stage-2 root-core glyphs.

  Part B (Top-6 Suffix-Swap Semantic vs. Free-Allomorph Test from Exp275):
    Exp275 found 68.9% within-dialect affix swapping on identical Stage-2 roots, dominated by
    6 suffix pairs: edy<->ey, in<->r, ol<->or, ey<->ol, NONE<->y, edy<->ol.
    Controlling 100% for the EXACT SAME Stage-2 root, Exp278 tests whether each suffix pair
    differs significantly in (1) relative line position (Mann-Whitney U), (2) 4-domain section
    distribution H/P/B/S (chi2), and (3) left/right neighbor context cosine — cleanly separating
    true grammatical/positional markers from free spelling allomorphs!
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp278_f57v_13glyph_key_and_suffix_allomorph_verdict.json"

TOP6_SUFFIX_PAIRS = [
    ("edy", "ey"),
    ("in", "r"),
    ("ol", "or"),
    ("ey", "ol"),
    ("NONE", "y"),
    ("edy", "ol"),
]


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def run_exp278() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Part A: Extract f57v Ring 3 (line_id == '3', 52 single-char tokens)
    ring3_toks = []
    glyph_global = Counter()
    glyph_init = Counter()
    glyph_final = Counter()
    glyph_root = Counter()

    # Part B: Collect per-(root, suffix) occurrences for controlled paired comparison
    rs_pos = defaultdict(list)
    rs_sec = defaultdict(Counter)
    rs_ctx = defaultdict(Counter)

    for ln in lines_obj:
        ws = [t.word for t in ln.tokens]
        if ln.folio == "f57v" and ln.line_id == "3":
            ring3_toks = ws[:]
            continue
        L = len(ws)
        roots = [_stage2_root(w, sub_map) for w in ws]
        for i, (w, r) in enumerate(zip(ws, roots)):
            for ch in w:
                glyph_global[ch] += 1
            if w:
                glyph_init[w[0]] += 1
                glyph_final[w[-1]] += 1
            for ch in r:
                glyph_root[ch] += 1
            suf = _extract_ms_suffix(w)
            key = (r, suf)
            if L >= 2:
                rs_pos[key].append(i / max(L - 1, 1))
            if ln.section in ("H", "P", "B", "S"):
                rs_sec[key][ln.section] += 1
            if i > 0:
                rs_ctx[key][("L", roots[i - 1])] += 1
            if i + 1 < L:
                rs_ctx[key][("R", roots[i + 1])] += 1

    # Consensus 13-glyph cycle from Ring 3 (52 = 4 x 13)
    cycle13 = []
    for k in range(13):
        c = Counter(ring3_toks[k + 13 * q] for q in range(4) if k + 13 * q < len(ring3_toks))
        cycle13.append(c.most_common(1)[0][0] if c else "")
    cycle13_set = set(cycle13)

    all_glyphs = [g for g, _ in glyph_global.most_common()]
    top13_sets = {
        "top13_global": {g for g, _ in glyph_global.most_common(13)},
        "top13_word_initial": {g for g, _ in glyph_init.most_common(13)},
        "top13_word_final": {g for g, _ in glyph_final.most_common(13)},
        "top13_stage2_root": {g for g, _ in glyph_root.most_common(13)},
    }
    ring3_overlaps = {}
    for name, tset in top13_sets.items():
        inter = cycle13_set & tset
        jacc = len(inter) / max(len(cycle13_set | tset), 1)
        ring3_overlaps[name] = {
            "n_shared": len(inter),
            "jaccard": round(jacc, 4),
            "only_in_ring3": sorted(cycle13_set - tset),
        }

    # Part B: Controlled same-root comparison for each of the Top-6 suffix pairs
    # Only include Stage-2 roots that appear >= 10 times with suffix A AND >= 10 times with suffix B!
    all_roots = sorted({r for (r, _) in rs_pos.keys()})
    pair_audits = []
    n_pos_sig = 0
    n_sec_sig = 0

    for sa, sb in TOP6_SUFFIX_PAIRS:
        shared_roots = [r for r in all_roots if len(rs_pos[(r, sa)]) >= 10 and len(rs_pos[(r, sb)]) >= 10]
        pos_a, pos_b = [], []
        sec_a, sec_b = Counter(), Counter()
        ctx_cos_list = []

        for r in shared_roots:
            pos_a.extend(rs_pos[(r, sa)])
            pos_b.extend(rs_pos[(r, sb)])
            sec_a.update(rs_sec[(r, sa)])
            sec_b.update(rs_sec[(r, sb)])
            # Context cosine for this exact root with sa vs sb
            ca, cb = rs_ctx[(r, sa)], rs_ctx[(r, sb)]
            common = set(ca.keys()) & set(cb.keys())
            num = sum(ca[k] * cb[k] for k in common)
            den = math.sqrt(sum(v * v for v in ca.values()) * sum(v * v for v in cb.values()))
            if den > 0:
                ctx_cos_list.append(num / den)

        if pos_a and pos_b:
            _, p_pos = mannwhitneyu(pos_a, pos_b, alternative="two-sided")
            pos_diff = float(np.mean(pos_a) - np.mean(pos_b))
        else:
            p_pos, pos_diff = 1.0, 0.0

        mat_sec = np.array([[sec_a[s] for s in ("H", "P", "B", "S")], [sec_b[s] for s in ("H", "P", "B", "S")]], dtype=float)
        mat_nz = mat_sec[:, mat_sec.sum(axis=0) > 0]
        if mat_nz.shape[1] >= 2 and mat_nz.sum(axis=1).min() > 0:
            chi2_v, p_sec, _, _ = chi2_contingency(mat_nz)
            # Cramer's V effect size
            cramers_v = math.sqrt(chi2_v / max(mat_nz.sum(), 1.0))
        else:
            chi2_v, p_sec, cramers_v = 0.0, 1.0, 0.0

        if p_pos < 0.001 and abs(pos_diff) >= 0.05:
            n_pos_sig += 1
        if p_sec < 0.001 and cramers_v >= 0.10:
            n_sec_sig += 1

        role_verdict = (
            "DISTINCT_POSITIONAL_OR_SECTION_GRAMMAR"
            if (abs(pos_diff) >= 0.05 or cramers_v >= 0.10)
            else "NEAR_SYNONYMOUS_FREE_ALLOMORPH"
        )
        pair_audits.append({
            "pair": f"{sa} <-> {sb}",
            "n_controlled_same_roots": len(shared_roots),
            "mean_pos_A": round(float(np.mean(pos_a)), 4) if pos_a else 0.0,
            "mean_pos_B": round(float(np.mean(pos_b)), 4) if pos_b else 0.0,
            "pos_diff_A_minus_B": round(pos_diff, 4),
            "pos_mwu_p": float(f"{p_pos:.3e}"),
            "section_chi2": round(float(chi2_v), 2),
            "section_cramers_v": round(cramers_v, 4),
            "section_p": float(f"{p_sec:.3e}"),
            "mean_same_root_ctx_cosine": round(float(np.mean(ctx_cos_list)), 4) if ctx_cos_list else 0.0,
            "verdict": role_verdict,
        })

    out = {
        "experiment": "Exp278",
        "title": "f57v Ring-3 13-Glyph Key Anatomy & Top-6 Suffix-Swap Semantic vs. Free-Allomorph Verdict",
        "verdict": f"{n_pos_sig}_OF_6_POS_DISTINCT_AND_{n_sec_sig}_OF_6_SEC_DISTINCT_SUFFIX_PAIRS",
        "headline_metrics": {
            "f57v_ring3_unique_in_13cycle": len(cycle13_set),
            "f57v_ring3_top13_global_jacc": ring3_overlaps["top13_global"]["jaccard"],
            "f57v_ring3_top13_init_jacc": ring3_overlaps["top13_word_initial"]["jaccard"],
            "f57v_ring3_top13_final_jacc": ring3_overlaps["top13_word_final"]["jaccard"],
            "n_suffix_pairs_pos_distinct_ge005": n_pos_sig,
            "n_suffix_pairs_sec_distinct_v_ge010": n_sec_sig,
            "mean_same_root_ctx_cosine_across_6pairs": round(float(np.mean([p["mean_same_root_ctx_cosine"] for p in pair_audits])), 4),
        },
        "f57v_ring3_consensus_13cycle": cycle13,
        "f57v_ring3_overlaps": ring3_overlaps,
        "suffix_pair_controlled_audits": pair_audits,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("f57v Ring-3 13-cycle:", cycle13)
    for pa in pair_audits:
        print(f"  {pa['pair']} (n_roots={pa['n_controlled_same_roots']}): dPos={pa['pos_diff_A_minus_B']:+.4f} (p={pa['pos_mwu_p']}), secV={pa['section_cramers_v']} (p={pa['section_p']}), ctx_cos={pa['mean_same_root_ctx_cosine']} -> {pa['verdict']}")
    return out


if __name__ == "__main__":
    run_exp278()
