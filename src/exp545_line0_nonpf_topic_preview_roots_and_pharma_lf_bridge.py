#!/usr/bin/env python3
"""
Exp545: Line-0 Non-p/f Topic-Preview Root Ranking & Pharma Lf Label Cross-Check.

Prior-check context (src/check_prior_experiments.py):
  - Exp539: Line-0 pure roots preview their own paragraph body above same-folio peers (p=3.67e-8).
  - Exp543: Line-0 Words 1..end p/f words are NOT cosmetic wrappers over own-body words (p=0.209 NULL).
  - Exp517: Pure 68 prose roots overlap 64-69% with diagram labels (@Lf/@Lc/@Lz), unrelated to P0 framing.

Tests on Currier-B/Other prose paragraphs (>= 3 lines, >= 1 same-folio peer):
  1. Separate Line 0 into NON-p/f pure roots vs p/f-bearing tokens' pure roots and test own-body
     cosine preview vs same-folio peer bodies (paired Wilcoxon + blind Odd/Even).
  2. Compute per-root own-body echo lift (own_body_hit_pct - same_folio_peer_hit_pct) for each
     non-p/f Line-0 pure root (n >= 10) and test blind Odd->Even Spearman replication.
  3. Cross-check whether high-preview roots are enriched in Pharma plant-part labels (@Lf)
     vs Zodiac labels (@Lz) via Spearman correlation & top-15 Fisher test.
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
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp545_line0_nonpf_topic_preview_roots_and_pharma_lf_bridge.json"
TOP6 = {"fch", "pch", "pa", "tsh", "ted", "to"}


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def run_exp545() -> dict:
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
    all_prose = []
    lf_roots = Counter()
    lz_roots = Counter()

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        tb = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset) for t in ln.tokens]
        if "P" in lt and len(ln.tokens) >= 2:
            for blks in tb:
                for bi, b in enumerate(blks):
                    tot_blk[b] += 1
                    role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
            all_prose.append((ln, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))

    # Extract Pharma @Lf and Zodiac @Lz pure-68 root counts
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        if "Lf" in lt or "Lz" in lt:
            for t in ln.tokens:
                blks = _split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)
                cands = [b for b in blks if b in roots68]
                if not cands:
                    continue
                rt = cands[-1]
                if "Lf" in lt and ln.section == "P":
                    lf_roots[rt] += 1
                if "Lz" in lt:
                    lz_roots[rt] += 1

    # Build Currier-B / Other prose paragraphs (>= 3 lines)
    paras = []
    cur, cur_fol, cur_ok = [], None, False
    for ln, tb in all_prose:
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        toks = []
        for t, blks in zip(ln.tokens, tb):
            cands = [b for b in blks if b in roots68]
            rt = cands[-1] if cands else ""
            has_pf = ("p" in t.word or "f" in t.word)
            toks.append((t.word, rt, has_pf))
        cur.append(toks)
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    by_folio = defaultdict(list)
    for idx, (fol, _) in enumerate(paras):
        by_folio[fol].append(idx)

    body_cnts = [Counter(rt for ln_ in pl[1:] for _, rt, _ in ln_ if rt) for _, pl in paras]
    body_sets = [set(c.keys()) for c in body_cnts]

    # 1. Non-p/f Line-0 vs p/f-only Line-0 own-body preview
    res_split = {}
    for mode in ("non_pf_line0", "pf_only_line0", "non_pf_excl_top6"):
        own_v, peer_v = [], []
        oe = {"Odd": [], "Even": []}
        for i, (fol, pl) in enumerate(paras):
            peers = [j for j in by_folio[fol] if j != i]
            if not peers:
                continue
            if mode == "non_pf_line0":
                l0c = Counter(rt for _, rt, pf in pl[0] if rt and not pf)
            elif mode == "pf_only_line0":
                l0c = Counter(rt for _, rt, pf in pl[0] if rt and pf)
            else:
                l0c = Counter(rt for _, rt, pf in pl[0] if rt and not pf and rt not in TOP6)
            if not l0c:
                continue
            oc = _cos(l0c, body_cnts[i])
            pc = float(np.mean([_cos(l0c, body_cnts[j]) for j in peers]))
            own_v.append(oc)
            peer_v.append(pc)
            par = "Odd" if _fnum(fol) % 2 == 1 else "Even"
            oe[par].append(oc - pc)
        diffs = np.array(own_v) - np.array(peer_v)
        p_w = float(wilcoxon(diffs, alternative="greater")[1]) if len(diffs) >= 10 else 1.0
        res_split[mode] = {
            "n_paragraphs": len(diffs),
            "own_body_cos": round(float(np.mean(own_v)), 4),
            "same_folio_peer_cos": round(float(np.mean(peer_v)), 4),
            "delta": round(float(np.mean(diffs)), 4),
            "wilcoxon_p": float(f"{p_w:.3e}") if p_w < 1e-4 else round(p_w, 5),
            "odd_delta": round(float(np.mean(oe["Odd"])), 4) if oe["Odd"] else 0.0,
            "even_delta": round(float(np.mean(oe["Even"])), 4) if oe["Even"] else 0.0,
        }

    # 2. Per-root own-body preview lift (non-p/f Line-0 pure roots) + Odd->Even replication
    root_stats = {par: defaultdict(lambda: [0.0, 0.0, 0]) for par in ("All", "Odd", "Even")}
    for i, (fol, pl) in enumerate(paras):
        peers = [j for j in by_folio[fol] if j != i]
        if not peers:
            continue
        par = "Odd" if _fnum(fol) % 2 == 1 else "Even"
        l0_set = set(rt for _, rt, pf in pl[0] if rt and not pf)
        for rt in l0_set:
            own_hit = 1.0 if rt in body_sets[i] else 0.0
            peer_hit = float(np.mean([1.0 if rt in body_sets[j] else 0.0 for j in peers]))
            for k in ("All", par):
                root_stats[k][rt][0] += own_hit
                root_stats[k][rt][1] += peer_hit
                root_stats[k][rt][2] += 1

    ranked_roots = []
    for rt, (oh, ph, cnt) in root_stats["All"].items():
        if cnt < 10:
            continue
        own_pct = 100.0 * oh / cnt
        peer_pct = 100.0 * ph / cnt
        ranked_roots.append({
            "root": rt,
            "is_top6": rt in TOP6,
            "n_l0_paras": cnt,
            "own_body_pct": round(own_pct, 2),
            "peer_body_pct": round(peer_pct, 2),
            "lift_pp": round(own_pct - peer_pct, 2),
            "pharma_lf_count": int(lf_roots[rt]),
            "zodiac_lz_count": int(lz_roots[rt]),
        })
    ranked_roots.sort(key=lambda x: -x["lift_pp"])

    shared_oe = [
        rt for rt in root_stats["Odd"]
        if rt in root_stats["Even"] and root_stats["Odd"][rt][2] >= 5 and root_stats["Even"][rt][2] >= 5
    ]
    odd_lifts = [(root_stats["Odd"][rt][0] - root_stats["Odd"][rt][1]) / root_stats["Odd"][rt][2] for rt in shared_oe]
    even_lifts = [(root_stats["Even"][rt][0] - root_stats["Even"][rt][1]) / root_stats["Even"][rt][2] for rt in shared_oe]
    r_oe, p_oe = spearmanr(odd_lifts, even_lifts) if len(shared_oe) >= 5 else (0.0, 1.0)

    # 3. Cross-check preview lift vs Pharma @Lf & Zodiac @Lz counts
    lifts_all = [x["lift_pp"] for x in ranked_roots]
    lf_all = [x["pharma_lf_count"] for x in ranked_roots]
    lz_all = [x["zodiac_lz_count"] for x in ranked_roots]
    r_lf, p_lf = spearmanr(lifts_all, lf_all) if len(ranked_roots) >= 5 else (0.0, 1.0)
    r_lz, p_lz = spearmanr(lifts_all, lz_all) if len(ranked_roots) >= 5 else (0.0, 1.0)

    top15 = ranked_roots[:15]
    rest = ranked_roots[15:]
    a = sum(1 for x in top15 if x["pharma_lf_count"] > 0)
    b = len(top15) - a
    c = sum(1 for x in rest if x["pharma_lf_count"] > 0)
    d = len(rest) - c
    or_lf, p_lf_f = fisher_exact([[a, b], [c, d]]) if rest else (1.0, 1.0)

    res = {
        "experiment": "Exp545",
        "title": "Line-0 Non-p/f Topic-Preview Root Ranking & Pharma Lf Label Bridge",
        "prior_check": ["Exp517", "Exp533", "Exp539", "Exp543"],
        "line0_pf_vs_nonpf_preview": res_split,
        "per_root_preview_odd_even_replication": {
            "n_shared_roots": len(shared_oe),
            "spearman_r": round(float(r_oe), 4),
            "p_value": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
        },
        "preview_lift_vs_diagram_labels": {
            "n_roots_tested": len(ranked_roots),
            "vs_pharma_lf_spearman_r": round(float(r_lf), 4),
            "vs_pharma_lf_p": round(float(p_lf), 5),
            "vs_zodiac_lz_spearman_r": round(float(r_lz), 4),
            "vs_zodiac_lz_p": round(float(p_lz), 5),
            "top15_in_pharma_lf": f"{a}/{len(top15)} vs rest {c}/{len(rest)}",
            "top15_pharma_lf_fisher_or": round(float(or_lf), 3),
            "top15_pharma_lf_fisher_p": round(float(p_lf_f), 5),
        },
        "top12_preview_roots": ranked_roots[:12],
        "bottom6_preview_roots": ranked_roots[-6:],
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp545()
