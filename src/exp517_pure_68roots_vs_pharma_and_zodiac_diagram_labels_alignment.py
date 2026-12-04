#!/usr/bin/env python3
"""
Exp517: Direct Alignment of MS 408's Pure 68 Prose Roots vs Physical Diagram
Labels (Pharma Plants Lf, Pharma Jars Lc, Zodiac Nymphs Lz, Balneo Nymphs Ln)!

Exp515–516 established that the 68 wrapper-stripped pure roots have a robust
Early -> Mid -> Late inline prose order (Odd->Even r=+0.8062).
Here we test WHICH prose zone (Early, Mid, or Late) aligns with physical
diagram labels across all 4 major label classes:
  - Pharma_Lf (plant-part labels)
  - Pharma_Lc (jar/container labels)
  - Zodiac_Lz (zodiac nymph labels)
  - Balneo_Ln (balneo nymph labels)
Tests:
  1. Coverage of each diagram label class by the 68 pure prose roots.
  2. Spearman r between each root's prose line position (mean_pos) and its
     label-to-prose enrichment (log2 ratio) for each label class.
  3. Mann-Whitney U comparing prose line positions of top-labeled vs unlabeled roots!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp517_pure_68roots_vs_pharma_and_zodiac_diagram_labels_alignment.json"


def run_exp517() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    # Pass 1: build top97 & roots68 from prose
    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    prose_lines = []
    label_tokens = defaultdict(list)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        if "P" in lt and len(ln.tokens) >= 3:
            tok_blks = []
            for t in ln.tokens:
                pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
                blks = _split_atomic(pl, pos, cset)
                tok_blks.append(blks)
                for bi, b in enumerate(blks):
                    tot_blk[b] += 1
                    r_lbl = "STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")
                    role_cnt[b][r_lbl] += 1
            prose_lines.append(tok_blks)
        elif ln.section == "P" and "Lf" in lt:
            for t in ln.tokens:
                label_tokens["Pharma_Lf"].append(_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset))
        elif ln.section == "P" and "Lc" in lt:
            for t in ln.tokens:
                label_tokens["Pharma_Lc"].append(_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset))
        elif ln.section == "Z" and "Lz" in lt:
            for t in ln.tokens:
                label_tokens["Zodiac_Lz"].append(_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset))
        elif ln.section == "B" and "Ln" in lt:
            for t in ln.tokens:
                label_tokens["Balneo_Ln"].append(_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = [b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50)]
    roots68_set = set(roots68)

    prose_pos = defaultdict(list)
    prose_cnt = Counter()
    for tok_blks in prose_lines:
        n = len(tok_blks)
        for j, blks in enumerate(tok_blks):
            rel = j / (n - 1)
            cands = [b for b in blks if b in roots68_set]
            if cands:
                rt = cands[-1]
                prose_pos[rt].append(rel)
                prose_cnt[rt] += 1

    prose_mean_pos = {r: float(np.mean(prose_pos[r])) for r in roots68}
    tot_prose_r = sum(prose_cnt.values())

    label_results = {}
    all_label_cnt = Counter()
    all_label_tot = 0

    for cls in ("Pharma_Lf", "Pharma_Lc", "Zodiac_Lz", "Balneo_Ln"):
        toks = label_tokens[cls]
        lcnt = Counter()
        hits = 0
        for blks in toks:
            cands = [b for b in blks if b in roots68_set]
            if cands:
                lcnt[cands[-1]] += 1
                all_label_cnt[cands[-1]] += 1
                hits += 1
        all_label_tot += hits
        cov_pct = 100.0 * hits / max(len(toks), 1)

        # Log2 enrichment of each of the 68 roots in this label class vs prose
        enrich_vec = []
        pos_vec = []
        present_pos, absent_pos = [], []
        top_enriched = []
        for r in roots68:
            p_lbl = (lcnt[r] + 0.5) / (max(hits, 1) + 0.5 * len(roots68))
            p_prs = (prose_cnt[r] + 0.5) / (tot_prose_r + 0.5 * len(roots68))
            le = math.log2(p_lbl / p_prs)
            enrich_vec.append(le)
            pos_vec.append(prose_mean_pos[r])
            if lcnt[r] >= 2:
                present_pos.append(prose_mean_pos[r])
            else:
                absent_pos.append(prose_mean_pos[r])
            if lcnt[r] >= 2:
                top_enriched.append((le, r, int(lcnt[r]), round(prose_mean_pos[r], 3)))

        r_sp, p_sp = spearmanr(pos_vec, enrich_vec)
        mw_p = float(mannwhitneyu(present_pos, absent_pos, alternative="two-sided").pvalue) if (len(present_pos) >= 5 and len(absent_pos) >= 5) else 1.0
        top_enriched.sort(reverse=True)
        label_results[cls] = {
            "n_label_tokens": len(toks),
            "pure68_coverage_pct": round(cov_pct, 2),
            "n_roots_seen_ge2": len(present_pos),
            "mean_prose_pos_present": round(float(np.mean(present_pos)), 4) if present_pos else 0.5,
            "mean_prose_pos_absent": round(float(np.mean(absent_pos)), 4) if absent_pos else 0.5,
            "mw_p_present_vs_absent_pos": float(f"{mw_p:.3e}") if mw_p < 1e-4 else round(mw_p, 5),
            "prose_pos_vs_label_enrichment_r": round(float(r_sp), 4),
            "prose_pos_vs_label_enrichment_p": float(f"{p_sp:.3e}") if p_sp < 1e-4 else round(float(p_sp), 5),
            "top5_enriched_roots": [{"root": r, "log2_enrich": round(le, 2), "count": c, "prose_pos": mp} for le, r, c, mp in top_enriched[:5]],
        }

    # Pooled across all 4 physical label classes
    pool_enrich = []
    pool_pos = []
    for r in roots68:
        p_lbl = (all_label_cnt[r] + 0.5) / (max(all_label_tot, 1) + 0.5 * len(roots68))
        p_prs = (prose_cnt[r] + 0.5) / (tot_prose_r + 0.5 * len(roots68))
        pool_enrich.append(math.log2(p_lbl / p_prs))
        pool_pos.append(prose_mean_pos[r])
    r_pool, p_pool = spearmanr(pool_pos, pool_enrich)

    out = {
        "experiment": "Exp517",
        "pooled_all_4_label_classes": {
            "total_matched_label_tokens": all_label_tot,
            "prose_pos_vs_label_enrichment_r": round(float(r_pool), 4),
            "prose_pos_vs_label_enrichment_p": float(f"{p_pool:.3e}") if p_pool < 1e-4 else round(float(p_pool), 5),
        },
        "by_label_class": label_results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp517 (Pure 68-Root vs Physical Diagram Labels Alignment) saved to {OUT_JSON}")
    print(f"  Pooled 4-class prose_pos vs label_enrichment: r={r_pool:+.4f} (p={p_pool:.3e})")
    for cls, d in label_results.items():
        print(f"    {cls:10s}: cov={d['pure68_coverage_pct']:5.1f}% | pos(seen)={d['mean_prose_pos_present']:.3f} vs abs={d['mean_prose_pos_absent']:.3f} | r={d['prose_pos_vs_label_enrichment_r']:+.4f} (p={d['prose_pos_vs_label_enrichment_p']})")
    return out


if __name__ == "__main__":
    run_exp517()
