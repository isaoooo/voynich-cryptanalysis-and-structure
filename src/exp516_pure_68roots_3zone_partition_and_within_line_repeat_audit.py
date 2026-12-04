#!/usr/bin/env python3
"""
Exp516: Pure 68-Root 3-Zone Line Partition & Within-Line Same-Root Repeat Anatomy!

Exp515 proved that stripping all outer affixes AND all Left-Head / Right-Core
atomic blocks leaves a pure 68-root stream with strong inline position order
(Odd->Even r=+0.8062, p=1.10e-16).
Here we:
  1. Partition the 68 pure roots into 3 inline-position zones:
     Early (<0.44), Mid (0.44-0.56), Late (>=0.56), and test whether Early / Mid / Late
     roots differ in folio specificity (IDF) and burstiness (Fano).
  2. Audit within-line same-root repeats (when the exact same pure root appears >=2
     times in the same physical line): do repeats occur adjacently (d=1 echo/reduplication)
     or separated (d>=2 list/clause framing), compared against a 500x within-line shuffled null?
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import kruskal, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp516_pure_68roots_3zone_partition_and_within_line_repeat_audit.json"


def run_exp516() -> dict:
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
    parsed_lines = []
    all_folios_set = set()
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        all_folios_set.add(ln.folio)
        tok_blks = []
        for t in ln.tokens:
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            blks = _split_atomic(pl, pos, cset)
            tok_blks.append(blks)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                r_lbl = "STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")
                role_cnt[b][r_lbl] += 1
        parsed_lines.append((ln.folio, _fnum(ln.folio) % 2 == 1, tok_blks))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = [b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50)]
    roots68_set = set(roots68)
    all_folios = sorted(all_folios_set)
    n_f = len(all_folios)

    root_pos_all = defaultdict(list)
    root_pos_odd = defaultdict(list)
    root_pos_even = defaultdict(list)
    root_folio = defaultdict(Counter)
    line_seqs = []

    for folio, is_odd, tok_blks in parsed_lines:
        n = len(tok_blks)
        seq = []
        for j, blks in enumerate(tok_blks):
            rel = j / (n - 1)
            cands = [b for b in blks if b in roots68_set]
            if not cands:
                continue
            rt = cands[-1]
            seq.append(rt)
            root_pos_all[rt].append(rel)
            (root_pos_odd if is_odd else root_pos_even)[rt].append(rel)
            root_folio[rt][folio] += 1
        if len(seq) >= 3:
            line_seqs.append(seq)

    # 1. 3-zone partition of the 68 pure roots
    zone_rows = {"Early": [], "Mid": [], "Late": []}
    odd_even_zone_match = 0
    for r in roots68:
        mp = float(np.mean(root_pos_all[r]))
        mpo = float(np.mean(root_pos_odd[r])) if root_pos_odd[r] else 0.5
        mpe = float(np.mean(root_pos_even[r])) if root_pos_even[r] else 0.5
        z_all = "Early" if mp < 0.44 else ("Late" if mp >= 0.56 else "Mid")
        z_o = "Early" if mpo < 0.44 else ("Late" if mpo >= 0.56 else "Mid")
        z_e = "Early" if mpe < 0.44 else ("Late" if mpe >= 0.56 else "Mid")
        if z_o == z_e:
            odd_even_zone_match += 1
        df = len(root_folio[r])
        idf = math.log2(n_f / max(df, 1))
        vals = np.array([root_folio[r].get(f, 0) for f in all_folios], dtype=float)
        fano = float(np.var(vals) / max(float(np.mean(vals)), 1e-9))
        zone_rows[z_all].append({
            "root": r,
            "count": int(len(root_pos_all[r])),
            "mean_pos": round(mp, 4),
            "idf_bits": round(idf, 3),
            "fano": round(fano, 3),
        })

    for z in zone_rows:
        zone_rows[z].sort(key=lambda x: x["count"], reverse=True)

    kw_idf = kruskal(
        [x["idf_bits"] for x in zone_rows["Early"]],
        [x["idf_bits"] for x in zone_rows["Mid"]],
        [x["idf_bits"] for x in zone_rows["Late"]],
    )
    kw_fano = kruskal(
        [x["fano"] for x in zone_rows["Early"]],
        [x["fano"] for x in zone_rows["Mid"]],
        [x["fano"] for x in zone_rows["Late"]],
    )

    # 2. Within-line same-root repeat spacing (adjacent d=1 vs separated d>=2)
    def _repeat_stats(seqs):
        n_adj = 0
        n_sep = 0
        dists = []
        for s in seqs:
            last_idx = {}
            for idx, rt in enumerate(s):
                if rt in last_idx:
                    d = idx - last_idx[rt]
                    dists.append(d)
                    if d == 1:
                        n_adj += 1
                    else:
                        n_sep += 1
                last_idx[rt] = idx
        tot = n_adj + n_sep
        return n_adj, n_sep, (100.0 * n_adj / max(tot, 1)), (float(np.mean(dists)) if dists else 0.0)

    real_adj, real_sep, real_adj_pct, real_mean_d = _repeat_stats(line_seqs)
    rng = np.random.default_rng(516)
    null_adj_pcts = []
    null_mean_ds = []
    for _ in range(300):
        shuf = []
        for s in line_seqs:
            arr = list(s)
            rng.shuffle(arr)
            shuf.append(arr)
        _, _, ap, md = _repeat_stats(shuf)
        null_adj_pcts.append(ap)
        null_mean_ds.append(md)

    null_adj_mean = float(np.mean(null_adj_pcts))
    # Two-sided / directional p for adjacent avoidance or attraction
    p_adj_less = float((1 + sum(1 for x in null_adj_pcts if x <= real_adj_pct)) / (len(null_adj_pcts) + 1))
    p_adj_greater = float((1 + sum(1 for x in null_adj_pcts if x >= real_adj_pct)) / (len(null_adj_pcts) + 1))
    p_adj_two = min(1.0, 2.0 * min(p_adj_less, p_adj_greater))

    out = {
        "experiment": "Exp516",
        "zone_counts": {z: len(zone_rows[z]) for z in ("Early", "Mid", "Late")},
        "odd_even_3zone_exact_agreement_pct": round(100.0 * odd_even_zone_match / len(roots68), 2),
        "zone_top6_examples": {z: [x["root"] for x in zone_rows[z][:6]] for z in ("Early", "Mid", "Late")},
        "zone_idf_and_fano": {
            "Early_mean_idf": round(float(np.mean([x["idf_bits"] for x in zone_rows["Early"]])), 3),
            "Mid_mean_idf": round(float(np.mean([x["idf_bits"] for x in zone_rows["Mid"]])), 3),
            "Late_mean_idf": round(float(np.mean([x["idf_bits"] for x in zone_rows["Late"]])), 3),
            "kruskal_idf_p": round(float(kw_idf.pvalue), 5),
            "Early_mean_fano": round(float(np.mean([x["fano"] for x in zone_rows["Early"]])), 3),
            "Mid_mean_fano": round(float(np.mean([x["fano"] for x in zone_rows["Mid"]])), 3),
            "Late_mean_fano": round(float(np.mean([x["fano"] for x in zone_rows["Late"]])), 3),
            "kruskal_fano_p": round(float(kw_fano.pvalue), 5),
        },
        "within_line_same_root_repeats": {
            "n_adjacent_d1": real_adj,
            "n_separated_d_ge2": real_sep,
            "real_adjacent_pct": round(real_adj_pct, 2),
            "null_adjacent_pct": round(null_adj_mean, 2),
            "adjacent_ratio_real_over_null": round(real_adj_pct / max(null_adj_mean, 1e-9), 3),
            "real_mean_gap": round(real_mean_d, 3),
            "null_mean_gap": round(float(np.mean(null_mean_ds)), 3),
            "perm_p_two_sided_300x": round(p_adj_two, 4),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp516 (Pure 68-Root 3-Zone & Within-Line Repeat Audit) saved to {OUT_JSON}")
    print(f"  Zones: {out['zone_counts']} | Odd->Even 3-zone match: {out['odd_even_3zone_exact_agreement_pct']}%")
    print(f"  Examples: {out['zone_top6_examples']}")
    rep = out["within_line_same_root_repeats"]
    print(f"  Within-line repeats: adj={rep['real_adjacent_pct']}% vs null={rep['null_adjacent_pct']}% ({rep['adjacent_ratio_real_over_null']}x, p={rep['perm_p_two_sided_300x']})")
    return out


if __name__ == "__main__":
    run_exp516()
