#!/usr/bin/env python3
"""
Exp1012 (Layer-4 Pivot Phase 2):
Stars Line-Level Paradigm Code Strings & 1-Slot Minimal Discrimination Pairs.

Research Question:
  In a combinatorial / ledger code (Exp1009 #1 Llullian / #2 Apothecary Ledger), individual lines
  are encoded as sequences of paradigm classes (C1..C6, RARE).
  1. Encoding every Stars body line (length 4..12) as a class string (e.g. C1-C4-C5-C4-C6):
     Do exact class-string formulas repeat MORE than expected under a slot-preserving shuffle null
     (where each position's marginal class distribution is held 100% constant)?
  2. Extracting all 1-Slot Minimal Discrimination Pairs (lines of identical length L >= 4 that share
     L - 1 identical paradigm classes — and separately, 4-grams of exact stems that differ in
     EXACTLY 1 stem slot):
     - What exact minimal switches occur in that single differing slot?
     - Are minimal switches dominated by Within-Class value swaps (C4<->C4, C5<->C5), Cross-Class
       register flips (C4<->C5), or Wrapper-only switches on the identical stem?
     - Do Same-Leaf minimal pairs differ systematically from Cross-Leaf / Cross-Mode pairs?
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def run_exp1012() -> dict:
    print("=== Exp1012 (Layer-4 Pivot Phase 2): Stars Line Code Strings & 1-Slot Minimal Pairs ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))

    stem_to_cls = {}
    for c in r1007["stem_paradigm_classes"]:
        for m in c["members"]:
            stem_to_cls[m] = c["class_id"]
    m1_fols = set(r988["k2_clusters"]["cluster_1_folios"])
    m2_fols = set(r988["k2_clusters"]["cluster_2_folios"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Collect Stars body lines (non-header) with 4..12 tokens
    body_lines = []
    for r in lines:
        if r.locus_class != "P" or r.section != "S" or r.is_para_start_line:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not (4 <= len(ws) <= 12):
            continue
        stems, wraps, clss = [], [], []
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            stems.append(st)
            wraps.append(f"{p}|{s}")
            clss.append(stem_to_cls.get(st, "RARE"))
        mode = "M1" if r.folio in m1_fols else ("M2" if r.folio in m2_fols else "UNK")
        body_lines.append({
            "folio": r.folio, "mode": mode, "len": len(ws),
            "words": ws, "stems": stems, "wraps": wraps, "classes": tuple(clss),
        })

    # 1. Exact Class-String Formula Repetition & Trigram-Class Cohesion vs Slot-Preserving Shuffle Null (200x)
    by_len = defaultdict(list)
    for bl in body_lines:
        by_len[bl["len"]].append(bl["classes"])

    def measure_formula_stats(grouped_seqs):
        n_rep_lines = 0
        tri_c = Counter()
        total_lines = 0
        for L, seqs in grouped_seqs.items():
            total_lines += len(seqs)
            c = Counter(seqs)
            n_rep_lines += sum(v for v in c.values() if v >= 2)
            for s in seqs:
                for i in range(L - 2):
                    tri_c[s[i : i + 3]] += 1
        # Trigram concentration = top-10 class-trigram share
        tot_tri = max(1, sum(tri_c.values()))
        top10_tri = 100.0 * sum(v for _, v in tri_c.most_common(10)) / tot_tri
        # Trigram entropy
        probs = np.array([v / tot_tri for v in tri_c.values()])
        h_tri = float(-np.sum(probs * np.log2(probs)))
        return 100.0 * n_rep_lines / max(1, total_lines), top10_tri, h_tri, tri_c

    obs_rep, obs_top10, obs_htri, obs_tri_c = measure_formula_stats(by_len)
    rng = np.random.default_rng(1012)
    null_reps, null_top10s, null_htris = [], [], []
    for _ in range(200):
        shuf_grouped = {}
        for L, seqs in by_len.items():
            cols = [list(col) for col in zip(*seqs)]
            for col in cols:
                rng.shuffle(col)
            shuf_grouped[L] = list(zip(*cols))
        r_s_, t_s_, h_s_, _ = measure_formula_stats(shuf_grouped)
        null_reps.append(r_s_)
        null_top10s.append(t_s_)
        null_htris.append(h_s_)

    rep_z = (obs_rep - float(np.mean(null_reps))) / max(float(np.std(null_reps)), 1e-6)
    rep_p = (1 + sum(1 for v in null_reps if v >= obs_rep)) / 201.0
    htri_z = (obs_htri - float(np.mean(null_htris))) / max(float(np.std(null_htris)), 1e-6)
    htri_p = (1 + sum(1 for v in null_htris if v <= obs_htri)) / 201.0

    # 2. Exact Stem 3-Gram Minimal Discrimination Pairs (A, X, B) vs (A, Y, B) where X != Y
    # Grouping all Stars body 3-grams by their outer frame (stem_{i-1}, stem_{i+1})!
    frame_to_mids = defaultdict(list)
    for bl in body_lines:
        st, wr, cl = bl["stems"], bl["wraps"], bl["classes"]
        for i in range(1, bl["len"] - 1):
            frame = (st[i - 1], st[i + 1])
            frame_to_mids[frame].append((st[i], wr[i], cl[i], bl["folio"], bl["mode"]))

    same_cls_swaps = 0
    diff_cls_swaps = 0
    swap_class_pairs = Counter()
    stem_swap_pairs = Counter()
    same_leaf_same_cls, same_leaf_diff_cls = 0, 0
    diff_leaf_same_cls, diff_leaf_diff_cls = 0, 0
    same_mode_c4c5, diff_mode_c4c5 = 0, 0
    same_mode_non_c4c5, diff_mode_non_c4c5 = 0, 0

    for frame, occs in frame_to_mids.items():
        if len(occs) < 2 or len(occs) > 40:
            continue
        for a in range(len(occs)):
            s1, w1, c1, f1, m1 = occs[a]
            for b in range(a + 1, len(occs)):
                s2, w2, c2, f2, m2 = occs[b]
                if s1 == s2:
                    continue
                pair_c = tuple(sorted([c1, c2]))
                swap_class_pairs[f"{pair_c[0]}<->{pair_c[1]}"] += 1
                pair_s = tuple(sorted([s1, s2]))
                stem_swap_pairs[f"{pair_s[0]}<->{pair_s[1]}"] += 1
                is_same_c = (c1 == c2)
                if is_same_c:
                    same_cls_swaps += 1
                else:
                    diff_cls_swaps += 1
                if f1 == f2:
                    if is_same_c:
                        same_leaf_same_cls += 1
                    else:
                        same_leaf_diff_cls += 1
                else:
                    if is_same_c:
                        diff_leaf_same_cls += 1
                    else:
                        diff_leaf_diff_cls += 1
                is_c4c5 = (pair_c == ("C4", "C5"))
                if m1 == m2:
                    if is_c4c5:
                        same_mode_c4c5 += 1
                    else:
                        same_mode_non_c4c5 += 1
                else:
                    if is_c4c5:
                        diff_mode_c4c5 += 1
                    else:
                        diff_mode_non_c4c5 += 1

    tot_swaps = max(1, same_cls_swaps + diff_cls_swaps)
    same_cls_pct = 100.0 * same_cls_swaps / tot_swaps
    or_leaf, p_leaf = fisher_exact([[same_leaf_same_cls, same_leaf_diff_cls], [diff_leaf_same_cls, diff_leaf_diff_cls]])
    or_mode_c4c5, p_mode_c4c5 = fisher_exact([[diff_mode_c4c5, diff_mode_non_c4c5], [same_mode_c4c5, same_mode_non_c4c5]])

    # 3. Also test Wrapper-only minimal pairs (same frame (s_{i-1}, s_{i+1}) AND same middle stem s_i, different wrapper!)
    wrap_same_stem_total = 0
    wrap_same_stem_diff_w = 0
    wrap_swap_pairs = Counter()
    for frame, occs in frame_to_mids.items():
        if len(occs) < 2 or len(occs) > 40:
            continue
        for a in range(len(occs)):
            s1, w1, _, _, _ = occs[a]
            for b in range(a + 1, len(occs)):
                s2, w2, _, _, _ = occs[b]
                if s1 == s2:
                    wrap_same_stem_total += 1
                    if w1 != w2:
                        wrap_same_stem_diff_w += 1
                        pw = tuple(sorted([w1, w2]))
                        wrap_swap_pairs[f"{pw[0]} <-> {pw[1]}"] += 1

    print(f"  Stars Body Lines (4..12w): N={len(body_lines)}")
    print(f"  Exact Class-String Repetition: obs={obs_rep:.2f}% vs slot-null={np.mean(null_reps):.2f}% (z={rep_z:+.2f}, p={rep_p:.4f})")
    print(f"  Class-Trigram Entropy: obs={obs_htri:.3f}b vs slot-null={np.mean(null_htris):.3f}b (z={htri_z:+.2f}, p={htri_p:.4f})")
    print(f"  Top-5 Class Trigrams: {[( '-'.join(k), v ) for k, v in obs_tri_c.most_common(5)]}")
    print(f"  1-Slot Frame Minimal Pairs (n={tot_swaps}): Same-Class={same_cls_pct:.1f}% | Top Class Swaps: {swap_class_pairs.most_common(6)}")
    print(f"  Top-8 Exact Stem Minimal Swaps: {stem_swap_pairs.most_common(8)}")
    print(f"  Cross-Mode C4<->C5 Flip Enrichment: DiffMode {100*diff_mode_c4c5/max(1,diff_mode_c4c5+diff_mode_non_c4c5):.1f}% vs SameMode {100*same_mode_c4c5/max(1,same_mode_c4c5+same_mode_non_c4c5):.1f}% (OR={or_mode_c4c5:.2f}, p={p_mode_c4c5:.3e})")
    print(f"  Identical-Frame + Identical-Stem Wrapper Switch Rate: {100*wrap_same_stem_diff_w/max(1,wrap_same_stem_total):.1f}% ({wrap_same_stem_diff_w}/{wrap_same_stem_total})")

    out = {
        "experiment": "Exp1012_Stars_Line_Class_Code_Strings_and_1Slot_Minimal_Discrimination_Pairs",
        "n_stars_body_lines": len(body_lines),
        "class_string_formula_test": {
            "obs_exact_repeat_pct": round(obs_rep, 2),
            "null_exact_repeat_pct": round(float(np.mean(null_reps)), 2),
            "repeat_z": round(rep_z, 2),
            "repeat_p": round(rep_p, 4),
            "obs_trigram_h_bits": round(obs_htri, 4),
            "null_trigram_h_bits": round(float(np.mean(null_htris)), 4),
            "trigram_h_z": round(htri_z, 2),
            "trigram_h_p": round(htri_p, 4),
            "top8_class_trigrams": [{"trigram": "-".join(k), "count": int(v)} for k, v in obs_tri_c.most_common(8)],
        },
        "minimal_1slot_stem_pairs": {
            "n_total_pairs": int(tot_swaps),
            "same_class_pct": round(same_cls_pct, 1),
            "same_leaf_vs_diff_leaf_same_class_or": round(float(or_leaf), 3),
            "same_leaf_vs_diff_leaf_p": float(f"{p_leaf:.3e}"),
            "diff_mode_c4c5_flip_or": round(float(or_mode_c4c5), 3),
            "diff_mode_c4c5_flip_p": float(f"{p_mode_c4c5:.3e}"),
            "top8_class_swaps": [{"pair": k, "count": int(v)} for k, v in swap_class_pairs.most_common(8)],
            "top10_stem_swaps": [{"pair": k, "count": int(v)} for k, v in stem_swap_pairs.most_common(10)],
        },
        "wrapper_only_minimal_switches": {
            "n_same_frame_same_stem_pairs": int(wrap_same_stem_total),
            "wrapper_diff_pct": round(100.0 * wrap_same_stem_diff_w / max(1, wrap_same_stem_total), 1),
            "top8_wrapper_swaps": [{"pair": k, "count": int(v)} for k, v in wrap_swap_pairs.most_common(8)],
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1012_stars_line_class_code_strings_and_1slot_minimal_discrimination_pairs.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1012()
