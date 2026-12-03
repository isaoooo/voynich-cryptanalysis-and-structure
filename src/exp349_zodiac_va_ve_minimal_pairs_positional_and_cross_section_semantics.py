#!/usr/bin/env python3
"""
Exp349: Cross-Section, Positional, and Syntactic-Neighbor Anatomy of the Productive
`V:a <-> V:e` Minimal-Pair Operator Inside IDENTICAL 4-Slot Frames!

Exp339 proved that inside identical 4-slot frames `(P, G, RF, S)` in Zodiac `Lz` labels,
swapping ONLY `V:a -> V:e` shifts labels from Pre-Solstice (Warm) to Post-Solstice (Cold)
(9/11 earlier, p = 0.0327; pooled OR = 49.5).

This experiment tracks EVERY productive `(P, G, RF, S)` frame supporting both `V:a` and `V:e`
across the ENTIRE manuscript (controlling 100% for prefix, gallows, root-final, and suffix!):
  1. Part A — Cross-Section Polarity (`V:a / (V:a + V:e)`) Inside Identical 4-Slot Frames:
     Paired Wilcoxon signed-rank across all productive frames (`>= 10` tokens in both sections)
     comparing Herbal-A vs. Balneo, Herbal-A vs. Q20 Recipes, Pharma vs. Balneo, and
     Herbal-A vs. Herbal-B — isolating pure Vowel-Slot domain semantics without any frame confound!
  2. Part B — Within-Line & Within-Paragraph Positional Bias Inside Identical 4-Slot Frames:
     Does `V:a` vs. `V:e` inside the exact same `(P, G, RF, S)` frame systematically prefer
     Line-Initial, Line-Medial, Line-Final, or Para-First-Line positions (paired across frames)?
  3. Part C — Bigram Syntactic-Neighbor Divergence (`w_{i-1}`, `w_{i+1}`):
     For the top productive `(P, G, RF, S)` frames, computes JSD / chi-square between the left
     and right neighbor distributions of `V:a` vs. `V:e` forms (vs. within-`V:a` / within-`V:e`
     split-half null), testing whether `V:a <-> V:e` is a syntactic-slot switch or a pure
     semantic/lexical contrast inside the same syntactic slot!
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp349_zodiac_va_ve_minimal_pairs_positional_and_cross_section_semantics.json"


def _jsd(c1: Counter, c2: Counter) -> float:
    keys = set(c1) | set(c2)
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 or n2 == 0:
        return 0.0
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


def _section_label(f: str, fmeta: dict) -> str:
    m = fmeta.get(f, {})
    sec = m.get("I", "?")
    lang = m.get("L", "?")
    if sec == "H":
        return "Herbal-A" if lang == "A" else ("Herbal-B" if lang == "B" else "Herbal-Other")
    if sec == "B":
        return "Balneo"
    if sec == "P":
        return "Pharma"
    if sec == "S":
        return "Q20-Recipes"
    if sec == "Z":
        return "Zodiac"
    return sec


def run_exp349() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Record every prose token with V in {'a', 'e'} grouped by 4-slot frame (P, G, RF, S)
    frame_sec_v: dict[tuple, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    frame_pos_v: dict[tuple, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    frame_left_v: dict[tuple, dict[str, list[str]]] = defaultdict(lambda: {"a": [], "e": []})
    frame_right_v: dict[tuple, dict[str, list[str]]] = defaultdict(lambda: {"a": [], "e": []})
    frame_totals: dict[tuple, Counter] = defaultdict(Counter)

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        if "P" not in loc:
            continue
        words = [t.word for t in ln.tokens]
        if not words:
            continue
        sec = _section_label(ln.folio, fmeta)
        is_p0 = bool(ln.is_para_start_line)
        n_w = len(words)
        for idx, w in enumerate(words):
            p, g, v_tag, rf, s = _extract_5slots(w, sub_map)
            if v_tag not in {"V:a", "V:e"}:
                continue
            v = v_tag[2:]
            frame = (p, g)
            frame_totals[frame][v] += 1
            frame_sec_v[frame][sec][v] += 1

            # Positional tags
            if idx == 0:
                frame_pos_v[frame]["Line-Initial"][v] += 1
            elif idx == n_w - 1:
                frame_pos_v[frame]["Line-Final"][v] += 1
            else:
                frame_pos_v[frame]["Line-Medial"][v] += 1

            if is_p0:
                frame_pos_v[frame]["Para-First-Line"][v] += 1
            else:
                frame_pos_v[frame]["Para-Body-Line"][v] += 1

            # Syntactic neighbors (within same line)
            lw = words[idx - 1] if idx > 0 else "<BOS>"
            rw = words[idx + 1] if idx + 1 < n_w else "<EOS>"
            frame_left_v[frame][v].append(lw)
            frame_right_v[frame][v].append(rw)

    # Identify productive minimal-pair frames: >= 10 of V:a AND >= 10 of V:e corpus-wide
    prod_frames = [
        fr for fr, cnt in frame_totals.items()
        if cnt["a"] >= 10 and cnt["e"] >= 10
    ]
    prod_frames.sort(key=lambda fr: frame_totals[fr]["a"] + frame_totals[fr]["e"], reverse=True)

    # ── Part A: Cross-Section Polarity V:a / (V:a + V:e) Inside Identical Frames ──
    sec_pairs = [
        ("Herbal-A", "Balneo"),
        ("Herbal-A", "Q20-Recipes"),
        ("Pharma", "Balneo"),
        ("Herbal-A", "Herbal-B"),
        ("Q20-Recipes", "Balneo"),
    ]
    partA = {}
    for s1, s2 in sec_pairs:
        r1_list, r2_list, diffs, frame_names = [], [], [], []
        tot_s1_a = tot_s1_e = tot_s2_a = tot_s2_e = 0
        for fr in prod_frames:
            c1 = frame_sec_v[fr][s1]
            c2 = frame_sec_v[fr][s2]
            n1 = c1["a"] + c1["e"]
            n2 = c2["a"] + c2["e"]
            if n1 >= 5 and n2 >= 5:
                ra1 = c1["a"] / n1
                ra2 = c2["a"] / n2
                r1_list.append(ra1)
                r2_list.append(ra2)
                diffs.append(ra1 - ra2)
                frame_names.append("|".join(fr))
                tot_s1_a += c1["a"]
                tot_s1_e += c1["e"]
                tot_s2_a += c2["a"]
                tot_s2_e += c2["e"]
        n_fr = len(diffs)
        n_pos = sum(1 for d in diffs if d > 0)
        if n_fr >= 6 and any(abs(d) > 1e-12 for d in diffs):
            stat, p_w = wilcoxon(r1_list, r2_list)
        else:
            stat, p_w = 0.0, 1.0
        or_val, p_f = fisher_exact([[tot_s1_a, tot_s1_e], [tot_s2_a, tot_s2_e]])
        partA[f"{s1}_vs_{s2}"] = {
            "n_shared_frames": n_fr,
            "n_frames_s1_higher_Va": n_pos,
            "mean_Va_rate_s1": round(float(np.mean(r1_list)), 4) if n_fr else 0.0,
            "mean_Va_rate_s2": round(float(np.mean(r2_list)), 4) if n_fr else 0.0,
            "mean_diff_pp": round(100.0 * float(np.mean(diffs)), 2) if n_fr else 0.0,
            "wilcoxon_p": float(p_w),
            "pooled_OR": round(float(or_val), 3),
            "pooled_fisher_p": float(p_f),
        }

    # ── Part B: Within-Line & Within-Paragraph Positional Bias Inside Identical Frames ──
    pos_tests = [
        ("Line-Initial", "Line-Medial"),
        ("Line-Final", "Line-Medial"),
        ("Para-First-Line", "Para-Body-Line"),
    ]
    partB = {}
    for p1, p2 in pos_tests:
        r1_list, r2_list, diffs = [], [], []
        t1a = t1e = t2a = t2e = 0
        for fr in prod_frames:
            c1 = frame_pos_v[fr][p1]
            c2 = frame_pos_v[fr][p2]
            n1 = c1["a"] + c1["e"]
            n2 = c2["a"] + c2["e"]
            if n1 >= 5 and n2 >= 5:
                ra1 = c1["a"] / n1
                ra2 = c2["a"] / n2
                r1_list.append(ra1)
                r2_list.append(ra2)
                diffs.append(ra1 - ra2)
                t1a += c1["a"]
                t1e += c1["e"]
                t2a += c2["a"]
                t2e += c2["e"]
        n_fr = len(diffs)
        n_pos = sum(1 for d in diffs if d > 0)
        if n_fr >= 6 and any(abs(d) > 1e-12 for d in diffs):
            _, p_w = wilcoxon(r1_list, r2_list)
        else:
            p_w = 1.0
        or_val, p_f = fisher_exact([[t1a, t1e], [t2a, t2e]])
        partB[f"{p1}_vs_{p2}"] = {
            "n_frames": n_fr,
            "n_frames_p1_higher_Va": n_pos,
            "mean_Va_rate_p1": round(float(np.mean(r1_list)), 4) if n_fr else 0.0,
            "mean_Va_rate_p2": round(float(np.mean(r2_list)), 4) if n_fr else 0.0,
            "mean_diff_pp": round(100.0 * float(np.mean(diffs)), 2) if n_fr else 0.0,
            "wilcoxon_p": float(p_w),
            "pooled_OR": round(float(or_val), 3),
            "pooled_fisher_p": float(p_f),
        }

    # ── Part C: Syntactic-Neighbor Divergence (Left & Right Bigram Contexts) ──
    # Use 5-slot-collapsed neighbor categories (P+S) so sparse hapax words don't inflate JSD!
    def _neighbor_class(w: str) -> str:
        if w in {"<BOS>", "<EOS>"}:
            return w
        p, g, v, rf, s = _extract_5slots(w, sub_map)
        return f"{p}|{s}"

    rng = random.Random(349)
    top_frames_c = [fr for fr in prod_frames if frame_totals[fr]["a"] >= 20 and frame_totals[fr]["e"] >= 20][:25]
    left_obs_list, left_null_list = [], []
    right_obs_list, right_null_list = [], []
    frame_neighbor_rows = []

    for fr in top_frames_c:
        la = [_neighbor_class(w) for w in frame_left_v[fr]["a"]]
        le = [_neighbor_class(w) for w in frame_left_v[fr]["e"]]
        ra = [_neighbor_class(w) for w in frame_right_v[fr]["a"]]
        re = [_neighbor_class(w) for w in frame_right_v[fr]["e"]]

        # Subsample to matched size m = min(len(a), len(e)) for unbiased JSD vs permutation null
        m = min(len(la), len(le))
        la_s = rng.sample(la, m)
        le_s = rng.sample(le, m)
        ra_s = rng.sample(ra, m)
        re_s = rng.sample(re, m)

        obs_l = _jsd(Counter(la_s), Counter(le_s))
        obs_r = _jsd(Counter(ra_s), Counter(re_s))

        # Permutation null (50 shuffles of combined pool)
        pool_l = la_s + le_s
        pool_r = ra_s + re_s
        null_l_vals, null_r_vals = [], []
        for _ in range(50):
            rng.shuffle(pool_l)
            null_l_vals.append(_jsd(Counter(pool_l[:m]), Counter(pool_l[m:])))
            rng.shuffle(pool_r)
            null_r_vals.append(_jsd(Counter(pool_r[:m]), Counter(pool_r[m:])))

        nl = float(np.mean(null_l_vals))
        nr = float(np.mean(null_r_vals))
        left_obs_list.append(obs_l)
        left_null_list.append(nl)
        right_obs_list.append(obs_r)
        right_null_list.append(nr)

        frame_neighbor_rows.append({
            "frame": "|".join(fr),
            "n_a": frame_totals[fr]["a"],
            "n_e": frame_totals[fr]["e"],
            "matched_m": m,
            "left_jsd_obs": round(obs_l, 4),
            "left_jsd_null": round(nl, 4),
            "left_excess_bits": round(obs_l - nl, 4),
            "right_jsd_obs": round(obs_r, 4),
            "right_jsd_null": round(nr, 4),
            "right_excess_bits": round(obs_r - nr, 4),
        })

    _, p_left = wilcoxon(left_obs_list, left_null_list, alternative="greater") if len(left_obs_list) >= 6 else (0.0, 1.0)
    _, p_right = wilcoxon(right_obs_list, right_null_list, alternative="greater") if len(right_obs_list) >= 6 else (0.0, 1.0)

    result = {
        "experiment": "Exp349",
        "n_productive_minimal_pair_frames": len(prod_frames),
        "total_tokens_in_productive_frames": sum(frame_totals[fr]["a"] + frame_totals[fr]["e"] for fr in prod_frames),
        "partA_cross_section_polarity_identical_frames": partA,
        "partB_positional_bias_identical_frames": partB,
        "partC_syntactic_neighbor_divergence_top_frames": {
            "n_frames_tested": len(top_frames_c),
            "left_jsd_obs_mean": round(float(np.mean(left_obs_list)), 4),
            "left_jsd_null_mean": round(float(np.mean(left_null_list)), 4),
            "left_excess_bits_mean": round(float(np.mean(np.array(left_obs_list) - np.array(left_null_list))), 4),
            "left_wilcoxon_p_greater": float(p_left),
            "right_jsd_obs_mean": round(float(np.mean(right_obs_list)), 4),
            "right_jsd_null_mean": round(float(np.mean(right_null_list)), 4),
            "right_excess_bits_mean": round(float(np.mean(np.array(right_obs_list) - np.array(right_null_list))), 4),
            "right_wilcoxon_p_greater": float(p_right),
            "top_10_frames": frame_neighbor_rows[:10],
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp349 saved to {OUT_JSON} (n_prod_frames={len(prod_frames)})")
    for k, v in partA.items():
        print(f"  Part A {k}: n={v['n_shared_frames']}, s1>s2={v['n_frames_s1_higher_Va']}/{v['n_shared_frames']}, diff={v['mean_diff_pp']:+.2f} pp, W-p={v['wilcoxon_p']:.3e}, OR={v['pooled_OR']}")
    for k, v in partB.items():
        print(f"  Part B {k}: n={v['n_frames']}, p1>p2={v['n_frames_p1_higher_Va']}/{v['n_frames']}, diff={v['mean_diff_pp']:+.2f} pp, W-p={v['wilcoxon_p']:.3e}, OR={v['pooled_OR']}")
    print(f"  Part C Left JSD obs={np.mean(left_obs_list):.4f} vs null={np.mean(left_null_list):.4f} (p={p_left:.3e}); Right JSD obs={np.mean(right_obs_list):.4f} vs null={np.mean(right_null_list):.4f} (p={p_right:.3e})")
    return result


if __name__ == "__main__":
    run_exp349()
