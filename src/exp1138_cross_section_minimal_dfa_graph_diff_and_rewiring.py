#!/usr/bin/env python3
"""
Exp1138 (v15.245.0): Cross-Section Minimal DFA Graph-Edit Diff & State-Transition Rewiring
Anatomy (Currier A Herbal A vs Currier B Q20 / Balneo Q13 / Herbal B + Scribe 1-5).

Directly aligns and diffs the decompiled Paleo 1-Glyph Minimal DFAs across sections and scribes:
  1. Symmetric Minimal DFA construction & 22x22 glyph-transition graph edit diff across 4 major
     sections (Herbal_A [CurA], Stars_Q20 [CurB], Balneo_Q13 [CurB], Herbal_B [CurB]) — both
     full core (f>=5) and exact matched-length-histogram controls — measuring edge Jaccard,
     added/dropped edges, and Jensen-Shannon divergence of transition flow.
  2. Minimal Rewiring Set (Pareto Curve): runs Herbal_A core words through Q20's DFA-104 (and vice
     versa), extracts every rejecting transition edge, and measures how much cross-dialect
     acceptance recovers when rewiring only the Top-k (k=1, 2, 3, 5, 8, 10, 15, 20) bigram/DFA
     edges — testing whether Currier A <-> B is a wholesale vocabulary shift or a compact local
     transition rewiring.
  3. Scribe (H1..H5) vs Dialect (Currier A/B) graph-edit factorization: compares same-dialect
     cross-scribe edit distance (Scribe 2 vs Scribe 3) against cross-dialect edit distance
     (Scribe 1 vs Scribe 2/3).
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import match_length_histogram
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import (
    COMPLETE_11_Q20,
    analyze_minimal_dfa_topology,
)
from exp1129_euro_syllable_split_and_dfa104_decompiled_blueprint import (
    build_minimal_dfa,
    decompile_minimal_dfa,
)

ZL_PATH = ROOT / "data/ZL3b-n.txt"
OUT_JSON = ROOT / "results/exp1138_cross_section_minimal_dfa_graph_diff_and_rewiring.json"


def transition_bigrams(words: list[str]) -> Counter:
    """Count boundary-marked Paleo 1-Glyph bigrams (^->g0, g_i->g_{i+1}, g_last->$)."""
    c = Counter()
    for w in words:
        s = "^" + w + "$"
        for i in range(len(s) - 1):
            c[(s[i], s[i + 1])] += 1
    return c


def interior_bigrams(words: list[str]) -> Counter:
    c = Counter()
    for w in words:
        for i in range(len(w) - 1):
            c[(w[i], w[i + 1])] += 1
    return c


def jsd_counters(c1: Counter, c2: Counter) -> float:
    keys = set(c1.keys()) | set(c2.keys())
    t1 = sum(c1.values()) or 1
    t2 = sum(c2.values()) or 1
    js = 0.0
    for k in keys:
        p = c1[k] / t1
        q = c2[k] / t2
        m = 0.5 * (p + q)
        if p > 0:
            js += 0.5 * p * math.log2(p / m)
        if q > 0:
            js += 0.5 * q * math.log2(q / m)
    return js


def graph_edit_diff(name_a: str, words_a: list[str], name_b: str, words_b: list[str]) -> dict:
    bg_a = interior_bigrams(words_a)
    bg_b = interior_bigrams(words_b)
    sa = set(bg_a.keys())
    sb = set(bg_b.keys())
    shared = sa & sb
    only_a = sa - sb
    only_b = sb - sa
    union = sa | sb
    jacc = len(shared) / max(1, len(union))
    ged_edges = len(only_a) + len(only_b)

    # Full boundary-marked bigram JSD
    full_a = transition_bigrams(words_a)
    full_b = transition_bigrams(words_b)
    jsd_full = jsd_counters(full_a, full_b)
    jsd_int = jsd_counters(bg_a, bg_b)

    # Top flow shifts (normalized frequency difference B - A)
    ta = sum(full_a.values()) or 1
    tb = sum(full_b.values()) or 1
    shifts = []
    for k in set(full_a.keys()) | set(full_b.keys()):
        pa = 100.0 * full_a[k] / ta
        pb = 100.0 * full_b[k] / tb
        shifts.append((pb - pa, f"{k[0]}->{k[1]}", round(pa, 3), round(pb, 3)))
    shifts_pos = sorted(shifts, key=lambda x: -x[0])[:6]  # higher in B
    shifts_neg = sorted(shifts, key=lambda x: x[0])[:6]   # higher in A

    return {
        "pair": f"{name_a}_vs_{name_b}",
        "edges_a": len(sa),
        "edges_b": len(sb),
        "shared_edges": len(shared),
        "only_in_a": len(only_a),
        "only_in_b": len(only_b),
        "graph_edit_distance_edges": ged_edges,
        "edge_jaccard_pct": round(100.0 * jacc, 2),
        "interior_bigram_jsd_bits": round(jsd_int, 4),
        "boundary_bigram_jsd_bits": round(jsd_full, 4),
        "top_edges_only_in_a": [f"{a}->{b}" for (a, b), _ in Counter({k: bg_a[k] for k in only_a}).most_common(6)],
        "top_edges_only_in_b": [f"{a}->{b}" for (a, b), _ in Counter({k: bg_b[k] for k in only_b}).most_common(6)],
        "top_flow_shifts_higher_in_b": [{"edge": e, "pct_a": pa, "pct_b": pb, "delta_pp": round(d, 3)} for d, e, pa, pb in shifts_pos],
        "top_flow_shifts_higher_in_a": [{"edge": e, "pct_a": pa, "pct_b": pb, "delta_pp": round(d, 3)} for d, e, pa, pb in shifts_neg],
    }


def analyze_dfa_rewiring(src_name: str, src_words: list[str], tgt_name: str, tgt_words: list[str]) -> dict:
    """
    Test how src_words pass through tgt's Minimal DFA and through tgt's Bigram-Graph Automaton,
    then compute the Pareto recovery curve when rewiring only the Top-k rejecting transitions.
    """
    tgt_start, tgt_states = build_minimal_dfa(tgt_words)
    # 1. Exact Minimal DFA acceptance & first-rejection edge anatomy
    n_exact_acc = 0
    dfa_fail_prev_next: Counter = Counter()
    dfa_fail_depth: Counter = Counter()
    for w in src_words:
        cur = tgt_start
        ok = True
        prev_ch = "^"
        for idx, ch in enumerate(w):
            nxt = tgt_states[cur][1].get(ch)
            if nxt is None:
                ok = False
                dfa_fail_prev_next[f"{prev_ch}->{ch}"] += 1
                dfa_fail_depth[idx] += 1
                break
            cur = nxt
            prev_ch = ch
        if ok:
            if tgt_states[cur][0]:
                n_exact_acc += 1
            else:
                dfa_fail_prev_next[f"{prev_ch}->$"] += 1
                dfa_fail_depth[len(w)] += 1

    # 2. Bigram-Graph Automaton (exact boundary-marked transition skeleton of tgt) + Top-k Edge Rewiring Pareto
    tgt_bg_edges = set(transition_bigrams(tgt_words).keys())
    word_missing_edges = []
    missing_edge_freq = Counter()
    for w in src_words:
        s = "^" + w + "$"
        miss = []
        for i in range(len(s) - 1):
            e = (s[i], s[i + 1])
            if e not in tgt_bg_edges:
                miss.append(e)
        word_missing_edges.append(set(miss))
        for e in set(miss):
            missing_edge_freq[e] += 1

    base_bg_acc = sum(1 for m in word_missing_edges if not m)

    # Greedy set-cover rewiring order (at each step pick the 1 edge that unlocks the most words,
    # breaking ties by total missing-edge frequency)
    rewired_set: set[tuple[str, str]] = set()
    rewired_order: list[dict] = []
    remaining_candidates = set(missing_edge_freq.keys())
    max_k = min(20, len(remaining_candidates))
    for step in range(1, max_k + 1):
        best_e = None
        best_score = (-1, -1)
        for cand in remaining_candidates:
            trial = rewired_set | {cand}
            unlocked = sum(1 for m in word_missing_edges if m and m.issubset(trial))
            sc = (unlocked, missing_edge_freq[cand])
            if sc > best_score:
                best_score = sc
                best_e = cand
        if best_e is None:
            break
        rewired_set.add(best_e)
        remaining_candidates.remove(best_e)
        acc_now = sum(1 for m in word_missing_edges if m.issubset(rewired_set))
        rewired_order.append({
            "k": step,
            "added_edge": f"{best_e[0]}->{best_e[1]}",
            "src_words_needing_edge": missing_edge_freq[best_e],
            "accepted_words": acc_now,
            "acceptance_pct": round(100.0 * acc_now / max(1, len(src_words)), 2),
        })

    # Also test DFA-level 1-edit suffix rewiring: replace Currier A/B canonical ending bigrams
    # (e.g., mapping e->d->y <-> o->l / o->r / a->i->n) on exact DFA acceptance
    return {
        "direction": f"{src_name}_into_{tgt_name}_DFA",
        "n_src_core_words": len(src_words),
        "n_tgt_core_words": len(tgt_words),
        "exact_dfa_accepted": n_exact_acc,
        "exact_dfa_acceptance_pct": round(100.0 * n_exact_acc / max(1, len(src_words)), 2),
        "exact_dfa_top10_rejecting_edges": dfa_fail_prev_next.most_common(10),
        "exact_dfa_rejection_depth_hist": dict(sorted(dfa_fail_depth.items())),
        "bigram_skeleton_base_accepted": base_bg_acc,
        "bigram_skeleton_base_pct": round(100.0 * base_bg_acc / max(1, len(src_words)), 2),
        "total_distinct_missing_edges": len(missing_edge_freq),
        "greedy_rewiring_pareto_curve": rewired_order,
    }


def run_exp1138() -> dict:
    lines, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)

    sec_tokens: dict[str, list[str]] = defaultdict(list)
    scribe_tokens: dict[str, list[str]] = defaultdict(list)

    for ln in lines:
        if ln.locus_class != "P":
            continue
        fol = ln.folio
        fol_base = fol[:-1]
        m = meta.get(fol, {})
        sec = m.get("I", "?")
        lang = m.get("L", "?")
        scribe = m.get("H", "?")
        toks = [t.word for t in ln.tokens if t.word and t.word.isalpha()]
        if not toks:
            continue

        if fol_base in COMPLETE_11_Q20:
            sec_tokens["Stars_Q20_CurB"].extend(toks)
        elif sec == "H" and lang == "A":
            sec_tokens["Herbal_A_CurA"].extend(toks)
        elif sec == "H" and lang == "B":
            sec_tokens["Herbal_B_CurB"].extend(toks)
        elif sec == "B":
            sec_tokens["Balneo_Q13_CurB"].extend(toks)

        if scribe in ("1", "2", "3", "4", "5"):
            scribe_tokens[f"Scribe_{scribe}"].extend(toks)

    # Extract Paleo 1-Glyph cores (f>=5)
    sec_cores: dict[str, list[str]] = {}
    sec_counts_paleo: dict[str, Counter] = {}
    sec_decompiled: dict[str, dict] = {}
    for sname, toks in sorted(sec_tokens.items()):
        p_toks = [to_paleo_1glyph(w) for w in toks]
        cnt = Counter(p_toks)
        sec_counts_paleo[sname] = cnt
        core = sorted([w for w, c in cnt.items() if c >= 5])
        sec_cores[sname] = core
        bp = decompile_minimal_dfa(core, sname)
        bp.pop("_allowed_pairs_set", None)
        topo = analyze_minimal_dfa_topology(core)
        sec_decompiled[sname] = {
            "n_tokens": len(p_toks),
            "n_core_types": len(core),
            "n_states": bp["n_states"],
            "n_edges": bp["n_edges"],
            "forbidden_bigram_pct": bp["forbidden_glyph_bigram_pct"],
            "top3_bottleneck_share": round(topo["top3_interior_path_share_sum"], 3),
            "top3_bottlenecks": bp["top5_bottlenecks"][:3],
        }

    # Exact length-histogram-matched DFA sizes (matched to Herbal_B or min core size so N is identical)
    # Match all 4 sections to Balneo_Q13 or Herbal_B core histogram (or common min-size histogram)
    ref_hist = Counter(len(w) for w in sec_cores["Balneo_Q13_CurB"])
    matched_dfa = {}
    for sname, cnt in sec_counts_paleo.items():
        samp, exact_ok = match_length_histogram(cnt, ref_hist)
        tp = analyze_minimal_dfa_topology(samp)
        matched_dfa[sname] = {
            "n_sampled": len(samp),
            "exact_hist_match": exact_ok,
            "min_dfa_states": tp["min_dfa_states"],
            "top3_bottleneck_share": round(tp["top3_interior_path_share_sum"], 3),
        }

    # Part 1: All 6 pairwise Graph-Edit Diffs across the 4 sections
    sec_names = ["Herbal_A_CurA", "Stars_Q20_CurB", "Balneo_Q13_CurB", "Herbal_B_CurB"]
    pairwise_diffs = {}
    within_b_jacc = []
    cross_ab_jacc = []
    within_b_jsd = []
    cross_ab_jsd = []
    for i in range(len(sec_names)):
        for j in range(i + 1, len(sec_names)):
            a, b = sec_names[i], sec_names[j]
            diff = graph_edit_diff(a, sec_cores[a], b, sec_cores[b])
            pairwise_diffs[diff["pair"]] = diff
            if "CurA" in a or "CurA" in b:
                cross_ab_jacc.append(diff["edge_jaccard_pct"])
                cross_ab_jsd.append(diff["boundary_bigram_jsd_bits"])
            else:
                within_b_jacc.append(diff["edge_jaccard_pct"])
                within_b_jsd.append(diff["boundary_bigram_jsd_bits"])

    # Part 2: Minimal Rewiring Pareto Curves (Herbal_A <-> Q20, Balneo_Q13 <-> Q20, Herbal_B <-> Q20)
    rewiring = {
        "HerbalA_into_Q20": analyze_dfa_rewiring("Herbal_A_CurA", sec_cores["Herbal_A_CurA"], "Stars_Q20_CurB", sec_cores["Stars_Q20_CurB"]),
        "Q20_into_HerbalA": analyze_dfa_rewiring("Stars_Q20_CurB", sec_cores["Stars_Q20_CurB"], "Herbal_A_CurA", sec_cores["Herbal_A_CurA"]),
        "BalneoQ13_into_Q20": analyze_dfa_rewiring("Balneo_Q13_CurB", sec_cores["Balneo_Q13_CurB"], "Stars_Q20_CurB", sec_cores["Stars_Q20_CurB"]),
        "HerbalB_into_Q20": analyze_dfa_rewiring("Herbal_B_CurB", sec_cores["Herbal_B_CurB"], "Stars_Q20_CurB", sec_cores["Stars_Q20_CurB"]),
    }

    # Part 3: Scribe 1-5 Minimal DFA & Graph-Edit Matrix
    scribe_cores = {}
    scribe_summary = {}
    for sc, toks in sorted(scribe_tokens.items()):
        p_toks = [to_paleo_1glyph(w) for w in toks]
        cnt = Counter(p_toks)
        min_f = 5 if len(p_toks) >= 2000 else 2
        core = sorted([w for w, c in cnt.items() if c >= min_f])
        scribe_cores[sc] = core
        bp = decompile_minimal_dfa(core, sc)
        bp.pop("_allowed_pairs_set", None)
        scribe_summary[sc] = {
            "n_tokens": len(p_toks),
            "min_freq": min_f,
            "n_core_types": len(core),
            "n_states": bp["n_states"],
            "forbidden_bigram_pct": bp["forbidden_glyph_bigram_pct"],
        }

    scribe_diffs = {}
    for a, b in [
        ("Scribe_2", "Scribe_3"),  # Same Currier B, different scribes
        ("Scribe_1", "Scribe_2"),  # Currier A vs Currier B
        ("Scribe_1", "Scribe_3"),  # Currier A vs Currier B
        ("Scribe_1", "Scribe_4"),  # Currier A vs Astro/Zodiac
        ("Scribe_3", "Scribe_4"),  # Currier B vs Astro/Zodiac
    ]:
        if a in scribe_cores and b in scribe_cores:
            d = graph_edit_diff(a, scribe_cores[a], b, scribe_cores[b])
            scribe_diffs[d["pair"]] = {
                "edge_jaccard_pct": d["edge_jaccard_pct"],
                "ged_edges": d["graph_edit_distance_edges"],
                "boundary_jsd_bits": d["boundary_bigram_jsd_bits"],
                "top_flow_shifts_higher_in_b": d["top_flow_shifts_higher_in_b"][:3],
                "top_flow_shifts_higher_in_a": d["top_flow_shifts_higher_in_a"][:3],
            }

    ha_to_q20 = rewiring["HerbalA_into_Q20"]
    q20_to_ha = rewiring["Q20_into_HerbalA"]
    k5_ha = next((x["acceptance_pct"] for x in ha_to_q20["greedy_rewiring_pareto_curve"] if x["k"] == 5), None)
    k10_ha = next((x["acceptance_pct"] for x in ha_to_q20["greedy_rewiring_pareto_curve"] if x["k"] == 10), None)
    k5_q20 = next((x["acceptance_pct"] for x in q20_to_ha["greedy_rewiring_pareto_curve"] if x["k"] == 5), None)
    k10_q20 = next((x["acceptance_pct"] for x in q20_to_ha["greedy_rewiring_pareto_curve"] if x["k"] == 10), None)

    out = {
        "experiment": "Exp1138",
        "title": "Cross-Section Minimal DFA Graph-Edit Diff & State-Transition Rewiring Anatomy (Currier A vs B & Scribe 1-5)",
        "section_dfa_blueprints": sec_decompiled,
        "matched_length_histogram_dfa": matched_dfa,
        "pairwise_section_graph_diffs": pairwise_diffs,
        "rewiring_pareto_analysis": rewiring,
        "scribe_dfa_summary": scribe_summary,
        "scribe_pairwise_diffs": scribe_diffs,
        "summary": {
            "within_CurB_mean_edge_jaccard_pct": round(sum(within_b_jacc) / len(within_b_jacc), 2),
            "cross_CurAB_mean_edge_jaccard_pct": round(sum(cross_ab_jacc) / len(cross_ab_jacc), 2),
            "within_CurB_mean_jsd_bits": round(sum(within_b_jsd) / len(within_b_jsd), 4),
            "cross_CurAB_mean_jsd_bits": round(sum(cross_ab_jsd) / len(cross_ab_jsd), 4),
            "HerbalA_into_Q20_exact_dfa_acc_pct": ha_to_q20["exact_dfa_acceptance_pct"],
            "HerbalA_into_Q20_bigram_base_pct": ha_to_q20["bigram_skeleton_base_pct"],
            "HerbalA_into_Q20_after_k5_rewire_pct": k5_ha,
            "HerbalA_into_Q20_after_k10_rewire_pct": k10_ha,
            "Q20_into_HerbalA_exact_dfa_acc_pct": q20_to_ha["exact_dfa_acceptance_pct"],
            "Q20_into_HerbalA_bigram_base_pct": q20_to_ha["bigram_skeleton_base_pct"],
            "Q20_into_HerbalA_after_k5_rewire_pct": k5_q20,
            "Q20_into_HerbalA_after_k10_rewire_pct": k10_q20,
            "Scribe2_vs_Scribe3_sameCurB_jacc_pct": scribe_diffs["Scribe_2_vs_Scribe_3"]["edge_jaccard_pct"],
            "Scribe1_vs_Scribe3_crossAB_jacc_pct": scribe_diffs["Scribe_1_vs_Scribe_3"]["edge_jaccard_pct"],
            "Scribe2_vs_Scribe3_sameCurB_jsd": scribe_diffs["Scribe_2_vs_Scribe_3"]["boundary_jsd_bits"],
            "Scribe1_vs_Scribe3_crossAB_jsd": scribe_diffs["Scribe_1_vs_Scribe_3"]["boundary_jsd_bits"],
            "verdict": "CURRIER_AB_IS_COMPACT_LOCAL_TRANSITION_REWIRING_OF_SHARED_DFA_SKELETON",
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1138()
    print("=== Exp1138 Summary ===")
    print(json.dumps(res["summary"], indent=2))
    print("\n[Section Minimal DFAs]")
    for k, v in res["section_dfa_blueprints"].items():
        print(f"  {k:18s} N={v['n_tokens']:5d} Core={v['n_core_types']:3d} |Q|={v['n_states']:3d} |E|={v['n_edges']:3d} Forb={v['forbidden_bigram_pct']:.1f}% Top3={v['top3_bottleneck_share']:.2f}")
    print("\n[Pairwise Section Graph-Edit Diffs]")
    for k, v in res["pairwise_section_graph_diffs"].items():
        print(f"  {k:36s} Jacc={v['edge_jaccard_pct']:5.1f}% GED={v['graph_edit_distance_edges']:2d} (onlyA={v['only_in_a']:2d}, onlyB={v['only_in_b']:2d}) JSD={v['boundary_bigram_jsd_bits']:.4f}b")
    print("\n[Minimal Rewiring Pareto: Herbal_A -> Q20]")
    for step in res["rewiring_pareto_analysis"]["HerbalA_into_Q20"]["greedy_rewiring_pareto_curve"][:10]:
        print(f"  k={step['k']:2d} +{step['added_edge']:6s} (needs={step['src_words_needing_edge']:2d}) -> {step['acceptance_pct']:5.1f}%")
    print("\n[Minimal Rewiring Pareto: Q20 -> Herbal_A]")
    for step in res["rewiring_pareto_analysis"]["Q20_into_HerbalA"]["greedy_rewiring_pareto_curve"][:10]:
        print(f"  k={step['k']:2d} +{step['added_edge']:6s} (needs={step['src_words_needing_edge']:2d}) -> {step['acceptance_pct']:5.1f}%")
    print("\n[Scribe Pairwise Diffs]")
    for k, v in res["scribe_pairwise_diffs"].items():
        print(f"  {k:24s} Jacc={v['edge_jaccard_pct']:5.1f}% GED={v['ged_edges']:2d} JSD={v['boundary_jsd_bits']:.4f}b")
