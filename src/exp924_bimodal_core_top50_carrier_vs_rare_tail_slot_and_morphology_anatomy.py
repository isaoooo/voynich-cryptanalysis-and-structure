#!/usr/bin/env python3
"""
Exp924 ([Hole L4-1 / L4-2]): Dissecting MS 408's Bimodal Core —
Top-50 "Carrier" Core (76.4%) vs Rare-Tail "Topic" Core (23.6%)
========================================================================
Exp921 showed that stripping all 18x18 affixes collapses MS 408 into a
dramatically bimodal core lexicon:
  - Top-50 core stems cover 76.44% of all prose tokens (vs Latin 35.03%)
  - Remaining 2,659 rare-tail core stems cover 23.56% of tokens (66.7% hapax)
    and carry 1.531x cross-paragraph topic cohesion in Stars.

This experiment dissects the exact structural relationship between the Top-50
Carrier Core and the Rare-Tail Core:
  1. Orthographic Independence: What share of Rare-Tail types & tokens are
     Lev==1, Lev==2, or Lev>=3 from the Top-50 core (vs Celsus Latin)?
  2. Slot & Line-Position Dissociation: W_0, W_last, mean line position, and
     Paragraph Line-0 enrichment for Top-50 vs Rare(Lev=1) vs Rare(Lev>=2).
  3. Bigram Alternation vs Clustering: Obs/Exp for (Top50->Top50), (Top50->Rare),
     (Rare->Top50), and (Rare->Rare) within lines.
  4. Surface-Wrapper Rate: Prefix/suffix attachment rates on Top-50 vs Rare.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    strip_with_rings,
)
from exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure import (
    strip_latin_stem,
)


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def min_lev_to_set(w: str, targets: list[str]) -> int:
    best = 99
    for t in targets:
        if abs(len(w) - len(t)) >= best:
            continue
        d = lev(w, t)
        if d < best:
            best = d
            if best == 1:
                return 1
    return best


def run_exp924() -> dict:
    print("=== Exp924 ([Hole L4-1/L4-2]): Bimodal Core Anatomy — Top-50 Carrier vs Rare-Tail Topic ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    prose_lines = []  # (is_para_start, list[str])
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws:
            prose_lines.append((r.is_para_start_line, ws))

    all_ws = [w for _, ws in prose_lines for w in ws]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    cache = {}
    for w in set(all_ws):
        pre, rem, suf = strip_with_rings(w, r1_s, r3_s)
        cache[w] = (pre, rem if rem else w, suf)

    core_cnt = Counter(cache[w][1] for w in all_ws)
    top50_list = [s for s, _ in core_cnt.most_common(50)]
    top50_set = set(top50_list)

    # 1. Orthographic distance of Rare-Tail stems to Top-50 (MS 408 vs Latin)
    rare_dist = {}
    type_bins = Counter()
    tok_bins = Counter()
    for st, c in core_cnt.items():
        if st in top50_set:
            continue
        d = min_lev_to_set(st, top50_list)
        b = "Lev1" if d == 1 else ("Lev2" if d == 2 else "Lev3plus")
        rare_dist[st] = b
        type_bins[b] += 1
        tok_bins[b] += c

    tot_rare_types = sum(type_bins.values())
    tot_rare_toks = sum(tok_bins.values())

    # Latin comparison at matched N
    _, lat_ws = load_latin_benchmark(max_tokens=len(all_ws))
    lat_ws = lat_ws[: len(all_ws)]
    lat_stems = [strip_latin_stem(w) for w in lat_ws]
    lat_cnt = Counter(lat_stems)
    lat_top50 = [s for s, _ in lat_cnt.most_common(50)]
    lat_top50_set = set(lat_top50)
    lat_type_bins = Counter()
    lat_tok_bins = Counter()
    for st, c in lat_cnt.items():
        if st in lat_top50_set:
            continue
        d = min_lev_to_set(st, lat_top50)
        b = "Lev1" if d == 1 else ("Lev2" if d == 2 else "Lev3plus")
        lat_type_bins[b] += 1
        lat_tok_bins[b] += c
    tot_lat_rt = sum(lat_type_bins.values())
    tot_lat_rk = sum(lat_tok_bins.values())

    print("  1. Orthographic Distance of Rare-Tail Core Stems from Top-50:")
    print(
        f"     MS 408 Rare Types (n={tot_rare_types}): Lev1={type_bins['Lev1']/tot_rare_types*100:.1f}%, "
        f"Lev2={type_bins['Lev2']/tot_rare_types*100:.1f}%, Lev3+={type_bins['Lev3plus']/tot_rare_types*100:.1f}%"
    )
    print(
        f"     MS 408 Rare Toks  (n={tot_rare_toks}): Lev1={tok_bins['Lev1']/tot_rare_toks*100:.1f}%, "
        f"Lev2={tok_bins['Lev2']/tot_rare_toks*100:.1f}%, Lev3+={tok_bins['Lev3plus']/tot_rare_toks*100:.1f}%"
    )
    print(
        f"     Latin  Rare Types (n={tot_lat_rt}): Lev1={lat_type_bins['Lev1']/tot_lat_rt*100:.1f}%, "
        f"Lev2={lat_type_bins['Lev2']/tot_lat_rt*100:.1f}%, Lev3+={lat_type_bins['Lev3plus']/tot_lat_rt*100:.1f}%"
    )
    print(
        f"     Latin  Rare Toks  (n={tot_lat_rk}): Lev1={lat_tok_bins['Lev1']/tot_lat_rk*100:.1f}%, "
        f"Lev2={lat_tok_bins['Lev2']/tot_lat_rk*100:.1f}%, Lev3+={lat_tok_bins['Lev3plus']/tot_lat_rk*100:.1f}%"
    )

    # 2 & 4. Slot, Line Position, Line-0, and Wrapper Rates by Class
    groups = ["Top50", "Rare_Lev1", "Rare_Lev2plus"]
    stats = {
        g: {"n": 0, "w0": 0, "wlast": 0, "line0": 0, "has_pre": 0, "has_suf": 0, "pos": [], "len": []}
        for g in groups
    }

    bigrams = Counter()
    marg_a = Counter()
    marg_b = Counter()

    for is_l0, ws in prose_lines:
        n_w = len(ws)
        cls_seq = []
        for idx, w in enumerate(ws):
            pre, st, suf = cache[w]
            if st in top50_set:
                g = "Top50"
                bcls = "Top50"
            elif rare_dist[st] == "Lev1":
                g = "Rare_Lev1"
                bcls = "Rare"
            else:
                g = "Rare_Lev2plus"
                bcls = "Rare"
            cls_seq.append(bcls)

            s = stats[g]
            s["n"] += 1
            if idx == 0:
                s["w0"] += 1
            if idx == n_w - 1:
                s["wlast"] += 1
            if is_l0:
                s["line0"] += 1
            if pre:
                s["has_pre"] += 1
            if suf:
                s["has_suf"] += 1
            if n_w > 1:
                s["pos"].append(idx / (n_w - 1))
            s["len"].append(len(st))

        for a, b in zip(cls_seq, cls_seq[1:]):
            bigrams[(a, b)] += 1
            marg_a[a] += 1
            marg_b[b] += 1

    slot_summary = {}
    print("  2. Slot & Surface-Wrapper Profile:")
    for g in groups:
        s = stats[g]
        n = s["n"]
        slot_summary[g] = {
            "n_tokens": n,
            "share_pct": round(n / len(all_ws) * 100.0, 2),
            "w0_pct": round(s["w0"] / n * 100.0, 2),
            "wlast_pct": round(s["wlast"] / n * 100.0, 2),
            "line0_pct": round(s["line0"] / n * 100.0, 2),
            "mean_pos": round(float(np.mean(s["pos"])), 4),
            "mean_core_len": round(float(np.mean(s["len"])), 3),
            "has_pre_pct": round(s["has_pre"] / n * 100.0, 2),
            "has_suf_pct": round(s["has_suf"] / n * 100.0, 2),
        }
        ss = slot_summary[g]
        print(
            f"     [{g:13s} {ss['share_pct']:5.2f}%] W_0={ss['w0_pct']:5.2f}% | W_last={ss['wlast_pct']:5.2f}% | "
            f"Line0={ss['line0_pct']:5.2f}% | pos={ss['mean_pos']:.3f} | len={ss['mean_core_len']:.2f}c | "
            f"Pre={ss['has_pre_pct']:4.1f}% Suf={ss['has_suf_pct']:4.1f}%"
        )

    # Fisher tests: Rare_Lev2plus vs Top50 on W_0, W_last, Line0
    s_t = stats["Top50"]
    s_r2 = stats["Rare_Lev2plus"]
    or_w0, p_w0 = fisher_exact([[s_r2["w0"], s_r2["n"] - s_r2["w0"]], [s_t["w0"], s_t["n"] - s_t["w0"]]])
    or_wl, p_wl = fisher_exact([[s_r2["wlast"], s_r2["n"] - s_r2["wlast"]], [s_t["wlast"], s_t["n"] - s_t["wlast"]]])
    or_l0, p_l0 = fisher_exact([[s_r2["line0"], s_r2["n"] - s_r2["line0"]], [s_t["line0"], s_t["n"] - s_t["line0"]]])
    _, p_pos = mannwhitneyu(s_r2["pos"], s_t["pos"], alternative="two-sided")

    # 3. Bigram coupling
    tot_bg = sum(bigrams.values())
    bg_summary = {}
    print("  3. Within-Line Bigram Coupling (Top50 Carrier vs Rare Payload):")
    for a in ("Top50", "Rare"):
        for b in ("Top50", "Rare"):
            obs = bigrams[(a, b)]
            exp = marg_a[a] * marg_b[b] / tot_bg
            ratio = obs / max(exp, 1e-9)
            bg_summary[f"{a}->{b}"] = {"obs": obs, "exp": round(exp, 1), "obs_over_exp": round(ratio, 4)}
            print(f"     {a:5s} -> {b:5s}: obs={obs:5d}, exp={exp:7.1f}, ratio={ratio:.4f}x")

    or_rr, p_rr = fisher_exact(
        [
            [bigrams[("Rare", "Rare")], bigrams[("Rare", "Top50")]],
            [bigrams[("Top50", "Rare")], bigrams[("Top50", "Top50")]],
        ]
    )
    print(f"     Rare->Rare clustering OR={or_rr:.3f} (Fisher p={p_rr:.2e})")
    print(
        f"     Rare_Lev2+ vs Top50: W_0 OR={or_w0:.2f} (p={p_w0:.2e}) | "
        f"W_last OR={or_wl:.2f} (p={p_wl:.2e}) | Line0 OR={or_l0:.2f} (p={p_l0:.2e})"
    )

    out = {
        "experiment": "Exp924_Bimodal_Core_Top50_Carrier_vs_Rare_Tail_Anatomy",
        "orthographic_distance_to_top50": {
            "ms408_rare_types_pct": {k: round(type_bins[k] / tot_rare_types * 100.0, 2) for k in ("Lev1", "Lev2", "Lev3plus")},
            "ms408_rare_tokens_pct": {k: round(tok_bins[k] / tot_rare_toks * 100.0, 2) for k in ("Lev1", "Lev2", "Lev3plus")},
            "latin_rare_types_pct": {k: round(lat_type_bins[k] / tot_lat_rt * 100.0, 2) for k in ("Lev1", "Lev2", "Lev3plus")},
            "latin_rare_tokens_pct": {k: round(lat_tok_bins[k] / tot_lat_rk * 100.0, 2) for k in ("Lev1", "Lev2", "Lev3plus")},
        },
        "slot_and_wrapper_profile": slot_summary,
        "rare_lev2plus_vs_top50_tests": {
            "w0_or": round(float(or_w0), 3),
            "w0_p": float(p_w0),
            "wlast_or": round(float(or_wl), 3),
            "wlast_p": float(p_wl),
            "line0_or": round(float(or_l0), 3),
            "line0_p": float(p_l0),
            "pos_mw_p": float(p_pos),
        },
        "bigram_coupling": bg_summary,
        "rare_rare_clustering_or": round(float(or_rr), 3),
        "rare_rare_clustering_p": float(p_rr),
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp924()
