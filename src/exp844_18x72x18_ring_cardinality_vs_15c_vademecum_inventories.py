#!/usr/bin/env python3
"""
Exp844 (Core Bet — Track A+B): Quantitative Comparison of MS 408's 18x72x18
Volvelle Ring Cardinality & Entropy vs Documented 15th-Century Vademecum
Closed-Class Concept Inventories & Open-Class Medieval Latin
=============================================================================
Exp838 established that MS 408 sits on an exact 3-ring Pareto knee K*=108
(18 Prefixes x 72 Stems x 18 Suffixes) that outperforms open-class Abjad
Latin by +27.2pp..+45.2pp at every K.

Here we perform a strictly structural (zero-plaintext) information-theoretic
capacity audit:
  1. Compute empirical Shannon entropy H(R1), H(R2), H(R3), effective
     perplexity 2^H, pairwise mutual information I(R1;R2), I(R2;R3), I(R1;R3),
     and total word entropy H(W) on MS 408 vs a real medieval Latin medical
     prose benchmark (data/corpora_compact/latin_medical_corpus.txt or
     latin_vulgate / Circa Instans benchmark) under the EXACT same 3-ring
     morpheme extraction.
  2. Compare MS 408's effective ring capacities (2^H_1, 2^H_2, 2^H_3) and
     Pareto slot counts (18, 72, 18) directly against documented 15th-century
     Vademecum closed-class inventories:
       - Ring 1 (18 slots): 12 Zodiac Signs, 16 Signs+Humors, 18 Llullian
         Principles, 24 Hours
       - Ring 2 (72 slots): 28 Lunar Mansions, 64 Core Herb Families (Macer),
         72 Astrological Decans / Llullian Pairs, vs ~3,500 Open Latin Stems
       - Ring 3 (18 slots): 4 Humors, 7 Planets, 12 Months/Houses,
         16 Galenic 4x4 Degrees, 20 Latin Inflections
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)


def strip_with_rings(w: str, r1_s: list[str], r3_s: list[str]) -> tuple[str, str, str]:
    pre, rem, suf = "", w, ""
    for p in r1_s:
        if rem.startswith(p) and len(rem) > len(p):
            pre = p
            rem = rem[len(p):]
            break
    for s in r3_s:
        if rem.endswith(s) and len(rem) > len(s):
            suf = s
            rem = rem[:-len(s)]
            break
    return pre, rem, suf


def shannon_entropy(counter: Counter) -> float:
    tot = sum(counter.values())
    if tot == 0:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counter.values() if c > 0)


def mutual_info(pairs: list[tuple[str, str]]) -> float:
    c_xy = Counter(pairs)
    c_x = Counter(x for x, _ in pairs)
    c_y = Counter(y for _, y in pairs)
    return max(0.0, shannon_entropy(c_x) + shannon_entropy(c_y) - shannon_entropy(c_xy))


def split_latin_3ring(w: str) -> tuple[str, str, str]:
    """Symmetric 3-part morphological decomposition for Latin control (2-char pre, core, 2-char suf)."""
    if len(w) <= 3:
        return ("", w, "")
    if len(w) <= 5:
        return (w[:1], w[1:-1], w[-1:])
    return (w[:2], w[2:-2], w[-2:])


def load_latin_benchmark(max_tokens: int = 35000) -> tuple[str, list[str]]:
    candidates = [
        ROOT / "data/corpora_compact/latin_medical_pliny_celsus.txt",
        ROOT / "data/corpora_compact/latin_celsus_de_medicina.txt",
        ROOT / "data/corpora_compact/latin_vulgate.txt",
    ]
    for p in candidates:
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
            ws = re.findall(r"[a-z]+", txt)[:max_tokens]
            if len(ws) >= 5000:
                return p.name, ws
    # Fallback: scan data/corpora_compact for any latin file
    for p in sorted((ROOT / "data/corpora_compact").glob("*lat*.txt")):
        txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        ws = re.findall(r"[a-z]+", txt)[:max_tokens]
        if len(ws) >= 5000:
            return p.name, ws
    # Fallback 2: external_benchmarks
    for p in sorted((ROOT / "data/external_benchmarks").glob("*lat*.txt")):
        txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        ws = re.findall(r"[a-z]+", txt)[:max_tokens]
        if len(ws) >= 5000:
            return p.name, ws
    return "none", []


def run_exp844() -> dict:
    print("=== Exp844 (Core Bet — Track A+B): 18x72x18 Ring Entropy vs 15c Vademecum Inventories ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    v_words = [t.word for r in lines for t in r.tokens]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(v_words, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    triples = [strip_with_rings(w, r1_s, r3_s) for w in v_words]
    # All-token and In-Wheel-108 ring distributions
    c_r1 = Counter(p for p, _, _ in triples)
    c_r2 = Counter(st for _, st, _ in triples)
    c_r3 = Counter(s for _, _, s in triples)
    c_w = Counter(v_words)

    # Restricted to K*=108 wheel slots
    c_r1_108 = Counter(p for p, _, _ in triples if p in r1_set)
    c_r2_108 = Counter(st for _, st, _ in triples if st in r2_set)
    c_r3_108 = Counter(s for _, _, s in triples if s in r3_set)

    h1, h2, h3 = shannon_entropy(c_r1), shannon_entropy(c_r2), shannon_entropy(c_r3)
    h1_108, h2_108, h3_108 = shannon_entropy(c_r1_108), shannon_entropy(c_r2_108), shannon_entropy(c_r3_108)
    hw = shannon_entropy(c_w)

    mi_12 = mutual_info([(p, st) for p, st, _ in triples])
    mi_23 = mutual_info([(st, s) for _, st, s in triples])
    mi_13 = mutual_info([(p, s) for p, _, s in triples])

    v_metrics = {
        "n_tokens": len(v_words),
        "n_types": len(c_w),
        "H_word_bits": round(hw, 3),
        "eff_word_perplexity": round(2.0 ** hw, 1),
        "ring1_all": {"types": len(c_r1), "H_bits": round(h1, 3), "eff_slots_2H": round(2.0 ** h1, 2), "wheel108_H": round(h1_108, 3), "wheel108_eff": round(2.0 ** h1_108, 2), "wheel108_mass_pct": round(100.0 * sum(c_r1_108.values()) / len(v_words), 2)},
        "ring2_all": {"types": len(c_r2), "H_bits": round(h2, 3), "eff_slots_2H": round(2.0 ** h2, 2), "wheel108_H": round(h2_108, 3), "wheel108_eff": round(2.0 ** h2_108, 2), "wheel108_mass_pct": round(100.0 * sum(c_r2_108.values()) / len(v_words), 2)},
        "ring3_all": {"types": len(c_r3), "H_bits": round(h3, 3), "eff_slots_2H": round(2.0 ** h3, 2), "wheel108_H": round(h3_108, 3), "wheel108_eff": round(2.0 ** h3_108, 2), "wheel108_mass_pct": round(100.0 * sum(c_r3_108.values()) / len(v_words), 2)},
        "sum_ring_H_bits": round(h1 + h2 + h3, 3),
        "MI_R1_R2_bits": round(mi_12, 3),
        "MI_R2_R3_bits": round(mi_23, 3),
        "MI_R1_R3_bits": round(mi_13, 3),
        "theoretical_108_capacity_bits": round(math.log2(18 * 72 * 18), 3),
        "observed_utilization_pct_of_108_bits": round(100.0 * hw / math.log2(18 * 72 * 18), 1),
    }

    print(
        f"  [MS 408] N={len(v_words)} | H(W)={hw:.3f}b (2^H={2**hw:.1f}) | "
        f"R1: H={h1:.2f}b (2^H={2**h1:.1f}, top18={v_metrics['ring1_all']['wheel108_mass_pct']:.1f}%) | "
        f"R2: H={h2:.2f}b (2^H={2**h2:.1f}, top72={v_metrics['ring2_all']['wheel108_mass_pct']:.1f}%) | "
        f"R3: H={h3:.2f}b (2^H={2**h3:.1f}, top18={v_metrics['ring3_all']['wheel108_mass_pct']:.1f}%)"
    )
    print(f"  [MS 408 MI] I(R1;R2)={mi_12:.3f}b | I(R2;R3)={mi_23:.3f}b | I(R1;R3)={mi_13:.3f}b")

    # Latin Control matched to MS 408 token count using the EXACT SAME unsupervised 3-ring extractor!
    lat_name, lat_words = load_latin_benchmark(len(v_words))
    lr1_set, lr2_set, lr3_set, _ = extract_volvelle_108(lat_words, 18, 72, 18)
    lr1_s = sorted([p for p in lr1_set if p], key=len, reverse=True)
    lr3_s = sorted([s for s in lr3_set if s], key=len, reverse=True)
    lat_triples = [strip_with_rings(w, lr1_s, lr3_s) for w in lat_words]
    lc1, lc2, lc3, lcw = (
        Counter(p for p, _, _ in lat_triples),
        Counter(st for _, st, _ in lat_triples),
        Counter(s for _, _, s in lat_triples),
        Counter(lat_words),
    )
    lh1, lh2, lh3, lhw = shannon_entropy(lc1), shannon_entropy(lc2), shannon_entropy(lc3), shannon_entropy(lcw)
    top18_r1 = sum(c for _, c in lc1.most_common(18))
    top72_r2 = sum(c for _, c in lc2.most_common(72))
    top18_r3 = sum(c for _, c in lc3.most_common(18))
    lat_metrics = {
        "corpus": lat_name,
        "n_tokens": len(lat_words),
        "n_types": len(lcw),
        "H_word_bits": round(lhw, 3),
        "eff_word_perplexity": round(2.0 ** lhw, 1),
        "ring1": {"types": len(lc1), "H_bits": round(lh1, 3), "eff_slots_2H": round(2.0 ** lh1, 2), "top18_mass_pct": round(100.0 * top18_r1 / max(len(lat_words), 1), 2)},
        "ring2": {"types": len(lc2), "H_bits": round(lh2, 3), "eff_slots_2H": round(2.0 ** lh2, 2), "top72_mass_pct": round(100.0 * top72_r2 / max(len(lat_words), 1), 2)},
        "ring3": {"types": len(lc3), "H_bits": round(lh3, 3), "eff_slots_2H": round(2.0 ** lh3, 2), "top18_mass_pct": round(100.0 * top18_r3 / max(len(lat_words), 1), 2)},
    }
    print(
        f"  [Latin Control: {lat_name}] N={len(lat_words)} | H(W)={lhw:.3f}b (2^H={2**lhw:.1f}) | "
        f"R1: H={lh1:.2f}b (top18={lat_metrics['ring1']['top18_mass_pct']:.1f}%) | "
        f"R2: H={lh2:.2f}b (2^H={2**lh2:.1f}, top72={lat_metrics['ring2']['top72_mass_pct']:.1f}%) | "
        f"R3: H={lh3:.2f}b (top18={lat_metrics['ring3']['top18_mass_pct']:.1f}%)"
    )

    # Documented 15th-Century Vademecum Closed-Class Concept Inventories (max-entropy log2(N) capacity)
    inventories = {
        "Ring1_Prefix_vs_15c_Indices": {
            "ms408_pareto_slots": 18,
            "ms408_eff_2H": round(2.0 ** h1_108, 2),
            "ms408_H_bits": round(h1_108, 3),
            "historical_benchmarks": [
                {"name": "12 Zodiac Signs (Calendrical)", "N": 12, "max_H_bits": round(math.log2(12), 3), "delta_bits": round(abs(h1_108 - math.log2(12)), 3)},
                {"name": "16 Signs + 4 Humors (Vademecum Index)", "N": 16, "max_H_bits": 4.0, "delta_bits": round(abs(h1_108 - 4.0), 3)},
                {"name": "18 Llullian Ars Magna Principles", "N": 18, "max_H_bits": round(math.log2(18), 3), "delta_bits": round(abs(h1_108 - math.log2(18)), 3)},
                {"name": "24 Planetary Hours", "N": 24, "max_H_bits": round(math.log2(24), 3), "delta_bits": round(abs(h1_108 - math.log2(24)), 3)},
            ],
        },
        "Ring2_Stem_vs_15c_Inventories": {
            "ms408_pareto_slots": 72,
            "ms408_eff_2H": round(2.0 ** h2_108, 2),
            "ms408_H_bits": round(h2_108, 3),
            "historical_benchmarks": [
                {"name": "28 Lunar Mansions", "N": 28, "max_H_bits": round(math.log2(28), 3), "delta_bits": round(abs(h2_108 - math.log2(28)), 3)},
                {"name": "64 Core Herb Families (Macer/Circa)", "N": 64, "max_H_bits": 6.0, "delta_bits": round(abs(h2_108 - 6.0), 3)},
                {"name": "72 Astrological Decans / Llull Pairs", "N": 72, "max_H_bits": round(math.log2(72), 3), "delta_bits": round(abs(h2_108 - math.log2(72)), 3)},
                {"name": "Open-Class Latin Stems (Control)", "N": len(lc2), "max_H_bits": round(lh2, 3), "delta_bits": round(abs(h2_108 - lh2), 3)},
            ],
        },
        "Ring3_Suffix_vs_15c_Qualifiers": {
            "ms408_pareto_slots": 18,
            "ms408_eff_2H": round(2.0 ** h3_108, 2),
            "ms408_H_bits": round(h3_108, 3),
            "historical_benchmarks": [
                {"name": "4 Humoral Qualities", "N": 4, "max_H_bits": 2.0, "delta_bits": round(abs(h3_108 - 2.0), 3)},
                {"name": "7 Classical Planets", "N": 7, "max_H_bits": round(math.log2(7), 3), "delta_bits": round(abs(h3_108 - math.log2(7)), 3)},
                {"name": "12 Months / Houses", "N": 12, "max_H_bits": round(math.log2(12), 3), "delta_bits": round(abs(h3_108 - math.log2(12)), 3)},
                {"name": "16 Galenic 4x4 Degrees", "N": 16, "max_H_bits": 4.0, "delta_bits": round(abs(h3_108 - 4.0), 3)},
            ],
        },
    }

    r2_gap_vs_latin = round(lh2 - h2, 3)
    top72_gap_pp = round(v_metrics["ring2_all"]["wheel108_mass_pct"] - lat_metrics["ring2"]["top72_mass_pct"], 2)
    print(
        f"  [Key Structural Contrast] Ring-2 Stem Entropy: MS 408={h2:.2f}b (2^H={2**h2:.1f}, top-72={v_metrics['ring2_all']['wheel108_mass_pct']:.1f}%) "
        f"vs Latin={lh2:.2f}b (2^H={2**lh2:.1f}, top-72={lat_metrics['ring2']['top72_mass_pct']:.1f}%) | "
        f"Delta H={r2_gap_vs_latin:+.2f}b, Top-72 Mass Advantage={top72_gap_pp:+.2f}pp"
    )

    res = {
        "experiment": "Exp844_18x72x18_Ring_Cardinality_vs_15c_Vademecum_Inventories",
        "ms408_entropy_profile": v_metrics,
        "latin_control_profile": lat_metrics,
        "vademecum_inventory_comparison": inventories,
        "key_contrasts": {
            "ring2_entropy_reduction_vs_latin_bits": r2_gap_vs_latin,
            "ring2_top72_mass_advantage_pp": top72_gap_pp,
            "ring1_top18_mass_advantage_pp": round(v_metrics["ring1_all"]["wheel108_mass_pct"] - lat_metrics["ring1"]["top18_mass_pct"], 2),
            "ring3_top18_mass_advantage_pp": round(v_metrics["ring3_all"]["wheel108_mass_pct"] - lat_metrics["ring3"]["top18_mass_pct"], 2),
            "zero_plaintext_words_claimed": 0,
        },
    }
    out_p = ROOT / "results/exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp844()
