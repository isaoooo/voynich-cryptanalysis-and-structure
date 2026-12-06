#!/usr/bin/env python3
"""
Exp782 (Solid 1): Quantitative Calibration of MS 408's Local-Mutation Mixing
Fraction alpha* in Hoax8(alpha) & Section/Scribe Stratification
=============================================================================
Exp781 showed that a zero-meaning Parent-Mutation Generator (Hoax8, alpha=1.0)
passes ALL 5 new Layer-3/4 walls directionally, yet overshoots MS 408's W2
(+31.3pp vs +7.28pp) and W3 (+16.4pp vs +4.43pp) by ~4x.

Here we introduce a single interpretable mixing parameter alpha in [0, 1]:
  - Fraction alpha of S2 tokens are locally mutated (Parent-First, DAG-compliant
    1-2 char edits) from the folio's active Ranks 31..100 parents.
  - Fraction (1 - alpha) of S2 tokens are drawn from the section-level fixed S2
    background pool (independent of which parents are active on that folio).

We sweep alpha = 0.00, 0.15, 0.25, 0.35, 0.50, 0.75, 1.00 to find the exact
alpha* that quantitatively matches MS 408 across all 5 walls (W1..W5), and
estimate implied local-mutation shares across all 5 sections & 4 scribes.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev
from exp781_hoax8_parent_mutation_generator_vs_ms408_5_new_walls import evaluate_5_walls


def generate_hoax8_alpha(
    ms_docs: list[tuple[str, list[list[str]]]],
    alpha: float,
    seed: int = 782,
) -> list[tuple[str, list[list[str]]]]:
    """Hoax8(alpha): fraction alpha of S2 tokens are locally mutated from active
    folio parents (Parent-First); fraction (1-alpha) come from the section S2 pool."""
    rng = np.random.default_rng(seed)
    all_cnt = Counter(w for _, lns in ms_docs for ln in lns for w in ln if len(w) >= 3)
    top30 = [w for w, _ in all_cnt.most_common(30)]
    top100 = [w for w, _ in all_cnt.most_common(100)]
    top30_set, top100_set = set(top30), set(top100)
    r31_100 = [w for w in top100 if w not in top30_set]

    # Classify section-level S2 background stems (Lev<=2 from Top-100, excl Top-100)
    is_s2 = set()
    for s in all_cnt:
        if s in top100_set or len(s) < 3:
            continue
        if any(lev(s, t) <= 2 for t in top100):
            is_s2.add(s)

    sec_t30 = defaultdict(Counter)
    sec_r31 = defaultdict(Counter)
    sec_s2 = defaultdict(Counter)
    pair_order = Counter()
    for w, c in all_cnt.items():
        for i in range(len(w)):
            for j in range(i + 1, len(w)):
                if w[i] != w[j]:
                    pair_order[(w[i], w[j])] += c

    for sec, lns in ms_docs:
        for ln in lns:
            for w in ln:
                if w in top30_set:
                    sec_t30[sec][w] += 1
                elif w in top100_set:
                    sec_r31[sec][w] += 1
                elif w in is_s2:
                    sec_s2[sec][w] += 1

    ins_chars = ["e", "o", "l", "d", "a", "k", "t", "h", "r", "c"]
    ins_probs = np.array([0.255, 0.146, 0.124, 0.075, 0.070, 0.070, 0.065, 0.065, 0.065, 0.065])
    ins_probs /= ins_probs.sum()
    sub_map = {
        "c": ["s", "t", "k", "h"],
        "k": ["t", "f", "p", "c"],
        "t": ["k", "c", "p"],
        "e": ["o", "a", "i"],
        "o": ["e", "a"],
        "l": ["r", "d", "n"],
        "d": ["l", "t", "k"],
        "h": ["k", "t", "c"],
    }
    bg_alpha = list("eoldakthrcsn")

    def dag_score(w: str) -> float:
        ok = tot = 0
        for i in range(len(w)):
            for j in range(i + 1, len(w)):
                if w[i] != w[j]:
                    tot += 1
                    if pair_order[(w[i], w[j])] >= pair_order[(w[j], w[i])]:
                        ok += 1
        return ok / tot if tot > 0 else 1.0

    def mutate_once(stem: str) -> str:
        cands = []
        if rng.random() < 0.42:
            ch = ins_chars[int(rng.choice(len(ins_chars), p=ins_probs))]
            for pos in range(len(stem) + 1):
                m = stem[:pos] + ch + stem[pos:]
                if m not in top100_set:
                    cands.append((dag_score(m), m))
        else:
            for pos, a in enumerate(stem):
                alts = sub_map.get(a, ["e", "o", "l"])
                for b in alts:
                    if b != a:
                        m = stem[:pos] + b + stem[pos + 1:]
                        if m not in top100_set:
                            cands.append((dag_score(m), m))
        if not cands:
            return stem + "e"
        cands.sort(key=lambda x: x[0], reverse=True)
        top_k = cands[: max(1, min(3, len(cands)))]
        return top_k[int(rng.integers(0, len(top_k)))][1]

    def random_s3_stem() -> str:
        L = int(rng.integers(5, 8))
        return "".join(rng.choice(bg_alpha, size=L))

    hoax_docs = []
    for sec, lns in ms_docs:
        t30_w = np.array([sec_t30[sec][w] + 0.5 for w in top30], dtype=float)
        t30_w /= t30_w.sum()
        r31_w = np.array([sec_r31[sec][w] + 0.2 for w in r31_100], dtype=float)
        r31_w /= r31_w.sum()

        s2_keys = list(sec_s2[sec].keys())
        s2_w = np.array([sec_s2[sec][w] for w in s2_keys], dtype=float)
        s2_w /= s2_w.sum()

        k_act = int(rng.integers(14, 22))
        act_idx = rng.choice(len(r31_100), size=k_act, replace=False, p=r31_w)
        act_parents = [r31_100[i] for i in act_idx]
        act_p_w = np.array([r31_w[i] for i in act_idx], dtype=float)
        act_p_w /= act_p_w.sum()

        seen_parents = set()
        new_lns = []
        for ln in lns:
            nl = []
            for _ in ln:
                u = rng.random()
                if u < 0.36:
                    nl.append(top30[int(rng.choice(len(top30), p=t30_w))])
                elif u < 0.56:
                    # Active Ranks 31..100 parent emission (~20% of all tokens = ~31% of content)
                    p = act_parents[int(rng.choice(len(act_parents), p=act_p_w))]
                    seen_parents.add(p)
                    nl.append(p)
                elif u < 0.91:
                    # S2 content emission (~35% of all tokens = ~55% of content)
                    if rng.random() < alpha and seen_parents:
                        # Local Parent-First mutation from an already-seen active parent
                        p = act_parents[int(rng.choice(len(act_parents), p=act_p_w))]
                        if p not in seen_parents:
                            # Pick from already-seen parents to enforce Parent-First
                            sp = list(seen_parents)
                            p = sp[int(rng.integers(0, len(sp)))]
                        if rng.random() < 0.65:
                            nl.append(mutate_once(p))
                        else:
                            nl.append(mutate_once(mutate_once(p)))
                    else:
                        # Global/section fixed S2 stem (independent of active folio parents)
                        nl.append(s2_keys[int(rng.choice(len(s2_keys), p=s2_w))])
                else:
                    nl.append(random_s3_stem())
            new_lns.append(nl)
        hoax_docs.append((sec, new_lns))
    return hoax_docs


def run_exp782() -> dict:
    print("=== Exp782 (Solid 1): Calibrated Hoax8(alpha) Mixing-Fraction Sweep ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lines = defaultdict(list)
    fol_sec = {}
    fol_hand = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_hand[r.folio] = meta.get(r.folio, {}).get("H", "?")
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    valid_fols = [f for f in sorted(fol_lines.keys()) if len(fol_lines[f]) >= 6 and sum(len(l) for l in fol_lines[f]) >= 40]
    ms_docs = [(fol_sec[f], fol_lines[f]) for f in valid_fols]
    ms_w = evaluate_5_walls(ms_docs, seed=782)

    alphas = [0.00, 0.15, 0.25, 0.35, 0.50, 0.75, 1.00]
    sweep = []
    # Scales for normalized 5-wall L2 distance to MS 408
    scales = {
        "W1_s3_within_folio_repeat_pct": 1.0,
        "W2_s2_parent_coocc_delta_pp": 5.0,
        "W3_parent_first_delta_pp": 3.0,
        "W4_r2_over_r0_top1_ratio": 0.5,
        "W5_demutated_interior_order_bits": 0.3,
    }
    for idx, a in enumerate(alphas):
        hd = generate_hoax8_alpha(ms_docs, alpha=a, seed=7820 + idx)
        hw = evaluate_5_walls(hd, seed=7830 + idx)
        dist = float(np.sqrt(sum(((hw[k] - ms_w[k]) / sc) ** 2 for k, sc in scales.items())))
        row = {"alpha": a, "dist_5w": round(dist, 3), **hw}
        sweep.append(row)
        print(
            f"  alpha={a:4.2f}: d5W={dist:5.2f} | W1={hw['W1_s3_within_folio_repeat_pct']:4.2f}% | "
            f"W2={hw['W2_s2_parent_coocc_delta_pp']:+5.2f}pp(z={hw['W2_s2_parent_coocc_z']:+5.2f}) | "
            f"W3={hw['W3_parent_first_delta_pp']:+5.2f}pp(z={hw['W3_parent_first_z']:+4.2f}) | "
            f"W4={hw['W4_r2_over_r0_top1_ratio']:4.2f}x(cos{hw['W4_r2_cos_gain_pct']:+5.1f}%) | "
            f"W5={hw['W5_demutated_interior_order_bits']:+5.2f}b"
        )

    best = min(sweep, key=lambda x: x["dist_5w"])
    print(f"  MS 408   : W1={ms_w['W1_s3_within_folio_repeat_pct']:4.2f}% | W2={ms_w['W2_s2_parent_coocc_delta_pp']:+5.2f}pp | W3={ms_w['W3_parent_first_delta_pp']:+5.2f}pp | W4={ms_w['W4_r2_over_r0_top1_ratio']:4.2f}x | W5={ms_w['W5_demutated_interior_order_bits']:+5.2f}b")
    print(f"  Best Calibrated alpha* = {best['alpha']:.2f} (d5W = {best['dist_5w']:.3f})")

    # Implied local-mutation share alpha_est per section/scribe using Exp773's W2 ratio vs alpha=1.0
    r773 = json.loads((ROOT / "results/exp773_s2_parent_cooccurrence_by_5sections_and_5scribes.json").read_text(encoding="utf-8"))
    w2_a1 = next(x["W2_s2_parent_coocc_delta_pp"] for x in sweep if x["alpha"] == 1.0)
    sec_alpha = {}
    for sec, v in r773["by_section"].items():
        sec_alpha[sec] = {
            "w2_delta_pp": v["same_folio_excess_pp"],
            "implied_alpha": round(max(0.0, v["same_folio_excess_pp"] / max(w2_a1, 1.0)), 3),
        }
    scribe_alpha = {}
    for sc, v in r773["by_scribe"].items():
        scribe_alpha[sc] = {
            "w2_delta_pp": v["same_folio_excess_pp"],
            "implied_alpha": round(max(0.0, v["same_folio_excess_pp"] / max(w2_a1, 1.0)), 3),
        }
    print("  Implied alpha by section:", {k: v["implied_alpha"] for k, v in sec_alpha.items()})
    print("  Implied alpha by scribe :", {k: v["implied_alpha"] for k, v in scribe_alpha.items()})

    res = {
        "experiment": "Exp782_Calibrated_Hoax8_Local_Mutation_Mixing_Fraction_Alpha",
        "ms408_target": ms_w,
        "alpha_sweep": sweep,
        "best_alpha": best["alpha"],
        "best_dist_5w": best["dist_5w"],
        "best_row": best,
        "implied_alpha_by_section": sec_alpha,
        "implied_alpha_by_scribe": scribe_alpha,
    }
    out_p = ROOT / "results/exp782_calibrated_hoax8_local_mutation_mixing_fraction_alpha.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp782()
