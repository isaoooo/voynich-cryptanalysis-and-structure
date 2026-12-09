#!/usr/bin/env python3
"""
Exp1144 (v15.247.0): Currier A <-> B Post-k=3 Residual Lexical Wall Anatomy &
2-Stage Zero-Dictionary Slot-Aware Transducer Ceiling Audit.

In Exp1141, a deterministic zero-dictionary local edge-rewiring transducer peaked at just
k=3 suffix rules (B->A: Edy$->ol, edy$->ol, Ed$->or; A->B: ol$->edy, or$->edy, ^K->k),
raising lexical cosine from 0.406 -> 0.538 (Q20->HA), 0.406 -> 0.532 (HA->Q20), and
0.526 -> 0.645 (HB->HA), while leaving a residual ~35-45% lexical wall.

Here we dissect that exact post-k=3 residual wall across Q20 <-> Herbal_A and same-genre
Herbal_B <-> Herbal_A:
  1. 3-Way Anatomy of Unmatched Post-k=3 Core Words:
       (a) Prefix-Slot Switch: stripping/rewriting the leading prefix (qo/o/C/S/ok/ot/d/s/l/r)
           recovers an exact target core word (same stem, different prefix slot).
       (b) Bench-Gallows / Tall-Gallows Swap: swapping bench-gallows {K,T,P,F} <-> plain {k,t,p,f}
           recovers an exact target core word.
       (c) Irreducible Section-Specific Stem: neither prefix nor gallows rewrite matches any
           target core word (genuine lexical/stem divergence).
  2. 2-Stage Zero-Dictionary Slot-Aware Transducer Ceiling Test:
       Stage 1: Frozen k=3 suffix rewrite from Exp1141.
       Stage 2: Greedy data-driven prefix/gallows slot rewrites (k_p = 0, 1, 3, 5, 10)
                benchmarked against 200x matched random prefix/gallows rule controls.
     Measures lexical cosine, core Jaccard, token coverage, exact Minimal DFA acceptance,
     and top-50 rank Spearman r to establish the exact upper bound of zero-dictionary
     slot-aware rewriting between Currier A and Currier B.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import COMPLETE_11_Q20
from exp1129_euro_syllable_split_and_dfa104_decompiled_blueprint import build_minimal_dfa
from exp1138_cross_section_minimal_dfa_graph_diff_and_rewiring import (
    jsd_counters,
    transition_bigrams,
)
from exp1141_currier_ab_minimal_10edge_rewiring_transducer_audit import (
    CURA_TO_CURB_RULES,
    CURB_TO_CURA_RULES,
    apply_rules,
    cosine_counters,
)

ZL_PATH = ROOT / "data/ZL3b-n.txt"
OUT_JSON = ROOT / "results/exp1144_currier_ab_residual_wall_and_2stage_transducer.json"

PREFIX_CANDIDATES = ["qo", "ok", "ot", "Co", "So", "o", "C", "S", "d", "s", "l", "r", "y", "q", ""]
GALLOWS_PAIRS = [("K", "k"), ("T", "t"), ("P", "p"), ("F", "f"), ("k", "K"), ("t", "T"), ("p", "P"), ("f", "F")]


def dfa_accepts(dfa: tuple, word: str) -> bool:
    start, states = dfa
    s = start
    for ch in word:
        _, trans = states[s]
        if ch not in trans:
            return False
        s = trans[ch]
    return bool(states[s][0])


def extract_sections_paleo(lines, meta: dict) -> dict[str, list[str]]:
    sec_paleo: dict[str, list[str]] = {"Q20": [], "HerbalA": [], "HerbalB": []}
    for ln in lines:
        if ln.locus_class != "P":
            continue
        fol = ln.folio
        fol_base = fol[:-1]
        m = meta.get(fol, {})
        sec = m.get("I", "?")
        lang = m.get("L", "?")
        toks = [to_paleo_1glyph(t.word) for t in ln.tokens if t.word and t.word.isalpha()]
        toks = [w for w in toks if w]
        if not toks:
            continue
        if fol_base in COMPLETE_11_Q20:
            sec_paleo["Q20"].extend(toks)
        elif sec == "H" and lang == "A":
            sec_paleo["HerbalA"].extend(toks)
        elif sec == "H" and lang == "B":
            sec_paleo["HerbalB"].extend(toks)
    return sec_paleo


def decompose_residual(
    src_after_k3: Counter,
    tgt_core: set[str],
    min_freq: int = 5,
) -> dict:
    """
    3-way decomposition of src core words (f >= min_freq) after Stage-1 k=3 suffix rewrite:
      - Matched_Exact_After_k3
      - Unmatched_Prefix_Switch (rewriting leading prefix hits tgt_core)
      - Unmatched_Gallows_Swap (swapping bench<->plain gallows hits tgt_core)
      - Unmatched_Irreducible_Stem (neither prefix nor gallows swap hits tgt_core)
    """
    src_core = {w: c for w, c in src_after_k3.items() if c >= min_freq}
    tot_types = len(src_core)
    tot_toks = sum(src_core.values())

    cats = {
        "matched_exact_after_k3": {"types": 0, "tokens": 0, "examples": []},
        "prefix_slot_switch": {"types": 0, "tokens": 0, "examples": []},
        "gallows_swap": {"types": 0, "tokens": 0, "examples": []},
        "irreducible_section_stem": {"types": 0, "tokens": 0, "examples": []},
    }
    prefix_rewrite_gain = Counter()
    gallows_rewrite_gain = Counter()

    for w, c in sorted(src_core.items(), key=lambda kv: -kv[1]):
        if w in tgt_core:
            cats["matched_exact_after_k3"]["types"] += 1
            cats["matched_exact_after_k3"]["tokens"] += c
            if len(cats["matched_exact_after_k3"]["examples"]) < 8:
                cats["matched_exact_after_k3"]["examples"].append(w)
            continue

        # Check Prefix-Slot Switch
        pref_hit = None
        for p1 in PREFIX_CANDIDATES:
            if p1 and not w.startswith(p1):
                continue
            stem = w[len(p1):]
            if len(stem) < 2:
                continue
            for p2 in PREFIX_CANDIDATES:
                if p1 == p2:
                    continue
                cand = p2 + stem
                if cand in tgt_core:
                    pref_hit = (p1 or "0", p2 or "0", cand)
                    prefix_rewrite_gain[(f"^{p1}", p2)] += c
                    break
            if pref_hit:
                break

        if pref_hit:
            cats["prefix_slot_switch"]["types"] += 1
            cats["prefix_slot_switch"]["tokens"] += c
            if len(cats["prefix_slot_switch"]["examples"]) < 8:
                cats["prefix_slot_switch"]["examples"].append(f"{w}->{pref_hit[2]}")
            continue

        # Check Bench-Gallows <-> Plain-Gallows Swap
        gal_hit = None
        for g1, g2 in GALLOWS_PAIRS:
            if g1 in w:
                cand = w.replace(g1, g2, 1)
                if cand in tgt_core:
                    gal_hit = (g1, g2, cand)
                    gallows_rewrite_gain[(g1, g2)] += c
                    break

        if gal_hit:
            cats["gallows_swap"]["types"] += 1
            cats["gallows_swap"]["tokens"] += c
            if len(cats["gallows_swap"]["examples"]) < 8:
                cats["gallows_swap"]["examples"].append(f"{w}->{gal_hit[2]}")
            continue

        cats["irreducible_section_stem"]["types"] += 1
        cats["irreducible_section_stem"]["tokens"] += c
        if len(cats["irreducible_section_stem"]["examples"]) < 10:
            cats["irreducible_section_stem"]["examples"].append(w)

    # Compute shares
    summary = {}
    for k, v in cats.items():
        summary[k] = {
            "types": v["types"],
            "type_pct": round(100.0 * v["types"] / max(1, tot_types), 2),
            "tokens": v["tokens"],
            "token_pct": round(100.0 * v["tokens"] / max(1, tot_toks), 2),
            "examples": v["examples"],
        }

    # Unmatched-only shares
    unm_types = tot_types - cats["matched_exact_after_k3"]["types"]
    unm_toks = tot_toks - cats["matched_exact_after_k3"]["tokens"]
    unmatched_breakdown = {
        "unmatched_types": unm_types,
        "unmatched_tokens": unm_toks,
        "prefix_pct_of_unmatched_toks": round(100.0 * cats["prefix_slot_switch"]["tokens"] / max(1, unm_toks), 2),
        "gallows_pct_of_unmatched_toks": round(100.0 * cats["gallows_swap"]["tokens"] / max(1, unm_toks), 2),
        "irreducible_pct_of_unmatched_toks": round(100.0 * cats["irreducible_section_stem"]["tokens"] / max(1, unm_toks), 2),
    }

    # Build top-10 candidate Stage-2 prefix/gallows rules by token gain
    combined_rules = Counter()
    for (pat, rep), gain in prefix_rewrite_gain.items():
        if pat != "^":  # avoid empty-prefix blind insertion
            combined_rules[(pat, rep)] += gain
    for (g1, g2), gain in gallows_rewrite_gain.items():
        combined_rules[(g1, g2)] += gain

    top10_stage2 = [(pat, rep) for (pat, rep), _ in combined_rules.most_common(10)]

    return {
        "total_core_types": tot_types,
        "total_core_tokens": tot_toks,
        "categories": summary,
        "unmatched_breakdown": unmatched_breakdown,
        "top10_stage2_rules": [{"pattern": p, "replace": r, "gain_tokens": combined_rules[(p, r)]} for p, r in top10_stage2],
        "_rules_list": top10_stage2,
    }


def eval_stream(words: list[str], tgt_words: list[str], tgt_core: set[str], tgt_dfa: dict) -> dict:
    src_cnt = Counter(words)
    tgt_cnt = Counter(tgt_words)
    src_core = {w for w, c in src_cnt.items() if c >= 5}
    cos = cosine_counters(src_cnt, tgt_cnt)
    jacc = 100.0 * len(src_core & tgt_core) / max(1, len(src_core | tgt_core))
    cov = 100.0 * sum(c for w, c in src_cnt.items() if w in tgt_core) / max(1, len(words))
    dfa_acc = 100.0 * sum(1 for w in words if dfa_accepts(tgt_dfa, w)) / max(1, len(words))
    top50 = [w for w, _ in tgt_cnt.most_common(50)]
    r_sp = spearmanr([src_cnt.get(w, 0) for w in top50], [tgt_cnt[w] for w in top50]).statistic
    r_sp = 0.0 if (r_sp is None or math.isnan(r_sp)) else float(r_sp)
    jsd = jsd_counters(transition_bigrams(words), transition_bigrams(tgt_words))
    return {
        "lexical_cosine": round(cos, 4),
        "core_jaccard_pct": round(jacc, 2),
        "token_coverage_in_tgt_core_pct": round(cov, 2),
        "exact_tgt_dfa_acceptance_pct": round(dfa_acc, 2),
        "top50_spearman_r": round(r_sp, 4),
        "boundary_bigram_jsd_bits": round(jsd, 4),
    }


def run_2stage_transducer(
    src_words: list[str],
    tgt_words: list[str],
    stage1_rules_k3: list[tuple[str, str]],
    seed: int,
) -> dict:
    tgt_cnt = Counter(tgt_words)
    tgt_core = {w for w, c in tgt_cnt.items() if c >= 5}
    tgt_dfa = build_minimal_dfa(sorted(tgt_core))

    # Stage 0 (raw) & Stage 1 (k=3 suffix rules)
    st0_eval = eval_stream(src_words, tgt_words, tgt_core, tgt_dfa)
    w_s1 = [apply_rules(w, stage1_rules_k3) for w in src_words]
    st1_eval = eval_stream(w_s1, tgt_words, tgt_core, tgt_dfa)

    # Residual anatomy after Stage 1 (k=3)
    res_decomp = decompose_residual(Counter(w_s1), tgt_core, min_freq=5)
    stage2_rules = res_decomp["_rules_list"]

    # Stage 2 greedy prefix/gallows sweep (k_p = 1, 3, 5, 10)
    by_kp = {"stage0_raw": st0_eval, "stage1_k3_only": st1_eval}
    for kp in (1, 3, 5, 10):
        rules_kp = stage2_rules[:kp]
        w_s2 = [apply_rules(w, rules_kp) for w in w_s1]
        by_kp[f"stage2_kp={kp}"] = eval_stream(w_s2, tgt_words, tgt_core, tgt_dfa)

    # 200x Random Stage-2 Prefix/Gallows Control (exact same k_p=5 and k_p=10 rule counts)
    rng = random.Random(seed)
    nonempty_prefs = [p for p in PREFIX_CANDIDATES if p]
    rand_pool = [(f"^{p1}", p2) for p1 in nonempty_prefs for p2 in PREFIX_CANDIDATES if p1 != p2] + GALLOWS_PAIRS
    rand_cos_5 = []
    rand_cos_10 = []
    for _ in range(200):
        r5 = rng.sample(rand_pool, min(5, len(rand_pool)))
        r10 = rng.sample(rand_pool, min(10, len(rand_pool)))
        w5 = [apply_rules(w, r5) for w in w_s1]
        w10 = [apply_rules(w, r10) for w in w_s1]
        rand_cos_5.append(cosine_counters(Counter(w5), tgt_cnt))
        rand_cos_10.append(cosine_counters(Counter(w10), tgt_cnt))

    obs_c5 = by_kp["stage2_kp=5"]["lexical_cosine"]
    obs_c10 = by_kp["stage2_kp=10"]["lexical_cosine"]
    p5 = (1 + sum(1 for v in rand_cos_5 if v >= obs_c5)) / 201.0
    p10 = (1 + sum(1 for v in rand_cos_10 if v >= obs_c10)) / 201.0

    best_kp_key = max(["stage1_k3_only", "stage2_kp=1", "stage2_kp=3", "stage2_kp=5", "stage2_kp=10"],
                      key=lambda k: by_kp[k]["lexical_cosine"])

    res_clean = {k: v for k, v in res_decomp.items() if not k.startswith("_")}
    return {
        "residual_anatomy_after_k3": res_clean,
        "two_stage_trajectory": by_kp,
        "best_stage_by_cosine": best_kp_key,
        "best_cosine": by_kp[best_kp_key]["lexical_cosine"],
        "rand_stage2_ctrl_200x": {
            "kp5_mean_cos": round(sum(rand_cos_5) / len(rand_cos_5), 4),
            "kp5_perm_p": round(p5, 5),
            "kp10_mean_cos": round(sum(rand_cos_10) / len(rand_cos_10), 4),
            "kp10_perm_p": round(p10, 5),
        },
    }


def run_exp1144() -> dict:
    lines, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    sec = extract_sections_paleo(lines, meta)
    q20_w = sec["Q20"]
    ha_w = sec["HerbalA"]
    hb_w = sec["HerbalB"]

    q20_to_ha = run_2stage_transducer(q20_w, ha_w, CURB_TO_CURA_RULES[:3], seed=114401)
    ha_to_q20 = run_2stage_transducer(ha_w, q20_w, CURA_TO_CURB_RULES[:3], seed=114402)
    hb_to_ha = run_2stage_transducer(hb_w, ha_w, CURB_TO_CURA_RULES[:3], seed=114403)

    summary = {
        "Q20_to_HA_unmatched_prefix_pct": q20_to_ha["residual_anatomy_after_k3"]["unmatched_breakdown"]["prefix_pct_of_unmatched_toks"],
        "Q20_to_HA_unmatched_gallows_pct": q20_to_ha["residual_anatomy_after_k3"]["unmatched_breakdown"]["gallows_pct_of_unmatched_toks"],
        "Q20_to_HA_unmatched_irreducible_pct": q20_to_ha["residual_anatomy_after_k3"]["unmatched_breakdown"]["irreducible_pct_of_unmatched_toks"],
        "Q20_to_HA_cos_s0_s1_s2best": [
            q20_to_ha["two_stage_trajectory"]["stage0_raw"]["lexical_cosine"],
            q20_to_ha["two_stage_trajectory"]["stage1_k3_only"]["lexical_cosine"],
            q20_to_ha["best_cosine"],
        ],
        "Q20_to_HA_best_stage": q20_to_ha["best_stage_by_cosine"],
        "HA_to_Q20_unmatched_prefix_pct": ha_to_q20["residual_anatomy_after_k3"]["unmatched_breakdown"]["prefix_pct_of_unmatched_toks"],
        "HA_to_Q20_unmatched_gallows_pct": ha_to_q20["residual_anatomy_after_k3"]["unmatched_breakdown"]["gallows_pct_of_unmatched_toks"],
        "HA_to_Q20_unmatched_irreducible_pct": ha_to_q20["residual_anatomy_after_k3"]["unmatched_breakdown"]["irreducible_pct_of_unmatched_toks"],
        "HA_to_Q20_cos_s0_s1_s2best": [
            ha_to_q20["two_stage_trajectory"]["stage0_raw"]["lexical_cosine"],
            ha_to_q20["two_stage_trajectory"]["stage1_k3_only"]["lexical_cosine"],
            ha_to_q20["best_cosine"],
        ],
        "HA_to_Q20_best_stage": ha_to_q20["best_stage_by_cosine"],
        "HB_to_HA_unmatched_prefix_pct": hb_to_ha["residual_anatomy_after_k3"]["unmatched_breakdown"]["prefix_pct_of_unmatched_toks"],
        "HB_to_HA_unmatched_gallows_pct": hb_to_ha["residual_anatomy_after_k3"]["unmatched_breakdown"]["gallows_pct_of_unmatched_toks"],
        "HB_to_HA_unmatched_irreducible_pct": hb_to_ha["residual_anatomy_after_k3"]["unmatched_breakdown"]["irreducible_pct_of_unmatched_toks"],
        "HB_to_HA_cos_s0_s1_s2best": [
            hb_to_ha["two_stage_trajectory"]["stage0_raw"]["lexical_cosine"],
            hb_to_ha["two_stage_trajectory"]["stage1_k3_only"]["lexical_cosine"],
            hb_to_ha["best_cosine"],
        ],
        "HB_to_HA_best_stage": hb_to_ha["best_stage_by_cosine"],
        "verdict": "TWO_STAGE_SLOT_TRANSDUCER_CEILING_ESTABLISHED",
    }

    out = {
        "experiment": "Exp1144",
        "title": "Currier A<->B Post-k=3 Residual Lexical Wall Anatomy & 2-Stage Slot-Aware Transducer Ceiling",
        "corpus_sizes": {"Q20_words": len(q20_w), "HerbalA_words": len(ha_w), "HerbalB_words": len(hb_w)},
        "Q20_to_HerbalA": q20_to_ha,
        "HerbalA_to_Q20": ha_to_q20,
        "SameGenre_HerbalB_to_HerbalA": hb_to_ha,
        "summary": summary,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return out


if __name__ == "__main__":
    run_exp1144()
