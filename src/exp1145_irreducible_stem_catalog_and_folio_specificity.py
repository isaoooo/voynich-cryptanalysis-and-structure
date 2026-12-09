#!/usr/bin/env python3
"""
Exp1145 (v15.248.0): Complete Catalog of Section-Specific Irreducible Stems (24.5-41.5%
from Exp1144) & Rigorous Folio-Specificity / Content-Wordness Audit.

Extracts every core word (f >= 5 after Stage-1 k=3 suffix rewrite) across Herbal A,
Herbal B, Stars Q20, and Balneo Q13 that remains unmatched even after prefix-slot switch
and bench/plain gallows swap, saves the full catalog to:
  results/exp1145_irreducible_stem_catalog.json

Evaluates whether these irreducible stems behave as genuine folio-specific content words
(herb/recipe/substance names spiking on 1-2 folios) vs low-frequency noise under TWO
frequency-matched controls:
  (A) Frequency-matched Shared Core Stems within the exact same section (200x matched draws)
  (B) Within-Section Folio- & Paragraph-Shuffle Null (200x exact-frequency permutation)
across three metric families:
  1. Folio concentration: single-folio max share, normalized folio entropy, folio Gini
  2. Burstiness: within-folio repeat rate, within-paragraph repeat rate
  3. Slot bias: @L label rate, P0 paragraph-initial rate, W0 line-initial rate, medial rate
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import COMPLETE_11_Q20
from exp1141_currier_ab_minimal_10edge_rewiring_transducer_audit import (
    CURA_TO_CURB_RULES,
    CURB_TO_CURA_RULES,
    apply_rules,
)
from exp1144_currier_ab_residual_wall_and_2stage_transducer import (
    GALLOWS_PAIRS,
    PREFIX_CANDIDATES,
)

ZL_PATH = ROOT / "data/ZL3b-n.txt"
OUT_JSON = ROOT / "results/exp1145_irreducible_stem_catalog.json"


def gini_coeff(counts: list[int], n_slots: int) -> float:
    """Gini coefficient across all n_slots folios (including 0-count folios)."""
    if n_slots <= 1:
        return 0.0
    total = sum(counts)
    if total <= 0:
        return 0.0
    arr = sorted(counts + [0] * max(0, n_slots - len(counts)))
    n = len(arr)
    cum = 0.0
    for i, x in enumerate(arr, 1):
        cum += (2 * i - n - 1) * x
    return cum / (n * total)


def norm_entropy(counts: list[int], n_slots: int) -> float:
    """Normalized Shannon entropy H / log2(n_slots) across folios."""
    if n_slots <= 1:
        return 0.0
    total = sum(counts)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h / math.log2(n_slots)


def classify_stage1_word(w_s1: str, tgt_core: set[str]) -> str:
    """Classify a post-Stage-1 core word using Exp1144's exact 4-way taxonomy."""
    if w_s1 in tgt_core:
        return "matched_exact"
    for p1 in PREFIX_CANDIDATES:
        if p1 and not w_s1.startswith(p1):
            continue
        stem = w_s1[len(p1):]
        if len(stem) < 2:
            continue
        for p2 in PREFIX_CANDIDATES:
            if p1 == p2:
                continue
            if (p2 + stem) in tgt_core:
                return "prefix_slot_switch"
    for g1, g2 in GALLOWS_PAIRS:
        if g1 in w_s1 and w_s1.replace(g1, g2, 1) in tgt_core:
            return "gallows_swap"
    return "irreducible_stem"


def get_section_tag(fol: str, m: dict) -> str | None:
    fol_base = fol[:-1]
    sec = m.get("I", "?")
    lang = m.get("L", "?")
    if fol_base in COMPLETE_11_Q20:
        return "Q20"
    if sec == "H" and lang == "A":
        return "HerbalA"
    if sec == "H" and lang == "B":
        return "HerbalB"
    if sec == "B":
        return "BalneoQ13"
    return None


def compute_word_metrics(
    target_words: list[str],
    folio_counts_map: dict[str, Counter],
    para_counts_map: dict[str, Counter],
    slot_counts_map: dict[str, Counter],
    n_folios: int,
) -> list[dict]:
    rows = []
    for w in target_words:
        fc = folio_counts_map[w]
        pc = para_counts_map[w]
        sc = slot_counts_map[w]
        tot_p = sum(fc.values())
        if tot_p <= 0:
            continue
        cvals = list(fc.values())
        top_fol, top_cnt = fc.most_common(1)[0]
        max_share = top_cnt / tot_p
        n_ent = norm_entropy(cvals, n_folios)
        gini = gini_coeff(cvals, n_folios)
        fol_rep = sum(c - 1 for c in cvals) / tot_p
        para_rep = sum(c - 1 for c in pc.values()) / max(1, sum(pc.values()))

        tot_all_slots = sum(sc.values())
        lbl_rate = sc["L"] / max(1, tot_all_slots)
        p_only = sc["P0"] + sc["W0"] + sc["MED"]
        p0_rate = sc["P0"] / max(1, p_only)
        w0_rate = sc["W0"] / max(1, p_only)
        med_rate = sc["MED"] / max(1, p_only)

        rows.append({
            "stem_s1": w,
            "freq_p": int(tot_p),
            "freq_all_loci": int(tot_all_slots),
            "n_folios": len(fc),
            "top_folio": top_fol,
            "top_folio_count": int(top_cnt),
            "single_folio_max_share": round(max_share, 4),
            "norm_folio_entropy": round(n_ent, 4),
            "folio_gini": round(gini, 4),
            "within_folio_repeat_rate": round(fol_rep, 4),
            "within_para_repeat_rate": round(para_rep, 4),
            "label_L_rate": round(lbl_rate, 4),
            "P0_rate": round(p0_rate, 4),
            "W0_rate": round(w0_rate, 4),
            "medial_rate": round(med_rate, 4),
            "folio_counts": dict(fc.most_common()),
        })
    return rows


def aggregate_metric_means(rows: list[dict]) -> dict:
    keys = [
        "freq_p",
        "single_folio_max_share",
        "norm_folio_entropy",
        "folio_gini",
        "within_folio_repeat_rate",
        "within_para_repeat_rate",
        "label_L_rate",
        "P0_rate",
        "W0_rate",
        "medial_rate",
    ]
    if not rows:
        return {k: 0.0 for k in keys}
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}


def freq_matched_shared_control(
    irred_rows: list[dict],
    shared_rows: list[dict],
    n_draws: int = 200,
    seed: int = 114501,
) -> dict:
    """
    For each irreducible stem of frequency f, sample a shared core stem whose frequency is
    within the closest available log-frequency neighborhood (using a tight candidate pool
    of the 5 closest-frequency shared stems) across n_draws replicates.
    """
    if not irred_rows or not shared_rows:
        return {"available": False}
    rng = random.Random(seed)
    shared_sorted = sorted(shared_rows, key=lambda r: r["freq_p"])

    # Precompute closest-5 frequency-matched candidates for each irreducible stem
    cand_pools = []
    for ir in irred_rows:
        f = ir["freq_p"]
        ranked = sorted(shared_sorted, key=lambda sr: abs(math.log(sr["freq_p"] + 0.5) - math.log(f + 0.5)))
        cand_pools.append(ranked[: min(5, len(ranked))])

    keys = [
        "freq_p",
        "single_folio_max_share",
        "norm_folio_entropy",
        "folio_gini",
        "within_folio_repeat_rate",
        "within_para_repeat_rate",
        "label_L_rate",
        "P0_rate",
        "W0_rate",
        "medial_rate",
    ]
    obs_means = {k: float(np.mean([r[k] for r in irred_rows])) for k in keys}
    draw_means = {k: [] for k in keys}
    for _ in range(n_draws):
        sampled = [rng.choice(pool) for pool in cand_pools]
        for k in keys:
            draw_means[k].append(float(np.mean([r[k] for r in sampled])))

    # Also deterministic 1-to-1 nearest frequency-matched Mann-Whitney U test
    nearest_shared = [pool[0] for pool in cand_pools]
    out = {"available": True, "n_irred": len(irred_rows), "n_shared_pool": len(shared_rows), "metrics": {}}
    for k in keys:
        arr = np.array(draw_means[k], dtype=float)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        obs = obs_means[k]
        z = (obs - mu) / sd if sd > 1e-9 else 0.0
        p_ge = (1 + int(np.sum(arr >= obs))) / (n_draws + 1)
        p_le = (1 + int(np.sum(arr <= obs))) / (n_draws + 1)
        mw_p = float(
            mannwhitneyu(
                [r[k] for r in irred_rows],
                [r[k] for r in nearest_shared],
                alternative="two-sided",
            ).pvalue
        )
        out["metrics"][k] = {
            "irred_mean": round(obs, 4),
            "freq_matched_shared_mean": round(mu, 4),
            "delta_irred_minus_shared": round(obs - mu, 4),
            "z_vs_matched_draws": round(z, 3),
            "perm_p_greater": round(p_ge, 5),
            "perm_p_less": round(p_le, 5),
            "nearest_pair_mw_p": float(f"{mw_p:.3e}"),
        }
    return out


def folio_shuffle_null(
    tok_stream: list[tuple[str, str, int]],
    irred_set: set[str],
    shared_set: set[str],
    n_folios: int,
    n_shuf: int = 200,
    seed: int = 114510,
) -> dict:
    """
    Shuffle word identities across the exact folio and paragraph slots of the section
    (preserving exact global word frequencies and exact folio/paragraph token counts).
    """
    rng = random.Random(seed)
    words = [w for w, _, _ in tok_stream]
    folios = [f for _, f, _ in tok_stream]
    paras = [p for _, _, p in tok_stream]

    def eval_stream(w_list: list[str], target_set: set[str]) -> tuple[float, float, float, float, float]:
        fc_map: dict[str, Counter] = defaultdict(Counter)
        pc_map: dict[str, Counter] = defaultdict(Counter)
        for w, f, p in zip(w_list, folios, paras):
            if w in target_set:
                fc_map[w][f] += 1
                pc_map[w][p] += 1
        ms, ent, gin, frep, prep = [], [], [], [], []
        for w in target_set:
            fc = fc_map[w]
            tot = sum(fc.values())
            if tot <= 0:
                continue
            vals = list(fc.values())
            ms.append(max(vals) / tot)
            ent.append(norm_entropy(vals, n_folios))
            gin.append(gini_coeff(vals, n_folios))
            frep.append(sum(c - 1 for c in vals) / tot)
            pvals = list(pc_map[w].values())
            prep.append(sum(c - 1 for c in pvals) / max(1, sum(pvals)))
        return (
            float(np.mean(ms)),
            float(np.mean(ent)),
            float(np.mean(gin)),
            float(np.mean(frep)),
            float(np.mean(prep)),
        )

    obs_ir = eval_stream(words, irred_set)
    obs_sh = eval_stream(words, shared_set)
    null_ir = []
    null_sh = []
    w_copy = list(words)
    for _ in range(n_shuf):
        rng.shuffle(w_copy)
        null_ir.append(eval_stream(w_copy, irred_set))
        null_sh.append(eval_stream(w_copy, shared_set))

    names = [
        "single_folio_max_share",
        "norm_folio_entropy",
        "folio_gini",
        "within_folio_repeat_rate",
        "within_para_repeat_rate",
    ]
    res = {}
    arr_ir = np.array(null_ir)
    arr_sh = np.array(null_sh)
    for j, nm in enumerate(names):
        mu_i, sd_i = float(arr_ir[:, j].mean()), float(arr_ir[:, j].std(ddof=1))
        mu_s, sd_s = float(arr_sh[:, j].mean()), float(arr_sh[:, j].std(ddof=1))
        zi = (obs_ir[j] - mu_i) / max(1e-9, sd_i)
        zs = (obs_sh[j] - mu_s) / max(1e-9, sd_s)
        pi_ge = (1 + int(np.sum(arr_ir[:, j] >= obs_ir[j]))) / (n_shuf + 1)
        pi_le = (1 + int(np.sum(arr_ir[:, j] <= obs_ir[j]))) / (n_shuf + 1)
        res[nm] = {
            "irred_obs": round(obs_ir[j], 4),
            "irred_shuffle_null_mean": round(mu_i, 4),
            "irred_excess_over_null": round(obs_ir[j] - mu_i, 4),
            "irred_z_vs_null": round(zi, 3),
            "irred_p_ge": round(pi_ge, 5),
            "irred_p_le": round(pi_le, 5),
            "shared_obs": round(obs_sh[j], 4),
            "shared_shuffle_null_mean": round(mu_s, 4),
            "shared_excess_over_null": round(obs_sh[j] - mu_s, 4),
            "shared_z_vs_null": round(zs, 3),
        }
    return res


def run_exp1145() -> dict:
    lines, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)

    # 1. Collect paragraph tokens (with folio, para_id, slot) and label (@L) tokens per section
    sec_p_raw: dict[str, list[tuple[str, str, str, int, str]]] = defaultdict(list)  # (eva, paleo, fol, para_id, slot)
    sec_l_raw: dict[str, list[tuple[str, str, str]]] = defaultdict(list)            # (eva, paleo, fol)
    sec_folios: dict[str, set[str]] = defaultdict(set)

    para_id = 0
    for ln in lines:
        fol = ln.folio
        m = meta.get(fol, {})
        stag = get_section_tag(fol, m)
        if stag is None:
            continue
        toks = [t.word for t in ln.tokens if t.word and t.word.isalpha()]
        if not toks:
            continue
        if ln.locus_class == "P":
            sec_folios[stag].add(fol)
            if ln.is_para_start_line:
                para_id += 1
            for idx, w_eva in enumerate(toks):
                w_pal = to_paleo_1glyph(w_eva)
                if not w_pal:
                    continue
                if idx == 0 and ln.is_para_start_line:
                    slot = "P0"
                elif idx == 0:
                    slot = "W0"
                else:
                    slot = "MED"
                sec_p_raw[stag].append((w_eva, w_pal, fol, para_id, slot))
        elif ln.locus_class == "L":
            for w_eva in toks:
                w_pal = to_paleo_1glyph(w_eva)
                if w_pal:
                    sec_l_raw[stag].append((w_eva, w_pal, fol))

    # Build raw paleo core sets (f >= 5) for targets (HerbalA and Q20)
    sec_core_raw = {}
    for stag, items in sec_p_raw.items():
        cnt = Counter(p for _, p, _, _, _ in items)
        sec_core_raw[stag] = {w for w, c in cnt.items() if c >= 5}

    # Section -> (target_section, stage1_rules)
    configs = [
        ("HerbalA", "Q20", CURA_TO_CURB_RULES[:3], 114501),
        ("HerbalB", "HerbalA", CURB_TO_CURA_RULES[:3], 114502),
        ("Q20", "HerbalA", CURB_TO_CURA_RULES[:3], 114503),
        ("BalneoQ13", "HerbalA", CURB_TO_CURA_RULES[:3], 114504),
    ]

    sections_out = {}
    catalog_by_section = {}

    for stag, tgt_sec, s1_rules, seed in configs:
        tgt_core = sec_core_raw[tgt_sec]
        n_folios = len(sec_folios[stag])

        # Transform paragraph stream through Stage-1 k=3 rules
        tok_stream = []  # (w_s1, fol, pid)
        fc_map: dict[str, Counter] = defaultdict(Counter)
        pc_map: dict[str, Counter] = defaultdict(Counter)
        sc_map: dict[str, Counter] = defaultdict(Counter)
        eva_forms: dict[str, Counter] = defaultdict(Counter)
        pal_forms: dict[str, Counter] = defaultdict(Counter)

        for w_eva, w_pal, fol, pid, slot in sec_p_raw[stag]:
            w_s1 = apply_rules(w_pal, s1_rules)
            tok_stream.append((w_s1, fol, pid))
            fc_map[w_s1][fol] += 1
            pc_map[w_s1][pid] += 1
            sc_map[w_s1][slot] += 1
            eva_forms[w_s1][w_eva] += 1
            pal_forms[w_s1][w_pal] += 1

        for w_eva, w_pal, fol in sec_l_raw[stag]:
            w_s1 = apply_rules(w_pal, s1_rules)
            sc_map[w_s1]["L"] += 1

        s1_cnt = Counter(w for w, _, _ in tok_stream)
        core_words = sorted([w for w, c in s1_cnt.items() if c >= 5], key=lambda w: -s1_cnt[w])

        cat_groups: dict[str, list[str]] = defaultdict(list)
        for w in core_words:
            cat_groups[classify_stage1_word(w, tgt_core)].append(w)

        irred_words = cat_groups["irreducible_stem"]
        shared_words = cat_groups["matched_exact"]
        prefix_words = cat_groups["prefix_slot_switch"]
        gallows_words = cat_groups["gallows_swap"]

        irred_rows = compute_word_metrics(irred_words, fc_map, pc_map, sc_map, n_folios)
        shared_rows = compute_word_metrics(shared_words, fc_map, pc_map, sc_map, n_folios)
        prefix_rows = compute_word_metrics(prefix_words, fc_map, pc_map, sc_map, n_folios)

        # Attach EVA / paleo surface forms to catalog rows
        for r in irred_rows:
            w = r["stem_s1"]
            r["top_eva_forms"] = [x for x, _ in eva_forms[w].most_common(4)]
            r["top_paleo_forms"] = [x for x, _ in pal_forms[w].most_common(3)]

        # Frequency-matched shared control & folio-shuffle null
        fm_ctrl = freq_matched_shared_control(irred_rows, shared_rows, n_draws=200, seed=seed)
        shuf_ctrl = folio_shuffle_null(
            tok_stream, set(irred_words), set(shared_words), n_folios, n_shuf=200, seed=seed + 100
        )

        # Count strongly folio-spiking stems (single-folio share >= 0.50 or >= 0.35)
        n_spike50 = sum(1 for r in irred_rows if r["single_folio_max_share"] >= 0.50)
        n_spike35 = sum(1 for r in irred_rows if r["single_folio_max_share"] >= 0.35)
        sh_spike50 = sum(1 for r in shared_rows if r["single_folio_max_share"] >= 0.50)

        tot_core_toks = sum(s1_cnt[w] for w in core_words)
        unm_toks = tot_core_toks - sum(s1_cnt[w] for w in shared_words)
        irred_toks = sum(s1_cnt[w] for w in irred_words)

        sections_out[stag] = {
            "target_section": tgt_sec,
            "n_folios": n_folios,
            "total_p_tokens": len(tok_stream),
            "total_l_tokens": len(sec_l_raw[stag]),
            "core_counts": {
                "total_core_types": len(core_words),
                "matched_exact_types": len(shared_words),
                "prefix_switch_types": len(prefix_words),
                "gallows_swap_types": len(gallows_words),
                "irreducible_types": len(irred_words),
                "irreducible_tokens": int(irred_toks),
                "irreducible_pct_of_unmatched_toks": round(100.0 * irred_toks / max(1, unm_toks), 2),
                "irreducible_pct_of_core_toks": round(100.0 * irred_toks / max(1, tot_core_toks), 2),
            },
            "folio_spike_counts": {
                "irred_single_folio_ge_50pct": n_spike50,
                "irred_single_folio_ge_50pct_rate": round(100.0 * n_spike50 / max(1, len(irred_rows)), 2),
                "irred_single_folio_ge_35pct": n_spike35,
                "irred_single_folio_ge_35pct_rate": round(100.0 * n_spike35 / max(1, len(irred_rows)), 2),
                "shared_single_folio_ge_50pct": sh_spike50,
                "shared_single_folio_ge_50pct_rate": round(100.0 * sh_spike50 / max(1, len(shared_rows)), 2),
            },
            "group_means": {
                "irreducible_stems": aggregate_metric_means(irred_rows),
                "shared_core_stems_all": aggregate_metric_means(shared_rows),
                "prefix_switch_stems": aggregate_metric_means(prefix_rows),
            },
            "freq_matched_shared_control_200x": fm_ctrl,
            "folio_shuffle_null_200x": shuf_ctrl,
            "top15_most_folio_specific_irred": sorted(
                irred_rows, key=lambda r: (-r["single_folio_max_share"], -r["freq_p"])
            )[:15],
        }
        catalog_by_section[stag] = irred_rows

    # Build concise summary
    ha = sections_out["HerbalA"]
    hb = sections_out["HerbalB"]
    q20 = sections_out["Q20"]
    q13 = sections_out["BalneoQ13"]

    # Check if irreducible stems exceed freq-matched shared stems in folio concentration
    sig_conc = sum(
        1
        for sec_d in (ha, hb, q20, q13)
        if sec_d["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["perm_p_greater"] < 0.05
    )
    sig_shuf = sum(
        1
        for sec_d in (ha, hb, q20, q13)
        if sec_d["folio_shuffle_null_200x"]["single_folio_max_share"]["irred_p_ge"] < 0.01
    )
    verdict = (
        "IRREDUCIBLE_STEMS_CONFIRMED_FOLIO_SPECIFIC_CONTENT_LIKE"
        if (sig_conc >= 3 and sig_shuf >= 3)
        else (
            "MIXED_SECTION_DEPENDENT_FOLIO_SPECIFICITY"
            if (sig_conc >= 1 or sig_shuf >= 2)
            else "IRREDUCIBLE_STEMS_NOT_MORE_FOLIO_SPECIFIC_THAN_FREQ_MATCHED_SHARED"
        )
    )

    summary = {
        "total_irreducible_types_4sections": sum(
            sections_out[s]["core_counts"]["irreducible_types"] for s in ("HerbalA", "HerbalB", "Q20", "BalneoQ13")
        ),
        "HerbalA_irred_types": ha["core_counts"]["irreducible_types"],
        "HerbalA_irred_vs_fmShared_maxShare": [
            ha["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["irred_mean"],
            ha["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["freq_matched_shared_mean"],
            ha["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["perm_p_greater"],
        ],
        "HerbalA_irred_vs_fmShared_folioRep": [
            ha["freq_matched_shared_control_200x"]["metrics"]["within_folio_repeat_rate"]["irred_mean"],
            ha["freq_matched_shared_control_200x"]["metrics"]["within_folio_repeat_rate"]["freq_matched_shared_mean"],
            ha["freq_matched_shared_control_200x"]["metrics"]["within_folio_repeat_rate"]["perm_p_greater"],
        ],
        "HerbalA_irred_vs_shufNull_z": ha["folio_shuffle_null_200x"]["single_folio_max_share"]["irred_z_vs_null"],
        "HerbalB_irred_types": hb["core_counts"]["irreducible_types"],
        "HerbalB_irred_vs_fmShared_maxShare": [
            hb["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["irred_mean"],
            hb["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["freq_matched_shared_mean"],
            hb["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["perm_p_greater"],
        ],
        "Q20_irred_types": q20["core_counts"]["irreducible_types"],
        "Q20_irred_vs_fmShared_maxShare": [
            q20["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["irred_mean"],
            q20["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["freq_matched_shared_mean"],
            q20["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["perm_p_greater"],
        ],
        "Q20_irred_vs_shufNull_z": q20["folio_shuffle_null_200x"]["single_folio_max_share"]["irred_z_vs_null"],
        "BalneoQ13_irred_types": q13["core_counts"]["irreducible_types"],
        "BalneoQ13_irred_vs_fmShared_maxShare": [
            q13["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["irred_mean"],
            q13["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["freq_matched_shared_mean"],
            q13["freq_matched_shared_control_200x"]["metrics"]["single_folio_max_share"]["perm_p_greater"],
        ],
        "BalneoQ13_irred_vs_shufNull_z": q13["folio_shuffle_null_200x"]["single_folio_max_share"]["irred_z_vs_null"],
        "sections_sig_vs_freq_matched_shared": sig_conc,
        "sections_sig_vs_folio_shuffle_null": sig_shuf,
        "verdict": verdict,
    }

    out = {
        "experiment": "Exp1145",
        "title": "Complete Irreducible Stem Catalog (4 Sections) & Frequency-Matched Folio-Specificity / Content-Wordness Audit",
        "sections": sections_out,
        "full_irreducible_stem_catalog": catalog_by_section,
        "summary": summary,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return out


if __name__ == "__main__":
    run_exp1145()
