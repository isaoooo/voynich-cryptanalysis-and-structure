#!/usr/bin/env python3
"""
Exp781 (Core Bet): Minimal Zero-Meaning Parent-Mutation Generator (Hoax8)
vs Real MS 408 & Abjad Medieval Latin Across ALL 5 New Layer-3/4 Walls
=========================================================================
Exp769-Exp778 uncovered 5 sharp Layer-3/4 walls separating MS 408 from
length-matched Abjad Medieval Latin:
  W1 (Exp770): S3 (Lev>1) within-folio repeat collapse (MS 408 ~0.8% vs Latin ~8.0%)
  W2 (Exp772): S2 (Lev==1) same-folio Ranks 31..100 parent co-occurrence excess
  W3 (Exp774): Frequency-controlled Parent-First temporal order excess
  W4 (Exp777): Zero-leakage Odd/Even reverse-collapse r=0->r=2 Top-1 multiplier
  W5 (Exp778): Blind interior stem-order bits after de-mutation (~-0.6b vs +0.86b)

Here we build Hoax8 — a minimal, ZERO-MEANING procedural generator using ONLY:
  (a) Section-weighted Top-100 core stems (30 function + 70 content cores),
  (b) Per-folio active parent subset + Parent-First 1-2 char DAG-compliant
      mutations (+e/+o/+l/+d insertions & c->s, k->t/f/p swaps),
  (c) Order-free within-line token emission (zero syntax, zero semantics).

We evaluate MS 408, Hoax8, and Abjad Medieval Latin on the EXACT SAME 5-Wall
pipeline and honestly report both passes and any residual mismatch!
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
from exp770_770exp_milestone_length_matched_abjad_latin_and_lev1_control import to_abjad
from exp777_reverse_collapse_radius_lev1_vs_lev2_saturation_test import run_radius_sweep
from exp778_245fig_milestone_demutated_core_lexicon_order_bits_and_bridge import (
    blind_interior_order_bits,
    demutate_folios,
)


def evaluate_5_walls(docs_lines: list[tuple[str, list[list[str]]]], seed: int = 781) -> dict:
    """Run the exact same 5-wall suite on any (section, list-of-lines) corpus."""
    rng = np.random.default_rng(seed)
    all_cnt = Counter(w for _, lns in docs_lines for ln in lns for w in ln if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = top100 - top30

    p1_r31 = {}
    is_lev1_any = set()
    for s in all_cnt:
        if s in top100 or len(s) < 3:
            continue
        if any(lev(s, t) == 1 for t in top100):
            is_lev1_any.add(s)
        ps = [t for t in r31_100 if lev(s, t) == 1]
        if ps:
            p1_r31[s] = ps

    # W1: S3 (Lev>1 from Top-100) within-folio repeat rate
    s3_rep = s3_tot = 0
    for _, lns in docs_lines:
        c = Counter(w for ln in lns for w in ln if len(w) >= 3 and w not in top100 and w not in is_lev1_any)
        for cnt in c.values():
            s3_tot += 1
            if cnt >= 2:
                s3_rep += 1
    w1_s3_rep = round(100.0 * s3_rep / max(s3_tot, 1), 2)

    # W2: S2 (Lev==1 from R31..100) same-folio parent co-occurrence vs within-section shuffle
    sec_idx = defaultdict(list)
    fol_s2 = []
    fol_act = []
    for i, (sec, lns) in enumerate(docs_lines):
        sec_idx[sec].append(i)
        ws = [w for ln in lns for w in ln]
        fol_s2.append([w for w in ws if w in p1_r31])
        fol_act.append({w for w in ws if w in r31_100})

    def coocc_rate(perm_map: list[int]) -> float:
        hits = tot = 0
        for i in range(len(docs_lines)):
            ap = fol_act[perm_map[i]]
            for w in fol_s2[i]:
                tot += 1
                if any(p in ap for p in p1_r31[w]):
                    hits += 1
        return 100.0 * hits / max(tot, 1)

    obs_w2 = coocc_rate(list(range(len(docs_lines))))
    n_perm = 200
    nulls_w2 = []
    for _ in range(n_perm):
        pm = list(range(len(docs_lines)))
        for idxs in sec_idx.values():
            shuf = list(idxs)
            rng.shuffle(shuf)
            for a, b in zip(idxs, shuf):
                pm[a] = b
        nulls_w2.append(coocc_rate(pm))
    nulls_w2 = np.array(nulls_w2)
    w2_delta = round(obs_w2 - float(nulls_w2.mean()), 2)
    w2_z = round((obs_w2 - float(nulls_w2.mean())) / max(float(nulls_w2.std(ddof=1)), 1e-9), 2)

    # W3: Frequency-controlled Parent-First temporal order (Exp774)
    pf_obs = pf_tot = 0
    pf_exp = 0.0
    for _, lns in docs_lines:
        ws = [w for ln in lns for w in ln]
        first_pos = {}
        cnt_f = Counter(ws)
        for idx, w in enumerate(ws):
            if w not in first_pos:
                first_pos[w] = idx
        active_p = {w for w in ws if w in r31_100}
        seen_s = set()
        for w in ws:
            if w in p1_r31 and w not in seen_s:
                ps = [p for p in p1_r31[w] if p in active_p]
                if ps:
                    seen_s.add(w)
                    best_p = max(ps, key=lambda x: all_cnt[x])
                    pf_tot += 1
                    if first_pos[best_p] < first_pos[w]:
                        pf_obs += 1
                    cp, cs = cnt_f[best_p], cnt_f[w]
                    pf_exp += cp / (cp + cs)
    obs_pf_pct = 100.0 * pf_obs / max(pf_tot, 1)
    exp_pf_pct = 100.0 * pf_exp / max(pf_tot, 1)
    w3_delta = round(obs_pf_pct - exp_pf_pct, 2)
    # Binomial approx z-score
    p0 = pf_exp / max(pf_tot, 1)
    se = np.sqrt(max(p0 * (1.0 - p0) / max(pf_tot, 1), 1e-9))
    w3_z = round(((pf_obs / max(pf_tot, 1)) - p0) / se, 2)

    # W4: Zero-leakage r=0->r=2 reverse-collapse Top-1 ratio & cosine gain (Exp777)
    rad = run_radius_sweep(docs_lines)
    r0_t1, r2_t1 = rad["r0"]["odd_even_top1_pct"], rad["r2"]["odd_even_top1_pct"]
    w4_ratio = round(r2_t1 / max(r0_t1, 0.01), 2)
    w4_cos_gain_pct = round(100.0 * (rad["r2"]["odd_even_cos"] - rad["r0"]["odd_even_cos"]) / max(rad["r0"]["odd_even_cos"], 1e-6), 1)

    # W5: Blind interior stem-order bits after de-mutation (Exp778)
    raw_fols = [lns for _, lns in docs_lines]
    dem_fols = demutate_folios(raw_fols)
    w5_bits = blind_interior_order_bits(dem_fols)

    return {
        "W1_s3_within_folio_repeat_pct": w1_s3_rep,
        "W2_s2_parent_coocc_delta_pp": w2_delta,
        "W2_s2_parent_coocc_z": w2_z,
        "W3_parent_first_delta_pp": w3_delta,
        "W3_parent_first_z": w3_z,
        "W4_r2_over_r0_top1_ratio": w4_ratio,
        "W4_r0_top1_pct": r0_t1,
        "W4_r2_top1_pct": r2_t1,
        "W4_r2_cos_gain_pct": w4_cos_gain_pct,
        "W5_demutated_interior_order_bits": w5_bits,
    }


def generate_hoax8(ms_docs: list[tuple[str, list[list[str]]]], seed: int = 781) -> list[tuple[str, list[list[str]]]]:
    """Minimal Zero-Meaning Parent-Mutation Generator (Hoax8)."""
    rng = np.random.default_rng(seed)
    all_cnt = Counter(w for _, lns in ms_docs for ln in lns for w in ln if len(w) >= 3)
    top30 = [w for w, _ in all_cnt.most_common(30)]
    top100 = [w for w, _ in all_cnt.most_common(100)]
    top30_set, top100_set = set(top30), set(top100)
    r31_100 = [w for w in top100 if w not in top30_set]

    # Section-level weights over Top-30 and Ranks 31..100
    sec_t30 = defaultdict(Counter)
    sec_r31 = defaultdict(Counter)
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

    # Empirical mutation alphabet (Exp776)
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
        # 42% INS, 58% SUB (matching Exp774/Exp776)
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
        # Rare unlinked S3 stem (Lev>2 from Top-100)
        L = int(rng.integers(5, 8))
        return "".join(rng.choice(bg_alpha, size=L))

    hoax_docs = []
    for sec, lns in ms_docs:
        # Draw section-weighted Top-30 and a folio-local active subset of 14..20 Ranks 31..100 parents
        t30_w = np.array([sec_t30[sec][w] + 0.5 for w in top30], dtype=float)
        t30_w /= t30_w.sum()
        r31_w = np.array([sec_r31[sec][w] + 0.2 for w in r31_100], dtype=float)
        r31_w /= r31_w.sum()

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
                    # Function core (Top-30)
                    nl.append(top30[int(rng.choice(len(top30), p=t30_w))])
                elif u < 0.91:
                    # Content core: choose an active folio parent
                    p = act_parents[int(rng.choice(len(act_parents), p=act_p_w))]
                    if p not in seen_parents:
                        # Parent-First: first occurrence is usually the unmutated parent
                        if rng.random() < 0.78:
                            seen_parents.add(p)
                            nl.append(p)
                        else:
                            nl.append(mutate_once(p))
                    else:
                        # Once parent is active on folio: 32% repeat parent, 44% 1-char mut, 24% 2-char mut
                        v = rng.random()
                        if v < 0.32:
                            nl.append(p)
                        elif v < 0.76:
                            nl.append(mutate_once(p))
                        else:
                            nl.append(mutate_once(mutate_once(p)))
                else:
                    # 9% rare unlinked S3 stem
                    nl.append(random_s3_stem())
            new_lns.append(nl)
        hoax_docs.append((sec, new_lns))
    return hoax_docs


def run_exp781() -> dict:
    print("=== Exp781 (Core Bet): Hoax8 Parent-Mutation Generator vs MS 408 & Abjad Latin (5 New Walls) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lines = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    ms_docs = [(fol_sec[f], fol_lines[f]) for f in sorted(fol_lines.keys()) if len(fol_lines[f]) >= 6 and sum(len(l) for l in fol_lines[f]) >= 40]
    hoax8_docs = generate_hoax8(ms_docs, seed=781)

    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_ws = [to_abjad(w) for w in lat_json["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and to_abjad(w)]
    apicius_ws = [to_abjad(w) for w in lat_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha() and to_abjad(w)]
    celsus_ws = [to_abjad(w) for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and to_abjad(w)]
    lat_docs = []
    for sec, ws in [("Macer", macer_ws), ("Apicius", apicius_ws), ("Celsus", celsus_ws)]:
        for i in range(0, min(len(ws) - 160, 50 * 160), 160):
            blk = ws[i : i + 160]
            lns = [blk[j : j + 8] for j in range(0, len(blk), 8)]
            lat_docs.append((sec, lns))

    ms_w = evaluate_5_walls(ms_docs, seed=781)
    h8_w = evaluate_5_walls(hoax8_docs, seed=782)
    lat_w = evaluate_5_walls(lat_docs, seed=783)

    # Strict 5-wall pass criteria (Hoax8 must match MS 408's qualitative & quantitative regime vs Latin)
    checks = {
        "W1_s3_repeat_low": h8_w["W1_s3_within_folio_repeat_pct"] < 2.0,
        "W2_s2_coocc_strong": h8_w["W2_s2_parent_coocc_z"] >= 3.0 and h8_w["W2_s2_parent_coocc_delta_pp"] >= 3.0,
        "W3_parent_first_pos": h8_w["W3_parent_first_z"] >= 1.65 and h8_w["W3_parent_first_delta_pp"] >= 2.0,
        "W4_r2_boosts_top1": h8_w["W4_r2_over_r0_top1_ratio"] >= 1.25 and h8_w["W4_r2_cos_gain_pct"] >= 15.0,
        "W5_interior_order_zero": h8_w["W5_demutated_interior_order_bits"] <= 0.0,
    }
    n_pass = sum(checks.values())

    for name, d in [("MS 408", ms_w), ("Hoax8 ", h8_w), ("Latin ", lat_w)]:
        print(
            f"  {name}: W1(S3rep)={d['W1_s3_within_folio_repeat_pct']:4.2f}% | "
            f"W2(CoOcc)={d['W2_s2_parent_coocc_delta_pp']:+5.2f}pp(z={d['W2_s2_parent_coocc_z']:+5.2f}) | "
            f"W3(PF)={d['W3_parent_first_delta_pp']:+5.2f}pp(z={d['W3_parent_first_z']:+4.2f}) | "
            f"W4(r2/r0)={d['W4_r2_over_r0_top1_ratio']:4.2f}x(cos{d['W4_r2_cos_gain_pct']:+5.1f}%) | "
            f"W5(Ord)={d['W5_demutated_interior_order_bits']:+6.3f}b"
        )
    print(f"  Hoax8 5-Wall Scorecard: {n_pass}/5 PASS -> {checks}")

    res = {
        "experiment": "Exp781_Hoax8_Parent_Mutation_Generator_vs_MS408_5_New_Walls",
        "ms408": ms_w,
        "hoax8": h8_w,
        "abjad_latin": lat_w,
        "hoax8_5wall_checks": checks,
        "hoax8_pass_count": n_pass,
    }
    out_p = ROOT / "results/exp781_hoax8_parent_mutation_generator_vs_ms408_5_new_walls.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp781()
