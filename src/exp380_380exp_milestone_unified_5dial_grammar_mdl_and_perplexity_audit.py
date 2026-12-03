#!/usr/bin/env python3
"""
Exp380: 380-EXPERIMENT MILESTONE — Unified Blind 5-Dial Generative Language Model (`Odd -> Even`
Folios) Measuring Exact Out-of-Sample Bits/Token Saved by Every Discovered Structural Layer!

Combines ALL verified 5-dial laws into a strictly blind predictive model (trained ONLY on Odd
folios, evaluated on held-out Even folios, `n ~ 100` folios, `~17,000` tokens) across 5 nested tiers:
  - Tier 0: Independent 5-Dial Marginals `sum_i -log2 P(Dial_i)`
  - Tier 1: + Within-Word 5-Dial Coupling `-log2 P(P, G, V, RF, S)` (smoothed unigram)
  - Tier 2: + Position & Zone Grammar (`Line-Initial/Medial/Final` + `Para-Start/Body`)
  - Tier 3: + Within-Line Cross-Word `S_{t-1} -> P_t` & `5-Dial` Transition Syntax (strictly
            reset at every physical line break!)
  - Tier 4: + Folio-Level Blind Topic Adaptation (estimated strictly from Top-Half of each Even
            folio, evaluated BLIND on Bottom-Half of the same Even folio!)

Tests whether EVERY SINGLE TIER delivers a statistically significant blind bits/token reduction
across held-out Even folios (paired Wilcoxon across folios)!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp380_380exp_milestone_unified_5dial_grammar_mdl_and_perplexity_audit.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp380() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Split prose lines strictly into Odd (train) vs Even (blind test) folios
    odd_lines = []
    even_by_folio = defaultdict(list)
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        tups = [_extract_5slots(w, sub_map) for w in ws]
        rec = (ln.folio, bool(ln.is_para_start_line), tups)
        if _fnum(ln.folio) % 2 == 1:
            odd_lines.append(rec)
        else:
            even_by_folio[ln.folio].append(rec)

    # ── Train strictly on Odd folios using Exact Factorized 5-Dial Chain Rule ──
    # P(P, G, V, RF, S) = P(P) * P(G|P) * P(V|P,G) * P(RF|P,G,V) * P(S|P,G,V,RF)
    # Every tier is an EXACT proper probability distribution summing to 1.0 over the entire 5-dial space!
    dial_c = [Counter() for _ in range(5)]
    dial_v = [set() for _ in range(5)]
    tot_odd = 0

    # Tier 1: Within-word chain-rule conditional counts
    c_g_p = defaultdict(Counter); n_g_p = Counter()
    c_v_pg = defaultdict(Counter); n_v_pg = Counter()
    c_rf_pgv = defaultdict(Counter); n_rf_pgv = Counter()
    c_s_pgvr = defaultdict(Counter); n_s_pgvr = Counter()
    c_s_vr = defaultdict(Counter); n_s_vr = Counter()

    # Tier 2: Strictly nested positional & 3-zone conditioning ctx = (pos, is_p0)
    ctx_p = defaultdict(Counter); ctx_n = Counter()
    ctx_gp = defaultdict(Counter); ctx_n_gp = Counter()
    ctx_vpg = defaultdict(Counter); ctx_n_vpg = Counter()
    ctx_rfpgv = defaultdict(Counter); ctx_n_rfpgv = Counter()
    ctx_spgvr = defaultdict(Counter); ctx_n_spgvr = Counter()

    # Tier 3: Strictly nested within-line S_{t-1} conditioning (reset at line break i == 0!)
    syn_p = defaultdict(Counter); syn_n_p = Counter()
    syn_gp = defaultdict(Counter); syn_n_gp = Counter()
    syn_vpg = defaultdict(Counter); syn_n_vpg = Counter()
    syn_rfpgv = defaultdict(Counter); syn_n_rfpgv = Counter()
    syn_spgvr = defaultdict(Counter); syn_n_spgvr = Counter()

    for f, is_p0, tups in odd_lines:
        n_w = len(tups)
        for i, tup in enumerate(tups):
            P, G, V, RF, S = tup
            tot_odd += 1
            pos = "INIT" if i == 0 else ("FIN" if i == n_w - 1 else "MED")
            ctx = (pos, is_p0)
            for d in range(5):
                dial_c[d][tup[d]] += 1
                dial_v[d].add(tup[d])

            c_g_p[P][G] += 1; n_g_p[P] += 1
            c_v_pg[(P, G)][V] += 1; n_v_pg[(P, G)] += 1
            c_rf_pgv[(P, G, V)][RF] += 1; n_rf_pgv[(P, G, V)] += 1
            c_s_vr[(V, RF)][S] += 1; n_s_vr[(V, RF)] += 1
            c_s_pgvr[(P, G, V, RF)][S] += 1; n_s_pgvr[(P, G, V, RF)] += 1

            ctx_p[ctx][P] += 1; ctx_n[ctx] += 1
            ctx_gp[(ctx, P)][G] += 1; ctx_n_gp[(ctx, P)] += 1
            ctx_vpg[(ctx, P, G)][V] += 1; ctx_n_vpg[(ctx, P, G)] += 1
            ctx_rfpgv[(ctx, P, G, V)][RF] += 1; ctx_n_rfpgv[(ctx, P, G, V)] += 1
            ctx_spgvr[(ctx, P, G, V, RF)][S] += 1; ctx_n_spgvr[(ctx, P, G, V, RF)] += 1

            if i > 0:
                sprev = tups[i - 1][4]
                syn_p[(ctx, sprev)][P] += 1; syn_n_p[(ctx, sprev)] += 1
                syn_gp[(ctx, sprev, P)][G] += 1; syn_n_gp[(ctx, sprev, P)] += 1
                syn_vpg[(ctx, sprev, P, G)][V] += 1; syn_n_vpg[(ctx, sprev, P, G)] += 1
                syn_rfpgv[(ctx, sprev, P, G, V)][RF] += 1; syn_n_rfpgv[(ctx, sprev, P, G, V)] += 1
                syn_spgvr[(ctx, sprev, P, G, V, RF)][S] += 1; syn_n_spgvr[(ctx, sprev, P, G, V, RF)] += 1

    # Fixed a priori Dirichlet backoff concentrations (strictly nested, zero test-set tuning)
    M_WW = 10.0
    M_CTX = 25.0
    M_SYN = 30.0
    M_CACHE = 400.0

    def _p0_dials(tup):
        return [
            (dial_c[d][tup[d]] + 0.5) / (tot_odd + 0.5 * (len(dial_v[d]) + 1))
            for d in range(5)
        ]

    def _p1_dials(tup, p0d):
        P, G, V, RF, S = tup
        q0 = p0d[0]
        q1 = (c_g_p[P][G] + M_WW * p0d[1]) / (n_g_p[P] + M_WW)
        q2 = (c_v_pg[(P, G)][V] + M_WW * p0d[2]) / (n_v_pg[(P, G)] + M_WW)
        q3 = (c_rf_pgv[(P, G, V)][RF] + M_WW * p0d[3]) / (n_rf_pgv[(P, G, V)] + M_WW)
        q4_vr = (c_s_vr[(V, RF)][S] + M_WW * p0d[4]) / (n_s_vr[(V, RF)] + M_WW)
        q4 = (c_s_pgvr[(P, G, V, RF)][S] + M_WW * q4_vr) / (n_s_pgvr[(P, G, V, RF)] + M_WW)
        return [q0, q1, q2, q3, q4]

    # Evaluate on Bottom-Half of every Even folio (>= 20 tokens) so Tier 0..4 are 100% matched!
    eval_folios = sorted(f for f, lns in even_by_folio.items() if sum(len(x[2]) for x in lns) >= 20)
    bpt_t0, bpt_t1, bpt_t2, bpt_t3, bpt_t4 = [], [], [], [], []
    tot_eval_toks = 0

    for f in eval_folios:
        lns = even_by_folio[f]
        mid = max(1, len(lns) // 2)
        top_lns, bot_lns = lns[:mid], lns[mid:]

        # Folio-specific adaptive 5-dial chain-rule strictly from Top-Half of THIS Even folio (Tier 4)
        fol_p = Counter(); fol_tot = 0
        fol_gp = defaultdict(Counter); fol_n_gp = Counter()
        fol_vpg = defaultdict(Counter); fol_n_vpg = Counter()
        fol_rfpgv = defaultdict(Counter); fol_n_rfpgv = Counter()
        fol_spgvr = defaultdict(Counter); fol_n_spgvr = Counter()
        fol_tup_c = Counter()
        for _, _, ts in top_lns:
            for tup in ts:
                P, G, V, RF, S = tup
                fol_tot += 1
                fol_tup_c[tup] += 1
                fol_p[P] += 1
                fol_gp[P][G] += 1; fol_n_gp[P] += 1
                fol_vpg[(P, G)][V] += 1; fol_n_vpg[(P, G)] += 1
                fol_rfpgv[(P, G, V)][RF] += 1; fol_n_rfpgv[(P, G, V)] += 1
                fol_spgvr[(P, G, V, RF)][S] += 1; fol_n_spgvr[(P, G, V, RF)] += 1

        s0 = s1 = s2 = s3 = s4 = 0.0
        nt = 0
        for _, is_p0, tups in bot_lns:
            n_w = len(tups)
            for i, tup in enumerate(tups):
                nt += 1
                P, G, V, RF, S = tup
                pos = "INIT" if i == 0 else ("FIN" if i == n_w - 1 else "MED")
                ctx = (pos, is_p0)

                p0d = _p0_dials(tup)
                p1d = _p1_dials(tup, p0d)

                # Tier 2: Strictly nested positional & 3-zone chain-rule (Dirichlet backoff to Tier 1)
                p2d = [
                    (ctx_p[ctx][P] + M_CTX * p1d[0]) / (ctx_n[ctx] + M_CTX),
                    (ctx_gp[(ctx, P)][G] + M_CTX * p1d[1]) / (ctx_n_gp[(ctx, P)] + M_CTX),
                    (ctx_vpg[(ctx, P, G)][V] + M_CTX * p1d[2]) / (ctx_n_vpg[(ctx, P, G)] + M_CTX),
                    (ctx_rfpgv[(ctx, P, G, V)][RF] + M_CTX * p1d[3]) / (ctx_n_rfpgv[(ctx, P, G, V)] + M_CTX),
                    (ctx_spgvr[(ctx, P, G, V, RF)][S] + M_CTX * p1d[4]) / (ctx_n_spgvr[(ctx, P, G, V, RF)] + M_CTX),
                ]

                # Tier 3: Strictly nested within-line S_{t-1} syntax (reset at line break i == 0!)
                if i > 0:
                    sprev = tups[i - 1][4]
                    p3d = [
                        (syn_p[(ctx, sprev)][P] + M_SYN * p2d[0]) / (syn_n_p[(ctx, sprev)] + M_SYN),
                        (syn_gp[(ctx, sprev, P)][G] + M_SYN * p2d[1]) / (syn_n_gp[(ctx, sprev, P)] + M_SYN),
                        (syn_vpg[(ctx, sprev, P, G)][V] + M_SYN * p2d[2]) / (syn_n_vpg[(ctx, sprev, P, G)] + M_SYN),
                        (syn_rfpgv[(ctx, sprev, P, G, V)][RF] + M_SYN * p2d[3]) / (syn_n_rfpgv[(ctx, sprev, P, G, V)] + M_SYN),
                        (syn_spgvr[(ctx, sprev, P, G, V, RF)][S] + M_SYN * p2d[4]) / (syn_n_spgvr[(ctx, sprev, P, G, V, RF)] + M_SYN),
                    ]
                else:
                    p3d = list(p2d)

                p0 = math.prod(p0d)
                p1 = math.prod(p1d)
                p2 = math.prod(p2d)
                p3 = math.prod(p3d)
                # Tier 4: Strictly proper mixture of Tier 3 with Top-Half Folio 5-Dial Topic Chain-Rule
                p_fol_chain = math.prod([
                    (fol_p[P] + 15.0 * p3d[0]) / (fol_tot + 15.0),
                    (fol_gp[P][G] + 15.0 * p3d[1]) / (fol_n_gp[P] + 15.0),
                    (fol_vpg[(P, G)][V] + 15.0 * p3d[2]) / (fol_n_vpg[(P, G)] + 15.0),
                    (fol_rfpgv[(P, G, V)][RF] + 15.0 * p3d[3]) / (fol_n_rfpgv[(P, G, V)] + 15.0),
                    (fol_spgvr[(P, G, V, RF)][S] + 15.0 * p3d[4]) / (fol_n_spgvr[(P, G, V, RF)] + 15.0),
                ])
                p_fol_cache = (fol_tup_c[tup] + M_CACHE * p_fol_chain) / (fol_tot + M_CACHE)
                p4 = 0.50 * p3 + 0.50 * p_fol_cache

                s0 += -math.log2(max(p0, 1e-15))
                s1 += -math.log2(max(p1, 1e-15))
                s2 += -math.log2(max(p2, 1e-15))
                s3 += -math.log2(max(p3, 1e-15))
                s4 += -math.log2(max(p4, 1e-15))

        if nt > 0:
            tot_eval_toks += nt
            bpt_t0.append(s0 / nt)
            bpt_t1.append(s1 / nt)
            bpt_t2.append(s2 / nt)
            bpt_t3.append(s3 / nt)
            bpt_t4.append(s4 / nt)

    m0, m1, m2, m3, m4 = map(lambda x: float(np.mean(x)), (bpt_t0, bpt_t1, bpt_t2, bpt_t3, bpt_t4))
    _, p_1v0 = wilcoxon(bpt_t0, bpt_t1, alternative="greater")
    _, p_2v1 = wilcoxon(bpt_t1, bpt_t2, alternative="greater")
    _, p_3v2 = wilcoxon(bpt_t2, bpt_t3, alternative="greater")
    _, p_4v3 = wilcoxon(bpt_t3, bpt_t4, alternative="greater")
    _, p_4v0 = wilcoxon(bpt_t0, bpt_t4, alternative="greater")

    result = {
        "experiment": "Exp380",
        "n_odd_train_tokens": tot_odd,
        "n_even_blind_folios": len(bpt_t0),
        "n_even_blind_bottom_half_tokens": tot_eval_toks,
        "tiers_blind_bits_per_token": {
            "Tier0_Independent_5Dials": round(m0, 4),
            "Tier1_WithinWord_5Dial_Coupling": round(m1, 4),
            "Tier2_Plus_Position_3Zone_Grammar": round(m2, 4),
            "Tier3_Plus_WithinLine_Syntax_Reset": round(m3, 4),
            "Tier4_Plus_Blind_TopHalf_Folio_Topic": round(m4, 4),
        },
        "stepwise_gains_bits_per_token": {
            "T0_to_T1_within_word_gain": round(m0 - m1, 4),
            "T0_to_T1_wilcoxon_p": float(p_1v0),
            "T1_to_T2_position_zone_gain": round(m1 - m2, 4),
            "T1_to_T2_wilcoxon_p": float(p_2v1),
            "T2_to_T3_within_line_syntax_gain": round(m2 - m3, 4),
            "T2_to_T3_wilcoxon_p": float(p_3v2),
            "T3_to_T4_folio_topic_gain": round(m3 - m4, 4),
            "T3_to_T4_wilcoxon_p": float(p_4v3),
            "Total_T0_to_T4_gain": round(m0 - m4, 4),
            "Total_T0_to_T4_wilcoxon_p": float(p_4v0),
            "Total_bits_saved_on_blind_even_half": round((m0 - m4) * tot_eval_toks, 1),
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp380 saved to {OUT_JSON} (n_even_folios={len(bpt_t0)}, n_toks={tot_eval_toks})")
    print(f"  Tier 0 (Indep 5-Dials) : {m0:.4f} b/tok")
    print(f"  Tier 1 (+Within-Word)  : {m1:.4f} b/tok (gain={m0-m1:+.4f}, p={p_1v0:.2e})")
    print(f"  Tier 2 (+Pos & 3-Zone) : {m2:.4f} b/tok (gain={m1-m2:+.4f}, p={p_2v1:.2e})")
    print(f"  Tier 3 (+Line Syntax)  : {m3:.4f} b/tok (gain={m2-m3:+.4f}, p={p_3v2:.2e})")
    print(f"  Tier 4 (+Folio Topic)  : {m4:.4f} b/tok (gain={m3-m4:+.4f}, p={p_4v3:.2e})")
    print(f"  TOTAL Blind Gain T0->T4: {m0-m4:+.4f} b/tok ({(m0-m4)*tot_eval_toks:,.1f} bits saved, p={p_4v0:.2e})")
    return result


if __name__ == "__main__":
    run_exp380()
