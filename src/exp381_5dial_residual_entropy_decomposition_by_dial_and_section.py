#!/usr/bin/env python3
"""
Exp381: Dial-by-Dial Blind Residual Entropy Decomposition of MS 408's 9.46 b/tok
(Odd -> Even Folios, Across All 5 Dials & Across Manuscript Sections).

Using Exp380's strictly nested, properly normalized 5-dial chain-rule model (trained
ONLY on Odd folios, evaluated BLIND on Bottom-Half of 103 held-out Even folios):
  - Decomposes exact blind bits/token per individual dial (P, G, V, RF, S) at Tier 0
    vs Tier 1 (+Within-Word) vs Tier 2 (+Pos/3-Zone) vs Tier 3 (+Line Syntax) vs Tier 4
    (+Blind Top-Half Folio Topic) — pinpointing WHICH dials hold the remaining semantic payload!
  - Tests across sections (Herbal-A, Herbal-B, Balneo, Q20-Recipes, Pharma/Astro) whether
    residual blind bits/token differ significantly by section (Kruskal-Wallis).
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import kruskal, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp381_5dial_residual_entropy_decomposition_by_dial_and_section.json"
DIAL_NAMES = ["P_Prefix", "G_Gallows", "V_Vowel", "RF_RootFinal", "S_Suffix"]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _sec_group(sec: str, lang: str) -> str:
    if sec == "H" and lang == "A":
        return "Herbal-A"
    if sec == "H" and lang == "B":
        return "Herbal-B"
    if sec == "B":
        return "Balneo"
    if sec == "S":
        return "Q20-Recipes"
    return "Other_PAZC"


def run_exp381() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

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

    dial_c = [Counter() for _ in range(5)]
    dial_v = [set() for _ in range(5)]
    tot_odd = 0

    c_g_p = defaultdict(Counter); n_g_p = Counter()
    c_v_pg = defaultdict(Counter); n_v_pg = Counter()
    c_rf_pgv = defaultdict(Counter); n_rf_pgv = Counter()
    c_s_pgvr = defaultdict(Counter); n_s_pgvr = Counter()
    c_s_vr = defaultdict(Counter); n_s_vr = Counter()

    ctx_p = defaultdict(Counter); ctx_n = Counter()
    ctx_gp = defaultdict(Counter); ctx_n_gp = Counter()
    ctx_vpg = defaultdict(Counter); ctx_n_vpg = Counter()
    ctx_rfpgv = defaultdict(Counter); ctx_n_rfpgv = Counter()
    ctx_spgvr = defaultdict(Counter); ctx_n_spgvr = Counter()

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

    M_WW, M_CTX, M_SYN = 10.0, 25.0, 30.0
    eval_folios = sorted(f for f, lns in even_by_folio.items() if sum(len(x[2]) for x in lns) >= 20)

    # Per-dial blind bits across tiers (T0, T1, T2, T3, T4-dial) and per-section T3/T4 total
    dial_t0 = [[] for _ in range(5)]
    dial_t1 = [[] for _ in range(5)]
    dial_t2 = [[] for _ in range(5)]
    dial_t3 = [[] for _ in range(5)]
    dial_t4 = [[] for _ in range(5)]
    sec_bpt_t3 = defaultdict(list)
    sec_dial_t3 = defaultdict(lambda: [[] for _ in range(5)])
    tot_toks = 0

    for f in eval_folios:
        lns = even_by_folio[f]
        mid = max(1, len(lns) // 2)
        top_lns, bot_lns = lns[:mid], lns[mid:]

        fol_p = Counter(); fol_tot = 0
        fol_gp = defaultdict(Counter); fol_n_gp = Counter()
        fol_vpg = defaultdict(Counter); fol_n_vpg = Counter()
        fol_rfpgv = defaultdict(Counter); fol_n_rfpgv = Counter()
        fol_spgvr = defaultdict(Counter); fol_n_spgvr = Counter()
        for _, _, ts in top_lns:
            for P, G, V, RF, S in ts:
                fol_tot += 1
                fol_p[P] += 1
                fol_gp[P][G] += 1; fol_n_gp[P] += 1
                fol_vpg[(P, G)][V] += 1; fol_n_vpg[(P, G)] += 1
                fol_rfpgv[(P, G, V)][RF] += 1; fol_n_rfpgv[(P, G, V)] += 1
                fol_spgvr[(P, G, V, RF)][S] += 1; fol_n_spgvr[(P, G, V, RF)] += 1

        s0 = [0.0] * 5; s1 = [0.0] * 5; s2 = [0.0] * 5; s3 = [0.0] * 5; s4 = [0.0] * 5
        nt = 0
        for _, is_p0, tups in bot_lns:
            n_w = len(tups)
            for i, tup in enumerate(tups):
                nt += 1
                P, G, V, RF, S = tup
                pos = "INIT" if i == 0 else ("FIN" if i == n_w - 1 else "MED")
                ctx = (pos, is_p0)

                p0d = [(dial_c[d][tup[d]] + 0.5) / (tot_odd + 0.5 * (len(dial_v[d]) + 1)) for d in range(5)]
                q4_vr = (c_s_vr[(V, RF)][S] + M_WW * p0d[4]) / (n_s_vr[(V, RF)] + M_WW)
                p1d = [
                    p0d[0],
                    (c_g_p[P][G] + M_WW * p0d[1]) / (n_g_p[P] + M_WW),
                    (c_v_pg[(P, G)][V] + M_WW * p0d[2]) / (n_v_pg[(P, G)] + M_WW),
                    (c_rf_pgv[(P, G, V)][RF] + M_WW * p0d[3]) / (n_rf_pgv[(P, G, V)] + M_WW),
                    (c_s_pgvr[(P, G, V, RF)][S] + M_WW * q4_vr) / (n_s_pgvr[(P, G, V, RF)] + M_WW),
                ]
                p2d = [
                    (ctx_p[ctx][P] + M_CTX * p1d[0]) / (ctx_n[ctx] + M_CTX),
                    (ctx_gp[(ctx, P)][G] + M_CTX * p1d[1]) / (ctx_n_gp[(ctx, P)] + M_CTX),
                    (ctx_vpg[(ctx, P, G)][V] + M_CTX * p1d[2]) / (ctx_n_vpg[(ctx, P, G)] + M_CTX),
                    (ctx_rfpgv[(ctx, P, G, V)][RF] + M_CTX * p1d[3]) / (ctx_n_rfpgv[(ctx, P, G, V)] + M_CTX),
                    (ctx_spgvr[(ctx, P, G, V, RF)][S] + M_CTX * p1d[4]) / (ctx_n_spgvr[(ctx, P, G, V, RF)] + M_CTX),
                ]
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
                # Dial-level proper mixture with folio top-half chain-rule (50/50 per dial)
                p4d = [
                    0.5 * p3d[0] + 0.5 * ((fol_p[P] + 15.0 * p3d[0]) / (fol_tot + 15.0)),
                    0.5 * p3d[1] + 0.5 * ((fol_gp[P][G] + 15.0 * p3d[1]) / (fol_n_gp[P] + 15.0)),
                    0.5 * p3d[2] + 0.5 * ((fol_vpg[(P, G)][V] + 15.0 * p3d[2]) / (fol_n_vpg[(P, G)] + 15.0)),
                    0.5 * p3d[3] + 0.5 * ((fol_rfpgv[(P, G, V)][RF] + 15.0 * p3d[3]) / (fol_n_rfpgv[(P, G, V)] + 15.0)),
                    0.5 * p3d[4] + 0.5 * ((fol_spgvr[(P, G, V, RF)][S] + 15.0 * p3d[4]) / (fol_n_spgvr[(P, G, V, RF)] + 15.0)),
                ]
                for d in range(5):
                    s0[d] += -math.log2(max(p0d[d], 1e-15))
                    s1[d] += -math.log2(max(p1d[d], 1e-15))
                    s2[d] += -math.log2(max(p2d[d], 1e-15))
                    s3[d] += -math.log2(max(p3d[d], 1e-15))
                    s4[d] += -math.log2(max(p4d[d], 1e-15))

        if nt > 0:
            tot_toks += nt
            sg = _sec_group(fmeta.get(f, {}).get("I", "?"), fmeta.get(f, {}).get("L", "?"))
            sec_bpt_t3[sg].append(sum(s3) / nt)
            for d in range(5):
                dial_t0[d].append(s0[d] / nt)
                dial_t1[d].append(s1[d] / nt)
                dial_t2[d].append(s2[d] / nt)
                dial_t3[d].append(s3[d] / nt)
                dial_t4[d].append(s4[d] / nt)
                sec_dial_t3[sg][d].append(s3[d] / nt)

    per_dial = {}
    tot_t4 = sum(float(np.mean(dial_t4[d])) for d in range(5))
    for d, nm in enumerate(DIAL_NAMES):
        m0 = float(np.mean(dial_t0[d]))
        m1 = float(np.mean(dial_t1[d]))
        m2 = float(np.mean(dial_t2[d]))
        m3 = float(np.mean(dial_t3[d]))
        m4 = float(np.mean(dial_t4[d]))
        _, p_t4_vs_t0 = wilcoxon(dial_t0[d], dial_t4[d], alternative="greater")
        per_dial[nm] = {
            "T0_marginal_bpt": round(m0, 4),
            "T1_within_word_bpt": round(m1, 4),
            "T2_pos_zone_bpt": round(m2, 4),
            "T3_line_syntax_bpt": round(m3, 4),
            "T4_folio_topic_bpt": round(m4, 4),
            "total_gain_bpt": round(m0 - m4, 4),
            "pct_reduction": round((m0 - m4) / m0 * 100.0, 1),
            "share_of_remaining_payload_pct": round(m4 / tot_t4 * 100.0, 1),
            "wilcoxon_p_T0_gt_T4": float(p_t4_vs_t0),
        }

    # Section-level Kruskal-Wallis on blind residual bits/token (T3)
    sec_groups = ["Herbal-A", "Herbal-B", "Balneo", "Q20-Recipes", "Other_PAZC"]
    kw_arrays = [sec_bpt_t3[sg] for sg in sec_groups if len(sec_bpt_t3[sg]) >= 3]
    kw_stat, kw_p = kruskal(*kw_arrays)
    per_sec = {}
    for sg in sec_groups:
        if sec_bpt_t3[sg]:
            per_sec[sg] = {
                "n_even_folios": len(sec_bpt_t3[sg]),
                "mean_T3_residual_bpt": round(float(np.mean(sec_bpt_t3[sg])), 4),
                "per_dial_T3": {DIAL_NAMES[d]: round(float(np.mean(sec_dial_t3[sg][d])), 3) for d in range(5)},
            }

    result = {
        "experiment": "Exp381",
        "n_even_folios": len(eval_folios),
        "n_blind_tokens": tot_toks,
        "total_T4_dial_sum_bpt": round(tot_t4, 4),
        "partA_per_dial_residual_entropy": per_dial,
        "partB_section_residual_entropy": {
            "kruskal_stat": round(float(kw_stat), 3),
            "kruskal_p": float(kw_p),
            "by_section": per_sec,
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp381 saved to {OUT_JSON} (T4 sum={tot_t4:.4f} b/tok)")
    for nm, v in per_dial.items():
        print(f"  {nm:14s}: T0={v['T0_marginal_bpt']:.3f} -> T4={v['T4_folio_topic_bpt']:.3f} b/tok "
              f"(gain={v['total_gain_bpt']:+.3f}, -{v['pct_reduction']:.1f}%, payload_share={v['share_of_remaining_payload_pct']:.1f}%)")
    print(f"  Section Kruskal-Wallis on blind residual b/tok: H={kw_stat:.2f}, p={kw_p:.3e}")
    for sg, v in per_sec.items():
        print(f"    {sg:12s} (n={v['n_even_folios']:2d}): {v['mean_T3_residual_bpt']:.4f} b/tok")
    return result


if __name__ == "__main__":
    run_exp381()
