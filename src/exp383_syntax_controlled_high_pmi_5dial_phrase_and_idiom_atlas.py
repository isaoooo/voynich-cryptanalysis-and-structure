#!/usr/bin/env python3
"""
Exp383: Syntax-Controlled High-PMI 5-Dial Phrase & Formulaic Idiom Extractor
(Strict Odd -> Even Blind Replication, Conditioning Out S_{t-1} -> P_t & S_{t-1} -> G_t!).

Given Exp378-Exp380's proof that S_{t-1} -> P_t and S_{t-1} -> G_t encode local
within-line grammatical glue, tests whether multi-word 5-dial bigrams (tup_1, tup_2)
STILL carry blind-replicating phrase-level PMI ABOVE AND BEYOND local S->P/G syntax:
  E_syn(tup_1, tup_2) = N * P(tup_1) * P(tup_2) * [P(P_2 | S_1) / P(P_2)] * [P(G_2 | S_1, P_2) / P(G_2 | P_2)]
  Residual_PMI(tup_1, tup_2) = log2( count(tup_1, tup_2) / E_syn(tup_1, tup_2) )

Evaluates strictly BLIND on Even folios (Spearman correlation of syntax-residual PMI
between Odd and Even folios + Wilcoxon test that Odd-selected top idioms exceed
syntax-expected counts in blind Even folios!), and classifies blind-replicated idioms
into Currier A/B Universal vs Section-Locked!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp383_syntax_controlled_high_pmi_5dial_phrase_and_idiom_atlas.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _compute_syntax_residual_stats(bigrams: list):
    n_tot = len(bigrams)
    c_u1 = Counter()
    c_u2 = Counter()
    c_bg = Counter()
    c_s1 = Counter()
    c_p2 = Counter()
    c_s1_p2 = Counter()
    c_p2_g2 = Counter()
    c_s1_p2_g2 = Counter()

    for t1, t2 in bigrams:
        c_u1[t1] += 1
        c_u2[t2] += 1
        c_bg[(t1, t2)] += 1
        s1, p2, g2 = t1[4], t2[0], t2[1]
        c_s1[s1] += 1
        c_p2[p2] += 1
        c_s1_p2[(s1, p2)] += 1
        c_p2_g2[(p2, g2)] += 1
        c_s1_p2_g2[(s1, p2, g2)] += 1

    def expected_syn(t1, t2):
        s1, p2, g2 = t1[4], t2[0], t2[1]
        e_ind = (c_u1[t1] * c_u2[t2]) / max(n_tot, 1)
        p_p2_g_s1 = (c_s1_p2[(s1, p2)] + 0.5) / (c_s1[s1] + 0.5 * len(c_p2))
        p_p2 = (c_p2[p2] + 0.5) / (n_tot + 0.5 * len(c_p2))
        p_g2_g_s1p2 = (c_s1_p2_g2[(s1, p2, g2)] + 0.5) / (c_s1_p2[(s1, p2)] + 3.5)
        p_g2_g_p2 = (c_p2_g2[(p2, g2)] + 0.5) / (c_p2[p2] + 3.5)
        return e_ind * (p_p2_g_s1 / p_p2) * (p_g2_g_s1p2 / p_g2_g_p2)

    return n_tot, c_bg, expected_syn


def run_exp383() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_bg, even_bg = [], []
    bg_langs = defaultdict(Counter)
    bg_secs = defaultdict(Counter)
    bg_surface = defaultdict(Counter)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if len(ws) < 2:
            continue
        tups = [_extract_5slots(w, sub_map) for w in ws]
        is_odd = (_fnum(ln.folio) % 2 == 1)
        lang = fmeta.get(ln.folio, {}).get("L", "?")
        sec = fmeta.get(ln.folio, {}).get("I", "?")
        for i in range(len(tups) - 1):
            pair = (tups[i], tups[i + 1])
            if is_odd:
                odd_bg.append(pair)
            else:
                even_bg.append(pair)
            bg_langs[pair][lang] += 1
            bg_secs[pair][sec] += 1
            bg_surface[pair][(ws[i], ws[i + 1])] += 1

    n_odd, c_odd, exp_odd = _compute_syntax_residual_stats(odd_bg)
    n_even, c_even, exp_even = _compute_syntax_residual_stats(even_bg)

    # Shared bigrams appearing >= 3 times in BOTH Odd and Even for blind PMI correlation
    shared_odd_pmi, shared_even_pmi = [], []
    for pair, cnt_o in c_odd.items():
        cnt_e = c_even[pair]
        if cnt_o >= 3 and cnt_e >= 3:
            eo = max(exp_odd(*pair), 1e-9)
            ee = max(exp_even(*pair), 1e-9)
            shared_odd_pmi.append(math.log2(cnt_o / eo))
            shared_even_pmi.append(math.log2(cnt_e / ee))

    r_pmi, p_pmi = spearmanr(shared_odd_pmi, shared_even_pmi)

    # Strictly Odd-discovered top syntax-residual idioms (cnt_odd >= 5, residual PMI >= +1.5b)
    odd_idioms = []
    for pair, cnt_o in c_odd.items():
        if cnt_o < 5:
            continue
        eo = max(exp_odd(*pair), 1e-9)
        pmi_o = math.log2(cnt_o / eo)
        if pmi_o >= 1.5:
            cnt_e = c_even[pair]
            ee = max(exp_even(*pair), 1e-9)
            odd_idioms.append({
                "pair": pair,
                "cnt_odd": cnt_o,
                "exp_odd_syn": round(eo, 2),
                "pmi_odd_syn": round(pmi_o, 3),
                "cnt_even": cnt_e,
                "exp_even_syn": round(ee, 2),
                "pmi_even_syn": round(math.log2((cnt_e + 0.5) / (ee + 0.5)), 3),
            })

    odd_idioms.sort(key=lambda x: -x["pmi_odd_syn"])
    even_obs_arr = [x["cnt_even"] for x in odd_idioms]
    even_exp_arr = [x["exp_even_syn"] for x in odd_idioms]
    _, p_wilc_even = wilcoxon(even_obs_arr, even_exp_arr, alternative="greater")
    even_lift = sum(even_obs_arr) / max(sum(even_exp_arr), 1e-9)

    top_20_out = []
    n_ab_shared = 0
    for x in odd_idioms[:20]:
        p = x["pair"]
        top_surf, surf_c = bg_surface[p].most_common(1)[0]
        la = bg_langs[p]["A"]
        lb = bg_langs[p]["B"]
        if la > 0 and lb > 0:
            n_ab_shared += 1
        top_20_out.append({
            "tup1": "|".join(p[0]),
            "tup2": "|".join(p[1]),
            "top_surface_bigram": f"{top_surf[0]} {top_surf[1]} ({surf_c}x)",
            "cnt_odd": x["cnt_odd"],
            "pmi_odd_syn": x["pmi_odd_syn"],
            "cnt_even": x["cnt_even"],
            "exp_even_syn": x["exp_even_syn"],
            "pmi_even_syn": x["pmi_even_syn"],
            "curA_cnt": la,
            "curB_cnt": lb,
            "top_section": bg_secs[p].most_common(1)[0][0],
        })

    n_all_ab = sum(1 for x in odd_idioms if bg_langs[x["pair"]]["A"] > 0 and bg_langs[x["pair"]]["B"] > 0)

    result = {
        "experiment": "Exp383",
        "n_odd_inline_bigrams": n_odd,
        "n_even_inline_bigrams": n_even,
        "partA_blind_odd_to_even_syntax_residual_pmi": {
            "n_shared_bigrams_ge3": len(shared_odd_pmi),
            "spearman_r": round(float(r_pmi), 4),
            "spearman_p": float(p_pmi),
        },
        "partB_odd_discovered_idioms_blind_even_test": {
            "n_odd_idioms_cnt5_pmi15": len(odd_idioms),
            "blind_even_obs_sum": sum(even_obs_arr),
            "blind_even_syn_exp_sum": round(sum(even_exp_arr), 2),
            "blind_even_lift_over_syntax": round(float(even_lift), 3),
            "blind_even_wilcoxon_p": float(p_wilc_even),
            "n_ab_universal_idioms": n_all_ab,
            "pct_ab_universal": round(n_all_ab / max(len(odd_idioms), 1) * 100.0, 1),
        },
        "partC_top20_syntax_controlled_5dial_idioms": top_20_out,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp383 saved to {OUT_JSON}")
    print(f"  Part A Shared Bigrams (n={len(shared_odd_pmi)}): Odd<->Even Syntax-Residual PMI r={r_pmi:+.4f} (p={p_pmi:.3e})")
    print(f"  Part B Odd-Discovered Idioms (n={len(odd_idioms)}): Blind Even Obs={sum(even_obs_arr)} vs SynExp={sum(even_exp_arr):.1f} "
          f"(lift={even_lift:.2f}x, p={p_wilc_even:.3e} | A/B universal={n_all_ab}/{len(odd_idioms)}={n_all_ab/max(len(odd_idioms),1)*100:.1f}%)")
    for row in top_20_out[:8]:
        print(f"    {row['top_surface_bigram']:24s} | Odd={row['cnt_odd']:2d} (PMI={row['pmi_odd_syn']:+.2f}b) -> "
              f"Even={row['cnt_even']:2d} (exp {row['exp_even_syn']:4.2f}) | A={row['curA_cnt']} B={row['curB_cnt']} [{row['top_section']}]")
    return result


if __name__ == "__main__":
    run_exp383()
