#!/usr/bin/env python3
"""
Exp458: Blind Odd/Even Replication, Top-to-Bottom Gradient Control, and Cross-Scribe
Check of Herbal-A's Directed Vertical Loop (P:o -> P:qo -> P:ch -> P:o)!

Tests:
  1. Blind Odd vs Even folio split-half replication of Herbal-A's 10 directed pairwise
     vertical net fluxes D(A->B) = C(A->B) - C(B->A), plus individual checks of the
     3 loop edges (P:o->P:qo, P:qo->P:ch, P:ch->P:o) in BOTH halves.
  2. Top-to-Bottom Page-Position Confound Control:
     Computes mean normalized vertical line position (rel_pos in [0, 1]) for each CORE5 prefix
     and tests whether Herbal-A's pairwise asymmetry chi2=23.35 survives a position-preserving
     null (shuffling prefixes across folios at the SAME vertical line rank)!
  3. Cross-Scribe Check: Runs the exact same folio-flip time-reversibility test on
     Balneo (Scribe 2) and Q20 Recipes (Scribe 3, within-paragraph).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp458_directed_vertical_loop_odd_even_replication_and_cross_scribe_test.json"
CORE5 = ["P:o", "P:ch", "P:sh", "P:d", "P:qo"]
CORE5_SET = set(CORE5)


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _bin_p(p: str) -> str:
    return p if p in CORE5_SET else "OTHER"


def _pair_flux(gs: list[list[str]]) -> tuple[float, dict[tuple[str, str], int], Counter]:
    trans = Counter()
    for g in gs:
        for i in range(len(g) - 1):
            a, b = g[i], g[i + 1]
            if a in CORE5_SET and b in CORE5_SET and a != b:
                trans[(a, b)] += 1
    chi2 = 0.0
    flux = {}
    for i in range(len(CORE5)):
        for j in range(i + 1, len(CORE5)):
            a, b = CORE5[i], CORE5[j]
            ab, ba = trans[(a, b)], trans[(b, a)]
            flux[(a, b)] = ab - ba
            if ab + ba > 0:
                chi2 += ((ab - ba) ** 2) / (ab + ba)
    return float(chi2), flux, trans


def _flip_test(gs: list[list[str]], seed: int) -> dict:
    obs_chi2, _, obs_trans = _pair_flux(gs)
    rng = random.Random(seed)
    nulls = []
    for _ in range(1000):
        g_rev = [list(reversed(g)) if rng.random() < 0.5 else list(g) for g in gs]
        nulls.append(_pair_flux(g_rev)[0])
    p_gt = (1 + sum(x >= obs_chi2 - 1e-12 for x in nulls)) / 1001.0
    return {
        "n_groups": len(gs),
        "obs_chi2": round(obs_chi2, 3),
        "null_flip_mean_chi2": round(float(np.mean(nulls)), 3),
        "perm_p_directed": round(float(p_gt), 4),
        "loop_edges": {
            "P:o->P:qo": {"fwd": int(obs_trans[("P:o", "P:qo")]), "rev": int(obs_trans[("P:qo", "P:o")])},
            "P:qo->P:ch": {"fwd": int(obs_trans[("P:qo", "P:ch")]), "rev": int(obs_trans[("P:ch", "P:qo")])},
            "P:ch->P:o": {"fwd": int(obs_trans[("P:ch", "P:o")]), "rev": int(obs_trans[("P:o", "P:ch")])},
        },
    }


def run_exp458() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ha_f, bal_f = defaultdict(list), defaultdict(list)
    q20_paras = []
    cur_q20 = []
    last_f = None

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        p0 = _bin_p(_extract_5slots(ws[0], sub_map)[0])

        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1" and not ln.is_para_start_line:
            ha_f[ln.folio].append(p0)
        elif 75 <= fn <= 84 and str(ln.hand) == "2" and not ln.is_para_start_line:
            bal_f[ln.folio].append(p0)
        elif 103 <= fn <= 116 and str(ln.hand) == "3":
            if ln.folio != last_f or ln.is_para_start_line:
                if len(cur_q20) >= 3:
                    q20_paras.append(cur_q20)
                cur_q20 = [] if ln.is_para_start_line else [p0]
                last_f = ln.folio
            else:
                cur_q20.append(p0)
    if len(cur_q20) >= 3:
        q20_paras.append(cur_q20)

    # 1. Blind Odd vs Even split-half of Herbal-A
    ha_odd = [g for f, g in sorted(ha_f.items()) if len(g) >= 5 and _fnum(f) % 2 == 1]
    ha_even = [g for f, g in sorted(ha_f.items()) if len(g) >= 5 and _fnum(f) % 2 == 0]
    ha_all = [g for f, g in sorted(ha_f.items()) if len(g) >= 5]

    odd_chi2, odd_flux, odd_trans = _pair_flux(ha_odd)
    even_chi2, even_flux, even_trans = _pair_flux(ha_even)
    keys10 = sorted(odd_flux.keys())
    v_odd = [odd_flux[k] for k in keys10]
    v_even = [even_flux[k] for k in keys10]
    oe_r, oe_p = spearmanr(v_odd, v_even)
    sign_agree = sum(1 for a, b in zip(v_odd, v_even) if (a > 0 and b > 0) or (a < 0 and b < 0))
    sign_nonzero = sum(1 for a, b in zip(v_odd, v_even) if a != 0 and b != 0)

    # 2. Top-to-Bottom Vertical Position Confound Control
    pos_by_p = defaultdict(list)
    for g in ha_all:
        L = len(g)
        for idx, p in enumerate(g):
            if p in CORE5_SET:
                pos_by_p[p].append(idx / max(L - 1, 1))
    mean_rel_pos = {p: round(float(np.mean(pos_by_p[p])), 4) for p in CORE5}

    # Position-preserving cross-folio shuffle null:
    # For each vertical line index idx, collect all prefixes at line index idx across folios and permute across folios!
    rng_pos = random.Random(4581)
    max_len = max(len(g) for g in ha_all)
    obs_all_chi2, _, _ = _pair_flux(ha_all)
    pos_null_chi2s = []
    for _ in range(1000):
        # Build copy
        sim = [list(g) for g in ha_all]
        for idx in range(max_len):
            holders = [fi for fi, g in enumerate(sim) if idx < len(g)]
            vals = [sim[fi][idx] for fi in holders]
            rng_pos.shuffle(vals)
            for fi, v in zip(holders, vals):
                sim[fi][idx] = v
        pos_null_chi2s.append(_pair_flux(sim)[0])
    p_vs_pos_ctrl = (1 + sum(x >= obs_all_chi2 - 1e-12 for x in pos_null_chi2s)) / 1001.0

    # 3. Cross-Scribe Directedness Test
    bal_all = [g for f, g in sorted(bal_f.items()) if len(g) >= 5]
    cross_scribe = {
        "Herbal_A_S1_All": _flip_test(ha_all, seed=4582),
        "Herbal_A_S1_Odd": _flip_test(ha_odd, seed=4583),
        "Herbal_A_S1_Even": _flip_test(ha_even, seed=4584),
        "Balneo_S2_All": _flip_test(bal_all, seed=4585),
        "Q20_Recipes_S3_WithinPara": _flip_test(q20_paras, seed=4586),
    }

    result = {
        "experiment": "Exp458",
        "herbalA_odd_vs_even_10pair_directed_flux": {
            "n_odd_folios": len(ha_odd),
            "n_even_folios": len(ha_even),
            "spearman_r": round(float(oe_r), 4),
            "p_value": float(oe_p),
            "sign_agreement": f"{sign_agree}/{sign_nonzero}",
            "loop_edges_odd_vs_even": {
                "P:o->P:qo": {
                    "odd": f"{odd_trans[('P:o','P:qo')]}-{odd_trans[('P:qo','P:o')]}",
                    "even": f"{even_trans[('P:o','P:qo')]}-{even_trans[('P:qo','P:o')]}",
                },
                "P:qo->P:ch": {
                    "odd": f"{odd_trans[('P:qo','P:ch')]}-{odd_trans[('P:ch','P:qo')]}",
                    "even": f"{even_trans[('P:qo','P:ch')]}-{even_trans[('P:ch','P:qo')]}",
                },
                "P:ch->P:o": {
                    "odd": f"{odd_trans[('P:ch','P:o')]}-{odd_trans[('P:o','P:ch')]}",
                    "even": f"{even_trans[('P:ch','P:o')]}-{even_trans[('P:o','P:ch')]}",
                },
            },
        },
        "herbalA_vertical_position_confound_control": {
            "mean_rel_line_pos_0top_1bot": mean_rel_pos,
            "obs_chi2": round(obs_all_chi2, 3),
            "position_preserving_null_mean_chi2": round(float(np.mean(pos_null_chi2s)), 3),
            "perm_p_gt_position_ctrl": round(float(p_vs_pos_ctrl), 4),
        },
        "cross_scribe_directed_flip_test": cross_scribe,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp458 (Directed Vertical Loop Odd/Even, Gradient Ctrl & Cross-Scribe) saved to {OUT_JSON}")
    print(f"  Herbal-A Odd vs Even 10-pair directed flux: r={oe_r:+.4f} (p={oe_p:.4f}), sign_agree={sign_agree}/{sign_nonzero}")
    for k, v in result["herbalA_odd_vs_even_10pair_directed_flux"]["loop_edges_odd_vs_even"].items():
        print(f"    {k:10s}: Odd={v['odd']:7s} | Even={v['even']:7s}")
    print(f"  Vertical Position Confound Control: obs_chi2={obs_all_chi2:.2f} vs pos_ctrl_null={np.mean(pos_null_chi2s):.2f} (p={p_vs_pos_ctrl:.4f}) | rel_pos={mean_rel_pos}")
    for sec, d in cross_scribe.items():
        print(f"  {sec:26s}: chi2={d['obs_chi2']:6.2f} vs flip_null={d['null_flip_mean_chi2']:5.2f} (p={d['perm_p_directed']:.4f})")
    return result


if __name__ == "__main__":
    run_exp458()
