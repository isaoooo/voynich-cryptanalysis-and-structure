#!/usr/bin/env python3
"""
Exp390: 390-EXPERIMENT MILESTONE — Reverse-Engineering MS 408's Exact (P, G, V) -> RF
Lookup Table & Conditional Determinism Audit (Strict Odd -> Even Blind Validation).

Exp387 & Exp389 revealed that BOTH top real-corpus models (1-Line 5-Attr Latin Code d=1.49
and 5-Col Grid Cipher d=1.66) matched MS 408 on 4 of 5 invariants and missed ONLY on I4
(RF_RootFinal blind entropy cut: -26%..-28% vs MS 408 -52.3%).

This experiment reverse-engineers the EXACT mechanism behind MS 408's -52.3% RF constraint:
  1. Factor-by-factor blind Odd -> Even RF prediction accuracy & cross-entropy:
     Marginal -> given P -> given G -> given V -> given (P,G) -> given (G,V) -> given (P,G,V)
  2. Exact share of (P, G, V) keys (cnt >= 10) that are near-deterministic (Top-1 RF >= 50% / 75%)
  3. Blind Odd -> Even Top-1 and Top-3 RF prediction accuracy (Wilcoxon across 103 Even folios)
  4. Top 15 deterministic (P, G, V) -> RF table lookup rules!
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

OUT_JSON = ROOT / "results" / "exp390_390exp_milestone_rf_lookup_table_reverse_engineering.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp390() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_tups = []
    even_by_folio = defaultdict(list)
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        for t in ln.tokens:
            tup = _extract_5slots(t.word, sub_map)
            if _fnum(ln.folio) % 2 == 1:
                odd_tups.append(tup)
            else:
                even_by_folio[ln.folio].append(tup)

    # Train conditional RF tables strictly on Odd folios
    rf_all = Counter(t[3] for t in odd_tups)
    n_odd = len(odd_tups)
    V_rf = len(rf_all) + 1
    top1_marg = rf_all.most_common(1)[0][0]
    top3_marg = {k for k, _ in rf_all.most_common(3)}

    cond_specs = {
        "Marginal_RF": lambda t: (),
        "Given_P": lambda t: (t[0],),
        "Given_G": lambda t: (t[1],),
        "Given_V": lambda t: (t[2],),
        "Given_PG": lambda t: (t[0], t[1]),
        "Given_GV": lambda t: (t[1], t[2]),
        "Given_PV": lambda t: (t[0], t[2]),
        "Given_PGV": lambda t: (t[0], t[1], t[2]),
    }
    tables = {nm: defaultdict(Counter) for nm in cond_specs}
    tots = {nm: Counter() for nm in cond_specs}
    for t in odd_tups:
        rf = t[3]
        for nm, fn in cond_specs.items():
            k = fn(t)
            tables[nm][k][rf] += 1
            tots[nm][k] += 1

    # Evaluate blind on Even folios (>= 20 tokens)
    eval_folios = sorted(f for f, ts in even_by_folio.items() if len(ts) >= 20)
    per_spec = {}
    fol_bpt = {nm: [] for nm in cond_specs}
    fol_acc1 = {nm: [] for nm in cond_specs}

    for nm, fn in cond_specs.items():
        b_tot, c1_tot, c3_tot, n_tot = 0.0, 0, 0, 0
        for f in eval_folios:
            fb, fc1, fn_ = 0.0, 0, 0
            for t in even_by_folio[f]:
                rf = t[3]
                k = fn(t)
                p0 = (rf_all[rf] + 0.5) / (n_odd + 0.5 * V_rf)
                if nm == "Marginal_RF":
                    p = p0
                    pred1 = top1_marg
                    pred3 = top3_marg
                else:
                    p = (tables[nm][k][rf] + 5.0 * p0) / (tots[nm][k] + 5.0)
                    if tots[nm][k] > 0:
                        mc = tables[nm][k].most_common(3)
                        pred1 = mc[0][0]
                        pred3 = {x[0] for x in mc}
                    else:
                        pred1 = top1_marg
                        pred3 = top3_marg
                fb += -math.log2(max(p, 1e-15))
                if rf == pred1:
                    fc1 += 1
                if rf in pred3:
                    c3_tot += 1
                fn_ += 1
            b_tot += fb; c1_tot += fc1; n_tot += fn_
            fol_bpt[nm].append(fb / fn_)
            fol_acc1[nm].append(fc1 / fn_)

        per_spec[nm] = {
            "blind_even_bpt": round(b_tot / n_tot, 4),
            "blind_even_top1_acc_pct": round(c1_tot / n_tot * 100.0, 2),
            "blind_even_top3_acc_pct": round(c3_tot / n_tot * 100.0, 2),
        }

    # Wilcoxon tests: PGV beats Marginal, PGV beats best single dial (V)
    _, p_pgv_vs_marg = wilcoxon(fol_bpt["Marginal_RF"], fol_bpt["Given_PGV"], alternative="greater")
    _, p_pgv_vs_v = wilcoxon(fol_bpt["Given_V"], fol_bpt["Given_PGV"], alternative="greater")
    _, p_acc_pgv_vs_marg = wilcoxon(fol_acc1["Given_PGV"], fol_acc1["Marginal_RF"], alternative="greater")

    # Determinism of (P, G, V) -> RF keys (cnt >= 10 in Odd) and blind Even accuracy on those keys
    even_pgv = defaultdict(Counter)
    for f in eval_folios:
        for t in even_by_folio[f]:
            even_pgv[(t[0], t[1], t[2])][t[3]] += 1

    keys_ge10 = []
    for k, cnt_o in tots["Given_PGV"].items():
        if cnt_o < 10:
            continue
        top_rf, top_c = tables["Given_PGV"][k].most_common(1)[0]
        purity_o = top_c / cnt_o
        cnt_e = sum(even_pgv[k].values())
        acc_e = even_pgv[k][top_rf] / cnt_e if cnt_e > 0 else 0.0
        keys_ge10.append({
            "PGV_key": "|".join(k),
            "predicted_RF": top_rf,
            "odd_cnt": int(cnt_o),
            "odd_top1_purity_pct": round(purity_o * 100.0, 1),
            "even_cnt": int(cnt_e),
            "even_blind_acc_pct": round(acc_e * 100.0, 1),
        })

    keys_ge10.sort(key=lambda x: (-x["odd_top1_purity_pct"], -x["odd_cnt"]))
    n_ge50 = sum(1 for x in keys_ge10 if x["odd_top1_purity_pct"] >= 50.0)
    n_ge75 = sum(1 for x in keys_ge10 if x["odd_top1_purity_pct"] >= 75.0)

    result = {
        "experiment": "Exp390",
        "n_odd_tokens": n_odd,
        "n_even_folios": len(eval_folios),
        "partA_factor_decomposition_RF_prediction": per_spec,
        "wilcoxon_p_PGV_vs_Marginal_bpt": float(p_pgv_vs_marg),
        "wilcoxon_p_PGV_vs_V_only_bpt": float(p_pgv_vs_v),
        "wilcoxon_p_PGV_vs_Marginal_top1_acc": float(p_acc_pgv_vs_marg),
        "partB_lookup_table_determinism": {
            "n_PGV_keys_ge10": len(keys_ge10),
            "n_keys_purity_ge50pct": n_ge50,
            "pct_keys_purity_ge50pct": round(n_ge50 / max(len(keys_ge10), 1) * 100.0, 1),
            "n_keys_purity_ge75pct": n_ge75,
            "pct_keys_purity_ge75pct": round(n_ge75 / max(len(keys_ge10), 1) * 100.0, 1),
        },
        "partC_top15_deterministic_PGV_to_RF_rules": keys_ge10[:15],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp390 (390-Exp Milestone) saved to {OUT_JSON}")
    for nm, v in per_spec.items():
        print(f"  {nm:14s}: {v['blind_even_bpt']:.4f} b/tok | Top-1={v['blind_even_top1_acc_pct']:5.2f}% | Top-3={v['blind_even_top3_acc_pct']:5.2f}%")
    print(f"  PGV vs Marginal p={p_pgv_vs_marg:.2e} | PGV vs V-only p={p_pgv_vs_v:.2e}")
    print(f"  Lookup Table Keys (n={len(keys_ge10)}): >=50% purity = {n_ge50} ({n_ge50/max(len(keys_ge10),1)*100:.1f}%) | >=75% purity = {n_ge75} ({n_ge75/max(len(keys_ge10),1)*100:.1f}%)")
    for row in keys_ge10[:6]:
        print(f"    {row['PGV_key']:22s} -> {row['predicted_RF']:8s} | Odd={row['odd_top1_purity_pct']:5.1f}% (n={row['odd_cnt']:3d}) -> Blind Even={row['even_blind_acc_pct']:5.1f}% (n={row['even_cnt']:3d})")
    return result


if __name__ == "__main__":
    run_exp390()
