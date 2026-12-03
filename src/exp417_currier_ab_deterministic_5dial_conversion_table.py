#!/usr/bin/env python3
"""
Exp417 (Route B2): Currier A <-> B Deterministic 5-Dial Conversion Table Audit
(Blind Odd -> Even Replication Across Shared Core Roots).

Tests whether the systematic shift between Currier A and Currier B is a DETERMINISTIC
5-dial table-lookup conversion rule: for every core root (G, V, RF) appearing in BOTH
Currier A and Currier B, train the conditional A->B suffix/prefix conversion table
strictly on Odd folios, then evaluate 100% BLIND on Even Currier-B folios (exact Top-1
& Top-3 accuracy and cross-entropy gain vs marginal Currier-B baseline)!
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
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots as parse_5dial

OUT_JSON = ROOT / "results" / "exp417_currier_ab_deterministic_5dial_conversion_table.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp417() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect (G, V, RF) -> Counter of Suffix S and Prefix P in Odd-A, Odd-B, Even-B
    odd_a_S = defaultdict(Counter)
    odd_b_S = defaultdict(Counter)
    even_b_by_folio = defaultdict(list)
    marg_b_S = Counter()

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        lang = meta.get(ln.folio, {}).get("L", "?")
        if lang not in ("A", "B"):
            continue
        is_odd = (_fnum(ln.folio) % 2 == 1)
        for t in ln.tokens:
            p, g, v, rf, s = parse_5dial(t.word, sub_map)
            root = (g, v, rf)
            if is_odd and lang == "A":
                odd_a_S[root][s] += 1
            elif is_odd and lang == "B":
                odd_b_S[root][s] += 1
                marg_b_S[s] += 1
            elif (not is_odd) and lang == "B":
                even_b_by_folio[ln.folio].append((root, s))

    # Build deterministic A-dominant-suffix -> B-suffix conversion table from Odd shared roots!
    conv_S = defaultdict(Counter)
    shared_roots_odd = [r for r in odd_a_S if r in odd_b_S and sum(odd_a_S[r].values()) >= 3 and sum(odd_b_S[r].values()) >= 3]
    for r in shared_roots_odd:
        dom_a = odd_a_S[r].most_common(1)[0][0]
        for sb, c in odd_b_S[r].items():
            conv_S[dom_a][sb] += c

    all_S = sorted(marg_b_S.keys())
    V = len(all_S)
    tot_marg = sum(marg_b_S.values())
    marg_top1 = marg_b_S.most_common(1)[0][0]

    # Evaluate 100% BLIND on Even Currier-B folios for roots that appeared in Odd Currier-A!
    folio_gains_bpt = []
    tot_tok = 0
    hits_marg = 0
    hits_conv = 0
    hits_conv_top3 = 0
    for f, items in sorted(even_b_by_folio.items()):
        sub = [(r, s) for r, s in items if r in odd_a_S and sum(odd_a_S[r].values()) >= 3]
        if len(sub) < 10:
            continue
        ce_m = 0.0
        ce_c = 0.0
        for r, s in sub:
            dom_a = odd_a_S[r].most_common(1)[0][0]
            # Marginal prob
            pm = (marg_b_S[s] + 1.0) / (tot_marg + V)
            # Conversion table prob P(S_B | dom_S_A)
            row_c = conv_S[dom_a]
            rc_tot = sum(row_c.values())
            pc = (row_c[s] + 1.0) / (rc_tot + V) if rc_tot > 0 else pm
            ce_m -= math.log2(pm)
            ce_c -= math.log2(pc)
            tot_tok += 1
            if s == marg_top1:
                hits_marg += 1
            if rc_tot > 0:
                top3 = [k for k, _ in row_c.most_common(3)]
                if s == top3[0]:
                    hits_conv += 1
                if s in top3:
                    hits_conv_top3 += 1
            elif s == marg_top1:
                hits_conv += 1
                hits_conv_top3 += 1
        folio_gains_bpt.append((ce_m - ce_c) / len(sub))

    w_stat, w_p = wilcoxon(folio_gains_bpt, alternative="greater")

    # Top conversion rules (A dominant suffix -> B dominant suffix)
    rules = []
    for sa, cnts in sorted(conv_S.items(), key=lambda kv: sum(kv[1].values()), reverse=True)[:10]:
        tot = sum(cnts.values())
        top_sb, top_c = cnts.most_common(1)[0]
        rules.append({
            "CurrierA_dom_S": sa,
            "CurrierB_top_S": top_sb,
            "conversion_purity_pct": round(top_c / tot * 100.0, 1),
            "n_odd_B_tokens": tot,
        })

    result = {
        "experiment": "Exp417",
        "n_shared_roots_odd": len(shared_roots_odd),
        "n_even_B_folios_tested": len(folio_gains_bpt),
        "n_even_B_tokens_tested": tot_tok,
        "blind_even_B_suffix_prediction": {
            "marginal_top1_acc_pct": round(hits_marg / max(tot_tok, 1) * 100.0, 2),
            "A_to_B_conv_top1_acc_pct": round(hits_conv / max(tot_tok, 1) * 100.0, 2),
            "A_to_B_conv_top3_acc_pct": round(hits_conv_top3 / max(tot_tok, 1) * 100.0, 2),
            "mean_folio_ce_gain_bpt": round(float(np.mean(folio_gains_bpt)), 4),
            "pct_folios_positive_gain": round(sum(x > 0 for x in folio_gains_bpt) / max(len(folio_gains_bpt), 1) * 100.0, 1),
            "wilcoxon_p_greater": float(f"{w_p:.3e}"),
        },
        "top10_A_to_B_suffix_conversion_rules": rules,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp417 (Currier A->B Deterministic 5-Dial Conversion Table) saved to {OUT_JSON}")
    print(f"  Blind Even-B Suffix Pred: Marg={result['blind_even_B_suffix_prediction']['marginal_top1_acc_pct']:.2f}% -> ConvTop1={result['blind_even_B_suffix_prediction']['A_to_B_conv_top1_acc_pct']:.2f}% (Top3={result['blind_even_B_suffix_prediction']['A_to_B_conv_top3_acc_pct']:.2f}%) | Gain={np.mean(folio_gains_bpt):+.4f} b/tok (p={w_p:.3e})")
    return result


if __name__ == "__main__":
    run_exp417()
