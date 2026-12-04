#!/usr/bin/env python3
"""
Exp467: Unmasking the Left-Margin Dial — When We Strip the Autonomous Rotating Prefix
from w0, Does the Peeled Stem Echo Inside Its Own Folio's Body (w1..wLast) and Match
Pharma Lf Ingredient Labels?

Tests across Herbal-A (S1), Balneo (S2), and Q20 Recipes (S3):
  1. Raw w0 exact match in SAME folio's w1..wLast vs 1000x cross-folio shuffled null.
  2. Prefix-peeled w0 stem match in SAME folio's peeled w1..wLast (strictly for w0 words
     that do NOT appear raw in w1..wLast — i.e., genuine morphological unmasking!) vs
     1000x cross-folio shuffled null.
  3. Herbal-A w0 vs Pharma Lf: raw overlap vs prefix-peeled stem overlap (testing whether
     stripping the left-margin prefix dial reveals hidden Pharma ingredient matches).
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp467_peeled_w0_roots_same_folio_echo_and_pharma_lf_matching.json"
ROT_PREFS = ("qo", "ch", "sh", "o", "d")


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _peel_rot_prefix(w: str) -> str:
    for p in ROT_PREFS:
        if w.startswith(p) and len(w) > len(p) + 1:
            return w[len(p):]
    return w


def _eval_section_echo(folio_w0: dict[str, list[str]], folio_body: dict[str, set[str]], seed: int) -> dict:
    folios = sorted(f for f in folio_w0 if len(folio_w0[f]) >= 3 and len(folio_body[f]) >= 10)
    body_peeled = {f: {_peel_rot_prefix(w) for w in folio_body[f]} for f in folios}

    def _rates(f_order_body):
        raw_hit = raw_tot = 0
        unmask_hit = unmask_tot = 0
        for f, bf in zip(folios, f_order_body):
            b_raw = folio_body[bf]
            b_pl = body_peeled[bf]
            for w in folio_w0[f]:
                raw_tot += 1
                in_raw = (w in b_raw)
                if in_raw:
                    raw_hit += 1
                else:
                    # Strictly unmasked: w NOT in body raw, check if peeled stem IS in body peeled!
                    pl = _peel_rot_prefix(w)
                    if pl != w and len(pl) >= 3:
                        unmask_tot += 1
                        if pl in b_pl:
                            unmask_hit += 1
        return raw_hit / max(raw_tot, 1), unmask_hit / max(unmask_tot, 1), raw_tot, unmask_tot

    obs_raw, obs_unm, n_raw, n_unm = _rates(folios)
    rng = random.Random(seed)
    null_raw, null_unm = [], []
    for _ in range(1000):
        bf_sh = list(folios)
        rng.shuffle(bf_sh)
        nr, nu, _, _ = _rates(bf_sh)
        null_raw.append(nr)
        null_unm.append(nu)

    nr_m, nu_m = float(np.mean(null_raw)), float(np.mean(null_unm))
    p_raw = (1 + sum(x >= obs_raw - 1e-12 for x in null_raw)) / 1001.0
    p_unm = (1 + sum(x >= obs_unm - 1e-12 for x in null_unm)) / 1001.0

    return {
        "n_folios": len(folios),
        "raw_w0_same_folio_body_echo": {
            "n_w0": n_raw,
            "obs_pct": round(obs_raw * 100.0, 2),
            "cross_folio_null_pct": round(nr_m * 100.0, 2),
            "ratio": round(obs_raw / max(nr_m, 1e-9), 3),
            "perm_p_gt": round(float(p_raw), 4),
        },
        "strictly_unmasked_peeled_w0_same_folio_echo": {
            "n_unmasked_w0": n_unm,
            "obs_pct": round(obs_unm * 100.0, 2),
            "cross_folio_null_pct": round(nu_m * 100.0, 2),
            "ratio": round(obs_unm / max(nu_m, 1e-9), 3),
            "perm_p_gt": round(float(p_unm), 4),
        },
    }


def run_exp467() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    sec_w0 = {"Herbal_A_S1": defaultdict(list), "Balneo_S2": defaultdict(list), "Q20_Recipes_S3": defaultdict(list)}
    sec_body = {"Herbal_A_S1": defaultdict(set), "Balneo_S2": defaultdict(set), "Q20_Recipes_S3": defaultdict(set)}
    pharma_lf = set()

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "P" and "Lf" in lt:
            for w in ws:
                if len(w) >= 2:
                    pharma_lf.add(w)
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        sec = None
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            sec = "Herbal_A_S1"
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            sec = "Balneo_S2"
        elif 103 <= fn <= 116 and str(ln.hand) == "3":
            sec = "Q20_Recipes_S3"
        if sec:
            sec_w0[sec][ln.folio].append(ws[0])
            for w in ws[1:]:
                sec_body[sec][ln.folio].add(w)

    # Pharma Lf raw vs peeled match on Herbal-A w0 vs Herbal-A body
    ha_w0_all = [w for ws in sec_w0["Herbal_A_S1"].values() for w in ws]
    ha_body_all = [w for ws in sec_body["Herbal_A_S1"].values() for w in ws]
    lf_peeled = {_peel_rot_prefix(w) for w in pharma_lf if len(_peel_rot_prefix(w)) >= 3}

    w0_raw_lf = sum(1 for w in ha_w0_all if w in pharma_lf)
    bd_raw_lf = sum(1 for w in ha_body_all if w in pharma_lf)
    or_raw, p_raw = fisher_exact([[w0_raw_lf, len(ha_w0_all) - w0_raw_lf], [bd_raw_lf, len(ha_body_all) - bd_raw_lf]])

    w0_pl_lf = sum(1 for w in ha_w0_all if _peel_rot_prefix(w) in lf_peeled)
    bd_pl_lf = sum(1 for w in ha_body_all if _peel_rot_prefix(w) in lf_peeled)
    or_pl, p_pl = fisher_exact([[w0_pl_lf, len(ha_w0_all) - w0_pl_lf], [bd_pl_lf, len(ha_body_all) - bd_pl_lf]])

    result = {
        "experiment": "Exp467",
        "Herbal_A_S1": _eval_section_echo(sec_w0["Herbal_A_S1"], sec_body["Herbal_A_S1"], seed=4671),
        "Balneo_S2": _eval_section_echo(sec_w0["Balneo_S2"], sec_body["Balneo_S2"], seed=4672),
        "Q20_Recipes_S3": _eval_section_echo(sec_w0["Q20_Recipes_S3"], sec_body["Q20_Recipes_S3"], seed=4673),
        "herbalA_w0_vs_pharma_lf": {
            "raw_w0_in_lf_pct": round(100.0 * w0_raw_lf / max(len(ha_w0_all), 1), 2),
            "raw_body_in_lf_pct": round(100.0 * bd_raw_lf / max(len(ha_body_all), 1), 2),
            "raw_OR": round(float(or_raw), 3),
            "raw_fisher_p": round(float(p_raw), 5),
            "peeled_w0_in_peeled_lf_pct": round(100.0 * w0_pl_lf / max(len(ha_w0_all), 1), 2),
            "peeled_body_in_peeled_lf_pct": round(100.0 * bd_pl_lf / max(len(ha_body_all), 1), 2),
            "peeled_OR": round(float(or_pl), 3),
            "peeled_fisher_p": round(float(p_pl), 5),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp467 (Unmasking Left-Margin Dial: Peeled w0 Echo & Pharma Lf) saved to {OUT_JSON}")
    for sec in ("Herbal_A_S1", "Balneo_S2", "Q20_Recipes_S3"):
        d = result[sec]
        rw = d["raw_w0_same_folio_body_echo"]
        un = d["strictly_unmasked_peeled_w0_same_folio_echo"]
        print(f"  {sec:15s}: Raw={rw['obs_pct']:5.2f}% vs {rw['cross_folio_null_pct']:5.2f}% ({rw['ratio']:.2f}x, p={rw['perm_p_gt']:.4f}) | Unmasked Peeled={un['obs_pct']:5.2f}% vs {un['cross_folio_null_pct']:5.2f}% ({un['ratio']:.2f}x, p={un['perm_p_gt']:.4f})")
    lf = result["herbalA_w0_vs_pharma_lf"]
    print(f"  Herbal-A w0 vs Pharma Lf: Raw OR={lf['raw_OR']} (p={lf['raw_fisher_p']}) | Peeled OR={lf['peeled_OR']} (p={lf['peeled_fisher_p']})")
    return result


if __name__ == "__main__":
    run_exp467()
