#!/usr/bin/env python3
"""
Exp962 ([Hole L2-1 / L2-3]): Honest Confound Control of Exp959/960's Parallel
Pharma (@Lf/@Lc) & Zodiac (Early/Late) Dissociations via Stratified CMH
Controlling for Stem Vowel Polarity (V:e vs V:a/o) & Surface Word-Final Char
==============================================================================
Exp959/960 found that BOTH Pharma @Lf (Plant-Part) and Zodiac Early/Warm
labels transfer to W_last (OR=3.29 / 2.82) and Currier A (OR=2.13 / 1.40) in
codex prose, whereas @Lc (Jar) and Zodiac Late/Cool transfer to early slots
and Currier B.

Critical self-correction check:
  Does that dissociation survive Cochran-Mantel-Haenszel (CMH) stratification
  by (Stem Vowel Class x Surface Ending), OR is it an orthographic/vowel
  confound driven by V:a/o vs V:e spelling?

We report the exact unstratified vs CMH-stratified OR and p-value honestly.
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import chi2, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp960_960exp_milestone_zodiac_lz_earlywarm_vs_latecool_prose_transfer import (
    EARLY_WARM_FOLS,
    LATE_COOL_FOLS,
)


def vowel_class(stem: str) -> str:
    has_e = "e" in stem
    has_ao = ("a" in stem) or ("o" in stem)
    if has_e and not has_ao:
        return "V_e_only"
    if has_ao and not has_e:
        return "V_ao_only"
    if has_e and has_ao:
        return "V_mixed"
    return "V_none"


def ending_class(word: str) -> str:
    if not word:
        return "other"
    c = word[-1]
    if c == "y":
        return "end_y"
    if c in ("r", "l"):
        return "end_rl"
    if c in ("n", "m"):
        return "end_nm"
    return "end_other"


def cmh_test(strata_tables: dict[str, list[list[int]]]) -> dict:
    # Each table is [[a, b], [c, d]]
    num_or = 0.0
    den_or = 0.0
    num_z = 0.0
    var_z = 0.0
    n_used = 0
    for _, tab in strata_tables.items():
        a, b = tab[0]
        c, d = tab[1]
        n = a + b + c + d
        if n <= 1:
            continue
        r1 = a + b
        r2 = c + d
        c1 = a + c
        c2 = b + d
        if r1 == 0 or r2 == 0 or c1 == 0 or c2 == 0:
            continue
        n_used += 1
        num_or += (a * d) / n
        den_or += (b * c) / n
        exp_a = (r1 * c1) / n
        v_a = (r1 * r2 * c1 * c2) / (n * n * (n - 1))
        num_z += a - exp_a
        var_z += v_a
    cmh_or = (num_or / den_or) if den_or > 0 else float("inf")
    stat = ((abs(num_z) - 0.5) ** 2 / var_z) if (var_z > 0 and abs(num_z) > 0.5) else 0.0
    p_val = float(chi2.sf(stat, df=1)) if var_z > 0 else 1.0
    return {
        "n_informative_strata": n_used,
        "cmh_or": round(float(cmh_or), 3),
        "cmh_chi2": round(float(stat), 3),
        "cmh_p": float(f"{p_val:.4e}") if p_val < 1e-4 else round(p_val, 5),
    }


def run_exp962() -> dict:
    print("=== Exp962 ([Hole L2-1/L2-3]): CMH Vowel x Ending Confound Control of Exp959/960 ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    prose_cnt = Counter(strip_core(w) for w in all_p_ws)
    top50 = {s for s, _ in prose_cnt.most_common(50)}

    lf_set, lc_set, ze_set, zl_set = set(), set(), set(), set()
    for r in lines:
        if r.locus_class != "L" or not r.tokens:
            continue
        for t in r.tokens:
            if not re.match(r"^[a-z]+$", t.word):
                continue
            st = strip_core(t.word)
            if st in top50:
                continue
            if r.section == "P":
                if (r.locus_type or "").endswith("Lf"):
                    lf_set.add(st)
                elif (r.locus_type or "").endswith("Lc"):
                    lc_set.add(st)
            elif r.section == "Z" and len(st) >= 2:
                if r.folio in EARLY_WARM_FOLS:
                    ze_set.add(st)
                elif r.folio in LATE_COOL_FOLS:
                    zl_set.add(st)

    lf_only = lf_set - lc_set
    lc_only = lc_set - lf_set
    ze_only = ze_set - zl_set
    zl_only = zl_set - ze_set

    # Collect prose token records: (stem, word, is_wlast, is_curA, is_curAB)
    pharma_toks = []  # (group 1=Lf / 0=Lc, stratum, is_wlast, is_curA, has_ab)
    zodiac_toks = []  # (group 1=Early / 0=Late, stratum, is_wlast, is_curA, has_ab)

    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        nw = len(ws)
        has_ab = r.language in ("A", "B")
        is_ca = r.language == "A"
        for wi, w in enumerate(ws):
            st = strip_core(w)
            is_wl = wi == nw - 1
            strat = f"{vowel_class(st)}|{ending_class(w)}"
            if st in lf_only:
                pharma_toks.append((1, strat, is_wl, is_ca, has_ab))
            elif st in lc_only:
                pharma_toks.append((0, strat, is_wl, is_ca, has_ab))
            if st in ze_only:
                zodiac_toks.append((1, strat, is_wl, is_ca, has_ab))
            elif st in zl_only:
                zodiac_toks.append((0, strat, is_wl, is_ca, has_ab))

    def eval_pair(toks: list[tuple], target: str) -> dict:
        raw = [[0, 0], [0, 0]]
        strata = defaultdict(lambda: [[0, 0], [0, 0]])
        for grp, strat, is_wl, is_ca, has_ab in toks:
            if target == "curA" and not has_ab:
                continue
            y = is_wl if target == "wlast" else is_ca
            row = 0 if grp == 1 else 1
            col = 0 if y else 1
            raw[row][col] += 1
            strata[strat][row][col] += 1
        od, p = fisher_exact(raw)
        cmh = cmh_test(strata)
        return {
            "unstratified_or": round(float(od), 3),
            "unstratified_p": float(f"{p:.4e}") if p < 1e-4 else round(float(p), 5),
            "cmh_stratified": cmh,
            "survives_cmh_p05": cmh["cmh_p"] < 0.05,
        }

    res = {
        "pharma_lf_vs_lc_wlast": eval_pair(pharma_toks, "wlast"),
        "pharma_lf_vs_lc_curA": eval_pair(pharma_toks, "curA"),
        "zodiac_early_vs_late_wlast": eval_pair(zodiac_toks, "wlast"),
        "zodiac_early_vs_late_curA": eval_pair(zodiac_toks, "curA"),
    }

    for k, v in res.items():
        cmh = v["cmh_stratified"]
        verdict = "SURVIVES" if v["survives_cmh_p05"] else "CONFOUNDED (NULL)"
        print(
            f"  {k:28s}: Raw OR={v['unstratified_or']:5.2f} (p={v['unstratified_p']}) -> "
            f"CMH OR={cmh['cmh_or']:5.2f} (p={cmh['cmh_p']}, strata={cmh['n_informative_strata']}) [{verdict}]"
        )

    out = {
        "experiment": "Exp962_CMH_Vowel_x_Ending_Confound_Control_of_Pharma_and_Zodiac_Dissociations",
        "stratification": "Stem Vowel Class (V_e_only / V_ao_only / V_mixed / V_none) x Surface Ending (y / rl / nm / other)",
        "results": res,
        "n_surviving_of_4": sum(1 for v in res.values() if v["survives_cmh_p05"]),
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp962_cmh_vowel_x_ending_confound_control_of_pharma_and_zodiac_dissociations.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp962()
