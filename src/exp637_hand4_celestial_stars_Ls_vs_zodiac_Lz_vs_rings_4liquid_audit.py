#!/usr/bin/env python3
"""
Exp637 (Physical-Anchor Confrontation / 勝負手 — W3):
Single-Scribe (Hand 4) Celestial Domain Confrontation — Astro Stars (`Ls`) vs Zodiac Nymphs (`Lz`)
vs Same-Page Circular Rings (`@RC`) on the 4 Liquid Nominal Suffixes (`-al, -ol, -ar, -or`)!

Prior-check context (src/check_prior_experiments.py):
  - Directly tests the massive same-domain Astro/Zodiac contrast uncovered in Exp634:
      `Astro Lz Zodiac vs Ls Stars` 4-liquid chi2 = 18.273 (p = 3.86e-4), where Stars (`Ls`) carry
      11x more `-or` (9.52% vs 0.87%, p = 1.63e-4) and 4x more `-ol` (9.52% vs 2.33%, p = 0.0053)!
  - Explicitly accounts for Exp310 (Hand 4 5-slot double dissociation of Ls vs Lz from their own
    circular rings), Exp336 (Zodiac ring V:a/V:e null), and Exp589 (Zodiac concentric solstice flip).
  - Crucial confound control:
      1. Compare `Ls Stars` vs `Astro Circular Rings (@R/@C on Astro folios)` AND `Lz Zodiac` vs
         `Zodiac Circular Rings (@R/@C on Zodiac folios)` strictly within Hand 4!
         -> If Astro Rings ALSO have high `-ol/-or` like Stars, the split is a folio/section
            dialect difference; if `Ls` & `Lz` diverge from their OWN same-domain rings (or in
            opposite directions), it is a pure physical-object classifier!
      2. Check Zodiac Pre-Solstice (Pisces-Gemini) vs Post-Solstice (Cancer-Sagittarius) to verify
         whether `Lz`'s 85% `V:a` (`-al/-ar`) is a year-round object classifier or a seasonal artifact!
      3. Inspect exact same-folio paired contrasts on Astro/Cosmo folios that have BOTH `Ls` & rings!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp637_hand4_celestial_stars_Ls_vs_zodiac_Lz_vs_rings_4liquid_audit.json"
LIQUIDS = ["al", "ol", "ar", "or"]
PRE_SOLSTICE = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2"}
POST_SOLSTICE = {"f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"}


def _liq(w: str) -> str:
    for s in LIQUIDS:
        if w.endswith(s) and len(w) > 2:
            return s
    return "OTHER"


def _profile(ws: list[str]) -> dict:
    cnt = Counter(_liq(w) for w in ws)
    n = len(ws)
    nl = sum(cnt[s] for s in LIQUIDS)
    vo = cnt["ol"] + cnt["or"]
    va = cnt["al"] + cnt["ar"]
    vl = cnt["al"] + cnt["ol"]
    vr = cnt["ar"] + cnt["or"]
    return {
        "n_tokens": n,
        "n_liquid": nl,
        "liquid_pct": round(100.0 * nl / max(n, 1), 2),
        "counts": {s: cnt[s] for s in LIQUIDS},
        "pct_of_all": {f"-{s}": round(100.0 * cnt[s] / max(n, 1), 2) for s in LIQUIDS},
        "pct_within_liquid": {f"-{s}": round(100.0 * cnt[s] / max(nl, 1), 2) for s in LIQUIDS},
        "Va_within_liquid_pct": round(100.0 * va / max(nl, 1), 2),
        "Vo_within_liquid_pct": round(100.0 * vo / max(nl, 1), 2),
        "L_within_liquid_pct": round(100.0 * vl / max(nl, 1), 2),
        "R_within_liquid_pct": round(100.0 * vr / max(nl, 1), 2),
    }


def _compare(w1: list[str], w2: list[str]) -> dict:
    c1 = Counter(_liq(w) for w in w1)
    c2 = Counter(_liq(w) for w in w2)
    m = np.array([[c1[s] for s in LIQUIDS], [c2[s] for s in LIQUIDS]], dtype=int)
    valid = m.sum(axis=0) > 0
    chi2_v, pv = (chi2_contingency(m[:, valid])[:2] if valid.sum() >= 2 and m.sum(axis=1).min() > 0 else (0.0, 1.0))
    # Vo vs Va within liquids
    vo1, va1 = c1["ol"] + c1["or"], c1["al"] + c1["ar"]
    vo2, va2 = c2["ol"] + c2["or"], c2["al"] + c2["ar"]
    or_vo, p_vo = fisher_exact([[vo1, va1], [vo2, va2]])
    # -r vs -l within liquids
    r1, l1 = c1["ar"] + c1["or"], c1["al"] + c1["ol"]
    r2, l2 = c2["ar"] + c2["or"], c2["al"] + c2["ol"]
    or_rl, p_rl = fisher_exact([[r1, l1], [r2, l2]])
    # -or all tokens
    or_or, p_or = fisher_exact([[c1["or"], len(w1) - c1["or"]], [c2["or"], len(w2) - c2["or"]]])
    return {
        "n1": len(w1), "n2": len(w2),
        "chi2_4liq": round(float(chi2_v), 3),
        "chi2_4liq_p": float(f"{pv:.3e}"),
        "Vo_vs_Va_within_liq_or": round(float(or_vo), 3),
        "Vo_vs_Va_within_liq_p": float(f"{p_vo:.3e}"),
        "R_vs_L_within_liq_or": round(float(or_rl), 3),
        "R_vs_L_within_liq_p": float(f"{p_rl:.3e}"),
        "suffix_or_all_tokens_or": round(float(or_or), 3),
        "suffix_or_all_tokens_p": float(f"{p_or:.3e}"),
    }


def run_exp637() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect celestial strata (ALL + strictly Hand 4)
    strata_all = defaultdict(list)
    strata_h4 = defaultdict(list)
    fol_ls = defaultdict(list)
    fol_rc = defaultdict(list)
    ls_by_sec = defaultdict(list)
    ls_by_hand = defaultdict(list)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        sec = str(ln.section or "")
        hand = str(ln.hand or "")
        fol = ln.folio
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue

        is_ls = ("L" in lt and lt.endswith("Ls"))
        is_lz = ("L" in lt and lt.endswith("Lz"))
        is_ring = ("R" in lt or "C" in lt) and ("L" not in lt)

        if is_ls:
            strata_all["Ls_Stars_All"].extend(ws)
            ls_by_sec[sec].extend(ws)
            ls_by_hand[hand].extend(ws)
            fol_ls[fol].extend(ws)
            if hand == "4":
                strata_h4["H4_Ls_Stars"].extend(ws)
        elif is_lz:
            strata_all["Lz_Zodiac_All"].extend(ws)
            if fol in PRE_SOLSTICE:
                strata_all["Lz_PreSolstice"].extend(ws)
            elif fol in POST_SOLSTICE:
                strata_all["Lz_PostSolstice"].extend(ws)
            if hand == "4":
                strata_h4["H4_Lz_Zodiac"].extend(ws)
        elif is_ring:
            fol_rc[fol].extend(ws)
            if sec == "A":
                strata_all["Astro_Rings_All"].extend(ws)
                if hand == "4":
                    strata_h4["H4_Astro_Rings"].extend(ws)
            elif sec == "Z":
                strata_all["Zodiac_Rings_All"].extend(ws)
                if hand == "4":
                    strata_h4["H4_Zodiac_Rings"].extend(ws)
            elif sec == "C":
                strata_all["Cosmo_Rings_All"].extend(ws)

    # Same-folio paired Astro folios containing BOTH Ls Stars and Circular Rings
    shared_ls_folios = sorted(f for f in fol_ls if f in fol_rc)
    same_fol_ls = [w for f in shared_ls_folios for w in fol_ls[f]]
    same_fol_rc = [w for f in shared_ls_folios for w in fol_rc[f]]

    out = {
        "experiment": "Exp637 (勝負手): Single-Scribe (Hand 4) Celestial Domain — Stars (Ls) vs Zodiac Nymphs (Lz) vs Circular Rings (@RC) on 4 Liquid Suffixes",
        "ls_breakdown_by_hand": {h: _profile(ws) for h, ws in sorted(ls_by_hand.items())},
        "ls_breakdown_by_section": {s: _profile(ws) for s, ws in sorted(ls_by_sec.items())},
        "all_celestial_strata": {k: _profile(v) for k, v in sorted(strata_all.items())},
        "strict_hand4_only_strata": {k: _profile(v) for k, v in sorted(strata_h4.items())},
        "key_comparisons": {
            "H4_Ls_Stars_vs_H4_Lz_Zodiac": _compare(strata_h4["H4_Ls_Stars"], strata_h4["H4_Lz_Zodiac"]),
            "H4_Astro_Rings_vs_H4_Zodiac_Rings": _compare(strata_h4["H4_Astro_Rings"], strata_h4["H4_Zodiac_Rings"]),
            "H4_Ls_Stars_vs_H4_Astro_Rings": _compare(strata_h4["H4_Ls_Stars"], strata_h4["H4_Astro_Rings"]),
            "H4_Lz_Zodiac_vs_H4_Zodiac_Rings": _compare(strata_h4["H4_Lz_Zodiac"], strata_h4["H4_Zodiac_Rings"]),
            "All_Ls_Stars_vs_SameFolio_Rings": _compare(same_fol_ls, same_fol_rc),
            "Zodiac_Lz_PreSolstice_vs_PostSolstice": _compare(strata_all["Lz_PreSolstice"], strata_all["Lz_PostSolstice"]),
            "All_Astro_Rings_vs_All_Zodiac_Rings": _compare(strata_all["Astro_Rings_All"], strata_all["Zodiac_Rings_All"]),
        },
        "same_folio_ls_ring_folios": shared_ls_folios,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp637()
