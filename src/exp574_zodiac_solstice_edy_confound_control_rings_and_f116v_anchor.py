#!/usr/bin/env python3
"""
Exp574 (External Physical-Anchor Audit / 勝負手 — Zodiac Solstice `-edy` Confound Control, Circular Rings & `f116v` Marginalia):

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3 (rigorous audit of physical calendar & mixed-script anchors).
  - Exp571 Part A found Pre-Solstice Zodiac `@Lz` labels have 0.0% `-edy` (81.4% `-y`) vs
    Post-Solstice 12.6% `-edy` (58.6% `-y`; OR=3.71, p=0.0152).
  - Exp327/336/485 proved Zodiac `@Lz` flips vowels `V:a <-> V:e` across the Solstice, while
    circular rings (`@Cc`/`@Cr`) were null for `V:a/V:e` (Exp336 p=0.282).

Tests:
  1. Folio-by-Folio Audit of all 12 Zodiac folios (`f70v2`–`f73v`):
     Are the 11 Post-Solstice `-edy` labels distributed across multiple signs or concentrated in 1-2 folios?
  2. Vowel Confound Control (`V:a` vs `V:e`):
     Since `-edy` itself ends in `e` (`-e-dy`), is the Post-Solstice `-edy` jump a mechanical
     byproduct of `Exp327/485`'s `V:a -> V:e` solstice vowel flip, or does it survive even
     strictly within `e`-vowel tokens (`-edy` vs `-ey`)?
  3. Zodiac Circular Ring Prose (`@Cc`/`@Cr`) Pre vs Post Solstice:
     Does the circular ring text show a Pre vs Post Solstice `-edy` / `-y` shift, or is it label-only?
  4. `f116v` External Bilingual/Mixed-Script Anchor:
     Audit all Voynichese tokens on `f116v` (6-suffix profile, exact match to Currier-B prose vs
     Physical Labels `@Lf/@Lc/@Lz/@Ln`).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS

OUT_JSON = ROOT / "results" / "exp574_zodiac_solstice_edy_confound_control_rings_and_f116v_anchor.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]
ZODIAC_ORDER = [
    ("f70v2", "Pisces", "Pre"), ("f70v1", "Aries1", "Pre"), ("f71r", "Aries2", "Pre"),
    ("f71v", "Taurus1", "Pre"), ("f72r1", "Taurus2", "Pre"), ("f72r2", "Gemini", "Pre"),
    ("f72r3", "Cancer", "Post"), ("f72v3", "Leo", "Post"), ("f72v2", "Virgo", "Post"),
    ("f72v1", "Libra", "Post"), ("f73r", "Scorpio", "Post"), ("f73v", "Sagittarius", "Post"),
]
ZOD_PHASE = {f: ph for f, _, ph in ZODIAC_ORDER}


def _suf6(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s if s in SUFS6 else "other"
    return "other"


def run_exp574() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lz_by_fol = defaultdict(Counter)
    ring_by_phase = defaultdict(Counter)
    f116v_words = []
    f116v_sufs = Counter()

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        fol = ln.folio
        if fol in ZOD_PHASE:
            ph = ZOD_PHASE[fol]
            if "L" in lt:
                for t in ln.tokens:
                    s = _suf6(t.word)
                    if s in SUFS6:
                        lz_by_fol[fol][s] += 1
            elif "C" in lt or "R" in lt:
                for t in ln.tokens:
                    s = _suf6(t.word)
                    if s in SUFS6:
                        ring_by_phase[ph][s] += 1
        elif fol == "f116v":
            for t in ln.tokens:
                f116v_words.append(t.word)
                f116v_sufs[_suf6(t.word)] += 1

    # 1. Folio-by-folio table
    fol_table = []
    pre_c, post_c = Counter(), Counter()
    for fol, sign, ph in ZODIAC_ORDER:
        c = lz_by_fol[fol]
        tot = sum(c.values())
        (pre_c if ph == "Pre" else post_c).update(c)
        fol_table.append({
            "folio": fol, "sign": sign, "phase": ph, "n_6suf": tot,
            "edy": c["edy"], "ey": c["ey"], "y": c["y"], "ol_or": c["ol"] + c["or"],
        })

    # 2. Strict within-e-vowel control: among ONLY (-edy, -ey) labels, does -edy surge Post-Solstice?
    #    (If Exp571A were merely a V:a -> V:e vowel flip, -edy and -ey would both rise proportionally!)
    pre_edy, pre_ey = pre_c["edy"], pre_c["ey"]
    post_edy, post_ey = post_c["edy"], post_c["ey"]
    or_e_only, p_e_only = fisher_exact([[post_edy, post_ey], [pre_edy, pre_ey]])

    # Also test -edy vs ALL non-edy (Pre vs Post)
    or_edy_all, p_edy_all = fisher_exact([
        [post_c["edy"], sum(post_c.values()) - post_c["edy"]],
        [pre_c["edy"], sum(pre_c.values()) - pre_c["edy"]],
    ])

    # 3. Circular Ring Prose Pre vs Post Solstice
    r_pre, r_post = ring_by_phase["Pre"], ring_by_phase["Post"]
    or_ring_edy, p_ring_edy = fisher_exact([
        [r_post["edy"], sum(r_post.values()) - r_post["edy"]],
        [r_pre["edy"], sum(r_pre.values()) - r_pre["edy"]],
    ])
    or_ring_y, p_ring_y = fisher_exact([
        [r_pre["y"], r_pre["edy"] + r_pre["ey"]],
        [r_post["y"], r_post["edy"] + r_post["ey"]],
    ])

    def _pcts(c: Counter) -> dict:
        tot = max(sum(c.values()), 1)
        return {s: round(100.0 * c[s] / tot, 1) for s in SUFS6}

    n_post_folios_with_edy = sum(1 for row in fol_table if row["phase"] == "Post" and row["edy"] > 0)

    out = {
        "experiment": "Exp574: Zodiac Solstice -edy Confound Control, Circular Rings & f116v Physical Anchor",
        "part1_zodiac_folio_by_folio": fol_table,
        "n_post_solstice_folios_with_edy": n_post_folios_with_edy,
        "part2_vowel_confound_control": {
            "pre_edy_vs_ey": [pre_edy, pre_ey],
            "post_edy_vs_ey": [post_edy, post_ey],
            "within_e_vowel_edy_vs_ey_or": round(float(or_e_only), 3) if or_e_only != float("inf") else "inf",
            "within_e_vowel_edy_vs_ey_p": float(f"{p_e_only:.3e}"),
            "edy_vs_all_other_pre_vs_post_p": float(f"{p_edy_all:.3e}"),
        },
        "part3_zodiac_circular_rings": {
            "pre_n": sum(r_pre.values()), "post_n": sum(r_post.values()),
            "pre_pcts": _pcts(r_pre), "post_pcts": _pcts(r_post),
            "ring_edy_pre_vs_post_or": round(float(or_ring_edy), 3),
            "ring_edy_pre_vs_post_p": float(f"{p_ring_edy:.3e}"),
            "ring_y_vs_edyey_pre_vs_post_or": round(float(or_ring_y), 3),
            "ring_y_vs_edyey_pre_vs_post_p": float(f"{p_ring_y:.3e}"),
        },
        "part4_f116v_anchor": {
            "n_tokens": len(f116v_words),
            "words": f116v_words,
            "suffix_counts": dict(f116v_sufs),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Exp574 Part 1 (Zodiac 12-Folio -edy Table):")
    for row in fol_table:
        print(f"  {row['folio']} {row['sign']:11s} ({row['phase']:4s}): n={row['n_6suf']:2d} | -edy={row['edy']:2d}, -ey={row['ey']:2d}, -y={row['y']:2d}, -ol/or={row['ol_or']:2d}")
    print(f"Exp574 Part 2 (Vowel Control): -edy vs -ey Pre={pre_edy}/{pre_ey} vs Post={post_edy}/{post_ey} (p={p_e_only:.3e}) | -edy vs All p={p_edy_all:.3e}")
    print(f"Exp574 Part 3 (Circular Rings): Pre (n={sum(r_pre.values())}) {_pcts(r_pre)} vs Post (n={sum(r_post.values())}) {_pcts(r_post)} | -edy OR={or_ring_edy:.2f} (p={p_ring_edy:.3e})")
    print(f"Exp574 Part 4 (f116v): n={len(f116v_words)} tokens, sufs={dict(f116v_sufs)}, words={f116v_words}")
    return out


if __name__ == "__main__":
    run_exp574()
