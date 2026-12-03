#!/usr/bin/env python3
"""
Exp351: Reconciling the Two Faces of `V:a <-> V:e`:
Prose 18/18 Unanimous Line-Final Switch (Exp349) vs. Zodiac Solstice Pre/Post Flip (Exp336/Exp339)!

Why does `V:a <-> V:e` inside identical `(P, G)` frames act as a 100% unanimous (18/18) Line-Final
switch in MS 408 prose (OR = 3.56, p = 7.6e-6), while in Zodiac `Lz` labels it flips at the Summer
Solstice (V:a 37.2% -> 6.5%, p = 3.5e-12; V:e 16.2% -> 52.9%, p = 5.7e-13)?

  1. Part A — Exact Suffix-Class Coupling (`V:a` vs `V:e` -> `S` distribution) in:
     (i) Prose Line-Final vs. Prose Line-Medial, AND
     (ii) Zodiac Pre-Solstice `Lz` vs. Zodiac Post-Solstice `Lz`!
     Computes exact cosine similarity between the Prose `(Line-Final - Line-Medial)` suffix shift
     and the Zodiac `(Pre-Solstice - Post-Solstice)` suffix shift!
  2. Part B — Holding Suffix `S` Strictly Fixed in Prose:
     Tests whether `V:a` STILL surges at Line-Final when comparing tokens with the EXACT SAME
     suffix `S` (`S:NONE`, `S:y`, `S:s`, `S:r`, `S:l`, `S:n`), isolating pure Vowel-Slot effect
     from `V-S` rhyme coupling (`-am/-ar/-al/-aiin` vs `-edy/-ey`)!
  3. Part C — Scribe-4 Ring-Text & Zodiac `Lz` Label Length / Multi-Word Position Audit:
     Tests whether Scribe 4's own circular rings obey the `V:a` Line-Final/Segment-Final bias
     and whether Zodiac `Lz` Pre-Solstice labels adopt the Prose Line-Final suffix profile while
     Post-Solstice labels adopt the Prose Line-Medial suffix profile!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp351_va_ve_linefinal_law_vs_zodiac_solstice_reconciliation.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_exp351() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pre_folios = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    post_folios = {"f72v3", "f72v2", "f72v1", "f73r", "f73v"}

    # Collect suffix distributions for:
    # (1) Prose Line-Final vs Line-Medial (all tokens & restricted to V:a/V:e)
    prose_lf_s = Counter()
    prose_lm_s = Counter()
    prose_va_s = Counter()
    prose_ve_s = Counter()

    # For Part B: fixed suffix S -> Line-Final vs Line-Medial counts of V:a vs V:e
    suf_pos_v: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))

    # For Part A/C: Zodiac Lz Pre vs Post suffix distributions & V:a/V:e
    zod_pre_s = Counter()
    zod_post_s = Counter()
    zod_pre_va_s = Counter()
    zod_post_ve_s = Counter()
    zod_pre_lens, zod_post_lens = [], []

    # For Part C: Scribe-4 circular rings (C loci on Zodiac folios)
    ring_lf_v = Counter()
    ring_lm_v = Counter()

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue

        if "P" in loc:
            n_w = len(ws)
            for i, w in enumerate(ws):
                p, g, v, rf, s = _extract_5slots(w, sub_map)
                is_lf = (i == n_w - 1)
                is_lm = (0 < i < n_w - 1)
                if is_lf:
                    prose_lf_s[s] += 1
                elif is_lm:
                    prose_lm_s[s] += 1
                if v == "V:a":
                    prose_va_s[s] += 1
                elif v == "V:e":
                    prose_ve_s[s] += 1
                if v in ("V:a", "V:e") and (is_lf or is_lm):
                    pos_key = "LF" if is_lf else "LM"
                    suf_pos_v[s][pos_key][v] += 1

        if ln.folio in ZODIAC_CALENDAR:
            is_pre = ln.folio in pre_folios
            if "L" in loc:
                for w in ws:
                    p, g, v, rf, s = _extract_5slots(w, sub_map)
                    if is_pre:
                        zod_pre_s[s] += 1
                        zod_pre_lens.append(len(w))
                        if v == "V:a":
                            zod_pre_va_s[s] += 1
                    else:
                        zod_post_s[s] += 1
                        zod_post_lens.append(len(w))
                        if v == "V:e":
                            zod_post_ve_s[s] += 1
            elif "C" in loc and len(ws) >= 3:
                for i, w in enumerate(ws):
                    _, _, v, _, _ = _extract_5slots(w, sub_map)
                    if v in ("V:a", "V:e"):
                        if i == len(ws) - 1:
                            ring_lf_v[v] += 1
                        elif i > 0:
                            ring_lm_v[v] += 1

    # ── Part A: Compare Suffix Shifts (Prose LF-LM vs Zodiac Pre-Post vs Prose Va-Ve) ──
    all_sufs = sorted(set(prose_lf_s) | set(prose_lm_s) | set(zod_pre_s) | set(zod_post_s))

    def _dist(c: Counter) -> np.ndarray:
        tot = max(sum(c.values()), 1)
        return np.array([c[k] / tot for k in all_sufs], dtype=float)

    d_prose_lf = _dist(prose_lf_s)
    d_prose_lm = _dist(prose_lm_s)
    d_prose_va = _dist(prose_va_s)
    d_prose_ve = _dist(prose_ve_s)
    d_zod_pre = _dist(zod_pre_s)
    d_zod_post = _dist(zod_post_s)

    shift_prose_lf_lm = d_prose_lf - d_prose_lm
    shift_prose_va_ve = d_prose_va - d_prose_ve
    shift_zod_pre_post = d_zod_pre - d_zod_post

    r_zod_vs_lflm, p_zod_vs_lflm = spearmanr(shift_zod_pre_post, shift_prose_lf_lm)
    r_zod_vs_vave, p_zod_vs_vave = spearmanr(shift_zod_pre_post, shift_prose_va_ve)
    r_lflm_vs_vave, p_lflm_vs_vave = spearmanr(shift_prose_lf_lm, shift_prose_va_ve)

    cos_zod_vs_lflm = _cos(shift_zod_pre_post, shift_prose_lf_lm)
    cos_zod_vs_vave = _cos(shift_zod_pre_post, shift_prose_va_ve)
    cos_lflm_vs_vave = _cos(shift_prose_lf_lm, shift_prose_va_ve)

    # Top suffix table
    suf_rows = []
    for i, s in enumerate(all_sufs):
        suf_rows.append({
            "suffix": s,
            "prose_LF_pct": round(100.0 * float(d_prose_lf[i]), 2),
            "prose_LM_pct": round(100.0 * float(d_prose_lm[i]), 2),
            "prose_LF_minus_LM_pp": round(100.0 * float(shift_prose_lf_lm[i]), 2),
            "zod_Pre_pct": round(100.0 * float(d_zod_pre[i]), 2),
            "zod_Post_pct": round(100.0 * float(d_zod_post[i]), 2),
            "zod_Pre_minus_Post_pp": round(100.0 * float(shift_zod_pre_post[i]), 2),
            "prose_Va_pct": round(100.0 * float(d_prose_va[i]), 2),
            "prose_Ve_pct": round(100.0 * float(d_prose_ve[i]), 2),
        })
    suf_rows.sort(key=lambda x: abs(x["zod_Pre_minus_Post_pp"]), reverse=True)

    # ── Part B: Holding Suffix S Strictly Fixed in Prose (LF vs LM for V:a vs V:e) ──
    fixed_s_rows = []
    tot_lf_a = tot_lf_e = tot_lm_a = tot_lm_e = 0
    for s in all_sufs:
        lfa = suf_pos_v[s]["LF"]["V:a"]
        lfe = suf_pos_v[s]["LF"]["V:e"]
        lma = suf_pos_v[s]["LM"]["V:a"]
        lme = suf_pos_v[s]["LM"]["V:e"]
        if (lfa + lma) >= 5 and (lfe + lme) >= 5:
            or_v, p_v = fisher_exact([[lfa, lfe], [lma, lme]])
            rate_lf = lfa / max(lfa + lfe, 1)
            rate_lm = lma / max(lma + lme, 1)
            fixed_s_rows.append({
                "suffix": s,
                "LF_Va": lfa,
                "LF_Ve": lfe,
                "LM_Va": lma,
                "LM_Ve": lme,
                "LF_Va_pct": round(100.0 * rate_lf, 2),
                "LM_Va_pct": round(100.0 * rate_lm, 2),
                "diff_LF_minus_LM_pp": round(100.0 * (rate_lf - rate_lm), 2),
                "odds_ratio": round(float(or_v), 3) if np.isfinite(or_v) else 999.0,
                "fisher_p": float(p_v),
            })
            tot_lf_a += lfa
            tot_lf_e += lfe
            tot_lm_a += lma
            tot_lm_e += lme
    fixed_s_rows.sort(key=lambda x: x["LF_Va"] + x["LM_Va"] + x["LF_Ve"] + x["LM_Ve"], reverse=True)
    n_s_pos = sum(1 for r in fixed_s_rows if r["diff_LF_minus_LM_pp"] > 0)
    or_fixed_pool, p_fixed_pool = fisher_exact([[tot_lf_a, tot_lf_e], [tot_lm_a, tot_lm_e]])

    # Compare suffix-profile cosine: Zodiac Pre vs Prose LF vs Prose LM
    cos_pre_to_lf = _cos(d_zod_pre, d_prose_lf)
    cos_pre_to_lm = _cos(d_zod_pre, d_prose_lm)
    cos_post_to_lf = _cos(d_zod_post, d_prose_lf)
    cos_post_to_lm = _cos(d_zod_post, d_prose_lm)

    # Scribe-4 Ring LF vs LM
    or_ring, p_ring = fisher_exact([
        [ring_lf_v["V:a"], ring_lf_v["V:e"]],
        [ring_lm_v["V:a"], ring_lm_v["V:e"]],
    ])

    result = {
        "experiment": "Exp351",
        "n_suffix_classes": len(all_sufs),
        "partA_suffix_shift_reconciliation": {
            "zodiac_PrePost_vs_prose_VaVe_cos": round(cos_zod_vs_vave, 4),
            "zodiac_PrePost_vs_prose_VaVe_spearman_r": round(float(r_zod_vs_vave), 4),
            "zodiac_PrePost_vs_prose_VaVe_p": float(p_zod_vs_vave),
            "zodiac_PrePost_vs_prose_LFLM_cos": round(cos_zod_vs_lflm, 4),
            "zodiac_PrePost_vs_prose_LFLM_spearman_r": round(float(r_zod_vs_lflm), 4),
            "zodiac_PrePost_vs_prose_LFLM_p": float(p_zod_vs_lflm),
            "prose_LFLM_vs_prose_VaVe_cos": round(cos_lflm_vs_vave, 4),
            "prose_LFLM_vs_prose_VaVe_spearman_r": round(float(r_lflm_vs_vave), 4),
            "prose_LFLM_vs_prose_VaVe_p": float(p_lflm_vs_vave),
            "top_10_suffix_shifts": suf_rows[:10],
        },
        "partB_fixed_suffix_linefinal_va_test": {
            "n_suffixes_supporting_both_Va_Ve": len(fixed_s_rows),
            "n_suffixes_LF_higher_Va": n_s_pos,
            "pooled_OR_within_shared_suffixes": round(float(or_fixed_pool), 3),
            "pooled_fisher_p": float(p_fixed_pool),
            "per_suffix_breakdown": fixed_s_rows,
        },
        "partC_zodiac_profile_alignment_and_scribe4_rings": {
            "zod_Pre_to_prose_LF_cos": round(cos_pre_to_lf, 4),
            "zod_Pre_to_prose_LM_cos": round(cos_pre_to_lm, 4),
            "zod_Post_to_prose_LF_cos": round(cos_post_to_lf, 4),
            "zod_Post_to_prose_LM_cos": round(cos_post_to_lm, 4),
            "zod_Pre_mean_word_len": round(float(np.mean(zod_pre_lens)), 3),
            "zod_Post_mean_word_len": round(float(np.mean(zod_post_lens)), 3),
            "scribe4_ring_LF_Va_Ve": dict(ring_lf_v),
            "scribe4_ring_LM_Va_Ve": dict(ring_lm_v),
            "scribe4_ring_LF_OR": round(float(or_ring), 3) if np.isfinite(or_ring) else 0.0,
            "scribe4_ring_LF_p": round(float(p_ring), 5),
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp351 saved to {OUT_JSON}")
    print(f"  Part A Suffix-Shift Alignment: Zod(Pre-Post) vs Prose(Va-Ve) cos={cos_zod_vs_vave:+.4f} (r={r_zod_vs_vave:+.4f}, p={p_zod_vs_vave:.3e})")
    print(f"  Part A Suffix-Shift Alignment: Zod(Pre-Post) vs Prose(LF-LM) cos={cos_zod_vs_lflm:+.4f} (r={r_zod_vs_lflm:+.4f}, p={p_zod_vs_lflm:.3e})")
    print(f"  Part A Suffix-Shift Alignment: Prose(LF-LM) vs Prose(Va-Ve) cos={cos_lflm_vs_vave:+.4f} (r={r_lflm_vs_vave:+.4f}, p={p_lflm_vs_vave:.3e})")
    print(f"  Part B Fixed-Suffix LF V:a: {n_s_pos}/{len(fixed_s_rows)} suffixes higher at LF, pooled OR={or_fixed_pool:.3f} (p={p_fixed_pool:.3e})")
    print(f"  Part C Zod Pre->LF cos={cos_pre_to_lf:.4f} vs LM={cos_pre_to_lm:.4f}; Zod Post->LF cos={cos_post_to_lf:.4f} vs LM={cos_post_to_lm:.4f}")
    return result


if __name__ == "__main__":
    run_exp351()
