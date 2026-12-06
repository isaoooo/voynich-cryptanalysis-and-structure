#!/usr/bin/env python3
"""
Exp762 (Solid 2): Spatial Resolution of Zodiac @Lz Summer V:a Flip —
Outer vs Inner Concentric Nymph Rings & Within-Month Decan Gradient
====================================================================
Exp758 proved that Zodiac @Lz flips the exact same vowel-neutral bases to
V:a in Summer (+28.0pp vs same-page @Cc, OR=8.79, p=4.2e-8), while Winter
@Lz == @Cc (OR=1.03, p=1.00 NULL).

Here we resolve WHERE inside each Zodiac wheel the Solar Declination signal lives:
  1. Concentric Ring Split (Outer Nymph Ring = first contiguous @Lz block vs
     Inner Nymph Rings = subsequent @Lz blocks): Does Solar Declination r hold
     in BOTH Outer and Inner nymph rings independently, and do they differ in
     amplitude?
  2. Within-Month 3-Decan Gradient (Early 1/3, Mid 1/3, Late 1/3 of each month's
     nymph sequence): In Rising-Declination months (Pisces/Aries/Taurus/Gemini),
     does V:a rise from Early->Late? In Falling-Declination months (Cancer..Scorpio),
     does V:a fall from Early->Late? (Tests month-level vs sub-month resolution!)
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections import axis_scores
from exp758_zodiac_lz_vs_cc_same_folio_stem_vowel_flip_audit import va_ve_base_and_tag


def run_exp762() -> dict:
    print("=== Exp762 (Solid 2): Zodiac @Lz Outer vs Inner Concentric Rings & Within-Month Decan Resolution ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_info = [
        ("f70v2", "Pisces", 0),
        ("f70v1", "Aries", 1),
        ("f71r", "Taurus", 2),
        ("f71v", "Gemini", 3),
        ("f72r1", "Cancer", 4),
        ("f72r2", "Leo", 5),
        ("f72r3", "Virgo", 6),
        ("f72v3", "Libra", 7),
        ("f72v2", "Scorpio", 8),
        ("f72v1", "Sagittarius", 9),
        ("f73r", "Capricorn", 10),
        ("f73v", "Aquarius", 11),
    ]
    z_set = {f for f, _, _ in zod_info}

    # Partition each folio's @Lz into contiguous blocks separated by non-@Lz loci (e.g. @Cc rings)
    fol_blocks = defaultdict(list)
    cur_fol = None
    cur_blk = []
    in_lz = False
    for r in lines:
        if r.folio not in z_set:
            if in_lz and cur_blk and cur_fol:
                fol_blocks[cur_fol].append(cur_blk)
                cur_blk = []
                in_lz = False
            continue
        if r.folio != cur_fol:
            if in_lz and cur_blk and cur_fol:
                fol_blocks[cur_fol].append(cur_blk)
            cur_fol = r.folio
            cur_blk = []
            in_lz = False
        if r.locus_type.endswith("Lz"):
            cur_blk.extend(t.word for t in r.tokens)
            in_lz = True
        else:
            if in_lz and cur_blk:
                fol_blocks[cur_fol].append(cur_blk)
                cur_blk = []
                in_lz = False
    if in_lz and cur_blk and cur_fol:
        fol_blocks[cur_fol].append(cur_blk)

    decl, outer_va, inner_va, all_va = [], [], [], []
    decan_rising = []   # Late - Early in rising months (Pisces, Aries, Taurus)
    decan_falling = []  # Late - Early in falling months (Cancer, Leo, Virgo, Libra, Scorpio)
    month_rows = []

    for fol, sign, idx in zod_info:
        ecl = ((idx - 1) % 12) * 30.0 + 15.0
        d_val = float(23.44 * np.sin(np.deg2rad(ecl)))
        decl.append(d_val)
        blks = fol_blocks[fol]
        outer_ws = blks[0] if blks else []
        inner_ws = [w for b in blks[1:] for w in b] if len(blks) > 1 else []
        all_ws = [w for b in blks for w in b]

        o_va = axis_scores(outer_ws)[0] if outer_ws else np.nan
        i_va = axis_scores(inner_ws)[0] if inner_ws else np.nan
        a_va = axis_scores(all_ws)[0] if all_ws else np.nan
        outer_va.append(o_va)
        inner_va.append(i_va)
        all_va.append(a_va)

        # Within-month 3-decan split on ordered @Lz A/E tokens
        ae_seq = [va_ve_base_and_tag(w)[1] for w in all_ws]
        ae_seq = [t for t in ae_seq if t in ("A", "E")]
        n_ae = len(ae_seq)
        t1 = max(n_ae // 3, 1)
        t2 = max(2 * n_ae // 3, t1 + 1)
        d1_va = 100.0 * sum(1 for t in ae_seq[:t1] if t == "A") / max(len(ae_seq[:t1]), 1)
        d2_va = 100.0 * sum(1 for t in ae_seq[t1:t2] if t == "A") / max(len(ae_seq[t1:t2]), 1)
        d3_va = 100.0 * sum(1 for t in ae_seq[t2:] if t == "A") / max(len(ae_seq[t2:]), 1)

        if idx in (0, 1, 2):  # Rising toward Gemini
            decan_rising.append(d3_va - d1_va)
        elif idx in (4, 5, 6, 7, 8):  # Falling toward Sagittarius
            decan_falling.append(d3_va - d1_va)

        month_rows.append({
            "folio": fol, "sign": sign, "decl": round(d_val, 2),
            "n_blocks": len(blks), "outer_va": o_va, "inner_va": i_va,
            "d1_va": round(d1_va, 1), "d2_va": round(d2_va, 1), "d3_va": round(d3_va, 1),
        })

    decl_arr = np.array(decl)
    o_arr = np.array(outer_va)
    i_arr = np.array(inner_va)
    m_o = ~np.isnan(o_arr)
    m_i = ~np.isnan(i_arr)
    r_outer, p_outer = spearmanr(o_arr[m_o], decl_arr[m_o])
    r_inner, p_inner = spearmanr(i_arr[m_i], decl_arr[m_i])
    m_both = m_o & m_i
    r_oi, p_oi = spearmanr(o_arr[m_both], i_arr[m_both])
    diff_oi = o_arr[m_both] - i_arr[m_both]
    p_oi_diff = float(wilcoxon(diff_oi).pvalue) if len(diff_oi) >= 5 else 1.0

    # Decan directional test: does (d3 - d1) correlate with d(Decl)/dm = cos(ecl)?
    slope_decl = np.array([float(np.cos(np.deg2rad(((idx - 1) % 12) * 30.0 + 15.0))) for _, _, idx in zod_info])
    decan_diffs = np.array([row["d3_va"] - row["d1_va"] for row in month_rows])
    r_decan, p_decan = spearmanr(decan_diffs, slope_decl)

    print(f"  Outer Nymph Ring vs Solar Decl (n={int(m_o.sum())}): r={r_outer:+.4f} (p={p_outer:.4f})")
    print(f"  Inner Nymph Ring vs Solar Decl (n={int(m_i.sum())}): r={r_inner:+.4f} (p={p_inner:.4f})")
    print(f"  Outer vs Inner Sync (n={int(m_both.sum())}): r={r_oi:+.4f} (p={p_oi:.4f}) | mean(Outer-Inner)={np.mean(diff_oi):+.1f}pp (Wilc p={p_oi_diff:.3f})")
    print(f"  Within-Month Decan Slope (d3-d1 vs cos(ecl)): r={r_decan:+.4f} (p={p_decan:.4f}) | Rising mean={np.mean(decan_rising):+.1f}pp | Falling mean={np.mean(decan_falling):+.1f}pp")

    res = {
        "experiment": "Exp762_Zodiac_Summer_Va_Flip_Outer_vs_Inner_Ring_and_Decan_Angle",
        "outer_ring": {"n_months": int(m_o.sum()), "r": round(float(r_outer), 4), "p": float(p_outer)},
        "inner_ring": {"n_months": int(m_i.sum()), "r": round(float(r_inner), 4), "p": float(p_inner)},
        "outer_vs_inner_sync": {
            "n_months": int(m_both.sum()),
            "r": round(float(r_oi), 4),
            "p": float(p_oi),
            "mean_outer_minus_inner_pp": round(float(np.mean(diff_oi)), 2),
            "wilcoxon_p": p_oi_diff,
        },
        "within_month_decan_gradient": {
            "spearman_r_vs_decl_slope": round(float(r_decan), 4),
            "p": float(p_decan),
            "rising_months_d3_minus_d1_pp": round(float(np.mean(decan_rising)), 2),
            "falling_months_d3_minus_d1_pp": round(float(np.mean(decan_falling)), 2),
        },
        "months": month_rows,
        "summary": {
            "outer_r": round(float(r_outer), 4),
            "outer_p": float(p_outer),
            "inner_r": round(float(r_inner), 4),
            "inner_p": float(p_inner),
            "outer_inner_sync_r": round(float(r_oi), 4),
            "outer_inner_sync_p": float(p_oi),
            "decan_r": round(float(r_decan), 4),
            "decan_p": float(p_decan),
        },
    }
    out = ROOT / "results/exp762_zodiac_summer_va_flip_outer_vs_inner_ring_and_decan_angle.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp762()
