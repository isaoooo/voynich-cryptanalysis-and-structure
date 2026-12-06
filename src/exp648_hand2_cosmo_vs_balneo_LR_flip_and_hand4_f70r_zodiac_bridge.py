#!/usr/bin/env python3
"""
Exp648 (堅実2・W3): Same-Scribe Morphological Flips in Cosmology:
  [Part A] 100% Hand-2 Control: Quire-13 Balneo Prose (65% -l) vs Quire-14 Cosmo Panels f85r2/f86v3/f86v4 (65-78% -r)
  [Part B] 100% Hand-4 Control: Early Cosmo (f67-f69) -> Late Cosmo f70r1/f70r2 (64-74% -l) -> Zodiac (f70v2-f73v)
====================================================================================================================
Exp646 uncovered two startling single-scribe reversals inside Cosmology (section == C):
  (A) Scribe 2 (Hand 2) writes Quire-13 Balneo prose at ~65% -l (-al/-ol), yet on the 3 Quire-14 Cosmo panels
      (f85r2, f86v3, f86v4) the EXACT SAME Scribe 2 flips diametrically to 65-78% -r (-ar/-or, #1 Ls Stars)!
  (B) Scribe 4 (Hand 4) writes f70r1/f70r2 at 64-74% -l (#1 Ln/Lt) right before the Zodiac sequence f70v2..f73v!

Here we dissect BOTH transitions under 100% single-scribe control AND exact same-stem tracking:
  - Do the EXACT SAME liquid stems switch from X+l in Hand-2 Balneo to X+r in Hand-2 Quire-14 Cosmo?
  - Does Hand-2 Quire-14 Cosmo's -r surge hold strictly inside @P prose (not just diagram rings/labels)?
  - How do f70r1/f70r2 compare to Early Hand-4 Cosmo (f67-f69) and Zodiac Pre/Post-Solstice Rings & Labels,
    and do shared stems on f70r1/f70r2 link directly into Zodiac f70v2?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

LIQ4 = ["al", "ol", "ar", "or"]


def get_liq(w: str) -> str | None:
    if len(w) < 2:
        return None
    for s in LIQ4:
        if w.endswith(s):
            return s
    return None


def get_stem(w: str) -> str:
    return w[:-2] if len(w) >= 3 else ""


def summarize_liq(words: list[str]) -> dict:
    c = Counter()
    for w in words:
        s = get_liq(w)
        if s:
            c[s] += 1
    n_liq = sum(c.values())
    l_cnt = c["al"] + c["ol"]
    r_cnt = c["ar"] + c["or"]
    va_cnt = c["al"] + c["ar"]
    vo_cnt = c["ol"] + c["or"]
    return {
        "n_tokens": len(words),
        "n_liquid": n_liq,
        "liquid_pct": round(100.0 * n_liq / len(words), 2) if words else 0.0,
        "counts": {s: int(c[s]) for s in LIQ4},
        "L_cnt": int(l_cnt),
        "R_cnt": int(r_cnt),
        "Va_cnt": int(va_cnt),
        "Vo_cnt": int(vo_cnt),
        "L_pct": round(100.0 * l_cnt / n_liq, 2) if n_liq else 0.0,
        "R_pct": round(100.0 * r_cnt / n_liq, 2) if n_liq else 0.0,
        "Va_pct": round(100.0 * va_cnt / n_liq, 2) if n_liq else 0.0,
    }


def run_exp648() -> dict:
    print("=" * 72)
    print("EXP 648: SINGLE-SCRIBE COSMO REVERSALS (HAND-2 BALNEO<->Q14 & HAND-4 f70r)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect tokens by exact folio & locus_class
    h2_balneo_prose = []
    h2_balneo_labels = []
    h2_q14_all = []
    h2_q14_prose = []
    h2_q14_nonprose = []
    h2_herbal_b = []

    h4_early_cosmo_all = []      # f67-f69
    h4_late_cosmo_f70r = []      # f70r1, f70r2
    h4_zodiac_pre_rings = []     # f70v2..f72r3
    h4_zodiac_post_rings = []    # f72v3..f73v
    h4_zodiac_pre_lz = []
    h4_zodiac_post_lz = []

    q14_fols = {"f85r2", "f86v3", "f86v4"}
    f70r_fols = {"f70r1", "f70r2"}
    zod_pre = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    zod_post = {"f72v3", "f72v2", "f72v1", "f73r", "f73v"}

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        hand = fm.get("H", "")
        sec = fm.get("I", "")
        ws = [t.word for t in ln.tokens]
        lt = ln.locus_type.lstrip("@+*&~=")

        if hand == "2":
            if sec == "B":
                if ln.locus_class == "P":
                    h2_balneo_prose.extend(ws)
                elif lt.startswith("L"):
                    h2_balneo_labels.extend(ws)
            elif fol in q14_fols:
                h2_q14_all.extend(ws)
                if ln.locus_class == "P":
                    h2_q14_prose.extend(ws)
                else:
                    h2_q14_nonprose.extend(ws)
            elif sec == "H":
                if ln.locus_class == "P":
                    h2_herbal_b.extend(ws)

        if hand == "4":
            if fol in f70r_fols:
                h4_late_cosmo_f70r.extend(ws)
            elif sec in ("C", "A") and fol.startswith(("f67", "f68", "f69")):
                h4_early_cosmo_all.extend(ws)
            elif fol in zod_pre:
                if lt.startswith("Lz"):
                    h4_zodiac_pre_lz.extend(ws)
                elif lt in ("Rc", "Ro", "Cc", "Ri", "Rm"):
                    h4_zodiac_pre_rings.extend(ws)
            elif fol in zod_post:
                if lt.startswith("Lz"):
                    h4_zodiac_post_lz.extend(ws)
                elif lt in ("Rc", "Ro", "Cc", "Ri", "Rm"):
                    h4_zodiac_post_rings.extend(ws)

    # =========================================================================
    # PART A: 100% HAND-2 BALNEO vs QUIRE-14 COSMO (f85r2, f86v3, f86v4)
    # =========================================================================
    s_bal_p = summarize_liq(h2_balneo_prose)
    s_bal_l = summarize_liq(h2_balneo_labels)
    s_q14_all = summarize_liq(h2_q14_all)
    s_q14_p = summarize_liq(h2_q14_prose)
    s_q14_np = summarize_liq(h2_q14_nonprose)
    s_h2_hb = summarize_liq(h2_herbal_b)

    # Fisher: Hand-2 Q14 All vs Balneo Prose on R vs L and V:a vs V:o
    or_q14_vs_bal_R, p_q14_vs_bal_R = fisher_exact([
        [s_q14_all["R_cnt"], s_q14_all["L_cnt"]],
        [s_bal_p["R_cnt"], s_bal_p["L_cnt"]],
    ])
    or_q14_vs_bal_Va, p_q14_vs_bal_Va = fisher_exact([
        [s_q14_all["Va_cnt"], s_q14_all["Vo_cnt"]],
        [s_bal_p["Va_cnt"], s_bal_p["Vo_cnt"]],
    ])
    # Strictly Prose-Only control: Hand-2 Q14 @P vs Balneo @P
    or_q14p_vs_balp_R, p_q14p_vs_balp_R = fisher_exact([
        [s_q14_p["R_cnt"], s_q14_p["L_cnt"]],
        [s_bal_p["R_cnt"], s_bal_p["L_cnt"]],
    ])
    # Q14 @P vs Q14 Non-Prose control
    or_q14_p_vs_np_R, p_q14_p_vs_np_R = fisher_exact([
        [s_q14_p["R_cnt"], s_q14_p["L_cnt"]],
        [s_q14_np["R_cnt"], s_q14_np["L_cnt"]],
    ])
    # Hand-2 Q14 vs Hand-2 Herbal-B Prose (same scribe, 3rd section!)
    or_q14_vs_hb_R, p_q14_vs_hb_R = fisher_exact([
        [s_q14_all["R_cnt"], s_q14_all["L_cnt"]],
        [s_h2_hb["R_cnt"], s_h2_hb["L_cnt"]],
    ])

    # Exact Same-Stem Tracking inside Hand-2: Balneo Prose vs Q14 Cosmo
    bal_stems = defaultdict(lambda: Counter())
    q14_stems = defaultdict(lambda: Counter())
    for w in h2_balneo_prose:
        s = get_liq(w)
        if s:
            st = get_stem(w)
            if len(st) >= 2:
                bal_stems[st]["L" if s in ("al", "ol") else "R"] += 1
    for w in h2_q14_all:
        s = get_liq(w)
        if s:
            st = get_stem(w)
            if len(st) >= 2:
                q14_stems[st]["L" if s in ("al", "ol") else "R"] += 1

    shared_h2 = sorted(st for st in bal_stems if st in q14_stems and sum(bal_stems[st].values()) >= 3 and sum(q14_stems[st].values()) >= 2)
    bal_r_rates, q14_r_rates = [], []
    pooled_sh_q14_R, pooled_sh_q14_L = 0, 0
    pooled_sh_bal_R, pooled_sh_bal_L = 0, 0
    shared_h2_details = []
    for st in shared_h2:
        br, bl = bal_stems[st]["R"], bal_stems[st]["L"]
        qr, ql = q14_stems[st]["R"], q14_stems[st]["L"]
        b_rate = br / (br + bl)
        q_rate = qr / (qr + ql)
        bal_r_rates.append(b_rate)
        q14_r_rates.append(q_rate)
        pooled_sh_q14_R += qr
        pooled_sh_q14_L += ql
        pooled_sh_bal_R += br
        pooled_sh_bal_L += bl
        shared_h2_details.append({
            "stem": st,
            "balneo_R": int(br), "balneo_L": int(bl), "balneo_R_pct": round(100.0 * b_rate, 1),
            "q14_R": int(qr), "q14_L": int(ql), "q14_R_pct": round(100.0 * q_rate, 1),
            "delta_R_pp": round(100.0 * (q_rate - b_rate), 1),
        })

    if len(shared_h2) >= 5:
        _, p_h2_stem_wilc = wilcoxon(q14_r_rates, bal_r_rates)
    else:
        p_h2_stem_wilc = 1.0
    or_sh_h2, p_sh_h2 = fisher_exact([[pooled_sh_q14_R, pooled_sh_q14_L], [pooled_sh_bal_R, pooled_sh_bal_L]])
    n_h2_pos = sum(1 for q, b in zip(q14_r_rates, bal_r_rates) if q > b)

    # =========================================================================
    # PART B: 100% HAND-4 EARLY COSMO -> f70r1/f70r2 -> ZODIAC PRE/POST
    # =========================================================================
    s_h4_early = summarize_liq(h4_early_cosmo_all)
    s_h4_f70r = summarize_liq(h4_late_cosmo_f70r)
    s_z_pre_r = summarize_liq(h4_zodiac_pre_rings)
    s_z_post_r = summarize_liq(h4_zodiac_post_rings)
    s_z_pre_lz = summarize_liq(h4_zodiac_pre_lz)
    s_z_post_lz = summarize_liq(h4_zodiac_post_lz)

    # Fisher: f70r1/r2 vs Early Cosmo (f67-f69) on -l vs -r
    or_f70r_vs_early_L, p_f70r_vs_early_L = fisher_exact([
        [s_h4_f70r["L_cnt"], s_h4_f70r["R_cnt"]],
        [s_h4_early["L_cnt"], s_h4_early["R_cnt"]],
    ])
    # Fisher: f70r1/r2 vs Zodiac Pre-Solstice Rings (right next door!)
    or_f70r_vs_zprer_L, p_f70r_vs_zprer_L = fisher_exact([
        [s_h4_f70r["L_cnt"], s_h4_f70r["R_cnt"]],
        [s_z_pre_r["L_cnt"], s_z_pre_r["R_cnt"]],
    ])
    # Fisher: f70r1/r2 vs Zodiac Post-Solstice Rings
    or_f70r_vs_zpostr_L, p_f70r_vs_zpostr_L = fisher_exact([
        [s_h4_f70r["L_cnt"], s_h4_f70r["R_cnt"]],
        [s_z_post_r["L_cnt"], s_z_post_r["R_cnt"]],
    ])
    # Shared stems between f70r1/f70r2 and Early Cosmo vs Zodiac Rings
    f70r_stems = Counter(get_stem(w) for w in h4_late_cosmo_f70r if get_liq(w) and len(get_stem(w)) >= 2)
    early_stems = Counter(get_stem(w) for w in h4_early_cosmo_all if get_liq(w) and len(get_stem(w)) >= 2)
    zod_stems = Counter(get_stem(w) for w in (h4_zodiac_pre_rings + h4_zodiac_post_rings + h4_zodiac_pre_lz + h4_zodiac_post_lz) if get_liq(w) and len(get_stem(w)) >= 2)
    f70r_set = set(f70r_stems.keys())
    ov_early = len(f70r_set & set(early_stems.keys()))
    ov_zod = len(f70r_set & set(zod_stems.keys()))

    # Same-stem L-rate in f70r1/f70r2 vs Early Cosmo
    f70r_lr = defaultdict(Counter)
    early_lr = defaultdict(Counter)
    for w in h4_late_cosmo_f70r:
        s = get_liq(w)
        if s and len(get_stem(w)) >= 2:
            f70r_lr[get_stem(w)]["L" if s in ("al", "ol") else "R"] += 1
    for w in h4_early_cosmo_all:
        s = get_liq(w)
        if s and len(get_stem(w)) >= 2:
            early_lr[get_stem(w)]["L" if s in ("al", "ol") else "R"] += 1
    sh_h4 = sorted(st for st in f70r_lr if st in early_lr)
    sh_f70_L = sum(f70r_lr[st]["L"] for st in sh_h4)
    sh_f70_R = sum(f70r_lr[st]["R"] for st in sh_h4)
    sh_ea_L = sum(early_lr[st]["L"] for st in sh_h4)
    sh_ea_R = sum(early_lr[st]["R"] for st in sh_h4)
    or_sh_h4, p_sh_h4 = fisher_exact([[sh_f70_L, sh_f70_R], [sh_ea_L, sh_ea_R]]) if (sh_f70_L + sh_f70_R > 0 and sh_ea_L + sh_ea_R > 0) else (1.0, 1.0)

    print(f"\n[PART A — 100% Hand-2 Control]")
    print(f"  Balneo Prose (n_liq={s_bal_p['n_liquid']}): -l={s_bal_p['L_pct']}%, -r={s_bal_p['R_pct']}%, Va={s_bal_p['Va_pct']}%")
    print(f"  Herbal-B Prose (n_liq={s_h2_hb['n_liquid']}): -l={s_h2_hb['L_pct']}%, -r={s_h2_hb['R_pct']}%, Va={s_h2_hb['Va_pct']}%")
    print(f"  Q14 Cosmo All (n_liq={s_q14_all['n_liquid']}): -l={s_q14_all['L_pct']}%, -r={s_q14_all['R_pct']}%, Va={s_q14_all['Va_pct']}%")
    print(f"    -> Q14 @P Prose (n_liq={s_q14_p['n_liquid']}): -r={s_q14_p['R_pct']}% | Non-Prose (n_liq={s_q14_np['n_liquid']}): -r={s_q14_np['R_pct']}%")
    print(f"  Q14 All vs Balneo Prose -r flip: OR={or_q14_vs_bal_R:.3f}, p={p_q14_vs_bal_R:.3e} | Prose-only OR={or_q14p_vs_balp_R:.3f}, p={p_q14p_vs_balp_R:.3e}")
    print(f"  Q14 vs Hand-2 Herbal-B -r flip: OR={or_q14_vs_hb_R:.3f}, p={p_q14_vs_hb_R:.3e}")
    print(f"  Same-Stem Tracking ({len(shared_h2)} shared stems): {n_h2_pos}/{len(shared_h2)} flip to higher -r in Q14, "
          f"mean {100*np.mean(bal_r_rates):.1f}% -> {100*np.mean(q14_r_rates):.1f}% (Wilcoxon p={p_h2_stem_wilc:.4g}, pooled OR={or_sh_h2:.3f}, p={p_sh_h2:.3e})")

    print(f"\n[PART B — 100% Hand-4 Control: Early Cosmo -> f70r1/r2 -> Zodiac]")
    print(f"  Early Cosmo f67-f69 (n_liq={s_h4_early['n_liquid']}): -l={s_h4_early['L_pct']}%, Va={s_h4_early['Va_pct']}%")
    print(f"  Late Cosmo f70r1/r2 (n_liq={s_h4_f70r['n_liquid']}): -l={s_h4_f70r['L_pct']}%, Va={s_h4_f70r['Va_pct']}%")
    print(f"  Zodiac Pre Rings (n_liq={s_z_pre_r['n_liquid']}): -l={s_z_pre_r['L_pct']}%, Va={s_z_pre_r['Va_pct']}%")
    print(f"  Zodiac Post Rings (n_liq={s_z_post_r['n_liquid']}): -l={s_z_post_r['L_pct']}%, Va={s_z_post_r['Va_pct']}%")
    print(f"  f70r1/r2 vs Early Cosmo -l surge: OR={or_f70r_vs_early_L:.3f}, p={p_f70r_vs_early_L:.3e}")
    print(f"  f70r1/r2 vs Zodiac Pre Rings: OR={or_f70r_vs_zprer_L:.3f}, p={p_f70r_vs_zprer_L:.4f} (vs Post Rings OR={or_f70r_vs_zpostr_L:.3f}, p={p_f70r_vs_zpostr_L:.3e})")
    print(f"  Shared stems f70r1/r2 ({len(f70r_set)}): {ov_early} in Early Cosmo, {ov_zod} in Zodiac | Same-stem L flip vs Early OR={or_sh_h4:.3f}, p={p_sh_h4:.3e}")

    out = {
        "experiment": "Exp648: Single-Scribe Cosmo Reversals (Hand-2 Balneo<->Q14 & Hand-4 f70r1/r2->Zodiac)",
        "part_A_hand2_single_scribe": {
            "Balneo_Prose": s_bal_p,
            "Balneo_Labels": s_bal_l,
            "HerbalB_Prose": s_h2_hb,
            "Q14_Cosmo_All": s_q14_all,
            "Q14_Cosmo_ProseOnly": s_q14_p,
            "Q14_Cosmo_NonProse": s_q14_np,
            "tests": {
                "Q14_All_vs_Balneo_Prose_R_over_L": {"or": round(float(or_q14_vs_bal_R), 3), "p": float(f"{p_q14_vs_bal_R:.4g}")},
                "Q14_All_vs_Balneo_Prose_Va_over_Vo": {"or": round(float(or_q14_vs_bal_Va), 3), "p": float(f"{p_q14_vs_bal_Va:.4g}")},
                "Q14_Prose_vs_Balneo_Prose_R_over_L": {"or": round(float(or_q14p_vs_balp_R), 3), "p": float(f"{p_q14p_vs_balp_R:.4g}")},
                "Q14_Prose_vs_NonProse_R_over_L": {"or": round(float(or_q14_p_vs_np_R), 3), "p": float(f"{p_q14_p_vs_np_R:.4g}")},
                "Q14_All_vs_HerbalB_Prose_R_over_L": {"or": round(float(or_q14_vs_hb_R), 3), "p": float(f"{p_q14_vs_hb_R:.4g}")},
            },
            "same_stem_tracking": {
                "n_shared_stems": len(shared_h2),
                "n_stems_higher_R_in_Q14": n_h2_pos,
                "mean_balneo_R_pct": round(100.0 * float(np.mean(bal_r_rates)), 2) if bal_r_rates else 0.0,
                "mean_q14_R_pct": round(100.0 * float(np.mean(q14_r_rates)), 2) if q14_r_rates else 0.0,
                "wilcoxon_p": float(f"{p_h2_stem_wilc:.4g}"),
                "pooled_shared_R_over_L_or": round(float(or_sh_h2), 3),
                "pooled_shared_R_over_L_p": float(f"{p_sh_h2:.4g}"),
                "stems": sorted(shared_h2_details, key=lambda x: -x["delta_R_pp"])[:20],
            },
        },
        "part_B_hand4_single_scribe": {
            "Early_Cosmo_f67_f69": s_h4_early,
            "Late_Cosmo_f70r1_r2": s_h4_f70r,
            "Zodiac_Pre_Rings": s_z_pre_r,
            "Zodiac_Post_Rings": s_z_post_r,
            "Zodiac_Pre_Lz": s_z_pre_lz,
            "Zodiac_Post_Lz": s_z_post_lz,
            "tests": {
                "f70r_vs_Early_Cosmo_L_over_R": {"or": round(float(or_f70r_vs_early_L), 3), "p": float(f"{p_f70r_vs_early_L:.4g}")},
                "f70r_vs_Zodiac_Pre_Rings_L_over_R": {"or": round(float(or_f70r_vs_zprer_L), 3), "p": float(f"{p_f70r_vs_zprer_L:.4g}")},
                "f70r_vs_Zodiac_Post_Rings_L_over_R": {"or": round(float(or_f70r_vs_zpostr_L), 3), "p": float(f"{p_f70r_vs_zpostr_L:.4g}")},
                "same_stem_f70r_vs_Early_Cosmo_L": {
                    "n_shared_stems": len(sh_h4),
                    "f70r_L": int(sh_f70_L), "f70r_R": int(sh_f70_R),
                    "early_L": int(sh_ea_L), "early_R": int(sh_ea_R),
                    "or": round(float(or_sh_h4), 3),
                    "p": float(f"{p_sh_h4:.4g}"),
                },
            },
            "f70r_stem_overlap": {
                "n_f70r_liquid_stems": len(f70r_set),
                "overlap_with_early_cosmo": ov_early,
                "overlap_with_zodiac": ov_zod,
            },
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp648_hand2_cosmo_vs_balneo_LR_flip_and_hand4_f70r_zodiac_bridge.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp648()
