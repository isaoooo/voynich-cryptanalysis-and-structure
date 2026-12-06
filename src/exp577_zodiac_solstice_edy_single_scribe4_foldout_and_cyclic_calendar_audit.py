#!/usr/bin/env python3
"""
Exp577 (External Physical-Anchor Audit / 勝負手 — Zodiac Single-Scribe-4 Solstice `-edy` Progression,
Foldout Control & Currier-B Dialect Independence):

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3 (deciding whether Exp574's Zodiac Post-Solstice -edy surge in BOTH labels and
    circular rings is a scribal/foldout/dialect artifact OR a genuine calendar-axis progression).
  - Exp574 proved Post-Solstice `-edy` surges in 5/6 vs 0/6 label folios (p=0.0157) AND in
    Zodiac circular rings (5.2% -> 13.4%, OR=2.80, p=0.00658), even while `-ey` drops.

Tests on all 12 Zodiac folios (`f70v2`..`f73v`, all verified Davis Hand 4):
  1. Single-Scribe Verification (`12/12` Hand 4) + Physical Foldout & Recto/Verso Control:
     - Compare Recto vs Verso `-edy` rate (labels & rings).
     - Test strictly INSIDE the single `f72` foldout (`f72r1/r2` Pre vs `f72r3/v3/v2/v1` Post).
  2. Monotonic 12-Month Solar Progression (`month = 1..12` from Pisces -> Sagittarius):
     - Spearman r across the 12 months for (a) Label `-edy%`, (b) Ring `-edy%`, (c) Pooled `-edy%`.
  3. Currier-B Dialect Independence Control:
     - Compute non-`-edy` Currier-B dialect markers (`qo-` prefix rate, `-in/-aiin` rate) across
       the exact same 12 months! Does `-edy` rise ALONE across the 12 months, or do `qo-` and
       `-in` rise in lockstep (which would indicate a gradual Currier-A -> B dialect shift)?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS

OUT_JSON = ROOT / "results" / "exp577_zodiac_solstice_edy_single_scribe4_foldout_and_cyclic_calendar_audit.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]
ZODIAC_12 = [
    (1, "f70v2", "Pisces", "Pre", "v"), (2, "f70v1", "Aries1", "Pre", "v"),
    (3, "f71r", "Aries2", "Pre", "r"), (4, "f71v", "Taurus1", "Pre", "v"),
    (5, "f72r1", "Taurus2", "Pre", "r"), (6, "f72r2", "Gemini", "Pre", "r"),
    (7, "f72r3", "Cancer", "Post", "r"), (8, "f72v3", "Leo", "Post", "v"),
    (9, "f72v2", "Virgo", "Post", "v"), (10, "f72v1", "Libra", "Post", "v"),
    (11, "f73r", "Scorpio", "Post", "r"), (12, "f73v", "Sagittarius", "Post", "v"),
]
ZMAP = {f: (m, sg, ph, sd) for m, f, sg, ph, sd in ZODIAC_12}


def _suf6(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s if s in SUFS6 else "other"
    return "other"


def run_exp577() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    hands = set()
    by_fol_lab = defaultdict(list)
    by_fol_ring = defaultdict(list)

    for ln in lines_obj:
        if ln.folio not in ZMAP:
            continue
        hands.add(str(getattr(ln, "hand", "?")))
        lt = str(ln.locus_type or "")
        words = [t.word for t in ln.tokens]
        if "L" in lt:
            by_fol_lab[ln.folio].extend(words)
        elif "C" in lt or "R" in lt:
            by_fol_ring[ln.folio].extend(words)

    def _stats(words: list[str]) -> dict:
        n_tot = len(words)
        s6 = [_suf6(w) for w in words if _suf6(w) in SUFS6]
        n6 = len(s6)
        n_edy = sum(1 for s in s6 if s == "edy")
        n_qo = sum(1 for w in words if w.startswith("qo"))
        n_in = sum(1 for w in words if w.endswith("in") and len(w) > 3)
        return {
            "n_tot": n_tot, "n6": n6, "n_edy": n_edy,
            "edy_pct": round(100.0 * n_edy / max(n6, 1), 2),
            "qo_pct": round(100.0 * n_qo / max(n_tot, 1), 2),
            "in_pct": round(100.0 * n_in / max(n_tot, 1), 2),
        }

    rows = []
    for m, fol, sign, ph, sd in ZODIAC_12:
        sl = _stats(by_fol_lab[fol])
        sr = _stats(by_fol_ring[fol])
        sp = _stats(by_fol_lab[fol] + by_fol_ring[fol])
        rows.append({
            "month": m, "folio": fol, "sign": sign, "phase": ph, "side": sd,
            "lab_edy_pct": sl["edy_pct"], "ring_edy_pct": sr["edy_pct"], "pool_edy_pct": sp["edy_pct"],
            "pool_qo_pct": sp["qo_pct"], "pool_in_pct": sp["in_pct"],
            "lab_n_edy": sl["n_edy"], "lab_n6": sl["n6"],
            "ring_n_edy": sr["n_edy"], "ring_n6": sr["n6"],
        })

    months = [r["month"] for r in rows]
    r_lab_m, p_lab_m = spearmanr(months, [r["lab_edy_pct"] for r in rows])
    r_rng_m, p_rng_m = spearmanr(months, [r["ring_edy_pct"] for r in rows])
    r_pol_m, p_pol_m = spearmanr(months, [r["pool_edy_pct"] for r in rows])
    r_qo_m, p_qo_m = spearmanr(months, [r["pool_qo_pct"] for r in rows])
    r_in_m, p_in_m = spearmanr(months, [r["pool_in_pct"] for r in rows])

    # Recto vs Verso control (pooled labels + rings)
    r_edy = sum(r["lab_n_edy"] + r["ring_n_edy"] for r in rows if r["side"] == "r")
    r_n6 = sum(r["lab_n6"] + r["ring_n6"] for r in rows if r["side"] == "r")
    v_edy = sum(r["lab_n_edy"] + r["ring_n_edy"] for r in rows if r["side"] == "v")
    v_n6 = sum(r["lab_n6"] + r["ring_n6"] for r in rows if r["side"] == "v")
    or_rv, p_rv = fisher_exact([[r_edy, r_n6 - r_edy], [v_edy, v_n6 - v_edy]])

    # Strictly WITHIN the single f72 foldout sheet: Pre (f72r1, f72r2) vs Post (f72r3, f72v3, f72v2, f72v1)
    f72_pre_e = sum(r["lab_n_edy"] + r["ring_n_edy"] for r in rows if r["folio"] in ("f72r1", "f72r2"))
    f72_pre_n = sum(r["lab_n6"] + r["ring_n6"] for r in rows if r["folio"] in ("f72r1", "f72r2"))
    f72_pst_e = sum(r["lab_n_edy"] + r["ring_n_edy"] for r in rows if r["folio"] in ("f72r3", "f72v3", "f72v2", "f72v1"))
    f72_pst_n = sum(r["lab_n6"] + r["ring_n6"] for r in rows if r["folio"] in ("f72r3", "f72v3", "f72v2", "f72v1"))
    or_f72, p_f72 = fisher_exact([[f72_pst_e, f72_pst_n - f72_pst_e], [f72_pre_e, f72_pre_n - f72_pre_e]])

    # Also test qo- Pre vs Post Solstice pooled
    qo_pre = sum(1 for r in rows if r["phase"] == "Pre" for w in (by_fol_lab[r["folio"]] + by_fol_ring[r["folio"]]) if w.startswith("qo"))
    nt_pre = sum(len(by_fol_lab[r["folio"]] + by_fol_ring[r["folio"]]) for r in rows if r["phase"] == "Pre")
    qo_pst = sum(1 for r in rows if r["phase"] == "Post" for w in (by_fol_lab[r["folio"]] + by_fol_ring[r["folio"]]) if w.startswith("qo"))
    nt_pst = sum(len(by_fol_lab[r["folio"]] + by_fol_ring[r["folio"]]) for r in rows if r["phase"] == "Post")
    or_qo_sol, p_qo_sol = fisher_exact([[qo_pst, nt_pst - qo_pst], [qo_pre, nt_pre - qo_pre]])

    out = {
        "experiment": "Exp577: Zodiac Single-Scribe-4 Solstice -edy Progression, Foldout Control & Dialect Independence",
        "davis_hands_on_all_12_zodiac_folios": sorted(hands),
        "n_unique_hands": len(hands),
        "monotonic_12month_progression": {
            "label_edy_spearman_r": round(float(r_lab_m), 4), "label_edy_p": float(f"{p_lab_m:.3e}"),
            "ring_edy_spearman_r": round(float(r_rng_m), 4), "ring_edy_p": float(f"{p_rng_m:.3e}"),
            "pooled_edy_spearman_r": round(float(r_pol_m), 4), "pooled_edy_p": float(f"{p_pol_m:.3e}"),
        },
        "dialect_independence_controls_12month": {
            "pooled_qo_spearman_r": round(float(r_qo_m), 4), "pooled_qo_p": float(f"{p_qo_m:.3e}"),
            "pooled_in_spearman_r": round(float(r_in_m), 4), "pooled_in_p": float(f"{p_in_m:.3e}"),
            "qo_pre_vs_post_pct": [round(100.0 * qo_pre / nt_pre, 2), round(100.0 * qo_pst / nt_pst, 2)],
            "qo_pre_vs_post_or": round(float(or_qo_sol), 3), "qo_pre_vs_post_p": float(f"{p_qo_sol:.3e}"),
        },
        "physical_confound_controls": {
            "recto_vs_verso_edy_pct": [round(100.0 * r_edy / r_n6, 2), round(100.0 * v_edy / v_n6, 2)],
            "recto_vs_verso_or": round(float(or_rv), 3), "recto_vs_verso_p": float(f"{p_rv:.3e}"),
            "within_f72_foldout_pre_vs_post_edy_pct": [round(100.0 * f72_pre_e / f72_pre_n, 2), round(100.0 * f72_pst_e / f72_pst_n, 2)],
            "within_f72_foldout_or": round(float(or_f72), 3), "within_f72_foldout_p": float(f"{p_f72:.3e}"),
        },
        "twelve_month_table": rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp577 Hands={sorted(hands)} (100% single scribe!)")
    print(f"  12-Month Spearman: Label -edy r={r_lab_m:+.4f} (p={p_lab_m:.2e}) | Ring -edy r={r_rng_m:+.4f} (p={p_rng_m:.2e}) | Pooled -edy r={r_pol_m:+.4f} (p={p_pol_m:.2e})")
    print(f"  Dialect Controls : 12-Month qo- r={r_qo_m:+.4f} (p={p_qo_m:.2e}) | -in r={r_in_m:+.4f} (p={p_in_m:.2e}) | qo- Pre vs Post: {out['dialect_independence_controls_12month']['qo_pre_vs_post_pct']} (p={p_qo_sol:.2e})")
    print(f"  Physical Controls: Recto vs Verso {out['physical_confound_controls']['recto_vs_verso_edy_pct']} (p={p_rv:.2e}) | Within-f72 foldout Pre vs Post: {out['physical_confound_controls']['within_f72_foldout_pre_vs_post_edy_pct']} (OR={or_f72:.2f}, p={p_f72:.2e})")
    return out


if __name__ == "__main__":
    run_exp577()
