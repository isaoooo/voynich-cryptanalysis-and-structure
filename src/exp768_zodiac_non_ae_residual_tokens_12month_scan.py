#!/usr/bin/env python3
"""
Exp768 (Solid 2): Zodiac @Lz Strictly Non-A/E Residual Tokens 12-Month Scan
===========================================================================
Exp764 showed that all 3 components of the V:a <-> V:e (-ey/-edy) register
in Zodiac @Lz independently track Solar Declination. Here we isolate ALL
strictly non-A/E residual tokens (tokens with NEITHER al/ar/aiin/ain NOR
ey/edy/ee) across the 12 Zodiac folios and test 6 orthogonal properties vs
0-param Solar Declination:
  1. non_AE_share (% of all @Lz tokens)
  2. mean_word_len (of non-A/E tokens)
  3. ol_vs_or (-ol/-l vs -or/-r inside non-A/E)
  4. starts_o_pct (o- prefix inside non-A/E)
  5. ends_y_bare_pct (pure -y inside non-A/E)
  6. ttr (type-token ratio of non-A/E)
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp745_745exp_milestone_herbalA_folio_2d_coordinate_vs_16d_botanical_visuals import bh_fdr


def is_ae_token(w: str) -> bool:
    ha = ("al" in w or "ar" in w or "aiin" in w or "ain" in w)
    he = ("ey" in w or "edy" in w or "ee" in w)
    return ha or he


def run_exp768() -> dict:
    print("=== Exp768 (Solid 2): Zodiac @Lz Strictly Non-A/E Residual Tokens 12-Month Scan ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_info = [
        ("f70v2", "Pisces", 0), ("f70v1", "Aries", 1), ("f71r", "Taurus", 2),
        ("f71v", "Gemini", 3), ("f72r1", "Cancer", 4), ("f72r2", "Leo", 5),
        ("f72r3", "Virgo", 6), ("f72v3", "Libra", 7), ("f72v2", "Scorpio", 8),
        ("f72v1", "Sagittarius", 9), ("f73r", "Capricorn", 10), ("f73v", "Aquarius", 11),
    ]
    lz_by_fol = defaultdict(list)
    for r in lines:
        if r.locus_type.endswith("Lz"):
            lz_by_fol[r.folio].extend(t.word for t in r.tokens)

    ecl = np.array([((idx - 1) % 12) * 30.0 + 15.0 for _, _, idx in zod_info])
    decl = 23.44 * np.sin(np.deg2rad(ecl))

    vecs = defaultdict(list)
    n_non_ae_tot = 0
    n_all_tot = 0
    for fol, _, _ in zod_info:
        ws = lz_by_fol[fol]
        non_ae = [w for w in ws if not is_ae_token(w)]
        n_all_tot += len(ws)
        n_non_ae_tot += len(non_ae)
        vecs["non_ae_share_pct"].append(100.0 * len(non_ae) / max(len(ws), 1))
        vecs["mean_word_len"].append(float(np.mean([len(w) for w in non_ae])) if non_ae else 0.0)
        nl = sum(1 for w in non_ae if w.endswith("ol") or w.endswith("l"))
        nr = sum(1 for w in non_ae if w.endswith("or") or w.endswith("r"))
        vecs["ol_vs_or_pct"].append(100.0 * nl / max(nl + nr, 1))
        vecs["starts_o_pct"].append(100.0 * sum(1 for w in non_ae if w.startswith("o")) / max(len(non_ae), 1))
        vecs["ends_y_bare_pct"].append(100.0 * sum(1 for w in non_ae if w.endswith("y")) / max(len(non_ae), 1))
        vecs["ttr"].append(len(set(non_ae)) / max(len(non_ae), 1))

    metrics = []
    for k, arr in vecs.items():
        r_v, p_v = spearmanr(arr, decl)
        if np.isnan(r_v):
            r_v, p_v = 0.0, 1.0
        metrics.append({"metric": k, "r": round(float(r_v), 4), "p": float(p_v)})

    qs = bh_fdr([m["p"] for m in metrics])
    for m, qv in zip(metrics, qs):
        m["q_fdr"] = round(qv, 4)
        m["survives_fdr_005"] = bool(qv < 0.05)

    n_sig = sum(1 for m in metrics if m["survives_fdr_005"])
    print(f"  Non-A/E Residual Tokens: {n_non_ae_tot}/{n_all_tot} ({100*n_non_ae_tot/max(n_all_tot,1):.1f}%) | BH-FDR < 0.05 survivors: {n_sig}/6")
    for m in sorted(metrics, key=lambda x: x["p"]):
        print(f"    {m['metric']:18s}: r={m['r']:+.4f} | p={m['p']:.4f} | q={m['q_fdr']:.4f}")

    res = {
        "experiment": "Exp768_Zodiac_Non_AE_Residual_Tokens_12Month_Scan",
        "n_non_ae_tokens": n_non_ae_tot,
        "n_all_lz_tokens": n_all_tot,
        "non_ae_pct_total": round(100.0 * n_non_ae_tot / max(n_all_tot, 1), 2),
        "metrics": metrics,
        "summary": {
            "n_fdr_survivors_of_6": n_sig,
            "min_p": float(min(m["p"] for m in metrics)),
            "min_q": float(min(m["q_fdr"] for m in metrics)),
        },
    }
    out = ROOT / "results/exp768_zodiac_non_ae_residual_tokens_12month_scan.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp768()
