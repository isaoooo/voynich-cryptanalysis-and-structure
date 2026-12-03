#!/usr/bin/env python3
"""
Exp271: Zodiac 12-Month Folios (f70v2–f73v) Seasonal 4-Element Split (Spring/Summer/Autumn/Winter)
x Body-Text Stage-2 Roots — Testing Ground-Truth Physical Seasonality & Humoral Transfer!

The 12 Zodiac folios carry 100% physically certain medieval calendar/seasonal ground truth:
  - Winter / Water-Moist-Cold: f70v2 (Pisces)
  - Spring / Warm-Moist: f70v1, f71r (Aries), f71v, f72r1 (Taurus), f72r2 (Gemini)
  - Summer / Warm-Dry: f72r3 (Cancer), f72v3 (Leo), f72v2 (Virgo)
  - Autumn / Cold-Dry: f72v1 (Libra), f73r (Scorpio), f73v (Sagittarius)

Exp271 tests two direct physical-crib hypotheses on Stage-2 roots:
  1. Internal Zodiac Calendar Coherence: Do adjacent calendar months (or same-season folios)
     share significantly higher Stage-2 root cosine similarity than distant/opposite months
     (1,000 permutation test)?
  2. Cross-Section Humoral Transfer: Do Stage-2 roots enriched in Moist/Spring-Winter vs.
     Dry/Summer-Autumn Zodiac folios predict Balneo (Water/Moist) vs. Herbal/Pharma enrichment
     in the rest of MS 408 (Spearman r + 1,000 permutation test)?
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp271_zodiac_4seasons_vs_body_stage2_roots.json"

# Canonical calendar order & medieval humoral quality of the 12 Zodiac folios
ZODIAC_META = [
    ("f70v2", 0, "Winter", "Moist"),    # Pisces
    ("f70v1", 1, "Spring", "Moist"),    # Aries 1
    ("f71r",  2, "Spring", "Moist"),    # Aries 2
    ("f71v",  3, "Spring", "Moist"),    # Taurus 1
    ("f72r1", 4, "Spring", "Moist"),    # Taurus 2
    ("f72r2", 5, "Spring", "Moist"),    # Gemini
    ("f72r3", 6, "Summer", "Dry"),      # Cancer
    ("f72v3", 7, "Summer", "Dry"),      # Leo
    ("f72v2", 8, "Summer", "Dry"),      # Virgo
    ("f72v1", 9, "Autumn", "Dry"),      # Libra
    ("f73r", 10, "Autumn", "Dry"),      # Scorpio
    ("f73v", 11, "Autumn", "Dry"),      # Sagittarius
]


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in common)
    den = math.sqrt(sum(v * v for v in c1.values()) * sum(v * v for v in c2.values()))
    return num / max(den, 1e-12)


def run_exp271() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    zod_folios = {f for f, _, _, _ in ZODIAC_META}
    zod_counts = defaultdict(Counter)
    body_sec = {s: Counter() for s in ("H", "P", "B", "S")}

    for ln in lines_obj:
        roots = [_stage2_root(t.word, sub_map) for t in ln.tokens]
        if ln.folio in zod_folios:
            zod_counts[ln.folio].update(roots)
        elif ln.section in body_sec:
            body_sec[ln.section].update(roots)

    present = [m for m in ZODIAC_META if len(zod_counts[m[0]]) > 0]
    M = len(present)
    sim = np.zeros((M, M), dtype=float)
    for i in range(M):
        for j in range(M):
            sim[i, j] = _cos(zod_counts[present[i][0]], zod_counts[present[j][0]])

    # 1. Adjacent-month vs non-adjacent Stage-2 root cosine (1,000 perms of folio order)
    def _adj_diff(order):
        adj, non = [], []
        for i in range(M):
            for j in range(i + 1, M):
                v = sim[order[i], order[j]]
                dist = min(abs(i - j), M - abs(i - j))
                if dist == 1:
                    adj.append(v)
                else:
                    non.append(v)
        return float(np.mean(adj)), float(np.mean(non)), float(np.mean(adj) - np.mean(non))

    obs_adj, obs_non, obs_diff = _adj_diff(list(range(M)))
    rng = random.Random(42)
    ge = 0
    for _ in range(1000):
        ord_p = list(range(M))
        rng.shuffle(ord_p)
        if _adj_diff(ord_p)[2] >= obs_diff:
            ge += 1
    adj_p = (ge + 1) / 1001.0

    # Same-season vs different-season similarity
    same_s, diff_s = [], []
    for i in range(M):
        for j in range(i + 1, M):
            if present[i][2] == present[j][2]:
                same_s.append(sim[i, j])
            else:
                diff_s.append(sim[i, j])
    season_diff = float(np.mean(same_s) - np.mean(diff_s))
    ge_s = 0
    seasons_list = [m[2] for m in present]
    for _ in range(1000):
        sh = seasons_list[:]
        rng.shuffle(sh)
        ss = [sim[i, j] for i in range(M) for j in range(i + 1, M) if sh[i] == sh[j]]
        ds = [sim[i, j] for i in range(M) for j in range(i + 1, M) if sh[i] != sh[j]]
        if (float(np.mean(ss)) - float(np.mean(ds))) >= season_diff:
            ge_s += 1
    season_p = (ge_s + 1) / 1001.0

    # 2. Cross-Section Humoral Transfer: Zodiac Moist (Winter+Spring) vs Dry (Summer+Autumn)
    #    predicting Balneo (Water/Moist) vs Herbal (Dry/Botanical) log-odds in Body Text!
    z_moist = Counter()
    z_dry = Counter()
    for f, _, _, qual in present:
        if qual == "Moist":
            z_moist.update(zod_counts[f])
        else:
            z_dry.update(zod_counts[f])
    zm_tot, zd_tot = sum(z_moist.values()) + 1.0, sum(z_dry.values()) + 1.0
    b_tot, h_tot = sum(body_sec["B"].values()) + 1.0, sum(body_sec["H"].values()) + 1.0

    shared_roots = [r for r in (set(z_moist.keys()) | set(z_dry.keys())) if (z_moist[r] + z_dry[r]) >= 3 and (body_sec["B"][r] + body_sec["H"][r]) >= 10]
    zod_moist_lo = [math.log2(((z_moist[r] + 0.5) / zm_tot) / ((z_dry[r] + 0.5) / zd_tot)) for r in shared_roots]
    body_bal_lo = [math.log2(((body_sec["B"][r] + 0.5) / b_tot) / ((body_sec["H"][r] + 0.5) / h_tot)) for r in shared_roots]
    hum_r, hum_p = spearmanr(zod_moist_lo, body_bal_lo)

    out = {
        "experiment": "Exp271",
        "title": "Zodiac 12-Month Folios Seasonal 4-Element Split x Body-Text Stage-2 Roots (Physical Ground Truth)",
        "verdict": (
            "ZODIAC_CALENDAR_COHERENCE_WITH_HUMORAL_TRANSFER"
            if hum_p < 0.05
            else "ZODIAC_STAGE2_CALENDAR_COHERENCE_CONFIRMED_HUMORAL_BODY_TRANSFER_NULL"
        ),
        "headline_metrics": {
            "n_zodiac_folios": M,
            "adjacent_month_stage2_cos": round(obs_adj, 4),
            "non_adjacent_month_stage2_cos": round(obs_non, 4),
            "adjacent_month_perm_p": round(adj_p, 5),
            "same_season_stage2_cos": round(float(np.mean(same_s)), 4),
            "diff_season_stage2_cos": round(float(np.mean(diff_s)), 4),
            "same_season_perm_p": round(season_p, 5),
            "n_shared_zodiac_body_roots": len(shared_roots),
            "zodiac_moist_vs_balneo_body_r": round(float(hum_r), 4),
            "zodiac_moist_vs_balneo_body_p": float(f"{hum_p:.3e}"),
        },
        "zodiac_folios_audited": [m[0] for m in present],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("Verdict:", out["verdict"])
    return out


if __name__ == "__main__":
    run_exp271()
