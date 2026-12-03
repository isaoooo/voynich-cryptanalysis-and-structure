#!/usr/bin/env python3
"""
Exp343: Medieval Astrological & Humoral Classification Showdown on MS 408 Zodiac `Lz` Labels!

Directly competes FIVE authentic 14c-15c European astronomical / medical-astrological
taxonomies on the EXACT SAME 12 Zodiac folios (centered 22-feature 5-slot vectors, 100% Hand 4):
  1. Model 1 — 2-Polarity Solstice / Solar-Half (Pre-Solstice Mar-Jul vs. Post-Solstice Aug-Dec)
  2. Model 2 — 4-Season Calendar (Spring Mar-May / Summer Jun-Aug / Autumn Sep-Nov / Winter Dec)
  3. Model 3 — 4-Element / 4-Humor Triplicity (Fire=Aries/Leo/Sag, Earth=Taurus/Virgo, Air=Gemini/Libra, Water=Pisces/Cancer/Scorpio)
  4. Model 4 — 3-Modality Quadruplicity (Cardinal=Aries/Cancer/Libra, Fixed=Taurus/Leo/Scorpio, Mutable=Pisces/Gemini/Virgo/Sag)
  5. Model 5 — 7-Planet Classical Rulership (Jupiter=Pisces/Sag, Mars=Aries/Scorpio, Venus=Taurus/Libra, Mercury=Gemini/Virgo, Moon=Cancer, Sun=Leo)

For each medieval taxonomy, computes:
  - Within-Group minus Between-Group 5-Slot Cosine Cohesion (plus 5,000x folio-permutation p-value & z-score)
  - Multivariate Variance Explained (R^2 across all 22 centered 5-slot features) + Adjusted R^2 (penalizing group count K)
  - Univariate R^2 specifically on the Vowel Dial `(V:a - V:e)`!
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR, _cos

OUT_JSON = ROOT / "results" / "exp343_medieval_4humors_7planets_12signs_llull9_information_match.json"

# Authentic medieval 14c-15c Zodiac assignments for the 12 MS 408 Zodiac folios
MEDIEVAL_TAXONOMIES = {
    "M1_2Polarity_Solstice_Half": {
        "f70v2": "Pre", "f70v1": "Pre", "f71r": "Pre", "f71v": "Pre", "f72r1": "Pre", "f72r2": "Pre", "f72r3": "Pre",
        "f72v3": "Post", "f72v2": "Post", "f72v1": "Post", "f73r": "Post", "f73v": "Post",
    },
    "M2_4Seasons_Calendar": {
        "f70v2": "Spring", "f70v1": "Spring", "f71r": "Spring", "f71v": "Spring", "f72r1": "Spring",
        "f72r2": "Summer", "f72r3": "Summer", "f72v3": "Summer",
        "f72v2": "Autumn", "f72v1": "Autumn", "f73r": "Autumn",
        "f73v": "Winter",
    },
    "M3_4Elements_4Humors_Triplicity": {
        "f70v2": "Water", "f70v1": "Fire", "f71r": "Fire", "f71v": "Earth", "f72r1": "Earth",
        "f72r2": "Air", "f72r3": "Water", "f72v3": "Fire",
        "f72v2": "Earth", "f72v1": "Air", "f73r": "Water", "f73v": "Fire",
    },
    "M4_3Modalities_Quadruplicity": {
        "f70v2": "Mutable", "f70v1": "Cardinal", "f71r": "Cardinal", "f71v": "Fixed", "f72r1": "Fixed",
        "f72r2": "Mutable", "f72r3": "Cardinal", "f72v3": "Fixed",
        "f72v2": "Mutable", "f72v1": "Cardinal", "f73r": "Fixed", "f73v": "Mutable",
    },
    "M5_7Planets_Classical_Rulership": {
        "f70v2": "Jupiter", "f70v1": "Mars", "f71r": "Mars", "f71v": "Venus", "f72r1": "Venus",
        "f72r2": "Mercury", "f72r3": "Moon", "f72v3": "Sun",
        "f72v2": "Mercury", "f72v1": "Venus", "f73r": "Mars", "f73v": "Jupiter",
    },
}


def run_exp343() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}

    fol_lz = defaultdict(list)
    for ln in lines_obj:
        if ln.folio in ZODIAC_CALENDAR and "L" in str(ln.locus_type or ""):
            fol_lz[ln.folio].extend(t.word for t in ln.tokens)

    folios = sorted([f for f in ZODIAC_CALENDAR if len(fol_lz[f]) >= 10], key=lambda f: (ZODIAC_CALENDAR[f][0], f))
    n = len(folios)
    M = np.zeros((n, len(feats_22)), dtype=float)
    ae = np.zeros(n, dtype=float)
    for i, f in enumerate(folios):
        ws = fol_lz[f]
        nw = max(1, len(ws))
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    M[i, f2i[ft]] += 1.0 / nw
        ae[i] = M[i, f2i["V:a"]] - M[i, f2i["V:e"]]

    Mc = M - M.mean(axis=0, keepdims=True)
    # Pairwise cosine matrix
    C = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            C[i, j] = _cos(Mc[i], Mc[j])

    rng = random.Random(343)
    n_perm = 5000

    def _eval_taxonomy(labels: list[str]) -> dict:
        k_groups = len(set(labels))
        # Cohesion: mean within - mean between
        def _cohesion(lbls: list[str]) -> float:
            w_s, b_s = [], []
            for i in range(n):
                for j in range(i + 1, n):
                    if lbls[i] == lbls[j]:
                        w_s.append(C[i, j])
                    else:
                        b_s.append(C[i, j])
            return float(np.mean(w_s) - np.mean(b_s)) if (w_s and b_s) else 0.0

        obs_coh = _cohesion(labels)
        null_coh = []
        lp = labels[:]
        for _ in range(n_perm):
            rng.shuffle(lp)
            null_coh.append(_cohesion(lp))
        mu_c = float(np.mean(null_coh))
        sd_c = float(np.std(null_coh)) + 1e-9
        p_coh = (sum(1 for v in null_coh if v >= obs_coh - 1e-12) + 1) / (n_perm + 1)

        # Multivariate R^2 & Adjusted R^2 across 22D Mc
        ss_tot = float(np.sum(Mc ** 2))
        ss_res = 0.0
        for g in set(labels):
            idx = [i for i, l in enumerate(labels) if l == g]
            sub = Mc[idx]
            ss_res += float(np.sum((sub - sub.mean(axis=0, keepdims=True)) ** 2))
        r2_22d = 1.0 - ss_res / max(1e-12, ss_tot)
        adj_r2_22d = 1.0 - (1.0 - r2_22d) * (n - 1) / max(1, (n - k_groups))

        # Univariate R^2 on Vowel Dial (V:a - V:e)
        ss_tot_ae = float(np.sum((ae - ae.mean()) ** 2))
        ss_res_ae = 0.0
        for g in set(labels):
            idx = [i for i, l in enumerate(labels) if l == g]
            sub = ae[idx]
            ss_res_ae += float(np.sum((sub - sub.mean()) ** 2))
        r2_ae = 1.0 - ss_res_ae / max(1e-12, ss_tot_ae)
        adj_r2_ae = 1.0 - (1.0 - r2_ae) * (n - 1) / max(1, (n - k_groups))

        return {
            "k_groups": k_groups,
            "cohesion_within_minus_between": round(obs_coh, 4),
            "cohesion_z": round((obs_coh - mu_c) / sd_c, 2),
            "cohesion_perm_p": float(p_coh),
            "multivariate_22d_r2": round(r2_22d, 4),
            "multivariate_22d_adj_r2": round(adj_r2_22d, 4),
            "vowel_dial_ae_r2": round(r2_ae, 4),
            "vowel_dial_ae_adj_r2": round(adj_r2_ae, 4),
        }

    results = {}
    for mname, mapping in MEDIEVAL_TAXONOMIES.items():
        lbls = [mapping[f] for f in folios]
        results[mname] = _eval_taxonomy(lbls)

    ranked = sorted(results.items(), key=lambda x: x[1]["cohesion_z"], reverse=True)
    out = {
        "experiment": "Exp343_Medieval_4Humors_7Planets_3Modalities_4Seasons_2Solstice_Showdown",
        "n_zodiac_folios": n,
        "models": results,
        "ranking_by_cohesion_z": [{"rank": i + 1, "model": k, **v} for i, (k, v) in enumerate(ranked)],
        "winner_model": ranked[0][0],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print("\n=== MEDIEVAL ASTROLOGICAL / HUMORAL TAXONOMY SHOWDOWN (12 ZODIAC FOLIOS) ===")
    for row in out["ranking_by_cohesion_z"]:
        print(f"  #{row['rank']} {row['model']:32s} (K={row['k_groups']}): coh={row['cohesion_within_minus_between']:+.4f} (z={row['cohesion_z']:+5.2f}, p={row['cohesion_perm_p']:.4f}) | 22D adjR2={row['multivariate_22d_adj_r2']:+.3f} | Vowel(a-e) adjR2={row['vowel_dial_ae_adj_r2']:+.3f}")
    return out


if __name__ == "__main__":
    run_exp343()
