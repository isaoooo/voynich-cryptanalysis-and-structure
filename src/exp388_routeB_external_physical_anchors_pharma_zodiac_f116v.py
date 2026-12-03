#!/usr/bin/env python3
"""
Exp388 (Route B): Direct External-Anchor Attack on MS 408's 3 Hardest Physical Landmarks:
  1. Pharma Section (f88r-f102v): Jar Labels (Lc) vs Plant-Part Labels (Lf)
     - Tests medieval Circa Instans prediction: Jars = closed preparation class (LOWER 5-dial
       entropy / higher type reuse) vs Plant Parts = open botanical class (HIGHER entropy).
     - Tests same-page Lc <-> Lf 5-dial coupling (Mantel permutation test).
  2. Zodiac 12 Signs (f70v2-f73v): Concrete External Iconographic & Astronomical Attributes
     - Animal vs Human/Object signs, Northern (Equinox Aries..Virgo) vs Southern (Libra..Pisces)
       hemispheres, Classical Melothesia (Zodiac Man head-to-foot 1..12 gradient), vs Solstice
       polarity (Pisces..Leo vs Virgo..Aquarius).
  3. f116v German/Latin Marginalia Embedded Voynich Tokens:
     - Extracts exact Voynich tokens from f116v in ZL3b-n.txt and scores them blind with our
       5-dial section decoder (Herbal-A vs Balneo vs Q20-Recipes vs Labels @L).
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp388_routeB_external_physical_anchors_pharma_zodiac_f116v.json"

ZODIAC_SIGNS = {
    "f70v2": ("Pisces", 12, "Animal", "South", "PreSolstice"),
    "f70v1": ("Aries_1", 1, "Animal", "North", "PreSolstice"),
    "f71r":  ("Aries_2", 1, "Animal", "North", "PreSolstice"),
    "f71v":  ("Taurus_1", 2, "Animal", "North", "PreSolstice"),
    "f72r1": ("Taurus_2", 2, "Animal", "North", "PreSolstice"),
    "f72r2": ("Gemini", 3, "Human", "North", "PreSolstice"),
    "f72r3": ("Cancer", 4, "Animal", "North", "PostSolstice"),
    "f72v3": ("Leo", 5, "Animal", "North", "PostSolstice"),
    "f72v2": ("Virgo", 6, "Human", "North", "PostSolstice"),
    "f72v1": ("Libra", 7, "Object", "South", "PostSolstice"),
    "f73r":  ("Scorpio", 8, "Animal", "South", "PostSolstice"),
    "f73v":  ("Sagittarius", 9, "Human", "South", "PostSolstice"),
}


def _entropy(items):
    c = Counter(items)
    n = len(items)
    if n == 0:
        return 0.0
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def run_exp388() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # ── Landmark 1: Pharma Lc (Jars) vs Lf (Plant Parts) ──
    lc_by_f = defaultdict(list)
    lf_by_f = defaultdict(list)
    # ── Landmark 2: Zodiac Lz labels ──
    zod_lz = defaultdict(list)
    # ── Landmark 3: f116v tokens & 4-domain NB training ──
    f116v_words = []
    f116v_tups = []
    dom_dial_c = defaultdict(lambda: [Counter() for _ in range(5)])
    dom_tot = Counter()

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        tups = [_extract_5slots(w, sub_map) for w in ws]
        sec = fmeta.get(ln.folio, {}).get("I", "?")
        lang = fmeta.get(ln.folio, {}).get("L", "?")

        if ln.folio == "f116v":
            f116v_words.extend(ws)
            f116v_tups.extend(tups)
            continue

        # Train 4-class 5-dial NB on rest of MS 408
        if "L" in lt:
            dom = "Labels_L"
        elif sec == "H" and lang == "A":
            dom = "Herbal-A"
        elif sec == "B":
            dom = "Balneo"
        elif sec == "S":
            dom = "Q20-Recipes"
        else:
            dom = None
        if dom:
            for tup in tups:
                dom_tot[dom] += 1
                for d in range(5):
                    dom_dial_c[dom][d][tup[d]] += 1

        if sec == "P":
            if "Lc" in lt:
                lc_by_f[ln.folio].extend(tups)
            elif "Lf" in lt:
                lf_by_f[ln.folio].extend(tups)

        if ln.folio in ZODIAC_SIGNS and "Lz" in lt:
            zod_lz[ln.folio].extend(tups)

    all_lc = [t for ts in lc_by_f.values() for t in ts]
    all_lf = [t for ts in lf_by_f.values() for t in ts]
    # Subsample Lf to exact size of Lc (1000x) to compare entropy without sample-size bias!
    rng = random.Random(388)
    h_lc = _entropy(all_lc)
    h_lf_full = _entropy(all_lf)
    h_lf_matched = [ _entropy(rng.sample(all_lf, len(all_lc))) for _ in range(500) ]
    p_lc_lt_lf = (1 + sum(h <= h_lc for h in h_lf_matched)) / 501.0

    # Same-folio Lc <-> Lf 5-dial cosine similarity vs shuffled folio pairing
    shared_pf = sorted(f for f in lc_by_f if f in lf_by_f and len(lc_by_f[f]) >= 2 and len(lf_by_f[f]) >= 5)
    def _vec(ts):
        c = Counter(t[d] for t in ts for d in range(5))
        norm = math.sqrt(sum(v * v for v in c.values())) or 1.0
        return {k: v / norm for k, v in c.items()}
    def _cos(v1, v2):
        return sum(v1[k] * v2.get(k, 0.0) for k in v1)
    vc_lc = {f: _vec(lc_by_f[f]) for f in shared_pf}
    vc_lf = {f: _vec(lf_by_f[f]) for f in shared_pf}
    obs_same_cos = float(np.mean([_cos(vc_lc[f], vc_lf[f]) for f in shared_pf]))
    null_cos = []
    for _ in range(1000):
        perm = list(shared_pf); rng.shuffle(perm)
        null_cos.append(float(np.mean([_cos(vc_lc[f1], vc_lf[f2]) for f1, f2 in zip(shared_pf, perm)])))
    p_same_pf = (1 + sum(x >= obs_same_cos for x in null_cos)) / 1001.0

    # ── Landmark 2: Zodiac 12 Signs External Attributes (Animal vs Non-Animal, North vs South Equinox, Melothesia 1..12) ──
    va_anim = [0, 0]; va_non = [0, 0]
    va_north = [0, 0]; va_south = [0, 0]
    va_pre = [0, 0]; va_post = [0, 0]
    melo_ord, va_rates = [], []
    for f, (sname, ord_m, anim, hemi, sol) in ZODIAC_SIGNS.items():
        ts = zod_lz[f]
        if not ts:
            continue
        na = sum(1 for t in ts if t[2] == "V:a")
        ne = sum(1 for t in ts if t[2] == "V:e")
        if anim == "Animal":
            va_anim[0] += na; va_anim[1] += ne
        else:
            va_non[0] += na; va_non[1] += ne
        if hemi == "North":
            va_north[0] += na; va_north[1] += ne
        else:
            va_south[0] += na; va_south[1] += ne
        if sol == "PreSolstice":
            va_pre[0] += na; va_pre[1] += ne
        else:
            va_post[0] += na; va_post[1] += ne
        melo_ord.append(ord_m)
        va_rates.append(na / max(na + ne, 1))

    or_anim, p_anim = fisher_exact([va_anim, va_non])
    or_hemi, p_hemi = fisher_exact([va_north, va_south])
    or_sol, p_sol = fisher_exact([va_pre, va_post])
    r_melo, p_melo = spearmanr(melo_ord, va_rates)

    # ── Landmark 3: f116v Embedded Voynich Tokens 5-Dial Decoding ──
    dom_scores = {}
    for dom in ("Herbal-A", "Balneo", "Q20-Recipes", "Labels_L"):
        ll = 0.0
        for tup in f116v_tups:
            for d in range(5):
                ll += math.log2((dom_dial_c[dom][d][tup[d]] + 0.5) / (dom_tot[dom] + 10.0))
        dom_scores[dom] = round(ll / max(len(f116v_tups), 1), 3)
    best_dom_116v = max(dom_scores.items(), key=lambda kv: kv[1])[0]

    result = {
        "experiment": "Exp388",
        "Landmark1_Pharma_Lc_Jars_vs_Lf_PlantParts": {
            "n_Lc_jar_tokens": len(all_lc),
            "n_Lf_plant_tokens": len(all_lf),
            "H_Lc_5dial_bits": round(h_lc, 4),
            "H_Lf_matched_size_mean_bits": round(float(np.mean(h_lf_matched)), 4),
            "H_Lf_full_bits": round(h_lf_full, 4),
            "perm_p_Lc_lower_entropy_than_Lf": round(p_lc_lt_lf, 4),
            "n_shared_pharma_folios": len(shared_pf),
            "same_folio_Lc_Lf_cosine": round(obs_same_cos, 4),
            "null_folio_Lc_Lf_cosine": round(float(np.mean(null_cos)), 4),
            "same_folio_coupling_perm_p": round(p_same_pf, 4),
        },
        "Landmark2_Zodiac_External_Physical_Attributes": {
            "Animal_vs_HumanObject_VaVe_OR": round(float(or_anim), 3),
            "Animal_vs_HumanObject_p": float(p_anim),
            "NorthEquinox_vs_SouthEquinox_VaVe_OR": round(float(or_hemi), 3),
            "NorthEquinox_vs_SouthEquinox_p": float(p_hemi),
            "PreSolstice_vs_PostSolstice_VaVe_OR": round(float(or_sol), 3),
            "PreSolstice_vs_PostSolstice_p": float(p_sol),
            "Melothesia_HeadToFoot_1to12_Va_spearman_r": round(float(r_melo), 4),
            "Melothesia_HeadToFoot_p": float(p_melo),
        },
        "Landmark3_f116v_Marginalia_Voynich_Tokens": {
            "n_f116v_tokens": len(f116v_words),
            "tokens": f116v_words,
            "mean_log2P_by_domain": dom_scores,
            "best_matching_domain": best_dom_116v,
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp388 (Route B) saved to {OUT_JSON}")
    print(f"  L1 Pharma Jars(Lc) vs Plants(Lf): H(Lc)={h_lc:.3f}b vs H(Lf_matched)={np.mean(h_lf_matched):.3f}b (p={p_lc_lt_lf:.4f}) | Same-folio cos={obs_same_cos:.3f} vs {np.mean(null_cos):.3f} (p={p_same_pf:.4f})")
    print(f"  L2 Zodiac Attributes: Animal OR={or_anim:.2f} (p={p_anim:.3f}) | Equinox North/South OR={or_hemi:.2f} (p={p_hemi:.3e}) | Solstice OR={or_sol:.2f} (p={p_sol:.3e}) | Melothesia r={r_melo:+.3f} (p={p_melo:.3f})")
    print(f"  L3 f116v (n={len(f116v_words)} toks): best={best_dom_116v} | scores={dom_scores}")
    return result


if __name__ == "__main__":
    run_exp388()
