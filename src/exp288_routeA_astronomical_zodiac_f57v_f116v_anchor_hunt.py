#!/usr/bin/env python3
"""
Exp288: Route A — External Ground-Truth Anchor Hunt on MS 408's Objective Physical/Calendrical
Folios (Zodiac 12 Months, f57v 4-Ring 13-Glyph Cycle, and f116v German-Voynich Bridge)!

Targets the ONLY folios in MS 408 possessing objective, non-subjective external ground truth:
  A1. Zodiac 12-Month Elements, Polarities & Seasons (f70v2..f73v):
      Test whether MS 408's newly discovered Suffix Classifiers (-ar, -y, -ol, -or, -aiin, -ey,
      -edy, -al) and Prefix Classes track:
        - 4 Classical Astrological Elements (Fire: Aries/Leo/Sag; Earth: Taurus/Virgo; Air:
          Gemini/Libra; Water: Cancer/Scorpio/Pisces),
        - 2 Astrological Polarities (Diurnal/Masculine Fire+Air vs. Nocturnal/Feminine Earth+Water),
        - 4 Calendar Seasons (Spring/Summer/Autumn/Winter),
        - Within-Ring Ordinal Index (1..N around each nymph ring: testing calendrical day/decans).
  A2. f57v Ring-3 13-Glyph Cycle (['o','l','d','r','v','x','k','m','f','t','r','y','c']):
      Test whether the 12 unique glyphs of f57v Ring 3 are significantly enriched as the INITIAL
      or FINAL glyphs of Zodiac labels / Astronomical diagrams / Block-1 operators.
  A3. f116v German/Latin Marginalia Bridge ('oror' & 'sheey'):
      Complete structural & contextual dossier of the ONLY two Voynichese words written directly
      embedded in authentic 15c Middle High German/Latin text on f116v.
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp288_routeA_astronomical_zodiac_f57v_f116v_anchor_hunt.json"

# Physically illustrated Zodiac folios in MS 408 (Aquarius & Capricorn missing)
ZODIAC_META = {
    "f70v2": ("Pisces",      "Water", "Feminine",  "Winter"),
    "f70v1": ("Aries_1",     "Fire",  "Masculine", "Spring"),
    "f71r":  ("Aries_2",     "Fire",  "Masculine", "Spring"),
    "f71v":  ("Taurus_1",    "Earth", "Feminine",  "Spring"),
    "f72r1": ("Taurus_2",    "Earth", "Feminine",  "Spring"),
    "f72r2": ("Gemini",      "Air",   "Masculine", "Spring"),
    "f72r3": ("Cancer",      "Water", "Feminine",  "Summer"),
    "f72v3": ("Leo",         "Fire",  "Masculine", "Summer"),
    "f72v2": ("Virgo",       "Earth", "Feminine",  "Summer"),
    "f72v1": ("Libra",       "Air",   "Masculine", "Autumn"),
    "f73r":  ("Scorpio",     "Water", "Feminine",  "Autumn"),
    "f73v":  ("Sagittarius", "Fire",  "Masculine", "Autumn"),
}

F57V_RING3_GLYPHS = set(["o", "l", "d", "r", "v", "x", "k", "m", "f", "t", "y", "c"])


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _perm_folio_group_test(folio_vecs: dict[str, np.ndarray], folio_labels: dict[str, str], n_perm: int = 2000, seed: int = 288) -> dict:
    folios = sorted(folio_vecs.keys())
    F = len(folios)
    M = np.vstack([folio_vecs[f] for f in folios])
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Mn = M / norms
    sim = Mn @ Mn.T
    labs = [folio_labels[f] for f in folios]

    def _diff(l_arr):
        same, diff = [], []
        for i in range(F):
            for j in range(i + 1, F):
                if l_arr[i] == l_arr[j]:
                    same.append(sim[i, j])
                else:
                    diff.append(sim[i, j])
        return float(np.mean(same) - np.mean(diff)) if same and diff else 0.0

    obs = _diff(labs)
    rng = random.Random(seed)
    nulls = []
    for _ in range(n_perm):
        sh = labs[:]
        rng.shuffle(sh)
        nulls.append(_diff(sh))
    mu = float(np.mean(nulls))
    sd = float(np.std(nulls)) or 1e-9
    p = (1 + sum(1 for v in nulls if v >= obs)) / (n_perm + 1)
    return {"obs_same_minus_diff": round(obs, 4), "z": round((obs - mu) / sd, 2), "p": round(p, 5)}


def run_exp288() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # A1: Collect Zodiac suffix & prefix profiles + within-ring ordinal positions
    zod_sufs = defaultdict(Counter)
    zod_prefs = defaultdict(Counter)
    zod_label_seq = defaultdict(list)
    zod_init_glyphs = Counter()
    body_init_glyphs = Counter()

    # A3: Forensic dossier for 'oror' and 'sheey'
    bridge_targets = {"oror", "sheey"}
    bridge_stats = {w: {"total": 0, "sections": Counter(), "loci": Counter(), "rel_pos": [], "left_nbr": Counter(), "right_nbr": Counter()} for w in bridge_targets}

    for ln in lines_obj:
        words = [t.word for t in ln.tokens]
        lt = str(ln.locus_type or "")
        for idx, w in enumerate(words):
            if w:
                body_init_glyphs[w[0]] += 1
            if w in bridge_stats:
                st = bridge_stats[w]
                st["total"] += 1
                st["sections"][ln.section] += 1
                st["loci"]["PROSE" if "P" in lt else ("LABEL" if "L" in lt else "RING")] += 1
                if len(words) >= 2:
                    st["rel_pos"].append(idx / (len(words) - 1.0))
                if idx > 0:
                    st["left_nbr"][words[idx - 1]] += 1
                if idx + 1 < len(words):
                    st["right_nbr"][words[idx + 1]] += 1

        if ln.folio in ZODIAC_META:
            for w in words:
                zod_sufs[ln.folio][_extract_ms_suffix(w)] += 1
                zod_prefs[ln.folio][_extract_ms_prefix(w)] += 1
                if w:
                    zod_init_glyphs[w[0]] += 1
            if "L" in lt and len(words) >= 1:
                zod_label_seq[ln.folio].append(words[0])

    top_zs = [s for s, _ in sum(zod_sufs.values(), Counter()).most_common(10)]
    top_zp = [p for p, _ in sum(zod_prefs.values(), Counter()).most_common(10)]

    suf_vecs = {}
    pref_vecs = {}
    for f in ZODIAC_META:
        sv = np.array([zod_sufs[f][s] for s in top_zs], dtype=float)
        sv /= max(sv.sum(), 1.0)
        suf_vecs[f] = sv
        pv = np.array([zod_prefs[f][p] for p in top_zp], dtype=float)
        pv /= max(pv.sum(), 1.0)
        pref_vecs[f] = pv

    elem_labs = {f: ZODIAC_META[f][1] for f in ZODIAC_META}
    pol_labs = {f: ZODIAC_META[f][2] for f in ZODIAC_META}
    seas_labs = {f: ZODIAC_META[f][3] for f in ZODIAC_META}

    a1_tests = {
        "suffix_vs_4Elements": _perm_folio_group_test(suf_vecs, elem_labs, seed=101),
        "suffix_vs_2Polarities": _perm_folio_group_test(suf_vecs, pol_labs, seed=102),
        "suffix_vs_4Seasons": _perm_folio_group_test(suf_vecs, seas_labs, seed=103),
        "prefix_vs_4Elements": _perm_folio_group_test(pref_vecs, elem_labs, seed=104),
        "prefix_vs_2Polarities": _perm_folio_group_test(pref_vecs, pol_labs, seed=105),
        "prefix_vs_4Seasons": _perm_folio_group_test(pref_vecs, seas_labs, seed=106),
    }

    # Within-ring ordinal correlation (does word length or prefix/suffix trend monotonically 1..30 around ring?)
    ord_pos, ord_len = [], []
    for f, seq in zod_label_seq.items():
        if len(seq) >= 10:
            for k, w in enumerate(seq):
                ord_pos.append(k / (len(seq) - 1.0))
                ord_len.append(len(w))
    r_ord, p_ord = spearmanr(ord_pos, ord_len) if len(ord_pos) >= 20 else (0.0, 1.0)

    # A2: f57v Ring-3 12 unique glyphs coverage of Zodiac initial glyphs vs Body initial glyphs
    zod_tot = sum(zod_init_glyphs.values())
    body_tot = sum(body_init_glyphs.values())
    zod_r3_share = sum(zod_init_glyphs[g] for g in F57V_RING3_GLYPHS) / max(zod_tot, 1)
    body_r3_share = sum(body_init_glyphs[g] for g in F57V_RING3_GLYPHS) / max(body_tot, 1)
    # Fisher/chi2 comparing Zodiac vs Body Ring-3 initial coverage
    z_in = sum(zod_init_glyphs[g] for g in F57V_RING3_GLYPHS)
    b_in = sum(body_init_glyphs[g] for g in F57V_RING3_GLYPHS)
    chi2_r3, p_r3, _, _ = chi2_contingency([[z_in, zod_tot - z_in], [b_in, body_tot - b_in]])

    # A3: Summarize f116v bridge tokens
    bridge_out = {}
    for w, st in bridge_stats.items():
        bridge_out[w] = {
            "total_occurrences": st["total"],
            "prefix": _extract_ms_prefix(w),
            "stage2_root": _stage2_root(w, sub_map),
            "suffix": _extract_ms_suffix(w),
            "sections": dict(st["sections"]),
            "loci": dict(st["loci"]),
            "mean_rel_pos": round(float(np.mean(st["rel_pos"])), 3) if st["rel_pos"] else None,
            "top_left_neighbors": st["left_nbr"].most_common(5),
            "top_right_neighbors": st["right_nbr"].most_common(5),
        }

    best_a1_name, best_a1 = min(a1_tests.items(), key=lambda kv: kv[1]["p"])

    res = {
        "experiment": "Exp288_RouteA_Astronomical_Zodiac_f57v_f116v_Anchor_Hunt",
        "A1_zodiac_external_ground_truth_tests": a1_tests,
        "A1_ring_ordinal_len_trend": {"n_labels": len(ord_pos), "spearman_r": round(float(r_ord), 4), "p": round(float(p_ord), 5)},
        "A2_f57v_ring3_glyph_coverage": {
            "zodiac_init_share_pct": round(zod_r3_share * 100, 2),
            "body_init_share_pct": round(body_r3_share * 100, 2),
            "chi2": round(float(chi2_r3), 2),
            "p": float(p_r3),
        },
        "A3_f116v_bridge_dossier": bridge_out,
        "headline_metrics": {
            "best_zodiac_ground_truth_test": best_a1_name,
            "best_zodiac_z": best_a1["z"],
            "best_zodiac_p": best_a1["p"],
            "zodiac_suffix_vs_4Elements_p": a1_tests["suffix_vs_4Elements"]["p"],
            "zodiac_suffix_vs_4Seasons_p": a1_tests["suffix_vs_4Seasons"]["p"],
            "zodiac_ring_ordinal_len_p": round(float(p_ord), 5),
            "f57v_ring3_zodiac_vs_body_p": float(p_r3),
            "f116v_sheey_total_n": bridge_out["sheey"]["total_occurrences"],
            "f116v_oror_total_n": bridge_out["oror"]["total_occurrences"],
            "claimed_historical_plaintext_words": 0,
        },
        "verdict": (
            f"Route A External Ground-Truth Audit: On the 12 physically anchored Zodiac folios, "
            f"best external astrological signal is {best_a1_name} (z={best_a1['z']:+.2f}, p={best_a1['p']:.4f}); "
            f"f57v Ring-3's 12 glyphs cover {zod_r3_share*100:.1f}% of Zodiac initials vs. {body_r3_share*100:.1f}% "
            f"body (chi2={chi2_r3:.1f}, p={p_r3:.2e}); and f116v's embedded Voynichese words map to "
            f"'sheey' (n={bridge_out['sheey']['total_occurrences']}, Block-0 Process/Prose, pos={bridge_out['sheey']['mean_rel_pos']}) "
            f"and 'oror' (n={bridge_out['oror']['total_occurrences']}, Object/Nominal -or, pos={bridge_out['oror']['mean_rel_pos']})."
        ),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.name}")
    for k, v in a1_tests.items():
        print(f"  A1 {k:24s}: z={v['z']:+5.2f}, p={v['p']:.5f}")
    print(f"  A1 Ring ordinal len: r={r_ord:+.4f}, p={p_ord:.5f}")
    print(f"  A2 f57v Ring3 init coverage: Zodiac={zod_r3_share*100:.1f}% vs Body={body_r3_share*100:.1f}% (chi2={chi2_r3:.1f}, p={p_r3:.2e})")
    print(f"  A3 f116v 'sheey': n={bridge_out['sheey']['total_occurrences']}, pos={bridge_out['sheey']['mean_rel_pos']}, sec={bridge_out['sheey']['sections']}")
    print(f"  A3 f116v 'oror' : n={bridge_out['oror']['total_occurrences']}, pos={bridge_out['oror']['mean_rel_pos']}, sec={bridge_out['oror']['sections']}")
    return res


if __name__ == "__main__":
    run_exp288()
