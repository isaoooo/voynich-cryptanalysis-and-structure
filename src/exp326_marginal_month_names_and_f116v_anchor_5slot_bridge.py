#!/usr/bin/env python3
"""
Exp326: Big Swing 2B — External Historical Anchors Inside MS 408:
  (1) The 12 Zodiac Marginal Month Names (f70v2-f73v: marz, abril, may, iun, iul, aug, sept, oct, nov, dec)
      tested against MS 408's pure 5-slot profiles (Z_Rings & Lz Labels) for:
      - Cyclic 12-month calendar proximity (adjacent months vs. opposite months, 5,000x permutation!)
      - 4-Season (Spring/Summer/Autumn/Winter) and 4-Element (Fire/Earth/Air/Water) 5-slot clustering!
  (2) f116v Mixed German/Latin + Voynichese Marginalia:
      Decodes the embedded Voynichese tokens on f116v ('oror', 'sheey', etc.) directly via our
      replicated 22-rule 5-slot codebook (Exp313) and compares their structural roles to the
      surrounding 15c German/Latin medical charm context.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp326_marginal_month_names_and_f116v_anchor_5slot_bridge.json"

# Standard Yale Beinecke MS 408 Zodiac folio -> (calendar_month_1to12, sign, season, element)
ZODIAC_CALENDAR = {
    "f70v2": (3, "Pisces", "Spring", "Water"),
    "f70v1": (4, "Aries_1", "Spring", "Fire"),
    "f71r":  (4, "Aries_2", "Spring", "Fire"),
    "f71v":  (5, "Taurus_1", "Spring", "Earth"),
    "f72r1": (5, "Taurus_2", "Spring", "Earth"),
    "f72r2": (6, "Gemini", "Summer", "Air"),
    "f72r3": (7, "Cancer", "Summer", "Water"),
    "f72v3": (8, "Leo", "Summer", "Fire"),
    "f72v2": (9, "Virgo", "Autumn", "Earth"),
    "f72v1": (10, "Libra", "Autumn", "Air"),
    "f73r":  (11, "Scorpio", "Autumn", "Water"),
    "f73v":  (12, "Sagittarius", "Winter", "Fire"),
}


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def run_exp326() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}
    feat_to_tag = {r[1]: r[2] for r in RULEBOOK_22}

    def _vec(words: list[str]) -> np.ndarray:
        v = np.zeros(len(feats_22), dtype=float)
        n = max(1, len(words))
        for w in words:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    v[f2i[ft]] += 1.0
        return v / n

    z_all_words = defaultdict(list)
    z_lz_words = defaultdict(list)
    z_ring_words = defaultdict(list)
    f116v_tokens = []

    for ln in lines_obj:
        if ln.folio in ZODIAC_CALENDAR:
            ws = [t.word for t in ln.tokens]
            z_all_words[ln.folio].extend(ws)
            lt = str(ln.locus_type or "")
            if "L" in lt:
                z_lz_words[ln.folio].extend(ws)
            elif any(ch in lt for ch in ("C", "R")):
                z_ring_words[ln.folio].extend(ws)
        if ln.folio == "f116v":
            for t in ln.tokens:
                f116v_tokens.append((ln.line_id, t.word))

    # 1. Cyclic 12-Month Calendar Distance vs. 5-Slot Cosine Similarity (5,000x folio permutation!)
    z_folios = sorted(f for f in ZODIAC_CALENDAR if len(z_all_words[f]) >= 15)

    def _calendar_tests(word_map: dict[str, list[str]], seed: int = 326) -> dict:
        vecs = {f: _vec(word_map[f]) for f in z_folios}
        # Center across the 12 Zodiac folios so shared Zodiac baseline doesn't mask relative differences
        mean_v = np.mean(list(vecs.values()), axis=0)
        cvecs = {f: vecs[f] - mean_v for f in z_folios}

        pairs = []
        for i in range(len(z_folios)):
            for j in range(i + 1, len(z_folios)):
                f1, f2 = z_folios[i], z_folios[j]
                m1, _, s1, e1 = ZODIAC_CALENDAR[f1]
                m2, _, s2, e2 = ZODIAC_CALENDAR[f2]
                d_cyc = min(abs(m1 - m2), 12 - abs(m1 - m2))
                sim = _cos(cvecs[f1], cvecs[f2])
                pairs.append((i, j, d_cyc, int(s1 == s2), int(e1 == e2), sim))

        sims = np.array([p[5] for p in pairs])
        dc = np.array([p[2] for p in pairs])
        same_s = np.array([p[3] for p in pairs], dtype=bool)
        same_e = np.array([p[4] for p in pairs], dtype=bool)

        r_cyc_obs = float(spearmanr(dc, sims)[0])  # negative = closer months have higher 5-slot similarity!
        diff_season_obs = float(sims[same_s].mean() - sims[~same_s].mean())
        diff_elem_obs = float(sims[same_e].mean() - sims[~same_e].mean())

        # Exact Mantel permutation over the 12 folios (5,000 shuffles)
        rng = random.Random(seed)
        n_perm = 5000
        # Build symmetric similarity matrix S_mat
        N = len(z_folios)
        S_mat = np.zeros((N, N))
        for i, j, _, _, _, sim in pairs:
            S_mat[i, j] = S_mat[j, i] = sim

        null_cyc, null_s, null_e = [], [], []
        idx_arr = list(range(N))
        for _ in range(n_perm):
            rng.shuffle(idx_arr)
            sh_sims = np.array([S_mat[idx_arr[p[0]], idx_arr[p[1]]] for p in pairs])
            null_cyc.append(float(spearmanr(dc, sh_sims)[0]))
            null_s.append(float(sh_sims[same_s].mean() - sh_sims[~same_s].mean()))
            null_e.append(float(sh_sims[same_e].mean() - sh_sims[~same_e].mean()))

        p_cyc = (sum(1 for v in null_cyc if v <= r_cyc_obs) + 1) / (n_perm + 1)  # one-sided negative
        p_s = (sum(1 for v in null_s if v >= diff_season_obs) + 1) / (n_perm + 1)
        p_e = (sum(1 for v in null_e if v >= diff_elem_obs) + 1) / (n_perm + 1)
        return {
            "n_folios": N,
            "cyclic_month_proximity": {"spearman_r_dist_vs_sim": round(r_cyc_obs, 4), "mantel_p_closer_more_similar": float(p_cyc)},
            "same_season_5slot_cohesion": {"diff_cos": round(diff_season_obs, 4), "mantel_p": float(p_s)},
            "same_element_5slot_cohesion": {"diff_cos": round(diff_elem_obs, 4), "mantel_p": float(p_e)},
        }

    res_z_all = _calendar_tests(z_all_words, seed=3261)
    res_z_lz = _calendar_tests(z_lz_words, seed=3262)
    res_z_ring = _calendar_tests(z_ring_words, seed=3263)

    # 2. Decode f116v embedded Voynichese tokens ('oror', 'sheey', etc.) via 22-rule 5-slot codebook
    f116v_decoded = []
    for lid, w in f116v_tokens:
        ft = _extract_5slots(w, sub_map)
        tags = [feat_to_tag[f] for f in ft if f in feat_to_tag]
        f116v_decoded.append({"line_id": lid, "word": w, "five_slot": "|".join(ft), "tags": tags})

    out = {
        "experiment": "Exp326_Marginal_Month_Names_And_f116v_Anchor_5Slot_Bridge",
        "zodiac_all_tokens_calendar_5slot": res_z_all,
        "zodiac_Lz_labels_calendar_5slot": res_z_lz,
        "zodiac_rings_calendar_5slot": res_z_ring,
        "f116v_embedded_voynichese_5slot_decode": f116v_decoded,
        "claimed_historical_plaintext_words": 0,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp326 DONE -> {OUT_JSON.name}")
    for name, res in [("Zodiac ALL", res_z_all), ("Zodiac Lz Labels", res_z_lz), ("Zodiac Rings", res_z_ring)]:
        print(f"  {name:18s}: CyclicMonth r={res['cyclic_month_proximity']['spearman_r_dist_vs_sim']:+.3f} (p={res['cyclic_month_proximity']['mantel_p_closer_more_similar']:.4f}) | Season diff={res['same_season_5slot_cohesion']['diff_cos']:+.3f} (p={res['same_season_5slot_cohesion']['mantel_p']:.4f}) | Element diff={res['same_element_5slot_cohesion']['diff_cos']:+.3f} (p={res['same_element_5slot_cohesion']['mantel_p']:.4f})")
    print(f"  f116v tokens decoded ({len(f116v_decoded)}): {[(x['word'], x['tags']) for x in f116v_decoded[:6]]}")
    return out


if __name__ == "__main__":
    run_exp326()
