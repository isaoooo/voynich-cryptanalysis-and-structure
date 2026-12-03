#!/usr/bin/env python3
"""
Exp319: Reverse-Matching MS 408's 128 Herbal Folios (H_A & H_B) Against Quire-20's Discovered
5-Slot Recipe Archetypes (Exp318) & Manuscript Macro-Domains.

Tests:
  1. Zero-Dictionary 5-Slot Projection of all Herbal Folios (Herbal-B & Herbal-A) onto Exp318's
     K=3 Quire-20 Recipe Archetypes:
     - Which Herbal folios align with which Quire-20 recipe archetypes?
     - Does Herbal-B's 5-slot archetype affinity correlate with physical quire/scribe/dialect
       structure AND replicate blind Odd-Half -> Even-Half within each folio?
  2. Cross-Section 5-Slot Bridge Matrix:
     - Cosine similarity of Exp318's K=3 Quire-20 Recipe Archetypes against Herbal-A, Herbal-B,
       Pharma (P), Balneo (B), Astro (A), and Zodiac (Z) — directly testing whether specific
       Quire-20 recipe archetypes bridge to Balneo (fluid/bath), Herbal/Pharma (botanical), or
       Astro/Zodiac!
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

OUT_JSON = ROOT / "results" / "exp319_herbal_128folios_to_quire20_recipe_archetypes_matching.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def run_exp319() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    r318 = json.loads((ROOT / "results/exp318_quire20_239_recipes_unsupervised_5slot_clustering.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}

    # Load Exp318 K=3 Quire-20 Recipe Archetype centroids (raw 22-feat vectors)
    arch_names = ["Archetype_0", "Archetype_1", "Archetype_2"]
    arch_vecs = {a: np.array(r318["k3_archetype_profiles"][a]["mean_22feat_raw"], dtype=float) for a in arch_names}

    def _vec(words: list[str]) -> np.ndarray:
        v = np.zeros(len(feats_22), dtype=float)
        n = max(1, len(words))
        for w in words:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    v[f2i[ft]] += 1.0
        return v / n

    # Collect tokens by section-language and by Herbal folio (split odd/even lines for within-folio reliability)
    sec_words = defaultdict(list)
    herbal_folio_lines = defaultdict(list)  # folio -> list of [words]
    herbal_folio_lang = {}

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        sec_key = f"{ln.section}_{ln.language}" if ln.section == "H" else ln.section
        sec_words[sec_key].extend(ws)
        if ln.section == "H":
            herbal_folio_lines[ln.folio].append(ws)
            herbal_folio_lang[ln.folio] = str(ln.language)

    # 1. Cross-Section 5-Slot Bridge Matrix (Archetype 0/1/2 vs H_A, H_B, P, B, A, Z)
    target_secs = ["H_A", "H_B", "P", "B", "A", "Z"]
    sec_vecs = {s: _vec(sec_words[s]) for s in target_secs if sec_words[s]}
    bridge_matrix = {}
    for a in arch_names:
        bridge_matrix[a] = {s: round(_cos(arch_vecs[a], sv), 4) for s, sv in sec_vecs.items()}

    # 2. Project all Herbal folios (n>=4 lines) onto the K=3 Quire-20 Recipe Archetypes
    # Measure split-half (odd lines vs even lines) stability of each Herbal folio's closest archetype & continuous scores!
    herbal_assignments = {"H_A": Counter(), "H_B": Counter()}
    odd_scores_by_a = {a: [] for a in arch_names}
    even_scores_by_a = {a: [] for a in arch_names}
    split_half_agree = 0
    n_h_tested = 0
    hb_odd_a, hb_even_a = {a: [] for a in arch_names}, {a: [] for a in arch_names}
    ha_odd_a, ha_even_a = {a: [] for a in arch_names}, {a: [] for a in arch_names}

    for f, lns in sorted(herbal_folio_lines.items()):
        if len(lns) < 4:
            continue
        lang = herbal_folio_lang[f]
        if lang not in ("A", "B"):
            continue
        all_ws = [w for seq in lns for w in seq]
        odd_ws = [w for seq in lns[0::2] for w in seq]
        even_ws = [w for seq in lns[1::2] for w in seq]
        v_all, v_o, v_e = _vec(all_ws), _vec(odd_ws), _vec(even_ws)

        # Center against mean of archetypes so we measure relative archetype preference
        mean_arch = np.mean([arch_vecs[a] for a in arch_names], axis=0)
        sc_all = {a: _cos(v_all - mean_arch, arch_vecs[a] - mean_arch) for a in arch_names}
        sc_o = {a: _cos(v_o - mean_arch, arch_vecs[a] - mean_arch) for a in arch_names}
        sc_e = {a: _cos(v_e - mean_arch, arch_vecs[a] - mean_arch) for a in arch_names}

        best_all = max(arch_names, key=lambda a: sc_all[a])
        best_o = max(arch_names, key=lambda a: sc_o[a])
        best_e = max(arch_names, key=lambda a: sc_e[a])
        herbal_assignments[f"H_{lang}"][best_all] += 1
        n_h_tested += 1
        split_half_agree += int(best_o == best_e)
        for a in arch_names:
            odd_scores_by_a[a].append(sc_o[a])
            even_scores_by_a[a].append(sc_e[a])
            if lang == "B":
                hb_odd_a[a].append(sc_o[a])
                hb_even_a[a].append(sc_e[a])
            else:
                ha_odd_a[a].append(sc_o[a])
                ha_even_a[a].append(sc_e[a])

    # Split-half Spearman reliability of Herbal folio -> Quire-20 archetype affinity (All, H_A, H_B)
    rel_all = {a: {"r": round(float(spearmanr(odd_scores_by_a[a], even_scores_by_a[a])[0]), 4), "p": float(spearmanr(odd_scores_by_a[a], even_scores_by_a[a])[1])} for a in arch_names}
    rel_ha = {a: {"r": round(float(spearmanr(ha_odd_a[a], ha_even_a[a])[0]), 4), "p": float(spearmanr(ha_odd_a[a], ha_even_a[a])[1])} for a in arch_names}
    rel_hb = {a: {"r": round(float(spearmanr(hb_odd_a[a], hb_even_a[a])[0]), 4), "p": float(spearmanr(hb_odd_a[a], hb_even_a[a])[1])} for a in arch_names}

    out = {
        "experiment": "Exp319_Herbal_128Folios_To_Quire20_Recipe_Archetypes_Matching",
        "n_herbal_folios_tested": n_h_tested,
        "cross_section_5slot_bridge_cosine": bridge_matrix,
        "herbal_archetype_assignments": {k: dict(v) for k, v in herbal_assignments.items()},
        "split_half_archetype_agreement_pct": round(100.0 * split_half_agree / max(1, n_h_tested), 2),
        "split_half_affinity_reliability_all_herbal": rel_all,
        "split_half_affinity_reliability_herbal_A": rel_ha,
        "split_half_affinity_reliability_herbal_B": rel_hb,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp319 DONE -> {OUT_JSON.name}")
    print("  Cross-Section 5-Slot Bridge Cosine (Quire-20 Archetypes vs MS 408 Sections):")
    for a, row in bridge_matrix.items():
        print(f"    {a}: " + " | ".join(f"{s}={v:.3f}" for s, v in row.items()))
    print(f"  Herbal Assignments (n={n_h_tested}): H_A={dict(herbal_assignments['H_A'])} | H_B={dict(herbal_assignments['H_B'])}")
    print(f"  Within-Folio Split-Half Archetype Agreement: {out['split_half_archetype_agreement_pct']}% (chance=33.3%)")
    print("  Split-Half Reliability (All Herbal):", {a: f"r={v['r']:+.3f} (p={v['p']:.2e})" for a, v in rel_all.items()})
    print("  Split-Half Reliability (Herbal-B):  ", {a: f"r={v['r']:+.3f} (p={v['p']:.2e})" for a, v in rel_hb.items()})
    return out


if __name__ == "__main__":
    run_exp319()
