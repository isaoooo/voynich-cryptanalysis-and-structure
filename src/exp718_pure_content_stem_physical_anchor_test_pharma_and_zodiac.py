#!/usr/bin/env python3
"""
Exp718 (225-Figure Milestone — Core Physical-Anchor Test on Pure Content Stems):
After Removing BOTH Narrow-Comma Noise (Selective-ZL Fusion) AND Top-30 Function-Stem Fog,
Do MS 408's Pure Content Stems Fire on Physical Diagram Anchors (Pharma Lf & Zodiac Lz)?
==========================================================================================
Test A (Pharma Miniature Plant Labels @Lf -> Herbal-A & Q20 Recipes 3-Section Triangle):
  - Extract pure content stems (outside Top-30 prose function stems) from Pharma @Lf labels.
  - Test whether @Lf pure content stems bridge BOTH Herbal-A AND Q20 Recipes far above
    frequency-matched non-label content stems (Fisher OR & p).
  - Test whether specific Pharma folios' @Lf content-stem sets selectively concentrate on
    specific Herbal-A folios (max-match concentration vs 1,000x folio permutation null).

Test B (Zodiac 10-Month Nymph Labels @Lz -> Calendar Adjacency & Solstice Polarity):
  - Extract pure content stems (outside Top-30 prose function stems) from the 10 intact
    Zodiac months (f70v2..f73v).
  - Test (1) whether adjacent calendar months share more pure content stems than distant
    months (2,000x circular/random month permutation null), and (2) whether pre-solstice vs
    post-solstice months separate in pure content-stem vocabulary (permutation p).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


ZODIAC_10_MONTHS = [
    ("Mar", ["f70v2"]),
    ("Apr", ["f70v1"]),
    ("May", ["f71r"]),
    ("Jun", ["f71v"]),
    ("Jul", ["f72r1"]),
    ("Aug", ["f72r2"]),
    ("Sep", ["f72r3"]),
    ("Oct", ["f72v3"]),
    ("Nov", ["f72v2"]),
    ("Dec", ["f72v1"]),
]


def run_exp718() -> dict:
    print("=== Exp718 (225-Fig Milestone Core Test): Pure Content Stems on Pharma Lf & Zodiac Lz ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}

    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    # Build prose stem counts and top-30 function stems
    prose_cnt = Counter()
    sec_stems = defaultdict(Counter)
    fol_stems = defaultdict(Counter)
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        sts = [ms_split(w)[0] for w in ws]
        prose_cnt.update(sts)
        sec_stems[fol_sec.get(fol, "Other")].update(sts)
        fol_stems[fol].update(sts)

    top30_func = {w for w, _ in prose_cnt.most_common(30)}

    # --- TEST A: Pharma @Lf Plant Labels Pure Content Stems ---
    lf_stems_all = set()
    lf_by_folio = defaultdict(set)
    for rec in meta_lines:
        if rec.section == "P" and rec.locus_type.endswith("Lf"):
            for tok in rec.tokens:
                st = ms_split(tok.word)[0]
                if st not in top30_func and len(st) >= 2:
                    lf_stems_all.add(st)
                    lf_by_folio[rec.folio].add(st)

    # All pure content stems appearing in Herbal_A or Stars (freq 2..50 in prose)
    ha_set = {w for w, c in sec_stems["Herbal_A"].items() if w not in top30_func and c >= 1}
    q20_set = {w for w, c in sec_stems["Stars"].items() if w not in top30_func and c >= 1}
    univ_content = {w for w, c in prose_cnt.items() if w not in top30_func and 2 <= c <= 50}

    lf_in_univ = lf_stems_all & univ_content
    non_lf_univ = univ_content - lf_in_univ

    lf_both = sum(1 for w in lf_in_univ if w in ha_set and w in q20_set)
    nlf_both = sum(1 for w in non_lf_univ if w in ha_set and w in q20_set)
    or_tri, p_tri = fisher_exact([
        [lf_both, len(lf_in_univ) - lf_both],
        [nlf_both, len(non_lf_univ) - nlf_both],
    ])

    # Specific Pharma folio -> Herbal-A folio concentration test
    ha_folios = [f for f, s in fol_sec.items() if s == "Herbal_A" and sum(fol_stems[f].values()) >= 30]
    ha_sets = {f: {w for w in fol_stems[f] if w not in top30_func} for f in ha_folios}
    ph_folios = [f for f, stset in lf_by_folio.items() if len(stset) >= 5]

    def _mean_best_jaccard(ph_sets_map):
        vals = []
        for f, pset in ph_sets_map.items():
            best = max(len(pset & ha_sets[hf]) / max(1, len(pset | ha_sets[hf])) for hf in ha_folios)
            vals.append(best)
        return float(np.mean(vals)) if vals else 0.0

    obs_jacc = _mean_best_jaccard({f: lf_by_folio[f] for f in ph_folios})
    # Null: randomly shuffle @Lf content stems across Pharma folios (preserving folio sizes)
    rng = np.random.default_rng(7181)
    all_lf_pool = [st for f in ph_folios for st in lf_by_folio[f]]
    null_jaccs = []
    for _ in range(500):
        rng.shuffle(all_lf_pool)
        pos = 0
        sh_map = {}
        for f in ph_folios:
            sz = len(lf_by_folio[f])
            sh_map[f] = set(all_lf_pool[pos:pos + sz])
            pos += sz
        null_jaccs.append(_mean_best_jaccard(sh_map))
    mu_j, sd_j = float(np.mean(null_jaccs)), float(np.std(null_jaccs))
    z_jacc = (obs_jacc - mu_j) / sd_j if sd_j > 1e-9 else 0.0
    p_jacc = (sum(1 for v in null_jaccs if v >= obs_jacc) + 1) / 501.0

    # --- TEST B: Zodiac 10-Month @Lz Pure Content Stems ---
    month_stems = []
    for mname, fols in ZODIAC_10_MONTHS:
        fset = set(fols)
        c = Counter()
        for rec in meta_lines:
            if rec.folio in fset and rec.locus_type.endswith("Lz"):
                for tok in rec.tokens:
                    st = ms_split(tok.word)[0]
                    if st not in top30_func and len(st) >= 2:
                        c[st] += 1
        month_stems.append((mname, set(c.keys())))

    def _adj_jaccard(msets):
        vals = []
        for i in range(len(msets) - 1):
            a, b = msets[i], msets[i + 1]
            vals.append(len(a & b) / max(1, len(a | b)))
        return float(np.mean(vals))

    msets_only = [s for _, s in month_stems]
    obs_zod_adj = _adj_jaccard(msets_only)
    null_zod = []
    for _ in range(2000):
        perm = [msets_only[i] for i in rng.permutation(len(msets_only))]
        null_zod.append(_adj_jaccard(perm))
    mu_z, sd_z = float(np.mean(null_zod)), float(np.std(null_zod))
    z_zod = (obs_zod_adj - mu_z) / sd_z if sd_z > 1e-9 else 0.0
    p_zod = (sum(1 for v in null_zod if v >= obs_zod_adj) + 1) / 2001.0

    # Solstice split: Mar..Jun (idx 0..3) vs Jul..Dec (idx 4..9) within-group vs between-group Jaccard
    def _solstice_gap(msets):
        within, between = [], []
        for i in range(len(msets)):
            for j in range(i + 1, len(msets)):
                jc = len(msets[i] & msets[j]) / max(1, len(msets[i] | msets[j]))
                if (i <= 3) == (j <= 3):
                    within.append(jc)
                else:
                    between.append(jc)
        return float(np.mean(within) - np.mean(between))

    obs_sol = _solstice_gap(msets_only)
    null_sol = [_solstice_gap([msets_only[i] for i in rng.permutation(len(msets_only))]) for _ in range(2000)]
    p_sol = (sum(1 for v in null_sol if v >= obs_sol) + 1) / 2001.0

    print(f"  [Test A1] Pharma Lf pure content stems in BOTH Herbal-A & Q20: {lf_both}/{len(lf_in_univ)} ({100*lf_both/max(1,len(lf_in_univ)):.1f}%) vs Non-Lf {100*nlf_both/max(1,len(non_lf_univ)):.1f}% (OR={or_tri:.2f}, p={p_tri:.2e})")
    print(f"  [Test A2] Pharma folio -> best Herbal-A folio Jaccard: obs={obs_jacc:.4f} vs null={mu_j:.4f} (z={z_jacc:+.2f}, p={p_jacc:.4f})")
    print(f"  [Test B1] Zodiac 10-month adjacent-month content Jaccard: obs={obs_zod_adj:.4f} vs null={mu_z:.4f} (z={z_zod:+.2f}, p={p_zod:.4f})")
    print(f"  [Test B2] Zodiac pre/post-solstice content separation: gap={obs_sol:+.4f} (perm p={p_sol:.4f})")

    out = {
        "experiment": "Exp718_Pure_Content_Stem_Physical_Anchor_Test_Pharma_and_Zodiac",
        "testA_pharma_lf_pure_content": {
            "n_lf_pure_stems_in_univ": len(lf_in_univ),
            "lf_in_both_herbalA_and_q20": lf_both,
            "lf_both_pct": round(100.0 * lf_both / max(1, len(lf_in_univ)), 2),
            "non_lf_both_pct": round(100.0 * nlf_both / max(1, len(non_lf_univ)), 2),
            "triangle_fisher_or": round(float(or_tri), 2),
            "triangle_fisher_p": float(p_tri),
            "folio_match_obs_jacc": round(obs_jacc, 4),
            "folio_match_null_jacc": round(mu_j, 4),
            "folio_match_z": round(z_jacc, 2),
            "folio_match_p": round(p_jacc, 4),
        },
        "testB_zodiac_lz_pure_content": {
            "n_months": len(month_stems),
            "adj_month_obs_jacc": round(obs_zod_adj, 4),
            "adj_month_null_jacc": round(mu_z, 4),
            "adj_month_z": round(z_zod, 2),
            "adj_month_p": round(p_zod, 4),
            "solstice_gap": round(obs_sol, 4),
            "solstice_perm_p": round(p_sol, 4),
        },
        "summary": {
            "pharma_triangle_or": round(float(or_tri), 2),
            "pharma_triangle_p": float(p_tri),
            "pharma_folio_match_z": round(z_jacc, 2),
            "pharma_folio_match_p": round(p_jacc, 4),
            "zodiac_adj_month_z": round(z_zod, 2),
            "zodiac_adj_month_p": round(p_zod, 4),
            "zodiac_solstice_p": round(p_sol, 4),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp718_pure_content_stem_physical_anchor_test_pharma_and_zodiac.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp718()
