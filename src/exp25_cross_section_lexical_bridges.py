#!/usr/bin/env python3
"""
Experiment 25 (Phase 2 — Idea 3): Cross-Section Lexical Bridge Mapping (`Herbal <-> Pharma <-> Recipes`),
Archival Botanical Twin Verification (`ZL3b-n.txt`), and Dissection of Herbal-B Sub-Modules.

Investigates three concrete cross-section questions raised by `exp22B`:
  25A. Dissecting Unsupervised Sub-Clusters in `Herbal-B` & `Herbal-A/Pharma`:
       1. In `exp22B`, Currier-B Herbal folios split into two distinct lexical modules (`kchdy/ykar` vs.
          `ytedy/qokeody`). Here we test whether those two modules reflect Quire (`$Q`), Davis Scribe (`$H`),
          or Codex Position (Early Quires 3–7 vs. Late Quire 17 `f94–f95`).
       2. Identifies the exact `18` `Herbal-A` folios that clustered with `16/16` `Pharmaceutical` folios
          in `exp22B` and tests their quire/codex distribution.

  25B. Archival Botanical Cross-Reference Test (`Herbal Plant <-> Pharmaceutical Root/Jar Row`):
       Extracts all historical botanical plant-matching annotations in `ZL3b-n.txt` (`# Same plant as f102r2...`
       by Petersen, First Study Group, Landini, and Stolfi) and tests via 2,000x permutation whether
       visually matched `(Herbal, Pharma)` folio pairs share significantly more peeled core stems / rare
       words than non-matched `(Herbal, Pharma)` pairs of the exact same Currier dialect!

  25C. Cross-Section Rare Core-Stem Sharing (`Herbal <-> Pharma`, `Herbal <-> Recipes`, `Herbal <-> Balneo`):
       Strictly within Currier A and within Currier B (so dialect differences cannot confound sharing!),
       measures excess rare-stem (`2 <= dialect_freq <= 25`) Jaccard/overlap across thematic sections
       on both raw words and `exp23` peeled core stems.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp22_header_anatomy_and_topic_networks import evaluate_blind_topic_clustering, normalized_mutual_information
from exp23_canonical_stem_peeling_and_reanalysis import extract_ms408_lines_with_gaps, learn_unsupervised_commutation_peeler


def extract_archival_botanical_crossrefs(zl_path: Path, valid_folios: set[str]):
    """
    Parses `# Same plant as f...` paleographic/botanical annotations in `ZL3b-n.txt`
    and resolves target folio prefixes (e.g. `f89v` -> `f89v1, f89v2`) to exact valid folios.
    """
    raw = zl_path.read_text(encoding="utf-8", errors="replace")
    cur_f = None
    pairs = set()
    notes_log = []
    for ln in raw.splitlines():
        m = re.match(r"^<(f\d+[rv]\d?)>", ln)
        if m and "." not in ln[:12]:
            cur_f = m.group(1)
        if cur_f and "same plant as" in ln.lower():
            refs = re.findall(r"f\d+[rv]\d?", ln.lower())
            for rf in refs:
                if rf == cur_f:
                    continue
                matched_targets = [vf for vf in sorted(valid_folios) if vf == rf or vf.startswith(rf)]
                for tf in matched_targets:
                    if cur_f in valid_folios and cur_f != tf:
                        a, b = sorted((cur_f, tf))
                        pairs.add((a, b))
                        notes_log.append({"source": cur_f, "target": tf, "note": ln.strip()[:100]})
    return sorted(pairs), notes_log


def run_exp25():
    print("\n=== EXP 25: CROSS-SECTION LEXICAL BRIDGES, BOTANICAL TWINS & HERBAL-B SUB-MODULES ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = extract_ms408_lines_with_gaps()
    _, peel_stem, _ = learn_unsupervised_commutation_peeler([(f, isp, pg, ws) for f, isp, _, pg, ws in ms_lines])

    fol_raw_words = defaultdict(list)
    fol_peeled_stems = defaultdict(list)
    for fol, isp, _, pg, ws in ms_lines:
        L = len(ws)
        for idx, w in enumerate(ws):
            fol_raw_words[fol].append(w)
            fol_peeled_stems[fol].append(peel_stem(w, isp and idx == 0, (idx == L - 1) or (idx in pg)))

    # Also collect `@L` label peeled stems per folio
    fol_label_stems = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "L":
            for t in ln.tokens:
                fol_label_stems[ln.folio].append(peel_stem(t.word, False, False))

    valid_p_fols = [f for f in sorted(fol_raw_words) if len(fol_raw_words[f]) >= 25]

    # ---------- 25A: Dissecting Herbal-B Sub-Modules & Pharma-Affiliated Herbal-A Folios ----------
    herbal_b_fols = [f for f in valid_p_fols if fmeta.get(f, {}).get("L") == "B" and fmeta.get(f, {}).get("I") == "H"]
    fc_hb = Counter(w for f in herbal_b_fols for w in fol_raw_words[f])
    vocab_hb = sorted([w for w, c in fc_hb.items() if 5 <= c <= 60 and len(w) >= 3])

    # Run 2-way spectral k-means strictly inside `Herbal-B` (`n = 32` folios)
    from exp22_header_anatomy_and_topic_networks import deterministic_spectral_kmeans
    import math
    N_hb, V_hb = len(herbal_b_fols), len(vocab_hb)
    w2i_hb = {w: i for i, w in enumerate(vocab_hb)}
    tf_hb = np.zeros((N_hb, V_hb), dtype=np.float64)
    df_hb = np.zeros(V_hb, dtype=np.float64)
    for fi, fol in enumerate(herbal_b_fols):
        cnt = Counter(fol_raw_words[fol])
        tot = len(fol_raw_words[fol])
        for w, c in cnt.items():
            if w in w2i_hb:
                j = w2i_hb[w]
                tf_hb[fi, j] = (1.0 + math.log(c)) / tot
                df_hb[j] += 1.0
    tfidf_hb = tf_hb * (np.log((N_hb + 1.0) / (df_hb + 1.0)) + 1.0)
    tfidf_hb /= np.linalg.norm(tfidf_hb, axis=1, keepdims=True) + 1e-12
    hb_labels, _ = deterministic_spectral_kmeans(tfidf_hb, k=2, seed=251)

    hb_quires = [fmeta[f].get("Q", "?") for f in herbal_b_fols]
    hb_scribes = [fmeta[f].get("H", "?") for f in herbal_b_fols]
    hb_is_late = ["Late_Q15_17" if int(re.match(r"^f(\d+)", f).group(1)) >= 60 else "Early_Q3_8" for f in herbal_b_fols]

    nmi_hb_quire = normalized_mutual_information(hb_quires, hb_labels)
    nmi_hb_scribe = normalized_mutual_information(hb_scribes, hb_labels)
    nmi_hb_pos = normalized_mutual_information(hb_is_late, hb_labels)

    hb_mod_breakdown = []
    g_mean_hb = tfidf_hb.mean(axis=0)
    for cl in (0, 1):
        ix = [i for i, l in enumerate(hb_labels) if l == cl]
        fls = [herbal_b_fols[i] for i in ix]
        top_ix = np.argsort(-(tfidf_hb[ix].mean(axis=0) - g_mean_hb))[:6]
        hb_mod_breakdown.append({
            "module_id": cl,
            "n_folios": len(fls),
            "folios": fls,
            "scribe_counts": dict(Counter(hb_scribes[i] for i in ix)),
            "quire_counts": dict(Counter(hb_quires[i] for i in ix)),
            "top_words": [vocab_hb[int(j)] for j in top_ix],
        })

    # Inspect the Currier-A `Herbal vs Pharma` cluster (`k=2`) to see which Herbal-A folios join `16/16` Pharma!
    fols_A = [f for f in valid_p_fols if fmeta.get(f, {}).get("L") == "A" and fmeta.get(f, {}).get("I") in ("H", "P")]
    fc_A = Counter(w for f in fols_A for w in fol_raw_words[f])
    vocab_A = sorted([w for w, c in fc_A.items() if 8 <= c <= 90 and len(w) >= 3])
    N_a, V_a = len(fols_A), len(vocab_A)
    w2i_a = {w: i for i, w in enumerate(vocab_A)}
    tf_a = np.zeros((N_a, V_a), dtype=np.float64)
    df_a = np.zeros(V_a, dtype=np.float64)
    for fi, fol in enumerate(fols_A):
        cnt = Counter(fol_raw_words[fol])
        tot = len(fol_raw_words[fol])
        for w, c in cnt.items():
            if w in w2i_a:
                j = w2i_a[w]
                tf_a[fi, j] = (1.0 + math.log(c)) / tot
                df_a[j] += 1.0
    tfidf_a = tf_a * (np.log((N_a + 1.0) / (df_a + 1.0)) + 1.0)
    tfidf_a /= np.linalg.norm(tfidf_a, axis=1, keepdims=True) + 1e-12
    a_labels, _ = deterministic_spectral_kmeans(tfidf_a, k=2, seed=223)
    # Identify which cluster holds Pharma (`$I == 'P'`)
    pharma_cl = Counter(a_labels[i] for i, f in enumerate(fols_A) if fmeta[f].get("I") == "P").most_common(1)[0][0]
    herbal_in_pharma_cl = [fols_A[i] for i, cl in enumerate(a_labels) if cl == pharma_cl and fmeta[fols_A[i]].get("I") == "H"]
    herbal_not_pharma_cl = [fols_A[i] for i, cl in enumerate(a_labels) if cl != pharma_cl and fmeta[fols_A[i]].get("I") == "H"]
    late_in_ph = sum(int(re.match(r"^f(\d+)", f).group(1)) >= 87 for f in herbal_in_pharma_cl)
    late_out_ph = sum(int(re.match(r"^f(\d+)", f).group(1)) >= 87 for f in herbal_not_pharma_cl)
    _, p_late_herbal_pharma = fisher_exact([
        [late_in_ph, len(herbal_in_pharma_cl) - late_in_ph],
        [late_out_ph, len(herbal_not_pharma_cl) - late_out_ph],
    ])

    # ---------- 25B: Archival Botanical Twin Cross-Reference Test (`# Same plant as ...`) ----------
    xref_pairs, xref_notes = extract_archival_botanical_crossrefs(ROOT / "data/ZL3b-n.txt", set(valid_p_fols))
    same_dialect_xrefs = [
        (a, b) for a, b in xref_pairs
        if fmeta.get(a, {}).get("L") == fmeta.get(b, {}).get("L") and fmeta.get(a, {}).get("L") in ("A", "B")
    ]

    # Build rare/medium peeled-stem sets (`2 <= freq <= 40`) per folio
    global_peeled_fc = Counter(s for f in valid_p_fols for s in fol_peeled_stems[f])
    rare_peeled_sets = {
        f: {s for s in fol_peeled_stems[f] if 2 <= global_peeled_fc[s] <= 40 and len(s) >= 3}
        for f in valid_p_fols
    }

    def jaccard(sa: set, sb: set) -> float:
        u = len(sa | sb)
        return (len(sa & sb) / u) if u > 0 else 0.0

    # Compare botanically cross-referenced `(Herbal-A, Pharma/Late-Herbal-A)` pairs against all other same-dialect `(Herbal, Pharma)` pairs!
    obs_xref_jacc = float(np.mean([jaccard(rare_peeled_sets[a], rare_peeled_sets[b]) for a, b in same_dialect_xrefs]))
    herbal_A_all = [f for f in valid_p_fols if fmeta[f].get("L") == "A" and fmeta[f].get("I") == "H"]
    pharma_A_all = [f for f in valid_p_fols if fmeta[f].get("L") == "A" and fmeta[f].get("I") == "P"]
    xref_set = set(same_dialect_xrefs)
    unmatched_hp_jacc = [
        jaccard(rare_peeled_sets[h], rare_peeled_sets[p])
        for h in herbal_A_all
        for p in pharma_A_all
        if tuple(sorted((h, p))) not in xref_set
    ]
    rng = np.random.default_rng(252)
    all_hp_pool = [jaccard(rare_peeled_sets[h], rare_peeled_sets[p]) for h in herbal_A_all for p in pharma_A_all]
    k_xr = len(same_dialect_xrefs)
    null_xr = np.array([
        float(np.mean(rng.choice(all_hp_pool, size=k_xr, replace=False))) for _ in range(2000)
    ])
    p_xref = float((1 + int(np.sum(null_xr >= obs_xref_jacc - 1e-12))) / 2001.0)

    # ---------- 25C: Cross-Section Rare Core-Stem Bridge Matrix (Within Dialect!) ----------
    # Within Currier A: Herbal-A (@P) <-> Pharma-A (@P) AND Herbal-A (@P) <-> Pharma-A (@L jar/plant labels)
    fc_peel_A = Counter(s for f in valid_p_fols if fmeta[f].get("L") == "A" for s in fol_peeled_stems[f])
    rare_A = {s for s, c in fc_peel_A.items() if 2 <= c <= 25 and len(s) >= 3}
    ha_stems = {s for f in herbal_A_all for s in fol_peeled_stems[f] if s in rare_A}
    pa_stems = {s for f in pharma_A_all for s in fol_peeled_stems[f] if s in rare_A}
    pa_lbl_stems = {s for f in pharma_A_all for s in fol_label_stems[f] if len(s) >= 3}
    shared_ha_pa_prose = sorted(ha_stems & pa_stems)
    shared_ha_pa_labels = sorted({s for f in herbal_A_all for s in fol_peeled_stems[f]} & pa_lbl_stems & rare_A)

    # Within Currier B: Mean pairwise folio rare-stem Jaccard between `Herbal-B` and `Balneo` vs `Starred Recipes`!
    fc_peel_B = Counter(s for f in valid_p_fols if fmeta[f].get("L") == "B" for s in fol_peeled_stems[f])
    rare_B_sets = {
        f: {s for s in fol_peeled_stems[f] if 2 <= fc_peel_B[s] <= 25 and len(s) >= 3}
        for f in valid_p_fols if fmeta[f].get("L") == "B"
    }
    balneo_B = [f for f in valid_p_fols if fmeta[f].get("L") == "B" and fmeta[f].get("I") == "B"]
    recipes_B = [f for f in valid_p_fols if fmeta[f].get("L") == "B" and fmeta[f].get("I") == "S"]

    hb_to_recipes_jacc = float(np.mean([jaccard(rare_B_sets[h], rare_B_sets[r]) for h in herbal_b_fols for r in recipes_B]))
    hb_to_balneo_jacc = float(np.mean([jaccard(rare_B_sets[h], rare_B_sets[b]) for h in herbal_b_fols for b in balneo_B]))
    balneo_to_recipes_jacc = float(np.mean([jaccard(rare_B_sets[b], rare_B_sets[r]) for b in balneo_B for r in recipes_B]))

    # Permutation test: does `Herbal-B` share significantly MORE rare peeled stems with `Starred Recipes` than with `Balneo`?
    comb_br = balneo_B + recipes_B
    obs_diff_rec_minus_bal = hb_to_recipes_jacc - hb_to_balneo_jacc
    null_diffs = np.empty(2000, dtype=np.float64)
    n_bal = len(balneo_B)
    for r in range(2000):
        perm = rng.permutation(len(comb_br))
        b_sub = [comb_br[i] for i in perm[:n_bal]]
        r_sub = [comb_br[i] for i in perm[n_bal:]]
        jb = float(np.mean([jaccard(rare_B_sets[h], rare_B_sets[b]) for h in herbal_b_fols for b in b_sub]))
        jr = float(np.mean([jaccard(rare_B_sets[h], rare_B_sets[rc]) for h in herbal_b_fols for rc in r_sub]))
        null_diffs[r] = jr - jb
    p_rec_gt_bal = float((1 + int(np.sum(null_diffs >= obs_diff_rec_minus_bal - 1e-12))) / 2001.0)

    print(
        f"  [25A] Herbal-B 2-Module Split (n={N_hb}): NMI with Scribe={nmi_hb_scribe:.3f}, Quire={nmi_hb_quire:.3f}, Early/Late={nmi_hb_pos:.3f}\n"
        f"        Pharma-Clustered Herbal-A Folios (n={len(herbal_in_pharma_cl)}): {late_in_ph}/{len(herbal_in_pharma_cl)} are Late Quires O/Q (f87-f96) vs {late_out_ph}/{len(herbal_not_pharma_cl)} elsewhere (Fisher p={p_late_herbal_pharma:.2e})"
    )
    print(
        f"  [25B] Archival Botanical Twin Cross-Refs (`# Same plant as...`, n={k_xr} same-dialect pairs): "
        f"Rare Peeled-Stem Jaccard={100*obs_xref_jacc:.3f}% vs Unmatched Herbal-Pharma={100*float(np.mean(unmatched_hp_jacc)):.3f}% (perm p={p_xref:.4f})"
    )
    print(
        f"  [25C] Currier-B Rare Core-Stem Bridges: Herbal-B <-> Starred Recipes={100*hb_to_recipes_jacc:.3f}% vs "
        f"Herbal-B <-> Balneo={100*hb_to_balneo_jacc:.3f}% (diff={100*obs_diff_rec_minus_bal:+.3f}%, perm p={p_rec_gt_bal:.4f}); "
        f"Currier-A Rare Stems Shared Herbal<->Pharma Prose={len(shared_ha_pa_prose)}, <->Pharma @L={len(shared_ha_pa_labels)}"
    )

    out = {
        "25A_subcluster_confounder_dissection": {
            "Herbal_B_two_modules": {
                "n_folios": N_hb,
                "nmi_with_davis_scribe_H": round(nmi_hb_scribe, 4),
                "nmi_with_quire_Q": round(nmi_hb_quire, 4),
                "nmi_with_early_vs_late_codex": round(nmi_hb_pos, 4),
                "modules": hb_mod_breakdown,
            },
            "Pharma_clustered_Herbal_A_folios": {
                "n_herbal_a_in_pharma_cluster": len(herbal_in_pharma_cl),
                "folios": herbal_in_pharma_cl,
                "n_late_quires_f87_to_f96_in_cluster": int(late_in_ph),
                "n_late_quires_f87_to_f96_outside_cluster": int(late_out_ph),
                "fisher_p_late_codex_enrichment": float(p_late_herbal_pharma),
            },
        },
        "25B_archival_botanical_twin_test": {
            "n_same_dialect_botanical_pairs": k_xr,
            "pairs": [list(x) for x in same_dialect_xrefs],
            "obs_rare_peeled_stem_jaccard_pct": round(100.0 * obs_xref_jacc, 4),
            "unmatched_herbal_pharma_jaccard_pct": round(100.0 * float(np.mean(unmatched_hp_jacc)), 4),
            "perm_p": round(p_xref, 5),
            "sample_archival_notes": xref_notes[:10],
        },
        "25C_cross_section_rare_stem_bridges": {
            "Currier_A_Herbal_to_Pharma": {
                "n_rare_peeled_stems_shared_prose": len(shared_ha_pa_prose),
                "sample_shared_prose_stems": shared_ha_pa_prose[:15],
                "n_rare_peeled_stems_shared_with_pharma_L_labels": len(shared_ha_pa_labels),
                "shared_label_stems": shared_ha_pa_labels[:15],
            },
            "Currier_B_Herbal_to_Recipes_vs_Balneo": {
                "herbal_b_to_recipes_rare_jaccard_pct": round(100.0 * hb_to_recipes_jacc, 4),
                "herbal_b_to_balneo_rare_jaccard_pct": round(100.0 * hb_to_balneo_jacc, 4),
                "balneo_to_recipes_rare_jaccard_pct": round(100.0 * balneo_to_recipes_jacc, 4),
                "perm_p_herbal_closer_to_recipes_than_balneo": round(p_rec_gt_bal, 5),
            },
        },
    }
    (ROOT / "results/exp25_lexical_bridges.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp25()
