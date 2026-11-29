#!/usr/bin/env python3
"""
Experiment 61: Pharmaceutical Container (`@Lc`) vs. Plant-Part (`@Lf`) Multimodal Scan,
Row-Recipe Co-Occurrence & Out-of-Sample Role Prediction (`AI1` #1 Top Priority, `AI2` #3).

Investigates Section `$I=P` (`16` Pharmaceutical folios `f88r..f102v1` + `15` horizontal scan
tiers across the `5` non-foldout single-leaf `$F=a/b` Pharmaceutical scans in
`data/ms408_folio_visual_descriptors.json`):

  61A. **Row- & Folio-Specific `@Lf` / `@Lc` -> `@P` Recipe Stem Co-Occurrence Test**:
       In `exp56B`, `59.8%` of `@Lf` plant-part peeled stems appeared somewhere in MS 408 `@P`
       prose vs. `16.7%` of `@Lc` jar stems (`p = 4.19e-5`). Here we test `AI1`'s #1 question:
       Do a Pharmaceutical folio's `@Lf` plant-part labels recur **preferentially inside the
       `@P` recipe prose of THAT SAME folio / adjacent row**, OR across the shared `$I=P`
       Pharmaceutical register as a whole (`2,500x` cross-folio label-to-prose permutations)?
       Also maps which `@P` line slots (`Line-1 w_0`, `Slot 0..4`, `L-1`) host `@Lf` stems.

  61B. **Scan-Verified Apothecary Jar Paint & Root-Dominant vs. Green-Leafy Tier Morphology**:
       Across the `15` objective horizontal row tiers of `f88r, f99r, f99v, f100r, f100v`:
         - Compares left-margin `jar_red_pct` on tiers carrying explicit `@Lc` container labels
           (`n = 11` tiers) vs. unlabelled-jar tiers (`n = 4` tiers).
         - Compares `@Lf` plant-part label morphology between **Root-Dominant Scan Tiers**
           (`green / (green + root_umber) < 0.25`) and **Green-Leafy Scan Tiers** (`>= 0.25`),
           plus Zandbergen's archival `# labelled roots` (`f88r`) vs. `# small, complete plants`
           (`f89r2 + f89v2`) with Benjamini-Hochberg FDR adjustment across tested features.

  61C. **Leave-One-Folio-Out (`LOFO`) Out-of-Sample `@Lc` Jar vs. `@Lf` Plant Role Prediction**:
       Evaluates a zero-leakage `LOFO` L2 linear classifier across all `16` `$I=P` folios to test
       whether pure word-internal morphology predicts unseen-folio Container (`@Lc`) vs.
       Plant-Part (`@Lf`) labels (`CV AUROC` + `2,500x` label-permutation `p`-value).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import clean_ivtff_text, parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)


def _extract_pharma_folios_and_rows() -> list[dict]:
    """Parses all 16 `$I=P` Pharmaceutical folios into ordered `@Lc`, `@Lf`, and `@P` row blocks."""
    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    raw = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace")
    pharma_fols = [f for f, m in fmeta.items() if m.get("I") == "P"]

    folio_records = []
    for fol in pharma_fols:
        s = raw.find(f"<{fol}>")
        if s < 0:
            continue
        m_end = re.search(r"\n<f\d+[rv]\d?>", raw[s + 5:])
        e = (s + 5 + m_end.start()) if m_end else len(raw)
        blk = raw[s:e]

        lc_words, lf_words, p_lines = [], [], []
        tiers = []
        cur_tier = {"lc": [], "lf": [], "p_lines": []}

        for ln in blk.splitlines():
            m = re.match(rf"^<{fol}\.([^,>]+),([^>]+)>\s*(.*)$", ln)
            if not m:
                continue
            _, ltag, body = m.groups()
            ws_u, _, _ = clean_ivtff_text(body)
            ws = [w for w, u in ws_u if not u]
            if not ws:
                continue
            if "Lc" in ltag:
                if cur_tier["p_lines"] or (cur_tier["lc"] and cur_tier["lf"]):
                    tiers.append(cur_tier)
                    cur_tier = {"lc": [], "lf": [], "p_lines": []}
                cur_tier["lc"].extend(ws)
                lc_words.extend(ws)
            elif "Lf" in ltag:
                if cur_tier["p_lines"]:
                    tiers.append(cur_tier)
                    cur_tier = {"lc": [], "lf": [], "p_lines": []}
                cur_tier["lf"].extend(ws)
                lf_words.extend(ws)
            elif "P" in ltag:
                cur_tier["p_lines"].append((ltag.startswith("@P"), ws))
                p_lines.append((ltag.startswith("@P"), ws))
        if cur_tier["lc"] or cur_tier["lf"] or cur_tier["p_lines"]:
            tiers.append(cur_tier)

        folio_records.append({
            "folio": fol,
            "lc_words": lc_words,
            "lf_words": lf_words,
            "p_lines": p_lines,
            "tiers": tiers,
        })
    return folio_records


def _word_morph_features(w: str) -> list[float]:
    """7 pure surface morphological features (`no prose co-occurrence leakage!`)."""
    return [
        float(len(w)),
        float(w.startswith("o")),
        float(w.startswith(("d", "s"))),
        float(w.endswith(("r", "l", "ar", "or", "al", "ol"))),
        float(w.endswith(("y", "dy", "ey", "ky", "ty"))),
        float(any(ch in ("k", "t", "p", "f") for ch in w)),
        float("a" in w or "i" in w),
    ]


def run_exp61() -> dict:
    print("\n=== EXP 61: PHARMACEUTICAL JAR (@Lc) vs PLANT (@Lf) MULTIMODAL & CO-OCCURRENCE AUDIT ===")
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    raw_lns = [(fol, isp, pg, ws) for fol, isp, _, pg, ws in extract_ms408_lines_with_gaps()]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(raw_lns)

    f_recs = _extract_pharma_folios_and_rows()

    # ---------- 61A: Same-Folio / Same-Row vs. Cross-Folio `@Lf -> @P` Co-Occurrence ----------
    fol_lf_stems = {}
    fol_lc_stems = {}
    fol_p_stem_sets = {}
    slot_lf_hits = Counter()
    slot_totals = Counter()

    all_pharma_lf_stems = set()
    all_pharma_lc_stems = set()
    all_pharma_p_stems = set()

    paired_row_units = []  # `(set_lf_stems, set_p_stems)`
    for rec in f_recs:
        fol = rec["folio"]
        lfs = [peel_fn(w, False, False) for w in rec["lf_words"] if len(w) >= 2]
        lcs = [peel_fn(w, False, False) for w in rec["lc_words"] if len(w) >= 2]
        p_stems = set()
        for is_p0, ws in rec["p_lines"]:
            L = len(ws)
            for j, w in enumerate(ws):
                st = peel_fn(w, is_p0 and j == 0, j == L - 1)
                p_stems.add(st)
        fol_lf_stems[fol] = lfs
        fol_lc_stems[fol] = lcs
        fol_p_stem_sets[fol] = p_stems
        all_pharma_lf_stems.update(lfs)
        all_pharma_lc_stems.update(lcs)
        all_pharma_p_stems.update(p_stems)

        for t in rec["tiers"]:
            t_lf = {peel_fn(w, False, False) for w in t["lf"] if len(w) >= 2 and len(peel_fn(w, False, False)) >= 2}
            t_p = {
                peel_fn(w, isp and j == 0, j == len(ws) - 1)
                for isp, ws in t["p_lines"]
                for j, w in enumerate(ws)
            }
            if t_lf and t_p:
                paired_row_units.append((fol, t_lf, t_p))

    # Slot distribution inside `$I=P` `@P` prose of stems shared with `@Lf`
    lf_valid_set = {st for st in all_pharma_lf_stems if len(st) >= 2}
    for rec in f_recs:
        for is_p0, ws in rec["p_lines"]:
            L = len(ws)
            if L < 5:
                continue
            for j, w in enumerate(ws):
                st = peel_fn(w, is_p0 and j == 0, j == L - 1)
                if is_p0 and j == 0:
                    sname = "ParaHeader_w0"
                elif j == L - 1:
                    sname = "LineFinal_Lm1"
                else:
                    sname = f"Slot_{min(int(5 * j / L), 4)}"
                slot_totals[sname] += 1
                if st in lf_valid_set:
                    slot_lf_hits[sname] += 1

    # Test same-folio `@Lf -> @P` exact peeled-stem match rate (`len(st) >= 2`, rare/medium stems `df <= 5` in `$I=P` prose)
    p_df = Counter()
    for pset in fol_p_stem_sets.values():
        for st in pset:
            p_df[st] += 1

    eval_fols = [f for f in fol_lf_stems if len(fol_lf_stems[f]) >= 1 and len(fol_p_stem_sets[f]) >= 10]
    same_fol_hits = sum(
        sum(1 for st in fol_lf_stems[f] if len(st) >= 2 and st in fol_p_stem_sets[f])
        for f in eval_fols
    )
    tot_eval_lf = sum(sum(1 for st in fol_lf_stems[f] if len(st) >= 2) for f in eval_fols)
    obs_same_fol_rate = 100.0 * same_fol_hits / max(tot_eval_lf, 1)

    rng = np.random.default_rng(6101)
    p_sets_list = [fol_p_stem_sets[f] for f in eval_fols]
    lf_lists = [[st for st in fol_lf_stems[f] if len(st) >= 2] for f in eval_fols]
    null_rates = np.empty(2500, dtype=np.float64)
    for r in range(2500):
        perm = rng.permutation(len(eval_fols))
        h = sum(sum(1 for st in lf_lists[i] if st in p_sets_list[perm[i]]) for i in range(len(eval_fols)))
        null_rates[r] = 100.0 * h / max(tot_eval_lf, 1)
    p_same_vs_cross = float((1 + int(np.sum(null_rates >= obs_same_fol_rate - 1e-12))) / 2501.0)
    z_same_vs_cross = float((obs_same_fol_rate - null_rates.mean()) / (null_rates.std() + 1e-9))

    # Also row-level within-folio vs cross-row test across `paired_row_units`
    obs_row_jacc = float(np.mean([100.0 * len(a & b) / max(len(a), 1) for _, a, b in paired_row_units]))
    null_row = np.empty(2500, dtype=np.float64)
    for r in range(2500):
        perm = rng.permutation(len(paired_row_units))
        null_row[r] = float(np.mean([
            100.0 * len(paired_row_units[i][1] & paired_row_units[perm[i]][2]) / max(len(paired_row_units[i][1]), 1)
            for i in range(len(paired_row_units))
        ]))
    p_row_match = float((1 + int(np.sum(null_row >= obs_row_jacc - 1e-12))) / 2501.0)

    # ---------- 61B: Scan-Verified Jar Paint & Root-Dominant vs. Leafy Tier Audit ----------
    rec_by_fol = {r["folio"]: r for r in f_recs}
    labeled_jar_red, unlabeled_jar_red = [], []
    root_tier_lf, leafy_tier_lf = [], []
    scan_tier_rows = []

    for fol in ("f88r", "f99r", "f99v", "f100r", "f100v"):
        v_tiers = vis_db["folios"][fol].get("pharma_tiers", [])
        t_recs = rec_by_fol[fol]["tiers"]
        for tidx, vt in enumerate(v_tiers):
            tr = t_recs[tidx] if tidx < len(t_recs) else {"lc": [], "lf": []}
            has_lc = len(tr["lc"]) > 0
            if has_lc:
                labeled_jar_red.append(float(vt["jar_red_pct"]))
            else:
                unlabeled_jar_red.append(float(vt["jar_red_pct"]))
            g_share = float(vt["plant_green_over_green_plus_root"])
            if g_share < 0.25:
                root_tier_lf.extend(tr["lf"])
            else:
                leafy_tier_lf.extend(tr["lf"])
            scan_tier_rows.append({
                "folio": fol,
                "tier_1based": vt["tier_1based"],
                "has_lc_jar_label": has_lc,
                "lc_tokens": tr["lc"],
                "n_lf_tokens": len(tr["lf"]),
                "jar_red_pct": vt["jar_red_pct"],
                "plant_green_share": vt["plant_green_over_green_plus_root"],
            })

    _, p_jar_red = mannwhitneyu(labeled_jar_red, unlabeled_jar_red, alternative="greater")

    # Compare morphological features on Scan Root-Dominant Tiers vs. Scan Leafy Tiers AND Archival (`f88r` roots vs `f89r2+f89v2` complete plants)
    arch_roots = rec_by_fol["f88r"]["lf_words"]
    arch_plants = rec_by_fol["f89r2"]["lf_words"] + rec_by_fol["f89v2"]["lf_words"]

    morph_tests = [
        ("initial_o_prefix", lambda w: w.startswith("o")),
        ("contains_pf_gallows", lambda w: ("p" in w) or ("f" in w)),
        ("contains_e_vowel", lambda w: "e" in w),
        ("ends_or_ar_liquid", lambda w: w.endswith(("or", "ar"))),
        ("word_len_ge_6", lambda w: len(w) >= 6),
    ]
    scan_pvals, arch_pvals = [], []
    morph_rows = []
    for mname, fn in morph_tests:
        sr1 = sum(1 for w in root_tier_lf if fn(w))
        sl1 = sum(1 for w in leafy_tier_lf if fn(w))
        _, ps = fisher_exact([[sr1, len(root_tier_lf) - sr1], [sl1, len(leafy_tier_lf) - sl1]])
        ar1 = sum(1 for w in arch_roots if fn(w))
        al1 = sum(1 for w in arch_plants if fn(w))
        _, pa = fisher_exact([[ar1, len(arch_roots) - ar1], [al1, len(arch_plants) - al1]])
        scan_pvals.append(float(ps))
        arch_pvals.append(float(pa))
        morph_rows.append({
            "feature": mname,
            "scan_root_tiers_pct": round(100.0 * sr1 / max(len(root_tier_lf), 1), 2),
            "scan_leafy_tiers_pct": round(100.0 * sl1 / max(len(leafy_tier_lf), 1), 2),
            "scan_fisher_p": round(float(ps), 5),
            "archival_f88r_roots_pct": round(100.0 * ar1 / max(len(arch_roots), 1), 2),
            "archival_f89_complete_plants_pct": round(100.0 * al1 / max(len(arch_plants), 1), 2),
            "archival_fisher_p": round(float(pa), 5),
        })

    def _bh_q(pvals: list[float]) -> list[float]:
        m = len(pvals)
        order = np.argsort(pvals)
        q = np.empty(m, dtype=np.float64)
        run_min = 1.0
        for rank_rev, idx in enumerate(order[::-1]):
            rank = m - rank_rev
            run_min = min(run_min, pvals[idx] * m / rank)
            q[idx] = min(run_min, 1.0)
        return [round(float(v), 5) for v in q]

    sq = _bh_q(scan_pvals)
    aq = _bh_q(arch_pvals)
    for i, row in enumerate(morph_rows):
        row["scan_bh_fdr_q"] = sq[i]
        row["archival_bh_fdr_q"] = aq[i]

    # ---------- 61C: Leave-One-Folio-Out (`LOFO`) Out-of-Sample `@Lc` vs `@Lf` Classifier ----------
    samples = []  # `(folio, y_is_lc, feat_vec, word)`
    for rec in f_recs:
        fol = rec["folio"]
        for w in rec["lc_words"]:
            if len(w) >= 2:
                samples.append((fol, 1.0, _word_morph_features(w), w))
        for w in rec["lf_words"]:
            if len(w) >= 2:
                samples.append((fol, 0.0, _word_morph_features(w), w))

    X_all = np.array([s[2] for s in samples], dtype=np.float64)
    y_all = np.array([s[1] for s in samples], dtype=np.float64)
    fol_arr = [s[0] for s in samples]
    uniq_fols = sorted(set(fol_arr))

    oos_scores = np.zeros(len(samples), dtype=np.float64)
    for te_f in uniq_fols:
        tr_m = np.array([f != te_f for f in fol_arr], dtype=bool)
        te_m = ~tr_m
        Xtr, ytr = X_all[tr_m], y_all[tr_m]
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0) + 1e-9
        Ztr = (Xtr - mu) / sd
        Zte = (X_all[te_m] - mu) / sd
        w_coef = np.linalg.solve(Ztr.T @ Ztr + 4.0 * np.eye(X_all.shape[1]), Ztr.T @ (ytr - ytr.mean()))
        oos_scores[te_m] = Zte @ w_coef

    def _auroc(scores: np.ndarray, y: np.ndarray) -> float:
        ps = scores[y == 1.0]
        ns = scores[y == 0.0]
        u = sum(float(np.sum(p > ns)) + 0.5 * float(np.sum(p == ns)) for p in ps)
        return u / max(len(ps) * len(ns), 1)

    obs_lofo_auroc = _auroc(oos_scores, y_all)
    rng_c = np.random.default_rng(6103)
    null_aucs = np.array([_auroc(oos_scores, rng_c.permutation(y_all)) for _ in range(2500)])
    p_lofo_auroc = float((1 + int(np.sum(null_aucs >= obs_lofo_auroc - 1e-12))) / 2501.0)

    slot_profile = {
        k: round(100.0 * slot_lf_hits[k] / max(slot_totals[k], 1), 2)
        for k in ("ParaHeader_w0", "Slot_0", "Slot_1", "Slot_2", "Slot_3", "Slot_4", "LineFinal_Lm1")
        if slot_totals[k] > 0
    }

    print(
        f"  [61A] Pharmaceutical @Lf -> @P Stem Co-Occurrence ({len(eval_fols)} folios, {len(paired_row_units)} row-recipe units):\n"
        f"        Same-Folio @Lf->@P Match = {obs_same_fol_rate:.2f}% vs Cross-Folio Null = {null_rates.mean():.2f}% (z={z_same_vs_cross:+.2f}, perm p={p_same_vs_cross:.4f})\n"
        f"        Paired Row-Tier @Lf->@P Match = {obs_row_jacc:.2f}% vs Shuffled Row Null = {null_row.mean():.2f}% (perm p={p_row_match:.4f})\n"
        f"        @Lf Stem Rate by @P Line Slot: {slot_profile}\n"
        f"  [61B] 15 Scan Tiers (5 Single-Leaf Pharma Scans): Labeled @Lc Jar Red = {np.mean(labeled_jar_red):.2f}% vs Unlabeled = {np.mean(unlabeled_jar_red):.2f}% (p={p_jar_red:.4f})\n"
        f"        Root-Dominant ({len(root_tier_lf)}w) vs Leafy ({len(leafy_tier_lf)}w) Scan Tiers min BH-FDR q = {min(sq):.4f} (Archival min q = {min(aq):.4f})\n"
        f"  [61C] Leave-One-Folio-Out (LOFO) @Lc Jar (n={int(y_all.sum())}) vs @Lf Plant (n={int((1-y_all).sum())}) Role Prediction:\n"
        f"        Zero-Leakage Cross-Folio AUROC = {obs_lofo_auroc:.4f} (perm p = {p_lofo_auroc:.4f})"
    )

    out = {
        "61A_pharma_label_to_prose_cooccurrence": {
            "n_pharma_folios_evaluated": len(eval_fols),
            "n_paired_row_recipe_units": len(paired_row_units),
            "same_folio_lf_in_prose_pct": round(obs_same_fol_rate, 3),
            "cross_folio_shuffled_null_pct": round(float(null_rates.mean()), 3),
            "same_vs_cross_folio_z": round(z_same_vs_cross, 2),
            "same_vs_cross_folio_perm_p": round(p_same_vs_cross, 5),
            "paired_row_unit_lf_in_prose_pct": round(obs_row_jacc, 3),
            "shuffled_row_null_pct": round(float(null_row.mean()), 3),
            "paired_row_perm_p": round(p_row_match, 5),
            "lf_shared_stem_rate_by_prose_slot_pct": slot_profile,
        },
        "61B_multimodal_pharma_scan_tiers_and_root_vs_leaf": {
            "n_single_leaf_pharma_scans": 5,
            "n_horizontal_scan_tiers": len(scan_tier_rows),
            "labeled_lc_tier_jar_red_mean_pct": round(float(np.mean(labeled_jar_red)), 3),
            "unlabeled_tier_jar_red_mean_pct": round(float(np.mean(unlabeled_jar_red)), 3),
            "mannwhitney_p_labeled_gt_unlabeled_jar_red": float(p_jar_red),
            "n_scan_root_tier_lf_tokens": len(root_tier_lf),
            "n_scan_leafy_tier_lf_tokens": len(leafy_tier_lf),
            "root_vs_leafy_morphology_fdr_table": morph_rows,
            "scan_tiers": scan_tier_rows,
        },
        "61C_lofo_cross_folio_lc_vs_lf_role_classifier": {
            "n_folios_left_out": len(uniq_fols),
            "n_lc_container_tokens": int(y_all.sum()),
            "n_lf_plant_tokens": int((1.0 - y_all).sum()),
            "lofo_out_of_sample_auroc": round(obs_lofo_auroc, 4),
            "perm_p_auroc": round(p_lofo_auroc, 5),
        },
    }
    (ROOT / "results/exp61_pharma_labels_and_scans.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp61()
