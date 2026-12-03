#!/usr/bin/env python3
"""
Exp309: Pharmaceutical Shelf/Row Position & Jar-Proximity Audit of @Lf Plant-Part Labels (f88r-f102v).

Tests whether the physical vertical layout of Pharmaceutical folios (shelves of plant parts @Lf
arranged alongside painted jars @Lc) drives systematic 5-slot code shifts:
  1. Top-Shelf to Bottom-Shelf Vertical Gradient:
     Within each Pharma folio, correlates normalized vertical locus index (0=top, 1=bottom)
     against word length and 12 key 5-slot features across all 205 @Lf tokens (Spearman + BH-FDR).
  2. Jar-Proximity Coupling:
     On folios containing both @Lc jars and @Lf plant parts, compares 5-slot cosine similarity and
     3-gram overlap between each @Lc jar and its nearest @Lf plant parts vs. distant @Lf plant parts
     on the SAME folio (paired Wilcoxon / permutation).
  3. Currier A Herbal-to-Pharma Bridge Check:
     Do top-shelf vs. bottom-shelf @Lf plant parts differ in their recurrence rate in Herbal (H) or
     Quire-20 Recipes (S)?
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp305_all_label_types_5slot_physical_taxonomy import _bh_fdr, _classify_label_class

OUT_JSON = ROOT / "results" / "exp309_pharma_lf_shelf_row_position_and_jar_proximity.json"


def _ngrams(w: str, n: int = 3) -> set[str]:
    return {w[i:i + n] for i in range(len(w) - n + 1)} if len(w) >= n else set()


def run_exp309() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect Herbal (H) and Recipes (S) prose vocabularies
    h_vocab, s_vocab = set(), set()
    pharma_seq = defaultdict(list)  # folio -> list of (idx, cls, word, feats)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        if "P" in lt:
            if ln.section == "H":
                h_vocab.update(t.word for t in ln.tokens)
            elif ln.section == "S":
                s_vocab.update(t.word for t in ln.tokens)
        cls = _classify_label_class(ln.section, lt)
        if cls in ("Lc", "Lf"):
            for t in ln.tokens:
                feats = _extract_5slots(t.word, sub_map)
                pharma_seq[ln.folio].append((len(pharma_seq[ln.folio]), cls, t.word, feats))

    # 1. Top-to-Bottom Vertical Shelf Gradient on @Lf tokens
    lf_records = []
    for f, seq in sorted(pharma_seq.items()):
        lf_only = [(i, w, ft) for i, cls, w, ft in seq if cls == "Lf"]
        n_f = len(lf_only)
        if n_f < 3:
            continue
        for rank, (orig_idx, w, ft) in enumerate(lf_only):
            rel_y = rank / max(1, n_f - 1)
            lf_records.append((f, rel_y, w, set(ft)))

    target_feats = [
        "word_len", "in_H_prose", "in_S_recipes",
        "P:o", "P:ch", "P:d", "P:NONE",
        "G:k", "G:t", "G:NONE",
        "V:o", "V:a", "V:e",
        "S:ol", "S:or", "S:al", "S:y", "S:dy",
    ]
    rel_ys = np.array([r[1] for r in lf_records], dtype=float)
    grad_tests = []
    for feat in target_feats:
        if feat == "word_len":
            vals = np.array([len(r[2]) for r in lf_records], dtype=float)
        elif feat == "in_H_prose":
            vals = np.array([1.0 if r[2] in h_vocab else 0.0 for r in lf_records], dtype=float)
        elif feat == "in_S_recipes":
            vals = np.array([1.0 if r[2] in s_vocab else 0.0 for r in lf_records], dtype=float)
        else:
            vals = np.array([1.0 if feat in r[3] else 0.0 for r in lf_records], dtype=float)
        if np.std(vals) < 1e-12:
            r_val, p_val = 0.0, 1.0
        else:
            r_val, p_val = spearmanr(rel_ys, vals)
        grad_tests.append({
            "feature": feat,
            "spearman_r_top_to_bottom": round(float(r_val), 4),
            "p": float(p_val),
        })
    qs = _bh_fdr([t["p"] for t in grad_tests])
    for t, q in zip(grad_tests, qs):
        t["q_bh"] = float(q)
    grad_tests.sort(key=lambda x: x["p"])
    n_grad_fdr = sum(1 for t in grad_tests if t["q_bh"] < 0.05)

    # 2. Jar-Proximity Coupling: nearest Lf vs distant Lf on the SAME folio
    near_slot_sims, far_slot_sims = [], []
    near_3g_sims, far_3g_sims = [], []
    for f, seq in sorted(pharma_seq.items()):
        lcs = [(i, w, set(ft)) for i, cls, w, ft in seq if cls == "Lc"]
        lfs = [(i, w, set(ft)) for i, cls, w, ft in seq if cls == "Lf"]
        if not lcs or len(lfs) < 4:
            continue
        for li, lw, lft in lcs:
            dists = sorted([(abs(fi - li), fw, fft) for fi, fw, fft in lfs], key=lambda x: x[0])
            k_near = max(1, len(dists) // 3)
            near_grp = dists[:k_near]
            far_grp = dists[-k_near:]
            lg3 = _ngrams(lw, 3)

            def _avg_slot_jacc(grp):
                return float(np.mean([len(lft & fft) / max(1, len(lft | fft)) for _, _, fft in grp]))

            def _avg_3g_jacc(grp):
                vals = []
                for _, fw, _ in grp:
                    fg3 = _ngrams(fw, 3)
                    vals.append(len(lg3 & fg3) / max(1, len(lg3 | fg3)) if (lg3 or fg3) else 0.0)
                return float(np.mean(vals))

            near_slot_sims.append(_avg_slot_jacc(near_grp))
            far_slot_sims.append(_avg_slot_jacc(far_grp))
            near_3g_sims.append(_avg_3g_jacc(near_grp))
            far_3g_sims.append(_avg_3g_jacc(far_grp))

    # Paired sign-flip permutation test on (near - far)
    def _paired_perm(a: list[float], b: list[float], n_perm: int = 5000, seed: int = 309) -> dict:
        diffs = np.array(a) - np.array(b)
        obs = float(np.mean(diffs))
        rng = random.Random(seed)
        nulls = []
        for _ in range(n_perm):
            signs = np.array([1.0 if rng.random() < 0.5 else -1.0 for _ in range(len(diffs))])
            nulls.append(float(np.mean(diffs * signs)))
        p = (sum(1 for v in nulls if v >= obs) + 1) / (n_perm + 1)
        return {
            "n_jars": len(diffs),
            "near_mean": round(float(np.mean(a)), 4),
            "far_mean": round(float(np.mean(b)), 4),
            "diff_near_minus_far": round(obs, 4),
            "perm_p": float(p),
        }

    prox_slot = _paired_perm(near_slot_sims, far_slot_sims, seed=3091)
    prox_3g = _paired_perm(near_3g_sims, far_3g_sims, seed=3092)

    out = {
        "experiment": "Exp309_Pharma_Lf_Shelf_Position_And_Jar_Proximity",
        "n_lf_tokens_tested": len(lf_records),
        "n_pharma_folios": len(set(r[0] for r in lf_records)),
        "vertical_shelf_gradient": {
            "n_tests": len(grad_tests),
            "n_surviving_bh_fdr_005": n_grad_fdr,
            "min_bh_fdr_q": round(float(grad_tests[0]["q_bh"]), 4),
            "top_5_features": grad_tests[:5],
        },
        "same_folio_jar_proximity": {
            "slot_5d_jaccard": prox_slot,
            "char_3gram_jaccard": prox_3g,
        },
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp309 DONE -> {OUT_JSON.name}")
    print(f"  Vertical Shelf Gradient (n={len(lf_records)} Lf across {out['n_pharma_folios']} folios): {n_grad_fdr}/{len(grad_tests)} survive BH-FDR < 0.05 (min q={out['vertical_shelf_gradient']['min_bh_fdr_q']:.4f})")
    for row in grad_tests[:4]:
        print(f"    {row['feature']}: r={row['spearman_r_top_to_bottom']:+.4f}, p={row['p']:.4f}, q={row['q_bh']:.4f}")
    print(f"  Jar-Proximity 5-Slot Jaccard (n={prox_slot['n_jars']} jars): near={prox_slot['near_mean']:.4f} vs far={prox_slot['far_mean']:.4f} (diff={prox_slot['diff_near_minus_far']:+.4f}, p={prox_slot['perm_p']:.4f})")
    print(f"  Jar-Proximity 3-gram Jaccard: near={prox_3g['near_mean']:.4f} vs far={prox_3g['far_mean']:.4f} (diff={prox_3g['diff_near_minus_far']:+.4f}, p={prox_3g['perm_p']:.4f})")
    return out


if __name__ == "__main__":
    run_exp309()
