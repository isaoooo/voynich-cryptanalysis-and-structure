#!/usr/bin/env python3
"""
Exp976 ([Hole L4-2]): Cross-Author / Cross-Genre 29x29 Seeded QAP Limit Test
(Celsus <-> Pliny, Celsus <-> Macer, Pliny <-> Macer, Celsus <-> Apicius)
============================================================================
Exp966 & Exp973 proved that on SAME-AUTHOR Celsus Odd<->Even 29x29, k=5 true
external cribs hits 100% power (32.3%-40.1% free recovery = 7.75x-9.62x chance).

Critical Layer-4 stress test:
  What happens when we apply the EXACT same 29x29 Seeded QAP (k = 0, 5, 7, 10)
  ACROSS DIFFERENT LATIN AUTHORS/GENRES sharing the exact same 29 medical/
  botanical stems (Celsus <-> Pliny, Celsus <-> Macer, Pliny <-> Macer,
  Celsus <-> Apicius)?
  Does k=5..10 propagate across different historical works, or does co-occurrence
  QAP require matching the SAME genre/tradition?

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp950_950exp_grand_milestone_15hubs_vs_latin_ingredients_blind_qap_test import (
    cosine_cooc_matrix,
    pearson_r,
    upper_vec,
)
from exp955_seeded_crib_power_and_minimum_bilingual_anchor_threshold_13x13 import (
    seeded_qap_2opt,
)
from exp975_29x29_anchor_graph_topology_showdown_vs_celsus_macer_pliny_apicius import (
    LATIN_STOP,
)


def corpus_stem_matrix(words: list[str], stems29: list[str], n_chunks: int = 100) -> np.ndarray:
    chunk = max(1, len(words) // n_chunks)
    fol_cnt = defaultdict(Counter)
    fols = []
    for i in range(n_chunks):
        f = f"F{i:03d}"
        fols.append(f)
        for w in words[i * chunk : (i + 1) * chunk]:
            if len(w) >= 4 and w not in LATIN_STOP:
                fol_cnt[f][w[:4]] += 1
    return cosine_cooc_matrix(fol_cnt, stems29, fols)


def run_exp976() -> dict:
    print("=== Exp976 ([Hole L4-2]): Cross-Author 29x29 Seeded QAP Limit Test ===")
    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:34000]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)]
    pliny = [w.lower() for w in med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"] if re.match(r"^[a-zA-Z]+$", w)]
    apicius = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-zA-Z]+$", w)]

    corpora = {
        "Celsus": celsus,
        "Pliny": pliny,
        "Macer": macer,
        "Apicius": apicius,
    }
    stem_cnts = {
        k: Counter(w[:4] for w in ws if len(w) >= 4 and w not in LATIN_STOP)
        for k, ws in corpora.items()
    }

    pairs = [
        ("Celsus_vs_Pliny_Botanical", "Celsus", "Pliny"),
        ("Pliny_vs_Macer_Herbal", "Pliny", "Macer"),
        ("Celsus_vs_Macer_Herbal", "Celsus", "Macer"),
        ("Celsus_vs_Apicius_Recipe", "Celsus", "Apicius"),
    ]

    rng = np.random.default_rng(976)
    results = {}
    for pname, ca, cb in pairs:
        # Select top 29 shared content stems (min freq >= 3 in BOTH corpora) ranked by geometric mean freq
        shared = [
            (s, (stem_cnts[ca][s] * stem_cnts[cb][s]) ** 0.5)
            for s in set(stem_cnts[ca]) & set(stem_cnts[cb])
            if stem_cnts[ca][s] >= 3 and stem_cnts[cb][s] >= 3
        ]
        shared.sort(key=lambda x: -x[1])
        stems29 = [s for s, _ in shared[:29]]
        A = corpus_stem_matrix(corpora[ca], stems29, n_chunks=100)
        B = corpus_stem_matrix(corpora[cb], stems29, n_chunks=100)
        true_r = pearson_r(upper_vec(A), upper_vec(B))

        curve = []
        for k_c in [0, 5, 7, 10]:
            n_free = 29 - k_c
            chance = 100.0 / n_free
            null_rs = []
            for nt in range(10):
                fixed = sorted(rng.choice(29, size=k_c, replace=False).tolist()) if k_c > 0 else []
                pr = rng.permutation(29)
                nr, _ = seeded_qap_2opt(A, B[np.ix_(pr, pr)], fixed, n_restarts=5, seed=97600 + k_c * 100 + nt)
                null_rs.append(nr)
            nm, ns = float(np.mean(null_rs)), float(np.std(null_rs))

            obs_rs, accs = [], []
            for tr in range(8):
                fixed = sorted(rng.choice(29, size=k_c, replace=False).tolist()) if k_c > 0 else []
                free = [i for i in range(29) if i not in set(fixed)]
                ro, perm = seeded_qap_2opt(A, B, fixed, n_restarts=6, seed=97700 + k_c * 100 + tr)
                obs_rs.append(ro)
                accs.append(sum(1 for i in free if perm[i] == i) / n_free * 100.0)
            mr, ma = float(np.mean(obs_rs)), float(np.mean(accs))
            zv = (mr - nm) / max(ns, 1e-6)
            curve.append({
                "k_cribs": k_c,
                "chance_acc_pct": round(chance, 2),
                "free_acc_pct": round(ma, 2),
                "lift_over_chance": round(ma / chance, 2),
                "mean_r": round(mr, 4),
                "null_mean_r": round(nm, 4),
                "z_vs_null": round(zv, 2),
            })

        results[pname] = {
            "true_identity_r": round(float(true_r), 4),
            "n_shared_stems": len(stems29),
            "sample_stems": stems29[:8],
            "curve": curve,
        }
        k5 = [c for c in curve if c["k_cribs"] == 5][0]
        k10 = [c for c in curve if c["k_cribs"] == 10][0]
        print(
            f"  {pname:28s}: true_r={true_r:+.3f} | "
            f"k=5 Acc={k5['free_acc_pct']:4.1f}% ({k5['lift_over_chance']:.2f}x, z={k5['z_vs_null']:+.2f}) | "
            f"k=10 Acc={k10['free_acc_pct']:4.1f}% ({k10['lift_over_chance']:.2f}x, z={k10['z_vs_null']:+.2f})"
        )

    out = {
        "experiment": "Exp976_Cross_Author_29x29_Seeded_QAP_Limit_Test_Celsus_vs_Pliny_Macer_Apicius",
        "celsus_same_author_ref": {"true_r": 0.625, "k5_acc_pct": 32.3, "k5_lift": 7.75, "k10_acc_pct": 46.1},
        "cross_author_pairs": results,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp976_cross_author_29x29_seeded_qap_limit_test_celsus_vs_pliny_macer_apicius.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp976()
