#!/usr/bin/env python3
"""
Exp985 ([Hole L4-1 / L4-2]): Effective Dimensionality (SVD Eigenvalue Spectrum
& Participation Ratio) of Leaf-Level Stem+Wrapper Space (MS 408 vs Latin/Italian)
=================================================================================
Exp980-984 established that MS 408 behaves like a closed-class parametric
system where leaf-level variation lives in Top-50 stems + circumfix wrappers.

Direct dimensionality audit:
  Across matched N_leaves = 60 equal-budget leaves/chunks and the Top-80
  features (Top-50 stems + Top-30 wrappers), how many effective dimensions
  (Participation Ratio = (sum lambda_i)^2 / sum(lambda_i^2), plus Top-3 and
  Top-5 cumulative variance %) span:
    1. MS 408 All Prose (60 longest folios)
    2. MS 408 Currier B Only (60 folios — zero A/B dialect confound!)
    3. MS 408 Currier A Only (60 longest folios)
    4. Celsus Medical Latin (60 chunks)
    5. Macer Floridus 11c Herbal (60 chunks)
    6. Old Italian Prose (60 chunks)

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
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp978_three_part_word_entropy_decomposition_prefix_stem_suffix_vs_latin import (
    ITA_PREFS,
    ITA_SUFS,
    LAT_PREFS,
    LAT_SUFS,
    split_affixes,
)


def svd_dim_profile(name: str, docs_stems: list[list[str]], docs_wraps: list[list[str]]) -> dict:
    tot_s = Counter(w for d in docs_stems for w in d)
    tot_w = Counter(w for d in docs_wraps for w in d)
    top50_s = [w for w, _ in tot_s.most_common(50)]
    top30_w = [w for w, _ in tot_w.most_common(30)]

    rows = []
    for ds, dw in zip(docs_stems, docs_wraps):
        ns = max(1, len(ds))
        nw = max(1, len(dw))
        cs = Counter(ds)
        cw = Counter(dw)
        vec = [cs[k] / ns for k in top50_s] + [cw[k] / nw for k in top30_w]
        rows.append(vec)
    X = np.array(rows, dtype=float)
    # Standardize each feature (zero mean, unit std)
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd < 1e-9] = 1.0
    X = X / sd

    _, svals, _ = np.linalg.svd(X, full_matrices=False)
    eig = svals ** 2
    tot = float(np.sum(eig))
    p = eig / max(tot, 1e-12)
    pr = float((np.sum(eig) ** 2) / max(float(np.sum(eig ** 2)), 1e-12))
    h_eff = float(np.exp(-np.sum(p[p > 1e-12] * np.log(p[p > 1e-12]))))
    top1 = float(p[0] * 100.0)
    top3 = float(np.sum(p[:3]) * 100.0)
    top5 = float(np.sum(p[:5]) * 100.0)
    top10 = float(np.sum(p[:10]) * 100.0)

    print(
        f"  {name:24s} ({len(docs_stems):2d} leaves): PR={pr:5.2f} | H_eff={h_eff:5.2f} | "
        f"PC1={top1:4.1f}% | Top-3={top3:4.1f}% | Top-5={top5:4.1f}% | Top-10={top10:4.1f}%"
    )
    return {
        "corpus": name,
        "n_leaves": len(docs_stems),
        "participation_ratio": round(pr, 2),
        "spectral_eff_dim_expH": round(h_eff, 2),
        "pc1_var_pct": round(top1, 1),
        "top3_var_pct": round(top3, 1),
        "top5_var_pct": round(top5, 1),
        "top10_var_pct": round(top10, 1),
    }


def run_exp985() -> dict:
    print("=== Exp985 ([Hole L4-1/L4-2]): Effective Dimensionality (SVD Spectrum) of 60-Leaf Space ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return (rem if rem else w), f"{p}|{s}"

    fol_st = defaultdict(list)
    fol_wr = defaultdict(list)
    fol_lang = {}
    for r in lines:
        if r.locus_class != "P":
            continue
        fol_lang[r.folio] = r.language
        for t in r.tokens:
            if re.match(r"^[a-z]+$", t.word):
                st, wr = ms_split(t.word)
                fol_st[r.folio].append(st)
                fol_wr[r.folio].append(wr)

    all_f = sorted(fol_st, key=lambda f: -len(fol_st[f]))[:60]
    b_f = sorted([f for f in fol_st if fol_lang[f] == "B"], key=lambda f: -len(fol_st[f]))[:60]
    a_f = sorted([f for f in fol_st if fol_lang[f] == "A"], key=lambda f: -len(fol_st[f]))[:60]

    def chunk_ext(ws: list[str], prefs, sufs, n_leaves: int = 60, L: int = 250):
        step = max(L, (len(ws) - L) // max(1, n_leaves - 1))
        ds, dw = [], []
        for i in range(n_leaves):
            sub = ws[i * step : i * step + L]
            if len(sub) < L:
                break
            sts, wrs = [], []
            for w in sub:
                p, st, s = split_affixes(w, prefs, sufs)
                sts.append(st)
                wrs.append(f"{p}|{s}")
            ds.append(sts)
            dw.append(wrs)
        return ds[:n_leaves], dw[:n_leaves]

    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())
    italian = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)]

    rows = [
        svd_dim_profile("MS408_AllProse_60f", [fol_st[f] for f in all_f], [fol_wr[f] for f in all_f]),
        svd_dim_profile("MS408_CurrierB_60f", [fol_st[f] for f in b_f], [fol_wr[f] for f in b_f]),
        svd_dim_profile("MS408_CurrierA_60f", [fol_st[f] for f in a_f], [fol_wr[f] for f in a_f]),
        svd_dim_profile("Celsus_Medical_60ch", *chunk_ext(celsus, LAT_PREFS, LAT_SUFS)),
        svd_dim_profile("Macer_Herbal_60ch", *chunk_ext(macer, LAT_PREFS, LAT_SUFS)),
        svd_dim_profile("Old_Italian_60ch", *chunk_ext(italian, ITA_PREFS, ITA_SUFS)),
    ]

    out = {
        "experiment": "Exp985_Effective_Dimensionality_SVD_Spectrum_MS408_vs_Latin_and_Italian",
        "n_features": 80,
        "profiles": rows,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp985_effective_dimensionality_svd_spectrum_ms408_vs_latin_and_italian.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp985()
