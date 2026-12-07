#!/usr/bin/env python3
"""
Exp975 ([Hole L4-1 / L4-2]): 29x29 Anchor Graph Topology Showdown
(MS 408 vs Celsus, Macer Floridus, Pliny & Apicius)
=================================================================
Compares the scale-free 5D graph topology of MS 408's 29x29 integrated
Pharma+Zodiac folio co-occurrence network against 4 authentic historical
Latin medical/botanical/recipe corpora (each using its top 29 medical/
botanical stems across 150 equal chunks) + MS 408's Section-Stratified Null:
  1. mean_cosine (overall edge density)
  2. nonzero_edge_pct (graph connectedness)
  3. weighted_deg_cv (degree heterogeneity)
  4. weighted_clustering (weighted triangle transitivity)
  5. spectral_ratio_l1_l2 (top-1 / top-2 eigenvalue ratio)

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
from exp950_950exp_grand_milestone_15hubs_vs_latin_ingredients_blind_qap_test import (
    cosine_cooc_matrix,
)

LATIN_STOP = {
    "et", "in", "est", "cum", "ad", "de", "ex", "ut", "non", "aut", "vel", "si", "sed",
    "quod", "qui", "quae", "quam", "per", "a", "ab", "ac", "atque", "nec", "neque", "enim",
    "autem", "etiam", "nam", "quoque", "ita", "sic", "hoc", "haec", "hic", "id", "ea", "is",
    "eo", "eum", "eam", "sunt", "esse", "sit", "fit", "potest", "solet", "oportet", "debet",
    "sub", "super", "inter", "ante", "post", "pro", "sine", "contra", "supra", "infra",
    "tamen", "vero", "igitur", "ergo", "quia", "dum", "ubi", "cumque", "ne", "nihil", "magis",
    "minus", "plus", "multum", "parum", "nimis", "satis", "valde", "bene", "male", "nunc",
    "tunc", "iam", "semper", "saepe", "raro", "mox", "statim", "prius", "deinde", "postea",
    "quo", "qua", "quibus", "quorum", "quarum", "quem", "cui", "cuius", "eius", "eorum",
    "illa", "ille", "illud", "ipsa", "ipse", "ipsum", "idem", "eadem", "alius", "alia", "aliud",
    "omnis", "omnia", "omnibus", "nullus", "nulla", "unus", "una", "unum", "duo", "duae",
    "tres", "tria", "quattuor", "quinque", "sex", "septem", "octo", "novem", "decem",
    "haec", "his", "hos", "has", "illa", "illis", "suis", "sua", "suo", "suum", "se", "sibi",
    "tu", "te", "tibi", "nos", "nobis", "vos", "vobis", "modo", "tantum", "solum", "fere",
    "quasi", "sicut", "velut", "item", "alii", "quidem", "quaque", "quis", "quid", "aliquis",
    "aliquid", "talis", "tantus", "quantus", "idem", "ceteri", "cetera", "reliqui",
    "aut", "vel", "sive", "seu", "an", "at", "verum", "tamen", "itaque", "quoniam", "licet",
    "quamvis", "donec", "usque", "apud", "circa", "iuxta", "propter", "praeter", "secundum",
}


def graph_5d_metrics(M: np.ndarray) -> dict:
    n = M.shape[0]
    u = M[np.triu_indices(n, 1)]
    mean_cos = float(np.mean(u))
    nz_pct = float(np.mean(u > 0) * 100.0)
    deg = np.sum(M, axis=1)
    deg_cv = float(np.std(deg) / max(np.mean(deg), 1e-9))

    # Weighted clustering coefficient (Onnela et al. / Barrat triangle ratio)
    M_norm = M / max(float(np.max(M)), 1e-12)
    M_cbrt = np.cbrt(np.maximum(M_norm, 0.0))
    tri = np.diag(M_cbrt @ M_cbrt @ M_cbrt)
    k_bin = np.sum(M > 0, axis=1)
    denom = k_bin * (k_bin - 1)
    clust = float(np.mean([tri[i] / denom[i] if denom[i] > 0 else 0.0 for i in range(n)]))

    eigvals = np.sort(np.linalg.eigvalsh(M))[::-1]
    spec_ratio = float(eigvals[0] / max(eigvals[1], 1e-6))
    return {
        "mean_cosine": round(mean_cos, 4),
        "nonzero_edge_pct": round(nz_pct, 1),
        "weighted_deg_cv": round(deg_cv, 4),
        "weighted_clustering": round(clust, 4),
        "spectral_l1_l2": round(spec_ratio, 3),
    }


def build_latin_29_matrix(words: list[str], n_chunks: int = 120) -> tuple[np.ndarray, list[str]]:
    # Group into content 4-char stems (excluding stopwords, len>=4) and select top 29
    # with folio-frequency matching MS 408's mid-frequency physical anchors (ranks 10..38)
    stems = [w[:4] for w in words if len(w) >= 4 and w not in LATIN_STOP]
    cnt = Counter(stems)
    top29 = [s for s, _ in cnt.most_common(39)[10:39]]
    chunk = max(1, len(words) // n_chunks)
    fol_cnt = defaultdict(Counter)
    fols = []
    for i in range(n_chunks):
        f = f"C{i:03d}"
        fols.append(f)
        for w in words[i * chunk : (i + 1) * chunk]:
            if len(w) >= 4 and w not in LATIN_STOP:
                fol_cnt[f][w[:4]] += 1
    return cosine_cooc_matrix(fol_cnt, top29, fols), top29


def run_exp975() -> dict:
    print("=== Exp975 ([Hole L4-1/L4-2]): 29x29 Anchor Graph Topology Showdown vs 4 Latin Genres ===")
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    stems_29 = [a["stem"] for a in r961["anchors"] if a["prose_tokens"] >= 1]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    v_fol_cnt = defaultdict(Counter)
    v_fol_sec = {}
    v_fols = set()
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        v_fols.add(r.folio)
        v_fol_sec[r.folio] = r.section
        for w in ws:
            v_fol_cnt[r.folio][strip_core(w)] += 1
    v_fol_list = sorted(v_fols)
    M_ms = cosine_cooc_matrix(v_fol_cnt, stems_29, v_fol_list)
    ms_5d = graph_5d_metrics(M_ms)

    # MS 408 Section-Stratified Folio-Permuted Null (mean over 20 draws)
    rng = np.random.default_rng(975)
    sec_idxs = defaultdict(list)
    for fi, f in enumerate(v_fol_list):
        sec_idxs[v_fol_sec[f]].append(fi)
    stem_vecs = np.array([[v_fol_cnt[f][s] for f in v_fol_list] for s in stems_29], dtype=float)
    null_ms_list = []
    for _ in range(20):
        shuf = np.zeros_like(stem_vecs)
        for si in range(29):
            for idxs in sec_idxs.values():
                arr = np.array(idxs)
                shuf[si, arr] = stem_vecs[si, rng.permutation(arr)]
        nrm = np.linalg.norm(shuf, axis=1, keepdims=True)
        nrm[nrm == 0] = 1.0
        Mn = (shuf @ shuf.T) / (nrm @ nrm.T)
        np.fill_diagonal(Mn, 0.0)
        null_ms_list.append(graph_5d_metrics(Mn))
    keys = ["mean_cosine", "nonzero_edge_pct", "weighted_deg_cv", "weighted_clustering", "spectral_l1_l2"]
    null_5d = {k: round(float(np.mean([d[k] for d in null_ms_list])), 4) for k in keys}

    # Load 4 authentic historical Latin corpora
    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:34000]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)]
    pliny = [w.lower() for w in med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"] if re.match(r"^[a-zA-Z]+$", w)]
    apicius = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-zA-Z]+$", w)]

    models = [("MS408_29_Real", ms_5d)]
    for name, ws in [
        ("Celsus_Medical_Latin", celsus),
        ("Macer_11c_Herbal_Latin", macer),
        ("Pliny_Botanical_Latin", pliny),
        ("Apicius_Recipe_Latin", apicius),
    ]:
        M_lat, _ = build_latin_29_matrix(ws, n_chunks=120)
        models.append((name, graph_5d_metrics(M_lat)))
    models.append(("MS408_SectionStrat_Null", null_5d))

    # Standardized Euclidean 5D distance to MS408_29_Real
    mat = np.array([[m[1][k] for k in keys] for m in models], dtype=float)
    stds = np.std(mat, axis=0)
    stds[stds < 1e-9] = 1.0
    ms_vec = mat[0]
    ranked = []
    for idx, (name, prof) in enumerate(models):
        d5 = float(np.sqrt(np.mean(((mat[idx] - ms_vec) / stds) ** 2)))
        ranked.append({"name": name, "d_5d": round(d5, 3), **prof})
    ranked.sort(key=lambda x: x["d_5d"])

    for r in ranked:
        print(
            f"  {r['name']:25s} d5D={r['d_5d']:5.3f} | cos={r['mean_cosine']:.3f} nz={r['nonzero_edge_pct']:5.1f}% "
            f"degCV={r['weighted_deg_cv']:.3f} clust={r['weighted_clustering']:.3f} L1/L2={r['spectral_l1_l2']:.2f}"
        )

    out = {
        "experiment": "Exp975_29x29_Anchor_Graph_Topology_Showdown_vs_Celsus_Macer_Pliny_Apicius",
        "metrics_5d": keys,
        "ranked_corpora": ranked,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp975_29x29_anchor_graph_topology_showdown_vs_celsus_macer_pliny_apicius.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp975()
