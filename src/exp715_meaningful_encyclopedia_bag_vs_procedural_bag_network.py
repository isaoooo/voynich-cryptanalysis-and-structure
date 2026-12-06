#!/usr/bin/env python3
"""
Exp715 (Core Decipherment/Origin Bet):
Meaningful Encyclopedia Topic-Bag Network vs. Meaningless Procedural Topic-Bag Network
======================================================================================
Exp712 narrowed MS 408's structural class to "Folio-Level Topic Stem Bag + Stateful Seam Affix".
This experiment directly tests whether MS 408's FOLIO-LEVEL STEM BAGS (purely order-free!)
have the macroscopic knowledge-network geometry of an authentic medieval multi-topic
encyclopedia (Macer + Apicius + Celsus + Pliny + Isidore) OR are indistinguishable from
meaningless procedural topic-bag / self-citation generators.

5 Pure Bag-of-Stems Network Fingerprints (ZERO word-order used):
  1. Folio-Graph Clustering (mean triangle weight on top-k=5 cosine kNN folio graph)
  2. Cross-Section Bridge-Stem Share (% of medium-freq stems shared across 2..4 sections)
  3. IDF Dispersion (std of log(N_folios / df) across stems with freq >= 5)
  4. Folio Effective Vocab Ratio (mean folio unique stems / expected under global Zipf null)
  5. Nearest-Neighbor Folio Cosine (mean max cosine similarity to another folio)

Systems compared:
  - MS408_Folio_StemBags (real MS 408 folios >= 30 tokens)
  - Real_Latin_Encyclopedia_5Works (Macer + Apicius + Celsus + Pliny + Isidore, split into matched ~150w pages)
  - Real_Latin_Macer_Only (single-topic herbal encyclopedia, ~150w pages)
  - Procedural_5Sec_DirichletBag (meaningless 5-section Dirichlet topic generator matched in N & V)
  - Procedural_Flat_GlobalZipfBag (meaningless 1-topic i.i.d. Zipf generator)
  - SelfCitation_TimmSchinner_Bags (official bundled Timm-Schinner text split into ~150w pages)
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import cosine_counters, map_section
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import euro_split, ms_split


def analyze_bag_network(name: str, pages: list[tuple[str, list[str]]], seed: int = 715) -> dict:
    """Compute 5 pure order-free bag-of-stems network metrics across pages = [(section, [stems])]."""
    pages = [(sec, sts) for sec, sts in pages if len(sts) >= 30]
    n_pg = len(pages)
    pg_cnts = [Counter(sts) for _, sts in pages]

    # Global vocab & df
    glob = Counter()
    df = Counter()
    sec_vocab = defaultdict(set)
    for (sec, _), c in zip(pages, pg_cnts):
        glob.update(c)
        for w in c:
            df[w] += 1
            sec_vocab[sec].add(w)

    # 1. Pairwise TF-IDF cosine matrix & kNN=5 clustering + mean max-NN cosine
    vocab_ge3 = [w for w, c in glob.items() if c >= 3]
    v2i = {w: i for i, w in enumerate(vocab_ge3)}
    X = np.zeros((n_pg, len(vocab_ge3)), dtype=float)
    idf_vec = np.array([math.log((n_pg + 1.0) / (df[w] + 1.0)) + 1.0 for w in vocab_ge3])
    for r, c in enumerate(pg_cnts):
        for w, v in c.items():
            if w in v2i:
                X[r, v2i[w]] = math.log1p(v) * idf_vec[v2i[w]]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    Xn = X / norms
    S = Xn @ Xn.T
    np.fill_diagonal(S, -1.0)

    nn_max = float(np.mean(np.max(S, axis=1)))
    # Top-5 neighbor graph transitivity (fraction of a node's top-5 neighbors that are also top-5 neighbors of each other)
    k = min(5, n_pg - 1)
    nbrs = [set(np.argsort(S[i])[-k:]) for i in range(n_pg)]
    clusts = []
    for i in range(n_pg):
        nb = list(nbrs[i])
        edges, poss = 0, 0
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                poss += 1
                if nb[b] in nbrs[nb[a]] or nb[a] in nbrs[nb[b]]:
                    edges += 1
        clusts.append(edges / max(1, poss))
    knn_clust = float(np.mean(clusts))

    # 2. Cross-section bridge-stem share (among medium-freq stems 5..100, % appearing in >= 2 sections)
    med_stems = [w for w, c in glob.items() if 5 <= c <= 100]
    if len(sec_vocab) >= 2 and med_stems:
        n_bridge = sum(1 for w in med_stems if sum(1 for sv in sec_vocab.values() if w in sv) >= 2)
        bridge_pct = 100.0 * n_bridge / len(med_stems)
    else:
        bridge_pct = 0.0

    # 3. IDF dispersion (std of log(N/df) for stems freq >= 5)
    st_ge5 = [w for w, c in glob.items() if c >= 5]
    idf_std = float(np.std([math.log(n_pg / max(1, df[w])) for w in st_ge5])) if st_ge5 else 0.0

    # 4. Folio effective vocabulary compression vs i.i.d. global Zipf draw
    rng = np.random.default_rng(seed)
    all_toks = [w for _, sts in pages for w in sts]
    obs_uniq = float(np.mean([len(c) for c in pg_cnts]))
    # Expected unique types per page if drawn i.i.d. from global pool
    perm = list(all_toks)
    rng.shuffle(perm)
    pos = 0
    null_uniqs = []
    for _, sts in pages:
        L = len(sts)
        null_uniqs.append(len(set(perm[pos:pos + L])))
        pos += L
    eff_vocab_ratio = obs_uniq / max(1e-6, float(np.mean(null_uniqs)))

    return {
        "name": name,
        "n_pages": n_pg,
        "vocab_V": len(glob),
        "knn5_clustering": round(knn_clust, 3),
        "nn_max_cosine": round(nn_max, 3),
        "bridge_stem_pct": round(bridge_pct, 1),
        "idf_std": round(idf_std, 3),
        "eff_vocab_ratio": round(eff_vocab_ratio, 3),
    }


def run_exp715() -> dict:
    print("=== Exp715 (Core Test): Meaningful Encyclopedia Bags vs. Procedural Topic Bags ===")
    # 1. MS 408 Folio Stem Bags
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}
    ms_by_fol = defaultdict(list)
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        ms_by_fol[fol].extend(ms_split(w)[0] for w in ws)
    ms_pages = [(fol_sec.get(f, "Other"), sts) for f, sts in sorted(ms_by_fol.items()) if len(sts) >= 30]

    # 2. Real Latin Multi-Work Encyclopedia (5 works: Macer, Apicius, Pliny, Isidore, Celsus -> matched ~160w pages)
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    cels_ws = [euro_split(w.lower())[0] for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))]
    lat_works = {
        "Macer": [euro_split(w.lower())[0] for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()],
        "Apicius": [euro_split(w.lower())[0] for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()],
        "Pliny": [euro_split(w.lower())[0] for w in med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"] if w.isalpha()],
        "Isidore": [euro_split(w.lower())[0] for w in med["Isidore_Etymologiae_LiberXVII_Herbs"]["words"] if w.isalpha()],
        "Celsus": cels_ws[:8000],
    }
    enc_pages = []
    for wname, ws in lat_works.items():
        for i in range(0, len(ws) - 159, 160):
            enc_pages.append((wname, ws[i:i + 160]))
    macer_pages = [("Macer", lat_works["Macer"][i:i + 160]) for i in range(0, len(lat_works["Macer"]) - 159, 160)]

    # 3. Meaningless Procedural 5-Section Dirichlet Topic Bag (matched to MS 408 page lengths & global vocab)
    rng = np.random.default_rng(7151)
    ms_glob = Counter(w for _, sts in ms_pages for w in sts)
    vocab_list = [w for w, _ in ms_glob.most_common()]
    base_p = np.array([ms_glob[w] for w in vocab_list], dtype=float)
    base_p /= base_p.sum()
    sec_names = ["S1", "S2", "S3", "S4", "S5"]
    # Each section gets a Dirichlet perturbation around base_p; each page gets a mild page-level Dirichlet draw
    sec_ps = {s: rng.dirichlet(np.maximum(base_p * 80.0, 0.05)) for s in sec_names}
    proc_pages = []
    for idx, (_, sts) in enumerate(ms_pages):
        s = sec_names[idx % 5]
        pg_p = rng.dirichlet(np.maximum(sec_ps[s] * 120.0, 0.02))
        drawn = list(rng.choice(vocab_list, size=len(sts), p=pg_p))
        proc_pages.append((s, drawn))

    # 4. Meaningless Flat Global Zipf Bag (1 topic i.i.d.)
    flat_pages = [(sec, list(rng.choice(vocab_list, size=len(sts), p=base_p))) for sec, sts in ms_pages]

    # 5. Official Timm-Schinner Self-Citation split into ~160w pages
    ts_ws = [ms_split(w.lower())[0] for w in re.findall(r"[A-Za-z]+", (ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text(encoding="utf-8", errors="ignore"))]
    ts_pages = [(f"TS{i // 4000}", ts_ws[i:i + 160]) for i in range(0, min(len(ts_ws), 32000) - 159, 160)]

    rows = [
        analyze_bag_network("MS408_Folio_StemBags", ms_pages, seed=7150),
        analyze_bag_network("Real_Latin_Encyclopedia_5Works", enc_pages, seed=7151),
        analyze_bag_network("Real_Latin_Macer_Only", macer_pages, seed=7152),
        analyze_bag_network("Procedural_5Sec_DirichletBag", proc_pages, seed=7153),
        analyze_bag_network("Procedural_Flat_GlobalZipfBag", flat_pages, seed=7154),
        analyze_bag_network("SelfCitation_TimmSchinner_Bags", ts_pages, seed=7155),
    ]

    # Standardized 4D distance (excluding bridge_stem_pct for single-section Macer, use 4 universal bag-network axes)
    fkeys = ["knn5_clustering", "nn_max_cosine", "idf_std", "eff_vocab_ratio"]
    mat = np.array([[r[k] for k in fkeys] for r in rows], dtype=float)
    sds = mat.std(axis=0)
    sds[sds < 1e-9] = 1.0
    zmat = (mat - mat.mean(axis=0)) / sds
    for idx, r in enumerate(rows):
        r["dist_4d_to_ms408"] = round(float(np.linalg.norm(zmat[0] - zmat[idx])), 3)

    ranked = sorted(rows[1:], key=lambda x: x["dist_4d_to_ms408"])
    for r in [rows[0]] + ranked:
        print(
            f"  {r['name']:32s}: kNN_C={r['knn5_clustering']:.3f} NN_cos={r['nn_max_cosine']:.3f} "
            f"IDF_sd={r['idf_std']:.3f} EffV={r['eff_vocab_ratio']:.3f} Br={r['bridge_stem_pct']:4.1f}% | d4D={r['dist_4d_to_ms408']:.3f}"
        )

    out = {
        "experiment": "Exp715_Meaningful_Encyclopedia_Bag_vs_Procedural_Bag_Network",
        "target_ms408": rows[0],
        "ranked_closest_to_ms408": ranked,
        "summary": {
            "rank1_closest": ranked[0]["name"],
            "rank1_d4d": ranked[0]["dist_4d_to_ms408"],
            "rank2_closest": ranked[1]["name"],
            "rank2_d4d": ranked[1]["dist_4d_to_ms408"],
            "latin_5works_d4d": next(r["dist_4d_to_ms408"] for r in ranked if r["name"] == "Real_Latin_Encyclopedia_5Works"),
            "procedural_5sec_d4d": next(r["dist_4d_to_ms408"] for r in ranked if r["name"] == "Procedural_5Sec_DirichletBag"),
            "selfcitation_d4d": next(r["dist_4d_to_ms408"] for r in ranked if r["name"] == "SelfCitation_TimmSchinner_Bags"),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp715_meaningful_encyclopedia_bag_vs_procedural_bag_network.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp715()
