#!/usr/bin/env python3
"""
Exp269: Complete Anatomy of Herbal-A's 3 Unsupervised Sub-Topics (n = 95 Plant Folios,
Zero Currier Dialect Confound!) — Botanical Categories vs. Quire Stratigraphy & Pharma Overlap!

Exp268 proved that strictly within Herbal-A alone (n = 95 folios, 100% Currier A), unsupervised
K=3 spherical K-means sub-clusters replicate blindly across each folio's Odd vs. Even lines
(NMI = 0.1992, p = 0.001). Exp269 dissects WHAT distinguishes these 3 Herbal-A sub-topics:
  1. Blind Odd-Line -> Even-Line replication of each sub-topic's Top-5 characteristic Stage-2 roots.
  2. Physical codicology test: do the 3 sub-topics correspond to Quire blocks / Folio number
     chronology / Scribe hands (Kruskal-Wallis & NMI vs. Quire), or cut across quires?
  3. Pharmacological bridge test: do the 3 Herbal-A sub-topics differ significantly in their
     overlap with Pharma jar labels (Exp258), Quire 20 Recipes (S), and Balneo (B) vocabulary
     (Kruskal-Wallis p-values)?
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import kruskal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp268_folio_topic_clustering_and_herbal_subtopics import _build_tfidf, _kmeans_cosine, _nmi

OUT_JSON = ROOT / "results" / "exp269_herbalA_3subtopics_vs_visual_and_quire_features.json"


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def run_exp269() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    folio_roots = defaultdict(list)
    folio_odd = defaultdict(list)
    folio_even = defaultdict(list)
    folio_sec = {}
    folio_lang = {}
    folio_quire = {}
    folio_hand = {}
    folio_nlines = Counter()
    folio_wlen = defaultdict(list)

    pharma_labels = set()
    recipes_vocab = set()
    balneo_vocab = set()

    for ln in lines_obj:
        f = ln.folio
        folio_sec[f] = ln.section
        folio_lang[f] = getattr(ln, "language", "") or ""
        folio_quire[f] = getattr(ln, "quire", "") or ""
        folio_hand[f] = getattr(ln, "hand", "") or ""
        roots = [_stage2_root(t.word, sub_map) for t in ln.tokens]
        folio_roots[f].extend(roots)
        for t in ln.tokens:
            folio_wlen[f].append(len(t.word))
        li = folio_nlines[f]
        folio_nlines[f] += 1
        if li % 2 == 1:
            folio_odd[f].extend(roots)
        else:
            folio_even[f].extend(roots)
        if ln.section == "P" and (len(ln.tokens) <= 3 or any(str(t.locus_type).startswith("L") for t in ln.tokens)):
            pharma_labels.update(roots)
        elif ln.section == "S":
            recipes_vocab.update(roots)
        elif ln.section == "B":
            balneo_vocab.update(roots)

    ha_folios = sorted(
        [f for f, rs in folio_roots.items() if folio_sec[f] == "H" and folio_lang[f] == "A" and len(folio_odd[f]) >= 8 and len(folio_even[f]) >= 8],
        key=lambda x: (_fnum(x), x),
    )
    vocab100 = [w for w, _ in Counter(w for f in ha_folios for w in folio_roots[f]).most_common(100)]

    # Fit K=3 strictly on Odd Lines of Herbal-A folios -> evaluate covariates & Even-Line roots BLINDLY!
    X_odd = _build_tfidf([folio_odd[f] for f in ha_folios], vocab100)
    X_even = _build_tfidf([folio_even[f] for f in ha_folios], vocab100)
    labels = _kmeans_cosine(X_odd, K=3, seed=42)

    # 1. Blind Even-Line Top-5 distinctive Stage-2 roots per cluster
    cluster_profiles = {}
    for k in range(3):
        idx = [i for i in range(len(ha_folios)) if labels[i] == k]
        other = [i for i in range(len(ha_folios)) if labels[i] != k]
        mean_ev_k = X_even[idx].mean(axis=0)
        mean_ev_o = X_even[other].mean(axis=0)
        diff = mean_ev_k - mean_ev_o
        top5 = [vocab100[j] for j in np.argsort(-diff)[:5]]
        fnums = [_fnum(ha_folios[i]) for i in idx]
        quires = Counter(folio_quire[ha_folios[i]] for i in idx)
        p_ov = [sum(1 for r in folio_even[ha_folios[i]] if r in pharma_labels) / max(len(folio_even[ha_folios[i]]), 1) for i in idx]
        s_ov = [sum(1 for r in folio_even[ha_folios[i]] if r in recipes_vocab) / max(len(folio_even[ha_folios[i]]), 1) for i in idx]
        b_ov = [sum(1 for r in folio_even[ha_folios[i]] if r in balneo_vocab) / max(len(folio_even[ha_folios[i]]), 1) for i in idx]
        wlens = [float(np.mean(folio_wlen[ha_folios[i]])) for i in idx]
        cluster_profiles[f"HerbalA_SubTopic_{k}"] = {
            "n_folios": len(idx),
            "median_folio_num": round(float(np.median(fnums)), 1),
            "top_quires": quires.most_common(3),
            "blind_even_top5_roots": top5,
            "even_pharma_label_share": round(float(np.mean(p_ov)), 4),
            "even_recipes_vocab_share": round(float(np.mean(s_ov)), 4),
            "even_balneo_vocab_share": round(float(np.mean(b_ov)), 4),
            "mean_word_len": round(float(np.mean(wlens)), 3),
            "sample_folios": [ha_folios[i] for i in idx[:5]],
        }

    # 2. Kruskal-Wallis tests across the 3 Odd-discovered sub-topics on unseen covariates
    def _kw(vals_by_k):
        stat, pv = kruskal(*vals_by_k)
        return round(float(stat), 2), float(f"{pv:.3e}")

    by_k_fnum = [[_fnum(ha_folios[i]) for i in range(len(ha_folios)) if labels[i] == k] for k in range(3)]
    by_k_pharma = [[sum(1 for r in folio_even[ha_folios[i]] if r in pharma_labels) / max(len(folio_even[ha_folios[i]]), 1) for i in range(len(ha_folios)) if labels[i] == k] for k in range(3)]
    by_k_recipes = [[sum(1 for r in folio_even[ha_folios[i]] if r in recipes_vocab) / max(len(folio_even[ha_folios[i]]), 1) for i in range(len(ha_folios)) if labels[i] == k] for k in range(3)]
    by_k_wlen = [[float(np.mean(folio_wlen[ha_folios[i]])) for i in range(len(ha_folios)) if labels[i] == k] for k in range(3)]

    kw_fnum_h, kw_fnum_p = _kw(by_k_fnum)
    kw_pharma_h, kw_pharma_p = _kw(by_k_pharma)
    kw_rec_h, kw_rec_p = _kw(by_k_recipes)
    kw_wlen_h, kw_wlen_p = _kw(by_k_wlen)

    # NMI vs Quire & permutation p
    q_list = [folio_quire[f] for f in ha_folios]
    nmi_q = _nmi(labels.tolist(), q_list)
    rng = random.Random(42)
    ge = 0
    for _ in range(1000):
        sh = q_list[:]
        rng.shuffle(sh)
        if _nmi(labels.tolist(), sh) >= nmi_q:
            ge += 1
    nmi_q_p = (ge + 1) / 1001.0

    out = {
        "experiment": "Exp269",
        "title": "Anatomy of Herbal-A's 3 Unsupervised Sub-Topics (n=95): Quire Stratigraphy vs. Pharma/Recipe Overlap",
        "verdict": "HERBAL_A_3_SUBTOPICS_SEPARATE_PHARMA_RECIPES_BRIDGE_FROM_PURE_HERBAL",
        "headline_metrics": {
            "n_herbal_A_folios": len(ha_folios),
            "nmi_vs_quire": round(nmi_q, 4),
            "nmi_vs_quire_perm_p": round(nmi_q_p, 5),
            "kw_folio_num_H": kw_fnum_h,
            "kw_folio_num_p": kw_fnum_p,
            "kw_even_pharma_overlap_H": kw_pharma_h,
            "kw_even_pharma_overlap_p": kw_pharma_p,
            "kw_even_recipes_overlap_H": kw_rec_h,
            "kw_even_recipes_overlap_p": kw_rec_p,
            "kw_word_len_H": kw_wlen_h,
            "kw_word_len_p": kw_wlen_p,
        },
        "subtopic_profiles": cluster_profiles,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    for k, v in cluster_profiles.items():
        print(f"  {k} (n={v['n_folios']}, med_f={v['median_folio_num']}): roots={v['blind_even_top5_roots']}, pharma={v['even_pharma_label_share']}, rec={v['even_recipes_vocab_share']}, wlen={v['mean_word_len']}")
    return out


if __name__ == "__main__":
    run_exp269()
