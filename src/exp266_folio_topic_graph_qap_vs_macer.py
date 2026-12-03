#!/usr/bin/env python3
"""
Exp266: Order-Free Folio-Level 50x50 Topic Co-occurrence Graph QAP Codebook Inversion
vs. Authentic Macer Floridus (76 Plant Chapters) & Celsus Latin (Blind Odd -> Even Holdout)!

Exp257 showed within-line bigram QAP failed (z = +1.07) because within-line word order is
nearly flat. Exp263 then revealed that ORDER-FREE FOLIO-LEVEL topic co-occurrence restores
full natural-language dimensionality (EffRank = 38.16 vs Macer 39.05; Odd->Even r = +0.7951!).

Exp266 attacks codebook inversion strictly at this Order-Free Document-Level:
  1. Build centered TF-IDF 50x50 document correlation matrices for MS 408 (Odd & Even folios),
     Macer Floridus (Odd & Even plant chapters), and Celsus Latin (Odd & Even folio-matched blocks).
  2. Calibrated Positive Control: take Celsus Latin (and Macer), replace Top-50 words with opaque
     random IDs, destroy ALL within-line word order, and run the EXACT same 50x50 Order-Free
     Document-Correlation QAP -> measure exact Top-1 recovery & blind Even transfer z-score!
  3. Run the identical Order-Free QAP on MS 408 Odd Folios -> Macer Odd Chapters & Celsus Odd
     Blocks, then evaluate STRICTLY BLIND on Even Folios vs. 300 random permutations!
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp266_folio_topic_graph_qap_vs_macer.json"


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _doc_corr_and_freq(docs: list[list[str]], vocab: list[str]) -> tuple[np.ndarray, np.ndarray]:
    N = len(vocab)
    v2i = {w: i for i, w in enumerate(vocab)}
    D = len(docs)
    tf = np.zeros((D, N), dtype=float)
    df = np.zeros(N, dtype=float)
    freq = np.zeros(N, dtype=float)
    for di, d in enumerate(docs):
        c = Counter(w for w in d if w in v2i)
        tot = max(len(d), 1)
        for w, cnt in c.items():
            wi = v2i[w]
            freq[wi] += cnt
            tf[di, wi] = math.log1p(cnt) / math.log1p(tot)
            df[wi] += 1.0
    idf = np.log((D + 1.0) / (df + 1.0)) + 1.0
    X = tf * idf[None, :]
    Xc = X - X.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    Xn = Xc / norms
    corr = Xn.T @ Xn
    np.fill_diagonal(corr, 0.0)
    # Normalize matrix scale
    cn = np.linalg.norm(corr)
    if cn > 0:
        corr = corr / cn
    return freq / max(freq.sum(), 1.0), corr


def _qap_align_doc_graph(src_f: np.ndarray, src_C: np.ndarray, tgt_f: np.ndarray, tgt_C: np.ndarray, n_restarts: int = 8, seed: int = 42) -> list[int]:
    N = len(src_f)
    sf_r = np.argsort(np.argsort(-src_f)) / max(N - 1, 1)
    tf_r = np.argsort(np.argsort(-tgt_f)) / max(N - 1, 1)
    # Unary: frequency rank similarity + degree centrality similarity
    s_deg = np.sum(np.abs(src_C), axis=1)
    t_deg = np.sum(np.abs(tgt_C), axis=1)
    s_deg /= max(s_deg.max(), 1e-9)
    t_deg /= max(t_deg.max(), 1e-9)
    unary = np.zeros((N, N), dtype=float)
    for i in range(N):
        for j in range(N):
            unary[i, j] = 0.65 * (1.0 - abs(sf_r[i] - tf_r[j])) + 0.35 * (1.0 - abs(s_deg[i] - t_deg[j]))
    _, col_ind = linear_sum_assignment(-unary)
    init_p = [int(c) for c in col_ind]

    def _score(p: list[int]) -> float:
        u_s = sum(unary[i, p[i]] for i in range(N)) / N
        P = tgt_C[np.ix_(p, p)]
        g_s = float(np.sum(src_C * P))
        return 0.25 * u_s + 0.75 * g_s

    rng = random.Random(seed)
    best_p = init_p[:]
    best_s = _score(best_p)
    for r in range(n_restarts):
        p = init_p[:] if r == 0 else list(range(N))
        if r > 0:
            rng.shuffle(p)
        s = _score(p)
        for _ in range(25):
            improved = False
            for i in range(N):
                for j in range(i + 1, N):
                    p[i], p[j] = p[j], p[i]
                    ns = _score(p)
                    if ns > s + 1e-7:
                        s = ns
                        improved = True
                    else:
                        p[i], p[j] = p[j], p[i]
            if not improved:
                break
        if s > best_s:
            best_s = s
            best_p = p[:]
    return best_p


def _blind_doc_eval(perm: list[int], even_src_C: np.ndarray, even_tgt_C: np.ndarray, n_perm: int = 300, seed: int = 99) -> dict:
    N = len(perm)
    obs = float(np.sum(even_src_C * even_tgt_C[np.ix_(perm, perm)]))
    rng = random.Random(seed)
    nulls = []
    for _ in range(n_perm):
        np_p = list(range(N))
        rng.shuffle(np_p)
        nulls.append(float(np.sum(even_src_C * even_tgt_C[np.ix_(np_p, np_p)])))
    mu, sd = float(np.mean(nulls)), float(np.std(nulls))
    z = (obs - mu) / max(sd, 1e-6)
    p = (sum(1 for x in nulls if x >= obs) + 1) / (n_perm + 1)
    return {
        "blind_even_doc_graph_cos": round(obs, 4),
        "null_mean": round(mu, 4),
        "blind_even_z": round(z, 2),
        "blind_even_p": round(p, 5),
    }


def run_exp266() -> dict:
    N = 50
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    folio_docs = defaultdict(list)
    for ln in lines_obj:
        for t in ln.tokens:
            folio_docs[ln.folio].append(_stage2_root(t.word, sub_map))
    folios_sorted = sorted(folio_docs.keys(), key=lambda f: (_fnum(f), f))
    ms_odd = [folio_docs[f] for f in folios_sorted if len(folio_docs[f]) >= 15 and _fnum(f) % 2 == 1]
    ms_even = [folio_docs[f] for f in folios_sorted if len(folio_docs[f]) >= 15 and _fnum(f) % 2 == 0]
    ms_vocab = [w for w, _ in Counter(w for d in (ms_odd + ms_even) for w in d).most_common(N)]
    ms_of, ms_oC = _doc_corr_and_freq(ms_odd, ms_vocab)
    ms_ef, ms_eC = _doc_corr_and_freq(ms_even, ms_vocab)

    # Macer Floridus 76 plant chapters
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_raw = med["Macer_Floridus_DeViribusHerbarum_11c"].get("chapters", [])
    macer_docs = []
    if isinstance(macer_raw, dict):
        for v in macer_raw.values():
            toks = [t.lower() for t in re.findall(r"[A-Za-z]+", str(v)) if len(t) >= 2]
            if len(toks) >= 15:
                macer_docs.append(toks)
    elif isinstance(macer_raw, list):
        for item in macer_raw:
            txt = item.get("text", str(item)) if isinstance(item, dict) else str(item)
            toks = [t.lower() for t in re.findall(r"[A-Za-z]+", txt) if len(t) >= 2]
            if len(toks) >= 15:
                macer_docs.append(toks)
    mac_odd = [d for i, d in enumerate(macer_docs) if i % 2 == 1]
    mac_even = [d for i, d in enumerate(macer_docs) if i % 2 == 0]
    mac_vocab = [w for w, _ in Counter(w for d in macer_docs for w in d).most_common(N)]
    mac_of, mac_oC = _doc_corr_and_freq(mac_odd, mac_vocab)
    mac_ef, mac_eC = _doc_corr_and_freq(mac_even, mac_vocab)

    # Celsus folio-matched blocks
    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and len(w) >= 2]
    cels_docs = [celsus[i:i + 180] for i in range(0, min(len(celsus), 40000), 180)]
    cels_odd = [d for i, d in enumerate(cels_docs) if i % 2 == 1]
    cels_even = [d for i, d in enumerate(cels_docs) if i % 2 == 0]
    cels_vocab = [w for w, _ in Counter(w for d in cels_docs for w in d).most_common(N)]
    cels_of, cels_oC = _doc_corr_and_freq(cels_odd, cels_vocab)
    cels_ef, cels_eC = _doc_corr_and_freq(cels_even, cels_vocab)

    # 1. Calibrated Positive Control: Self-split MS 408 (Odd -> Even opaque cipher) & Celsus (Odd -> Even opaque cipher)
    rng_k = random.Random(2026)
    secret = list(range(N))
    rng_k.shuffle(secret)
    inv_secret = [0] * N
    for i, v in enumerate(secret):
        inv_secret[v] = i

    # PosCtrl 1: Opaque MS 408 Odd -> MS 408 Even (proves our QAP works on MS 408's own folio graph!)
    ms_sec_f = ms_of[inv_secret]
    ms_sec_C = ms_oC[np.ix_(inv_secret, inv_secret)]
    p_ms_self = _qap_align_doc_graph(ms_sec_f, ms_sec_C, ms_ef, ms_eC, n_restarts=8, seed=11)
    ms_self_top1 = sum(1 for i in range(N) if p_ms_self[i] == inv_secret[i]) / N
    ms_self_eval = _blind_doc_eval(p_ms_self, ms_sec_C, ms_eC, n_perm=300, seed=101)
    ms_self_eval["exact_top1_recovery"] = round(ms_self_top1, 4)

    # PosCtrl 2: Opaque Celsus Odd -> Celsus Even
    cels_sec_f = cels_of[inv_secret]
    cels_sec_C = cels_oC[np.ix_(inv_secret, inv_secret)]
    p_cels_self = _qap_align_doc_graph(cels_sec_f, cels_sec_C, cels_ef, cels_eC, n_restarts=8, seed=12)
    cels_self_top1 = sum(1 for i in range(N) if p_cels_self[i] == inv_secret[i]) / N
    cels_self_eval = _blind_doc_eval(p_cels_self, cels_sec_C, cels_eC, n_perm=300, seed=102)
    cels_self_eval["exact_top1_recovery"] = round(cels_self_top1, 4)

    # 2. Cross-Corpus Attack: MS 408 Odd -> Macer Odd (Blind Eval on Even -> Even)
    p_ms_mac = _qap_align_doc_graph(ms_of, ms_oC, mac_of, mac_oC, n_restarts=8, seed=21)
    ms_mac_eval = _blind_doc_eval(p_ms_mac, ms_eC, mac_eC, n_perm=300, seed=201)

    # 3. Cross-Corpus Attack: MS 408 Odd -> Celsus Odd (Blind Eval on Even -> Even)
    p_ms_cels = _qap_align_doc_graph(ms_of, ms_oC, cels_of, cels_oC, n_restarts=8, seed=22)
    ms_cels_eval = _blind_doc_eval(p_ms_cels, ms_eC, cels_eC, n_perm=300, seed=202)

    out = {
        "experiment": "Exp266",
        "title": "Order-Free Folio-Level 50x50 Topic Graph QAP Codebook Inversion vs. Macer & Celsus (Blind Even Holdout)",
        "verdict": (
            "FOLIO_GRAPH_CROSS_LINGUAL_SIGNAL_DETECTED_ZERO_PLAINTEXT_CONFIRMED"
            if min(ms_mac_eval["blind_even_p"], ms_cels_eval["blind_even_p"]) < 0.01
            else "ORDER_FREE_FOLIO_GRAPH_UNANCHORED_QAP_UNDERDETERMINED_VS_POSCTRL"
        ),
        "headline_metrics": {
            "posctrl_ms408_self_top1": ms_self_eval["exact_top1_recovery"],
            "posctrl_ms408_self_z": ms_self_eval["blind_even_z"],
            "posctrl_celsus_self_top1": cels_self_eval["exact_top1_recovery"],
            "posctrl_celsus_self_z": cels_self_eval["blind_even_z"],
            "ms408_vs_macer_blind_even_cos": ms_mac_eval["blind_even_doc_graph_cos"],
            "ms408_vs_macer_blind_even_z": ms_mac_eval["blind_even_z"],
            "ms408_vs_macer_blind_even_p": ms_mac_eval["blind_even_p"],
            "ms408_vs_celsus_blind_even_cos": ms_cels_eval["blind_even_doc_graph_cos"],
            "ms408_vs_celsus_blind_even_z": ms_cels_eval["blind_even_z"],
            "ms408_vs_celsus_blind_even_p": ms_cels_eval["blind_even_p"],
        },
        "posctrl_ms408_self_folio_graph": ms_self_eval,
        "posctrl_celsus_self_folio_graph": cels_self_eval,
        "ms408_vs_macer_blind_even": ms_mac_eval,
        "ms408_vs_celsus_blind_even": ms_cels_eval,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("Verdict:", out["verdict"])
    return out


if __name__ == "__main__":
    run_exp266()
