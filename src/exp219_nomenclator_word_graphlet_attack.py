#!/usr/bin/env python3
"""
Exp219: Word-Level Nomenclator Attack — Higher-Order Co-Occurrence & 3-Word Triad
Graphlet Alignment on Peeled Content Cores (PosCtrl vs. MS 408 H+P+S Cores).

Because Exp218 showed MS 408's peeled cores obey open-vocabulary Heaps/Fano laws 1.76x
closer to Class [11] (Productive-Affix Nomenclator) than Class [12] (Finite Notation),
Exp219 tests whether a word-level Nomenclator can be cracked without character/syllable
alignment using strictly word-level graph invariants that survive opaque codebook substitution:
  (1) Pairwise positive PMI matrix (within-line / window=4 co-occurrence)
  (2) Higher-order 2-hop PMI matrix (shared neighborhood / 3-word triad closure)
  (3) Node graphlet profile: [log-freq, PMI degree, local weighted triangle clustering]

Calibrated against TWO positive controls before attacking MS 408:
  - PosCtrl_1 (Same-Text Nomenclator): Macer Latin encoded via Exp216 Nomenclator vs. Macer
  - PosCtrl_2 (Cross-Author Nomenclator): Macer Nomenclator vs. Celsus Latin (different book,
    same language & medical domain — the realistic regime for an unknown medieval Latin text!)
Then attacks MS 408's Top-40 peeled H+P+S cores against Macer, Celsus, and Apicius Latin.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp216_renaissance_nomenclator_cipher_test import _encode_renaissance_nomenclator

OUT_JSON = ROOT / "results" / "exp219_nomenclator_word_graphlet_attack.json"

LATIN_STOP = {
    "et", "in", "est", "cum", "quod", "non", "per", "vel", "aut", "sed",
    "hoc", "haec", "qui", "quae", "si", "ut", "ex", "ad", "de", "ab",
    "vel", "nec", "ita", "nam", "enim", "quoque", "tamen", "quam", "esse",
    "sunt", "eius", "eum", "eam", "eos", "eas", "hunc", "hanc", "illo",
}


def _build_word_graphlet(lines: list[list[str]], vocab: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (PMI_1hop, PMI_2hop_norm, node_feat_3d) for vocab."""
    v2i = {w: i for i, w in enumerate(vocab)}
    n = len(vocab)
    M = np.zeros((n, n), dtype=float)
    cnt = np.zeros(n, dtype=float)
    for ln in lines:
        idxs = [v2i[w] for w in ln if w in v2i]
        for idx in idxs:
            cnt[idx] += 1.0
        for a in range(len(idxs)):
            for b in range(a + 1, min(a + 5, len(idxs))):
                u, v = idxs[a], idxs[b]
                if u != v:
                    M[u, v] += 1.0
                    M[v, u] += 1.0
    tot = M.sum() + 1e-12
    rs = M.sum(axis=1, keepdims=True) + 1e-12
    cs = M.sum(axis=0, keepdims=True) + 1e-12
    pmi = np.maximum(0.0, np.log2((M * tot) / (rs * cs) + 1e-12))
    np.fill_diagonal(pmi, 0.0)
    # Normalize PMI matrix
    pmi_n = pmi / (np.linalg.norm(pmi) + 1e-12)

    # 2-hop triad closure matrix: (PMI @ PMI) capturing 3-word triangles
    tri = pmi @ pmi
    np.fill_diagonal(tri, 0.0)
    tri_n = tri / (np.linalg.norm(tri) + 1e-12)

    # Node features: [log-freq, pmi_degree, weighted_triangle_strength]
    deg = pmi.sum(axis=1)
    tri_diag = np.diag(pmi @ pmi @ pmi)
    feats = np.column_stack([
        np.log1p(cnt),
        deg,
        np.cbrt(np.maximum(tri_diag, 0.0)),
    ])
    # Z-score columns
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-8)
    return pmi_n, tri_n, feats


def _graphlet_qap_align(
    A1: np.ndarray, A2: np.ndarray, Fa: np.ndarray,
    B1: np.ndarray, B2: np.ndarray, Fb: np.ndarray,
    n_perm: int = 300, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Iterative spectral/graphlet FAQ alignment maximizing tr(P A1 P^T B1) + 0.5 tr(P A2 P^T B2)."""
    n = A1.shape[0]
    # Node similarity from standardized graphlet features (Euclidean -> Gaussian sim)
    dmat = np.linalg.norm(Fa[:, None, :] - Fb[None, :, :], axis=2)
    S_node = np.exp(-0.5 * dmat)

    # Multi-start Frank-Wolfe / iterative Hungarian refinement
    best_score = -1e9
    best_perm = np.arange(n)
    rng = np.random.default_rng(seed)

    # Combined relational kernel
    KA = A1 + 0.5 * A2
    KB = B1 + 0.5 * B2

    for trial in range(12):
        if trial == 0:
            r, c = linear_sum_assignment(-S_node)
        else:
            noise = rng.normal(0.0, 0.25, size=S_node.shape)
            r, c = linear_sum_assignment(-(S_node + noise))
        P = np.zeros((n, n), dtype=float)
        P[r, c] = 1.0
        for _ in range(15):
            grad = KA @ P @ KB.T + 0.15 * S_node
            r2, c2 = linear_sum_assignment(-grad)
            P_new = np.zeros((n, n), dtype=float)
            P_new[r2, c2] = 1.0
            if np.array_equal(P_new, P):
                break
            P = P_new
        sc = float(np.sum((P @ KB) * (KA @ P)))
        if sc > best_score:
            best_score = sc
            best_perm = np.argmax(P, axis=1)

    # Permutation null on KB
    null_scores = []
    for _ in range(n_perm):
        p = rng.permutation(n)
        KB_p = KB[np.ix_(p, p)]
        null_scores.append(float(np.sum(KA[np.ix_(np.arange(n), np.arange(n))] * KB_p[np.ix_(best_perm, best_perm)])))
    null_arr = np.array(null_scores)
    mu, sd = float(null_arr.mean()), float(null_arr.std() + 1e-12)
    rel_z = (best_score - mu) / sd
    perm_p = float((np.sum(null_arr >= best_score) + 1) / (n_perm + 1))

    # Build Top-5 ranking matrix from final gradient
    P_best = np.zeros((n, n), dtype=float)
    P_best[np.arange(n), best_perm] = 1.0
    final_scores = KA @ P_best @ KB.T + 0.15 * S_node

    return best_perm, final_scores, {
        "graphlet_qap_score": round(best_score, 4),
        "null_mean": round(mu, 4),
        "rel_z": round(rel_z, 3),
        "perm_p": round(perm_p, 5),
    }


def _extract_latin_content_lines(text: str, max_lines: int = 1500) -> list[list[str]]:
    words = [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4 and w not in LATIN_STOP]
    stems = [w[:4] for w in words]
    return [stems[i:i + 8] for i in range(0, min(len(stems), max_lines * 8) - 8, 8)][:max_lines]


def run_exp219() -> dict:
    # Load Latin corpora
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_lines = _extract_latin_content_lines(str(med_lat["Macer_Floridus_DeViribusHerbarum_11c"]), 1500)
    api_lines = _extract_latin_content_lines(str(med_lat["Apicius_DeReCoquinaria_LibriI_III"]), 1500)
    cel_lines = _extract_latin_content_lines((ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"), 1500)

    # Top-40 content stems per Latin corpus
    def _top_vocab(lines, k=40):
        c = Counter(w for ln in lines for w in ln)
        return [w for w, _ in c.most_common(k)]

    mac_v = _top_vocab(mac_lines, 40)
    cel_v = _top_vocab(cel_lines, 40)
    api_v = _top_vocab(api_lines, 40)

    # PosCtrl 1: Same-Text Nomenclator (Macer encoded via Exp216 Nomenclator -> peeled -> aligned to Macer)
    # Build deterministic 1:1 opaque root codebook for Macer stems
    rng = np.random.default_rng(42)
    mac_all_stems = sorted({w for ln in mac_lines for w in ln})
    perm_idx = rng.permutation(len(mac_all_stems))
    code_map = {st: f"c{perm_idx[i]:04d}" for i, st in enumerate(mac_all_stems)}
    inv_code = {v: k for k, v in code_map.items()}
    # Split Macer into Odd/Even lines so PosCtrl 1 tests genuine held-out generalization (not tautological identical matrix!)
    mac_nom_odd = [[code_map[w] for w in ln] for i, ln in enumerate(mac_lines) if i % 2 == 0]
    mac_lat_even = [ln for i, ln in enumerate(mac_lines) if i % 2 == 1]

    nom_v = _top_vocab(mac_nom_odd, 40)
    # Align on shared top-40 (actually evaluate exact hit rate when true word is in target vocab)
    A1, A2, Fa = _build_word_graphlet(mac_nom_odd, nom_v)
    B1, B2, Fb = _build_word_graphlet(mac_lat_even, mac_v)
    p1, sc1, st_pos1 = _graphlet_qap_align(A1, A2, Fa, B1, B2, Fb, n_perm=300, seed=42)
    # Measure Top-1 and Top-5 recovery on stems present in both top-40s
    in_both = [i for i, cw in enumerate(nom_v) if inv_code[cw] in mac_v]
    hits1 = sum(1 for i in in_both if mac_v[p1[i]] == inv_code[nom_v[i]])
    hits5 = sum(1 for i in in_both if inv_code[nom_v[i]] in [mac_v[j] for j in np.argsort(-sc1[i])[:5]])
    st_pos1["n_overlapping_top40"] = len(in_both)
    st_pos1["exact_top1_pct"] = round(100.0 * hits1 / max(len(in_both), 1), 1)
    st_pos1["exact_top5_pct"] = round(100.0 * hits5 / max(len(in_both), 1), 1)

    # PosCtrl 2: Cross-Author Nomenclator (Macer Nomenclator vs. Celsus Latin)
    C1, C2, Fc = _build_word_graphlet(cel_lines, cel_v)
    nom_full = [[code_map[w] for w in ln] for ln in mac_lines]
    nom_v_full = _top_vocab(nom_full, 40)
    Af1, Af2, Faf = _build_word_graphlet(nom_full, nom_v_full)
    p2, sc2, st_pos2 = _graphlet_qap_align(Af1, Af2, Faf, C1, C2, Fc, n_perm=300, seed=42)
    in_both2 = [i for i, cw in enumerate(nom_v_full) if inv_code[cw] in cel_v]
    hits2_1 = sum(1 for i in in_both2 if cel_v[p2[i]] == inv_code[nom_v_full[i]])
    hits2_5 = sum(1 for i in in_both2 if inv_code[nom_v_full[i]] in [cel_v[j] for j in np.argsort(-sc2[i])[:5]])
    st_pos2["n_overlapping_top40"] = len(in_both2)
    st_pos2["exact_top1_pct"] = round(100.0 * hits2_1 / max(len(in_both2), 1), 1)
    st_pos2["exact_top5_pct"] = round(100.0 * hits2_5 / max(len(in_both2), 1), 1)

    # Target: MS 408 H+P+S Peeled Content Cores
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_hps_lines = []
    for ln in lines_obj:
        if ln.locus_class != "P" or ln.section not in ("H", "P", "S"):
            continue
        peel = [_peel_voynich_core(t.word) for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        peel = [c for c in peel if len(c) >= 2]
        if len(peel) >= 3:
            ms_hps_lines.append(peel)
    ms_v = _top_vocab(ms_hps_lines, 40)
    M1, M2, Fm = _build_word_graphlet(ms_hps_lines, ms_v)

    B1_full, B2_full, Fb_full = _build_word_graphlet(mac_lines, mac_v)
    Ap1, Ap2, Fap = _build_word_graphlet(api_lines, api_v)

    _, _, st_ms_mac = _graphlet_qap_align(M1, M2, Fm, B1_full, B2_full, Fb_full, n_perm=300, seed=42)
    _, _, st_ms_cel = _graphlet_qap_align(M1, M2, Fm, C1, C2, Fc, n_perm=300, seed=42)
    _, _, st_ms_api = _graphlet_qap_align(M1, M2, Fm, Ap1, Ap2, Fap, n_perm=300, seed=42)

    res = {
        "experiment": "Exp219_Nomenclator_Word_Graphlet_Attack",
        "positive_controls": {
            "PosCtrl1_Heldout_SameText_Macer_Nomenclator": st_pos1,
            "PosCtrl2_CrossAuthor_Macer_Nom_vs_Celsus_Latin": st_pos2,
        },
        "ms408_hps_top40_vs_latin": {
            "MS408_HPS_vs_Macer_Latin": st_ms_mac,
            "MS408_HPS_vs_Celsus_Latin": st_ms_cel,
            "MS408_HPS_vs_Apicius_Latin": st_ms_api,
        },
        "headline_metrics": {
            "posctrl1_sametext_z": st_pos1["rel_z"],
            "posctrl1_sametext_top1_pct": st_pos1["exact_top1_pct"],
            "posctrl1_sametext_top5_pct": st_pos1["exact_top5_pct"],
            "posctrl2_crossauthor_z": st_pos2["rel_z"],
            "posctrl2_crossauthor_top1_pct": st_pos2["exact_top1_pct"],
            "ms408_vs_macer_graphlet_z": st_ms_mac["rel_z"],
            "ms408_vs_macer_graphlet_p": st_ms_mac["perm_p"],
            "ms408_vs_celsus_graphlet_z": st_ms_cel["rel_z"],
            "ms408_vs_celsus_graphlet_p": st_ms_cel["perm_p"],
            "ms408_vs_apicius_graphlet_z": st_ms_api["rel_z"],
            "ms408_vs_apicius_graphlet_p": st_ms_api["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp219 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp219()
