#!/usr/bin/env python3
"""
Exp221: Cross-Author Function-Word & Operator Nomenclator Attack (NO Stop-Word Removal).

Exp219 showed that stripping stop-words leaves content nouns that differ across books
(PosCtrl2 Macer vs. Celsus = 0.0% exact Top-1 despite z=+6.80 topology match).
However, in ANY natural-language isolating Nomenclator, the Top-35 high-frequency
FUNCTION WORDS & RECIPE OPERATORS (`et, in, cum, ad, de, est, non, si, ut, aqua, vino...`)
ARE SHARED ACROSS DIFFERENT AUTHORS of the same language!

Exp221 tests Directed Bigram + Skip-2 + Slot-Position + Frequency QAP on the Top-35
unfiltered words:
  - PosCtrl1 (Cross-Author Latin): Macer Latin Nomenclator vs. Celsus Latin (different books!)
  - PosCtrl2 (Cross-Author Italian): Old Italian split-half Nomenclator vs. held-out Italian
  - Target 1: MS 408 Raw Top-35 words vs. Macer Latin, Celsus Latin, and Old Italian
  - Target 2: MS 408 Peeled Top-35 cores vs. Macer Latin, Celsus Latin, and Old Italian

This directly tests whether MS 408's Top-35 standalone words behave like an isolating
Latin/Italian Nomenclator (sharing cross-author function-word syntax) or whether
grammatical operators are absorbed into productive affixes instead.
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

OUT_JSON = ROOT / "results" / "exp221_function_word_nomenclator_attack.json"


def _build_directed_func_profile(lines: list[list[str]], vocab: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (DirBigram_PMI_norm, Skip2_PMI_norm, node_feats_3d[log_freq, mean_slot, out_entropy])."""
    v2i = {w: i for i, w in enumerate(vocab)}
    n = len(vocab)
    B1 = np.zeros((n, n), dtype=float)
    B2 = np.zeros((n, n), dtype=float)
    cnt = np.zeros(n, dtype=float)
    slot_sum = np.zeros(n, dtype=float)
    for ln in lines:
        L = len(ln)
        if L < 3:
            continue
        for j, w in enumerate(ln):
            if w not in v2i:
                continue
            u = v2i[w]
            cnt[u] += 1.0
            slot_sum[u] += j / max(L - 1, 1)
            if j + 1 < L and ln[j + 1] in v2i:
                B1[u, v2i[ln[j + 1]]] += 1.0
            if j + 2 < L and ln[j + 2] in v2i:
                B2[u, v2i[ln[j + 2]]] += 1.0

    def _to_ppmi_norm(M: np.ndarray) -> np.ndarray:
        tot = M.sum() + 1e-12
        rs = M.sum(axis=1, keepdims=True) + 1e-12
        cs = M.sum(axis=0, keepdims=True) + 1e-12
        pmi = np.maximum(0.0, np.log2((M * tot) / (rs * cs) + 1e-12))
        return pmi / (np.linalg.norm(pmi) + 1e-12)

    P1 = _to_ppmi_norm(B1)
    P2 = _to_ppmi_norm(B2)

    mean_slot = slot_sum / np.maximum(cnt, 1.0)
    # Out-degree transition entropy
    row_p = (B1 + 1e-6) / (B1.sum(axis=1, keepdims=True) + n * 1e-6)
    ent = -np.sum(row_p * np.log2(row_p), axis=1)

    feats = np.column_stack([np.log1p(cnt), mean_slot, ent])
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-8)
    return P1, P2, feats


def _align_directed_qap(
    A1: np.ndarray, A2: np.ndarray, Fa: np.ndarray,
    B1: np.ndarray, B2: np.ndarray, Fb: np.ndarray,
    n_perm: int = 300, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = A1.shape[0]
    dmat = np.linalg.norm(Fa[:, None, :] - Fb[None, :, :], axis=2)
    S_node = np.exp(-0.5 * dmat)

    rng = np.random.default_rng(seed)
    best_score = -1e9
    best_perm = np.arange(n)

    for trial in range(12):
        if trial == 0:
            r, c = linear_sum_assignment(-S_node)
        else:
            r, c = linear_sum_assignment(-(S_node + rng.normal(0.0, 0.25, size=S_node.shape)))
        P = np.zeros((n, n), dtype=float)
        P[r, c] = 1.0
        for _ in range(15):
            # Directed gradient: A P B^T + A^T P B
            grad = (A1 @ P @ B1.T + A1.T @ P @ B1) + 0.5 * (A2 @ P @ B2.T + A2.T @ P @ B2) + 0.15 * S_node
            r2, c2 = linear_sum_assignment(-grad)
            P_new = np.zeros((n, n), dtype=float)
            P_new[r2, c2] = 1.0
            if np.array_equal(P_new, P):
                break
            P = P_new
        sc = float(np.sum((P @ B1) * (A1 @ P)) + 0.5 * np.sum((P @ B2) * (A2 @ P)))
        if sc > best_score:
            best_score = sc
            best_perm = np.argmax(P, axis=1)

    null_scores = []
    for _ in range(n_perm):
        p = rng.permutation(n)
        B1p = B1[np.ix_(p, p)]
        B2p = B2[np.ix_(p, p)]
        s = float(np.sum(A1 * B1p[np.ix_(best_perm, best_perm)]) + 0.5 * np.sum(A2 * B2p[np.ix_(best_perm, best_perm)]))
        null_scores.append(s)
    arr = np.array(null_scores)
    mu, sd = float(arr.mean()), float(arr.std() + 1e-12)
    rel_z = (best_score - mu) / sd
    perm_p = float((np.sum(arr >= best_score) + 1) / (n_perm + 1))

    P_best = np.zeros((n, n), dtype=float)
    P_best[np.arange(n), best_perm] = 1.0
    final_scores = (A1 @ P_best @ B1.T + A1.T @ P_best @ B1) + 0.5 * (A2 @ P_best @ B2.T + A2.T @ P_best @ B2) + 0.15 * S_node

    return best_perm, final_scores, {
        "directed_qap_score": round(best_score, 4),
        "null_mean": round(mu, 4),
        "rel_z": round(rel_z, 3),
        "perm_p": round(perm_p, 5),
    }


def _to_lines(text: str, max_lines: int = 2000) -> list[list[str]]:
    w = re.findall(r"[a-z]+", text.lower())
    return [w[i:i + 8] for i in range(0, min(len(w), max_lines * 8) - 8, 8)][:max_lines]


def run_exp221() -> dict:
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_lines = _to_lines(str(med_lat["Macer_Floridus_DeViribusHerbarum_11c"]), 2000)
    cel_lines = _to_lines((ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"), 2000)
    ita_lines = _to_lines((ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore"), 2000)

    def _top_v(lines, k=35):
        return [w for w, _ in Counter(w for ln in lines for w in ln).most_common(k)]

    mac_v = _top_v(mac_lines, 35)
    cel_v = _top_v(cel_lines, 35)
    ita_v1 = _top_v(ita_lines[:1000], 35)
    ita_v2 = _top_v(ita_lines[1000:], 35)

    # PosCtrl 1: Cross-Author Latin Nomenclator (Macer encoded -> Celsus Latin, NO stop-word removal!)
    rng = np.random.default_rng(42)
    all_mac = sorted({w for ln in mac_lines for w in ln})
    perm_m = rng.permutation(len(all_mac))
    cmap_m = {w: f"m{perm_m[i]:04d}" for i, w in enumerate(all_mac)}
    inv_m = {v: k for k, v in cmap_m.items()}
    mac_nom = [[cmap_m[w] for w in ln] for ln in mac_lines]
    mac_nom_v = _top_v(mac_nom, 35)

    A1, A2, Fa = _build_directed_func_profile(mac_nom, mac_nom_v)
    C1, C2, Fc = _build_directed_func_profile(cel_lines, cel_v)
    p1, sc1, st_pos1 = _align_directed_qap(A1, A2, Fa, C1, C2, Fc, n_perm=300, seed=42)
    shared1 = [i for i, cw in enumerate(mac_nom_v) if inv_m[cw] in cel_v]
    h1_1 = sum(1 for i in shared1 if cel_v[p1[i]] == inv_m[mac_nom_v[i]])
    h1_5 = sum(1 for i in shared1 if inv_m[mac_nom_v[i]] in [cel_v[j] for j in np.argsort(-sc1[i])[:5]])
    st_pos1["n_shared_func_words"] = len(shared1)
    st_pos1["exact_top1_pct"] = round(100.0 * h1_1 / max(len(shared1), 1), 1)
    st_pos1["exact_top5_pct"] = round(100.0 * h1_5 / max(len(shared1), 1), 1)
    st_pos1["recovered_examples"] = [inv_m[mac_nom_v[i]] for i in shared1 if cel_v[p1[i]] == inv_m[mac_nom_v[i]]][:8]

    # PosCtrl 2: Split-Half Old Italian Nomenclator
    I1, I2, Fi1 = _build_directed_func_profile(ita_lines[:1000], ita_v1)
    J1, J2, Fi2 = _build_directed_func_profile(ita_lines[1000:], ita_v2)
    p2, sc2, st_pos2 = _align_directed_qap(I1, I2, Fi1, J1, J2, Fi2, n_perm=300, seed=42)
    shared2 = [i for i, w in enumerate(ita_v1) if w in ita_v2]
    h2_1 = sum(1 for i in shared2 if ita_v2[p2[i]] == ita_v1[i])
    h2_5 = sum(1 for i in shared2 if ita_v1[i] in [ita_v2[j] for j in np.argsort(-sc2[i])[:5]])
    st_pos2["n_shared_func_words"] = len(shared2)
    st_pos2["exact_top1_pct"] = round(100.0 * h2_1 / max(len(shared2), 1), 1)
    st_pos2["exact_top5_pct"] = round(100.0 * h2_5 / max(len(shared2), 1), 1)

    # Target: MS 408 Raw Top-35 & Peeled Top-35
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_raw_lines = [[t.word for t in ln.tokens if t.word.isalpha()] for ln in lines_obj if ln.locus_class == "P"]
    ms_raw_lines = [ln for ln in ms_raw_lines if len(ln) >= 3]
    ms_peel_lines = [[_peel_voynich_core(w) for w in ln] for ln in ms_raw_lines]
    ms_peel_lines = [[c for c in ln if len(c) >= 2] for ln in ms_peel_lines]
    ms_peel_lines = [ln for ln in ms_peel_lines if len(ln) >= 3]

    ms_rv = _top_v(ms_raw_lines, 35)
    ms_pv = _top_v(ms_peel_lines, 35)

    MR1, MR2, Fmr = _build_directed_func_profile(ms_raw_lines, ms_rv)
    MP1, MP2, Fmp = _build_directed_func_profile(ms_peel_lines, ms_pv)
    M1, M2, Fm = _build_directed_func_profile(mac_lines, mac_v)
    It1, It2, Fit = _build_directed_func_profile(ita_lines, _top_v(ita_lines, 35))

    _, _, st_raw_cel = _align_directed_qap(MR1, MR2, Fmr, C1, C2, Fc, n_perm=300, seed=42)
    _, _, st_raw_mac = _align_directed_qap(MR1, MR2, Fmr, M1, M2, Fm, n_perm=300, seed=42)
    _, _, st_raw_ita = _align_directed_qap(MR1, MR2, Fmr, It1, It2, Fit, n_perm=300, seed=42)
    _, _, st_peel_cel = _align_directed_qap(MP1, MP2, Fmp, C1, C2, Fc, n_perm=300, seed=42)
    _, _, st_peel_ita = _align_directed_qap(MP1, MP2, Fmp, It1, It2, Fit, n_perm=300, seed=42)

    res = {
        "experiment": "Exp221_Function_Word_Nomenclator_Attack",
        "positive_controls": {
            "PosCtrl1_CrossAuthor_MacerNom_vs_CelsusLat": st_pos1,
            "PosCtrl2_SplitHalf_OldItalian": st_pos2,
        },
        "ms408_raw_top35": {
            "vs_Celsus_Latin": st_raw_cel,
            "vs_Macer_Latin": st_raw_mac,
            "vs_Old_Italian": st_raw_ita,
        },
        "ms408_peeled_top35": {
            "vs_Celsus_Latin": st_peel_cel,
            "vs_Old_Italian": st_peel_ita,
        },
        "headline_metrics": {
            "posctrl1_crossauthor_latin_top1_pct": st_pos1["exact_top1_pct"],
            "posctrl1_crossauthor_latin_top5_pct": st_pos1["exact_top5_pct"],
            "posctrl1_crossauthor_latin_z": st_pos1["rel_z"],
            "posctrl2_italian_top1_pct": st_pos2["exact_top1_pct"],
            "ms408_raw_vs_celsus_z": st_raw_cel["rel_z"],
            "ms408_raw_vs_celsus_p": st_raw_cel["perm_p"],
            "ms408_raw_vs_italian_z": st_raw_ita["rel_z"],
            "ms408_raw_vs_italian_p": st_raw_ita["perm_p"],
            "ms408_peeled_vs_celsus_z": st_peel_cel["rel_z"],
            "ms408_peeled_vs_celsus_p": st_peel_cel["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp221 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    print("  PosCtrl1 recovered cross-author Latin function words:", st_pos1["recovered_examples"])
    return res


if __name__ == "__main__":
    run_exp221()
