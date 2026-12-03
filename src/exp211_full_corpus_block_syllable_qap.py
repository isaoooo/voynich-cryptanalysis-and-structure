#!/usr/bin/env python3
"""
Exp211: Full-Corpus (10,000-Word) EVA Ligature-Block Bigram vs. Medieval Latin / Old Italian
Syllable-Bigram QAP Alignment (Overcoming Exp206's 12-Word Zodiac Power Ceiling).

In Exp206, EVA ligature blocks matched Latin syllable granularity (2.75 vs 2.25 units/word),
but 12 short Zodiac month names lacked cross-folio syllable overlap (PosCtrl = 8.3%).
Exp211 scales the syllabic/ligature cipher test to 10,000 words:
  1. Builds directed 25x25 within-word unit-transition PMI matrices for:
       - MS 408 EVA Ligature Blocks (`_tokenize_eva_blocks`)
       - Macer Floridus Latin Syllables (`_syllabify_latin`)
       - Old Italian Syllables (`_syllabify_latin`)
  2. Calibrates on a strict Positive Control: Syllable-Encrypted Macer Latin (disjoint
     Odd-half vs. Even-half bijective syllable cipher, Top-25 syllables) using frequency-
     anchored + directed-transition Hungarian/QAP alignment.
  3. Compares MS 408's directed block-transition alignment `RelZ` against Latin & Italian
     syllables vs. 500x random-permutation nulls!
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp206_syllabic_ligature_decipherment_probe import _tokenize_eva_blocks, _syllabify_latin

OUT_JSON = ROOT / "results" / "exp211_full_corpus_block_syllable_qap.json"


def _build_directed_unit_profile(seqs: list[list[str]], k: int = 25) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return Top-K units, (K, 2) [log_freq, mean_rel_pos_in_word], and (K, K) directed transition PMI."""
    cnt = Counter(u for s in seqs for u in s)
    vocab = [u for u, _ in cnt.most_common(k)]
    v2i = {u: i for i, u in enumerate(vocab)}
    pos_sum = np.zeros(k)
    pos_cnt = np.zeros(k)
    M = np.zeros((k, k), dtype=float)
    for s in seqs:
        L = len(s)
        for idx, u in enumerate(s):
            if u in v2i:
                pos_sum[v2i[u]] += idx / max(L - 1, 1)
                pos_cnt[v2i[u]] += 1
        for a, b in zip(s, s[1:]):
            if a in v2i and b in v2i:
                M[v2i[a], v2i[b]] += 1.0
    F = np.zeros((k, 2), dtype=float)
    for i, u in enumerate(vocab):
        F[i, 0] = np.log(cnt[u] + 1.0)
        F[i, 1] = pos_sum[i] / max(pos_cnt[i], 1.0)
    for col in range(2):
        F[:, col] = (F[:, col] - F[:, col].mean()) / (F[:, col].std() + 1e-12)
    tot = M.sum() + 1e-12
    rs = M.sum(axis=1, keepdims=True) + 1e-12
    cs = M.sum(axis=0, keepdims=True) + 1e-12
    P = np.maximum(0.0, np.log2((M * tot) / (rs * cs) + 1e-12))
    P = P / (np.linalg.norm(P) + 1e-12)
    return vocab, F, P


def _align_directed(Fs: np.ndarray, Ps: np.ndarray, Ft: np.ndarray, Pt: np.ndarray, n_perm: int = 500, seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict]:
    diff = Fs[:, None, :] - Ft[None, :, :]
    S_feat = -np.sum(diff ** 2, axis=2)
    S_feat_z = (S_feat - S_feat.mean()) / (S_feat.std() + 1e-12)
    r0, c0 = linear_sum_assignment(-S_feat_z)
    X = np.zeros_like(S_feat_z)
    X[r0, c0] = 1.0
    S = S_feat_z.copy()
    for _ in range(3):
        # Directed transition alignment: outgoing + incoming
        S_tr = Ps @ X @ Pt.T + Ps.T @ X @ Pt
        S_tr_z = (S_tr - S_tr.mean()) / (S_tr.std() + 1e-12)
        S = S_feat_z + 2.5 * S_tr_z
        r1, c1 = linear_sum_assignment(-S)
        X = np.zeros_like(S)
        X[r1, c1] = 1.0
    _, assign = linear_sum_assignment(-S)
    obs_tr = float(np.sum(Ps * Pt[np.ix_(assign, assign)]))

    # Null: permute rows/cols of Pt randomly 500x and measure transition alignment of feature-aligned assignment
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        pr = rng.permutation(Pt.shape[0])
        nulls.append(float(np.sum(Ps * Pt[np.ix_(pr, pr)])))
    na = np.array(nulls)
    z = float((obs_tr - na.mean()) / (na.std() + 1e-12))
    p = float((int(np.sum(na >= obs_tr)) + 1) / (n_perm + 1))
    return assign, S, {"directed_transition_score": round(obs_tr, 4), "null_mean": round(float(na.mean()), 4), "rel_z": round(z, 3), "perm_p": round(p, 5)}


def run_exp211() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_words = [t.word for ln in lines_obj if ln.locus_class == "P" for t in ln.tokens if t.word.isalpha() and len(t.word) >= 2]
    ms_seqs = [_tokenize_eva_blocks(w) for w in ms_words[:10000]]

    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_txt = med_lat["Macer_Floridus_DeViribusHerbarum_11c"]
    if isinstance(mac_txt, list):
        mac_txt = " ".join(str(x) for x in mac_txt)
    mac_w = re.findall(r"[a-z]+", str(mac_txt).lower())[:10000]
    mac_seqs = [_syllabify_latin(w) for w in mac_w]

    ital_w = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())[:10000]
    ital_seqs = [_syllabify_latin(w) for w in ital_w]

    K = 25
    # 1. Positive Control: Disjoint Odd vs. Even Syllable-Encrypted Macer Latin
    mac_odd = mac_seqs[0::2]
    mac_even = mac_seqs[1::2]
    all_syls = sorted({u for s in mac_seqs for u in s})
    rng = random.Random(42)
    codes = [f"S{i:04d}" for i in range(len(all_syls))]
    rng.shuffle(codes)
    smap = dict(zip(all_syls, codes))
    inv_smap = {v: k for k, v in smap.items()}
    enc_even = [[smap[u] for u in s] for s in mac_even]

    vs_p, Fs_p, Ps_p = _build_directed_unit_profile(enc_even, K)
    vt_p, Ft_p, Pt_p = _build_directed_unit_profile(mac_odd, K)
    asg_p, S_p, stat_p = _align_directed(Fs_p, Ps_p, Ft_p, Pt_p, n_perm=500, seed=42)
    elig = sum(1 for u in vs_p if inv_smap.get(u) in vt_p)
    top1 = sum(1 for i, u in enumerate(vs_p) if inv_smap.get(u) in vt_p and vt_p[asg_p[i]] == inv_smap[u])
    top5 = sum(1 for i, u in enumerate(vs_p) if inv_smap.get(u) in vt_p and vt_p.index(inv_smap[u]) in np.argsort(-S_p[i])[:5])
    stat_p["exact_top1_pct"] = round(100.0 * top1 / max(elig, 1), 2)
    stat_p["exact_top5_pct"] = round(100.0 * top5 / max(elig, 1), 2)

    # 2. Real MS 408 EVA Blocks vs. Macer Latin Syllables & Old Italian Syllables
    v_ms, F_ms, P_ms = _build_directed_unit_profile(ms_seqs, K)
    v_mac, F_mac, P_mac = _build_directed_unit_profile(mac_seqs, K)
    v_ita, F_ita, P_ita = _build_directed_unit_profile(ital_seqs, K)

    asg_m, _, stat_ms_mac = _align_directed(F_ms, P_ms, F_mac, P_mac, n_perm=500, seed=43)
    asg_i, _, stat_ms_ita = _align_directed(F_ms, P_ms, F_ita, P_ita, n_perm=500, seed=44)

    res = {
        "experiment": "Exp211_Full_Corpus_Block_vs_Syllable_Directed_QAP",
        "k_units": K,
        "positive_control_syllable_encrypted_macer": stat_p,
        "ms408_blocks_vs_macer_latin_syllables": stat_ms_mac,
        "ms408_blocks_vs_old_italian_syllables": stat_ms_ita,
        "headline_metrics": {
            "posctrl_syllable_top1_pct": stat_p["exact_top1_pct"],
            "posctrl_syllable_top5_pct": stat_p["exact_top5_pct"],
            "posctrl_rel_z": stat_p["rel_z"],
            "ms408_vs_latin_syl_z": stat_ms_mac["rel_z"],
            "ms408_vs_latin_syl_p": stat_ms_mac["perm_p"],
            "ms408_vs_italian_syl_z": stat_ms_ita["rel_z"],
            "ms408_vs_italian_syl_p": stat_ms_ita["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp211 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp211()
