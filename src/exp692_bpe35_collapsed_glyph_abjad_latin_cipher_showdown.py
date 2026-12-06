#!/usr/bin/env python3
"""
Exp692 (Breakthrough 1): Direct Blind 1:1 Symbol-Transition QAP Showdown on BPE-35 & Paleo-L2
Collapsed MS 408 Alphabets vs Abjad Latin & Old Italian (With Cross-Author Positive Controls)
=============================================================================================
Exp690 showed that collapsing multi-stroke EVA units (BPE-35) simultaneously normalizes h2
(1.61->2.37b), word-length skewness (+0.03->+0.84), CV (0.36->0.44), and ECC (88%->73%),
placing MS 408 #1 right next to Abjad_Latin_Celsus (d5D = 1.678).

All prior 1:1 / Abjad cipher attacks (Exp1, 24, 406, 408, 484) operated on RAW EVA characters.
Here we run a strict zero-leakage Odd->Even Top-18 symbol-transition QAP bijection test
DIRECTLY on the collapsed Paleo-L2 and BPE-35 glyph streams:
  - Train bijection strictly on Odd lines (minimizing ||P_src - pi P_tgt pi^T||_F + pos diff)
  - Evaluate BLIND on Even lines using RAW (non-double-centered!) Pearson r of the 18x18
    transition matrix + 200x exact permutation null (avoiding Exp482's double-centering mirage!)
  - Positive Controls: Cross-author encrypted Abjad Latin (Celsus -> Macer) & Normal Latin!
  - Negative Control: Within-word symbol-shuffled MS 408 BPE-35!
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp688_eva_multistroke_glyph_collapse_entropy_and_len_audit import tokenize_paleo
from exp690_690exp_milestone_bpe35_collapsed_ms408_rediagnosis import apply_bpe_k

VOWELS = set("aeiouy")


def build_top_k_matrices(lines_seqs: list[list[list[str]]], k: int = 18):
    """Build Top-K symbol transition probability matrix P[i,j] (row-normalized) + 3-bin pos profile."""
    all_syms = Counter(g for ln in lines_seqs for s in ln for g in s)
    vocab = [g for g, _ in all_syms.most_common(k)]
    idx = {g: i for i, g in enumerate(vocab)}

    def mat_for(subset_lns):
        M = np.zeros((k, k), dtype=float)
        pos = np.zeros((k, 3), dtype=float)
        for ln in subset_lns:
            for s in ln:
                L = len(s)
                for j, g in enumerate(s):
                    if g in idx:
                        gi = idx[g]
                        if L == 1:
                            pos[gi, 1] += 1
                        elif j == 0:
                            pos[gi, 0] += 1
                        elif j == L - 1:
                            pos[gi, 2] += 1
                        else:
                            pos[gi, 1] += 1
                for j in range(L - 1):
                    if s[j] in idx and s[j + 1] in idx:
                        M[idx[s[j]], idx[s[j + 1]]] += 1.0
        # Row-normalize transition probs (Laplace 0.5)
        M_prob = (M + 0.5) / (M.sum(axis=1, keepdims=True) + 0.5 * k)
        pos_prob = (pos + 0.5) / (pos.sum(axis=1, keepdims=True) + 1.5)
        # Also compute symbol bigram MI (Exp484 acid test!)
        tot = M.sum()
        mi = 0.0
        if tot > 0:
            p_xy = M / tot
            p_x = p_xy.sum(axis=1, keepdims=True)
            p_y = p_xy.sum(axis=0, keepdims=True)
            mask = p_xy > 0
            mi = float(np.sum(p_xy[mask] * np.log2(p_xy[mask] / (p_x * p_y)[mask])))
        return M_prob, pos_prob, mi

    odd_lns = [ln for i, ln in enumerate(lines_seqs) if i % 2 == 0]
    even_lns = [ln for i, ln in enumerate(lines_seqs) if i % 2 == 1]
    M_odd, P_odd, mi_odd = mat_for(odd_lns)
    M_even, P_even, mi_even = mat_for(even_lns)
    return vocab, M_odd, P_odd, M_even, P_even, mi_even


def solve_qap_2opt(M_src, P_src, M_tgt, P_tgt, n_restarts: int = 12, seed: int = 692) -> np.ndarray:
    """Fast multi-restart 2-opt QAP solver minimizing Frobenius distance on Odd train matrices."""
    k = M_src.shape[0]
    rng = np.random.default_rng(seed)

    def cost(perm):
        Mp = M_tgt[np.ix_(perm, perm)]
        Pp = P_tgt[perm]
        return float(np.sum((M_src - Mp) ** 2) + 0.15 * np.sum((P_src - Pp) ** 2))

    best_perm = np.arange(k)
    best_c = cost(best_perm)
    for r in range(n_restarts):
        perm = np.arange(k) if r == 0 else rng.permutation(k)
        cur_c = cost(perm)
        improved = True
        iters = 0
        while improved and iters < 30:
            improved = False
            iters += 1
            for i in range(k):
                for j in range(i + 1, k):
                    perm[i], perm[j] = perm[j], perm[i]
                    nc = cost(perm)
                    if nc < cur_c - 1e-10:
                        cur_c = nc
                        improved = True
                    else:
                        perm[i], perm[j] = perm[j], perm[i]
        if cur_c < best_c:
            best_c = cur_c
            best_perm = perm.copy()
    return best_perm


def eval_pair(name: str, src_pack, tgt_pack, true_perm=None, seed: int = 692) -> dict:
    v_s, M_s_o, P_s_o, M_s_e, P_s_e, mi_s = src_pack
    v_t, M_t_o, P_t_o, M_t_e, P_t_e, mi_t = tgt_pack

    # Fit permutation strictly on Odd lines
    perm = solve_qap_2opt(M_s_o, P_s_o, M_t_o, P_t_o, n_restarts=12, seed=seed)

    # Evaluate BLIND on Even lines (raw off-diagonal + full matrix Pearson r)
    M_t_aligned = M_t_e[np.ix_(perm, perm)]
    r_even, _ = pearsonr(M_s_e.ravel(), M_t_aligned.ravel())
    r_pos, _ = pearsonr(P_s_e.ravel(), P_t_e[perm].ravel())

    # 200x exact random-permutation null on Even lines
    rng = np.random.default_rng(seed + 100)
    k = len(perm)
    null_rs = []
    for _ in range(200):
        rp = rng.permutation(k)
        nr, _ = pearsonr(M_s_e.ravel(), M_t_e[np.ix_(rp, rp)].ravel())
        null_rs.append(float(nr))
    mu_n, sd_n = float(np.mean(null_rs)), float(np.std(null_rs))
    z_even = (float(r_even) - mu_n) / sd_n if sd_n > 1e-9 else 0.0
    p_even = float((1 + sum(v >= float(r_even) for v in null_rs)) / 201.0)

    exact_acc = None
    if true_perm is not None:
        # true_perm maps src index -> tgt index; check match with vocab identity
        exact_acc = round(100.0 * sum(v_t[perm[i]] == true_perm[v_s[i]] for i in range(k)) / k, 1)

    return {
        "pair": name,
        "src_symbol_mi_bits": round(mi_s, 3),
        "tgt_symbol_mi_bits": round(mi_t, 3),
        "blind_even_trans_r": round(float(r_even), 4),
        "blind_even_pos_r": round(float(r_pos), 4),
        "null_mean_r": round(mu_n, 4),
        "blind_even_perm_z": round(float(z_even), 2),
        "blind_even_perm_p": round(p_even, 4),
        "exact_symbol_acc_pct": exact_acc,
    }


def run_exp692() -> dict:
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = [[t.word for t in ln.tokens] for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    lat_cels = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:34800]
    ita_old = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())[:34800]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    lat_macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]

    def wrap8(ws):
        return [ws[i:i + 8] for i in range(0, len(ws) - 8, 8)]

    def to_abjad(ws):
        return ["".join(c for c in w if c not in VOWELS) or w[0] for w in ws]

    ms_paleo2 = [[tokenize_paleo(w, 2) for w in ln] for ln in ms_lines]
    ms_bpe35 = apply_bpe_k(ms_lines, 35)

    # Shuffled-within-word NegCtrl of MS 408 BPE-35
    rng_sh = np.random.default_rng(6920)
    ms_bpe35_shuf = []
    for ln in ms_bpe35:
        nln = []
        for s in ln:
            sc = s.copy()
            rng_sh.shuffle(sc)
            nln.append(sc)
        ms_bpe35_shuf.append(nln)

    abj_cels_lns = [[list(w) for w in ln] for ln in wrap8(to_abjad(lat_cels))]
    abj_macer_lns = [[list(w) for w in ln] for ln in wrap8(to_abjad(lat_macer))]
    norm_cels_lns = [[list(w) for w in ln] for ln in wrap8(lat_cels)]
    norm_macer_lns = [[list(w) for w in ln] for ln in wrap8(lat_macer)]
    abj_ita_lns = [[list(w) for w in ln] for ln in wrap8(to_abjad(ita_old))]

    # Encrypt Abjad Macer & Normal Macer with a random monoalphabetic cipher for honest Positive Controls!
    rng_enc = np.random.default_rng(6929)
    abc = list("abcdefghijklmnopqrstuvwxyz")
    enc_perm = rng_enc.permutation(abc)
    enc_map = {a: b for a, b in zip(abc, enc_perm)}
    dec_map = {b: a for a, b in zip(abc, enc_perm)}
    enc_abj_macer = [[[enc_map.get(c, c) for c in w] for w in ln] for ln in abj_macer_lns]
    enc_norm_macer = [[[enc_map.get(c, c) for c in w] for w in ln] for ln in norm_macer_lns]

    p_ms_p2 = build_top_k_matrices(ms_paleo2, k=18)
    p_ms_b35 = build_top_k_matrices(ms_bpe35, k=18)
    p_ms_shuf = build_top_k_matrices(ms_bpe35_shuf, k=18)
    p_abj_cels = build_top_k_matrices(abj_cels_lns, k=18)
    p_norm_cels = build_top_k_matrices(norm_cels_lns, k=18)
    p_abj_ita = build_top_k_matrices(abj_ita_lns, k=18)
    p_enc_abj_mac = build_top_k_matrices(enc_abj_macer, k=18)
    p_enc_norm_mac = build_top_k_matrices(enc_norm_macer, k=18)

    comparisons = [
        eval_pair("PosCtrl_EncAbjadMacer_vs_AbjadCelsus", p_enc_abj_mac, p_abj_cels, true_perm=dec_map, seed=6921),
        eval_pair("PosCtrl_EncNormMacer_vs_NormCelsus", p_enc_norm_mac, p_norm_cels, true_perm=dec_map, seed=6922),
        eval_pair("MS408_BPE35_vs_Abjad_Latin", p_ms_b35, p_abj_cels, seed=6923),
        eval_pair("MS408_PaleoL2_vs_Abjad_Latin", p_ms_p2, p_abj_cels, seed=6924),
        eval_pair("MS408_BPE35_vs_Abjad_OldItalian", p_ms_b35, p_abj_ita, seed=6925),
        eval_pair("MS408_PaleoL2_vs_Normal_Latin", p_ms_p2, p_norm_cels, seed=6926),
        eval_pair("NegCtrl_ShufMS408_BPE35_vs_AbjadLat", p_ms_shuf, p_abj_cels, seed=6927),
    ]

    out = {
        "experiment": "Exp692 (Breakthrough 1): Direct Blind Odd->Even Top-18 Symbol-Transition QAP on BPE-35 & Paleo-L2 MS 408 vs Abjad Latin",
        "comparisons": comparisons,
        "summary": {
            "posctrl_abjad_blind_r": comparisons[0]["blind_even_trans_r"],
            "posctrl_abjad_exact_acc_pct": comparisons[0]["exact_symbol_acc_pct"],
            "posctrl_norm_blind_r": comparisons[1]["blind_even_trans_r"],
            "posctrl_norm_exact_acc_pct": comparisons[1]["exact_symbol_acc_pct"],
            "ms408_bpe35_vs_abjad_r": comparisons[2]["blind_even_trans_r"],
            "ms408_bpe35_vs_abjad_z": comparisons[2]["blind_even_perm_z"],
            "ms408_paleo2_vs_abjad_r": comparisons[3]["blind_even_trans_r"],
            "ms408_paleo2_vs_abjad_z": comparisons[3]["blind_even_perm_z"],
            "negctrl_shuf_bpe35_r": comparisons[6]["blind_even_trans_r"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp692_bpe35_collapsed_glyph_abjad_latin_cipher_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 102)
    print("EXP692 — DIRECT BLIND TOP-18 SYMBOL QAP ON BPE-35 & PALEO-L2 MS 408 vs ABJAD LATIN")
    print("=" * 102)
    print(f"{'Comparison':38s} | {'SrcMI':>5s} | {'EvenR':>6s} | {'PosR':>6s} | {'PermZ':>6s} | {'PermP':>6s} | {'Acc%':>5s}")
    print("-" * 102)
    for c in comparisons:
        acc_s = f"{c['exact_symbol_acc_pct']:5.1f}" if c["exact_symbol_acc_pct"] is not None else "  N/A"
        print(f"{c['pair']:38s} | {c['src_symbol_mi_bits']:5.3f} | {c['blind_even_trans_r']:+6.3f} | {c['blind_even_pos_r']:+6.3f} | {c['blind_even_perm_z']:+6.2f} | {c['blind_even_perm_p']:6.4f} | {acc_s}")
    return out


if __name__ == "__main__":
    run_exp692()
