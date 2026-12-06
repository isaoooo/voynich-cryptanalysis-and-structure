#!/usr/bin/env python3
"""
Exp703 (Core Decipherment/Origin Bet):
Part A — Forward Test: Does a 100%-Lossless Stem-Invariant Stateful-Affix Cipher Over Real Latin
         Pass ALL 6/6 Gates of Dual-Debiased MS 408 (Solving Exp700's CV/Fano Wall)?
Part B — Inverse Test: Stripping Stateful Boundary Affixes from Comma-Fused MS 408 vs.
         Positive-Control Stripped Cipher-Latin & 5 Authentic Natural Languages
==================================================================================================
Exp700 showed that Polygraphia column tables (1/6) and Latin boundary sandhi (sdL1 = -6.0/-9.8)
fail to reproduce dual-debiased MS 408 (6/6), while a whole-word 2-table stateful cipher over real
Latin reproduced the hardest triad (wrap=0%, sdL1=+17.1, sdL2=-4.9) but broke CV (0.29) and Fano
burstiness (1.03 vs 1.21) because splitting every word into 2 disjoint cipher tables halved repetition.

Part A tests whether keeping EACH LATIN WORD'S STEM INVARIANT (preserving Fano & CV) while switching
ONLY its boundary affix (0-char bare vs short/long prefix+suffix) based on the previous word's ending
achieves 6/6 gates on Exp700's benchmark WITH 100.0% lossless keyed decryption.

Part B tests the INVERSE decipherment direction:
  Strip boundary affixes from (1) PosCtrl_Stripped_CipherLatin (ground-truth check) and
  (2) MS408_CommaFused_PeeledStems, then compare both against 5 authentic natural languages
  (Latin Macer, Latin Apicius, Latin Celsus, Old Italian Dante, Mandarin Pinyin Bencao) on:
    - 5D stem-layer profile (Zipf slope, stem length CV, stem Fano burstiness,
      top-50 stem co-occurrence antisymmetry%, and cross-line stem wrap-MI retention%),
    - Direct blind Odd->Even Top-20 stem co-occurrence QAP alignment.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp698_non_comma_seam_coupling_drivers_after_100pct_fusion import fuse_commas
from exp700_700exp_milestone_dual_debiased_mechanism_showdown import (
    boundary_mi,
    bpe_collapse_lines,
    clean_alpha_lines,
    evaluate_7metrics,
    fano_burstiness,
)


def make_stem_invariant_stateful_affix_cipher(latin_lines: list[list[str]], seed: int = 703) -> tuple[list[list[str]], list[list[str]], float]:
    """
    100%-Lossless Stem-Invariant Stateful-Affix Cipher over authentic 1-line Latin.
    - Every Latin word w gets ONE invariant cipher stem S(w) (preserving natural word-length CV & Fano!).
    - Boundary affixes switch based on state s_j (determined solely by previous ciphertext token's final char):
        state 0 -> bare (no prefix) + short ending in {'a','o','r','l'}
        state 1 -> prefix in {'q','k','t'} + stem + ending in {'y','n','d','s'}
      With 25% deterministic state-flip parity per stem so state transitions naturally within a line,
      resetting to state 0 at every line break.
    - Returns (cipher_lines, stripped_stem_lines, keyed_decryption_acc_pct).
    """
    rng = np.random.default_rng(seed)
    alpha = list("abcdefghijklmnopqrstuvwxyz")
    perm = list(alpha)
    rng.shuffle(perm)
    mp = {a: b for a, b in zip(alpha, perm)}

    # Reserve boundary-affix marker characters that never collide with stem boundaries
    short_ends = ["a", "o", "r", "l"]
    long_ends = ["y", "n", "d", "s"]
    long_prefs = ["q", "k", "t"]
    long_end_set = set(long_ends)

    vocab = sorted({w for ln in latin_lines for w in ln})
    stem_enc, stem_dec = {}, {}
    flip_flag = {}

    for idx, w in enumerate(vocab):
        # Preserve original word length variation (compressed ~0.65x like BPE/abjad)
        raw_s = "".join(mp.get(c, c) for c in w)
        # Keep stem chars strictly outside prefix/ending marker collision by encoding stem unambiguously
        # Length tracks original Latin word length proportionally -> preserves CV!
        tlen = max(1, int(round(len(raw_s) * 0.55)))
        st = raw_s[:tlen]
        # Avoid starting with q/k/t so prefix stripping is 100% unambiguous
        if st[0] in ("q", "k", "t"):
            st = "c" + st[1:]
        salt = 0
        while st in stem_dec:
            salt += 1
            ch = alpha[salt % 26]
            if ch in ("q", "k", "t"):
                ch = "x"
            st = st + ch
        stem_enc[w] = st
        stem_dec[st] = w
        flip_flag[w] = (idx % 4 == 0)  # 25% flip state, 75% stay -> positive lag-1, decaying lag-2

    enc_lines = []
    peeled_lines = []
    tot_w, exact_w = 0, 0
    for ln in latin_lines:
        state = 0  # physical line-break reset
        cln = []
        pln = []
        for idx_w, w in enumerate(ln):
            st = stem_enc[w]
            # Choose ending based on (state, flip_flag)
            next_state = (1 - state) if flip_flag[w] else state
            end_ch = long_ends[hash(w) % len(long_ends)] if next_state == 1 else short_ends[hash(w) % len(short_ends)]
            if state == 1:
                pref_ch = long_prefs[hash(w) % len(long_prefs)]
                cw = pref_ch + st + end_ch
            else:
                cw = st + end_ch
            cln.append(cw)

            # Blind decoder (uses ONLY ciphertext cw and dec_state tracked from prev cw[-1])
            dec_st = cw[1:-1] if state == 1 else cw[:-1]
            pln.append(dec_st)
            tot_w += 1
            if stem_dec.get(dec_st) == w:
                exact_w += 1

            state = 1 if cw[-1] in long_end_set else 0

        enc_lines.append(cln)
        peeled_lines.append(pln)

    return enc_lines, peeled_lines, 100.0 * exact_w / max(1, tot_w)


def stem_5d_profile(name: str, lines: list[list[str]]) -> dict:
    """Compute 5 structural fingerprints on the stripped stem / word layer."""
    lines = [ln for ln in lines if len(ln) >= 3]
    words = [w for ln in lines for w in ln if w]
    cnt = Counter(words)
    # 1. Zipf slope (log freq vs log rank for ranks 5..500)
    freqs = sorted(cnt.values(), reverse=True)
    r_hi = min(500, len(freqs))
    ranks = np.arange(5, r_hi + 1, dtype=float)
    ys = np.array(freqs[4:r_hi], dtype=float)
    zipf_slope = float(np.polyfit(np.log(ranks), np.log(ys), 1)[0]) if len(ranks) >= 10 else -1.0

    # 2. Length CV
    lens = np.array([len(w) for w in words], dtype=float)
    cv = float(lens.std() / lens.mean()) if lens.mean() > 0 else 0.0

    # 3. Fano burstiness (100-word blocks)
    fano = fano_burstiness(lines, block_size=100)

    # 4. Top-50 stem co-occurrence antisymmetry % (fraction of variance in M - M^T vs M + M^T)
    top50 = [w for w, _ in cnt.most_common(50)]
    t2i = {w: i for i, w in enumerate(top50)}
    M = np.zeros((len(top50), len(top50)), dtype=float)
    for ln in lines:
        for j in range(len(ln) - 1):
            a, b = ln[j], ln[j + 1]
            if a in t2i and b in t2i:
                M[t2i[a], t2i[b]] += 1.0
    # Convert to PMI-like log(1+M)
    L = np.log1p(M)
    S = 0.5 * (L + L.T)
    A = 0.5 * (L - L.T)
    denom = float(np.sum(S * S) + np.sum(A * A))
    antisym_pct = 100.0 * float(np.sum(A * A)) / denom if denom > 1e-9 else 0.0

    # 5. Cross-line wrap retention % of stem boundary MI
    in_p = [(ln[j], ln[j + 1]) for ln in lines for j in range(len(ln) - 1)]
    wr_p = [(lines[i][-1], lines[i + 1][0]) for i in range(len(lines) - 1)]
    in_mi = boundary_mi(in_p)
    wr_mi = boundary_mi(wr_p)
    wrap_ret = 100.0 * wr_mi / in_mi if in_mi > 1e-4 else 100.0

    return {
        "name": name,
        "n_tokens": len(words),
        "vocab_V": len(cnt),
        "zipf_slope": round(zipf_slope, 3),
        "len_cv": round(cv, 3),
        "fano_burstiness": round(fano, 3),
        "top50_antisym_pct": round(antisym_pct, 2),
        "wrap_ret_pct": round(wrap_ret, 1),
    }


def blind_top20_qap(src_lines: list[list[str]], tgt_lines: list[list[str]], n_perm: int = 200, seed: int = 7030) -> dict:
    """Fit Top-20 stem co-occurrence alignment on Odd lines (Hungarian on row/col profiles + 2-opt), evaluate blind on Even lines."""
    def _mat(lns, vocab):
        v2i = {w: i for i, w in enumerate(vocab)}
        M = np.zeros((len(vocab), len(vocab)), dtype=float)
        for ln in lns:
            for j in range(len(ln) - 1):
                a, b = ln[j], ln[j + 1]
                if a in v2i and b in v2i:
                    M[v2i[a], v2i[b]] += 1.0
        # Row-normalize log1p
        L = np.log1p(M)
        np.fill_diagonal(L, 0.0)
        sd = L.std()
        return (L - L.mean()) / sd if sd > 1e-9 else L

    s_odd, s_even = src_lines[0::2], src_lines[1::2]
    t_odd, t_even = tgt_lines[0::2], tgt_lines[1::2]

    sv = [w for w, _ in Counter(w for ln in s_odd for w in ln).most_common(20)]
    tv = [w for w, _ in Counter(w for ln in t_odd for w in ln).most_common(20)]
    if len(sv) < 20 or len(tv) < 20:
        return {"blind_even_r": 0.0, "perm_z": 0.0, "perm_p": 1.0}

    A_o, B_o = _mat(s_odd, sv), _mat(t_odd, tv)
    A_e, B_e = _mat(s_even, sv), _mat(t_even, tv)

    # Initial alignment via sorted degree + Hungarian on cosine of sorted row profiles
    K = 20
    cost = np.zeros((K, K))
    for i in range(K):
        ri = np.sort(A_o[i])
        ci = np.sort(A_o[:, i])
        for j in range(K):
            rj = np.sort(B_o[j])
            cj = np.sort(B_o[:, j])
            cost[i, j] = -float(np.dot(ri, rj) + np.dot(ci, cj))
    _, perm = linear_sum_assignment(cost)
    perm = list(perm)

    def _score(M1, M2, p):
        P = M2[np.ix_(p, p)]
        return float(np.sum(M1 * P))

    # Deterministic 2-opt hill climb on Odd only
    cur = _score(A_o, B_o, perm)
    improved = True
    while improved:
        improved = False
        for i in range(K):
            for j in range(i + 1, K):
                perm[i], perm[j] = perm[j], perm[i]
                sc = _score(A_o, B_o, perm)
                if sc > cur + 1e-9:
                    cur = sc
                    improved = True
                else:
                    perm[i], perm[j] = perm[j], perm[i]

    # Blind evaluation on Even lines
    P_e = B_e[np.ix_(perm, perm)]
    mask = ~np.eye(K, dtype=bool)
    obs_r = float(spearmanr(A_e[mask], P_e[mask])[0])

    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        rp = list(rng.permutation(K))
        Pn = B_e[np.ix_(rp, rp)]
        nulls.append(float(spearmanr(A_e[mask], Pn[mask])[0]))
    mu, sd = float(np.mean(nulls)), float(np.std(nulls))
    z = (obs_r - mu) / sd if sd > 1e-9 else 0.0
    pp = (sum(1 for v in nulls if v >= obs_r) + 1) / (n_perm + 1)
    return {"blind_even_r": round(obs_r, 4), "perm_z": round(z, 2), "perm_p": round(pp, 4)}


def load_pinyin_lines() -> list[list[str]]:
    mp = {}
    for ln in (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8", errors="ignore").splitlines():
        ps = ln.split("\t")
        if len(ps) >= 3 and len(ps[0]) == 1:
            mp[ps[0]] = (ps[1] + ps[2]).lower()
    txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8", errors="ignore")
    ws = [mp[ch] for ch in txt if ch in mp]
    return [ws[i:i + 8] for i in range(0, len(ws) - 7, 8)]


def run_exp703() -> dict:
    print("=== Exp703: Stem-Invariant Stateful-Affix Cipher (Part A) & Inverse Stem Showdown (Part B) ===")
    # Load authentic corpora
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_raw = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lines = [[w.lower() for w in ln if w.isalpha()] if isinstance(ln, list) else [w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in macer_raw]
    macer_lines = [ln for ln in macer_lines if len(ln) >= 4]
    apic_ws = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    apicius_lines = [apic_ws[i:i + 8] for i in range(0, len(apic_ws) - 7, 8)]
    celsus_lines = clean_alpha_lines((ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"), "wrapped", 8)
    dante_lines = clean_alpha_lines((ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8", errors="ignore"), "natural")
    pinyin_lines = load_pinyin_lines()

    # Load MS 408 CommaFused + BPE-35 (for Part A) and CommaFused Peeled Stems (for Part B)
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    ms_fused = [fuse_commas(toks, seps) for _, toks, seps in zl_raw if len(fuse_commas(toks, seps)) >= 4]
    ms_dual = bpe_collapse_lines(ms_fused, n_merges=35)
    ms_peeled = [[split_morph(w)[1] or w for w in ln] for ln in ms_fused]

    # --- PART A: Forward Test (Stem-Invariant Stateful-Affix Cipher over Macer & Apicius) ---
    c_macer, peeled_macer, acc_macer = make_stem_invariant_stateful_affix_cipher(macer_lines, seed=7031)
    c_apicius, peeled_apicius, acc_apicius = make_stem_invariant_stateful_affix_cipher(apicius_lines, seed=7032)

    ev_ms = evaluate_7metrics("MS408_DualDebiased_BPE35", ms_dual, n_shuf=80, seed=7030)
    ev_cm = evaluate_7metrics("StemInv_StatefulAffix_Macer", c_macer, n_shuf=80, seed=7031)
    ev_ca = evaluate_7metrics("StemInv_StatefulAffix_Apicius", c_apicius, n_shuf=80, seed=7032)
    ev_cm["keyed_decryption_acc_pct"] = round(acc_macer, 2)
    ev_ca["keyed_decryption_acc_pct"] = round(acc_apicius, 2)

    print("  [Part A: Forward 6-Gate Test]")
    for r in (ev_ms, ev_cm, ev_ca):
        print(
            f"    {r['name']:30s}: h2={r['h2_bits']:.2f} CV={r['cv']:.2f} wrap={r['wrap_ret_pct']:5.1f}% "
            f"r1={r['raw_adj_len_r']:+.3f} sdL1={r['slot_demeaned_lag1_z']:+6.2f} sdL2={r['slot_demeaned_lag2_z']:+5.2f} "
            f"Fano={r['fano_burstiness']:.2f} | {r['n_gates_passed']}/6"
        )

    # --- PART B: Inverse Test (Peeled Stems 5D Profile & Blind Odd->Even Top-20 QAP) ---
    targets = [
        ("Latin_Macer_1Line", macer_lines),
        ("Latin_Apicius", apicius_lines),
        ("Latin_Celsus", celsus_lines),
        ("OldItalian_Dante", dante_lines),
        ("Mandarin_Pinyin_Bencao", pinyin_lines),
    ]
    profiles = [
        stem_5d_profile("MS408_CommaFused_PeeledStems", ms_peeled),
        stem_5d_profile("PosCtrl_Stripped_CipherApicius", peeled_apicius),
    ] + [stem_5d_profile(nm, lns) for nm, lns in targets]

    # Standardized 5D Euclidean distance to MS408_CommaFused_PeeledStems and to PosCtrl
    feat_keys = ["zipf_slope", "len_cv", "fano_burstiness", "top50_antisym_pct", "wrap_ret_pct"]
    mat = np.array([[p[k] for k in feat_keys] for p in profiles], dtype=float)
    sds = mat.std(axis=0)
    sds[sds < 1e-9] = 1.0
    zmat = (mat - mat.mean(axis=0)) / sds

    ms_dists = {}
    pc_dists = {}
    for idx, (nm, _) in enumerate(targets):
        ms_dists[nm] = round(float(np.linalg.norm(zmat[0] - zmat[2 + idx])), 3)
        pc_dists[nm] = round(float(np.linalg.norm(zmat[1] - zmat[2 + idx])), 3)

    # Blind Top-20 QAP: Positive Control (Stripped Cipher Apicius vs Apicius/Macer/Celsus/Dante/Pinyin) & MS408 vs all 5
    qap_posctrl = {}
    qap_ms408 = {}
    for idx, (nm, lns) in enumerate(targets):
        qap_posctrl[nm] = blind_top20_qap(peeled_apicius, lns, n_perm=200, seed=7040 + idx)
        qap_ms408[nm] = blind_top20_qap(ms_peeled, lns, n_perm=200, seed=7050 + idx)

    print("  [Part B: Inverse Stripped-Stem 5D Profile & Blind Odd->Even Top-20 QAP]")
    for p in profiles:
        print(
            f"    {p['name']:30s}: Zipf={p['zipf_slope']:+.2f} CV={p['len_cv']:.2f} "
            f"Fano={p['fano_burstiness']:.2f} Anti={p['top50_antisym_pct']:4.1f}% Wrap={p['wrap_ret_pct']:5.1f}%"
        )
    print("    PosCtrl (Stripped CipherApicius) QAP:", {k: (v["blind_even_r"], v["perm_z"]) for k, v in qap_posctrl.items()})
    print("    MS408_PeeledStems QAP:               ", {k: (v["blind_even_r"], v["perm_z"]) for k, v in qap_ms408.items()})

    best_ms_qap = max(qap_ms408.items(), key=lambda kv: kv[1]["perm_z"])
    best_pc_qap = max(qap_posctrl.items(), key=lambda kv: kv[1]["perm_z"])

    out = {
        "experiment": "Exp703_StemInvariant_StatefulAffix_and_Inverse_Stem_Showdown",
        "partA_forward_6gate_test": {
            "MS408_DualDebiased_BPE35": ev_ms,
            "StemInv_StatefulAffix_Macer": ev_cm,
            "StemInv_StatefulAffix_Apicius": ev_ca,
        },
        "partB_inverse_stem_showdown": {
            "profiles_5d": profiles,
            "dist5d_to_MS408_PeeledStems": ms_dists,
            "dist5d_to_PosCtrl_StrippedCipherApicius": pc_dists,
            "blind_top20_qap_PosCtrl": qap_posctrl,
            "blind_top20_qap_MS408_PeeledStems": qap_ms408,
        },
        "summary": {
            "partA_macer_gates_of_6": ev_cm["n_gates_passed"],
            "partA_apicius_gates_of_6": ev_ca["n_gates_passed"],
            "partA_apicius_fano": ev_ca["fano_burstiness"],
            "partA_apicius_cv": ev_ca["cv"],
            "partA_apicius_sdL1_z": ev_ca["slot_demeaned_lag1_z"],
            "partB_posctrl_best_lang": best_pc_qap[0],
            "partB_posctrl_best_z": best_pc_qap[1]["perm_z"],
            "partB_posctrl_best_r": best_pc_qap[1]["blind_even_r"],
            "partB_ms408_best_lang": best_ms_qap[0],
            "partB_ms408_best_z": best_ms_qap[1]["perm_z"],
            "partB_ms408_best_r": best_ms_qap[1]["blind_even_r"],
            "partB_ms408_best_p": best_ms_qap[1]["perm_p"],
        },
        "historical_plaintext_words_claimed": 0,
    }

    out_path = ROOT / "results/exp703_stem_invariant_stateful_affix_and_inverse_stem_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp703()
