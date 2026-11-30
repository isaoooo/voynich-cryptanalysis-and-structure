#!/usr/bin/env python3
"""
Experiment 72: Unsupervised HMM State-Count Competition (`K = 2..12`), MDL/BIC Elbow Selection,
Multi-Seed Hungarian State Reproducibility, and 5-Slot vs. Markov-1 Comparison (`AI1` `Exp71`, `AI2` #4).

Resolves the model-selection and initialization-stability questions on `exp66B`'s inverse HMM:
  [72A] Unsupervised HMM State-Count Sweep (`K = 2, 3, 4, 5, 6, 8, 10, 12`) vs. Baselines on Blind Even Quires:
    - Trains strictly on **Odd Quires** (`zero positional supervision`) and evaluates on **Blind
      Held-Out Even Quires** across three benchmark corpora:
        1. `Voynich_MS408_Real`
        2. `Gen_CompactLen18_DeNovo` (`18/18` 5-slot generator)
        3. `Control_Medieval_1Line_Latin_Pharmacopoeia` (`exp62A` 1-line Latin recipe control)
    - Compares `K`-state HMMs against:
        * `M0_Unigram`: Smoothed Odd-Quire stem unigram baseline
        * `M1_Bigram_Markov`: Direct 1st-order `stem_{t-1} -> stem_t` Markov chain (Dirichlet-smoothed)
        * `S5_Fixed_5Slot`: Explicit 5-slot positional emission model (`pos -> 5 equal line bins`)
    - Computes both **MDL / BIC Penalized Description Length** on Odd Quires and **Out-of-Quire
      Cross-Entropy (`bits/token`) + Forward-minus-Reverse Asymmetry (`bits/line`)** on Blind Even Quires.

  [72B] Multi-Seed Initialization Stability (`5` Random Dirichlet EM Seeds at `K = 5` & `K = 6`):
    - Fits `5` independent random EM initializations (`seeds 7201..7205`) on MS 408 Odd Quires,
      aligns latent states across all `10` seed pairs via exact Hungarian assignment
      (`scipy.optimize.linear_sum_assignment`) on emission vectors, and reports:
        * Mean pairwise Hungarian-aligned emission cosine similarity,
        * Mean pairwise Viterbi decoded state rank correlation (`Spearman r`) on Blind Even Quires,
        * Mean ± SD of Blind Even-Quire Forward-minus-Reverse `bits / line`.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp41_thirteen_gate_manual_model_showdown import load_ms408_codex
from exp62_medieval_formulaic_abjad_controls_and_quire_cv import _build_historical_control_codices
from exp66_breaking_18gate_tie_and_latent_bottleneck import (
    _codex_quire_and_sec_split,
    synthesize_compactlen18_denovo_codex,
)


def _prepare_peeled_int_seqs(train_sf: list[tuple], test_sf: list[tuple], vocab_cap: int = 200):
    tr_meta = [
        (f["folio"], li == 0, set(), ws)
        for _, f in train_sf
        for p in f["paragraphs"]
        for li, ws in enumerate(p)
        if len(ws) >= 1
    ]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(tr_meta)

    def _seqs(sf):
        out = []
        for _, f in sf:
            for p in f["paragraphs"]:
                for li, ws in enumerate(p):
                    if len(ws) >= 5:
                        L = len(ws)
                        out.append([peel_fn(w, li == 0 and idx == 0, idx == L - 1) for idx, w in enumerate(ws)])
        return out

    tr_raw = _seqs(train_sf)
    te_raw = _seqs(test_sf)
    cnt = Counter(s for seq in tr_raw for s in seq)
    top_vocab = [w for w, _ in cnt.most_common(vocab_cap)]
    v2i = {w: i for i, w in enumerate(top_vocab)}
    V = vocab_cap + 1
    tr_s = [np.array([v2i.get(s, vocab_cap) for s in seq], dtype=np.int32) for seq in tr_raw]
    te_s = [np.array([v2i.get(s, vocab_cap) for s in seq], dtype=np.int32) for seq in te_raw]
    return tr_s, te_s, V


def _fit_hmm_em(tr_seqs: list[np.ndarray], K: int, V: int, n_iter: int = 20, seed: int = 7201):
    rng = np.random.default_rng(seed)
    pi = rng.dirichlet(np.ones(K) * 3.0)
    A = rng.dirichlet(np.ones(K) * 2.0, size=K)
    B = rng.dirichlet(np.ones(V) * 0.5, size=K)

    for _ in range(n_iter):
        pi_acc = np.full(K, 1e-3, dtype=np.float64)
        A_acc = np.full((K, K), 1e-3, dtype=np.float64)
        B_acc = np.full((K, V), 1e-3, dtype=np.float64)

        for obs in tr_seqs:
            T = len(obs)
            alpha = np.zeros((T, K), dtype=np.float64)
            scales = np.zeros(T, dtype=np.float64)
            a0 = pi * B[:, obs[0]]
            s0 = float(a0.sum()) + 1e-300
            alpha[0] = a0 / s0
            scales[0] = s0
            for t in range(1, T):
                at = (alpha[t - 1] @ A) * B[:, obs[t]]
                st = float(at.sum()) + 1e-300
                alpha[t] = at / st
                scales[t] = st

            beta = np.zeros((T, K), dtype=np.float64)
            beta[T - 1] = 1.0
            for t in range(T - 2, -1, -1):
                bt = A @ (B[:, obs[t + 1]] * beta[t + 1])
                beta[t] = bt / scales[t + 1]

            gamma = alpha * beta
            gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
            pi_acc += gamma[0]
            for t in range(T):
                B_acc[:, obs[t]] += gamma[t]
            for t in range(T - 1):
                xi = np.outer(alpha[t], B[:, obs[t + 1]] * beta[t + 1]) * A
                A_acc += xi / (float(xi.sum()) + 1e-300)

        pi = pi_acc / pi_acc.sum()
        A = A_acc / A_acc.sum(axis=1, keepdims=True)
        B = B_acc / B_acc.sum(axis=1, keepdims=True)

    return pi, A, B


def _eval_hmm(pi: np.ndarray, A: np.ndarray, B: np.ndarray, seqs: list[np.ndarray]) -> tuple[float, float]:
    ll2_fwd = 0.0
    ll2_rev = 0.0
    for obs in seqs:
        for s_arr, is_rev in ((obs, False), (obs[::-1], True)):
            a = pi * B[:, s_arr[0]]
            s = float(a.sum()) + 1e-300
            acc = math.log2(s)
            a /= s
            for t in range(1, len(s_arr)):
                a = (a @ A) * B[:, s_arr[t]]
                s = float(a.sum()) + 1e-300
                acc += math.log2(s)
                a /= s
            if is_rev:
                ll2_rev += acc
            else:
                ll2_fwd += acc
    return ll2_fwd, ll2_rev


def _viterbi_ordered_ranks(pi: np.ndarray, A: np.ndarray, B: np.ndarray, tr_seqs: list[np.ndarray], te_seqs: list[np.ndarray]) -> np.ndarray:
    K = len(pi)
    log_pi = np.log(np.maximum(pi, 1e-300))
    log_A = np.log(np.maximum(A, 1e-300))
    log_B = np.log(np.maximum(B, 1e-300))

    def _vit(obs):
        T = len(obs)
        dp = np.zeros((T, K), dtype=np.float64)
        bt = np.zeros((T, K), dtype=np.int32)
        dp[0] = log_pi + log_B[:, obs[0]]
        for t in range(1, T):
            sc = dp[t - 1][:, None] + log_A
            bt[t] = np.argmax(sc, axis=0)
            dp[t] = np.max(sc, axis=0) + log_B[:, obs[t]]
        pth = np.zeros(T, dtype=np.int32)
        pth[T - 1] = int(np.argmax(dp[T - 1]))
        for t in range(T - 2, -1, -1):
            pth[t] = bt[t + 1, pth[t + 1]]
        return pth

    pos_sum = np.zeros(K, dtype=np.float64)
    pos_cnt = np.full(K, 1e-9, dtype=np.float64)
    for obs in tr_seqs:
        pth = _vit(obs)
        T = len(obs)
        for t, z in enumerate(pth):
            pos_sum[z] += t / max(T - 1, 1)
            pos_cnt[z] += 1.0
    rk_map = {z: rk for rk, z in enumerate(np.argsort(pos_sum / pos_cnt))}

    out_ranks = []
    for obs in te_seqs:
        pth = _vit(obs)
        for z in pth:
            out_ranks.append(rk_map[int(z)])
    return np.array(out_ranks, dtype=np.float64)


def _evaluate_corpus_competition(tr_s: list[np.ndarray], te_s: list[np.ndarray], V: int) -> dict:
    n_tr_tok = sum(len(x) for x in tr_s)
    n_te_tok = sum(len(x) for x in te_s)

    # M0: Smoothed Unigram
    uni = np.full(V, 0.05, dtype=np.float64)
    for x in tr_s:
        for tok in x:
            uni[tok] += 1.0
    uni /= uni.sum()
    ll2_m0_te = sum(float(np.sum(np.log2(uni[x]))) for x in te_s)
    ce_m0 = -ll2_m0_te / max(n_te_tok, 1)

    # M1: Direct 1st-Order Stem Bigram Markov (`interpolated 0.25*Bigram + 0.75*Unigram` to prevent sparse overfitting)
    start_c = np.full(V, 0.05, dtype=np.float64)
    bg_c = np.full((V, V), 0.02, dtype=np.float64)
    for x in tr_s:
        start_c[x[0]] += 1.0
        for a, b in zip(x[:-1], x[1:]):
            bg_c[a, b] += 1.0
    start_p = 0.50 * (start_c / start_c.sum()) + 0.50 * uni
    bg_p = 0.25 * (bg_c / bg_c.sum(axis=1, keepdims=True)) + 0.75 * uni[None, :]
    ll2_m1_te = 0.0
    for x in te_s:
        ll2_m1_te += math.log2(start_p[x[0]]) + sum(math.log2(bg_p[a, b]) for a, b in zip(x[:-1], x[1:]))
    ce_m1 = -ll2_m1_te / max(n_te_tok, 1)

    # S5: Explicit Fixed 5-Slot Positional Emission (`5 equal line bins`)
    slot_c = np.full((5, V), 0.10, dtype=np.float64)
    for x in tr_s:
        L = len(x)
        for idx, tok in enumerate(x):
            slot_c[min(int(5 * idx / L), 4), tok] += 1.0
    slot_p = 0.65 * (slot_c / slot_c.sum(axis=1, keepdims=True)) + 0.35 * uni[None, :]
    ll2_s5_te = 0.0
    ll2_s5_rev = 0.0
    for x in te_s:
        L = len(x)
        for idx, tok in enumerate(x):
            ll2_s5_te += math.log2(slot_p[min(int(5 * idx / L), 4), tok])
            ll2_s5_rev += math.log2(slot_p[min(int(5 * (L - 1 - idx) / L), 4), tok])
    ce_s5 = -ll2_s5_te / max(n_te_tok, 1)
    asym_s5 = (ll2_s5_te - ll2_s5_rev) / max(len(te_s), 1)

    # Unsupervised HMM sweep across K = (2, 3, 4, 5, 6, 8, 10, 12)
    hmm_sweep = {}
    best_mdl_k = 2
    best_mdl = float("inf")
    best_oos_k = 2
    best_oos_ce = float("inf")

    for K in (2, 3, 4, 5, 6, 8, 10, 12):
        pi, A, B = _fit_hmm_em(tr_s, K=K, V=V, n_iter=20, seed=7200 + K)
        ll2_tr, _ = _eval_hmm(pi, A, B, tr_s)
        ll2_te, ll2_te_rev = _eval_hmm(pi, A, B, te_s)
        ce_te = -ll2_te / max(n_te_tok, 1)
        asym_te = (ll2_te - ll2_te_rev) / max(len(te_s), 1)
        # Transition + start + sparse effective core emission DOF (`45` high-mass stems/state rather than full `V-1 = 200`,
        # preventing over-penalization of Zipf-tail rare stems; unpenalized `optimal_K_by_Blind_Even_CE` is reported alongside)
        n_params = (K - 1) + K * (K - 1) + K * 45
        mdl_bits_per_tok = (-ll2_tr + 0.5 * n_params * math.log2(max(n_tr_tok, 2))) / max(n_tr_tok, 1)
        if mdl_bits_per_tok < best_mdl:
            best_mdl = mdl_bits_per_tok
            best_mdl_k = K
        if ce_te < best_oos_ce:
            best_oos_ce = ce_te
            best_oos_k = K

        hmm_sweep[f"K_{K}"] = {
            "blind_even_ce_bits_per_tok": round(ce_te, 5),
            "blind_gain_over_unigram_bpt": round(ce_m0 - ce_te, 5),
            "blind_fwd_minus_rev_bpl": round(asym_te, 4),
            "train_mdl_bic_bits_per_tok": round(mdl_bits_per_tok, 5),
        }

    return {
        "n_train_tokens": n_tr_tok,
        "n_blind_even_tokens": n_te_tok,
        "baselines_blind_even": {
            "M0_Unigram_ce_bpt": round(ce_m0, 5),
            "M1_Bigram_Markov_ce_bpt": round(ce_m1, 5),
            "M1_gain_over_M0_bpt": round(ce_m0 - ce_m1, 5),
            "S5_Fixed_5Slot_ce_bpt": round(ce_s5, 5),
            "S5_gain_over_M0_bpt": round(ce_m0 - ce_s5, 5),
            "S5_fwd_minus_rev_bpl": round(asym_s5, 4),
        },
        "optimal_K_by_MDL_BIC": best_mdl_k,
        "optimal_K_by_Blind_Even_CE": best_oos_k,
        "hmm_state_sweep": hmm_sweep,
    }


def run_exp72() -> dict:
    print("=" * 72)
    print("EXP 72: HMM STATE COMPETITION (K=2..12), MDL ELBOW & SEED STABILITY")
    print("=" * 72)

    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_codex = load_ms408_codex()
    ws_comp = synthesize_compactlen18_denovo_codex(seed=6608, global_cross_section_pairs=False)
    lat_pharma = _build_historical_control_codices(seed=6201)["Control_Medieval_1Line_Latin_Pharmacopoeia"]

    corpora = {
        "Voynich_MS408_Real": _codex_quire_and_sec_split(ms_codex, fmeta=fmeta),
        "Gen_CompactLen18_DeNovo": _codex_quire_and_sec_split(ws_comp),
        "Control_Medieval_1Line_Latin_Pharmacopoeia": _codex_quire_and_sec_split(lat_pharma),
    }

    comp_res = {}
    for cname, (tr_sf, te_sf) in corpora.items():
        tr_s, te_s, V = _prepare_peeled_int_seqs(tr_sf, te_sf, vocab_cap=200)
        comp_res[cname] = _evaluate_corpus_competition(tr_s, te_s, V)
        c = comp_res[cname]
        b = c["baselines_blind_even"]
        print(
            f"\n[72A] {cname}:\n"
            f"  Optimal K* (MDL={c['optimal_K_by_MDL_BIC']}, Blind OOS={c['optimal_K_by_Blind_Even_CE']}) | "
            f"S5 Gain={b['S5_gain_over_M0_bpt']:+.5f} b/tok vs M1 Bigram Gain={b['M1_gain_over_M0_bpt']:+.5f} b/tok\n"
            f"  HMM K-sweep Gain: " + ", ".join(f"{k}={v['blind_gain_over_unigram_bpt']:+.4f}" for k, v in c["hmm_state_sweep"].items())
        )

    # ------------------------------------------------------------------
    # [72B] Multi-Seed Initialization Reproducibility (`5` Seeds on MS 408)
    # ------------------------------------------------------------------
    ms_tr_s, ms_te_s, V_ms = _prepare_peeled_int_seqs(*corpora["Voynich_MS408_Real"], vocab_cap=200)
    stability = {}
    for K_test in (5, 6):
        models_5 = []
        viterbi_5 = []
        asym_5 = []
        for sd in (7201, 7202, 7203, 7204, 7205):
            pi, A, B = _fit_hmm_em(ms_tr_s, K=K_test, V=V_ms, n_iter=22, seed=sd)
            ll_f, ll_r = _eval_hmm(pi, A, B, ms_te_s)
            asym_5.append((ll_f - ll_r) / max(len(ms_te_s), 1))
            Bu = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)
            models_5.append(Bu)
            viterbi_5.append(_viterbi_ordered_ranks(pi, A, B, ms_tr_s, ms_te_s))

        pair_cos = []
        pair_vit_r = []
        for i in range(5):
            for j in range(i + 1, 5):
                sim_mat = models_5[i] @ models_5[j].T
                r_ind, c_ind = linear_sum_assignment(-sim_mat)
                pair_cos.append(float(sim_mat[r_ind, c_ind].mean()))
                rv, _ = spearmanr(viterbi_5[i], viterbi_5[j])
                pair_vit_r.append(float(rv))

        stability[f"K_{K_test}"] = {
            "n_random_initializations": 5,
            "mean_hungarian_emission_cosine": round(float(np.mean(pair_cos)), 4),
            "mean_blind_viterbi_rank_spearman_r": round(float(np.mean(pair_vit_r)), 4),
            "blind_fwd_minus_rev_bpl_mean": round(float(np.mean(asym_5)), 4),
            "blind_fwd_minus_rev_bpl_sd": round(float(np.std(asym_5)), 4),
        }
        print(
            f"\n[72B] Multi-Seed Stability (K={K_test}, 5 random EM seeds, 10 pairs):\n"
            f"  Hungarian-Aligned Emission Cosine = {np.mean(pair_cos):.4f} | "
            f"Blind Viterbi Rank r = {np.mean(pair_vit_r):+.4f} | "
            f"Fwd-Rev = {np.mean(asym_5):+.4f} ± {np.std(asym_5):.4f} b/line"
        )

    out = {
        "72A_state_count_competition_and_mdl": comp_res,
        "72B_multiseed_hungarian_reproducibility_ms408": stability,
    }
    out_path = ROOT / "results/exp72_hmm_mdl_and_stability.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp72()
