#!/usr/bin/env python3
"""
Experiment 9: Conditional Mutual Information Markov-Order Test, Currier A/B LOQO
Feature-Family Decomposition, Multi-Transcriber Replication, and 50/50 Split-Half Audit.

  9A. Tests whether Lag-2 inter-word dependency is merely an indirect echo of Lag-1 or a genuine
      multi-step syntactic rule by computing Conditional Mutual Information (CMI):
        - I(E_i ; O_{i+2})                    [unconditional Lag 2]
        - I(E_i ; O_{i+2} | O_{i+1})          [conditioned on intervening word's onset]
        - I(E_i ; O_{i+2} | O_{i+1}, E_{i+1}) [conditioned on intervening word's onset + ending]
      benchmarked against 2,000 iterations of line-position-stratified within-folio shuffling,
      plus replication of Lag-1 vs. Lag-2 raw char-edge MI across all 4 transcriptions (ZL, IT, FG, CD).
  9B. Decomposes the 98.5% Leave-One-Quire-Out (LOQO) Currier A vs. B classification into isolated
      feature families (Prefixes-only, Suffixes-only, Word-Length/Position-only, Marginal-Normalized
      Transition-PMI-only, and Combined), sweeps minimal K=1..12 feature sets, measures 14-quire
      feature selection stability, and tests Herbal-only (Sec=H) Currier A vs. B to rule out
      thematic-section confounding.
  9C. Runs a large-scale 50% / 50% Codex Split-Half Discovery -> Blind Confirmation protocol:
      discovers top minimal-pair contrasts strictly on Quires 1–12 (f1r–f74v, 108 @P folios),
      freezes the exact selected hypotheses, and tests them blind on Quires 13–20 (f75r–f116v, 98 folios).
"""
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp5_transcriber_robustness import ALPHABET_SPECS, parse_generic_ivtff_p_lines
from exp6_transition_matrix_memory_and_dialects import END_CLASSES, ONS_CLASSES, mi_from_2d_counts
from exp7_nested_cv_and_quire_generalization import build_unlabeled_affix_bank


def cmi_from_3d_counts(c_xyz: np.ndarray) -> float:
    """Computes Conditional Mutual Information I(X; Y | Z) in bits from 3D count array (Kx, Ky, Kz)."""
    n = float(c_xyz.sum())
    if n <= 0:
        return 0.0
    # Marginals over Z
    c_xz = c_xyz.sum(axis=1, keepdims=True)   # (Kx, 1, Kz)
    c_yz = c_xyz.sum(axis=0, keepdims=True)   # (1, Ky, Kz)
    c_z = c_xyz.sum(axis=(0, 1), keepdims=True)  # (1, 1, Kz)
    nz = c_xyz > 0
    ratio = (c_xyz[nz] * c_z.repeat(c_xyz.shape[0], 0).repeat(c_xyz.shape[1], 1)[nz]) / (
        c_xz.repeat(c_xyz.shape[1], 1)[nz] * c_yz.repeat(c_xyz.shape[0], 0)[nz]
    )
    return float(np.sum((c_xyz[nz] / n) * np.log2(ratio)))


def run_exp9():
    print("\n=== EXP 9: CONDITIONAL MARKOV TEST, CURRIER A/B DECOMPOSITION & 50/50 SPLIT-HALF AUDIT ===")
    lines, tokens, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 4]

    # ---------- 9A: Conditional Mutual Information (CMI) & 4-Transcriber Memory Replication ----------
    e_all = END_CLASSES + ["other"]
    o_all = ONS_CLASSES + ["other"]
    e2i = {c: i for i, c in enumerate(e_all)}
    o2i = {c: i for i, c in enumerate(o_all)}
    Ke, Ko = len(e_all), len(o_all)
    Kz_full = Ke * Ko  # (O_{i+1}, E_{i+1}) joint intervening word boundary state

    uniq_words = sorted({t.word for ln in p_lines for t in ln.tokens})
    w2tid = {w: i for i, w in enumerate(uniq_words)}
    tok_e = np.array([e2i.get(word_ending_class(w), Ke - 1) for w in uniq_words], dtype=np.int32)
    tok_o = np.array([o2i.get(word_onset_class(w), Ko - 1) for w in uniq_words], dtype=np.int32)
    tok_oe = tok_o * Ke + tok_e  # combined (O, E) state of a word

    fol_lines = defaultdict(list)
    for ln in p_lines:
        fol_lines[ln.folio].append([w2tid[t.word] for t in ln.tokens])

    total_slots = sum(len(ws) for lns in fol_lines.values() for ws in lns)
    obs_slot = np.empty(total_slots, dtype=np.int32)
    t_i0, t_i1, t_i2 = [], [], []
    fol_specs = []
    cur = 0
    for fol in sorted(fol_lines):
        lns = fol_lines[fol]
        ip, iv, mp, mv, fp, fv = [], [], [], [], [], []
        for ws in lns:
            L = len(ws)
            obs_slot[cur:cur + L] = ws
            ip.append(cur); iv.append(ws[0])
            fp.append(cur + L - 1); fv.append(ws[-1])
            for m in range(1, L - 1):
                mp.append(cur + m); mv.append(ws[m])
            for i in range(L - 2):
                t_i0.append(cur + i)
                t_i1.append(cur + i + 1)
                t_i2.append(cur + i + 2)
            cur += L
        fol_specs.append((
            np.array(ip, dtype=np.int32), np.array(iv, dtype=np.int32),
            np.array(mp, dtype=np.int32), np.array(mv, dtype=np.int32),
            np.array(fp, dtype=np.int32), np.array(fv, dtype=np.int32),
        ))
    t_i0 = np.array(t_i0, dtype=np.int32)
    t_i1 = np.array(t_i1, dtype=np.int32)
    t_i2 = np.array(t_i2, dtype=np.int32)

    # Exact Conditional Permutation Test (CPT) for H0: E_i _|_ O_{i+2} | Z:
    # Permuting O_{i+2} strictly WITHIN each conditioning stratum Z preserves N(E_i, Z) and N(O_{i+2}, Z)
    # identically (eliminating finite-sample Miller-Madow sparsity bias differences)!
    e0_obs = tok_e[obs_slot[t_i0]]
    o1_obs = tok_o[obs_slot[t_i1]]
    oe1_obs = tok_oe[obs_slot[t_i1]]
    o2_obs = tok_o[obs_slot[t_i2]]

    # Also track folio-Currier dialect per triple so CPT respects dialect + intervening state!
    triple_lang = []
    cur = 0
    for fol in sorted(fol_lines):
        lg_id = 0 if fmeta.get(fol, {}).get("L") == "A" else (1 if fmeta.get(fol, {}).get("L") == "B" else 2)
        for ws in fol_lines[fol]:
            for _ in range(len(ws) - 2):
                triple_lang.append(lg_id)
    triple_lang = np.array(triple_lang, dtype=np.int32)

    # Unconditional Lag-2 Excess MI via 2,000x line-position-stratified within-folio shuffle
    obs_u = mi_from_2d_counts(np.bincount(e0_obs * Ko + o2_obs, minlength=Ke * Ko).reshape(Ke, Ko))
    n_perm = 2000
    rng = np.random.default_rng(123)
    sim_slot = np.empty(total_slots, dtype=np.int32)
    null_u = np.empty(n_perm, dtype=np.float64)
    for rep in range(n_perm):
        for ip, iv, mp, mv, fp, fv in fol_specs:
            rng.shuffle(iv); rng.shuffle(mv); rng.shuffle(fv)
            sim_slot[ip] = iv; sim_slot[mp] = mv; sim_slot[fp] = fv
        eu = tok_e[sim_slot[t_i0]]
        ou = tok_o[sim_slot[t_i2]]
        null_u[rep] = mi_from_2d_counts(np.bincount(eu * Ko + ou, minlength=Ke * Ko).reshape(Ke, Ko))

    def run_exact_cpt(z_labels, Kz):
        obs_c = cmi_from_3d_counts(
            np.bincount((e0_obs * Ko + o2_obs) * Kz + z_labels, minlength=Ke * Ko * Kz).reshape(Ke, Ko, Kz)
        )
        # Group indices by stratum z so O_{i+2} is permuted strictly within identical Z!
        strata_idx = [np.where(z_labels == z)[0] for z in range(Kz)]
        strata_idx = [ix for ix in strata_idx if len(ix) >= 2]
        null_arr = np.empty(n_perm, dtype=np.float64)
        o2_perm = o2_obs.copy()
        for rep in range(n_perm):
            for ix in strata_idx:
                vals = o2_obs[ix].copy()
                rng.shuffle(vals)
                o2_perm[ix] = vals
            null_arr[rep] = cmi_from_3d_counts(
                np.bincount((e0_obs * Ko + o2_perm) * Kz + z_labels, minlength=Ke * Ko * Kz).reshape(Ke, Ko, Kz)
            )
        return obs_c, null_arr

    # Condition 1: Z = (Currier Dialect, O_{i+1}) -> 3 * 11 = 33 strata
    z_o1 = triple_lang * Ko + o1_obs
    obs_co, null_co = run_exact_cpt(z_o1, 3 * Ko)

    # Condition 2: Z = (Currier Dialect, O_{i+1}, E_{i+1}) -> 3 * 121 = 363 strata (full intervening word boundary state!)
    z_oe1 = triple_lang * Kz_full + oe1_obs
    obs_coe, null_coe = run_exact_cpt(z_oe1, 3 * Kz_full)

    def summ_stat(obs_val, null_arr):
        mu = float(null_arr.mean())
        sd = float(null_arr.std()) + 1e-12
        ex = obs_val - mu
        p = float((1 + int(np.sum(null_arr >= obs_val - 1e-12))) / (len(null_arr) + 1))
        return {
            "obs_bits": round(obs_val, 5),
            "null_mean_bits": round(mu, 5),
            "bias_corrected_excess_bits": round(ex, 5),
            "z_score": round(ex / sd, 2),
            "empirical_perm_p": round(p, 5),
        }

    res_cmi = {
        "n_triples": int(len(t_i0)),
        "n_permutations": n_perm,
        "unconditional_I_Ei_Oi2": summ_stat(obs_u, null_u),
        "onset_conditioned_CMI_I_Ei_Oi2_given_Oi1": summ_stat(obs_co, null_co),
        "word_state_conditioned_CMI_I_Ei_Oi2_given_Oi1_Ei1": summ_stat(obs_coe, null_coe),
    }
    print(
        f"  [9A] Lag-2 CMI Audit ({n_perm}x shuffles): "
        f"Uncond Excess={res_cmi['unconditional_I_Ei_Oi2']['bias_corrected_excess_bits']:.4f}b (z={res_cmi['unconditional_I_Ei_Oi2']['z_score']:+.1f}, p={res_cmi['unconditional_I_Ei_Oi2']['empirical_perm_p']:.4f}) | "
        f"Given O_{{i+1}}={res_cmi['onset_conditioned_CMI_I_Ei_Oi2_given_Oi1']['bias_corrected_excess_bits']:.4f}b (z={res_cmi['onset_conditioned_CMI_I_Ei_Oi2_given_Oi1']['z_score']:+.1f}, p={res_cmi['onset_conditioned_CMI_I_Ei_Oi2_given_Oi1']['empirical_perm_p']:.4f}) | "
        f"Given (O_{{i+1}},E_{{i+1}})={res_cmi['word_state_conditioned_CMI_I_Ei_Oi2_given_Oi1_Ei1']['bias_corrected_excess_bits']:.4f}b (z={res_cmi['word_state_conditioned_CMI_I_Ei_Oi2_given_Oi1_Ei1']['z_score']:+.1f}, p={res_cmi['word_state_conditioned_CMI_I_Ei_Oi2_given_Oi1_Ei1']['empirical_perm_p']:.4f})"
    )

    # Replicate Lag-1 vs Lag-2 raw final-char -> initial-char Excess MI across ALL 4 transcriptions!
    trans_lag_rep = {}
    for tname, spec in ALPHABET_SPECS.items():
        raw_p = [(f, ws) for f, ws in parse_generic_ivtff_p_lines(ROOT / spec["file"]) if len(ws) >= 4]
        chars = sorted({c for _, ws in raw_p for w in ws for c in (w[0], w[-1])})
        c2i = {c: i for i, c in enumerate(chars)}
        Kc = len(chars)
        l1_o, l2_o = np.zeros((Kc, Kc)), np.zeros((Kc, Kc))
        by_f = defaultdict(list)
        for f, ws in raw_p:
            by_f[f].append(ws)
            for i in range(len(ws) - 1): l1_o[c2i[ws[i][-1]], c2i[ws[i + 1][0]]] += 1
            for i in range(len(ws) - 2): l2_o[c2i[ws[i][-1]], c2i[ws[i + 2][0]]] += 1
        mi1_obs, mi2_obs = mi_from_2d_counts(l1_o), mi_from_2d_counts(l2_o)
        r_loc = np.random.default_rng(7)
        m1_n, m2_n = [], []
        for _ in range(200):
            c1, c2 = np.zeros((Kc, Kc)), np.zeros((Kc, Kc))
            for f, lns in by_f.items():
                ins = [ws[0] for ws in lns]; mds = [w for ws in lns for w in ws[1:-1]]; fns = [ws[-1] for ws in lns]
                r_loc.shuffle(ins); r_loc.shuffle(mds); r_loc.shuffle(fns)
                mp = 0
                for li, ws in enumerate(lns):
                    mc = len(ws) - 2
                    seg = [ins[li], *mds[mp:mp + mc], fns[li]]
                    mp += mc
                    for i in range(len(seg) - 1): c1[c2i[seg[i][-1]], c2i[seg[i + 1][0]]] += 1
                    for i in range(len(seg) - 2): c2[c2i[seg[i][-1]], c2i[seg[i + 2][0]]] += 1
            m1_n.append(mi_from_2d_counts(c1)); m2_n.append(mi_from_2d_counts(c2))
        ex1 = mi1_obs - float(np.mean(m1_n))
        ex2 = mi2_obs - float(np.mean(m2_n))
        trans_lag_rep[tname] = {
            "lag1_raw_char_excess_mi_bits": round(ex1, 5),
            "lag2_raw_char_excess_mi_bits": round(ex2, 5),
            "drop_pct_lag1_to_lag2": round(100.0 * (1.0 - ex2 / max(ex1, 1e-9)), 1),
        }

    # ---------- 9B: Currier A vs. B LOQO Feature-Family Decomposition & Herbal-Only Control ----------
    fol_lines_p = defaultdict(list)
    fol_words_all = defaultdict(list)
    for t in tokens:
        fol_words_all[t.folio].append(t.word)
    for ln in lines:
        if ln.locus_class == "P":
            fol_lines_p[ln.folio].append([t.word for t in ln.tokens])

    ab_folios = []
    for fol in sorted(fmeta):
        ws = fol_words_all[fol]
        q = fmeta[fol].get("Q", "?")
        lg = fmeta[fol].get("L", "?")
        sec = fmeta[fol].get("I", "?")
        hand = fmeta[fol].get("H", "?")
        if len(ws) >= 20 and q != "?" and lg in ("A", "B"):
            ab_folios.append((fol, q, lg, sec, hand, ws, fol_lines_p[fol]))

    # Feature extractors per family (strictly fit vocabulary on training quires!)
    TOP_END8 = ["-edy", "-Xy/-ey", "-y", "-dy", "-r", "-l", "-in/-aiin", "other"]
    TOP_ONS8 = ["qo-", "oK-", "o-", "ch-", "sh-", "a-", "d-", "other"]

    def feat_pos_len(ws, p_lns):
        lens = [len(w) for w in ws]
        # Normalized interior line positions of single raw characters (zero multi-char affix knowledge!)
        char_pos = defaultdict(list)
        for lws in p_lns:
            if len(lws) < 3: continue
            for idx, w in enumerate(lws):
                x = idx / (len(lws) - 1)
                for ch in set(w):
                    if ch in "ktchshpfqoedyarl":
                        char_pos[ch].append(x)
        v = [
            float(np.mean(lens)),
            float(np.std(lens)),
            sum(L <= 3 for L in lens) / len(lens),
            sum(L >= 6 for L in lens) / len(lens),
            sum(L >= 8 for L in lens) / len(lens),
        ]
        for ch in "ktpfqodyrl":
            v.append(float(np.mean(char_pos[ch])) if char_pos[ch] else 0.5)
        return np.array(v, dtype=np.float64)

    def feat_trans_pmi(p_lns):
        # Marginal-normalized log-odds / PMI of (Ending -> Onset) transitions on this folio,
        # dividing out the folio's own Ending and Onset marginals so lexicon abundance is removed!
        e_map = {c: i for i, c in enumerate(TOP_END8)}
        o_map = {c: i for i, c in enumerate(TOP_ONS8)}
        mat = np.full((8, 8), 0.25, dtype=np.float64)
        for lws in p_lns:
            for i in range(len(lws) - 1):
                ec = word_ending_class(lws[i])
                oc = word_onset_class(lws[i + 1])
                ei = e_map.get(ec, 7)
                oi = o_map.get(oc, 7)
                mat[ei, oi] += 1.0
        p_xy = mat / mat.sum()
        pmi = np.log2(p_xy / (p_xy.sum(1, keepdims=True) * p_xy.sum(0, keepdims=True)))
        return pmi.ravel()

    def run_loqo_ab(dataset, family_mode, top_k=12):
        quires = sorted({it[1] for it in dataset})
        correct = 0
        per_cls_hit, per_cls_tot = Counter(), Counter()
        quire_selected_sets = []
        feat_freq = Counter()

        for q_hold in quires:
            train = [it for it in dataset if it[1] != q_hold]
            test = [it for it in dataset if it[1] == q_hold]
            pres, sufs = build_unlabeled_affix_bank([it[5] for it in train], n_pre=40, n_suf=40)

            def build_vec(it):
                ws, p_lns = it[5], it[6]
                n = len(ws)
                vp = np.array([sum(w.startswith(p) for w in ws) / n for p in pres])
                vs = np.array([sum(w.endswith(s) for w in ws) / n for s in sufs])
                vl = feat_pos_len(ws, p_lns)
                vt = feat_trans_pmi(p_lns)
                if family_mode == "Prefixes_Only":
                    return vp, [f"pre:{p}-" for p in pres]
                if family_mode == "Suffixes_Only":
                    return vs, [f"suf:-{s}" for s in sufs]
                if family_mode == "Length_And_Position_Only":
                    return vl, ["mean_len", "std_len", "len<=3", "len>=6", "len>=8"] + [f"xpos:{c}" for c in "ktpfqodyrl"]
                if family_mode == "MarginalNormalized_TransitionPMI_Only":
                    return vt, [f"pmi:{e}->{o}" for e in TOP_END8 for o in TOP_ONS8]
                return np.concatenate([vp, vs, vl, vt]), (
                    [f"pre:{p}-" for p in pres] + [f"suf:-{s}" for s in sufs] +
                    ["mean_len", "std_len", "len<=3", "len>=6", "len>=8"] + [f"xpos:{c}" for c in "ktpfqodyrl"] +
                    [f"pmi:{e}->{o}" for e in TOP_END8 for o in TOP_ONS8]
                )

            X_tr_list, fnames = [], None
            for it in train:
                v, fn = build_vec(it)
                X_tr_list.append(v)
                if fnames is None: fnames = fn
            X_tr = np.array(X_tr_list)
            y_tr = [it[2] for it in train]

            XA = X_tr[[i for i, y in enumerate(y_tr) if y == "A"]]
            XB = X_tr[[i for i, y in enumerate(y_tr) if y == "B"]]
            mA, mB = XA.mean(0), XB.mean(0)
            var_pool = (np.sum((XA - mA) ** 2, 0) + np.sum((XB - mB) ** 2, 0)) / max(len(X_tr) - 2, 1) + 1e-6
            f_stat = ((mA - mB) ** 2) / var_pool
            k_eff = min(top_k, X_tr.shape[1])
            sel = np.argsort(f_stat)[-k_eff:]
            sel_names = {fnames[idx] for idx in sel}
            quire_selected_sets.append(sel_names)
            for nm in sel_names:
                feat_freq[nm] += 1

            for it in test:
                xt, _ = build_vec(it)
                dA = float(np.sum(((xt[sel] - mA[sel]) ** 2) / var_pool[sel]))
                dB = float(np.sum(((xt[sel] - mB[sel]) ** 2) / var_pool[sel]))
                pred = "A" if dA < dB else "B"
                per_cls_tot[it[2]] += 1
                if pred == it[2]:
                    correct += 1
                    per_cls_hit[it[2]] += 1

        jacs = [len(a & b) / max(len(a | b), 1) for a, b in combinations(quire_selected_sets, 2)]
        bal = 0.5 * (per_cls_hit["A"] / max(per_cls_tot["A"], 1) + per_cls_hit["B"] / max(per_cls_tot["B"], 1))
        return {
            "correct": int(correct),
            "total": len(dataset),
            "loqo_accuracy_pct": round(100.0 * correct / len(dataset), 1),
            "loqo_balanced_accuracy_pct": round(100.0 * bal, 1),
            "mean_quire_feature_jaccard": round(float(np.mean(jacs)), 3) if jacs else 1.0,
            "top_selected_features_across_quires": [
                f"{nm} ({cnt}/{len(quires)})"
                for nm, cnt in sorted(feat_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
            ],
        }

    family_ablation = {
        mode: run_loqo_ab(ab_folios, mode, top_k=12)
        for mode in (
            "Prefixes_Only",
            "Suffixes_Only",
            "Length_And_Position_Only",
            "MarginalNormalized_TransitionPMI_Only",
            "Combined_All",
        )
    }
    k_sweep = {f"K={k}": run_loqo_ab(ab_folios, "Combined_All", top_k=k) for k in (1, 2, 3, 5, 8, 12)}

    # Herbal-Only (Sec=H) Currier A vs. B LOQO (eliminates section/illustration confounding!)
    herbal_ab = [it for it in ab_folios if it[3] == "H"]
    herbal_only_loqo = run_loqo_ab(herbal_ab, "Combined_All", top_k=8)

    # Hand ($H) vs Currier ($L) contingency table disclosure
    hand_lang_table = Counter((it[4], it[2]) for it in ab_folios)

    for mode, r in family_ablation.items():
        print(f"  [9B] Currier A/B LOQO ({mode:38s}): acc={r['loqo_accuracy_pct']:5.1f}% (bal={r['loqo_balanced_accuracy_pct']:5.1f}%, 14-quire Jaccard={r['mean_quire_feature_jaccard']:.2f})")
    print(
        f"  [9B] Minimal-K LOQO Sweep: "
        + ", ".join(f"{k}={v['loqo_accuracy_pct']}%" for k, v in k_sweep.items())
        + f" | Herbal-Only (Sec=H, n={len(herbal_ab)}): LOQO={herbal_only_loqo['loqo_accuracy_pct']}% (bal={herbal_only_loqo['loqo_balanced_accuracy_pct']}%)"
    )

    # ---------- 9C: Large-Scale 50% / 50% Codex Split-Half Discovery -> Blind Confirmation ----------
    #Quires A..L (Quires 1-12) = Discovery Half; Quires M..T (Quires 13-20) = Blind Confirmation Half!
    DISC_QUIRES = set("ABCDEFGHIJKL")
    disc_p = [ln for ln in p_lines if ln.quire in DISC_QUIRES]
    conf_p = [ln for ln in p_lines if ln.quire not in DISC_QUIRES and ln.quire != "?"]

    # Step 1: Automated blind discovery ONLY on Quires 1-12 across all 280 coda-pair x initial hypotheses
    disc_vocab = Counter(t.word for ln in disc_p for t in ln.tokens)
    FINAL_CHARS = ["y", "r", "l", "n", "s", "m", "d", "o"]
    INIT_CHARS = ["q", "o", "a", "c", "s", "d", "y", "l", "k", "t"]
    best_disc = None
    for c1, c2 in combinations(FINAL_CHARS, 2):
        stems = {w[:-1] for w in disc_vocab if len(w) >= 2 and w.endswith(c1) and (w[:-1] + c2) in disc_vocab}
        if len(stems) < 10:
            continue
        s1, s2 = {s + c1 for s in stems}, {s + c2 for s in stems}
        fc = defaultdict(lambda: [Counter(), 0, Counter(), 0])
        for ln in disc_p:
            ws = [t.word for t in ln.tokens]
            for i in range(len(ws) - 1):
                if ws[i] in s1: fc[ln.folio][0][ws[i + 1][0]] += 1; fc[ln.folio][1] += 1
                elif ws[i] in s2: fc[ln.folio][2][ws[i + 1][0]] += 1; fc[ln.folio][3] += 1
        vf = [v for v in fc.values() if v[1] >= 2 and v[3] >= 2]
        if len(vf) < 15:
            continue
        for ic in INIT_CHARS:
            df = [v[0][ic] / v[1] - v[2][ic] / v[3] for v in vf]
            if any(x != 0 for x in df):
                _, pw = wilcoxon(df)
                if best_disc is None or pw < best_disc["disc_p"]:
                    best_disc = {"c1": c1, "c2": c2, "ic": ic, "disc_p": float(pw), "disc_diff_pct": round(100.0 * float(np.mean(df)), 2), "disc_n_fols": len(vf)}

    # Step 2: Freeze exact discovered rule (c1, c2 -> ic) AND test blind on Quires 13-20 (~98 folios)!
    conf_vocab = Counter(t.word for ln in conf_p for t in ln.tokens)
    c1, c2, ic = best_disc["c1"], best_disc["c2"], best_disc["ic"]
    conf_stems = {w[:-1] for w in conf_vocab if len(w) >= 2 and w.endswith(c1) and (w[:-1] + c2) in conf_vocab}
    cs1, cs2 = {s + c1 for s in conf_stems}, {s + c2 for s in conf_stems}
    cfc = defaultdict(lambda: [0, 0, 0, 0])
    for ln in conf_p:
        ws = [t.word for t in ln.tokens]
        for i in range(len(ws) - 1):
            hit = 1 if ws[i + 1].startswith(ic) else 0
            if ws[i] in cs1: cfc[ln.folio][0] += hit; cfc[ln.folio][1] += 1
            elif ws[i] in cs2: cfc[ln.folio][2] += hit; cfc[ln.folio][3] += 1
    cvf = [v for v in cfc.values() if v[1] >= 2 and v[3] >= 2]
    cdf = [v[0] / v[1] - v[2] / v[3] for v in cvf]
    _, conf_p_val = wilcoxon(cdf)

    # Also test (-r vs -l) -> a- specifically on Discovery Half vs Confirmation Half
    rl_split = {}
    for sname, slines in (("Discovery_Quires1_12", disc_p), ("Confirmation_Quires13_20", conf_p)):
        svoc = Counter(t.word for ln in slines for t in ln.tokens)
        st = {w[:-1] for w in svoc if len(w) >= 2 and w.endswith("r") and (w[:-1] + "l") in svoc}
        rs, ls = {s + "r" for s in st}, {s + "l" for s in st}
        bf = defaultdict(lambda: [0, 0, 0, 0])
        for ln in slines:
            ws = [t.word for t in ln.tokens]
            for i in range(len(ws) - 1):
                a = 1 if ws[i + 1].startswith("a") else 0
                if ws[i] in rs: bf[ln.folio][0] += a; bf[ln.folio][1] += 1
                elif ws[i] in ls: bf[ln.folio][2] += a; bf[ln.folio][3] += 1
        vv = [v for v in bf.values() if v[1] >= 2 and v[3] >= 2]
        dd = [v[0] / v[1] - v[2] / v[3] for v in vv]
        rl_split[sname] = {
            "n_folios_total": len({ln.folio for ln in slines}),
            "n_paired_folios": len(dd),
            "mean_diff_pct": round(100.0 * float(np.mean(dd)), 2),
            "folio_wilcoxon_p": float(wilcoxon(dd)[1]),
        }

    res_9c = {
        "n_discovery_folios": len({ln.folio for ln in disc_p}),
        "n_confirmation_folios": len({ln.folio for ln in conf_p}),
        "top_auto_discovered_coda_rule_on_quires_1_12": {
            "rule": f"(-{c1} vs -{c2}) -> {ic}-",
            "discovery_quires_1_12": {"n_paired_folios": best_disc["disc_n_fols"], "mean_diff_pct": best_disc["disc_diff_pct"], "wilcoxon_p": best_disc["disc_p"]},
            "blind_confirmation_quires_13_20": {"n_paired_folios": len(cdf), "mean_diff_pct": round(100.0 * float(np.mean(cdf)), 2), "wilcoxon_p": float(conf_p_val)},
        },
        "r_vs_l_to_a_split_half": rl_split,
    }
    print(
        f"  [9C] 50/50 Split-Half Audit (Disc Q1-12={res_9c['n_discovery_folios']} fols -> Blind Conf Q13-20={res_9c['n_confirmation_folios']} fols): "
        f"Top Auto-Rule (-{c1} vs -{c2})->{ic}- Conf diff={res_9c['top_auto_discovered_coda_rule_on_quires_1_12']['blind_confirmation_quires_13_20']['mean_diff_pct']:+.2f}% (p={conf_p_val:.2e}) | "
        f"(-r/-l)->a- Conf diff={rl_split['Confirmation_Quires13_20']['mean_diff_pct']:+.2f}% (p={rl_split['Confirmation_Quires13_20']['folio_wilcoxon_p']:.2e})"
    )

    out = {
        "9A_conditional_mutual_information": res_cmi,
        "9A_four_transcriber_memory_decay_replication": trans_lag_rep,
        "9B_currier_ab_feature_family_ablation": family_ablation,
        "9B_currier_ab_minimal_k_sweep": k_sweep,
        "9B_herbal_only_currier_ab_loqo": herbal_only_loqo,
        "9B_hand_vs_currier_contingency": {f"Hand_{h}_Currier_{l}": c for (h, l), c in sorted(hand_lang_table.items())},
        "9C_codex_50_50_split_half_confirmation": res_9c,
    }
    (ROOT / "results/exp9_conditional_markov_and_ab_decomposition.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp9()
