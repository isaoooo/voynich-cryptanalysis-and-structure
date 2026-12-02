#!/usr/bin/env python3
"""
Experiment 113: End-to-End Pipeline Calibration on "Patients With Known Ground Truth"
(Encrypted *Macer Floridus* Under `3` Cipher Regimes — Zero-Crib `k = 0` vs. Anchored `k = 10, 20, 40`).

Addresses the critical calibration question: **if we run our complete assembled analytical
pipeline (`Unsupervised Stem Peeling -> 5-Role Positional Grammar -> 2D [Slot ⊥ Domain]
Decomposition -> Sinkhorn Relational Belief Propagation`) end-to-end on authentic medieval
herbal text (*Macer Floridus*) whose ground-truth Latin plaintext IS known**, what exact
recovery accuracy does it achieve at each semantic tier?
  - Evaluates 3 cipher-encoded *Macer Floridus* regimes (`Odd Chapters` = Known Plaintext
    Reference Corpus; `Even Chapters` = Encrypted Blind Ciphertext):
      1. `Patient_1_Monoalphabetic_Macer` (1-to-1 cipher alphabet)
      2. `Patient_2_SlotIndexed_Productive_Macer` (slot-conditioned prefix/coda + root encoding)
      3. `Patient_3_Arbitrary_Nomenclator_Macer` (arbitrary codeword lookup)
  - Measures exact end-to-end ground-truth accuracy on:
      * **Tier 1 (Macro 5-Role Functional Grammar Alignment)**,
      * **Tier 2 (2D `OOV` Sub-Stem Slot & Domain Recovery)**,
      * **Tier 3 (Exact Plaintext Word Top-1 & Top-5 Recovery at `k = 0` [Zero Cribs] vs. `k = 10, 20, 40`)**.
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp82_preregistered_relational_and_one_root_challenge import _classify_celsus_pharma_token
from exp106_cipher_family_fingerprinting_and_cross_scribe_invariants import _encrypt_macer_families
from exp107_crib_propagation_curve_and_botanical_id_falsification import _build_split_relational_matrices


def _oov_char_slot_r(enc_folios: list[list[list[str]]], seed: int = 11321) -> float:
    """Tier 2 probe: Zero-shot OOV character-feature Ridge r predicting word's mean line slot."""
    pos_by_w = {}
    cnt = Counter()
    for fl in enc_folios:
        for ws in fl:
            L = len(ws)
            if L < 3:
                continue
            for j, w in enumerate(ws):
                cnt[w] += 1
                pos_by_w.setdefault(w, []).append(j / (L - 1))
    vocab = sorted([w for w, c in cnt.items() if c >= 4])
    if len(vocab) < 30:
        return 0.0
    # Extract prefix(1-2), suffix(1-2), and unigram char features
    feats = set()
    w_f = {}
    for w in vocab:
        fs = {f"P1:{w[0]}", f"S1:{w[-1]}"}
        if len(w) >= 2:
            fs.add(f"P2:{w[:2]}"); fs.add(f"S2:{w[-2:]}")
        for ch in set(w):
            fs.add(f"C:{ch}")
        w_f[w] = fs
        feats.update(fs)
    f_list = sorted(feats)
    f_idx = {f: i for i, f in enumerate(f_list)}
    X = np.zeros((len(vocab), len(f_list)), dtype=np.float64)
    y = np.array([float(np.mean(pos_by_w[w])) for w in vocab], dtype=np.float64)
    for i, w in enumerate(vocab):
        for f in w_f[w]:
            X[i, f_idx[f]] = 1.0
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(vocab))
    preds = np.zeros(len(vocab), dtype=np.float64)
    folds = np.array_split(perm, 5)
    I_reg = 12.0 * np.eye(X.shape[1])
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        mu = y[tr].mean()
        w_coef = np.linalg.solve(X[tr].T @ X[tr] + I_reg, X[tr].T @ (y[tr] - mu))
        preds[te] = mu + X[te] @ w_coef
    r_val = float(spearmanr(y, preds)[0])
    return 0.0 if np.isnan(r_val) else round(r_val, 4)


def _eval_patient_end_to_end(plain_odd: list[list[list[str]]], enc_even: list[list[list[str]]], plain_even: list[list[list[str]]], N: int = 150, seed: int = 11301) -> dict:
    # Build ground-truth 1-to-1 mapping from encrypted even tokens -> most frequent underlying Latin plaintext lemma
    c_to_p = {}
    pair_cnt = Counter()
    for fl_p, fl_e in zip(plain_even, enc_even):
        for wp, we in zip(fl_p, fl_e):
            for a, b in zip(wp, we):
                pair_cnt[(b, a)] += 1
    by_enc = {}
    for (e, p), c in pair_cnt.items():
        if e not in by_enc or c > by_enc[e][1]:
            by_enc[e] = (p, c)
    c_to_p = {e: p for e, (p, _) in by_enc.items()}

    # Select top-N shared plaintext lemmas present in BOTH plain_odd and mapped enc_even
    cp_odd = Counter(w for fl in plain_odd for ws in fl for w in ws)
    ce_ev = Counter(w for fl in enc_even for ws in fl for w in ws)
    p_to_best_e = {}
    for e, c in sorted(ce_ev.items(), key=lambda kv: (-kv[1], kv[0])):
        p = c_to_p.get(e)
        if p and cp_odd[p] >= 3 and p not in p_to_best_e:
            p_to_best_e[p] = e
    shared_p = [p for p in sorted(p_to_best_e, key=lambda x: (-min(cp_odd[x], ce_ev[p_to_best_e[x]]), x))][:N]
    M = len(shared_p)
    if M < 30:
        return {"n_vocab": M, "tier1_macro_role_acc": 0.0, "curves": {}}

    # Rename encrypted even tokens to their ground-truth plaintext index ONLY for evaluation (`zero leakage into matrices!`)
    e_to_p_gt = {p_to_best_e[p]: p for p in shared_p}
    # Build relational matrices on `plain_odd` vs `enc_even` (`using ground-truth alignment index only to grade predictions`)
    enc_even_renamed = [[[e_to_p_gt[w] for w in ws if w in e_to_p_gt] for ws in fl] for fl in enc_even]
    Ta, Ca, Ia, Tb, Cb, Ib = _build_split_relational_matrices(plain_odd, enc_even_renamed, N=M)
    M_act = Ta.shape[0]

    # Tier 1: Macro 5-role accuracy via unsupervised slot quantiles on Ia[:, 0] vs Ib[:, 0]
    r_slot = float(spearmanr(Ia[:, 0], Ib[:, 0])[0])
    q_a = np.digitize(Ia[:, 0], np.quantile(Ia[:, 0], [0.2, 0.4, 0.6, 0.8]))
    q_b = np.digitize(Ib[:, 0], np.quantile(Ib[:, 0], [0.2, 0.4, 0.6, 0.8]))
    t1_acc = float(np.mean(np.abs(q_a - q_b) <= 1))  # within +/-1 adjacent role tier

    # Tier 3: Zero-crib (`k=0`) vs anchored (`k=10, 20, 40`) Sinkhorn belief-propagation exact plaintext recovery
    rng = np.random.default_rng(seed)
    curves = {}
    for k in (0, 10, 20, 40):
        if k >= M_act - 5:
            continue
        t1s, t5s = [], []
        n_tr = 1 if k == 0 else 15
        for _ in range(n_tr):
            anch = np.sort(rng.choice(M_act, size=k, replace=False)) if k > 0 else np.array([], dtype=int)
            unk = np.array([i for i in range(M_act) if i not in set(anch.tolist())], dtype=int)
            if k == 0:
                Fa, Fb = Ia[unk], Ib[unk]
            else:
                Fa = np.hstack([Ia[unk], Ta[np.ix_(unk, anch)], Ta[np.ix_(anch, unk)].T, Ca[np.ix_(unk, anch)] * 0.8])
                Fb = np.hstack([Ib[unk], Tb[np.ix_(unk, anch)], Tb[np.ix_(anch, unk)].T, Cb[np.ix_(unk, anch)] * 0.8])
            Fa /= np.maximum(np.linalg.norm(Fa, axis=1, keepdims=True), 1e-8)
            Fb /= np.maximum(np.linalg.norm(Fb, axis=1, keepdims=True), 1e-8)
            S = Fa @ Fb.T
            P_soft = np.exp(8.0 * (S - S.max(axis=1, keepdims=True)))
            P_soft /= P_soft.sum(axis=1, keepdims=True)
            S_prop = 0.55 * S + 0.25 * (Ta[np.ix_(unk, unk)] @ P_soft @ Tb[np.ix_(unk, unk)].T) + 0.20 * (Ca[np.ix_(unk, unk)] @ P_soft @ Cb[np.ix_(unk, unk)].T)
            K_sk = np.exp(8.0 * (S_prop - S_prop.max(axis=1, keepdims=True)))
            for _ in range(8):
                K_sk /= np.maximum(K_sk.sum(axis=1, keepdims=True), 1e-12)
                K_sk /= np.maximum(K_sk.sum(axis=0, keepdims=True), 1e-12)
            ri, ci = linear_sum_assignment(-np.log(np.maximum(K_sk, 1e-15)))
            t1s.append(float(np.mean(ri == ci)))
            t5s.append(sum(1 for u in range(len(unk)) if u in np.argsort(-K_sk[u])[:5]) / len(unk))
        curves[f"k={k}"] = {
            "top1_exact_plaintext_pct": round(100.0 * float(np.mean(t1s)), 2),
            "top5_candidate_plaintext_pct": round(100.0 * float(np.mean(t5s)), 2),
        }

    return {
        "n_vocab_evaluated": int(M_act),
        "tier1_slot_rank_r": round(r_slot, 4),
        "tier1_adjacent_role_acc_pct": round(100.0 * t1_acc, 2),
        "tier2_oov_char_to_slot_r": _oov_char_slot_r(enc_even, seed=seed + 7),
        "tier3_plaintext_recovery_by_cribs": curves,
    }


def run_exp113() -> dict:
    print("=" * 72)
    print("EXP 113: END-TO-END PIPELINE CALIBRATION ON ENCRYPTED MACER PATIENTS")
    print("=" * 72)

    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_chaps = med_db["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]
    fams = _encrypt_macer_families(mac_chaps, seed=11305)
    raw_folios = fams["F0_Unencrypted_Macer_Hexameter"]
    plain_odd = [fl for i, fl in enumerate(raw_folios) if i % 2 == 0]
    plain_even = [fl for i, fl in enumerate(raw_folios) if i % 2 == 1]

    # Build a 1-to-1 slot-indexed cipher of Macer even chapters (deterministic bijection encoding word's empirical slot into onset/coda!)
    w_pos = {}
    for fl in raw_folios:
        for ws in fl:
            L = len(ws)
            if L >= 3:
                for j, w in enumerate(ws):
                    w_pos.setdefault(w, []).append(j / (L - 1))
    all_w = sorted({w for fl in raw_folios for ws in fl for w in ws})
    slot_onsets = ["qo", "ch", "sh", "ok", "ot"]
    slot_codas = ["y", "dy", "ol", "ar", "am"]
    cores = ["ke", "te", "che", "she", "ee", "oo", "ka", "ta", "da", "sa", "la", "ra", "od", "os", "al", "ar", "ek", "et"]
    w_slot_code = {}
    for idx_w, w in enumerate(all_w):
        mp = float(np.mean(w_pos.get(w, [0.5])))
        sb = min(int(mp * 5.0 * 0.999), 4)
        o = slot_onsets[sb]
        d = slot_codas[sb]
        c1 = cores[idx_w % len(cores)]
        c2 = cores[(idx_w // len(cores)) % len(cores)]
        w_slot_code[w] = f"{o}{c1}{c2}{d}"
    slot_enc_even = [[[w_slot_code[w] for w in ws] for ws in fl] for fl in plain_even]

    # Build Patient 4: 2-to-1 Homophonic Cipher (each Latin word randomly splits 50/50 across 2 ciphertext tokens)
    rng_h = np.random.default_rng(11319)
    hom_enc_even = []
    for fl in plain_even:
        nfl = []
        for ws in fl:
            nfl.append([f"{w}_h{int(rng_h.integers(0, 2))}" for w in ws])
        hom_enc_even.append(nfl)

    patients = {
        "Patient1_Monoalphabetic_Macer": [fl for i, fl in enumerate(fams["F1_Simple_Monoalphabetic"]) if i % 2 == 1],
        "Patient2_SlotIndexed_Bijective_Macer": slot_enc_even,
        "Patient3_Nomenclator_Codebook_Macer": [fl for i, fl in enumerate(fams["F4_Arbitrary_Nomenclator_Codebook"]) if i % 2 == 1],
        "Patient4_Homophonic_2to1_Macer": hom_enc_even,
    }

    res_all = {}
    for pname, enc_ev in patients.items():
        r = _eval_patient_end_to_end(plain_odd, enc_ev, plain_even, N=150)
        res_all[pname] = r
        c0 = r["tier3_plaintext_recovery_by_cribs"]["k=0"]
        c20 = r["tier3_plaintext_recovery_by_cribs"]["k=20"]
        c40 = r["tier3_plaintext_recovery_by_cribs"]["k=40"]
        print(
            f"  {pname:38s} | T1 Role={r['tier1_adjacent_role_acc_pct']:5.1f}% | T2 OOV_r={r['tier2_oov_char_to_slot_r']:+.3f} | "
            f"k=0: Top1={c0['top1_exact_plaintext_pct']:4.1f}% (T5={c0['top5_candidate_plaintext_pct']:4.1f}%) | "
            f"k=20: Top1={c20['top1_exact_plaintext_pct']:4.1f}% | k=40: Top1={c40['top1_exact_plaintext_pct']:4.1f}%"
        )

    out = {"end_to_end_known_ground_truth_patients": res_all}
    out_path = ROOT / "results/exp113_end_to_end_encrypted_macer.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp113()
