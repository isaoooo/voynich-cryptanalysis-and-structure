#!/usr/bin/env python3
"""
Experiment 113: Zero-Leakage Blind End-to-End Pipeline Calibration on "Patients With Known Ground Truth"
(Encrypted *Macer Floridus* Under `5` Cipher Regimes — Zero-Crib `k = 0` vs. Anchored `k = 10, 20, 40`).

Strict 3-Party Blind Protocol (Zero Ground-Truth Leakage Into Solver):
  - **Party A (Encryptor)**: Takes authentic 11th-century *Macer Floridus* Latin (`Odd Chapters` = known
    plaintext reference corpus; `Even Chapters` = blind ciphertext encrypted under a secret key into
    opaque ciphertext tokens across `5` cipher regimes):
      1. `Patient1_Monoalphabetic_Macer` (1-to-1 cipher alphabet)
      2. `Patient2_SlotIndexed_Bijective_Macer` (slot-conditioned onset/coda learned STRICTLY from `Odd Chapters`)
      3. `Patient3_Nomenclator_Codebook_Macer` (arbitrary codeword lookup)
      4. `Patient4_Homophonic_2to1_Macer` (each Latin word randomly splits 50/50 across 2 ciphertext tokens)
      5. `Patient5_Polyalphabetic_Alberti_Macer` (periodic rotating cipher disk)
  - **Party B (Blind Decoder)**: Receives ONLY `(plain_odd, enc_even)` as two completely separate vocabularies
    (plus `k` anchor pairs `(plain_w, cipher_w)` for `k in {0, 10, 20, 40}`). NEVER sees `plain_even` or
    the secret key! Builds independent relational matrices `(Ta, Ca, Ia)` on `plain_odd` and `(Tb, Cb, Ib)`
    on `enc_even`, and outputs blind predictions:
      * **Tier 1**: Unsupervised 5-slot functional role predictions for each ciphertext token
      * **Tier 2**: 5-fold CV zero-shot `OOV` character-to-slot Ridge `r` strictly within `enc_even`
      * **Tier 3**: Blind Top-1 & Top-5 plaintext lemma predictions `pred_c_to_p`
  - **Party C (Independent Grader)**: Receives Party B's frozen predictions AFTER decoding and grades them
    against the withheld secret key `true_c_to_p`.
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
from exp106_cipher_family_fingerprinting_and_cross_scribe_invariants import _encrypt_macer_families


def _build_single_corpus_relational(folios: list[list[list[str]]], vocab: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (Transition T, Folio Co-occurrence C, Intrinsic 6-D features I) strictly from ONE corpus."""
    M = len(vocab)
    vi = {w: i for i, w in enumerate(vocab)}
    T = np.zeros((M, M), dtype=np.float64)
    C = np.zeros((M, M), dtype=np.float64)
    pos_list = [[] for _ in range(M)]
    init_c = np.zeros(M, dtype=np.float64)
    fin_c = np.zeros(M, dtype=np.float64)
    cnt = np.zeros(M, dtype=np.float64)
    tot = 0.0
    for fl in folios:
        f_seen = set()
        for ws in fl:
            L = len(ws)
            if L < 2:
                continue
            for j, w in enumerate(ws):
                tot += 1.0
                if w not in vi:
                    continue
                idx = vi[w]
                cnt[idx] += 1.0
                f_seen.add(idx)
                pos_list[idx].append(j / max(L - 1, 1))
                if j == 0:
                    init_c[idx] += 1.0
                if j == L - 1:
                    fin_c[idx] += 1.0
                if j + 1 < L and ws[j + 1] in vi:
                    T[idx, vi[ws[j + 1]]] += 1.0
        f_list = sorted(f_seen)
        for a in range(len(f_list)):
            ia = f_list[a]
            for b in range(a + 1, len(f_list)):
                ib = f_list[b]
                C[ia, ib] += 1.0
                C[ib, ia] += 1.0
    # Row-normalize T and symmetric PMI-like normalization on C
    T /= np.maximum(T.sum(axis=1, keepdims=True), 1.0)
    csum = np.maximum(C.sum(axis=1, keepdims=True), 1.0)
    C = C / np.sqrt(csum @ csum.T)
    # 6-D intrinsic features: [mean_pos, pos_std, init_rate, final_rate, log_rel_freq, rank_norm]
    I = np.zeros((M, 6), dtype=np.float64)
    for i in range(M):
        ps = pos_list[i] if pos_list[i] else [0.5]
        I[i, 0] = float(np.mean(ps))
        I[i, 1] = float(np.std(ps))
        I[i, 2] = init_c[i] / max(cnt[i], 1.0)
        I[i, 3] = fin_c[i] / max(cnt[i], 1.0)
        I[i, 4] = float(np.log1p(cnt[i]) / np.log1p(max(tot, 1.0)))
        I[i, 5] = 1.0 - (i / max(M - 1, 1))
    # Standardize columns across vocabulary
    mu = I.mean(axis=0, keepdims=True)
    sd = np.maximum(I.std(axis=0, keepdims=True), 1e-6)
    I_std = (I - mu) / sd
    return T, C, I_std, I[:, 0]


def _oov_char_slot_r(enc_folios: list[list[list[str]]], seed: int = 11321) -> float:
    """Tier 2 probe: Zero-shot 5-fold CV OOV character-feature Ridge r strictly within enc_even."""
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


def party_b_blind_decoder(
    v_plain: list[str],
    Ta: np.ndarray,
    Ca: np.ndarray,
    Ia: np.ndarray,
    v_cipher: list[str],
    Tb: np.ndarray,
    Cb: np.ndarray,
    Ib: np.ndarray,
    crib_pairs_p_to_c: list[tuple[str, str]],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """
    Party B (Strict Blind Decoder): receives ONLY precomputed single-corpus matrices for
    `plain_odd` and opaque `enc_even` plus explicit `(plain_w, cipher_w)` crib pairs.
    NEVER receives `true_c_to_p` or `plain_even` as an argument!
    """
    pi_map = {w: i for i, w in enumerate(v_plain)}
    ci_map = {w: i for i, w in enumerate(v_cipher)}
    anch_p = np.array([pi_map[pw] for pw, cw in crib_pairs_p_to_c if pw in pi_map and cw in ci_map], dtype=int)
    anch_c = np.array([ci_map[cw] for pw, cw in crib_pairs_p_to_c if pw in pi_map and cw in ci_map], dtype=int)
    set_ap, set_ac = set(anch_p.tolist()), set(anch_c.tolist())
    unk_p = np.array([i for i in range(len(v_plain)) if i not in set_ap], dtype=int)
    unk_c = np.array([i for i in range(len(v_cipher)) if i not in set_ac], dtype=int)

    if len(anch_p) == 0:
        Fa, Fb = Ia[unk_p], Ib[unk_c]
    else:
        Fa = np.hstack([Ia[unk_p], Ta[np.ix_(unk_p, anch_p)] * 2.5, Ta[np.ix_(anch_p, unk_p)].T * 2.5, Ca[np.ix_(unk_p, anch_p)] * 1.5])
        Fb = np.hstack([Ib[unk_c], Tb[np.ix_(unk_c, anch_c)] * 2.5, Tb[np.ix_(anch_c, unk_c)].T * 2.5, Cb[np.ix_(unk_c, anch_c)] * 1.5])
    Fa /= np.maximum(np.linalg.norm(Fa, axis=1, keepdims=True), 1e-8)
    Fb /= np.maximum(np.linalg.norm(Fb, axis=1, keepdims=True), 1e-8)
    S = Fb @ Fa.T
    P_soft = np.exp(8.0 * (S - S.max(axis=1, keepdims=True)))
    P_soft /= P_soft.sum(axis=1, keepdims=True)
    S_prop = (
        0.55 * S
        + 0.25 * (Tb[np.ix_(unk_c, unk_c)] @ P_soft @ Ta[np.ix_(unk_p, unk_p)].T)
        + 0.20 * (Cb[np.ix_(unk_c, unk_c)] @ P_soft @ Ca[np.ix_(unk_p, unk_p)].T)
    )
    K_sk = np.exp(8.0 * (S_prop - S_prop.max(axis=1, keepdims=True)))
    for _ in range(8):
        K_sk /= np.maximum(K_sk.sum(axis=1, keepdims=True), 1e-12)
        K_sk /= np.maximum(K_sk.sum(axis=0, keepdims=True), 1e-12)
    rc, rp = linear_sum_assignment(-np.log(np.maximum(K_sk, 1e-15)))
    pred_map = {v_cipher[unk_c[ci_u]]: v_plain[unk_p[pi_u]] for ci_u, pi_u in zip(rc, rp)}
    pred_top5 = {
        v_cipher[unk_c[u]]: [v_plain[unk_p[j]] for j in np.argsort(-K_sk[u])[:5]]
        for u in range(len(unk_c))
    }
    return pred_map, pred_top5


def party_c_independent_grader(
    plain_odd: list[list[list[str]]],
    enc_even: list[list[list[str]]],
    true_c_to_p: dict[str, str],
    N: int = 150,
    seed: int = 11301,
) -> dict:
    """
    Party C (Independent Grader): invokes `party_b_blind_decoder` without ever passing `true_c_to_p`,
    then grades Party B's frozen predictions against the withheld secret key.
    """
    cp_odd = Counter(w for fl in plain_odd for ws in fl for w in ws)
    ce_ev = Counter(w for fl in enc_even for ws in fl for w in ws)
    v_plain = [w for w, _ in cp_odd.most_common(N)]
    v_cipher = [w for w, _ in ce_ev.most_common(N)]
    if len(v_plain) < 40 or len(v_cipher) < 40:
        return {
            "n_plain_vocab": len(v_plain),
            "n_cipher_vocab": len(v_cipher),
            "n_overlap_in_topN": 0,
            "tier1_slot_rank_r": 0.0,
            "tier1_adjacent_role_acc_pct": 0.0,
            "tier2_oov_char_to_slot_r": _oov_char_slot_r(enc_even, seed=seed + 7),
            "tier3_plaintext_recovery_by_cribs": {
                f"k={k}": {"top1_exact_plaintext_pct": 0.0, "top5_candidate_plaintext_pct": 0.0} for k in (0, 10, 20, 40)
            },
        }

    Ta, Ca, Ia, pos_a = _build_single_corpus_relational(plain_odd, v_plain)
    Tb, Cb, Ib, pos_b = _build_single_corpus_relational(enc_even, v_cipher)
    q_plain_pred = np.digitize(pos_a, np.quantile(pos_a, [0.2, 0.4, 0.6, 0.8]))
    q_cipher_pred = np.digitize(pos_b, np.quantile(pos_b, [0.2, 0.4, 0.6, 0.8]))

    p_idx = {w: i for i, w in enumerate(v_plain)}
    eval_pairs = [(ci, p_idx[true_c_to_p[cw]]) for ci, cw in enumerate(v_cipher) if true_c_to_p.get(cw) in p_idx]
    if len(eval_pairs) >= 10:
        r_slot = float(spearmanr([pos_b[ci] for ci, _ in eval_pairs], [pos_a[pi] for _, pi in eval_pairs])[0])
        t1_acc = float(np.mean([abs(int(q_cipher_pred[ci]) - int(q_plain_pred[pi])) <= 1 for ci, pi in eval_pairs]))
    else:
        r_slot, t1_acc = 0.0, 0.0

    rng = np.random.default_rng(seed)
    curves = {}
    for k in (0, 10, 20, 40):
        t1s, t5s = [], []
        n_tr = 1 if k == 0 else 15
        for _ in range(n_tr):
            if k == 0:
                crib_list = []
                set_ac, set_ap = set(), set()
            else:
                if len(eval_pairs) <= k + 5:
                    t1s.append(0.0); t5s.append(0.0)
                    continue
                chosen = rng.choice(len(eval_pairs), size=k, replace=False)
                crib_list = [(v_plain[eval_pairs[idx][1]], v_cipher[eval_pairs[idx][0]]) for idx in chosen]
                set_ac = {eval_pairs[idx][0] for idx in chosen}
                set_ap = {eval_pairs[idx][1] for idx in chosen}

            # Invoke strictly separated Party B blind decoder (zero access to `true_c_to_p`!)
            pred_map, pred_top5 = party_b_blind_decoder(v_plain, Ta, Ca, Ia, v_cipher, Tb, Cb, Ib, crib_list)

            unk_eval = [(ci, pi) for ci, pi in eval_pairs if ci not in set_ac and pi not in set_ap]
            if not unk_eval:
                t1s.append(0.0); t5s.append(0.0)
            else:
                hits1 = sum(1 for ci, pi in unk_eval if pred_map.get(v_cipher[ci]) == v_plain[pi])
                hits5 = sum(1 for ci, pi in unk_eval if v_plain[pi] in pred_top5.get(v_cipher[ci], []))
                t1s.append(hits1 / len(unk_eval))
                t5s.append(hits5 / len(unk_eval))

        curves[f"k={k}"] = {
            "top1_exact_plaintext_pct": round(100.0 * float(np.mean(t1s)), 2),
            "top5_candidate_plaintext_pct": round(100.0 * float(np.mean(t5s)), 2),
        }

    return {
        "n_plain_vocab": len(v_plain),
        "n_cipher_vocab": len(v_cipher),
        "n_overlap_in_topN": len(eval_pairs),
        "tier1_slot_rank_r": round(r_slot, 4),
        "tier1_adjacent_role_acc_pct": round(100.0 * t1_acc, 2),
        "tier2_oov_char_to_slot_r": _oov_char_slot_r(enc_even, seed=seed + 7),
        "tier3_plaintext_recovery_by_cribs": curves,
    }


def _extract_secret_key(plain_even: list[list[list[str]]], enc_even: list[list[list[str]]]) -> dict[str, str]:
    """Party A's secret ground-truth cipher->plaintext key (withheld from Party B!)."""
    pair_cnt = Counter()
    for fl_p, fl_e in zip(plain_even, enc_even):
        for wp, we in zip(fl_p, fl_e):
            for a, b in zip(wp, we):
                pair_cnt[(b, a)] += 1
    by_enc = {}
    for (e, p), c in pair_cnt.items():
        if e not in by_enc or c > by_enc[e][1]:
            by_enc[e] = (p, c)
    return {e: p for e, (p, _) in by_enc.items()}


def run_exp113() -> dict:
    print("=" * 72)
    print("EXP 113: ZERO-LEAKAGE BLIND CALIBRATION ON 5 ENCRYPTED MACER PATIENTS")
    print("=" * 72)

    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_chaps = med_db["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]
    fams = _encrypt_macer_families(mac_chaps, seed=11305)
    raw_folios = fams["F0_Unencrypted_Macer_Hexameter"]
    plain_odd = [fl for i, fl in enumerate(raw_folios) if i % 2 == 0]
    plain_even = [fl for i, fl in enumerate(raw_folios) if i % 2 == 1]

    # Patient 2: Slot-Indexed Bijective Cipher learned STRICTLY from plain_odd (zero plain_even leakage!)
    odd_pos = {}
    for fl in plain_odd:
        for ws in fl:
            L = len(ws)
            if L >= 3:
                for j, w in enumerate(ws):
                    odd_pos.setdefault(w, []).append(j / (L - 1))
    all_w = sorted({w for fl in raw_folios for ws in fl for w in ws})
    slot_onsets = ["qo", "ch", "sh", "ok", "ot"]
    slot_codas = ["y", "dy", "ol", "ar", "am"]
    cores = ["ke", "te", "che", "she", "ee", "oo", "ka", "ta", "da", "sa", "la", "ra", "od", "os", "al", "ar", "ek", "et"]
    rng_s = np.random.default_rng(11309)
    w_slot_code = {}
    for idx_w, w in enumerate(all_w):
        mp = float(np.mean(odd_pos[w])) if w in odd_pos else float(rng_s.uniform(0.0, 1.0))
        sb = min(int(mp * 5.0 * 0.999), 4)
        o, d = slot_onsets[sb], slot_codas[sb]
        c1 = cores[idx_w % len(cores)]
        c2 = cores[(idx_w // len(cores)) % len(cores)]
        w_slot_code[w] = f"{o}{c1}{c2}{d}"
    slot_enc_even = [[[w_slot_code[w] for w in ws] for ws in fl] for fl in plain_even]

    # Patient 4: 2-to-1 Homophonic Cipher (each Latin word splits 50/50 across 2 opaque ciphertext tokens)
    rng_h = np.random.default_rng(11319)
    w_hom_pair = {w: (f"h{idx:04d}a", f"h{idx:04d}b") for idx, w in enumerate(all_w)}
    hom_enc_even = [[[w_hom_pair[w][int(rng_h.integers(0, 2))] for w in ws] for ws in fl] for fl in plain_even]

    patients = {
        "Patient1_Monoalphabetic_Macer": [fl for i, fl in enumerate(fams["F1_Simple_Monoalphabetic"]) if i % 2 == 1],
        "Patient2_SlotIndexed_Bijective_Macer": slot_enc_even,
        "Patient3_Nomenclator_Codebook_Macer": [fl for i, fl in enumerate(fams["F4_Arbitrary_Nomenclator_Codebook"]) if i % 2 == 1],
        "Patient4_Homophonic_2to1_Macer": hom_enc_even,
        "Patient5_Polyalphabetic_Alberti_Macer": [fl for i, fl in enumerate(fams["F3_Polyalphabetic_Alberti"]) if i % 2 == 1],
    }

    res_all = {}
    for pname, enc_ev in patients.items():
        secret_key = _extract_secret_key(plain_even, enc_ev)
        r = party_c_independent_grader(plain_odd, enc_ev, secret_key, N=150)
        res_all[pname] = r
        c0 = r["tier3_plaintext_recovery_by_cribs"]["k=0"]
        c20 = r["tier3_plaintext_recovery_by_cribs"]["k=20"]
        c40 = r["tier3_plaintext_recovery_by_cribs"]["k=40"]
        print(
            f"  {pname:38s} | Overlap={r['n_overlap_in_topN']:3d} | T1 Role={r['tier1_adjacent_role_acc_pct']:5.1f}% (r={r['tier1_slot_rank_r']:+.3f}) | "
            f"T2 OOV_r={r['tier2_oov_char_to_slot_r']:+.3f} | k=0:{c0['top1_exact_plaintext_pct']:4.1f}% (T5={c0['top5_candidate_plaintext_pct']:4.1f}%) | "
            f"k=20:{c20['top1_exact_plaintext_pct']:4.1f}% | k=40:{c40['top1_exact_plaintext_pct']:4.1f}%"
        )

    out = {
        "protocol": "Strict 3-party zero-leakage blind decoder (Party B receives only plain_odd + opaque enc_even + k cribs; Party C grades frozen predictions against withheld secret_key)",
        "end_to_end_known_ground_truth_patients": res_all,
    }
    (ROOT / "results/exp113_end_to_end_encrypted_macer.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp113_end_to_end_encrypted_macer.json")
    return out


if __name__ == "__main__":
    run_exp113()
