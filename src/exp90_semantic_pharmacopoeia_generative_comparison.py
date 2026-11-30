#!/usr/bin/env python3
"""
Experiment 90: Meaning-Structured Procedural Pharmacopoeia Generative Model vs.
Unstructured Statistical LM & Static Slot Baselines on Held-Out MS 408 Even Quires.

Directly tests — without claiming plaintext decipherment — whether factoring MS 408 generation
into a **5-role procedural state machine + productive stem/affix morphology + boundary/domino
realization** improves **exact out-of-sample predictive compression (bits/token & MDL)** on
**unseen MS 408 Even Quires** over unstructured surface statistical models.

Every model is calibrated **strictly on MS 408 Odd Quires (`10` quires; scalar interpolation
weights selected on an internal `85% / 15%` Odd-Quire split, ZERO access to Even Quires)** and
is **provably normalized to machine precision (`sum_{w in Sigma*} P(w | history) == 1.0`)** over
both in-vocabulary words and the infinite open-vocabulary character space `Sigma* \ V_odd`:

  1. `M0_Unigram_Plus_CharOOV`: unstructured word unigram + exact character-bigram `OOV` prior.
  2. `M1_Unstructured_Surface_Bigram_LM`: Odd-validated interpolated word-bigram Markov chain.
  3. `M2_Static_5Slot_Role_Morphology_NoGraph`: independent 5-slot role prior `P(r_t | slot_t, b_t)`
     driving factored `(prefix + stem + suffix)` morphological realization + role-specific `OOV` spelling.
  4. `M3_Procedural_Role_HMM_Plus_MorphDomino`: adds `P(r_t | r_{t-1})` procedural role transitions +
     within-line `coda(w_{t-1}) -> onset(w_t)` domino coupling (exact normalized distribution!).
  5. `M3_External_MacerFloridus_PMI_Transfer`: isolates the pure inter-role procedural transition term
     by injecting the **external 11th-century *Macer Floridus* (`De viribus herbarum`) transition PMI
     matrix** under the frozen Odd-Quire bijection `[2, 0, 1, 3, 4]` vs. all `120` role permutations.
"""
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp82_preregistered_relational_and_one_root_challenge import _classify_celsus_pharma_token
from exp87_blind_folio_structural_content_prediction import _fit_training_roles_and_k9


def _transition_pmi_matrix(M: np.ndarray) -> np.ndarray:
    P = M / max(float(M.sum()), 1e-12)
    r_m = P.sum(axis=1, keepdims=True)
    c_m = P.sum(axis=0, keepdims=True)
    return np.log2(np.maximum(P, 1e-12) / np.maximum(r_m @ c_m, 1e-12))


def _split_word_parts(w: str, peel_fn, is_p0: bool, is_end: bool) -> tuple[str, str, str]:
    st = peel_fn(w, is_p0, is_end)
    idx = w.find(st)
    if idx >= 0:
        return w[:idx], st, w[idx + len(st) :]
    return "", w, ""


def _build_char_bigram_model(words_weights: dict[str, float], base_alphabet: set[str], alpha: float = 0.5):
    """Exact normalized character Markov chain over `base_alphabet U {'<UNK>'} + '$'` (`sum_{s in Sigma*} P(s) == 1.0`)."""
    cnt = defaultdict(Counter)
    for w, wt in words_weights.items():
        prev = "^"
        for ch in w:
            c_sym = ch if ch in base_alphabet else "<UNK>"
            cnt[prev][c_sym] += wt
            prev = c_sym
        cnt[prev]["$"] += wt
    V = len(base_alphabet) + 2

    def log2_p(s: str) -> float:
        lp = 0.0
        prev = "^"
        for ch in s:
            c_sym = ch if ch in base_alphabet else "<UNK>"
            c_row = cnt[prev]
            tot = sum(c_row.values()) + alpha * V
            lp += float(np.log2((c_row.get(c_sym, 0.0) + alpha) / tot))
            prev = c_sym
        c_row = cnt[prev]
        tot = sum(c_row.values()) + alpha * V
        lp += float(np.log2((c_row.get("$", 0.0) + alpha) / tot))
        return lp

    return log2_p


def run_exp90() -> dict:
    print("=" * 72)
    print("EXP 90: PROCEDURAL PHARMACOPOEIA GENERATIVE MODEL VS. BASELINES (EVEN QUIRES)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = sorted({q for i, q in enumerate(all_q) if i % 2 == 1})

    odd_lines = []
    even_by_q = defaultdict(list)
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 3:
            continue
        q = fmeta.get(l.folio, {}).get("Q", "?")
        ws = [t.word for t in l.tokens]
        if q in odd_q:
            odd_lines.append((l.folio, bool(l.is_para_start_line), ws))
        elif q in even_q:
            even_by_q[q].append((l.folio, bool(l.is_para_start_line), ws))

    even_qs_active = sorted(q for q, ls in even_by_q.items() if len(ls) >= 10)

    # Internal 85%/15% split of Odd Quires strictly for scalar hyperparameter tuning (zero Even-Quire peeking)
    n_odd_split = int(0.85 * len(odd_lines))
    odd_sub_tr = odd_lines[:n_odd_split]
    odd_sub_val = odd_lines[n_odd_split:]

    # Tune surface bigram lambda strictly on Odd-Quire 85/15 split
    sub_wc = Counter(w for _, _, ws in odd_sub_tr for w in ws)
    sub_tot = sum(sub_wc.values())
    sub_bg = defaultdict(Counter)
    for _, _, ws in odd_sub_tr:
        pv = "<BOS>"
        for w in ws:
            sub_bg[pv][w] += 1
            pv = w
    best_lam1, best_v_loss = 0.08, 1e18
    for cand_lam in (0.03, 0.06, 0.10, 0.15, 0.22):
        vl = 0.0
        for _, _, ws in odd_sub_val:
            pv = "<BOS>"
            for w in ws:
                pu = (sub_wc.get(w, 0) + 0.2) / (sub_tot + 0.2 * (len(sub_wc) + 1))
                rw = sub_bg.get(pv)
                pm = (rw.get(w, 0) / sum(rw.values())) if rw else pu
                vl -= float(np.log2(cand_lam * pm + (1.0 - cand_lam) * pu))
                pv = w
        if vl < best_v_loss:
            best_v_loss, best_lam1 = vl, cand_lam

    # Now fit all Odd-Quire statistics on full Odd Quires
    odd_recs = [(f, ps, set(), ws) for f, ps, ws in odd_lines]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)
    role_map_base, _, _ = _fit_training_roles_and_k9(odd_lines, peel_odd)

    odd_stem_pos = defaultdict(list)
    for _, ps, ws in odd_lines:
        L = len(ws)
        for j, w in enumerate(ws):
            _, st, _ = _split_word_parts(w, peel_odd, bool(ps and j == 0), j == L - 1)
            odd_stem_pos[st].append(j / (L - 1))
    qs_cut = np.quantile([float(np.mean(v)) for v in odd_stem_pos.values() if len(v) >= 5], [0.2, 0.4, 0.6, 0.8])
    full_role = dict(role_map_base)
    for st, ps in odd_stem_pos.items():
        if st not in full_role:
            full_role[st] = int(np.searchsorted(qs_cut, float(np.mean(ps))))

    # Vocabulary & Unigram / Bigram counts on Odd Quires
    word_cnt = Counter()
    bg_cnt = defaultdict(Counter)
    n_odd_toks = 0
    for _, _, ws in odd_lines:
        pv = "<BOS>"
        for w in ws:
            word_cnt[w] += 1
            bg_cnt[pv][w] += 1
            pv = w
            n_odd_toks += 1

    vocab = sorted(word_cnt.keys())
    V = len(vocab)
    w_to_i = {w: i for i, w in enumerate(vocab)}
    odd_alphabet = {ch for w in vocab for ch in w}

    # Good-Turing OOV mass on Odd Quires (shared identically across all models for apples-to-apples IV+OOV normalization!)
    n1_words = sum(1 for c in word_cnt.values() if c == 1)
    p_oov = n1_words / max(n_odd_toks, 1)  # ~0.135
    p_iv_mass = 1.0 - p_oov

    # Global character-bigram OOV distribution (`exact sum_{w not in V} P_oov_0(w) == 1.0`)
    char_lp_global = _build_char_bigram_model({w: float(c) for w, c in word_cnt.items()}, odd_alphabet)
    z_iv_global = sum(2.0 ** char_lp_global(w) for w in vocab)
    shift_global_oov = float(np.log2(max(1.0 - z_iv_global, 1e-9)))

    P_uni_vec = np.array([word_cnt[w] / n_odd_toks for w in vocab], dtype=np.float64)

    # Fit Role, Factored Morphology, Boundary, and Coda->Onset Domino statistics strictly on Odd Quires
    b_flags = ["0_0_0", "1_0_0", "1_1_0", "0_0_1"]
    bf_to_i = {b: i for i, b in enumerate(b_flags)}

    slot_role_cnt = np.ones((5, 4, 5), dtype=np.float64) * 0.5  # [sbin, bf_idx, role]
    trans_role_cnt = np.ones((6, 5), dtype=np.float64) * 1.0    # [prev_role (5=BOS), role]
    word_role_cnt = np.ones((5, V), dtype=np.float64) * 0.02
    pfx_cnt = [defaultdict(lambda: Counter()) for _ in range(5)]
    sfx_cnt = [defaultdict(lambda: Counter()) for _ in range(5)]
    stem_cnt_r = [Counter() for _ in range(5)]
    domino_cnt = defaultdict(Counter)  # prev_coda -> curr_onset2
    onset_marg = Counter()

    for _, ps, ws in odd_lines:
        L = len(ws)
        prev_r = 5
        prev_coda = "<BOS>"
        for j, w in enumerate(ws):
            is_p0 = bool(ps and j == 0)
            is_end = (j == L - 1)
            sbin = min(int(5 * j / L), 4)
            bf = f"{int(j==0)}_{int(is_p0)}_{int(is_end)}"
            bfi = bf_to_i.get(bf, 0)
            pfx, st, sfx = _split_word_parts(w, peel_odd, is_p0, is_end)
            r = full_role[st]

            slot_role_cnt[sbin, bfi, r] += 1.0
            trans_role_cnt[prev_r, r] += 1.0
            word_role_cnt[r, w_to_i[w]] += 1.0
            pfx_cnt[r][bfi][pfx] += 1.0
            sfx_cnt[r][bfi][sfx] += 1.0
            stem_cnt_r[r][st] += 1.0

            ons2 = w[:2] if len(w) >= 2 else w
            if prev_coda != "<BOS>":
                domino_cnt[prev_coda][ons2] += 1
                onset_marg[ons2] += 1
            prev_coda = w[-1]
            prev_r = r

    P_r_slot = slot_role_cnt / slot_role_cnt.sum(axis=2, keepdims=True)  # [5, 4, 5]
    P_r_marg = trans_role_cnt[:5].sum(axis=0) / trans_role_cnt[:5].sum()
    P_r_trans = trans_role_cnt[:5] / trans_role_cnt[:5].sum(axis=1, keepdims=True)
    # Dampened residual transition ratio (avoids double-counting positional ramp already in P_r_slot)
    ms_trans_tilt = (P_r_trans / np.maximum(P_r_marg[None, :], 1e-6)) ** 0.45

    # Precompute EXACT normalized IV emission matrix E_iv[r, bfi, V] (`sum_v E_iv[r, bfi, v] == 1.0`!)
    # Combines lexicalized word-in-role (0.65) + productive factored P(pfx|r,bf)*P(stem|r)*P(sfx|r,bf) (0.35)
    # normalized EXACTLY over V (`zero sub-probability leakage!`)
    E_iv = np.zeros((5, 4, V), dtype=np.float64)
    for bfi, bf in enumerate(b_flags):
        is_p0 = (bf == "1_1_0")
        is_end = (bf == "0_0_1")
        parsed_v = [_split_word_parts(w, peel_odd, is_p0, is_end) for w in vocab]
        for r in range(5):
            p_lex = word_role_cnt[r] / word_role_cnt[r].sum()
            pc = pfx_cnt[r][bfi]; ptot = sum(pc.values()) + 10.0
            sc = sfx_cnt[r][bfi]; stot = sum(sc.values()) + 10.0
            stc = stem_cnt_r[r]; st_tot = sum(stc.values()) + 50.0
            p_fac = np.array(
                [((pc.get(px, 0) + 0.2) / ptot) * ((stc.get(st, 0) + 0.1) / st_tot) * ((sc.get(sx, 0) + 0.2) / stot)
                 for px, st, sx in parsed_v],
                dtype=np.float64,
            )
            p_fac /= p_fac.sum()
            comb = 0.65 * p_lex + 0.35 * p_fac
            E_iv[r, bfi] = comb / comb.sum()
            assert abs(float(E_iv[r, bfi].sum()) - 1.0) < 1e-12

    # Role-specific exact OOV character bigram models (`sum_{w not in V} P_oov_r(w) == 1.0`!)
    char_lp_r = []
    shift_oov_r = []
    for r in range(5):
        w_r_weights = {vocab[i]: float(word_role_cnt[r, i]) for i in range(V)}
        fn_r = _build_char_bigram_model(w_r_weights, odd_alphabet)
        z_r = sum(2.0 ** fn_r(w) for w in vocab)
        char_lp_r.append(fn_r)
        shift_oov_r.append(float(np.log2(max(1.0 - z_r, 1e-9))))

    # Precompute Coda -> Onset2 domino multiplier vector over V for each prev_coda (`used in M3`)
    tot_ons_m = max(sum(onset_marg.values()), 1)
    v_ons2 = [w[:2] if len(w) >= 2 else w for w in vocab]
    domino_vec = {}
    for c_prev, d_row in domino_cnt.items():
        rtot = sum(d_row.values())
        if rtot >= 20:
            mult = np.zeros(V, dtype=np.float64)
            for vi, o2 in enumerate(v_ons2):
                p_cond = (d_row.get(o2, 0) + 1.5) / (rtot + 1.5 * 40)
                p_marg = (onset_marg.get(o2, 0) + 1.5) / (tot_ons_m + 1.5 * 40)
                mult[vi] = (p_cond / p_marg) ** 0.55
            domino_vec[c_prev] = mult

    # External 11th-century Macer Floridus procedural PMI transition tilt (`zero MS 408 transition params!`)
    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    mac_toks = med_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"]
    mac_cats = [c for c in (_classify_celsus_pharma_token(w) for w in mac_toks) if c is not None]
    mac_raw = np.ones((5, 5), dtype=np.float64)
    for a, b in zip(mac_cats[:-1], mac_cats[1:]):
        mac_raw[a, b] += 1.0
    mac_pmi = _transition_pmi_matrix(mac_raw)

    all_perms = list(itertools.permutations(range(5)))
    bij_odd = (2, 0, 1, 3, 4)
    bij_idx = all_perms.index(bij_odd)
    perm_tilts = [np.array([[2.0 ** (0.35 * mac_pmi[p[r1], p[r2]]) for r2 in range(5)] for r1 in range(5)], dtype=np.float64) for p in all_perms]

    # Evaluate across all 8 Blind Even Quires
    models = ("M0_Unigram", "M1_SurfaceBigram", "M2_StaticSlotMorph", "M3_ProceduralRoleDomino", "M3_Macer11c_GraphOnly")
    quire_bpt = {k: [] for k in models}
    tot_bits = Counter()
    tot_even_toks = 0
    perm_macer_bits = np.zeros(120, dtype=np.float64)

    for q in even_qs_active:
        q_b = Counter()
        q_n = 0
        for _, ps, ws in even_by_q[q]:
            L = len(ws)
            prev_w = "<BOS>"
            prev_coda = "<BOS>"
            bel_m3 = None
            bel_perm = np.zeros((120, 5), dtype=np.float64)
            has_bel_perm = False

            for j, w in enumerate(ws):
                q_n += 1
                tot_even_toks += 1
                is_p0 = bool(ps and j == 0)
                is_end = (j == L - 1)
                sbin = min(int(5 * j / L), 4)
                bf = f"{int(j==0)}_{int(is_p0)}_{int(is_end)}"
                bfi = bf_to_i.get(bf, 0)
                wi = w_to_i.get(w, -1)

                # M0 & M1 (exact normalized over V + OOV!)
                if wi >= 0:
                    p_u = p_iv_mass * P_uni_vec[wi]
                else:
                    p_u = p_oov * (2.0 ** (char_lp_global(w) - shift_global_oov))
                b0 = -float(np.log2(max(p_u, 1e-30)))

                rw = bg_cnt.get(prev_w)
                if rw:
                    rtot = sum(rw.values())
                    p_bg_ml = (rw.get(w, 0) / rtot) if wi >= 0 else 0.0
                    # Note: sum_{w in V} p_bg_ml == 1.0, so (1-lam)*P_M0 + lam*P_bg_ML sums to EXACT 1.0 over Sigma*!
                    p_m1 = (1.0 - best_lam1) * p_u + best_lam1 * p_bg_ml
                else:
                    p_m1 = p_u
                b1 = -float(np.log2(max(p_m1, 1e-30)))

                # Per-role emission likelihood for w (exact normalized!)
                if wi >= 0:
                    em_m2 = p_iv_mass * E_iv[:, bfi, wi]  # shape (5,)
                    if prev_coda in domino_vec:
                        d_mult = domino_vec[prev_coda]
                        # Exact re-normalization of domino-tilted IV vector for each role r!
                        Z_dom = E_iv[:, bfi, :] @ d_mult  # shape (5,)
                        em_m3 = p_iv_mass * (E_iv[:, bfi, wi] * d_mult[wi]) / Z_dom
                    else:
                        em_m3 = em_m2
                else:
                    em_m2 = np.array([p_oov * (2.0 ** (char_lp_r[r](w) - shift_oov_r[r])) for r in range(5)], dtype=np.float64)
                    em_m3 = em_m2

                slot_p = P_r_slot[sbin, bfi]  # shape (5,), sums to 1.0

                # M2: Static 5-Slot Role + Morphology (no procedural role transitions, no domino)
                p_m2 = float(np.dot(slot_p, em_m2))
                b2 = -float(np.log2(max(p_m2, 1e-30)))

                # M3: Procedural 5-Role Transition Graph + Morphology + Domino
                if bel_m3 is None:
                    pr_m3 = slot_p
                else:
                    pr_m3 = (bel_m3 @ ms_trans_tilt) * slot_p
                    pr_m3 /= pr_m3.sum()
                p_m3 = float(np.dot(pr_m3, em_m3))
                b3 = -float(np.log2(max(p_m3, 1e-30)))
                post_m3 = pr_m3 * em_m3
                bel_m3 = post_m3 / max(post_m3.sum(), 1e-30)

                # External Macer 11c PMI Transition Prior across all 120 permutations (vectorized!)
                if not has_bel_perm:
                    pr_all = np.broadcast_to(slot_p, (120, 5)).copy()
                    has_bel_perm = True
                else:
                    # [120, 5] = einsum('pi,pij->pj', bel_perm, perm_tilts) * slot_p
                    pr_all = np.einsum("pi,pij->pj", bel_perm, perm_tilts) * slot_p[None, :]
                    pr_all /= pr_all.sum(axis=1, keepdims=True)
                p_all = pr_all @ em_m2  # isolate pure Macer graph effect over Static M2!
                bp_all = -np.log2(np.maximum(p_all, 1e-30))
                perm_macer_bits += bp_all
                b_mac = float(bp_all[bij_idx])
                post_all = pr_all * em_m2[None, :]
                bel_perm = post_all / np.maximum(post_all.sum(axis=1, keepdims=True), 1e-30)

                q_b["M0_Unigram"] += b0
                q_b["M1_SurfaceBigram"] += b1
                q_b["M2_StaticSlotMorph"] += b2
                q_b["M3_ProceduralRoleDomino"] += b3
                q_b["M3_Macer11c_GraphOnly"] += b_mac

                prev_w = w
                prev_coda = w[-1]

        for k in models:
            quire_bpt[k].append(q_b[k] / q_n)
            tot_bits[k] += q_b[k]

    bpt = {k: tot_bits[k] / tot_even_toks for k in models}

    # MDL parameter accounting (BIC penalty 0.5 * k_extra * log2(N_train) / N_test over M0 lexical inventory)
    n_extra_m1 = sum(len(v) for v in bg_cnt.values())  # 12,828 surface word-pair parameters
    n_extra_m3 = 25 + 100 + sum(sum(len(c) for c in pfx_cnt[r].values()) + sum(len(c) for c in sfx_cnt[r].values()) for r in range(5)) + sum(len(v) for v in domino_cnt.values())
    bic_m1 = 0.5 * n_extra_m1 * float(np.log2(n_odd_toks)) / tot_even_toks
    bic_m3 = 0.5 * n_extra_m3 * float(np.log2(n_odd_toks)) / tot_even_toks

    _, p_m3_vs_m0 = wilcoxon(np.array(quire_bpt["M0_Unigram"]) - np.array(quire_bpt["M3_ProceduralRoleDomino"]), alternative="greater")
    _, p_m3_vs_m1 = wilcoxon(np.array(quire_bpt["M1_SurfaceBigram"]) - np.array(quire_bpt["M3_ProceduralRoleDomino"]), alternative="greater")
    _, p_m3_vs_m2 = wilcoxon(np.array(quire_bpt["M2_StaticSlotMorph"]) - np.array(quire_bpt["M3_ProceduralRoleDomino"]), alternative="greater")
    _, p_mac_vs_m2 = wilcoxon(np.array(quire_bpt["M2_StaticSlotMorph"]) - np.array(quire_bpt["M3_Macer11c_GraphOnly"]), alternative="greater")

    perm_macer_bpt = perm_macer_bits / tot_even_toks
    macer_rank_120 = int(sum(1 for x in perm_macer_bpt if x <= perm_macer_bpt[bij_idx] + 1e-12))
    macer_perm_p = macer_rank_120 / 120.0

    print(f"\n[90A] Exact Normalized Blind Cross-Entropy on {tot_even_toks} Held-Out Even-Quire Tokens ({len(even_qs_active)} Quires):")
    print(f"  M0 Unigram + Exact Char OOV                : {bpt['M0_Unigram']:.4f} bits/tok")
    print(f"  M1 Surface Word-Bigram LM (lam={best_lam1:.2f})        : {bpt['M1_SurfaceBigram']:.4f} bits/tok (BIC-MDL: {bpt['M1_SurfaceBigram']+bic_m1:.4f} b/tok, +{n_extra_m1} bg params)")
    print(f"  M2 Static 5-Slot Role+Morphology (NoGraph) : {bpt['M2_StaticSlotMorph']:.4f} bits/tok")
    print(f"  M3 Procedural 5-Role Graph+Morph+Domino    : {bpt['M3_ProceduralRoleDomino']:.4f} bits/tok (BIC-MDL: {bpt['M3_ProceduralRoleDomino']+bic_m3:.4f} b/tok, +{n_extra_m3} struct params)")
    print(f"     -> M3 beats M1 on {sum(a>b for a,b in zip(quire_bpt['M1_SurfaceBigram'], quire_bpt['M3_ProceduralRoleDomino']))}/{len(even_qs_active)} Even Quires (Wilcoxon p={p_m3_vs_m1:.4f}; raw savings = {tot_bits['M1_SurfaceBigram']-tot_bits['M3_ProceduralRoleDomino']:+.1f} bits)")
    print(f"     -> M3 beats M2 Static Slot on {sum(a>b for a,b in zip(quire_bpt['M2_StaticSlotMorph'], quire_bpt['M3_ProceduralRoleDomino']))}/{len(even_qs_active)} Even Quires (Wilcoxon p={p_m3_vs_m2:.4f}; savings = {tot_bits['M2_StaticSlotMorph']-tot_bits['M3_ProceduralRoleDomino']:+.1f} bits)")
    print(f"  M3_Macer11c (Zero-Param Herbal PMI Graph)  : {bpt['M3_Macer11c_GraphOnly']:.4f} bits/tok (vs M2: {tot_bits['M2_StaticSlotMorph']-tot_bits['M3_Macer11c_GraphOnly']:+.1f} bits; Rank {macer_rank_120}/120 vs scrambled bijections, p={macer_perm_p:.4f})")

    out = {
        "n_odd_train_tokens": n_odd_toks,
        "n_even_test_tokens": tot_even_toks,
        "n_even_quires_evaluated": len(even_qs_active),
        "odd_validated_bigram_lambda": best_lam1,
        "blind_even_quire_bits_per_token": {k: round(v, 5) for k, v in bpt.items()},
        "bic_mdl_bits_per_token": {
            "M1_SurfaceBigram": round(bpt["M1_SurfaceBigram"] + bic_m1, 5),
            "M3_ProceduralRoleDomino": round(bpt["M3_ProceduralRoleDomino"] + bic_m3, 5),
            "extra_params_M1": int(n_extra_m1),
            "extra_params_M3": int(n_extra_m3),
        },
        "even_quire_comparisons": {
            "M3_vs_M0_total_bit_savings": round(float(tot_bits["M0_Unigram"] - tot_bits["M3_ProceduralRoleDomino"]), 2),
            "M3_vs_M0_wilcoxon_p": float(p_m3_vs_m0),
            "M3_vs_M1_total_bit_savings": round(float(tot_bits["M1_SurfaceBigram"] - tot_bits["M3_ProceduralRoleDomino"]), 2),
            "M3_vs_M1_quires_won": int(sum(a > b for a, b in zip(quire_bpt["M1_SurfaceBigram"], quire_bpt["M3_ProceduralRoleDomino"]))),
            "M3_vs_M1_wilcoxon_p": float(p_m3_vs_m1),
            "M3_vs_M2_total_bit_savings": round(float(tot_bits["M2_StaticSlotMorph"] - tot_bits["M3_ProceduralRoleDomino"]), 2),
            "M3_vs_M2_quires_won": int(sum(a > b for a, b in zip(quire_bpt["M2_StaticSlotMorph"], quire_bpt["M3_ProceduralRoleDomino"]))),
            "M3_vs_M2_wilcoxon_p": float(p_m3_vs_m2),
            "Macer11c_vs_M2_bit_savings": round(float(tot_bits["M2_StaticSlotMorph"] - tot_bits["M3_Macer11c_GraphOnly"]), 2),
            "Macer11c_vs_M2_wilcoxon_p": float(p_mac_vs_m2),
            "Macer11c_frozen_bijection_rank_120": macer_rank_120,
            "Macer11c_frozen_bijection_perm_p": round(macer_perm_p, 4),
            "Macer11c_mean_scrambled_bpt": round(float(np.mean(perm_macer_bpt)), 5),
        },
        "per_even_quire_bpt": {
            q: {k: round(quire_bpt[k][i], 4) for k in models}
            for i, q in enumerate(even_qs_active)
        },
    }
    out_path = ROOT / "results/exp90_semantic_generative_comparison.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp90()
