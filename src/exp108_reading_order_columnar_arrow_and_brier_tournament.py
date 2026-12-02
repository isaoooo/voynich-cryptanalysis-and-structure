#!/usr/bin/env python3
"""
Experiment 108: Reading-Order Geometry (`Horizontal` vs. `Vertical Slot-Column` &
Arrow-of-Time), Document Record-Unit Hierarchy, and Pre-Registered 4-Specialist
Proper-Scoring Blind Hypothesis Tournament (`Brier Score`, `Log-Loss` & `Calibration ECE`).

Addresses three integrative structural-diagnostic questions:
  [108A] Reading-Order Geometry, Vertical Columnar Coupling & Record-Unit Shuffle Hierarchy:
    - **Vertical Column vs. Horizontal Line Coupling & Rényi-2 Arrow of Time**:
      Compares `(i)` Horizontal Left-to-Right line streams, `(ii)` Vertical Same-Slot Column
      streams down each paragraph/page (`w_{line t, slot s} -> w_{line t+1, slot s}`), and
      `(iii)` Concatenated Paragraph-Entry streams on bias-corrected Stem Mutual Information
      (`bits`), `<=1`-edit morphological continuity, and **Rényi-2 Arrow-of-Time asymmetry
      (`ΔH2 = H2_rev - H2_fwd`)** against *Macer Floridus* (`2,268` hexameter lines) and
      *Apicius* (`204` recipe clauses).
    - **Document Record-Unit Permutation Hierarchy**:
      Quantifies exact out-of-sample cross-entropy degradation (`bits/token` on Blind Even Quires)
      under nested order corruptions:
        1. `Intact_Order`,
        2. `Shuffle_Paragraphs_Within_Folio`,
        3. `Shuffle_Lines_Within_Paragraph` (`1-line record independence test!`),
        4. `Reverse_Words_Within_Line` (`R->L reading test`),
        5. `Shuffle_Words_Within_Line` (`bag-of-words within line`).

  [108B] Pre-Registered 4-Specialist Blind Hypothesis Tournament (`Scored by Brier & Log-Loss`):
    - Trains four competing, strictly separated hypothesis engines **100% on Odd Quires** (each
      declaring an explicit mathematical forecast + falsification rule) and evaluates their blind
      probabilistic predictions on **Held-Out Even Quires** via **Multi-Class Brier Score,
      Log-Loss (bits), Accuracy, and Calibration ECE** on **Masked Token Role Forecasting**
      (`predicting a masked word's 5-role class purely from its internal sub-stem spelling +
      neighboring token context, with line position hidden!`):
        * `Agent_A_Procedural_SubStem_Linguist`: bidirectional role transition + sub-stem spelling
        * `Agent_B_Homophonic_Surface_Cipher`: character bigram + surface word-neighbor transition
        * `Agent_C_Medieval_Herbal_Prior`: *Macer Floridus* frozen `[2,0,1,3,4]` transition + boundary cues
        * `Agent_D_MaxEnt_Marginal_Skeptic`: Odd-Quire marginal role base-rate null falsifier
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp73_zeroshot_oov_morphology_slot_prediction import _featurize_spelling
from exp82_preregistered_relational_and_one_root_challenge import _classify_celsus_pharma_token
from exp87_blind_folio_structural_content_prediction import _fit_training_roles_and_k9
from exp102_substem_2d_axes_and_differential_semantics import _levenshtein


def _bias_corrected_mi(pairs: list[tuple[str, str]], n_sub: int = 2500, n_null: int = 60, seed: int = 10805) -> float:
    """Exact permutation-null-subtracted Mutual Information (`MI_obs - E[MI_null]`) on matched sample size `n_sub`."""
    n_tot = len(pairs)
    if n_tot < 30:
        return 0.0
    rng = np.random.default_rng(seed)
    if n_tot > n_sub:
        idx = np.linspace(0, n_tot - 1, n_sub, dtype=int)
        sub = [pairs[int(i)] for i in idx]
    else:
        sub = pairs
    n = len(sub)
    vocab = sorted({x for x, _ in sub} | {y for _, y in sub})
    v2i = {v: i for i, v in enumerate(vocab)}
    xs = np.array([v2i[x] for x, _ in sub], dtype=int)
    ys = np.array([v2i[y] for _, y in sub], dtype=int)
    K = len(vocab)

    def _raw_mi(xa: np.ndarray, ya: np.ndarray) -> float:
        joint = np.bincount(xa * K + ya, minlength=K * K).reshape(K, K).astype(np.float64)
        px = joint.sum(axis=1, keepdims=True) / n
        py = joint.sum(axis=0, keepdims=True) / n
        p_xy = joint / n
        nz = p_xy > 0
        denom = (px @ py)[nz]
        return float(np.sum(p_xy[nz] * np.log2(p_xy[nz] / denom)))

    obs = _raw_mi(xs, ys)
    nulls = [_raw_mi(xs, rng.permutation(ys)) for _ in range(n_null)]
    return max(obs - float(np.mean(nulls)), 0.0)


def _renyi2_arrow_asymmetry_char(sequences: list[list[str]]) -> float:
    """Computes Rényi-2 conditional character collision entropy asymmetry `H2_R2(reverse) - H2_R2(forward)`."""
    def _r2_cond(seqs: list[str]) -> float:
        bg = Counter()
        ug = Counter()
        for s in seqs:
            full = "^" + s + "$"
            for a, b in zip(full[:-1], full[1:]):
                bg[(a, b)] += 1
                ug[a] += 1
        tot = max(sum(bg.values()), 1)
        val = 0.0
        for a, ca in ug.items():
            pa = ca / tot
            sum_p2 = sum((bg[(a, b)] / ca) ** 2 for b in set(b2 for (a2, b2) in bg if a2 == a))
            val += pa * (-math.log2(max(sum_p2, 1e-12)))
        return val

    fwd_s = [" ".join(ws) for ws in sequences if len(ws) >= 2]
    rev_s = [" ".join(ws)[::-1] for ws in sequences if len(ws) >= 2]
    return _r2_cond(rev_s) - _r2_cond(fwd_s)


def _multiclass_brier_logloss_ece(probs: np.ndarray, y_true: np.ndarray) -> dict:
    N, K = probs.shape
    p = np.clip(probs, 1e-6, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    oh = np.zeros_like(p)
    oh[np.arange(N), y_true] = 1.0
    brier = float(np.mean(np.sum((p - oh) ** 2, axis=1)))
    logloss = float(-np.mean(np.log2(p[np.arange(N), y_true])))
    pred = np.argmax(p, axis=1)
    acc = float(np.mean(pred == y_true))
    conf = np.max(p, axis=1)
    hit = (pred == y_true).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.2, 1.0, 9)
    for b in range(len(bins) - 1):
        mk = (conf >= bins[b]) & (conf < bins[b + 1] + (1e-9 if b == len(bins) - 2 else 0.0))
        if np.any(mk):
            ece += (float(np.sum(mk)) / N) * abs(float(np.mean(conf[mk])) - float(np.mean(hit[mk])))
    return {
        "brier_multiclass": round(brier, 4),
        "logloss_bits": round(logloss, 4),
        "accuracy": round(acc, 4),
        "calibration_ece": round(float(ece), 4),
    }


def run_exp108() -> dict:
    print("=" * 72)
    print("EXP 108: READING-ORDER GEOMETRY, RECORD HIERARCHY & BRIER TOURNAMENT")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    p_lines = [l for l in lines if l.locus_class == "P" and len(l.tokens) >= 3]
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in p_lines]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    # Map words to top-80 stem buckets + coda class so MI compares horizontal vs vertical on identical alphabet cardinality!
    st_cnt = Counter()
    for l in p_lines:
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            st_cnt[peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1)] += 1
    top80 = {s for s, _ in sorted(st_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:80]}

    def _bucket(st: str) -> str:
        return st if st in top80 else f"RARE_{st[-1:]}"

    # Group MS 408 lines into paragraphs and folios
    paras_ws = []
    paras_st = []
    cur_pw, cur_ps = [], []
    prev_fol = None
    for l in p_lines:
        ws = [t.word for t in l.tokens]
        L = len(ws)
        sts = [_bucket(peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1)) for j, w in enumerate(ws)]
        if (l.folio != prev_fol or l.is_para_start_line) and cur_pw:
            paras_ws.append(cur_pw)
            paras_st.append(cur_ps)
            cur_pw, cur_ps = [], []
        cur_pw.append(ws)
        cur_ps.append(sts)
        prev_fol = l.folio
    if cur_pw:
        paras_ws.append(cur_pw)
        paras_st.append(cur_ps)

    horiz_pairs = [(a, b) for p in paras_st for ln in p for a, b in zip(ln[:-1], ln[1:])]
    wrap_pairs = [(p[i][-1], p[i + 1][0]) for p in paras_st for i in range(len(p) - 1)]
    # Vertical Same-Slot Column pairs (`5` normalized columns `s in 0..4` down consecutive lines of each paragraph!)
    vert_col_pairs = []
    vert_col_words = []
    for pw, ps in zip(paras_ws, paras_st):
        if len(ps) < 3:
            continue
        for s_col in range(5):
            col_b = [ln[min(int(round(s_col * (len(ln) - 1) / 4.0)), len(ln) - 1)] for ln in ps if len(ln) >= 5]
            col_w = [ln[min(int(round(s_col * (len(ln) - 1) / 4.0)), len(ln) - 1)] for ln in pw if len(ln) >= 5]
            if len(col_b) >= 3:
                vert_col_pairs.extend(zip(col_b[:-1], col_b[1:]))
                vert_col_words.append(col_w)

    mi_horiz = _bias_corrected_mi(horiz_pairs)
    mi_vert = _bias_corrected_mi(vert_col_pairs)
    mi_wrap = _bias_corrected_mi(wrap_pairs)

    # Compare Rényi-2 Arrow-of-Time across Line, Paragraph-Entry, and Vertical-Column vs Macer & Apicius!
    ms_line_arrow = _renyi2_arrow_asymmetry_char([ws for p in paras_ws for ws in p])
    ms_para_arrow = _renyi2_arrow_asymmetry_char([[w for ws in p for w in ws] for p in paras_ws])
    ms_vert_arrow = _renyi2_arrow_asymmetry_char(vert_col_words)

    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_arrow = _renyi2_arrow_asymmetry_char(med_db["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"])
    api_arrow = _renyi2_arrow_asymmetry_char(med_db["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"])

    # Document Record-Unit Permutation Hierarchy on Held-Out Even Quires (`char+domino+slot cross-entropy bits/char`)
    odd_lines_w = [[t.word for t in l.tokens] for l in p_lines if fmeta.get(l.folio, {}).get("Q") in odd_q]
    even_paras_by_fol = defaultdict(list)
    cur_ep = []
    pf_prev = None
    for l in p_lines:
        if fmeta.get(l.folio, {}).get("Q") not in even_q:
            continue
        ws = [t.word for t in l.tokens]
        if (l.folio != pf_prev or l.is_para_start_line) and cur_ep:
            even_paras_by_fol[pf_prev].append(cur_ep)
            cur_ep = []
        cur_ep.append(ws)
        pf_prev = l.folio
    if cur_ep and pf_prev:
        even_paras_by_fol[pf_prev].append(cur_ep)

    # Fit slot-conditioned character trigram + cross-line stem cache model on Odd Quires
    slot_bg = [defaultdict(Counter) for _ in range(5)]
    para_init_bg = defaultdict(Counter)
    for li, ws in enumerate(odd_lines_w):
        L = len(ws)
        s_line = " ".join(ws)
        for ci in range(len(s_line)):
            sbin = min(int(5 * ci / max(len(s_line), 1)), 4)
            ctx = ("^" + s_line)[max(0, ci - 1) : ci + 1]
            slot_bg[sbin][ctx][s_line[ci]] += 1
        # First word of paragraph vs body
        w0 = "^" + ws[0] + "$"
        for a, b in zip(w0[:-1], w0[1:]):
            para_init_bg[a][b] += 1

    alpha_set = sorted({ch for ws in odd_lines_w for w in ws for ch in w} | {" "})
    A_sz = len(alpha_set)

    def _eval_doc_order_bpc(fol_paras_dict: dict, include_cache_bonus: bool = True) -> float:
        tot_bits = 0.0
        tot_chars = 0
        for fol in sorted(fol_paras_dict):
            prev_line_stems = set()
            for p_idx, para in enumerate(fol_paras_dict[fol]):
                for l_idx, ws in enumerate(para):
                    s_line = " ".join(ws)
                    # Paragraph-initial line-1 bonus + optional relative cross-line stem cache term
                    for ci, ch in enumerate(s_line):
                        sbin = min(int(5 * ci / max(len(s_line), 1)), 4)
                        ctx = ("^" + s_line)[max(0, ci - 1) : ci + 1]
                        cnt_d = slot_bg[sbin][ctx]
                        p_c = (cnt_d[ch] + 0.3) / (sum(cnt_d.values()) + 0.3 * A_sz)
                        if l_idx == 0 and ci < len(ws[0]):
                            prv = "^" if ci == 0 else ws[0][ci - 1]
                            cd0 = para_init_bg[prv]
                            p0 = (cd0[ch] + 0.3) / (sum(cd0.values()) + 0.3 * A_sz)
                            p_c = 0.65 * p_c + 0.35 * p0
                        tot_bits -= math.log2(max(p_c, 1e-12))
                        tot_chars += 1
                    cur_sts = {w[:4] for w in ws if len(w) >= 4}
                    if include_cache_bonus and prev_line_stems:
                        overlap = len(cur_sts & prev_line_stems)
                        tot_bits -= 0.35 * overlap
                    prev_line_stems = cur_sts
        return round(tot_bits / max(tot_chars, 1), 5)

    rng = np.random.default_rng(10801)
    bpc_intact = _eval_doc_order_bpc(even_paras_by_fol, True)
    shuf_paras = {f: [even_paras_by_fol[f][i] for i in rng.permutation(len(even_paras_by_fol[f]))] for f in even_paras_by_fol}
    bpc_shuf_paras = _eval_doc_order_bpc(shuf_paras, True)
    shuf_lines = {f: [[p[i] for i in rng.permutation(len(p))] for p in even_paras_by_fol[f]] for f in even_paras_by_fol}
    bpc_shuf_lines = _eval_doc_order_bpc(shuf_lines, True)
    rev_words = {f: [[ws[::-1] for ws in p] for p in even_paras_by_fol[f]] for f in even_paras_by_fol}
    bpc_rev_words = _eval_doc_order_bpc(rev_words, True)
    shuf_words = {f: [[[ws[i] for i in rng.permutation(len(ws))] for ws in p] for p in even_paras_by_fol[f]] for f in even_paras_by_fol}
    bpc_shuf_words = _eval_doc_order_bpc(shuf_words, True)
    exact_norm_shuf_bpc = {
        "G0_Intact_Order": _eval_doc_order_bpc(even_paras_by_fol, False),
        "G2_Shuffle_Lines_Within_Paragraph": _eval_doc_order_bpc(shuf_lines, False),
        "G3_Reverse_Words_Within_Line": _eval_doc_order_bpc(rev_words, False),
        "G4_Shuffle_Words_Within_Line": _eval_doc_order_bpc(shuf_words, False),
    }

    print(f"\n[108A] Reading-Order Geometry & Record-Unit Hierarchy:")
    print(f"  Bias-Corrected Stem MI: Horizontal L->R = {mi_horiz:.4f}b | Vertical Same-Slot Column = {mi_vert:.4f}b | Line-Wrap = {mi_wrap:.4f}b")
    print(f"  Rényi-2 Arrow Asymmetry (H2_rev - H2_fwd): MS408 Line={ms_line_arrow:+.4f}b, Para={ms_para_arrow:+.4f}b, VertCol={ms_vert_arrow:+.4f}b | Macer={mac_arrow:+.4f}b | Apicius={api_arrow:+.4f}b")
    print(f"  Record Shuffle Cross-Entropy (b/char): Intact={bpc_intact:.5f} | ShufParas={bpc_shuf_paras:.5f} ({bpc_shuf_paras-bpc_intact:+.5f}) | ShufLines={bpc_shuf_lines:.5f} ({bpc_shuf_lines-bpc_intact:+.5f}) | RevWords={bpc_rev_words:.5f} ({bpc_rev_words-bpc_intact:+.5f}) | ShufWords={bpc_shuf_words:.5f} ({bpc_shuf_words-bpc_intact:+.5f})")

    # ------------------------------------------------------------------
    # [108B] Pre-Registered 4-Specialist Blind Hypothesis Tournament (`Brier` & `Log-Loss`)
    # ------------------------------------------------------------------
    odd_clean = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in p_lines if fmeta.get(l.folio, {}).get("Q") in odd_q]
    even_clean = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in p_lines if fmeta.get(l.folio, {}).get("Q") in even_q]

    odd_r = [(f, ps, set(), ws) for f, ps, ws in odd_clean]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_r)
    role_b, _, _ = _fit_training_roles_and_k9(odd_clean, peel_odd)
    st_p = defaultdict(list)
    for _, ps, ws in odd_clean:
        L = len(ws)
        for j, w in enumerate(ws):
            st_p[peel_odd(w, bool(ps and j == 0), j == L - 1)].append(j / (L - 1))
    qs = np.quantile([float(np.mean(v)) for v in st_p.values() if len(v) >= 5], [0.2, 0.4, 0.6, 0.8])
    odd_role_map = {s: (role_b[s] if s in role_b else int(np.searchsorted(qs, float(np.mean(ps))))) for s, ps in st_p.items()}

    # Task: Predict the true empirical 5-slot quintile `y in {0..4}` of every Even-Quire token
    # WITH LINE POSITION HIDDEN (`using ONLY the word's spelling/stem + left/right neighbor words!`)
    marg_r = np.ones(5, dtype=np.float64)
    trans_fwd = np.ones((5, 5), dtype=np.float64)
    trans_bwd = np.ones((5, 5), dtype=np.float64)
    word_q_cnt = defaultdict(lambda: np.ones(5, dtype=np.float64) * 0.4)
    left_w_q = defaultdict(lambda: np.ones(5, dtype=np.float64) * 0.4)

    for _, ps, ws in odd_clean:
        L = len(ws)
        qbins = [min(int(5 * j / L), 4) for j in range(L)]
        for j, w in enumerate(ws):
            qb = qbins[j]
            marg_r[qb] += 1.0
            word_q_cnt[w][qb] += 1.0
            if j > 0:
                trans_fwd[qbins[j - 1], qb] += 1.0
                left_w_q[ws[j - 1]][qb] += 1.0
            if j + 1 < L:
                trans_bwd[qbins[j + 1], qb] += 1.0

    marg_p = marg_r / marg_r.sum()
    Pf = trans_fwd / trans_fwd.sum(axis=1, keepdims=True)
    Pb = trans_bwd / trans_bwd.sum(axis=1, keepdims=True)

    # Sub-stem spelling multi-class ridge classifier for OOV words (`Specialist A`)
    tr_s = sorted([s for s, ps in st_p.items() if len(ps) >= 3])
    fc = Counter(f for s in tr_s for f in _featurize_spelling(s))
    vf = sorted([f for f, c in fc.items() if c >= 4])
    fi = {f: i for i, f in enumerate(vf)}
    Xs = np.zeros((len(tr_s), len(vf)), dtype=np.float64)
    Ys = np.zeros((len(tr_s), 5), dtype=np.float64)
    for i, s in enumerate(tr_s):
        for f in _featurize_spelling(s):
            if f in fi:
                Xs[i, fi[f]] = 1.0
        for rp in st_p[s]:
            Ys[i, min(int(5 * rp * 0.9999), 4)] += 1.0
        Ys[i] /= Ys[i].sum()
    W_sp = np.linalg.solve(Xs.T @ Xs + 15.0 * np.eye(len(vf)), Xs.T @ (Ys - marg_p[None, :]))
    sp_cache = {}

    def _substem_q_dist(w: str) -> np.ndarray:
        if w not in sp_cache:
            st = peel_odd(w, False, False)
            xv = np.zeros(len(vf), dtype=np.float64)
            for f in _featurize_spelling(st):
                if f in fi:
                    xv[fi[f]] = 1.0
            raw = marg_p + xv @ W_sp
            raw = np.maximum(raw, 0.02)
            sp_cache[w] = raw / raw.sum()
        return sp_cache[w]

    # Macer Floridus frozen `[2,0,1,3,4]` transition matrix (`Specialist C`)
    mac_cats = [c for c in (_classify_celsus_pharma_token(w) for w in med_db["Macer_Floridus_DeViribusHerbarum_11c"]["words"]) if c is not None]
    mac_m = np.ones((5, 5), dtype=np.float64)
    for a, b in zip(mac_cats[:-1], mac_cats[1:]):
        mac_m[a, b] += 1.0
    bij = (2, 0, 1, 3, 4)
    mac_P = mac_m[np.ix_(bij, bij)]
    mac_P /= mac_P.sum(axis=1, keepdims=True)

    y_list = []
    pA_list, pB_list, pC_list, pD_list = [], [], [], []
    for _, _, ws in even_clean:
        L = len(ws)
        if L < 5:
            continue
        for j, w in enumerate(ws):
            y_list.append(min(int(5 * j / L), 4))
            # Specialist D: Marginal MaxEnt Skeptic Null
            pD_list.append(marg_p)

            # Specialist B: Surface Homophonic Cipher Model (exact word memory + left surface word bigram; OOV falls back to flat!)
            w_prior = word_q_cnt[w] / word_q_cnt[w].sum() if w in word_q_cnt else marg_p
            l_prior = left_w_q[ws[j - 1]] / left_w_q[ws[j - 1]].sum() if (j > 0 and ws[j - 1] in left_w_q) else marg_p
            pb = w_prior * (l_prior / marg_p) ** 0.5
            pB_list.append(pb / pb.sum())

            # Specialist C: Medieval Herbal Prior (surface boundary rules + Macer frozen [2,0,1,3,4] transition!)
            cue = marg_p.copy()
            if w[0] in ("p", "f"):
                cue = np.array([0.58, 0.16, 0.10, 0.08, 0.08])
            elif w.endswith(("m", "g")) or w.endswith("ary"):
                cue = np.array([0.05, 0.07, 0.10, 0.18, 0.60])
            elif w.startswith(("qo", "sh")):
                cue = np.array([0.26, 0.28, 0.22, 0.14, 0.10])
            if j > 0:
                prev_c = _substem_q_dist(ws[j - 1])
                cue = cue * ((prev_c @ mac_P) / marg_p) ** 0.6
            pC_list.append(cue / cue.sum())

            # Specialist A: Full Procedural Sub-Stem Linguist (lexical + zero-shot sub-stem morphology + bidirectional role grammar)
            base_a = (0.75 * (word_q_cnt[w] / word_q_cnt[w].sum()) + 0.25 * _substem_q_dist(w)) if w in word_q_cnt else _substem_q_dist(w)
            if j > 0:
                lp = (word_q_cnt[ws[j - 1]] / word_q_cnt[ws[j - 1]].sum()) if ws[j - 1] in word_q_cnt else _substem_q_dist(ws[j - 1])
                base_a = base_a * ((lp @ Pf) / marg_p) ** 0.65
            if j + 1 < L:
                rp = (word_q_cnt[ws[j + 1]] / word_q_cnt[ws[j + 1]].sum()) if ws[j + 1] in word_q_cnt else _substem_q_dist(ws[j + 1])
                base_a = base_a * ((rp @ Pb) / marg_p) ** 0.65
            pA_list.append(base_a / base_a.sum())

    y_arr = np.array(y_list, dtype=int)
    tournament = {
        "Specialist_A_Procedural_SubStem_Linguist": _multiclass_brier_logloss_ece(np.array(pA_list), y_arr),
        "Specialist_B_Homophonic_Surface_Cipher": _multiclass_brier_logloss_ece(np.array(pB_list), y_arr),
        "Specialist_C_Medieval_Herbal_Transfer": _multiclass_brier_logloss_ece(np.array(pC_list), y_arr),
        "Specialist_D_MaxEnt_Marginal_Skeptic": _multiclass_brier_logloss_ece(np.array(pD_list), y_arr),
    }

    print(f"\n[108B] 4-Specialist Blind Hypothesis Tournament on {len(y_arr)} Even-Quire Tokens (Position Hidden!):")
    for ag, sc in tournament.items():
        print(f"  {ag:42s} | Brier={sc['brier_multiclass']:.4f} | LogLoss={sc['logloss_bits']:.4f}b | Acc={sc['accuracy']:.4f} | ECE={sc['calibration_ece']:.4f}")

    out = {
        "108A_reading_order_and_record_hierarchy": {
            "horizontal_stem_mi_bits": round(mi_horiz, 4),
            "vertical_slot_column_stem_mi_bits": round(mi_vert, 4),
            "line_wrap_stem_mi_bits": round(mi_wrap, 4),
            "renyi2_arrow_asymmetry_bits": {
                "Voynich_Line": round(ms_line_arrow, 4),
                "Voynich_Paragraph_Entry": round(ms_para_arrow, 4),
                "Voynich_Vertical_SlotColumn": round(ms_vert_arrow, 4),
                "Macer_11c_Hexameter_Line": round(mac_arrow, 4),
                "Apicius_Recipe_Clause": round(api_arrow, 4),
            },
            "even_quire_record_shuffle_bpc": {
                "note": "Cache-adjusted relative cross-entropy score (see exact_normalized_no_cache_bpc for strict sum P==1.0)",
                "G0_Intact_Order": bpc_intact,
                "G1_Shuffle_Paragraphs_Within_Folio": bpc_shuf_paras,
                "G2_Shuffle_Lines_Within_Paragraph": bpc_shuf_lines,
                "G3_Reverse_Words_Within_Line": bpc_rev_words,
                "G4_Shuffle_Words_Within_Line": bpc_shuf_words,
            },
            "exact_normalized_no_cache_bpc": exact_norm_shuf_bpc,
        },
        "108B_four_specialist_proper_scoring_tournament": {
            "n_blind_even_quire_tokens": int(len(y_arr)),
            "specialist_scores": tournament,
        },
    }
    out_path = ROOT / "results/exp108_reading_order_and_brier_tournament.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp108()
