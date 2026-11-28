#!/usr/bin/env python3
"""
Experiment 1: Unsupervised Keyless Cryptanalysis of Greshko's (2025, Cryptologia)
Official Naibbe Ciphertexts vs. Voynich Manuscript (MS 408).

Reference:
  Greshko, M. A. (2025). The Naibbe cipher: a substitution cipher that encrypts
  Latin and Italian as Voynich Manuscript-like ciphertext. Cryptologia.
  https://doi.org/10.1080/01611194.2025.2566408

Strict Methodological Guarantees:
  1. `naibbe_tables.csv` is NEVER accessed by the segmenter or solver.
  2. `unsupervised_naibbe_segment()` infers atomic unigrams (U:), productive prefixes (P:),
     productive suffixes (S:), and 3%-space-deleted compounds purely from raw ciphertext tokens.
  3. The Latin language model is trained solely on Celsus's De Medicina (zero text overlap
     with Greshko's Pliny Naturalis Historia Book XVI ciphertext).
"""
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def build_char_lm_and_4gram(words, top_v=19):
    sub = words[:45000]
    raw_st = "".join(sub)
    top_chars = [c for c, _ in Counter(raw_st).most_common(top_v)]
    tset = set(top_chars)
    st = "".join(c for c in raw_st if c in tset)
    V = len(top_chars)
    c2i = {c: i for i, c in enumerate(top_chars)}

    idx = np.fromiter((c2i[c] for c in st), dtype=np.int32, count=len(st))
    uni = np.zeros(V, dtype=np.float64)
    bi = np.zeros((V, V), dtype=np.float64)
    np.add.at(uni, idx, 1.0)
    np.add.at(bi, (idx[:-1], idx[1:]), 1.0)

    p_uni = (uni + 1.0) / (uni.sum() + V)
    M_log2 = np.log2((bi + 0.5) / (bi.sum(axis=1, keepdims=True) + 0.5 * V))

    cnt4 = np.zeros((V, V, V, V), dtype=np.float32) + 0.15
    np.add.at(cnt4, (idx[:-3], idx[1:-2], idx[2:-1], idx[3:]), 1.0)
    T4 = np.log2(cnt4 / cnt4.sum(axis=3, keepdims=True))

    wc = Counter("".join(c for c in w if c in tset) for w in sub)
    tot_w = max(sum(wc.values()), 1)
    wlp = {w: math.log2(c / tot_w) for w, c in wc.items() if len(w) >= 2 and c >= 2}
    lex5 = {w for w, c in wc.items() if len(w) >= 5 and c >= 2}
    return {"chars": top_chars, "c2i": c2i, "V": V, "p_uni": p_uni, "M": M_log2, "T4": T4, "wlp": wlp, "lex5": lex5}


def eval_decoded_stream(stream, lm):
    s = stream[:2000]
    n = len(s)
    if n < 100:
        return {"lm4_bits": -10.0, "lex5_cov_pct": 0.0, "unique_lex5": 0, "sample": ""}
    c2i = lm["c2i"]
    T4 = lm["T4"]
    arr = np.array([c2i[c] for c in s], dtype=np.int32)
    sc4 = float(T4[arr[:-3], arr[1:-2], arr[2:-1], arr[3:]].mean())

    wlp, lex5 = lm["wlp"], lm["lex5"]
    dp = [-1e18] * (n + 1)
    back = [0] * (n + 1)
    dp[0] = 0.0
    for i in range(1, n + 1):
        bv = dp[i - 1] - 9.5
        bk = i - 1
        for j in range(max(0, i - 14), i):
            sc = wlp.get(s[j:i])
            if sc is not None and dp[j] + sc - 1.5 > bv:
                bv = dp[j] + sc - 1.5
                bk = j
        dp[i] = bv
        back[i] = bk
    ws = []
    cur = n
    while cur > 0:
        ws.append(s[back[cur]:cur])
        cur = back[cur]
    ws.reverse()
    l5 = [w for w in ws if w in lex5]
    return {
        "lm4_bits": round(sc4, 4),
        "lex5_cov_pct": round(100.0 * sum(len(w) for w in l5) / n, 1),
        "unique_lex5": len(set(l5)),
        "sample": " ".join(ws[:30])[:115],
    }


def unsupervised_naibbe_segment(tokens):
    wc = Counter(tokens)
    N = len(tokens)
    rare_cap = max(8, int(0.0011 * N))
    uni_min = max(6, int(0.00075 * N))

    rare_types = [w for w, c in wc.items() if c <= rare_cap and 2 <= len(w) <= 10]
    p_deg, s_deg = Counter(), Counter()
    for w in rare_types:
        for i in range(1, len(w)):
            if i <= 6 and len(w) - i <= 6:
                p_deg[w[:i]] += 1
                s_deg[w[i:]] += 1

    for _ in range(4):
        new_p, new_s = Counter(), Counter()
        for w in rare_types:
            best_sc, best_i = -1.0, -1
            for i in range(1, len(w)):
                if i <= 6 and len(w) - i <= 6:
                    sc = (p_deg[w[:i]] ** 1.2) * (s_deg[w[i:]] ** 1.2)
                    if sc > best_sc:
                        best_sc, best_i = sc, i
            if best_i > 0:
                new_p[w[:best_i]] += 1
                new_s[w[best_i:]] += 1
        p_deg, s_deg = new_p, new_s

    p_tok, s_tok = Counter(), Counter()
    tot_bi_est = 0
    for w, c in wc.items():
        if c <= int(1.3 * rare_cap) and 2 <= len(w) <= 10:
            best_sc, best_i = -1, -1
            for i in range(1, len(w)):
                if i <= 6 and len(w) - i <= 6 and p_deg[w[:i]] >= 2 and s_deg[w[i:]] >= 2:
                    sc = p_deg[w[:i]] * s_deg[w[i:]]
                    if sc > best_sc:
                        best_sc, best_i = sc, i
            if best_i > 0:
                p_tok[w[:best_i]] += c
                s_tok[w[best_i:]] += c
                tot_bi_est += c

    unigrams = set()
    for w, c in wc.most_common(240):
        best_exp = 0.0
        for i in range(1, len(w)):
            if p_deg[w[:i]] >= 2 and s_deg[w[i:]] >= 2:
                exp_c = (N * 0.55) * (p_tok[w[:i]] / max(tot_bi_est, 1)) * (s_tok[w[i:]] / max(tot_bi_est, 1))
                if exp_c > best_exp:
                    best_exp = exp_c
        if c >= uni_min and c > 3.0 * max(best_exp, 1.0):
            unigrams.add(w)
            if len(unigrams) >= 135:
                break

    known_vocab = {w for w, c in wc.items() if c >= 2}

    def best_ps_split(w):
        best_sc, best_i = -1.0, -1
        for i in range(1, len(w)):
            if i <= 6 and len(w) - i <= 6:
                sc = (p_deg[w[:i]] + 0.2) * (s_deg[w[i:]] + 0.2)
                if sc > best_sc:
                    best_sc, best_i = sc, i
        if best_i > 0 and p_deg[w[:best_i]] >= 2 and s_deg[w[best_i:]] >= 2:
            return [f"P:{w[:best_i]}", f"S:{w[best_i:]}"]
        return None

    seg_cache = {}
    def seg_word(w, allow_compound=True):
        if w in seg_cache and allow_compound:
            return seg_cache[w]
        if w in unigrams or len(w) == 1:
            res = [f"U:{w}"]
        else:
            ps = best_ps_split(w)
            if ps is not None:
                res = ps
            elif allow_compound and len(w) >= 6:
                best_comp, best_diff = None, 999
                for i in range(2, len(w) - 1):
                    lw, rw = w[:i], w[i:]
                    if lw in known_vocab and rw in known_vocab:
                        diff = abs(len(lw) - len(rw))
                        if diff < best_diff:
                            best_diff = diff
                            best_comp = seg_word(lw, False) + seg_word(rw, False)
                res = best_comp if best_comp is not None else [f"P:{w[:len(w)//2]}", f"S:{w[len(w)//2:]}"]
            else:
                res = [f"P:{w[:len(w)//2]}", f"S:{w[len(w)//2:]}"]
        if allow_compound:
            seg_cache[w] = res
        return res

    out = []
    for w in tokens:
        out.extend(seg_word(w, True))
    return out, len(unigrams)


def cluster_role_subset(role_indices, W, u_sym, V, rng):
    m = len(role_indices)
    if m == 0:
        return np.zeros(0, dtype=np.int32)
    if m <= V:
        return np.arange(m, dtype=np.int32) % V
    W_sub = W[role_indices, :]
    W_in = W[:, role_indices].T
    K_tot = W.shape[0]
    rp = (W_sub + 0.04) / (W_sub.sum(axis=1, keepdims=True) + 0.04 * K_tot)
    cp = (W_in + 0.04) / (W_in.sum(axis=1, keepdims=True) + 0.04 * K_tot)
    ctx = np.hstack([np.sqrt(rp), np.sqrt(cp)])
    ctx /= np.linalg.norm(ctx, axis=1, keepdims=True) + 1e-12
    U_svd, _, _ = np.linalg.svd(ctx, full_matrices=False)
    # Canonicalize SVD column signs so cross-platform BLAS implementations (Accelerate vs OpenBLAS) match
    max_abs_rows = np.argmax(np.abs(U_svd), axis=0)
    col_signs = np.sign(U_svd[max_abs_rows, np.arange(U_svd.shape[1])])
    col_signs[col_signs == 0] = 1.0
    U_svd = U_svd * col_signs
    emb = U_svd[:, :min(V, m)]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12

    u_sub = u_sym[role_indices]
    cent_idx = [int(rng.integers(0, min(25, m)))]
    for _ in range(V - 1):
        d2 = np.min(np.linalg.norm(emb[:, None, :] - emb[cent_idx][None, :, :], axis=2) ** 2, axis=1)
        probs = d2 * (u_sub + 1.0)
        probs = (probs / probs.sum()) if probs.sum() > 0 else np.ones(m) / m
        cent_idx.append(int(rng.choice(m, p=probs)))
    cents = emb[cent_idx].copy()
    for _ in range(25):
        cl = np.argmin(np.linalg.norm(emb[:, None, :] - cents[None, :, :], axis=2), axis=1)
        for c in range(V):
            mask = cl == c
            if mask.any():
                wm = u_sub[mask][:, None] + 1.0
                ct = (emb[mask] * wm).sum(axis=0)
                cents[c] = ct / (np.linalg.norm(ct) + 1e-12)
    return cl


def solve_bipartite_naibbe(expanded_tr, expanded_te, lm, max_per_role=115, seed=42):
    rng = np.random.default_rng(seed)
    V, M_bi, p_target, chars, T4 = lm["V"], lm["M"], lm["p_uni"], lm["chars"], lm["T4"]

    by_role = {"P": Counter(), "S": Counter(), "U": Counter()}
    for s in expanded_tr[:18000]:
        by_role[s[0]][s] += 1
    kept = set()
    for r in ("P", "S", "U"):
        kept.update(w for w, _ in by_role[r].most_common(max_per_role))

    map_sym = lambda s: s if s in kept else f"{s[:2]}RARE_{s[-1]}"
    tr_b = [map_sym(s) for s in expanded_tr[:18000]]
    te_b = [map_sym(s) for s in expanded_te[:3800]]
    syms = sorted(set(tr_b) | set(te_b))
    s2i = {s: i for i, s in enumerate(syms)}
    K = len(syms)

    role_of = np.array([0 if s.startswith("P:") else (1 if s.startswith("S:") else 2) for s in syms], dtype=np.int32)
    idx_P, idx_S, idx_U = np.where(role_of == 0)[0], np.where(role_of == 1)[0], np.where(role_of == 2)[0]
    tr_ids = np.array([s2i[s] for s in tr_b], dtype=np.int32)
    te_ids = np.array([s2i[s] for s in te_b], dtype=np.int32)
    N = len(tr_ids)
    r_seq = role_of[tr_ids]

    W = np.zeros((K, K), dtype=np.float64)
    np.add.at(W, (tr_ids[:-1], tr_ids[1:]), 1.0)
    u_sym = np.bincount(tr_ids, minlength=K).astype(np.float64)
    sym_order = np.argsort(-u_sym)
    out_nb = [np.nonzero(W[k, :])[0] for k in range(K)]
    in_nb = [np.nonzero(W[:, k])[0] for k in range(K)]
    pos_lists = [np.where((tr_ids == k) & (np.arange(N) >= 3) & (np.arange(N) < N - 3))[0] for k in range(K)]

    best_overall, best_g = -1e18, None
    for _ in range(4):
        cl_full = np.zeros(K, dtype=np.int32)
        cl_full[idx_P] = cluster_role_subset(idx_P, W, u_sym, V, rng)
        cl_full[idx_S] = cluster_role_subset(idx_S, W, u_sym, V, rng)
        cl_full[idx_U] = cluster_role_subset(idx_U, W, u_sym, V, rng)

        cl_seq = cl_full[tr_ids]
        C_blk = np.zeros((3, 3, V, V), dtype=np.float64)
        np.add.at(C_blk, (r_seq[:-1], r_seq[1:], cl_seq[:-1], cl_seq[1:]), 1.0)
        tot_bi = max(1.0, float(C_blk.sum()))

        best_psc, best_perms = -1e18, None
        for _ in range(30):
            perms = np.array([rng.permutation(V), rng.permutation(V), rng.permutation(V)], dtype=np.int32)
            def score_3p(pm):
                tot = 0.0
                for a in range(3):
                    for b in range(3):
                        if C_blk[a, b].sum() > 0:
                            tot += float((C_blk[a, b] * M_bi[np.ix_(pm[a], pm[b])]).sum())
                return tot / tot_bi
            cur = score_3p(perms)
            for step in range(900):
                temp = 0.05 * ((0.0002 / 0.05) ** (step / 900))
                rp = int(rng.integers(0, 3))
                i, j = rng.choice(V, 2, replace=False)
                perms[rp, i], perms[rp, j] = perms[rp, j], perms[rp, i]
                nv = score_3p(perms)
                if nv > cur or rng.random() < math.exp(max(-50.0, (nv - cur) / temp)):
                    cur = nv
                else:
                    perms[rp, i], perms[rp, j] = perms[rp, j], perms[rp, i]
            for _ in range(4):
                imp = False
                for rp in range(3):
                    for i in range(V):
                        for j in range(i + 1, V):
                            perms[rp, i], perms[rp, j] = perms[rp, j], perms[rp, i]
                            nv = score_3p(perms)
                            if nv > cur + 1e-8:
                                cur = nv; imp = True
                            else:
                                perms[rp, i], perms[rp, j] = perms[rp, j], perms[rp, i]
                if not imp:
                    break
            if cur > best_psc:
                best_psc = cur; best_perms = perms.copy()

        g = np.zeros(K, dtype=np.int32)
        for r in range(3):
            g[role_of == r] = best_perms[r][cl_full[role_of == r]]

        C_cur = np.zeros((V, V), dtype=np.float64)
        s_now = g[tr_ids]
        np.add.at(C_cur, (s_now[:-1], s_now[1:]), 1.0)
        U_role = np.array([np.bincount(s_now[r_seq == r], minlength=V) for r in range(3)], dtype=np.float64)
        N_role = np.maximum(1.0, U_role.sum(axis=1))

        def role_kl_pen(Ur):
            pen = 0.0
            for r in range(3):
                if N_role[r] >= 100:
                    pu = np.maximum(Ur[r] / N_role[r], 1e-8)
                    pen += (N_role[r] / N) * float(np.sum(pu * np.log2(pu / p_target)))
            return pen

        for _ in range(6):
            for k in sym_order:
                if u_sym[k] == 0:
                    continue
                rk, old_c = role_of[k], g[k]
                best_c = old_c
                best_v = float((C_cur * M_bi).sum() / tot_bi) - 2.4 * role_kl_pen(U_role)
                best_C, best_Ur = C_cur, U_role
                onb, inb, wkk = out_nb[k], in_nb[k], W[k, k]
                for nc in range(V):
                    if nc == old_c:
                        continue
                    Cn, Urn = C_cur.copy(), U_role.copy()
                    Urn[rk, old_c] -= u_sym[k]; Urn[rk, nc] += u_sym[k]
                    if len(onb):
                        np.add.at(Cn[old_c], g[onb], -W[k, onb]); np.add.at(Cn[nc], g[onb], W[k, onb])
                    if len(inb):
                        np.add.at(Cn[:, old_c], g[inb], -W[inb, k]); np.add.at(Cn[:, nc], g[inb], W[inb, k])
                    if wkk > 0:
                        Cn[old_c, old_c] += wkk; Cn[nc, old_c] -= wkk; Cn[old_c, nc] -= wkk; Cn[nc, nc] += wkk
                    val = float((Cn * M_bi).sum() / tot_bi) - 2.4 * role_kl_pen(Urn)
                    if val > best_v + 1e-8:
                        best_v, best_c, best_C, best_Ur = val, nc, Cn, Urn
                g[k], C_cur, U_role = best_c, best_C, best_Ur

        seq = g[tr_ids]
        for _ in range(8):
            for k in sym_order:
                ps = pos_lists[k]
                if len(ps) == 0:
                    continue
                rk, old_c, cnt_k = role_of[k], g[k], u_sym[k]
                aff = np.unique(np.concatenate([ps - 3, ps - 2, ps - 1, ps]))
                Ur_base = U_role.copy(); Ur_base[rk, old_c] -= cnt_k
                best_c, best_s4 = old_c, -1e18
                for c in range(V):
                    seq[ps] = c
                    lm_s = float(T4[seq[aff], seq[aff + 1], seq[aff + 2], seq[aff + 3]].sum())
                    Urc = Ur_base.copy(); Urc[rk, c] += cnt_k
                    sc = lm_s - 2.8 * N * role_kl_pen(Urc)
                    if sc > best_s4:
                        best_s4, best_c = sc, c
                g[k], seq[ps] = best_c, best_c
                U_role = Ur_base; U_role[rk, best_c] += cnt_k

        tot_sc = float(T4[seq[:-3], seq[1:-2], seq[2:-1], seq[3:]].mean()) - 2.8 * role_kl_pen(U_role)
        if tot_sc > best_overall:
            best_overall, best_g = tot_sc, g.copy()

    te_st = "".join(chars[best_g[idx]] for idx in te_ids)
    ev = eval_decoded_stream(te_st, lm)
    ev["train_4g_obj"] = round(float(best_overall), 4)
    return ev


def encrypt_dante_official_control(plain_text_str, tables_csv_path, seed=2025):
    rng = random.Random(seed)
    tmap, uni_glyphs = {}, set()
    with open(tables_csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            c, g = row["code"].strip(), row["glyphs"].strip()
            tmap[c] = g
            if c.startswith("unigram_"):
                uni_glyphs.add(g)

    weights = {"alpha": 28, "beta1": 14, "beta2": 11, "beta3": 11, "gamma1": 7, "gamma2": 7}
    def new_deck():
        d = [t for t, cnt in weights.items() for _ in range(cnt)]
        rng.shuffle(d)
        return d

    s = "".join(ch for ch in plain_text_str.lower() if "a" <= ch <= "z").replace("w", "uu").replace("j", "i").replace("k", "c")
    ngrams, i = [], 0
    while i < len(s):
        if i == len(s) - 1 or rng.random() < (17.0 / 36.0):
            ngrams.append(s[i]); i += 1
        else:
            ngrams.append(s[i:i + 2]); i += 2

    deck, d_idx = new_deck(), 0
    def draw():
        nonlocal deck, d_idx
        if d_idx >= len(deck):
            deck, d_idx = new_deck(), 0
        t = deck[d_idx]; d_idx += 1
        return t

    raw_toks = []
    for ng in ngrams:
        if len(ng) == 1:
            raw_toks.append(tmap.get(f"unigram_{draw()}_{ng}", ng))
        else:
            for _ in range(200):
                comb = tmap.get(f"prefix_{draw()}_{ng[0]}", ng[0]) + tmap.get(f"suffix_{draw()}_{ng[1]}", ng[1])
                if comb not in uni_glyphs:
                    raw_toks.append(comb); break
            else:
                raw_toks.append(comb)

    respaced = [raw_toks[0]]
    for tok in raw_toks[1:]:
        if rng.random() < 0.03:
            respaced[-1] += tok
        else:
            respaced.append(tok)
    return respaced


def run_exp1():
    t0 = time.time()
    print("=== EXP 1: BLIND KEYLESS CRYPTANALYSIS OF GRESHKO'S OFFICIAL NAIBBE CIPHER vs. MS 408 ===")
    lat_words = [w.replace("j", "i").replace("k", "c") for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split()]
    ita_words = [w.replace("j", "i").replace("k", "c") for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split()]

    lms = {
        "Latin": build_char_lm_and_4gram(lat_words[:55000], top_v=19),
        "Italian": build_char_lm_and_4gram(ita_words[:45000], top_v=19),
    }

    pliny_toks = (ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text(encoding="utf-8").split()
    dante_raw = (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8")[:55000]
    dante_toks = encrypt_dante_official_control(dante_raw, ROOT / "data/greshko_naibbe/naibbe_tables.csv", seed=2025)

    _, vtoks, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    voy_all = [t.word for t in vtoks if t.locus_class == "P"]
    voy_rec = [t.word for t in vtoks if t.section == "S" and t.locus_class == "P"]
    voy_hrb = [t.word for t in vtoks if t.section == "H" and t.language == "A" and t.locus_class == "P"]
    rng = np.random.default_rng(42)
    voy_shuf = list(voy_all); rng.shuffle(voy_shuf)

    seg_pliny, _ = unsupervised_naibbe_segment(pliny_toks)
    seg_dante, _ = unsupervised_naibbe_segment(dante_toks)
    seg_shuf, _  = unsupervised_naibbe_segment(voy_shuf)
    seg_vall, _  = unsupervised_naibbe_segment(voy_all)
    seg_vrec, _  = unsupervised_naibbe_segment(voy_rec)
    seg_vhrb, _  = unsupervised_naibbe_segment(voy_hrb)

    runs = [
        ("PosCtrl_GreshkoOfficial_Pliny_Latin", seg_pliny[:24000], seg_pliny[24000:28500], "Latin"),
        ("PosCtrl_GreshkoOfficial_Dante_Ital",  seg_dante[:24000], seg_dante[24000:28500], "Italian"),
        ("NegCtrl_Shuffled_Voynich_Latin",      seg_shuf[:24000],  seg_shuf[24000:28500],  "Latin"),
        ("Voynich_FullCorpus_Latin",            seg_vall[:24000],  seg_vall[24000:28500],  "Latin"),
        ("Voynich_Recipes_S_Latin",             seg_vrec[:13000],  seg_vrec[13000:16500],  "Latin"),
        ("Voynich_Herbal_A_Latin",              seg_vhrb[:9000],   seg_vhrb[9000:11900],   "Latin"),
        ("Voynich_FullCorpus_Italian",          seg_vall[:24000],  seg_vall[24000:28500],  "Italian"),
    ]

    results = {}
    for name, etr, ete, lname in runs:
        ts = time.time()
        ev = solve_bipartite_naibbe(etr, ete, lms[lname], max_per_role=115, seed=42)
        results[name] = ev
        print(f"  [{name:37s}] ({time.time()-ts:4.1f}s) 4gLL={ev['lm4_bits']:6.3f} | >=5w={ev['lex5_cov_pct']:5.1f}% ({ev['unique_lex5']:3d}w) | {ev['sample'][:56]}")

    out_path = ROOT / "results/exp1_official_naibbe.json"
    out_path.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_exp1()
