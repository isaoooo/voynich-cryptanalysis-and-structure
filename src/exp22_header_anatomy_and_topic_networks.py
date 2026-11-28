#!/usr/bin/env python3
"""
Experiment 22 (Route B): Paragraph-Initial Header/Title Anatomy & Unsupervised
Burst-Word Co-Occurrence Network Clustering vs. Illustration/Codicological Strata.

  22A. Paragraph-Initial (`Line 1, w_0`) Anatomy — Decorative Gallows Allomorph vs. Topical Header:
       `exp19A` found that `47.86%` of paragraph-initial words (`Line 1, w_0`) are hapax legomena.
       Here we adjudicate between two competing explanations:
         - Hypothesis H1 (Calligraphic Gallows Allomorph / *Litterae Notabiliores*): Scribes prepend or
           substitute initial `p/f` gallows (`po-/fo-/p-/f-`) onto ordinary Voynich stems without `w_0`
           serving as a paragraph-specific topical keyword.
         - Hypothesis H2 (Topical Paragraph Header / Recipe Title): Stripped of its initial gallows,
           `w_0`'s stem echoes specifically inside its OWN paragraph's body (`w_1..w_N`) above other
           paragraphs on the same folio (`2,000x` within-folio header permutation), or matches `@L`
           diagram/plant labels on the same folio (`2,000x` cross-folio label permutation).

  22B. Unsupervised Burst-Word Co-Occurrence Network & Blind Section / Sub-Topic Discovery:
       Using ONLY `@P` text over medium-frequency (`12 <= F <= 120`, `len >= 3`) vocabulary (zero `$I`,
       `$L`, `$Q`, or `$H` metadata!), builds a TF-IDF folio-by-word spectral embedding + deterministic
       multi-start k-means clustering and tests:
         1. Full-codex (`n = 196` folios, `k = 5`) blind recovery of paleographic illustration sections
            (`Herbal`, `Balneological`, `Astro/Cosmo`, `Pharmaceutical`, `Starred Recipes`) via NMI &
            Adjusted Rand Index (`2,000x` permutation null).
         2. Strictly WITHIN Currier B (`n = 82` folios, `k = 4`) and strictly WITHIN Currier A (`n = 114`
            folios, `k = 2`) blind section separation — proving topic clustering does NOT merely rediscover
            Currier A vs. B!
         3. Extracts top co-occurring lexical signature modules for each unsupervised topic cluster.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp17_cross_line_stem_and_lexical_priming import build_lev1_and_stem4_sets


def strip_gallows_candidates(w: str) -> set[str]:
    """Generates candidate base stems by stripping/normalizing paragraph-initial `p/f` gallows."""
    cands = {w}
    if len(w) >= 4 and w[0] in ("p", "f"):
        rem1 = w[1:]
        cands.add(rem1)
        for std_init in ("k", "t", "c", "s", "o", "d", "q"):
            cands.add(std_init + rem1)
    if len(w) >= 5 and w[:2] in ("po", "fo", "pc", "fc", "op", "of", "cp", "cf"):
        rem2 = w[2:]
        cands.add(rem2)
        for std_p2 in ("qo", "ch", "sh", "ok", "ot", "da", "ol"):
            cands.add(std_p2 + rem2)
    return {c for c in cands if len(c) >= 3}


def normalized_mutual_information(labels_true: list[str], labels_pred: list[int]) -> float:
    n = len(labels_true)
    if n == 0:
        return 0.0
    ct = Counter(labels_true)
    cp = Counter(labels_pred)
    joint = Counter(zip(labels_true, labels_pred))
    ht = -sum((c / n) * math.log2(c / n) for c in ct.values())
    hp = -sum((c / n) * math.log2(c / n) for c in cp.values())
    if ht + hp < 1e-12:
        return 0.0
    mi = 0.0
    for (lt, lp), c in joint.items():
        mi += (c / n) * math.log2((c * n) / (ct[lt] * cp[lp]))
    return 2.0 * mi / (ht + hp)


def adjusted_rand_index(labels_true: list[str], labels_pred: list[int]) -> float:
    n = len(labels_true)
    if n < 2:
        return 0.0
    ct = Counter(labels_true)
    cp = Counter(labels_pred)
    joint = Counter(zip(labels_true, labels_pred))
    comb2 = lambda k: k * (k - 1) / 2.0
    sum_ij = sum(comb2(c) for c in joint.values())
    sum_i = sum(comb2(c) for c in ct.values())
    sum_j = sum(comb2(c) for c in cp.values())
    tot = comb2(n)
    exp_idx = (sum_i * sum_j) / max(tot, 1.0)
    max_idx = 0.5 * (sum_i + sum_j)
    if abs(max_idx - exp_idx) < 1e-12:
        return 0.0
    return (sum_ij - exp_idx) / (max_idx - exp_idx)


def deterministic_spectral_kmeans(tfidf_mat: np.ndarray, k: int, n_restarts=30, seed=22):
    """SVD rank-`k` L2-normalized spectral embedding followed by deterministic multi-start k-means."""
    rng = np.random.default_rng(seed)
    U, S, _ = np.linalg.svd(tfidf_mat, full_matrices=False)
    dim = min(k, U.shape[1])
    emb = U[:, :dim] * S[:dim]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)

    best_inertia = float("inf")
    best_labels = None
    best_centers = None
    n = emb.shape[0]
    for _ in range(n_restarts):
        # k-means++ initialization
        centers = [emb[int(rng.integers(0, n))]]
        for _c in range(1, k):
            d2 = np.min([np.sum((emb - c) ** 2, axis=1) for c in centers], axis=0)
            probs = d2 / max(float(d2.sum()), 1e-12)
            centers.append(emb[int(rng.choice(n, p=probs))])
        C = np.array(centers, dtype=np.float64)
        for _it in range(60):
            dists = np.sum((emb[:, None, :] - C[None, :, :]) ** 2, axis=2)
            lbls = np.argmin(dists, axis=1)
            new_C = C.copy()
            for ci in range(k):
                pts = emb[lbls == ci]
                if len(pts) > 0:
                    m = pts.mean(axis=0)
                    new_C[ci] = m / (np.linalg.norm(m) + 1e-12)
            if np.allclose(C, new_C):
                break
            C = new_C
        inertia = float(np.sum(np.min(np.sum((emb[:, None, :] - C[None, :, :]) ** 2, axis=2), axis=1)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = lbls.tolist()
            best_centers = C
    return best_labels, emb


def evaluate_blind_topic_clustering(folios: list[str], fol_words: dict[str, list[str]], true_sections: list[str], vocab: list[str], k: int, seed=220):
    rng = np.random.default_rng(seed)
    N = len(folios)
    V = len(vocab)
    w2i = {w: i for i, w in enumerate(vocab)}

    tf = np.zeros((N, V), dtype=np.float64)
    df = np.zeros(V, dtype=np.float64)
    for fi, fol in enumerate(folios):
        cnt = Counter(fol_words[fol])
        tot = max(len(fol_words[fol]), 1)
        for w, c in cnt.items():
            if w in w2i:
                j = w2i[w]
                tf[fi, j] = (1.0 + math.log(c)) / tot
                df[j] += 1.0
    idf = np.log((N + 1.0) / (df + 1.0)) + 1.0
    tfidf = tf * idf
    tfidf = tfidf / (np.linalg.norm(tfidf, axis=1, keepdims=True) + 1e-12)

    pred_clusters, _ = deterministic_spectral_kmeans(tfidf, k=k, seed=seed)
    obs_nmi = normalized_mutual_information(true_sections, pred_clusters)
    obs_ari = adjusted_rand_index(true_sections, pred_clusters)

    # 2,000x permutation of true section labels
    null_nmis = np.empty(2000, dtype=np.float64)
    sec_copy = list(true_sections)
    for r in range(2000):
        rng.shuffle(sec_copy)
        null_nmis[r] = normalized_mutual_information(sec_copy, pred_clusters)
    p_nmi = float((1 + int(np.sum(null_nmis >= obs_nmi - 1e-12))) / 2001.0)

    # Majority-vote purity & cluster lexical signatures
    purity_hits = 0
    cluster_summaries = []
    global_mean = tfidf.mean(axis=0)
    for ci in range(k):
        idx = [i for i, cl in enumerate(pred_clusters) if cl == ci]
        if not idx:
            continue
        sec_cnt = Counter(true_sections[i] for i in idx)
        dom_sec, dom_cnt = sec_cnt.most_common(1)[0]
        purity_hits += dom_cnt
        c_mean = tfidf[idx].mean(axis=0) - global_mean
        top_w_ix = np.argsort(-c_mean)[:6]
        cluster_summaries.append({
            "cluster_id": ci,
            "n_folios": len(idx),
            "dominant_section": dom_sec,
            "section_breakdown": dict(sec_cnt),
            "top_signature_words": [vocab[int(j)] for j in top_w_ix],
        })

    return {
        "n_folios": N,
        "k_clusters": k,
        "n_vocab_features": V,
        "nmi": round(obs_nmi, 4),
        "null_nmi_mean": round(float(null_nmis.mean()), 4),
        "nmi_perm_p": round(p_nmi, 5),
        "adjusted_rand_index": round(obs_ari, 4),
        "majority_purity_pct": round(100.0 * purity_hits / max(N, 1), 1),
        "clusters": cluster_summaries,
    }


def run_exp22():
    print("\n=== EXP 22 (ROUTE B): PARAGRAPH-INITIAL HEADER ANATOMY & UNSUPERVISED TOPIC CLUSTERING ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]
    l_lines = [ln for ln in lines if ln.locus_class == "L" and len(ln.tokens) >= 1]

    p_words = [t.word for ln in p_lines for t in ln.tokens]
    fc = Counter(p_words)
    hapax = {w for w, c in fc.items() if c == 1}
    non_init_words = Counter(
        t.word
        for ln in p_lines
        for idx, t in enumerate(ln.tokens)
        if not (ln.is_para_start_line and idx == 0)
    )
    attested_non_init_ge2 = {w for w, c in non_init_words.items() if c >= 2}
    attested_non_init_ge5 = {w for w, c in non_init_words.items() if c >= 5}

    # ---------- 22A: Paragraph-Initial (`Line 1, w_0`) Anatomy ----------
    pstart_haps = [
        ln.tokens[0].word
        for ln in p_lines
        if ln.is_para_start_line and ln.tokens[0].word in hapax and len(ln.tokens[0].word) >= 4
    ]
    pf_pstart_haps = [w for w in pstart_haps if w[0] in ("p", "f")]

    # Shuffled-tail controls: preserve exact `p/f` prefix and character multiset of `pf_pstart_haps`
    rng = np.random.default_rng(2201)
    shuf_pf_controls = []
    for w in pf_pstart_haps:
        lead = w[:2] if w[:2] in ("po", "fo", "pc", "fc") else w[:1]
        tail = list(w[len(lead):])
        rng.shuffle(tail)
        shuf_pf_controls.append(lead + "".join(tail))

    collapse_ge2 = sum(any((c != w and c in attested_non_init_ge2) for c in strip_gallows_candidates(w)) for w in pf_pstart_haps)
    collapse_ge5 = sum(any((c != w and c in attested_non_init_ge5) for c in strip_gallows_candidates(w)) for w in pf_pstart_haps)
    null_col_ge2 = sum(any((c != w and c in attested_non_init_ge2) for c in strip_gallows_candidates(w)) for w in shuf_pf_controls)

    # Reviewer-requested length-matched base-rate truncation controls (pure 1-char stripping & full 1-char + substitution):
    # Compare `p/f` para-start hapaxes against `t/k` para-start hapaxes, ordinary non-gallows para-start hapaxes,
    # and length-matched non-initial interior hapaxes!
    def generic_strip_cands(w: str) -> set[str]:
        cands = {w[1:]}
        for std_init in ("k", "t", "c", "s", "o", "d", "q"):
            cands.add(std_init + w[1:])
        if len(w) >= 5:
            cands.add(w[2:])
            for std_p2 in ("qo", "ch", "sh", "ok", "ot", "da", "ol"):
                cands.add(std_p2 + w[2:])
        cands.discard(w)
        return {c for c in cands if len(c) >= 3}

    tk_pstart_haps = [w for w in pstart_haps if w[0] in ("t", "k")]
    ord_pstart_haps = [w for w in pstart_haps if w[0] not in ("p", "f", "t", "k")]
    interior_haps = [
        t.word
        for ln in p_lines
        for idx, t in enumerate(ln.tokens)
        if not (ln.is_para_start_line and idx == 0) and t.word in hapax and len(t.word) >= 4
    ]
    int_by_len = defaultdict(list)
    for w in interior_haps:
        int_by_len[len(w)].append(w)

    # Exact length-matched non-initial hapax sample (1-to-1 length distribution of `pf_pstart_haps`)
    rng_lm = np.random.default_rng(2209)
    len_matched_int_haps = []
    for w in pf_pstart_haps:
        pool = int_by_len.get(len(w), interior_haps)
        len_matched_int_haps.append(pool[int(rng_lm.integers(0, len(pool)))])

    def eval_truncation_group(words_grp: list[str]) -> dict:
        n = max(len(words_grp), 1)
        pure1 = sum((w[1:] in attested_non_init_ge2) for w in words_grp)
        full_c = sum(any((c in attested_non_init_ge2) for c in generic_strip_cands(w)) for w in words_grp)
        return {
            "n_hapaxes": len(words_grp),
            "mean_len": round(float(np.mean([len(w) for w in words_grp])) if words_grp else 0.0, 2),
            "pure_1char_strip_ge2_hits": int(pure1),
            "pure_1char_strip_ge2_pct": round(100.0 * pure1 / n, 2),
            "generalized_strip_sub_ge2_hits": int(full_c),
            "generalized_strip_sub_ge2_pct": round(100.0 * full_c / n, 2),
        }

    trunc_pf = eval_truncation_group(pf_pstart_haps)
    trunc_tk = eval_truncation_group(tk_pstart_haps)
    trunc_ord = eval_truncation_group(ord_pstart_haps)
    trunc_int_lm = eval_truncation_group(len_matched_int_haps)

    _, p_pf_vs_ord_pure1 = fisher_exact([
        [trunc_pf["pure_1char_strip_ge2_hits"], trunc_pf["n_hapaxes"] - trunc_pf["pure_1char_strip_ge2_hits"]],
        [trunc_ord["pure_1char_strip_ge2_hits"], trunc_ord["n_hapaxes"] - trunc_ord["pure_1char_strip_ge2_hits"]],
    ])
    _, p_pf_vs_intlm_pure1 = fisher_exact([
        [trunc_pf["pure_1char_strip_ge2_hits"], trunc_pf["n_hapaxes"] - trunc_pf["pure_1char_strip_ge2_hits"]],
        [trunc_int_lm["pure_1char_strip_ge2_hits"], trunc_int_lm["n_hapaxes"] - trunc_int_lm["pure_1char_strip_ge2_hits"]],
    ])
    _, p_pf_vs_intlm_full = fisher_exact([
        [trunc_pf["generalized_strip_sub_ge2_hits"], trunc_pf["n_hapaxes"] - trunc_pf["generalized_strip_sub_ge2_hits"]],
        [trunc_int_lm["generalized_strip_sub_ge2_hits"], trunc_int_lm["n_hapaxes"] - trunc_int_lm["generalized_strip_sub_ge2_hits"]],
    ])

    example_collapses = []
    for w in pf_pstart_haps:
        matches = sorted(
            [c for c in strip_gallows_candidates(w) if c != w and c in attested_non_init_ge5],
            key=lambda c: -non_init_words[c],
        )
        if matches and len(example_collapses) < 8:
            example_collapses.append({
                "para_initial_hapax": w,
                "stripped_core_word": matches[0],
                "non_initial_corpus_freq": int(non_init_words[matches[0]]),
            })

    # Test 2: Title-to-Paragraph-Body Stem Echo (`2,000x` Within-Folio Header Permutation!)
    folio_paras = defaultdict(list)
    cur_p = []
    prev_f = None
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        if ln.folio != prev_f or ln.is_para_start_line:
            if cur_p:
                folio_paras[prev_f].append(cur_p)
            cur_p = list(ws)
            prev_f = ln.folio
        else:
            cur_p.extend(ws)
        if ln.is_para_end_line:
            if cur_p:
                folio_paras[ln.folio].append(cur_p)
            cur_p = []
    if cur_p:
        folio_paras[prev_f].append(cur_p)

    all_vocab = sorted(set(p_words))
    lev1_map, stem4_map = build_lev1_and_stem4_sets(all_vocab)

    def header_matches_body(w0: str, body_words: list[str]) -> tuple[int, int]:
        """Returns `(any_stripped_exact_or_lev1_hit, any_4char_stem_hit)` of `w0` (gallows-stripped) in `body_words`."""
        bset = set(body_words)
        cands = strip_gallows_candidates(w0)
        # Exclude matching `w0` solely via generic affixes like `daiin`/`chedy`? Check exact stripped stem or Lev-1 of `w0`!
        near = set(cands)
        for c in list(cands):
            near.update(lev1_map.get(c, set()))
        hit_near = 1 if (near & bset) else 0
        # 4-char stem of gallows-stripped core
        core = w0[1:] if (len(w0) >= 5 and w0[0] in ("p", "f")) else w0
        subs4 = {core[i:i + 4] for i in range(len(core) - 3)} if len(core) >= 4 else set()
        hit_s4 = 1 if (subs4 and any(any(s in bw for s in subs4) for bw in bset)) else 0
        return hit_near, hit_s4

    multi_p_folios = {f: [p for p in ps if len(p) >= 10] for f, ps in folio_paras.items()}
    multi_p_folios = {f: ps for f, ps in multi_p_folios.items() if len(ps) >= 2}

    # Precompute `(K x K)` match matrices `(header i vs body j)` on each multi-paragraph folio!
    fol_mats = []
    tot_paras = 0
    obs_near = obs_s4 = 0
    cross_near_sum = cross_s4_sum = cross_pairs = 0
    for f, ps in sorted(multi_p_folios.items()):
        K = len(ps)
        tot_paras += K
        mn = np.zeros((K, K), dtype=np.int32)
        ms = np.zeros((K, K), dtype=np.int32)
        for i in range(K):
            w0 = ps[i][0]
            for j in range(K):
                hn, hs = header_matches_body(w0, ps[j][1:])
                mn[i, j] = hn
                ms[i, j] = hs
                if i == j:
                    obs_near += hn
                    obs_s4 += hs
                else:
                    cross_near_sum += hn
                    cross_s4_sum += hs
                    cross_pairs += 1
        fol_mats.append((K, mn, ms))

    null_near = np.empty(2000, dtype=np.float64)
    null_s4 = np.empty(2000, dtype=np.float64)
    idx_cache = {K: np.arange(K) for K, _, _ in fol_mats}
    for r in range(2000):
        tn = ts = 0
        for K, mn, ms in fol_mats:
            perm = rng.permutation(K)
            rows = idx_cache[K]
            tn += int(mn[rows, perm].sum())
            ts += int(ms[rows, perm].sum())
        null_near[r] = 100.0 * tn / max(tot_paras, 1)
        null_s4[r] = 100.0 * ts / max(tot_paras, 1)

    obs_near_pct = 100.0 * obs_near / max(tot_paras, 1)
    obs_s4_pct = 100.0 * obs_s4 / max(tot_paras, 1)
    p_echo_near = float((1 + int(np.sum(null_near >= obs_near_pct - 1e-12))) / 2001.0)
    p_echo_s4 = float((1 + int(np.sum(null_s4 >= obs_s4_pct - 1e-12))) / 2001.0)

    # Test 3: Same-Folio Paragraph Header `w_0` <-> Illustration Label `@L` Coupling (`2,000x` Folio Permutation!)
    fol_labels = defaultdict(list)
    for ln in l_lines:
        fol_labels[ln.folio].extend(t.word for t in ln.tokens)
    shared_lp_fols = sorted(f for f in folio_paras if len(fol_labels[f]) >= 3 and len(folio_paras[f]) >= 1)
    M_lp = len(shared_lp_fols)
    lp_mat = np.zeros((M_lp, M_lp), dtype=np.int32)
    for i, fa in enumerate(shared_lp_fols):
        headers = [p[0] for p in folio_paras[fa] if p]
        for j, fb in enumerate(shared_lp_fols):
            lbl_words = fol_labels[fb]
            lp_mat[i, j] = 1 if any(header_matches_body(h, lbl_words)[0] for h in headers) else 0
    obs_lp_pct = 100.0 * float(np.diag(lp_mat).mean())
    null_lp = np.empty(2000, dtype=np.float64)
    ar_lp = np.arange(M_lp)
    for r in range(2000):
        perm = rng.permutation(M_lp)
        null_lp[r] = 100.0 * float(lp_mat[ar_lp, perm].mean())
    p_lp = float((1 + int(np.sum(null_lp >= obs_lp_pct - 1e-12))) / 2001.0)

    print(
        f"  [22A] Para-Start Hapaxes (n={len(pstart_haps)}): {100.0*len(pf_pstart_haps)/len(pstart_haps):.1f}% start with p/f gallows; "
        f"gallows-stripping collapses {100.0*collapse_ge2/len(pf_pstart_haps):.1f}% into attested >=2x words "
        f"({100.0*collapse_ge5/len(pf_pstart_haps):.1f}% >=5x, vs shuffled-tail null {100.0*null_col_ge2/len(pf_pstart_haps):.1f}%)"
    )
    print(
        f"  [22A] Intra-Paragraph Title Echo ({tot_paras} paras on {len(fol_mats)} fols): "
        f"Own-Para={obs_near_pct:.2f}% vs Same-Folio Other-Para={float(null_near.mean()):.2f}% (perm p={p_echo_near:.4f}) | "
        f"4-Char Stem: {obs_s4_pct:.2f}% vs {float(null_s4.mean()):.2f}% (perm p={p_echo_s4:.4f}) | "
        f"@L Same-Folio Match ({M_lp} fols): {obs_lp_pct:.1f}% vs {float(null_lp.mean()):.1f}% (p={p_lp:.4f})"
    )

    # ---------- 22B: Unsupervised Burst-Word Topic Network Clustering ----------
    fol_p_words = defaultdict(list)
    for ln in p_lines:
        fol_p_words[ln.folio].extend(t.word for t in ln.tokens)

    def macro_sec(fol: str) -> str:
        s = fmeta.get(fol, {}).get("I", "?")
        if s in ("C", "Z", "T"):
            return "AstroCosmo"
        return {"H": "Herbal", "B": "Balneo", "P": "Pharma", "S": "Recipes"}.get(s, "Other")

    all_fols = [f for f in sorted(fol_p_words) if len(fol_p_words[f]) >= 25 and macro_sec(f) != "Other"]
    med_vocab_all = sorted([w for w, c in fc.items() if 12 <= c <= 120 and len(w) >= 3])

    clust_all = evaluate_blind_topic_clustering(
        all_fols, fol_p_words, [macro_sec(f) for f in all_fols], med_vocab_all, k=5, seed=221
    )

    fols_B = [f for f in all_fols if fmeta.get(f, {}).get("L") == "B"]
    fc_B = Counter(w for f in fols_B for w in fol_p_words[f])
    vocab_B = sorted([w for w, c in fc_B.items() if 8 <= c <= 90 and len(w) >= 3])
    clust_within_B = evaluate_blind_topic_clustering(
        fols_B, fol_p_words, [macro_sec(f) for f in fols_B], vocab_B, k=4, seed=222
    )

    fols_A = [f for f in all_fols if fmeta.get(f, {}).get("L") == "A"]
    fc_A = Counter(w for f in fols_A for w in fol_p_words[f])
    vocab_A = sorted([w for w, c in fc_A.items() if 8 <= c <= 90 and len(w) >= 3])
    clust_within_A = evaluate_blind_topic_clustering(
        fols_A, fol_p_words, [macro_sec(f) for f in fols_A], vocab_A, k=2, seed=223
    )

    print(
        f"  [22B] Blind Medium-Freq Lexical Clustering (Zero Metadata):\n"
        f"        All Prose Folios (n={clust_all['n_folios']}, k=5 sections): NMI={clust_all['nmi']:.3f} (null {clust_all['null_nmi_mean']:.3f}, p={clust_all['nmi_perm_p']:.4f}), ARI={clust_all['adjusted_rand_index']:.3f}, Purity={clust_all['majority_purity_pct']:.1f}%\n"
        f"        Strictly WITHIN Currier B (n={clust_within_B['n_folios']}, k=4 sections): NMI={clust_within_B['nmi']:.3f} (null {clust_within_B['null_nmi_mean']:.3f}, p={clust_within_B['nmi_perm_p']:.4f}), ARI={clust_within_B['adjusted_rand_index']:.3f}, Purity={clust_within_B['majority_purity_pct']:.1f}%\n"
        f"        Strictly WITHIN Currier A (n={clust_within_A['n_folios']}, k=2 H vs P): NMI={clust_within_A['nmi']:.3f} (null {clust_within_A['null_nmi_mean']:.3f}, p={clust_within_A['nmi_perm_p']:.4f}), ARI={clust_within_A['adjusted_rand_index']:.3f}, Purity={clust_within_A['majority_purity_pct']:.1f}%"
    )

    out = {
        "22A_paragraph_initial_header_anatomy": {
            "gallows_allomorph_collapse_test": {
                "n_para_start_hapaxes_len_ge4": len(pstart_haps),
                "pct_starting_with_pf_gallows": round(100.0 * len(pf_pstart_haps) / max(len(pstart_haps), 1), 2),
                "pct_pf_hapaxes_collapsing_to_attested_non_init_ge2": round(100.0 * collapse_ge2 / max(len(pf_pstart_haps), 1), 2),
                "pct_pf_hapaxes_collapsing_to_attested_non_init_ge5": round(100.0 * collapse_ge5 / max(len(pf_pstart_haps), 1), 2),
                "shuffled_tail_null_collapse_ge2_pct": round(100.0 * null_col_ge2 / max(len(pf_pstart_haps), 1), 2),
                "length_matched_truncation_controls": {
                    "pf_para_start_hapaxes": trunc_pf,
                    "tk_para_start_hapaxes": trunc_tk,
                    "ordinary_non_gallows_para_start_hapaxes": trunc_ord,
                    "length_matched_interior_hapaxes": trunc_int_lm,
                    "fisher_p_pf_vs_ordinary_pure1char": float(p_pf_vs_ord_pure1),
                    "fisher_p_pf_vs_len_matched_interior_pure1char": float(p_pf_vs_intlm_pure1),
                    "fisher_p_pf_vs_len_matched_interior_generalized": float(p_pf_vs_intlm_full),
                },
                "concrete_manuscript_examples": example_collapses,
            },
            "within_folio_title_to_body_echo_test": {
                "n_multi_para_folios": len(fol_mats),
                "n_paragraphs": int(tot_paras),
                "own_para_stripped_or_lev1_echo_pct": round(obs_near_pct, 2),
                "same_folio_other_para_null_pct": round(float(null_near.mean()), 2),
                "echo_near_perm_p": round(p_echo_near, 5),
                "own_para_4char_stem_echo_pct": round(obs_s4_pct, 2),
                "same_folio_other_para_4char_null_pct": round(float(null_s4.mean()), 2),
                "echo_4char_perm_p": round(p_echo_s4, 5),
            },
            "same_folio_header_to_diagram_label_test": {
                "n_shared_lp_folios": M_lp,
                "same_folio_match_pct": round(obs_lp_pct, 2),
                "cross_folio_null_pct": round(float(null_lp.mean()), 2),
                "perm_p": round(p_lp, 5),
            },
        },
        "22B_unsupervised_lexical_topic_clustering": {
            "Full_Codex_5_Sections": clust_all,
            "Strictly_Within_Currier_B_4_Sections": clust_within_B,
            "Strictly_Within_Currier_A_Herbal_vs_Pharma": clust_within_A,
        },
    }
    (ROOT / "results/exp22_header_and_topics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp22()
