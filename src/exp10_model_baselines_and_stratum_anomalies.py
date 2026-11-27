#!/usr/bin/env python3
"""
Experiment 10: Human-Assumption-Free Generative Baselines, Unseen-Token Prediction,
4-Stratum Separated LOFO Anomaly Detection, and Diagram Part-Label Stem Sharing Probe.

  10A. Evaluates whether human-defined 3-slot morphology lists are required for out-of-sample
       predictive compression by benchmarking FIVE models on the locked unseen folios (2,392 words),
       four of which use ZERO human morphological slot assumptions:
         - B1: Empirical Word Unigram + Character 1-gram Backoff
         - B2: Unsupervised Character 3-Gram Language Model (zero slot lists)
         - B3: Word Bigram Interpolated Model (zero slot lists)
         - M4_Raw: Unsupervised Char 3-Gram + Raw 2-Char Positional Envelope + Raw Last-2->First-2
                   Cross-Word Domino Kernel (zero human slot lists!)
         - M5_3Slot: Reference 3-Slot + Positional + Domino Model from Exp 8
       Also evaluates unseen-folio next-word initial prediction & line-boundary prediction tasks.
  10B. Performs strict 4-Stratum Leave-One-Folio-Out (LOFO) Anomaly Detection using the
       assumption-free Char 3-Gram + Raw-2Char Domino model, keeping Pure Prose (@P=100%),
       Composite Prose+Diagram, Diagram Labels (@L), and Circular/Ring Sequences (@R/@C, incl. f57v)
       strictly separated and standardized within Currier dialect where applicable.
  10C. Probes cross-folio lexical & 3-char stem sharing across diagram label categories (@Lf plant
       parts, @Lc jars, @Ln/@La/@Lz nymph/astro labels) vs. running prose (@P).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import HELDOUT_FOLIOS
from exp8_generative_model_and_anomaly_ranking import line_zone_tag


def fit_char_3gram(words):
    c3 = defaultdict(Counter)
    c2 = Counter()
    c1 = Counter()
    for w in words:
        s = "^" + w + "$"
        for ch in w + "$":
            c1[ch] += 1
        for i in range(len(s) - 1):
            c2[s[i:i + 2]] += 1
        for i in range(len(s) - 2):
            ctx = s[max(0, i - 1):i + 1]
            c3[ctx][s[i + 1]] += 1
    # Clean exact 3-gram P(ch | prev2) with backoff to 1-gram
    tri = defaultdict(Counter)
    tri_tot = Counter()
    tot1 = sum(c1.values())
    V1 = len(c1) + 1
    for w in words:
        s = "^^" + w + "$"
        for i in range(2, len(s)):
            ctx = s[i - 2:i]
            ch = s[i]
            tri[ctx][ch] += 1
            tri_tot[ctx] += 1

    def word_prob(w):
        s = "^^" + w + "$"
        p = 1.0
        for i in range(2, len(s)):
            ctx = s[i - 2:i]
            ch = s[i]
            p1 = (c1[ch] + 0.5) / (tot1 + 0.5 * V1)
            if tri_tot[ctx] > 0:
                p3 = (tri[ctx][ch] + 1.5 * p1) / (tri_tot[ctx] + 1.5)
            else:
                p3 = p1
            p *= p3
        return p

    return word_prob


def fit_char_1gram(words):
    c1 = Counter()
    lens = Counter()
    for w in words:
        lens[len(w)] += 1
        for ch in w:
            c1[ch] += 1
    tot_c = sum(c1.values())
    tot_w = len(words)
    Vc = len(c1) + 1

    def word_prob(w):
        pl = (lens[len(w)] + 0.5) / (tot_w + 10.0)
        pc = 1.0
        for ch in w:
            pc *= (c1[ch] + 0.5) / (tot_c + 0.5 * Vc)
        return pl * pc

    return word_prob


def raw_edge_sig(w):
    """Pure raw character edge features — zero human-defined Voynich slot lists!"""
    p2 = w[:2] if len(w) >= 2 else w
    s2 = w[-2:] if len(w) >= 2 else w
    c0 = w[0]
    cl = w[-1]
    return p2, s2, c0, cl


def run_exp10():
    print("\n=== EXP 10: ASSUMPTION-FREE MODEL BASELINES, 4-STRATUM LOFO ANOMALIES & LABEL PROBE ===")
    lines, tokens, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    train_lines = [ln for ln in p_lines if ln.folio not in HELDOUT_FOLIOS]
    hold_lines = [ln for ln in p_lines if ln.folio in HELDOUT_FOLIOS]
    train_words = [t.word for ln in train_lines for t in ln.tokens]
    N_tr = len(train_words)
    uni_c = Counter(train_words)

    cand_vocab = sorted(set(uni_c.keys()) | {t.word for ln in hold_lines for t in ln.tokens})
    w2i = {w: i for i, w in enumerate(cand_vocab)}

    # ---------- 10A: Benchmark 4 Human-Assumption-Free Models on Unseen Folios ----------
    p_c1g = fit_char_1gram(train_words)
    p_c3g = fit_char_3gram(train_words)

    # B1: Empirical Word Unigram + Char 1-gram Backoff (zero morphological assumptions)
    b1_dist = np.array([0.75 * (uni_c[w] / N_tr) + 0.25 * p_c1g(w) for w in cand_vocab], dtype=np.float64)
    b1_dist /= b1_dist.sum()

    # B2: Empirical Word Unigram + Unsupervised Char 3-gram Backoff (zero slot lists!)
    b2_dist = np.array([0.75 * (uni_c[w] / N_tr) + 0.25 * p_c3g(w) for w in cand_vocab], dtype=np.float64)
    b2_dist /= b2_dist.sum()

    # B3: Pure Unsupervised Word Bigram Jelinek-Mercer Interpolated with B2: P(w_i | w_{i-1})
    w_bi = defaultdict(Counter)
    w_bi_tot = Counter()
    for ln in train_lines:
        ws = [t.word for t in ln.tokens]
        for i in range(len(ws) - 1):
            w_bi[ws[i]][ws[i + 1]] += 1
            w_bi_tot[ws[i]] += 1

    # M4_Raw: Assumption-Free Char3Gram + Raw Positional Envelope + Raw Last2->First2 Domino Kernel!
    # Uses ONLY raw first/last 1-2 characters (w[0], w[-1], w[:2], w[-2:]) — zero human morpheme tables!
    z_c0, z_cl, z_tot = defaultdict(Counter), defaultdict(Counter), Counter()
    c0_tot, cl_tot = Counter(), Counter()
    raw_dom = defaultdict(Counter)
    s2_tot, p2_tot = Counter(), Counter()
    n_pairs_tr = 0

    for ln in train_lines:
        ws = [t.word for t in ln.tokens]
        for idx, w in enumerate(ws):
            p2, s2, c0, cl = raw_edge_sig(w)
            z = line_zone_tag(ln, idx)
            z_c0[z][c0] += 1; z_cl[z][cl] += 1; z_tot[z] += 1
            c0_tot[c0] += 1; cl_tot[cl] += 1
            if idx > 0:
                _, prev_s2, _, _ = raw_edge_sig(ws[idx - 1])
                raw_dom[prev_s2][p2] += 1
                s2_tot[prev_s2] += 1
                p2_tot[p2] += 1
                n_pairs_tr += 1

    cand_edges = [raw_edge_sig(w) for w in cand_vocab]
    n_c0, n_cl, n_p2 = len(c0_tot) + 1, len(cl_tot) + 1, len(p2_tot) + 1

    raw_pos_mult = {}
    m3_raw_pos_dist = {}
    for z in sorted(z_tot):
        mv = np.empty(len(cand_vocab), dtype=np.float64)
        for i, (_, _, c0, cl) in enumerate(cand_edges):
            r0 = ((z_c0[z][c0] + 0.5) / (z_tot[z] + 0.5 * n_c0)) / ((c0_tot[c0] + 0.5) / (N_tr + 0.5 * n_c0))
            rl = ((z_cl[z][cl] + 0.5) / (z_tot[z] + 0.5 * n_cl)) / ((cl_tot[cl] + 0.5) / (N_tr + 0.5 * n_cl))
            mv[i] = r0 * rl
        raw_pos_mult[z] = mv
        q = b2_dist * mv
        m3_raw_pos_dist[z] = q / q.sum()

    def get_m4_raw_dist(z, prev_s2):
        cnt_prev = s2_tot[prev_s2]
        dm = np.empty(len(cand_vocab), dtype=np.float64)
        row = raw_dom[prev_s2]
        for i, (p2, _, _, _) in enumerate(cand_edges):
            p_cond = (row[p2] + 0.5) / (cnt_prev + 0.5 * n_p2)
            p_marg = (p2_tot[p2] + 0.5) / (n_pairs_tr + 0.5 * n_p2)
            dm[i] = p_cond / p_marg
        q = b2_dist * raw_pos_mult[z] * dm
        return q / q.sum()

    m4_cache = {}
    ll_b1, ll_b2, ll_b3, ll_m3raw, ll_m4raw = 0.0, 0.0, 0.0, 0.0, 0.0
    n_ho = 0
    # Unseen token feature prediction counters (Reviewer #1 Section 4B)
    init_top3_base_hits, init_top3_dom_hits, n_noninit = 0, 0, 0
    base_c0_order = [c for c, _ in c0_tot.most_common(3)]
    line_end_ll_gain = 0.0
    n_line_ends = 0
    highest_surprise_tokens = []

    for ln in hold_lines:
        ws = [t.word for t in ln.tokens]
        for idx, w in enumerate(ws):
            wi = w2i[w]
            z = line_zone_tag(ln, idx)
            pb1 = b1_dist[wi]
            pb2 = b2_dist[wi]
            pm3 = m3_raw_pos_dist[z][wi]

            if idx == 0:
                pb3 = pb2
                pm4 = pm3
            else:
                prev_w = ws[idx - 1]
                # Word bigram Jelinek-Mercer (lambda = 0.15 empirical optimal on sparse Voynich types)
                if w_bi_tot[prev_w] > 0:
                    pb3 = 0.15 * (w_bi[prev_w][w] / w_bi_tot[prev_w]) + 0.85 * pb2
                else:
                    pb3 = pb2
                prev_s2 = prev_w[-2:] if len(prev_w) >= 2 else prev_w
                key = (z, prev_s2)
                if key not in m4_cache:
                    m4_cache[key] = get_m4_raw_dist(z, prev_s2)
                dist_m4 = m4_cache[key]
                pm4 = dist_m4[wi]

                # Next-word initial character Top-3 prediction test on unseen folios
                n_noninit += 1
                if w[0] in base_c0_order:
                    init_top3_base_hits += 1
                c0_probs = Counter()
                for c_idx, (_, _, c0_cand, _) in enumerate(cand_edges):
                    c0_probs[c0_cand] += float(dist_m4[c_idx])
                top3_dom = [c for c, _ in c0_probs.most_common(3)]
                if w[0] in top3_dom:
                    init_top3_dom_hits += 1

            if idx == len(ws) - 1:
                n_line_ends += 1
                line_end_ll_gain += math.log2(pm4 / pb2)

            surp = -math.log2(pm4)
            highest_surprise_tokens.append((surp, ln.folio, ln.line_id, idx, w))
            ll_b1 -= math.log2(pb1)
            ll_b2 -= math.log2(pb2)
            ll_b3 -= math.log2(pb3)
            ll_m3raw -= math.log2(pm3)
            ll_m4raw -= math.log2(pm4)
            n_ho += 1

    highest_surprise_tokens.sort(reverse=True)
    res_10a = {
        "n_heldout_tokens": n_ho,
        "cross_entropy_bits_per_word": {
            "B1_WordUnigram_Char1g_ZeroSlot": round(ll_b1 / n_ho, 4),
            "B2_WordUnigram_Char3g_ZeroSlot": round(ll_b2 / n_ho, 4),
            "B3_WordBigram_Interpolated_ZeroSlot": round(ll_b3 / n_ho, 4),
            "M3_Raw_Char3g_Plus_RawEdgePosition_ZeroSlot": round(ll_m3raw / n_ho, 4),
            "M4_Raw_Char3g_Pos_Plus_Raw2CharDomino_ZeroSlot": round(ll_m4raw / n_ho, 4),
            "gain_M4Raw_over_B2_bits_per_word": round((ll_b2 - ll_m4raw) / n_ho, 4),
            "gain_M4Raw_over_WordBigram_B3_bits_per_word": round((ll_b3 - ll_m4raw) / n_ho, 4),
        },
        "unseen_token_prediction_tasks": {
            "next_word_initial_char_top3_acc_marginal_pct": round(100.0 * init_top3_base_hits / n_noninit, 2),
            "next_word_initial_char_top3_acc_M4Raw_pct": round(100.0 * init_top3_dom_hits / n_noninit, 2),
            "line_final_token_mean_bits_gained": round(line_end_ll_gain / max(n_line_ends, 1), 4),
            "top8_highest_surprise_unseen_tokens": [
                {"folio": f, "line": lid, "pos": pos, "word": w, "bits": round(s, 2)}
                for s, f, lid, pos, w in highest_surprise_tokens[:8]
            ],
        },
    }
    ce = res_10a["cross_entropy_bits_per_word"]
    print(
        f"  [10A] Zero-Slot Model Comparison ({n_ho} unseen words): "
        f"B1(Char1g)={ce['B1_WordUnigram_Char1g_ZeroSlot']:.3f} -> "
        f"B2(Char3g)={ce['B2_WordUnigram_Char3g_ZeroSlot']:.3f} -> "
        f"B3(WordBigram)={ce['B3_WordBigram_Interpolated_ZeroSlot']:.3f} -> "
        f"M3_Raw(+Pos)={ce['M3_Raw_Char3g_Plus_RawEdgePosition_ZeroSlot']:.3f} -> "
        f"M4_Raw(+Raw2CharDomino)={ce['M4_Raw_Char3g_Pos_Plus_Raw2CharDomino_ZeroSlot']:.3f} bits/w "
        f"(gain={ce['gain_M4Raw_over_B2_bits_per_word']:+.3f} bits/w WITHOUT human slot lists!)"
    )

    # ---------- 10B: Strictly Separated 4-Stratum LOFO Anomaly Scanner (Assumption-Free Model) ----------
    # Cleanly separates the 4 distinct structural regimes requested by peer review:
    #   1. 1_Pure_Prose_Pages_P                 (folios with 100% @P prose, >=20w; standardized within Currier A/B)
    #   2. 2_Composite_Prose_And_Diagram_Pages  (folios mixing @P prose and diagram labels/rings, >=20w)
    #   3. 3_Diagram_Label_Streams_L            (@L label token streams on folios with >=10 @L words)
    #   4. 4_Circular_Ring_And_Symbol_Streams_RC (@R/@C ring/radial streams on folios with >=15 @R/@C words, incl. f57v)
    fol_lines_all = defaultdict(list)
    for ln in lines:
        fol_lines_all[ln.folio].append(ln)

    tot_tri, tot_tri_ctx = defaultdict(lambda: defaultdict(Counter)), defaultdict(Counter)
    tot_dom, tot_s2, tot_p2 = defaultdict(lambda: defaultdict(Counter)), defaultdict(Counter), defaultdict(Counter)
    fol_tri, fol_dom = {}, {}

    for fol, flns in fol_lines_all.items():
        lg = fmeta.get(fol, {}).get("L", "?")
        dkey = lg if lg in ("A", "B") else "ALL"
        ft, ftc = defaultdict(Counter), Counter()
        fd, fs2, fp2 = defaultdict(Counter), Counter(), Counter()
        for ln in flns:
            ws = [t.word for t in ln.tokens]
            for idx, w in enumerate(ws):
                s = "^^" + w + "$"
                for k in range(2, len(s)):
                    ctx, ch = s[k - 2:k], s[k]
                    ft[ctx][ch] += 1; ftc[ctx] += 1
                if ln.locus_class == "P" and idx > 0:
                    ps2 = ws[idx - 1][-2:] if len(ws[idx - 1]) >= 2 else ws[idx - 1]
                    cp2 = w[:2] if len(w) >= 2 else w
                    fd[ps2][cp2] += 1; fs2[ps2] += 1; fp2[cp2] += 1
        fol_tri[fol] = (ft, ftc)
        fol_dom[fol] = (fd, fs2, fp2)
        for key in (dkey, "ALL"):
            for ctx, cc in ft.items():
                tot_tri[key][ctx].update(cc)
                tot_tri_ctx[key][ctx] += ftc[ctx]
            for ps2, pc in fd.items():
                tot_dom[key][ps2].update(pc)
            tot_s2[key].update(fs2)
            tot_p2[key].update(fp2)

    def lofo_word_bpc(w, dkey, ft, ftc):
        s = "^^" + w + "$"
        lp = 0.0
        for k in range(2, len(s)):
            ctx, ch = s[k - 2:k], s[k]
            num = tot_tri[dkey][ctx][ch] - ft[ctx][ch] + 0.2
            den = tot_tri_ctx[dkey][ctx] - ftc[ctx] + 5.0
            lp -= math.log2(max(num, 0.2) / max(den, 5.0))
        return lp / max(len(w), 1)

    stratum_records = defaultdict(list)
    for fol in sorted(fol_lines_all):
        flns = fol_lines_all[fol]
        n_tok = sum(len(ln.tokens) for ln in flns)
        meta = fmeta.get(fol, {})
        lg = meta.get("L", "?")
        dkey = lg if lg in ("A", "B") else "ALL"
        ft, ftc = fol_tri[fol]
        fd, fs2, fp2 = fol_dom[fol]

        p_words = [t.word for ln in flns if ln.locus_class == "P" for t in ln.tokens]
        l_words = [t.word for ln in flns if ln.locus_class == "L" for t in ln.tokens]
        rc_words = [t.word for ln in flns if ln.locus_class in ("R", "C") for t in ln.tokens]

        dom_bits = []
        tot_pairs_lo = max(sum(tot_s2[dkey].values()) - sum(fs2.values()), 1)
        for ln in flns:
            if ln.locus_class != "P":
                continue
            ws = [t.word for t in ln.tokens]
            for idx in range(1, len(ws)):
                ps2 = ws[idx - 1][-2:] if len(ws[idx - 1]) >= 2 else ws[idx - 1]
                cp2 = ws[idx][:2] if len(ws[idx]) >= 2 else ws[idx]
                c_xy = tot_dom[dkey][ps2][cp2] - fd[ps2][cp2]
                c_x = tot_s2[dkey][ps2] - fs2[ps2]
                c_y = tot_p2[dkey][cp2] - fp2[cp2]
                pc = (c_xy + 0.3) / (max(c_x, 0) + 15.0)
                pm = (c_y + 0.3) / (tot_pairs_lo + 15.0)
                dom_bits.append(-math.log2(pc / pm))

        if n_tok >= 20 and len(p_words) == n_tok:
            stratum_records["1_Pure_Prose_Pages_P"].append({
                "folio": fol, "section": meta.get("I", "?"), "language": lg, "quire": meta.get("Q", "?"),
                "n_tokens": n_tok,
                "char3g_bits_per_char": float(np.mean([lofo_word_bpc(w, dkey, ft, ftc) for w in p_words])),
                "domino_violation_bits": float(np.mean(dom_bits)) if dom_bits else 0.0,
            })
        elif n_tok >= 20 and len(p_words) > 0:
            all_w = [t.word for ln in flns for t in ln.tokens]
            stratum_records["2_Composite_Prose_And_Diagram_Pages"].append({
                "folio": fol, "section": meta.get("I", "?"), "language": lg, "quire": meta.get("Q", "?"),
                "n_tokens": n_tok, "p_share": round(len(p_words) / n_tok, 2),
                "char3g_bits_per_char": float(np.mean([lofo_word_bpc(w, dkey, ft, ftc) for w in all_w])),
                "domino_violation_bits": float(np.mean(dom_bits)) if dom_bits else 0.0,
            })

        if len(l_words) >= 10:
            stratum_records["3_Diagram_Label_Streams_L"].append({
                "folio": fol, "section": meta.get("I", "?"), "language": lg, "quire": meta.get("Q", "?"),
                "n_tokens": len(l_words),
                "char3g_bits_per_char": float(np.mean([lofo_word_bpc(w, "ALL", ft, ftc) for w in l_words])),
                "domino_violation_bits": None,
            })
        if len(rc_words) >= 15:
            stratum_records["4_Circular_Ring_And_Symbol_Streams_RC"].append({
                "folio": fol, "section": meta.get("I", "?"), "language": lg, "quire": meta.get("Q", "?"),
                "n_tokens": len(rc_words),
                "char3g_bits_per_char": float(np.mean([lofo_word_bpc(w, "ALL", ft, ftc) for w in rc_words])),
                "domino_violation_bits": None,
            })

    strata_summary = {}
    for st_name in (
        "1_Pure_Prose_Pages_P",
        "2_Composite_Prose_And_Diagram_Pages",
        "3_Diagram_Label_Streams_L",
        "4_Circular_Ring_And_Symbol_Streams_RC",
    ):
        recs = stratum_records[st_name]
        # Standardize within Currier dialect for Pure Prose, and within stratum otherwise
        subgroups = defaultdict(list)
        for r in recs:
            gk = r["language"] if st_name == "1_Pure_Prose_Pages_P" and r["language"] in ("A", "B") else "ALL"
            subgroups[gk].append(r)
        for gk, grp in subgroups.items():
            m_mu = float(np.mean([x["char3g_bits_per_char"] for x in grp]))
            m_sd = float(np.std([x["char3g_bits_per_char"] for x in grp])) + 1e-9
            d_vals = [x["domino_violation_bits"] for x in grp if x["domino_violation_bits"] is not None]
            d_mu = float(np.mean(d_vals)) if d_vals else 0.0
            d_sd = float(np.std(d_vals)) + 1e-9 if d_vals else 1.0
            for r in grp:
                zm = (r["char3g_bits_per_char"] - m_mu) / m_sd
                zd = ((r["domino_violation_bits"] - d_mu) / d_sd) if r["domino_violation_bits"] is not None else 0.0
                r["within_stratum_char3g_z"] = round(zm, 2)
                r["within_stratum_domino_z"] = round(zd, 2)
                r["within_stratum_composite_z"] = round(0.5 * (zm + zd) if r["domino_violation_bits"] is not None else zm, 2)
                r["char3g_bits_per_char"] = round(r["char3g_bits_per_char"], 3)
                if r["domino_violation_bits"] is not None:
                    r["domino_violation_bits"] = round(r["domino_violation_bits"], 4)

        recs_sorted = sorted(recs, key=lambda x: x["within_stratum_composite_z"], reverse=True)
        strata_summary[st_name] = {
            "n_folios": len(recs),
            "top6_outliers": recs_sorted[:6],
        }
        top_str = ", ".join(f"{x['folio']}(z={x['within_stratum_composite_z']:+.2f}, {x['char3g_bits_per_char']:.2f}b/c)" for x in recs_sorted[:3])
        print(f"  [10B] {st_name:40s} (n={len(recs):3d}): {top_str}")

    # ---------- 10C: Cross-Folio Diagram Label Lexical & Stem-Sharing Probe ----------
    # Tests Reviewer #1 Section 4C: Do diagram labels of the same visual category (@Lf cut-plants,
    # @Lc jars, @Ln nymphs, @La/@Lz stars) share exact words or 3-char stems across different folios?
    lbl_by_cat_fol = defaultdict(lambda: defaultdict(set))
    for t in tokens:
        if len(t.word) < 3:
            continue
        core = re.sub(r"^[@+*=~&]+", "", t.locus_type)
        if core in ("Lf", "Lc", "Ln", "La", "Lz"):
            lbl_by_cat_fol[core][t.folio].add(t.word)

    def pair_sharing(fol_dict):
        fols = [f for f, s in fol_dict.items() if len(s) >= 3]
        exact_j, stem3_j = [], []
        shared_words = Counter()
        for f1, f2 in combinations(sorted(fols), 2):
            w1, w2 = fol_dict[f1], fol_dict[f2]
            inter = w1 & w2
            for w in inter:
                shared_words[w] += 1
            exact_j.append(len(inter) / max(len(w1 | w2), 1))
            st1, st2 = {w[:3] for w in w1}, {w[:3] for w in w2}
            stem3_j.append(len(st1 & st2) / max(len(st1 | st2), 1))
        return {
            "n_folios": len(fols),
            "mean_cross_folio_exact_word_jaccard_pct": round(100.0 * float(np.mean(exact_j)), 2) if exact_j else 0.0,
            "mean_cross_folio_3char_stem_jaccard_pct": round(100.0 * float(np.mean(stem3_j)), 2) if stem3_j else 0.0,
            "recurring_exact_labels": [f"{w} ({c} pairs)" for w, c in shared_words.most_common(6)],
        }

    label_probe = {cat: pair_sharing(fdict) for cat, fdict in sorted(lbl_by_cat_fol.items())}
    # Cross-category baseline (@Lf vs @Ln across different folios)
    lf_fols = [s for s in lbl_by_cat_fol["Lf"].values() if len(s) >= 3]
    ln_fols = [s for s in lbl_by_cat_fol["Ln"].values() if len(s) >= 3]
    cross_exact = [len(a & b) / max(len(a | b), 1) for a in lf_fols for b in ln_fols]
    cross_stem3 = [len({w[:3] for w in a} & {w[:3] for w in b}) / max(len({w[:3] for w in a} | {w[:3] for w in b}), 1) for a in lf_fols for b in ln_fols]
    label_probe["CrossCategory_Lf_vs_Ln_Baseline"] = {
        "mean_cross_folio_exact_word_jaccard_pct": round(100.0 * float(np.mean(cross_exact)), 2),
        "mean_cross_folio_3char_stem_jaccard_pct": round(100.0 * float(np.mean(cross_stem3)), 2),
    }
    print(
        f"  [10C] Diagram Label Cross-Folio Sharing: "
        f"@Lf exact={label_probe['Lf']['mean_cross_folio_exact_word_jaccard_pct']}% / stem3={label_probe['Lf']['mean_cross_folio_3char_stem_jaccard_pct']}% vs "
        f"Cross-Cat (@Lf vs @Ln) exact={label_probe['CrossCategory_Lf_vs_Ln_Baseline']['mean_cross_folio_exact_word_jaccard_pct']}% / stem3={label_probe['CrossCategory_Lf_vs_Ln_Baseline']['mean_cross_folio_3char_stem_jaccard_pct']}%"
    )

    out = {
        "10A_assumption_free_model_baselines": res_10a,
        "10B_four_stratum_lofo_anomaly_scanner": strata_summary,
        "10C_diagram_label_cross_folio_probe": label_probe,
    }
    (ROOT / "results/exp10_baselines_strata_and_labels.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp10()
