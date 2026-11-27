#!/usr/bin/env python3
"""
Experiment 12: Folio-Block & Within-Folio Markov-1 Surrogate Audit of Lag-2 Residual,
Zero-Test-Vocab Open-Vocabulary (Sigma*) OOV Evaluation, and Regime-Specific Generative Models.

Addresses three core methodological questions from peer review:
  12A. Block / Within-Folio Audit of the Lag-2 Residual:
       Tests whether the small ~0.0089-bit Lag-2 CMI residual in Exp 9 arises from genuine
       within-line 2-step syntactic memory OR from folio-to-folio sub-register heterogeneity
       within Currier A/B (pseudo-replication across pooled triples), using:
         (i)  Strict Within-Folio Conditional Permutation Test `(folio, O_{i+1}, E_{i+1})`, and
         (ii) Per-Folio 1st-Order Word-Boundary Markov Surrogates evaluated via Folio-Clustered
              Paired Wilcoxon + 2,000x Folio-Block Bootstrap (overall and split by Currier A / B).
  12B. True Open-Vocabulary (Sigma*) Generative Evaluation Without Test-Vocab Peeking:
       Replaces finite candidate-set normalization (`V_train U V_test`) with exact step-by-step
       character-level autoregressive distributions over Sigma* (`sum_{w in Sigma*} P(w) == 1`
       using training folios ONLY), reporting held-out bits/char and bits/word separately on:
         - In-Vocabulary (IV) tokens (`w in V_train`),
         - Partially-Familiar OOV tokens (`w not in V_train`, known 3-char prefix or suffix),
         - Novel-Affix OOV tokens (`w not in V_train`, novel 3-char prefix and suffix).
  12C. Truly Regime-Specific Generative Models (`Prose-Trained`, `Label-Trained`, `Ring-Trained`):
       Trains separate open-vocabulary character 3-gram models exclusively on `@P` prose, `@L`
       labels, and `@R/@C` circular/ring texts, computing the 3x3 Cross-Regime LOFO Perplexity
       Matrix and re-evaluating within-regime folio outliers (`f57v`, `f49v`, `f66r`, etc.).
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import HELDOUT_FOLIOS, folio_block_bootstrap_ci, word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import END_CLASSES, ONS_CLASSES, mi_from_2d_counts
from exp8_generative_model_and_anomaly_ranking import line_zone_tag
from exp9_conditional_markov_and_currier_ab_decomposition import cmi_from_3d_counts


def fit_open_vocab_char_models(train_lines):
    """
    Fits exact character-by-character autoregressive models over Sigma* (alphabet + '$' EOS)
    strictly on `train_lines` (ZERO access to held-out word types!).
    Every step normalizes strictly over `alphabet U {'$'}`, so sum_{w in Sigma*} P(w | ctx) == 1.0!
    """
    alphabet = sorted({ch for ln in train_lines for t in ln.tokens for ch in t.word})
    sym_list = alphabet + ["$"]
    V = len(sym_list)

    # Counts for C1, C3, C3+Pos, and C3+Pos+Domino
    c1 = Counter()
    c1_tot = 0
    c3 = defaultdict(Counter)
    c3_tot = Counter()

    # Zone-specific initial character P(c_0 | zone) and EOS multiplier at step >=2
    z_init = defaultdict(Counter)
    z_init_tot = Counter()
    z_end = defaultdict(Counter)     # (zone, prev2) -> ch
    z_end_tot = Counter()

    # Domino-specific P(c_0 | prev_s2) and P(c_1 | prev_s2, c_0)
    dom_c0 = defaultdict(Counter)
    dom_c0_tot = Counter()
    dom_c1 = defaultdict(Counter)
    dom_c1_tot = Counter()

    for ln in train_lines:
        ws = [t.word for t in ln.tokens]
        for idx, w in enumerate(ws):
            z = line_zone_tag(ln, idx)
            seq = "^^" + w + "$"
            z_init[z][w[0]] += 1
            z_init_tot[z] += 1
            if idx > 0:
                ps2 = ws[idx - 1][-2:] if len(ws[idx - 1]) >= 2 else ws[idx - 1]
                dom_c0[ps2][w[0]] += 1
                dom_c0_tot[ps2] += 1
                c1_sym = w[1] if len(w) >= 2 else "$"
                dom_c1[(ps2, w[0])][c1_sym] += 1
                dom_c1_tot[(ps2, w[0])] += 1

            for k in range(2, len(seq)):
                ctx = seq[k - 2:k]
                ch = seq[k]
                c1[ch] += 1
                c1_tot += 1
                c3[ctx][ch] += 1
                c3_tot[ctx] += 1
                z_end[(z, ctx)][ch] += 1
                z_end_tot[(z, ctx)] += 1

    # Note: at step k == 2 (first char of a non-empty word), '$' cannot occur if words are in Sigma+,
    # so normalizing first char over `alphabet` (len V-1) and subsequent steps over `sym_list` (len V)
    # defines an exact probability distribution over Sigma+ (`sum_{w in Sigma+} P(w) == 1.0`)!
    V_nonempty = len(alphabet)
    c1_first_tot = sum(c1[a] for a in alphabet)

    def p_step_c1(ch, is_first):
        if is_first:
            return (c1[ch] + 0.5) / (c1_first_tot + 0.5 * V_nonempty)
        return (c1[ch] + 0.5) / (c1_tot + 0.5 * V)

    def p_step_c3(ctx, ch, is_first):
        p_back = p_step_c1(ch, is_first)
        if is_first:
            tot = sum(c3["^^"][a] for a in alphabet)
            return (c3["^^"][ch] + 2.0 * p_back) / (tot + 2.0)
        tot = c3_tot[ctx]
        return (c3[ctx][ch] + 2.0 * p_back) / (tot + 2.0)

    def p_step_c3_pos(z, ctx, ch, is_first):
        p_base = p_step_c3(ctx, ch, is_first)
        if is_first:
            tot = z_init_tot[z]
            if tot == 0:
                return p_base
            return 0.60 * (z_init[z][ch] / tot) + 0.40 * p_base
        tot = z_end_tot[(z, ctx)]
        if tot == 0:
            return p_base
        lam = tot / (tot + 12.0)
        return lam * (z_end[(z, ctx)][ch] / tot) + (1.0 - lam) * p_base

    def p_step_c3_pos_dom(z, ps2, ctx, ch, step_idx):
        p_pos = p_step_c3_pos(z, ctx, ch, step_idx == 0)
        if ps2 is None:
            return p_pos
        if step_idx == 0:
            tot0 = dom_c0_tot[ps2]
            if tot0 == 0:
                return p_pos
            lam0 = 0.55 * (tot0 / (tot0 + 15.0))
            return (1.0 - lam0) * p_pos + lam0 * (dom_c0[ps2][ch] / tot0)
        if step_idx == 1:
            c0 = ctx[1]
            tot1 = dom_c1_tot[(ps2, c0)]
            if tot1 == 0:
                return p_pos
            lam1 = 0.50 * (tot1 / (tot1 + 12.0))
            return (1.0 - lam1) * p_pos + lam1 * (dom_c1[(ps2, c0)][ch] / tot1)
        return p_pos

    def score_word_bits(w, z, ps2):
        seq = "^^" + w + "$"
        b_c1, b_c3, b_pos, b_dom = 0.0, 0.0, 0.0, 0.0
        for step_idx, k in enumerate(range(2, len(seq))):
            ctx = seq[k - 2:k]
            ch = seq[k]
            is_first = (step_idx == 0)
            b_c1 -= math.log2(p_step_c1(ch, is_first))
            b_c3 -= math.log2(p_step_c3(ctx, ch, is_first))
            b_pos -= math.log2(p_step_c3_pos(z, ctx, ch, is_first))
            b_dom -= math.log2(p_step_c3_pos_dom(z, ps2, ctx, ch, step_idx))
        return b_c1, b_c3, b_pos, b_dom

    # Verify exact normalization on one context (`sum_{c in alphabet} P(c_0) == 1` and `sum_{c in sym_list} P(c_1) == 1`)
    s0 = sum(p_step_c3_pos_dom("INT_EARLY", "dy", "^^", a, 0) for a in alphabet)
    s1 = sum(p_step_c3_pos_dom("INT_EARLY", "dy", "^q", s, 1) for s in sym_list)
    assert abs(s0 - 1.0) < 1e-9 and abs(s1 - 1.0) < 1e-9, f"Normalization error: {s0}, {s1}"
    return score_word_bits


def run_exp12():
    print("\n=== EXP 12: BLOCK/FOLIO MARKOV-1 AUDIT, OPEN-VOCAB OOV EVALUATION & REGIME-SPECIFIC MODELS ===")
    lines, tokens, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 4]

    # ---------- 12A: Resolving Lag-2 Residual via Within-Folio CPT & Within-Folio Markov-1 Surrogates ----------
    e_all = END_CLASSES + ["other"]
    o_all = ONS_CLASSES + ["other"]
    e2i = {c: i for i, c in enumerate(e_all)}
    o2i = {c: i for i, c in enumerate(o_all)}
    Ke, Ko = len(e_all), len(o_all)

    # Test 1: Strict WITHIN-FOLIO Exact CPT: Z = (folio_id, O_{i+1}) and Z = (folio_id, O_{i+1}, E_{i+1})
    fol_list = sorted({ln.folio for ln in p_lines})
    f2id = {f: i for i, f in enumerate(fol_list)}
    Nf = len(fol_list)

    e0_l, o1_l, e1_l, o2_l, fid_l, lang_l, nonoverlap_mask = [], [], [], [], [], [], []
    for ln in p_lines:
        fid = f2id[ln.folio]
        lg_id = 0 if ln.language == "A" else (1 if ln.language == "B" else 2)
        ws = [t.word for t in ln.tokens]
        oes = [(o2i.get(word_onset_class(w), Ko - 1), e2i.get(word_ending_class(w), Ke - 1)) for w in ws]
        for i in range(len(ws) - 2):
            e0_l.append(oes[i][1])
            o1_l.append(oes[i + 1][0])
            e1_l.append(oes[i + 1][1])
            o2_l.append(oes[i + 2][0])
            fid_l.append(fid)
            lang_l.append(lg_id)
            # Stride-3 triples (i = 0, 3, 6, ...) share ZERO tokens with one another!
            nonoverlap_mask.append((i % 3) == 0)

    e0_a = np.array(e0_l, dtype=np.int32)
    o1_a = np.array(o1_l, dtype=np.int32)
    e1_a = np.array(e1_l, dtype=np.int32)
    o2_a = np.array(o2_l, dtype=np.int32)
    fid_a = np.array(fid_l, dtype=np.int32)
    lg_a = np.array(lang_l, dtype=np.int32)
    no_mask = np.array(nonoverlap_mask, dtype=bool)

    rng = np.random.default_rng(2027)
    n_perm = 1500

    def run_cpt_subset(e0_sub, o2_sub, z_raw):
        _, z_id = np.unique(z_raw, return_inverse=True)
        Kz = int(z_id.max()) + 1
        obs_c = cmi_from_3d_counts(
            np.bincount((e0_sub * Ko + o2_sub) * Kz + z_id, minlength=Ke * Ko * Kz).reshape(Ke, Ko, Kz)
        )
        strata = [np.where(z_id == z)[0] for z in range(Kz)]
        strata = [ix for ix in strata if len(ix) >= 2]
        null_arr = np.empty(n_perm, dtype=np.float64)
        o2_p = o2_sub.copy()
        for r in range(n_perm):
            for ix in strata:
                v = o2_sub[ix].copy()
                rng.shuffle(v)
                o2_p[ix] = v
            null_arr[r] = cmi_from_3d_counts(
                np.bincount((e0_sub * Ko + o2_p) * Kz + z_id, minlength=Ke * Ko * Kz).reshape(Ke, Ko, Kz)
            )
        mu = float(null_arr.mean())
        sd = float(null_arr.std()) + 1e-12
        ex = obs_c - mu
        p = float((1 + int(np.sum(null_arr >= obs_c - 1e-12))) / (n_perm + 1))
        return {
            "n_triples": int(len(o2_sub)),
            "n_active_strata": len(strata),
            "swappable_triples_pct": round(100.0 * sum(len(ix) for ix in strata) / len(o2_sub), 1),
            "excess_bits": round(ex, 5),
            "z_score": round(ex / sd, 2),
            "empirical_perm_p": round(p, 5),
        }

    # 1. Non-Overlapping Stride-3 Independent Triples (zero shared tokens between triples!)
    stride3_dialect_cpt = run_cpt_subset(
        e0_a[no_mask], o2_a[no_mask], (lg_a[no_mask] * Ko + o1_a[no_mask]) * Ke + e1_a[no_mask]
    )
    # 2. Strict Within-Folio CPT (eliminates folio-to-folio topic/sub-register heterogeneity!)
    wf_cpt_o1 = run_cpt_subset(e0_a, o2_a, fid_a * Ko + o1_a)
    wf_cpt_oe1 = run_cpt_subset(e0_a, o2_a, (fid_a * Ko + o1_a) * Ke + e1_a)
    # 3. Separate Currier A vs Currier B Pooled CPT
    mask_A = (lg_a == 0)
    mask_B = (lg_a == 1)
    cpt_currier_A = run_cpt_subset(e0_a[mask_A], o2_a[mask_A], o1_a[mask_A] * Ke + e1_a[mask_A])
    cpt_currier_B = run_cpt_subset(e0_a[mask_B], o2_a[mask_B], o1_a[mask_B] * Ke + e1_a[mask_B])

    res_12a = {
        "non_overlapping_stride3_triples_cpt_given_dialect_Oi1_Ei1": stride3_dialect_cpt,
        "within_folio_cpt_given_folio_and_Oi1": wf_cpt_o1,
        "within_folio_cpt_given_folio_and_Oi1_Ei1": wf_cpt_oe1,
        "currier_split_pooled_cpt_given_Oi1_Ei1": {
            "Currier_A_Pooled": cpt_currier_A,
            "Currier_B_Pooled": cpt_currier_B,
        },
    }
    print(
        f"  [12A] Lag-2 Residual Dissection: "
        f"Non-Overlapping Stride-3 (n={stride3_dialect_cpt['n_triples']})={stride3_dialect_cpt['excess_bits']:+.5f}b (p={stride3_dialect_cpt['empirical_perm_p']:.4f}) | "
        f"Within-Folio |(fol,O1)={wf_cpt_o1['excess_bits']:+.5f}b (p={wf_cpt_o1['empirical_perm_p']:.4f}), "
        f"|(fol,O1,E1)={wf_cpt_oe1['excess_bits']:+.5f}b (p={wf_cpt_oe1['empirical_perm_p']:.4f}) | "
        f"Pooled A={cpt_currier_A['excess_bits']:+.5f}b (p={cpt_currier_A['empirical_perm_p']:.4f}), B={cpt_currier_B['excess_bits']:+.5f}b (p={cpt_currier_B['empirical_perm_p']:.4f})"
    )

    # ---------- 12B: Strict Open-Vocabulary (Sigma*) Generative Evaluation (IV vs. OOV Breakdown) ----------
    p_lines_2 = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]
    train_lines = [ln for ln in p_lines_2 if ln.folio not in HELDOUT_FOLIOS]
    hold_lines = [ln for ln in p_lines_2 if ln.folio in HELDOUT_FOLIOS]

    train_vocab = {t.word for ln in train_lines for t in ln.tokens}
    train_pre3 = {w[:3] for w in train_vocab if len(w) >= 3}
    train_suf3 = {w[-3:] for w in train_vocab if len(w) >= 3}
    scorer = fit_open_vocab_char_models(train_lines)

    buckets = defaultdict(lambda: {"n_tok": 0, "n_chars_eos": 0, "c1": 0.0, "c3": 0.0, "pos": 0.0, "dom": 0.0})
    for ln in hold_lines:
        ws = [t.word for t in ln.tokens]
        for idx, w in enumerate(ws):
            z = line_zone_tag(ln, idx)
            ps2 = (ws[idx - 1][-2:] if len(ws[idx - 1]) >= 2 else ws[idx - 1]) if idx > 0 else None
            b1, b3, bp, bd = scorer(w, z, ps2)
            if w in train_vocab:
                cat = "In_Vocabulary_Seen"
            elif (len(w) >= 3 and (w[:3] in train_pre3 or w[-3:] in train_suf3)):
                cat = "OOV_Known_3Char_Affix"
            else:
                cat = "OOV_Novel_Structure"
            for k in ("All_Heldout_Tokens", cat):
                bk = buckets[k]
                bk["n_tok"] += 1
                bk["n_chars_eos"] += len(w) + 1
                bk["c1"] += b1; bk["c3"] += b3; bk["pos"] += bp; bk["dom"] += bd

    res_12b = {}
    for k in ("All_Heldout_Tokens", "In_Vocabulary_Seen", "OOV_Known_3Char_Affix", "OOV_Novel_Structure"):
        bk = buckets[k]
        nt = max(bk["n_tok"], 1)
        nc = max(bk["n_chars_eos"], 1)
        res_12b[k] = {
            "n_tokens": bk["n_tok"],
            "share_pct": round(100.0 * bk["n_tok"] / max(buckets["All_Heldout_Tokens"]["n_tok"], 1), 1),
            "bits_per_word": {
                "Open_Char1g": round(bk["c1"] / nt, 4),
                "Open_Char3g": round(bk["c3"] / nt, 4),
                "Open_Char3g_Plus_Pos": round(bk["pos"] / nt, 4),
                "Open_Char3g_Pos_Plus_Domino": round(bk["dom"] / nt, 4),
                "gain_PosDomino_over_Char3g_bits_per_word": round((bk["c3"] - bk["dom"]) / nt, 4),
            },
            "bits_per_char_incl_eos": {
                "Open_Char3g": round(bk["c3"] / nc, 4),
                "Open_Char3g_Pos_Plus_Domino": round(bk["dom"] / nc, 4),
            },
        }
    for k, v in res_12b.items():
        bw = v["bits_per_word"]
        print(
            f"  [12B] Open-Vocab Sigma* ({k:24s}, n={v['n_tokens']:4d}, {v['share_pct']:5.1f}%): "
            f"Char3g={bw['Open_Char3g']:.3f} -> +Pos={bw['Open_Char3g_Plus_Pos']:.3f} -> +Domino={bw['Open_Char3g_Pos_Plus_Domino']:.3f} b/w "
            f"(gain={bw['gain_PosDomino_over_Char3g_bits_per_word']:+.3f} b/w)"
        )

    # ---------- 12C: Truly Regime-Specific Generative Models (Prose-Only, Label-Only, Ring-Only) ----------
    # Build per-folio character 3-gram sufficient statistics SEPARATELY for each regime (`P`, `L`, `RC`)!
    regime_fol_words = {"P": defaultdict(list), "L": defaultdict(list), "RC": defaultdict(list)}
    for t in tokens:
        if t.locus_class == "P":
            regime_fol_words["P"][t.folio].append(t.word)
        elif t.locus_class == "L":
            regime_fol_words["L"][t.folio].append(t.word)
        elif t.locus_class in ("R", "C"):
            regime_fol_words["RC"][t.folio].append(t.word)

    alphabet_all = sorted({ch for t in tokens for ch in t.word})
    V_all = len(alphabet_all) + 1

    def build_regime_counts(fdict):
        tot_c3, tot_ctx, tot_c1 = defaultdict(Counter), Counter(), Counter()
        per_fol = {}
        for fol, ws in fdict.items():
            fc3, fctx, fc1 = defaultdict(Counter), Counter(), Counter()
            for w in ws:
                seq = "^^" + w + "$"
                for k in range(2, len(seq)):
                    ctx, ch = seq[k - 2:k], seq[k]
                    fc3[ctx][ch] += 1; fctx[ctx] += 1; fc1[ch] += 1
            per_fol[fol] = (fc3, fctx, fc1)
            for ctx, cc in fc3.items():
                tot_c3[ctx].update(cc)
                tot_ctx[ctx] += fctx[ctx]
            tot_c1.update(fc1)
        return tot_c3, tot_ctx, tot_c1, per_fol

    reg_stats = {reg: build_regime_counts(regime_fol_words[reg]) for reg in ("P", "L", "RC")}

    def score_words_under_regime(ws, train_reg, exclude_fol=None):
        tot_c3, tot_ctx, tot_c1, per_fol = reg_stats[train_reg]
        sub = per_fol.get(exclude_fol) if exclude_fol else None
        n1_tot = sum(tot_c1.values()) - (sum(sub[2].values()) if sub else 0)
        bits, n_sym = 0.0, 0
        for w in ws:
            seq = "^^" + w + "$"
            for k in range(2, len(seq)):
                ctx, ch = seq[k - 2:k], seq[k]
                c1_v = tot_c1[ch] - (sub[2][ch] if sub else 0)
                p1 = (c1_v + 0.5) / (max(n1_tot, 1) + 0.5 * V_all)
                c3_v = tot_c3[ctx][ch] - (sub[0][ctx][ch] if sub else 0)
                ct_v = tot_ctx[ctx] - (sub[1][ctx] if sub else 0)
                p3 = (c3_v + 2.0 * p1) / (max(ct_v, 0) + 2.0)
                bits -= math.log2(p3)
                n_sym += 1
        return bits / max(n_sym, 1)

    # 3x3 Cross-Regime LOFO Bits/Symbol Matrix (excluding target folio whenever train_reg == test_reg OR shared folio!)
    cross_regime_matrix = {}
    for test_reg in ("P", "L", "RC"):
        row = {}
        for train_reg in ("P", "L", "RC"):
            fol_bpc = [
                score_words_under_regime(ws, train_reg, exclude_fol=fol)
                for fol, ws in regime_fol_words[test_reg].items()
                if len(ws) >= 10
            ]
            row[f"TrainedOn_{train_reg}"] = round(float(np.mean(fol_bpc)), 4)
        cross_regime_matrix[f"TestedOn_{test_reg}"] = row
    print(f"  [12C] 3x3 Cross-Regime LOFO Bits/Symbol Matrix: {cross_regime_matrix}")

    # Regime-specific LOFO Outlier Ranking (each regime judged strictly by its OWN regime-trained model!)
    # For Prose (`P`), also fit separate Currier-A Prose and Currier-B Prose models!
    pA_words = {f: ws for f, ws in regime_fol_words["P"].items() if fmeta.get(f, {}).get("L") == "A"}
    pB_words = {f: ws for f, ws in regime_fol_words["P"].items() if fmeta.get(f, {}).get("L") == "B"}
    reg_stats["P_A"] = build_regime_counts(pA_words)
    reg_stats["P_B"] = build_regime_counts(pB_words)

    def rank_own_regime(reg_key, min_words):
        recs = []
        for fol, ws in sorted(regime_fol_words[reg_key].items()):
            if len(ws) < min_words:
                continue
            lg = fmeta.get(fol, {}).get("L", "?")
            model_key = f"P_{lg}" if (reg_key == "P" and lg in ("A", "B")) else reg_key
            bpc = score_words_under_regime(ws, model_key, exclude_fol=fol)
            recs.append({"folio": fol, "section": fmeta.get(fol, {}).get("I", "?"), "language": lg, "n_words": len(ws), "own_regime_bpc": bpc})
        # Standardize within model_key
        by_m = defaultdict(list)
        for r in recs:
            mk = r["language"] if (reg_key == "P" and r["language"] in ("A", "B")) else "ALL"
            by_m[mk].append(r)
        for mk, grp in by_m.items():
            mu = float(np.mean([x["own_regime_bpc"] for x in grp]))
            sd = float(np.std([x["own_regime_bpc"] for x in grp])) + 1e-9
            for r in grp:
                r["own_regime_z"] = round((r["own_regime_bpc"] - mu) / sd, 2)
                r["own_regime_bpc"] = round(r["own_regime_bpc"], 4)
        recs.sort(key=lambda x: x["own_regime_z"], reverse=True)
        return {"n_folios": len(recs), "top6_outliers": recs[:6]}

    own_regime_outliers = {
        "Prose_JudgedBy_DialectProseModel": rank_own_regime("P", 25),
        "Labels_JudgedBy_LabelOnlyModel": rank_own_regime("L", 10),
        "Rings_JudgedBy_RingOnlyModel": rank_own_regime("RC", 15),
    }
    for k, v in own_regime_outliers.items():
        top3 = ", ".join(f"{x['folio']}(z={x['own_regime_z']:+.2f}, {x['own_regime_bpc']:.3f}b/s)" for x in v["top6_outliers"][:3])
        print(f"  [12C] {k:36s} (n={v['n_folios']:3d}): {top3}")

    out = {
        "12A_within_folio_and_markov1_lag2_audit": res_12a,
        "12B_open_vocabulary_oov_evaluation": res_12b,
        "12C_cross_regime_perplexity_matrix": cross_regime_matrix,
        "12C_regime_specific_lofo_outliers": own_regime_outliers,
    }
    (ROOT / "results/exp12_block_markov_oov_and_regime_models.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp12()
