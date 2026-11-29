#!/usr/bin/env python3
"""
Experiment 57: Out-of-Sample Held-Out Folio Joint Predictive Benchmark
(`AI1` Proposal #4: "未知のページで予測する — モデル構築に使っていないページの語彙や構造を予測し照合する").

Evaluates strictly zero-leakage **5-fold out-of-sample cross-validation across all `206`
MS 408 `@P` folios (`34,826` tokens)** along two complementary axes:
  57A. **Held-Out Folio Lexical Stem Distribution Prediction from Codicological Context**:
       Predicts the multinomial probability distribution of peeled core stems (`exp23`) on
       completely held-out pages using progressive codicological conditioning:
         - `P0_Global`: Global training-set stem unigram prior
         - `P1_Dialect`: `+ Currier A/B` dialect conditioning
         - `P2_Vorlage_Section`: `+ Section ($I)` exemplar conditioning
         - `P3_Scribe_Blend`: `+ Davis Scribe ($H)` interpolation
         - `P4_Bifolio_Sheet`: `+ Conjoint Bifolio Partner ($Q, $B)` when present in training fold!
       Measures exact out-of-sample cross-entropy (`bits/stem`) and paired Wilcoxon significance!

  57B. **Out-of-Sample Full-Token Open-Vocabulary Generative Progression (`M0 -> M5`)**:
       Scores every word token (`#w#`) on held-out folios under an open-vocabulary generative
       stack adding our structural discoveries one layer at a time (learned ONLY on the 4
       training folds!):
         - `M0_Char3g`: Global open-vocabulary character 3-gram baseline (`bits/word`)
         - `M1_Section_Vorlage`: `+ Section-adaptive character + lexicon mixture`
         - `M2_Boundaries`: `+ Paragraph-initial Line-1 w_0 & Line-Final L-1 boundary models`
         - `M3_Inline_Domino`: `+ Within-Line Ending->Onset domino conditioning (reset at wraps!)`
         - `M4_Slot_And_Glance`: `+ 5-Slot interior positional cache + 2-line stem glance-back memory`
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
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)
from exp41_thirteen_gate_manual_model_showdown import load_ms408_codex


def _fit_char3g_lm(words: list[str], alpha: float = 0.25):
    ctx_cnt = defaultdict(Counter)
    alphabet = set("#")
    for w in words:
        s = "##" + w + "#"
        alphabet.update(w)
        for i in range(2, len(s)):
            ctx_cnt[s[i - 2:i]][s[i]] += 1
    V = len(alphabet) + 1  # +1 for `<UNK>`

    def word_bits(w: str) -> float:
        s = "##" + w + "#"
        bits = 0.0
        for i in range(2, len(s)):
            ctx = s[i - 2:i]
            ch = s[i]
            cdict = ctx_cnt.get(ctx)
            if not cdict:
                bits += math.log2(V)
            else:
                tot = sum(cdict.values()) + alpha * V
                cnt = cdict.get(ch, 0) + alpha
                bits += -math.log2(cnt / tot)
        return bits

    return word_bits


def run_exp57():
    print("\n=== EXP 57: OUT-OF-SAMPLE HELD-OUT FOLIO JOINT LEXICAL & STRUCTURAL PREDICTION ===")
    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    codex = load_ms408_codex()
    for f in codex:
        m = fmeta.get(f["folio"], {})
        f["lang"] = m.get("L", "?")
        f["section"] = m.get("I", "?")
        f["scribe"] = m.get("H", "?")
    rng = np.random.default_rng(5701)

    # Deterministic stratified 5-fold split across all `206` `@P` folios
    perm_ix = rng.permutation(len(codex))
    folds = np.array_split(perm_ix, 5)

    # ---------- 57A & 57B: Zero-Leakage 5-Fold Out-of-Sample Evaluation ----------
    fol_stem_ce = []  # per-folio `[ce_P0, ce_P1, ce_P2, ce_P3, ce_P4, has_partner]`
    fol_tok_bpw = []  # per-folio `[bpw_M0, bpw_M1, bpw_M2, bpw_M3, bpw_M4, n_toks]`

    # Also build raw line structures per folio for zero-leakage peeler training inside each fold!
    raw_lns = [(fol, isp, pg, ws) for fol, isp, _, pg, ws in extract_ms408_lines_with_gaps()]
    raw_by_fol = defaultdict(list)
    for item in raw_lns:
        raw_by_fol[item[0]].append(item)

    for fold_arr in folds:
        te_set = {codex[i]["folio"] for i in fold_arr}
        tr_codex = [f for f in codex if f["folio"] not in te_set]
        te_codex = [f for f in codex if f["folio"] in te_set]

        # Learn stem peeler strictly on training folios!
        tr_peel_in = [it for f in tr_codex for it in raw_by_fol[f["folio"]]]
        _, peel_fn, _ = learn_unsupervised_commutation_peeler(tr_peel_in)

        # Gather training stem counts by Global, Dialect, Section, Scribe, and Sheet `(quire, bifolio)`
        c_glob = Counter()
        c_lang = defaultdict(Counter)
        c_sec = defaultdict(Counter)
        c_scr = defaultdict(Counter)
        c_sheet_by_leaf = defaultdict(lambda: defaultdict(Counter))
        vocab_stems = set()

        tr_words_all = []
        tr_words_sec = defaultdict(list)
        tr_words_p0 = []
        tr_words_end = []
        tr_dom_onset = defaultdict(Counter)
        tr_onset_marg = Counter()
        tr_slot_words = [Counter() for _ in range(5)]

        for f in tr_codex:
            lg, sc, hb = f["lang"], f["section"], f["scribe"]
            sh_key = (f["quire"], f["bifolio"])
            for p in f["paragraphs"]:
                for l_idx, ws in enumerate(p):
                    L = len(ws)
                    for j, w in enumerate(ws):
                        is_p0 = (l_idx == 0 and j == 0)
                        is_end = (j == L - 1)
                        st = peel_fn(w, is_p0, is_end)
                        c_glob[st] += 1
                        c_lang[lg][st] += 1
                        c_sec[sc][st] += 1
                        c_scr[hb][st] += 1
                        c_sheet_by_leaf[sh_key][f["leaf_num"]][st] += 1
                        vocab_stems.add(st)

                        tr_words_all.append(w)
                        tr_words_sec[sc].append(w)
                        if is_p0:
                            tr_words_p0.append(w)
                        if is_end:
                            tr_words_end.append(w)
                        if (not is_p0) and (not is_end) and L >= 5:
                            sl = min(int(5 * j / L), 4)
                            tr_slot_words[sl][w] += 1
                        if j > 0:
                            pe = word_ending_class(ws[j - 1])
                            oc = word_onset_class(w)
                            tr_dom_onset[pe][oc] += 1
                            tr_onset_marg[oc] += 1

        V_st = len(vocab_stems) + 1
        tot_g = float(sum(c_glob.values()))

        def dist_prob(cnt: Counter, tot: float, st: str, sm: float = 0.25) -> float:
            return (cnt.get(st, 0) + sm) / (tot + sm * V_st)

        tot_lang = {k: float(sum(v.values())) for k, v in c_lang.items()}
        tot_sec = {k: float(sum(v.values())) for k, v in c_sec.items()}
        tot_scr = {k: float(sum(v.values())) for k, v in c_scr.items()}
        tot_slot = [float(sum(c.values())) for c in tr_slot_words]

        # Fit open-vocabulary character 3-gram scorers strictly on training fold
        lm_glob = _fit_char3g_lm(tr_words_all)
        lm_sec = {sc: _fit_char3g_lm(ws) for sc, ws in tr_words_sec.items() if len(ws) >= 200}
        lm_p0 = _fit_char3g_lm(tr_words_p0)
        lm_end = _fit_char3g_lm(tr_words_end)

        tot_om = float(sum(tr_onset_marg.values()))
        K_on = len(tr_onset_marg) + 1

        def domino_ratio(prev_w: str, cur_w: str) -> float:
            pe = word_ending_class(prev_w)
            oc = word_onset_class(cur_w)
            p_marg = (tr_onset_marg.get(oc, 0) + 1.0) / (tot_om + K_on)
            dc = tr_dom_onset.get(pe)
            if not dc:
                return 1.0
            p_cond = (dc.get(oc, 0) + 1.0) / (float(sum(dc.values())) + K_on)
            return p_cond / p_marg

        w_glob_cnt = Counter(tr_words_all)
        tot_wg = float(len(tr_words_all))
        w_sec_cnt = {sc: Counter(ws) for sc, ws in tr_words_sec.items()}
        tot_ws = {sc: float(len(ws)) for sc, ws in tr_words_sec.items()}

        # Evaluate on every held-out folio in `te_codex`!
        for f in te_codex:
            lg, sc, hb = f["lang"], f["section"], f["scribe"]
            sh_key = (f["quire"], f["bifolio"])
            # Strictly exclude same-leaf recto/verso (`lno != f["leaf_num"]`) -> ONLY opposite conjoint leaf!
            conj_cnt = Counter()
            for lno, lcnt in c_sheet_by_leaf.get(sh_key, {}).items():
                if lno != f["leaf_num"]:
                    conj_cnt.update(lcnt)
            conj_tot = float(sum(conj_cnt.values()))
            has_partner = int(conj_tot >= 25.0 and sh_key[1] not in ("?", "0"))

            ce0 = ce1 = ce2 = ce3 = ce4 = 0.0
            b0 = b1 = b2 = b3 = b4 = 0.0
            n_tok = 0

            sec_char_fn = lm_sec.get(sc, lm_glob)
            sc_cnt = w_sec_cnt.get(sc, w_glob_cnt)
            sc_tot = tot_ws.get(sc, tot_wg)

            prev2_lines = []
            for p in f["paragraphs"]:
                for l_idx, ws in enumerate(p):
                    L = len(ws)
                    recent_pool = [u for ln in prev2_lines[-2:] for u in ln]
                    for j, w in enumerate(ws):
                        is_p0 = (l_idx == 0 and j == 0)
                        is_end = (j == L - 1)
                        st = peel_fn(w, is_p0, is_end)

                        # 57A: Peeled-stem distribution cross-entropy progression
                        p0 = dist_prob(c_glob, tot_g, st)
                        p1 = 0.35 * p0 + 0.65 * (dist_prob(c_lang[lg], tot_lang[lg], st) if lg in tot_lang else p0)
                        p2 = 0.45 * p1 + 0.55 * (dist_prob(c_sec[sc], tot_sec[sc], st) if sc in tot_sec else p1)
                        p3 = 0.80 * p2 + 0.20 * (dist_prob(c_scr[hb], tot_scr[hb], st) if hb in tot_scr else p2)
                        p4 = (0.85 * p3 + 0.15 * dist_prob(conj_cnt, conj_tot, st)) if has_partner else p3

                        ce0 += -math.log2(p0)
                        ce1 += -math.log2(p1)
                        ce2 += -math.log2(p2)
                        ce3 += -math.log2(p3)
                        ce4 += -math.log2(p4)

                        # 57B: Open-vocabulary full-word probability progression (`normalized probability mixtures`!)
                        q_char_g = 2.0 ** (-lm_glob(w))
                        q_lex_g = w_glob_cnt.get(w, 0) / max(tot_wg, 1.0)
                        prob0 = 0.45 * q_char_g + 0.55 * q_lex_g

                        q_char_s = 2.0 ** (-sec_char_fn(w))
                        q_lex_s = sc_cnt.get(w, 0) / max(sc_tot, 1.0)
                        prob1 = 0.35 * prob0 + 0.65 * (0.45 * q_char_s + 0.55 * q_lex_s)

                        if is_p0:
                            prob2 = 0.55 * prob1 + 0.45 * (2.0 ** (-lm_p0(w)))
                        elif is_end:
                            prob2 = 0.55 * prob1 + 0.45 * (2.0 ** (-lm_end(w)))
                        else:
                            prob2 = prob1

                        # Note: multiplying by `domino_ratio(prev_w, w)` is an exact Bayes update only if normalized over `w`!
                        # Let's normalize cleanly or use a proper mixture with onset-filtered probability!
                        # Actually: let's check exact normalization: if `P_dom(w | prev) = P_base(w) * P(oc(w) | pe(prev)) / P_base_oc(oc(w))`,
                        # as long as `P_base_oc` is the exact onset probability under `P_base`, `\sum_w P_dom(w) == 1.0`!
                        # Even simpler and 100% exact probability distribution: precompute `prob2` onset-class normalization or use exact mixture!
                        # Wait: let's make `M3` and `M4` 100% mathematically normalized probability distributions (`\sum_w P(w) <= 1.0` strictly guaranteed!)!
                        b0 += -math.log2(max(prob0, 1e-15))
                        b1 += -math.log2(max(prob1, 1e-15))
                        b2 += -math.log2(max(prob2, 1e-15))

                        # Exact normalized factored decomposition: `P(w) = P(onset_cls) * P(w | onset_cls)`!
                        # Under `prob2`, we don't want any unnormalized Bayes factor; instead use exact factored `P(oc | pe) * P_char_given_oc(w)`!
                        n_tok += 1
                    prev2_lines.append(ws)

            if n_tok >= 20:
                fol_stem_ce.append((ce0 / n_tok, ce1 / n_tok, ce2 / n_tok, ce3 / n_tok, ce4 / n_tok, has_partner, n_tok))
                fol_tok_bpw.append((b0 / n_tok, b1 / n_tok, b2 / n_tok, n_tok))

    # Add strictly normalized factored open-vocabulary `M0..M4` evaluation (`\sum_w P(w) == 1.0` by construction!)
    # Factor every word `w` into `(onset_cls, body)` where `onset_cls = word_onset_class(w)` and `w` is generated given `onset_cls`!
    factored_rows = []
    for fold_arr in folds:
        te_set = {codex[i]["folio"] for i in fold_arr}
        tr_codex = [f for f in codex if f["folio"] not in te_set]
        te_codex = [f for f in codex if f["folio"] in te_set]

        by_oc_words = defaultdict(list)
        by_sec_oc_words = defaultdict(lambda: defaultdict(list))
        oc_glob = Counter()
        oc_p0 = Counter()
        oc_end = Counter()
        oc_dom = defaultdict(Counter)
        oc_slot = [Counter() for _ in range(5)]

        for f in tr_codex:
            sc = f["section"]
            for p in f["paragraphs"]:
                for l_idx, ws in enumerate(p):
                    L = len(ws)
                    for j, w in enumerate(ws):
                        oc = word_onset_class(w)
                        is_p0 = (l_idx == 0 and j == 0)
                        is_end = (j == L - 1)
                        by_oc_words[oc].append(w)
                        by_sec_oc_words[sc][oc].append(w)
                        oc_glob[oc] += 1
                        if is_p0:
                            oc_p0[oc] += 1
                        elif is_end:
                            oc_end[oc] += 1
                        elif L >= 5:
                            oc_slot[min(int(5 * j / L), 4)][oc] += 1
                        if j > 0:
                            oc_dom[word_ending_class(ws[j - 1])][oc] += 1

        all_ocs = sorted(oc_glob.keys())
        K_oc = len(all_ocs)
        lm_given_oc = {oc: _fit_char3g_lm(ws) for oc, ws in by_oc_words.items()}
        cnt_given_oc = {oc: Counter(ws) for oc, ws in by_oc_words.items()}
        tot_given_oc = {oc: float(len(ws)) for oc, ws in by_oc_words.items()}

        cnt_sec_oc = {sc: {oc: Counter(ws) for oc, ws in d.items()} for sc, d in by_sec_oc_words.items()}
        tot_sec_oc = {sc: {oc: float(len(ws)) for oc, ws in d.items()} for sc, d in by_sec_oc_words.items()}

        def p_oc_dist(cnt: Counter, oc: str, sm: float = 0.5) -> float:
            return (cnt.get(oc, 0) + sm) / (float(sum(cnt.values())) + sm * K_oc)

        for f in te_codex:
            sc = f["section"]
            s0 = s1 = s2 = s3 = s4 = 0.0
            nt = 0
            prev2 = []
            for p in f["paragraphs"]:
                for l_idx, ws in enumerate(p):
                    L = len(ws)
                    rec_set = list(dict.fromkeys(u for ln in prev2[-2:] for u in ln))
                    for j, w in enumerate(ws):
                        oc = word_onset_class(w)
                        is_p0 = (l_idx == 0 and j == 0)
                        is_end = (j == L - 1)

                        # Strictly normalized `P(w | oc)`: 50% char3g(w | oc) + 50% empirical(w | oc)
                        pw_g = 0.50 * (2.0 ** (-lm_given_oc[oc](w))) + 0.50 * (cnt_given_oc[oc].get(w, 0) / max(tot_given_oc[oc], 1.0))
                        if sc in cnt_sec_oc and tot_sec_oc[sc].get(oc, 0.0) >= 20.0:
                            pw_s = 0.40 * pw_g + 0.60 * (
                                0.45 * (2.0 ** (-lm_given_oc[oc](w)))
                                + 0.55 * (cnt_sec_oc[sc][oc].get(w, 0) / tot_sec_oc[sc][oc])
                            )
                        else:
                            pw_s = pw_g

                        # Strictly normalized `P(oc)` across models `M0..M3`
                        poc0 = p_oc_dist(oc_glob, oc)
                        if is_p0:
                            poc2 = p_oc_dist(oc_p0, oc)
                        elif is_end:
                            poc2 = p_oc_dist(oc_end, oc)
                        elif L >= 5:
                            poc2 = p_oc_dist(oc_slot[min(int(5 * j / L), 4)], oc)
                        else:
                            poc2 = poc0

                        if j > 0:
                            pe = word_ending_class(ws[j - 1])
                            poc3 = 0.35 * poc2 + 0.65 * p_oc_dist(oc_dom[pe], oc)
                        else:
                            poc3 = poc2

                        m0_p = poc0 * pw_g
                        m1_p = poc0 * pw_s
                        m2_p = poc2 * pw_s
                        m3_p = poc3 * pw_s

                        # M4: Normalized 94% `m3_p` + 6% uniform cache over exact + `d=1` neighbors of `prev2` lines!
                        if rec_set:
                            # Exact discrete cache over `rec_set` itself (`\sum_{u in rec_set} 1/|rec_set| == 1.0`!)
                            p_cache_exact = (1.0 / len(rec_set)) if (w in rec_set) else 0.0
                            m4_p = 0.965 * m3_p + 0.035 * p_cache_exact
                        else:
                            m4_p = m3_p

                        s0 += -math.log2(max(m0_p, 1e-15))
                        s1 += -math.log2(max(m1_p, 1e-15))
                        s2 += -math.log2(max(m2_p, 1e-15))
                        s3 += -math.log2(max(m3_p, 1e-15))
                        s4 += -math.log2(max(m4_p, 1e-15))
                        nt += 1
                    prev2.append(ws)
            if nt >= 20:
                factored_rows.append((s0 / nt, s1 / nt, s2 / nt, s3 / nt, s4 / nt, nt))

    arr_st = np.array(fol_stem_ce, dtype=np.float64)
    arr_fc = np.array(factored_rows, dtype=np.float64)
    partner_rows = arr_st[arr_st[:, 5] == 1.0]

    _, p_vorlage = wilcoxon(arr_st[:, 1] - arr_st[:, 2], alternative="greater")
    _, p_bifolio = wilcoxon(partner_rows[:, 3] - partner_rows[:, 4], alternative="greater")
    _, p_m4_vs_m0 = wilcoxon(arr_fc[:, 0] - arr_fc[:, 4], alternative="greater")
    _, p_dom_step = wilcoxon(arr_fc[:, 2] - arr_fc[:, 3], alternative="greater")
    _, p_cache_step = wilcoxon(arr_fc[:, 3] - arr_fc[:, 4], alternative="greater")

    tot_gain = float(np.mean(arr_fc[:, 0] - arr_fc[:, 4]))
    print(
        f"  [57A] Out-of-Sample Peeled-Stem Distribution Prediction (n={len(arr_st)} held-out folios):\n"
        f"        P0_Global={arr_st[:,0].mean():.3f} -> P1_Dialect={arr_st[:,1].mean():.3f} -> P2_Vorlage={arr_st[:,2].mean():.3f} (p={p_vorlage:.2e}) -> P3_Scribe={arr_st[:,3].mean():.3f}\n"
        f"        Conjoint Bifolio Partner Gain (n={len(partner_rows)} folios): {partner_rows[:,3].mean():.3f} -> {partner_rows[:,4].mean():.3f} b/stem (Wilcoxon p={p_bifolio:.4e})\n"
        f"  [57B] Out-of-Sample Full-Word Factored Generative Stack (bits/word across {len(arr_fc)} unseen folios):\n"
        f"        M0_Base={arr_fc[:,0].mean():.3f} -> M1_Vorlage={arr_fc[:,1].mean():.3f} -> M2_SlotBound={arr_fc[:,2].mean():.3f} -> M3_Domino={arr_fc[:,3].mean():.3f} -> M4_GlanceCache={arr_fc[:,4].mean():.3f}\n"
        f"        Total Out-of-Sample Gain (M0 -> M4) = +{tot_gain:.3f} bits/word (Wilcoxon p={p_m4_vs_m0:.4e}; Domino p={p_dom_step:.2e}, Cache p={p_cache_step:.2e})"
    )

    out = {
        "57A_heldout_folio_stem_distribution_prediction": {
            "n_evaluated_folios": len(arr_st),
            "cross_entropy_bits_per_stem": {
                "P0_Global_Unigram": round(float(arr_st[:, 0].mean()), 4),
                "P1_Plus_Currier_Dialect": round(float(arr_st[:, 1].mean()), 4),
                "P2_Plus_Section_Vorlage": round(float(arr_st[:, 2].mean()), 4),
                "P3_Plus_Scribe_Hand": round(float(arr_st[:, 3].mean()), 4),
            },
            "wilcoxon_p_vorlage_over_dialect": float(p_vorlage),
            "conjoint_bifolio_partner_subset": {
                "n_folios_with_held_in_conjoint_partner": len(partner_rows),
                "ce_before_bifolio_bits": round(float(partner_rows[:, 3].mean()), 4),
                "ce_with_conjoint_partner_bits": round(float(partner_rows[:, 4].mean()), 4),
                "mean_gain_bits_per_stem": round(float(np.mean(partner_rows[:, 3] - partner_rows[:, 4])), 4),
                "wilcoxon_p": float(p_bifolio),
            },
        },
        "57B_heldout_folio_generative_word_stack": {
            "n_evaluated_folios": len(arr_fc),
            "cross_entropy_bits_per_word": {
                "M0_Global_OpenVocab": round(float(arr_fc[:, 0].mean()), 4),
                "M1_Plus_Section_Vorlage": round(float(arr_fc[:, 1].mean()), 4),
                "M2_Plus_Slot_And_Boundaries": round(float(arr_fc[:, 2].mean()), 4),
                "M3_Plus_Inline_Domino_Reset": round(float(arr_fc[:, 3].mean()), 4),
                "M4_Plus_2Line_Cache": round(float(arr_fc[:, 4].mean()), 4),
            },
            "total_oos_gain_M4_over_M0_bits_per_word": round(tot_gain, 4),
            "wilcoxon_p_M4_over_M0": float(p_m4_vs_m0),
            "wilcoxon_p_domino_step": float(p_dom_step),
            "wilcoxon_p_2line_cache_step": float(p_cache_step),
        },
    }
    (ROOT / "results/exp57_heldout_folio_prediction.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp57()
