#!/usr/bin/env python3
"""
Experiment 15: Statistical Key-Table / Alphabet-Inventory / Acrostic Tests on Regime
Outliers (`f57v`, `f49v`, `f66r`) and Controlled Decomposition of `@L` vs. `@P` Asymmetry.

  15A. Quantitative Key-Table / Inventory Coverage & Periodicity Tests:
       Benchmarks `f57v` (`@R/@C` four-ring sequence) and `f49v` / `f66r` (`@L` vertical
       marginal symbol columns) against 2,000 exact-character-length-matched contiguous subsamples
       of running `@P` prose and standard `@L`/`@R` diagrams on:
         - Distinct character-type richness (alphabet coverage at matched length),
         - Unigram character entropy H1 & Pielou evenness J = H1 / log2(|Sigma|),
         - Single-character token share (`len(w) == 1`),
         - Exact lag-k token repetition periodicity (testing `f57v`'s 4-fold ring repeat!).
       Also tests Acrostic / Index Alignment: whether the marginal symbol column on `f49v` or
       `f66r` aligns with the line-initial characters of the adjacent `@P` text on the same folio.
  15B. Controlled Sample-Size & Snippet Decomposition of `@L` vs. `@P` Perplexity:
       Tests whether `@L` diagram labels have higher cross-entropy than `@P` prose (`2.370` vs.
       `1.977` bits/symbol in Exp 12C) merely because `@L` has fewer training words (`~3,400` vs.
       `~33,000`), by downsampling `@P` prose to the EXACT per-folio count and token count of `@L`!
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


def stream_inventory_stats(words):
    chars = "".join(words)
    n_c = max(len(chars), 1)
    cnt = Counter(chars)
    k_types = len(cnt)
    h1 = -sum((c / n_c) * math.log2(c / n_c) for c in cnt.values())
    evenness = h1 / math.log2(max(k_types, 2))
    single_char_pct = 100.0 * sum(len(w) == 1 for w in words) / max(len(words), 1)
    # Best periodic token match rate across lags 6..50 (detects repeating key/wheel cycles!)
    best_period, best_match = 0, 0.0
    if len(words) >= 16:
        for lag in range(6, min(60, len(words) // 2 + 1)):
            m_rate = sum(words[i] == words[i + lag] for i in range(len(words) - lag)) / (len(words) - lag)
            if m_rate > best_match:
                best_match = m_rate
                best_period = lag
    return {
        "n_tokens": len(words),
        "n_chars": len(chars),
        "distinct_char_types": k_types,
        "char_entropy_h1_bits": round(h1, 4),
        "pielou_evenness_J": round(evenness, 4),
        "single_char_token_pct": round(single_char_pct, 2),
        "best_token_period_lag": best_period,
        "best_period_exact_match_pct": round(100.0 * best_match, 2),
    }


def run_exp15():
    print("\n=== EXP 15: KEY-TABLE / INVENTORY TESTS (f57v, f49v, f66r) & @L vs @P DECOMPOSITION ===")
    lines, tokens, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    p_words_all = [t.word for t in tokens if t.locus_class == "P"]
    rng = np.random.default_rng(2028)

    def benchmark_against_matched_prose(target_words, n_mc=2000):
        st = stream_inventory_stats(target_words)
        target_nc = st["n_chars"]
        mc_types, mc_h1, mc_1ch, mc_per = [], [], [], []
        max_start = len(p_words_all) - max(len(target_words) * 2, 100)
        for _ in range(n_mc):
            idx = int(rng.integers(0, max_start))
            sub, acc_c = [], 0
            while idx < len(p_words_all) and acc_c < target_nc:
                w = p_words_all[idx]
                sub.append(w)
                acc_c += len(w)
                idx += 1
            mst = stream_inventory_stats(sub)
            mc_types.append(mst["distinct_char_types"])
            mc_h1.append(mst["char_entropy_h1_bits"])
            mc_1ch.append(mst["single_char_token_pct"])
            mc_per.append(mst["best_period_exact_match_pct"])

        def p_emp(arr, val):
            return round(float((1 + sum(x >= val - 1e-9 for x in arr)) / (len(arr) + 1)), 5)

        st["matched_prose_null_mean_char_types"] = round(float(np.mean(mc_types)), 2)
        st["char_type_richness_perm_p"] = p_emp(mc_types, st["distinct_char_types"])
        st["matched_prose_null_mean_h1_bits"] = round(float(np.mean(mc_h1)), 4)
        st["h1_entropy_perm_p"] = p_emp(mc_h1, st["char_entropy_h1_bits"])
        st["matched_prose_null_single_char_pct"] = round(float(np.mean(mc_1ch)), 2)
        st["single_char_perm_p"] = p_emp(mc_1ch, st["single_char_token_pct"])
        st["matched_prose_null_period_match_pct"] = round(float(np.mean(mc_per)), 2)
        st["periodicity_perm_p"] = p_emp(mc_per, st["best_period_exact_match_pct"])
        return st

    # ---------- 15A: Key-Table / Alphabet Coverage & Acrostic Tests ----------
    f57v_rc = [t.word for t in tokens if t.folio == "f57v" and t.locus_class in ("R", "C")]
    f49v_l = [t.word for t in tokens if t.folio == "f49v" and t.locus_class == "L"]
    f66r_l = [t.word for t in tokens if t.folio == "f66r" and t.locus_class == "L"]

    res_outliers = {
        "f57v_Ring_Stream_RC": benchmark_against_matched_prose(f57v_rc),
        "f49v_Marginal_Column_L": benchmark_against_matched_prose(f49v_l),
        "f66r_Marginal_Column_L": benchmark_against_matched_prose(f66r_l),
    }

    # Acrostic / Index Alignment Test on f49v and f66r:
    # Does marginal label k share its initial char with adjacent `@P` line k on the same folio?
    acrostic_res = {}
    for fol, marg_ws in (("f49v", f49v_l), ("f66r", f66r_l)):
        p_inits = [ln.tokens[0].word[0] for ln in lines if ln.folio == fol and ln.locus_class == "P" and ln.tokens]
        m_inits = [w[0] for w in marg_ws]
        K_align = min(len(p_inits), len(m_inits))
        obs_matches = sum(m_inits[i] == p_inits[i] for i in range(K_align))
        null_matches = []
        arr_p = np.array(p_inits[:K_align])
        for _ in range(2000):
            p_shuf = arr_p.copy()
            rng.shuffle(p_shuf)
            null_matches.append(int(sum(m_inits[i] == p_shuf[i] for i in range(K_align))))
        acrostic_res[fol] = {
            "n_aligned_positions": K_align,
            "obs_initial_char_matches": int(obs_matches),
            "null_expected_matches": round(float(np.mean(null_matches)), 2),
            "perm_p": round(float((1 + sum(x >= obs_matches for x in null_matches)) / 2001.0), 4),
        }

    for k, st in res_outliers.items():
        print(
            f"  [15A] {k:24s}: types={st['distinct_char_types']} (null {st['matched_prose_null_mean_char_types']}, p={st['char_type_richness_perm_p']:.4f}) | "
            f"H1={st['char_entropy_h1_bits']:.3f}b (null {st['matched_prose_null_mean_h1_bits']:.3f}b, p={st['h1_entropy_perm_p']:.4f}) | "
            f"1-char={st['single_char_token_pct']:.1f}% (null {st['matched_prose_null_single_char_pct']:.1f}%) | "
            f"Period(lag={st['best_token_period_lag']})={st['best_period_exact_match_pct']:.1f}%"
        )
    print(
        f"  [15A] Marginal-to-Line Acrostic Check: "
        f"f49v={acrostic_res['f49v']['obs_initial_char_matches']}/{acrostic_res['f49v']['n_aligned_positions']} (exp {acrostic_res['f49v']['null_expected_matches']}, p={acrostic_res['f49v']['perm_p']}) | "
        f"f66r={acrostic_res['f66r']['obs_initial_char_matches']}/{acrostic_res['f66r']['n_aligned_positions']} (exp {acrostic_res['f66r']['null_expected_matches']}, p={acrostic_res['f66r']['perm_p']})"
    )

    # ---------- 15B: Controlled Sample-Size & Snippet Decomposition of `@L` vs. `@P` Perplexity ----------
    # Collect standard `@L` folios (excluding single-char marginal columns f49v/f66r AND including all >=10w @L folios)
    l_fols = defaultdict(list)
    p_fols = defaultdict(list)
    for t in tokens:
        if t.locus_class == "L": l_fols[t.folio].append(t.word)
        elif t.locus_class == "P": p_fols[t.folio].append(t.word)

    l_eval = {f: ws for f, ws in l_fols.items() if len(ws) >= 10}
    l_clean = {f: ws for f, ws in l_eval.items() if f not in ("f49v", "f66r")}

    def lofo_char3g_bpc(fol_dict):
        tot_c3, tot_ctx, tot_c1 = defaultdict(Counter), Counter(), Counter()
        per_f = {}
        for f, ws in fol_dict.items():
            fc3, fctx, fc1 = defaultdict(Counter), Counter(), Counter()
            for w in ws:
                s = "^^" + w + "$"
                for k in range(2, len(s)):
                    fc3[s[k - 2:k]][s[k]] += 1; fctx[s[k - 2:k]] += 1; fc1[s[k]] += 1
            per_f[f] = (fc3, fctx, fc1)
            for ctx, cc in fc3.items():
                tot_c3[ctx].update(cc); tot_ctx[ctx] += fctx[ctx]
            tot_c1.update(fc1)

        fol_scores = []
        for f, ws in fol_dict.items():
            sub = per_f[f]
            active = {ch for ch, cnt in tot_c1.items() if (cnt - sub[2][ch]) > 0}
            V = len(active) + 1
            n1 = sum(tot_c1.values()) - sum(sub[2].values())
            bits, nsym = 0.0, 0
            for w in ws:
                s = "^^" + w + "$"
                for k in range(2, len(s)):
                    ctx, ch_r = s[k - 2:k], s[k]
                    ch = ch_r if ch_r in active else "<UNK>"
                    c1v = (tot_c1[ch] - sub[2][ch]) if ch != "<UNK>" else 0
                    p1 = (c1v + 0.5) / (max(n1, 1) + 0.5 * V)
                    c3v = (tot_c3[ctx][ch] - sub[0][ctx][ch]) if ch != "<UNK>" else 0
                    ctv = tot_ctx[ctx] - sub[1][ctx]
                    bits -= math.log2((c3v + 2.0 * p1) / (max(ctv, 0) + 2.0))
                    nsym += 1
            fol_scores.append(bits / max(nsym, 1))
        mb = float(np.mean(fol_scores))
        return {"n_folios": len(fol_dict), "n_total_tokens": sum(len(v) for v in fol_dict.values()), "bits_per_symbol": round(mb, 4), "perplexity": round(2.0 ** mb, 4)}

    # Downsample `@P` prose across 30 random draws to EXACT folio count and exact per-folio token counts of `l_clean`!
    cand_p_fols = [f for f, ws in sorted(p_fols.items()) if len(ws) >= 120]
    target_sizes = [len(ws) for ws in l_clean.values()]
    p_matched_bpc = []
    for _ in range(30):
        chosen_f = rng.choice(cand_p_fols, size=len(target_sizes), replace=False)
        sub_p = {}
        for f, sz in zip(chosen_f, target_sizes):
            pool = p_fols[f]
            pick_idx = rng.choice(len(pool), size=sz, replace=False)
            sub_p[f] = [pool[i] for i in pick_idx]
        p_matched_bpc.append(lofo_char3g_bpc(sub_p)["bits_per_symbol"])

    full_p_res = lofo_char3g_bpc({f: ws for f, ws in p_fols.items() if len(ws) >= 25})
    all_l_res = lofo_char3g_bpc(l_eval)
    clean_l_res = lofo_char3g_bpc(l_clean)
    matched_p_mean = float(np.mean(p_matched_bpc))

    res_15b = {
        "Full_Prose_P": full_p_res,
        "BudgetMatched_Random_1Word_Prose_Snippets": {
            "n_folios": len(target_sizes),
            "n_total_tokens": sum(target_sizes),
            "bits_per_symbol": round(matched_p_mean, 4),
            "perplexity": round(2.0 ** matched_p_mean, 4),
        },
        "Standard_Diagram_Labels_L_Excl_f49v_f66r": clean_l_res,
        "All_Diagram_Labels_L_Incl_f49v_f66r": all_l_res,
        "decomposition_bits_per_symbol": {
            "total_gap_All_L_minus_Full_P": round(all_l_res["bits_per_symbol"] - full_p_res["bits_per_symbol"], 4),
            "sample_budget_effect_MatchedP_minus_FullP": round(matched_p_mean - full_p_res["bits_per_symbol"], 4),
            "marginal_key_outlier_effect_AllL_minus_CleanL": round(all_l_res["bits_per_symbol"] - clean_l_res["bits_per_symbol"], 4),
            "residual_intrinsic_label_diversity_CleanL_minus_MatchedP": round(clean_l_res["bits_per_symbol"] - matched_p_mean, 4),
        },
    }
    dec = res_15b["decomposition_bits_per_symbol"]
    print(
        f"  [15B] @L vs @P Gap Decomposition (Total +{dec['total_gap_All_L_minus_Full_P']:.3f} b/s): "
        f"Training-Size Budget=+{dec['sample_budget_effect_MatchedP_minus_FullP']:.3f} b/s, "
        f"f49v/f66r Marginal Columns=+{dec['marginal_key_outlier_effect_AllL_minus_CleanL']:.3f} b/s, "
        f"Intrinsic @L Lexical Diversity={dec['residual_intrinsic_label_diversity_CleanL_minus_MatchedP']:+.3f} b/s!"
    )

    out = {
        "15A_outlier_key_inventory_and_periodicity": res_outliers,
        "15A_marginal_acrostic_alignment": acrostic_res,
        "15B_label_vs_prose_perplexity_decomposition": res_15b,
    }
    (ROOT / "results/exp15_key_tables_and_label_decomposition.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp15()
