#!/usr/bin/env python3
"""
Experiment 17: Cross-Line Stem & Lexical Priming vs. Orthographic Line-Break Reset.

Tests Theme 1:
  `exp13A` showed that orthographic cross-word coupling (`Ending(w_{k,last}) -> Onset(w_{k+1,0})`)
  resets completely to ~0% at mid-paragraph physical line wraps. Does LEXICAL / STEM memory
  (exact word repeats `d=0`, exact Levenshtein `d=1` near-minimal variants like `qokedy/qokeedy`,
  and shared 4-char stems) ALSO vanish across line wraps, or does stem/lexical priming persist
  from Line k to Line k+1 above a strict within-folio line-order permutation null?

Methodological Controls:
  1. Within-Folio Interior Line-Order Permutation Null (2,000x):
     Permutes the order of interior `@P` lines (`Line 2..L`, keeping Paragraph-Initial `Line 1`
     fixed so `p/f` header words never contaminate non-initial lines) strictly WITHIN each folio.
     This holds folio-level vocabulary, folio-level topic burstiness, and line lengths 100% fixed,
     isolating true local line-to-line sequential persistence (`Lag 1` line vs. distant lines on
     the same folio).
  2. Slot-Matched Boundary Control (`w_{k,last} -> w_{k+1,0}`):
     Tests the exact wrap-straddling word pair against non-adjacent `(w_{m,last}, w_{n,0})` pairs
     on the same folio so line-final (`-m/-y`) and line-initial (`d-/qok-`) positional marginals
     are identically preserved.
  3. Line-Lag Decay Curve (`Delta_line = 0 [within-line], 1 [next line], 2, 3, 4+` within folio)
     and comparative benchmarks across `Gen_LineReset_Domino_FST` (negative control), Celsus Latin,
     and Dante Old Italian.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams


def build_lev1_and_stem4_sets(vocab: list[str]):
    """
    Exact O(V * L) precomputation of:
      - `lev1_neighbors[w]`: set of distinct words v != w in `vocab` (both len >= 4) with exact Levenshtein(w, v) == 1
      - `stem4_neighbors[w]`: set of distinct words v != w in `vocab` (both len >= 5) sharing a 4-char substring
    """
    vset = [w for w in set(vocab) if len(w) >= 4]
    by_set = set(vset)
    lev1 = defaultdict(set)

    # 1. Exact 1-char substitution (|u| == |v|, Hamming == 1)
    mask_buckets = defaultdict(list)
    for w in vset:
        for i in range(len(w)):
            mask_buckets[(len(w), i, w[:i], w[i + 1:])].append(w)
    for bucket in mask_buckets.values():
        if len(bucket) > 1:
            for i, u in enumerate(bucket):
                for v in bucket[i + 1:]:
                    lev1[u].add(v)
                    lev1[v].add(u)

    # 2. Exact 1-char deletion / insertion (|u| == |v| + 1)
    for w in vset:
        if len(w) >= 5:
            for i in range(len(w)):
                short = w[:i] + w[i + 1:]
                if short in by_set:
                    lev1[w].add(short)
                    lev1[short].add(w)

    # 3. Shared 4-char stem on words of len >= 5 (excluding exact match)
    stem4 = defaultdict(set)
    sub4_buckets = defaultdict(list)
    for w in vset:
        if len(w) >= 5:
            seen_s = {w[i:i + 4] for i in range(len(w) - 3)}
            for s4 in seen_s:
                sub4_buckets[s4].append(w)
    for bucket in sub4_buckets.values():
        if len(bucket) > 1:
            for i, u in enumerate(bucket):
                for v in bucket[i + 1:]:
                    stem4[u].add(v)
                    stem4[v].add(u)

    return lev1, stem4


def line_pair_rates(ws_a: list[str], ws_b: list[str], w2i: dict, lev1_mat_sets: list[set], stem4_mat_sets: list[set]):
    """Returns (n_pairs, exact_hits, lev1_hits, stem4_hits) across Cartesian pairs (u in ws_a, v in ws_b)."""
    na, nb = len(ws_a), len(ws_b)
    if na == 0 or nb == 0:
        return 0, 0, 0, 0
    ia = [w2i[w] for w in ws_a]
    ib = [w2i[w] for w in ws_b]
    ex = l1 = st4 = 0
    for u in ia:
        l1_u = lev1_mat_sets[u]
        st_u = stem4_mat_sets[u]
        for v in ib:
            if u == v:
                ex += 1
            else:
                if v in l1_u:
                    l1 += 1
                if v in st_u:
                    st4 += 1
    return na * nb, ex, l1, st4


def evaluate_corpus_cross_line_priming(folio_paragraphs: dict[str, list[list[list[str]]]], n_perm=2000, seed=17):
    """
    `folio_paragraphs[fol]` = list of paragraphs on `fol`, where each paragraph is a list of word-lists (lines).
    Evaluates:
      A. Within-line (`Delta = 0`) vs. Cross-line lag curve (`Delta = 1, 2, 3, 4+` within same folio)
      B. Continuous mid-paragraph `Line k -> Line k+1` (`k >= 1`, i.e. interior lines `Line 2 -> Line 3` etc.
         AND all `Line k -> Line k+1` with `Line 1` fixed) vs. 2,000x Within-Folio Interior Line-Order Permutation!
      C. Exact wrap-boundary pair `(w_{k,last}, w_{k+1,0})` vs. slot-matched `(w_{m,last}, w_{n,0})` on same folio.
    """
    rng = np.random.default_rng(seed)
    all_words = [w for paras in folio_paragraphs.values() for p in paras for ln in p for w in ln]
    vocab = sorted(set(all_words))
    w2i = {w: i for i, w in enumerate(vocab)}
    lev1_dict, stem4_dict = build_lev1_and_stem4_sets(vocab)
    lev1_idx = [{w2i[v] for v in lev1_dict[w]} for w in vocab]
    stem4_idx = [{w2i[v] for v in stem4_dict[w]} for w in vocab]

    # 1. Multi-lag decay curve within folios (using interior lines or all paragraph lines on folio)
    lag_totals = {k: [0, 0, 0, 0] for k in ("lag0_within_line", "lag1_adj_line", "lag2_line", "lag3_line", "lag4plus_same_folio")}

    # Precompute pairwise line stats per folio for ultra-fast 2,000x line-order permutation!
    folio_interior_matrices = []
    wrap_obs_ex = wrap_obs_l1 = wrap_obs_st4 = wrap_n = 0
    wrap_null_rates_ex, wrap_null_rates_l1, wrap_null_rates_st4 = [], [], []
    folio_wrap_slots = []

    for fol in sorted(folio_paragraphs):
        paras = folio_paragraphs[fol]
        # Flatten folio lines with `(para_idx, line_idx_in_para, words)`
        f_lines = []
        for pi, p in enumerate(paras):
            for li, ws in enumerate(p):
                if ws:
                    f_lines.append((pi, li, ws))
        if len(f_lines) < 2:
            continue

        # Within-line (lag 0) unordered pairs * 2 for symmetric scaling with Cartesian cross-line pairs
        for _, _, ws in f_lines:
            ids = [w2i[w] for w in ws]
            m = len(ids)
            for a in range(m):
                u = ids[a]
                for b in range(a + 1, m):
                    v = ids[b]
                    lag_totals["lag0_within_line"][0] += 1
                    if u == v:
                        lag_totals["lag0_within_line"][1] += 1
                    else:
                        if v in lev1_idx[u]:
                            lag_totals["lag0_within_line"][2] += 1
                        if v in stem4_idx[u]:
                            lag_totals["lag0_within_line"][3] += 1

        # Pairwise matrix across ALL lines on this folio
        M = len(f_lines)
        mat_n = np.zeros((M, M), dtype=np.int64)
        mat_ex = np.zeros((M, M), dtype=np.int64)
        mat_l1 = np.zeros((M, M), dtype=np.int64)
        mat_st = np.zeros((M, M), dtype=np.int64)
        for i in range(M):
            for j in range(i + 1, M):
                npair, ex, l1, st = line_pair_rates(f_lines[i][2], f_lines[j][2], w2i, lev1_idx, stem4_idx)
                mat_n[i, j] = mat_n[j, i] = npair
                mat_ex[i, j] = mat_ex[j, i] = ex
                mat_l1[i, j] = mat_l1[j, i] = l1
                mat_st[i, j] = mat_st[j, i] = st

                # Record lag in continuous paragraph OR distant same-folio
                if f_lines[i][0] == f_lines[j][0]:
                    dl = f_lines[j][1] - f_lines[i][1]
                    key = "lag1_adj_line" if dl == 1 else ("lag2_line" if dl == 2 else ("lag3_line" if dl == 3 else "lag4plus_same_folio"))
                else:
                    key = "lag4plus_same_folio"
                lag_totals[key][0] += npair
                lag_totals[key][1] += ex
                lag_totals[key][2] += l1
                lag_totals[key][3] += st

        # Strict interior-line (`li >= 1`, excluding paragraph-start Line 1!) permutation structure on this folio:
        # Adjacent interior pairs `(i, i+1)` where both `i` and `i+1` are in the same paragraph AND `li >= 1`
        int_indices = [idx for idx, (_, li, _) in enumerate(f_lines) if li >= 1]
        adj_int_slots = []
        pos_in_int = {orig_idx: k for k, orig_idx in enumerate(int_indices)}
        for idx in range(M - 1):
            if f_lines[idx][0] == f_lines[idx + 1][0] and f_lines[idx][1] >= 1 and f_lines[idx + 1][1] >= 1:
                adj_int_slots.append((pos_in_int[idx], pos_in_int[idx + 1]))
        if len(int_indices) >= 3 and adj_int_slots:
            ix = np.array(int_indices, dtype=np.int32)
            folio_interior_matrices.append(
                (
                    len(int_indices),
                    np.array([a for a, _ in adj_int_slots], dtype=np.int32),
                    np.array([b for _, b in adj_int_slots], dtype=np.int32),
                    mat_n[np.ix_(ix, ix)],
                    mat_ex[np.ix_(ix, ix)],
                    mat_l1[np.ix_(ix, ix)],
                    mat_st[np.ix_(ix, ix)],
                )
            )

        # Exact mid-paragraph wrap boundary pairs `(w_{k,last}, w_{k+1,0})` on this folio
        last_words, next_first_words = [], []
        for idx in range(M - 1):
            if f_lines[idx][0] == f_lines[idx + 1][0]:
                u = w2i[f_lines[idx][2][-1]]
                v = w2i[f_lines[idx + 1][2][0]]
                last_words.append(u)
                next_first_words.append(v)
                wrap_n += 1
                if u == v:
                    wrap_obs_ex += 1
                else:
                    if v in lev1_idx[u]:
                        wrap_obs_l1 += 1
                    if v in stem4_idx[u]:
                        wrap_obs_st4 += 1
        if len(last_words) >= 2:
            folio_wrap_slots.append((np.array(last_words, dtype=np.int32), np.array(next_first_words, dtype=np.int32)))

    # Evaluate 2,000x Within-Folio Interior Line-Order Permutation
    obs_n = sum( int(mn[sa, sb].sum()) for _, sa, sb, mn, _, _, _ in folio_interior_matrices )
    obs_ex = sum( int(mex[sa, sb].sum()) for _, sa, sb, _, mex, _, _ in folio_interior_matrices )
    obs_l1 = sum( int(ml1[sa, sb].sum()) for _, sa, sb, _, _, ml1, _ in folio_interior_matrices )
    obs_st = sum( int(mst[sa, sb].sum()) for _, sa, sb, _, _, _, mst in folio_interior_matrices )

    obs_ex_pct = 100.0 * obs_ex / max(obs_n, 1)
    obs_l1_pct = 100.0 * obs_l1 / max(obs_n, 1)
    obs_st_pct = 100.0 * obs_st / max(obs_n, 1)

    null_ex_pct = np.empty(n_perm, dtype=np.float64)
    null_l1_pct = np.empty(n_perm, dtype=np.float64)
    null_st_pct = np.empty(n_perm, dtype=np.float64)

    for r in range(n_perm):
        tn = tex = tl1 = tst = 0
        for K_int, sa, sb, mn, mex, ml1, mst in folio_interior_matrices:
            perm = rng.permutation(K_int)
            pa, pb = perm[sa], perm[sb]
            tn += int(mn[pa, pb].sum())
            tex += int(mex[pa, pb].sum())
            tl1 += int(ml1[pa, pb].sum())
            tst += int(mst[pa, pb].sum())
        null_ex_pct[r] = 100.0 * tex / max(tn, 1)
        null_l1_pct[r] = 100.0 * tl1 / max(tn, 1)
        null_st_pct[r] = 100.0 * tst / max(tn, 1)

    # Evaluate 2,000x Slot-Matched Wrap Boundary `(w_{k,last} -> w_{k+1,0})` Within-Folio Permutation
    for _ in range(n_perm):
        w_ex = w_l1 = w_st = wn = 0
        for lw, fw in folio_wrap_slots:
            fp = rng.permutation(fw)
            wn += len(lw)
            for u, v in zip(lw, fp):
                u_i, v_i = int(u), int(v)
                if u_i == v_i:
                    w_ex += 1
                else:
                    if v_i in lev1_idx[u_i]:
                        w_l1 += 1
                    if v_i in stem4_idx[u_i]:
                        w_st += 1
        wrap_null_rates_ex.append(100.0 * w_ex / max(wn, 1))
        wrap_null_rates_l1.append(100.0 * w_l1 / max(wn, 1))
        wrap_null_rates_st4.append(100.0 * w_st / max(wn, 1))

    def summarize_perm(obs_val, null_arr):
        mu = float(np.mean(null_arr))
        sd = float(np.std(null_arr)) + 1e-12
        p = float((1 + int(np.sum(null_arr >= obs_val - 1e-12))) / (len(null_arr) + 1))
        return {
            "obs_pct": round(obs_val, 4),
            "within_folio_null_pct": round(mu, 4),
            "excess_pct": round(obs_val - mu, 4),
            "ratio_over_null": round(obs_val / max(mu, 1e-9), 3),
            "z_score": round((obs_val - mu) / sd, 2),
            "perm_p": round(p, 5),
        }

    lag_curve = {}
    for k, (npair, ex, l1, st) in lag_totals.items():
        lag_curve[k] = {
            "n_word_pairs": int(npair),
            "exact_repeat_pct": round(100.0 * ex / max(npair, 1), 4),
            "lev1_variant_pct": round(100.0 * l1 / max(npair, 1), 4),
            "shared_4char_stem_pct": round(100.0 * st / max(npair, 1), 4),
        }

    # Wrap-boundary summary on folios with >=2 wraps
    wn_eff = sum(len(lw) for lw, _ in folio_wrap_slots)
    w_ex_eff = w_l1_eff = w_st_eff = 0
    for lw, fw in folio_wrap_slots:
        for u_i, v_i in zip(lw.tolist(), fw.tolist()):
            if u_i == v_i:
                w_ex_eff += 1
            else:
                if v_i in lev1_idx[u_i]:
                    w_l1_eff += 1
                if v_i in stem4_idx[u_i]:
                    w_st_eff += 1

    return {
        "within_folio_interior_adjacent_line_test": {
            "n_word_pairs": int(obs_n),
            "exact_word_repeat_d0": summarize_perm(obs_ex_pct, null_ex_pct),
            "levenshtein_1_variant_d1": summarize_perm(obs_l1_pct, null_l1_pct),
            "shared_4char_stem": summarize_perm(obs_st_pct, null_st_pct),
        },
        "slot_matched_wrap_boundary_word_pair_test": {
            "n_wrap_pairs": int(wn_eff),
            "exact_word_repeat_d0": summarize_perm(100.0 * w_ex_eff / max(wn_eff, 1), np.array(wrap_null_rates_ex)),
            "levenshtein_1_variant_d1": summarize_perm(100.0 * w_l1_eff / max(wn_eff, 1), np.array(wrap_null_rates_l1)),
            "shared_4char_stem": summarize_perm(100.0 * w_st_eff / max(wn_eff, 1), np.array(wrap_null_rates_st4)),
        },
        "multi_lag_decay_curve": lag_curve,
    }


def chunk_lines_into_synthetic_folios(lines_ws: list[list[str]], lines_per_para=6, paras_per_folio=3):
    """Slices a benchmark line stream into Voynich-sized folios/paragraphs (`3 paras x 6 lines = 18 lines/folio`)."""
    out = {}
    step_f = lines_per_para * paras_per_folio
    for fi, start in enumerate(range(0, len(lines_ws) - step_f + 1, step_f)):
        block = lines_ws[start:start + step_f]
        paras = [block[j:j + lines_per_para] for j in range(0, step_f, lines_per_para)]
        out[f"sim_f{fi:03d}"] = paras
    return out


def run_exp17():
    print("\n=== EXP 17: CROSS-LINE STEM & LEXICAL PRIMING VS. ORTHOGRAPHIC LINE-BREAK RESET ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]

    voy_folio_paras = defaultdict(list)
    cur_p = []
    prev_f = None
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        if ln.folio != prev_f or ln.is_para_start_line:
            if cur_p:
                voy_folio_paras[prev_f].append(cur_p)
            cur_p = [ws]
            prev_f = ln.folio
        else:
            cur_p.append(ws)
        if ln.is_para_end_line:
            if cur_p:
                voy_folio_paras[ln.folio].append(cur_p)
            cur_p = []
    if cur_p:
        voy_folio_paras[prev_f].append(cur_p)

    voy_res = evaluate_corpus_cross_line_priming(voy_folio_paras, n_perm=2000, seed=17)

    streams = synthesize_benchmark_streams()
    ctrl_fst = evaluate_corpus_cross_line_priming(
        chunk_lines_into_synthetic_folios(streams["Gen_LineReset_Domino_FST"]), n_perm=1000, seed=171
    )
    ctrl_lat = evaluate_corpus_cross_line_priming(
        chunk_lines_into_synthetic_folios(streams["Natural_Latin_Celsus"]), n_perm=1000, seed=172
    )
    ctrl_ita = evaluate_corpus_cross_line_priming(
        chunk_lines_into_synthetic_folios(streams["Natural_OldItalian_Dante"]), n_perm=1000, seed=173
    )

    vi = voy_res["within_folio_interior_adjacent_line_test"]
    vw = voy_res["slot_matched_wrap_boundary_word_pair_test"]
    lc = voy_res["multi_lag_decay_curve"]
    print(
        f"  [17A] MS 408 Interior Line k -> Line k+1 (vs 2000x Within-Folio Line-Order Null, n={vi['n_word_pairs']:,} pairs):\n"
        f"        Exact Repeat (d=0): {vi['exact_word_repeat_d0']['obs_pct']:.3f}% vs null {vi['exact_word_repeat_d0']['within_folio_null_pct']:.3f}% "
        f"(z={vi['exact_word_repeat_d0']['z_score']:+.2f}, p={vi['exact_word_repeat_d0']['perm_p']:.4f})\n"
        f"        Lev-1 Variant (d=1): {vi['levenshtein_1_variant_d1']['obs_pct']:.3f}% vs null {vi['levenshtein_1_variant_d1']['within_folio_null_pct']:.3f}% "
        f"(z={vi['levenshtein_1_variant_d1']['z_score']:+.2f}, p={vi['levenshtein_1_variant_d1']['perm_p']:.4f})\n"
        f"        4-Char Stem Share : {vi['shared_4char_stem']['obs_pct']:.3f}% vs null {vi['shared_4char_stem']['within_folio_null_pct']:.3f}% "
        f"(z={vi['shared_4char_stem']['z_score']:+.2f}, p={vi['shared_4char_stem']['perm_p']:.4f})"
    )
    print(
        f"  [17B] Exact Wrap Pair w_{{k,last}} -> w_{{k+1,0}} (Slot-Matched Null, n={vw['n_wrap_pairs']:,}): "
        f"d=0 p={vw['exact_word_repeat_d0']['perm_p']:.4f} | d=1 z={vw['levenshtein_1_variant_d1']['z_score']:+.2f} (p={vw['levenshtein_1_variant_d1']['perm_p']:.4f})"
    )
    print(
        f"  [17C] Decay Curve (d=0 / d=1): Within-Line={lc['lag0_within_line']['exact_repeat_pct']:.3f}% / {lc['lag0_within_line']['lev1_variant_pct']:.3f}% "
        f"-> Lag1-Line={lc['lag1_adj_line']['exact_repeat_pct']:.3f}% / {lc['lag1_adj_line']['lev1_variant_pct']:.3f}% "
        f"-> Distant-Same-Folio={lc['lag4plus_same_folio']['exact_repeat_pct']:.3f}% / {lc['lag4plus_same_folio']['lev1_variant_pct']:.3f}%"
    )

    out = {
        "Voynich_MS408_Real": voy_res,
        "Controls": {
            "Gen_LineReset_Domino_FST": ctrl_fst["within_folio_interior_adjacent_line_test"],
            "Natural_Latin_Celsus": ctrl_lat["within_folio_interior_adjacent_line_test"],
            "Natural_OldItalian_Dante": ctrl_ita["within_folio_interior_adjacent_line_test"],
        },
    }
    (ROOT / "results/exp17_cross_line_priming.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp17()
