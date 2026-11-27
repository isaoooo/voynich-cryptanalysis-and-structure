#!/usr/bin/env python3
"""
Experiment 18: Intra-Folio Paragraph Coherence & Global Lexical Burstiness
(Breaking the Memoryless Local FST Boundary — Themes 2 & 3).

  18A. Paragraph Topic Coherence (`Same-Paragraph` vs. `Different-Paragraph on Same Folio`):
       Tests whether multi-paragraph `@P` folios (all multi-paragraph folios AND specifically
       Quire 20 Starred Recipes `$Q=T`) cluster repeated content/rare words *within* individual
       paragraphs above a strict 2,000x Within-Folio Zone-Stratified Token Permutation Null
       (permuting tokens across paragraphs on the SAME folio while preserving exact `(is_line1,
       line_zone)` structure so paragraph-initial `p/f` headers cannot induce spurious separation!).

  18B. Fixed-100-Word-Block Lexical Burstiness & Function-vs-Content Word Separation:
       Evaluates whether MS 408 exhibits natural-language Katz / Church-Gale document burstiness
       (which `Gen_LineReset_Domino_FST` and `Gen_Rugg_Cardan_Grille_Table` cannot produce by
       construction) across fixed 100-word blocks — strictly controlling for block length, Currier
       dialect (`Currier A only`, `Currier B only`), and single-scribe homogeneity (`Quire 20 Scribe 3`).
       Separates evenly dispersed structural/function word candidates from hyper-bursty folio-localized
       topical/content word candidates without supervision.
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


def evaluate_within_folio_paragraph_coherence(folio_paras_tokens, corpus_freq: Counter, n_perm=2000, seed=18):
    """
    `folio_paras_tokens`: dict `folio -> list of paragraphs`, where each paragraph is a list of
    `(word, slot_stratum)` tuples (`slot_stratum` = `(is_line1, START/MID/END)`).
    Measures Within-Paragraph Exact Word Co-occurrence Rate (and Medium/Rare Word `2 <= F <= 40`
    Co-occurrence Rate) vs. Cross-Paragraph Same-Folio Rate against 2,000x Within-Folio
    Slot-Stratified Permutations!
    """
    rng = np.random.default_rng(seed)

    # Filter to folios with >= 2 paragraphs of >= 12 tokens each
    valid_folios = {}
    for fol, paras in sorted(folio_paras_tokens.items()):
        big_p = [p for p in paras if len(p) >= 12]
        if len(big_p) >= 2:
            valid_folios[fol] = big_p

    all_w = sorted({w for ps in valid_folios.values() for p in ps for w, _ in p})
    w2i = {w: i for i, w in enumerate(all_w)}
    is_rare_arr = np.array([1 if 2 <= corpus_freq[w] <= 40 else 0 for w in all_w], dtype=np.int8)

    # Pre-encode each folio for fast stratified permutation
    encoded_folios = []
    same_p_pairs = diff_p_pairs = 0
    same_p_all_hits = diff_p_all_hits = 0
    same_p_rare_hits = diff_p_rare_hits = 0

    for fol, paras in valid_folios.items():
        w_ids = []
        p_ids = []
        strata_map = defaultdict(list)
        idx = 0
        for pi, p in enumerate(paras):
            for w, st in p:
                wid = w2i[w]
                w_ids.append(wid)
                p_ids.append(pi)
                strata_map[st].append(idx)
                idx += 1
        w_arr = np.array(w_ids, dtype=np.int32)
        p_arr = np.array(p_ids, dtype=np.int32)
        n_tok = len(w_arr)

        # Exact pair counts on observed folio
        for i in range(n_tok):
            wi, pi = int(w_arr[i]), int(p_arr[i])
            ri = int(is_rare_arr[wi])
            for j in range(i + 1, n_tok):
                same_p = (pi == int(p_arr[j]))
                match = (wi == int(w_arr[j]))
                if same_p:
                    same_p_pairs += 1
                    if match:
                        same_p_all_hits += 1
                        if ri:
                            same_p_rare_hits += 1
                else:
                    diff_p_pairs += 1
                    if match:
                        diff_p_all_hits += 1
                        if ri:
                            diff_p_rare_hits += 1

        strata_arrays = [np.array(ix, dtype=np.int32) for ix in strata_map.values() if len(ix) >= 2]
        p_slices = []
        pos = 0
        for p in paras:
            p_slices.append((pos, pos + len(p)))
            pos += len(p)
        encoded_folios.append((w_arr, p_slices, strata_arrays))

    def fast_same_para_hits(w_vec, p_slices):
        """Counts unordered identical pairs `(i < j, w[i] == w[j])` inside paragraphs in O(N)."""
        all_h = rare_h = 0
        for s, e in p_slices:
            cnts = Counter(w_vec[s:e].tolist())
            for wid, c in cnts.items():
                if c >= 2:
                    prs = c * (c - 1) // 2
                    all_h += prs
                    if is_rare_arr[wid]:
                        rare_h += prs
        return all_h, rare_h

    obs_same_all_pct = 100.0 * same_p_all_hits / max(same_p_pairs, 1)
    obs_diff_all_pct = 100.0 * diff_p_all_hits / max(diff_p_pairs, 1)
    obs_same_rare_pct = 100.0 * same_p_rare_hits / max(same_p_pairs, 1)
    obs_diff_rare_pct = 100.0 * diff_p_rare_hits / max(diff_p_pairs, 1)

    null_same_all = np.empty(n_perm, dtype=np.float64)
    null_same_rare = np.empty(n_perm, dtype=np.float64)
    for r in range(n_perm):
        ah = rh = 0
        for w_arr, p_slices, strata_arrays in encoded_folios:
            wp = w_arr.copy()
            for ix in strata_arrays:
                sub = w_arr[ix].copy()
                rng.shuffle(sub)
                wp[ix] = sub
            a_i, r_i = fast_same_para_hits(wp, p_slices)
            ah += a_i
            rh += r_i
        null_same_all[r] = 100.0 * ah / max(same_p_pairs, 1)
        null_same_rare[r] = 100.0 * rh / max(same_p_pairs, 1)

    def pack_stat(obs_same, obs_diff, null_arr):
        mu = float(np.mean(null_arr))
        sd = float(np.std(null_arr)) + 1e-12
        p = float((1 + int(np.sum(null_arr >= obs_same - 1e-12))) / (len(null_arr) + 1))
        return {
            "same_para_pct": round(obs_same, 4),
            "diff_para_same_folio_pct": round(obs_diff, 4),
            "slot_stratified_null_same_para_pct": round(mu, 4),
            "excess_same_para_pct": round(obs_same - mu, 4),
            "ratio_same_over_diff_para": round(obs_same / max(obs_diff, 1e-9), 3),
            "z_score": round((obs_same - mu) / sd, 2),
            "perm_p": round(p, 5),
        }

    return {
        "n_multi_para_folios": len(valid_folios),
        "n_paragraphs": sum(len(ps) for ps in valid_folios.values()),
        "n_same_para_word_pairs": int(same_p_pairs),
        "n_diff_para_same_folio_word_pairs": int(diff_p_pairs),
        "all_words_cooccurrence": pack_stat(obs_same_all_pct, obs_diff_all_pct, null_same_all),
        "rare_medium_words_2_to_40_cooccurrence": pack_stat(obs_same_rare_pct, obs_diff_rare_pct, null_same_rare),
    }


def evaluate_fixed_block_burstiness(words: list[str], block_size=100, min_freq=5, max_freq=60, n_perm=1000, seed=180):
    """
    Slices `words` into exact contiguous `block_size=100`-word blocks so block-length variance is ZERO.
    For all medium-frequency words (`min_freq <= F <= max_freq`):
      1. Mean Index of Dispersion (Fano factor `Var(c_b) / Mean(c_b)` across blocks)
      2. Church-Gale Conditional Repeat Boost: `P(c_b >= 2 | c_b >= 1)` observed vs. 1,000x Global Shuffle Null!
    """
    rng = np.random.default_rng(seed)
    n_blocks = len(words) // block_size
    if n_blocks < 10:
        return None
    trimmed = words[:n_blocks * block_size]
    freq = Counter(trimmed)
    target_words = sorted([w for w, c in freq.items() if min_freq <= c <= max_freq])
    if len(target_words) < 10:
        return None
    w2i = {w: i for i, w in enumerate(target_words)}
    V = len(target_words)

    arr = np.array([w2i.get(w, -1) for w in trimmed], dtype=np.int32)

    def compute_metrics(vec_1d):
        mat = vec_1d.reshape(n_blocks, block_size)
        counts = np.zeros((n_blocks, V), dtype=np.int32)
        for b in range(n_blocks):
            row = mat[b]
            valid = row[row >= 0]
            if len(valid):
                counts[b] = np.bincount(valid, minlength=V)
        means = counts.mean(axis=0)
        vars_ = counts.var(axis=0, ddof=1)
        fano = vars_ / np.maximum(means, 1e-12)
        present = (counts >= 1).sum(axis=0)
        multi = (counts >= 2).sum(axis=0)
        cond_rep = float(multi.sum() / max(present.sum(), 1))
        return float(fano.mean()), cond_rep, fano

    obs_fano, obs_crep, per_word_fano = compute_metrics(arr)
    null_fanos = np.empty(n_perm, dtype=np.float64)
    null_creps = np.empty(n_perm, dtype=np.float64)
    ap = arr.copy()
    for r in range(n_perm):
        rng.shuffle(ap)
        nf, nc, _ = compute_metrics(ap)
        null_fanos[r] = nf
        null_creps[r] = nc

    mu_f, sd_f = float(null_fanos.mean()), float(null_fanos.std()) + 1e-12
    p_f = float((1 + int(np.sum(null_fanos >= obs_fano - 1e-12))) / (n_perm + 1))
    mu_c = float(null_creps.mean())
    return {
        "n_100w_blocks": int(n_blocks),
        "n_evaluated_word_types": int(V),
        "obs_mean_fano_dispersion": round(obs_fano, 4),
        "shuffled_null_fano": round(mu_f, 4),
        "fano_z_score": round((obs_fano - mu_f) / sd_f, 2),
        "fano_perm_p": round(p_f, 5),
        "obs_church_gale_p_ge2_given_ge1_pct": round(100.0 * obs_crep, 2),
        "null_church_gale_p_ge2_given_ge1_pct": round(100.0 * mu_c, 2),
        "church_gale_repeat_boost_ratio": round(obs_crep / max(mu_c, 1e-9), 3),
    }


def extract_function_vs_content_candidates(lines, fmeta):
    """
    Strictly WITHIN Currier B (`$L=B`, the largest multi-section dialect with homogeneous recipes/balneo/herbal-B)
    and Currier A (`$L=A`), computes per-word Folio Fano Dispersion (`freq >= 12`) normalized against 500x
    within-dialect folio-length-matched permutations, separating evenly distributed structural candidates
    from hyper-localized topical/bursty candidates!
    """
    rng = np.random.default_rng(188)
    out = {}
    for dialect in ("A", "B"):
        fol_words = defaultdict(list)
        for ln in lines:
            if ln.locus_class == "P" and fmeta.get(ln.folio, {}).get("L") == dialect:
                fol_words[ln.folio].extend(t.word for t in ln.tokens)
        fols = [f for f in sorted(fol_words) if len(fol_words[f]) >= 40]
        flat = [w for f in fols for w in fol_words[f]]
        lens = [len(fol_words[f]) for f in fols]
        fc = Counter(flat)
        cands = sorted([w for w, c in fc.items() if c >= 12 and len(w) >= 3])
        w2i = {w: i for i, w in enumerate(cands)}
        V = len(cands)

        obs_mat = np.zeros((len(fols), V), dtype=np.float64)
        for bi, f in enumerate(fols):
            for w in fol_words[f]:
                if w in w2i:
                    obs_mat[bi, w2i[w]] += 1.0
            # Normalize to rate per 100 words on folio so varying folio size cannot create fake burstiness!
            obs_mat[bi] = obs_mat[bi] * (100.0 / lens[bi])

        obs_var = obs_mat.var(axis=0, ddof=1)
        arr = np.array([w2i.get(w, -1) for w in flat], dtype=np.int32)
        null_vars = np.zeros((500, V), dtype=np.float64)
        ap = arr.copy()
        for r in range(500):
            rng.shuffle(ap)
            pos = 0
            nm = np.zeros((len(fols), V), dtype=np.float64)
            for bi, L in enumerate(lens):
                seg = ap[pos:pos + L]
                pos += L
                valid = seg[seg >= 0]
                if len(valid):
                    nm[bi] = np.bincount(valid, minlength=V) * (100.0 / L)
            null_vars[r] = nm.var(axis=0, ddof=1)

        mean_nv = null_vars.mean(axis=0) + 1e-12
        disp_ratio = obs_var / mean_nv
        ranked = []
        for idx, w in enumerate(cands):
            p_burst = float((1 + int(np.sum(null_vars[:, idx] >= obs_var[idx] - 1e-12))) / 501.0)
            # Count how many folios contain w, and max count on a single folio
            raw_counts = [fol_words[f].count(w) for f in fols]
            max_fol = fols[int(np.argmax(raw_counts))]
            ranked.append({
                "word": w,
                "dialect_freq": int(fc[w]),
                "n_folios_present": int(sum(c > 0 for c in raw_counts)),
                "peak_folio": max_fol,
                "peak_folio_count": int(max(raw_counts)),
                "dispersion_over_null_ratio": round(float(disp_ratio[idx]), 3),
                "burst_perm_p": round(p_burst, 4),
            })

        ranked_bursty_all = sorted(ranked, key=lambda d: -d["dispersion_over_null_ratio"])
        ranked_bursty_med = sorted(
            [d for d in ranked if 12 <= d["dialect_freq"] <= 80],
            key=lambda d: -d["dispersion_over_null_ratio"],
        )
        ranked_even = sorted([d for d in ranked if d["dialect_freq"] >= 25], key=lambda d: d["dispersion_over_null_ratio"])
        out[f"Currier_{dialect}"] = {
            "n_folios": len(fols),
            "n_words_freq_ge_12": len(cands),
            "pct_words_significantly_folio_localized_p005": round(100.0 * sum(d["burst_perm_p"] < 0.05 for d in ranked) / max(len(ranked), 1), 1),
            "top8_folio_localized_all_freq": ranked_bursty_all[:8],
            "top8_folio_localized_medium_freq_12_to_80": ranked_bursty_med[:8],
            "top8_evenly_dispersed_structural_candidates": ranked_even[:8],
        }
    return out


def run_exp18():
    print("\n=== EXP 18: PARAGRAPH COHERENCE & FIXED-BLOCK LEXICAL BURSTINESS (BEYOND LOCAL FST) ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]
    corpus_freq = Counter(t.word for ln in p_lines for t in ln.tokens)

    # Reconstruct paragraphs with `(word, (is_line1_in_para, zone))` strata
    all_folio_paras = defaultdict(list)
    cur_p = []
    prev_f = None
    line_in_p = 0
    for ln in p_lines:
        if ln.folio != prev_f or ln.is_para_start_line:
            if cur_p:
                all_folio_paras[prev_f].append(cur_p)
            cur_p = []
            prev_f = ln.folio
            line_in_p = 0
        else:
            line_in_p += 1
        nt = len(ln.tokens)
        for idx, t in enumerate(ln.tokens):
            z = "START" if idx == 0 else ("END" if idx == nt - 1 else "MID")
            cur_p.append((t.word, (line_in_p == 0, z)))
        if ln.is_para_end_line:
            if cur_p:
                all_folio_paras[ln.folio].append(cur_p)
            cur_p = []
            line_in_p = 0
    if cur_p:
        all_folio_paras[prev_f].append(cur_p)

    q20_folio_paras = {f: ps for f, ps in all_folio_paras.items() if fmeta.get(f, {}).get("Q") == "T"}
    para_all = evaluate_within_folio_paragraph_coherence(all_folio_paras, corpus_freq, n_perm=2000, seed=18)
    para_q20 = evaluate_within_folio_paragraph_coherence(q20_folio_paras, corpus_freq, n_perm=2000, seed=181)

    print(
        f"  [18A] Intra-Folio Paragraph Coherence (All {para_all['n_multi_para_folios']} multi-para folios, {para_all['n_paragraphs']} paras):\n"
        f"        All Words   : Same-Para={para_all['all_words_cooccurrence']['same_para_pct']:.4f}% vs Diff-Para={para_all['all_words_cooccurrence']['diff_para_same_folio_pct']:.4f}% "
        f"(Slot-Null={para_all['all_words_cooccurrence']['slot_stratified_null_same_para_pct']:.4f}%, z={para_all['all_words_cooccurrence']['z_score']:+.2f}, p={para_all['all_words_cooccurrence']['perm_p']:.4f})\n"
        f"        Rare(2..40) : Same-Para={para_all['rare_medium_words_2_to_40_cooccurrence']['same_para_pct']:.4f}% vs Diff-Para={para_all['rare_medium_words_2_to_40_cooccurrence']['diff_para_same_folio_pct']:.4f}% "
        f"(Ratio={para_all['rare_medium_words_2_to_40_cooccurrence']['ratio_same_over_diff_para']:.2f}x, z={para_all['rare_medium_words_2_to_40_cooccurrence']['z_score']:+.2f}, p={para_all['rare_medium_words_2_to_40_cooccurrence']['perm_p']:.4f})\n"
        f"        Quire 20 Recipes ({para_q20['n_multi_para_folios']} folios): Rare Same/Diff Ratio={para_q20['rare_medium_words_2_to_40_cooccurrence']['ratio_same_over_diff_para']:.2f}x "
        f"(z={para_q20['rare_medium_words_2_to_40_cooccurrence']['z_score']:+.2f}, p={para_q20['rare_medium_words_2_to_40_cooccurrence']['perm_p']:.4f})"
    )

    # 18B: Fixed-100-Word-Block Lexical Burstiness Across Strata & Generators
    streams = synthesize_benchmark_streams()
    words_all = [t.word for ln in p_lines for t in ln.tokens]
    words_A = [t.word for ln in p_lines if fmeta.get(ln.folio, {}).get("L") == "A" for t in ln.tokens]
    words_B = [t.word for ln in p_lines if fmeta.get(ln.folio, {}).get("L") == "B" for t in ln.tokens]
    words_Q20 = [t.word for ln in p_lines if fmeta.get(ln.folio, {}).get("Q") == "T" for t in ln.tokens]

    burst_table = {
        "Voynich_MS408_All_P": evaluate_fixed_block_burstiness(words_all, seed=1801),
        "Voynich_Currier_A_Only": evaluate_fixed_block_burstiness(words_A, seed=1802),
        "Voynich_Currier_B_Only": evaluate_fixed_block_burstiness(words_B, seed=1803),
        "Voynich_Quire20_SingleScribe3_Only": evaluate_fixed_block_burstiness(words_Q20, seed=1804),
        "Natural_Latin_Celsus": evaluate_fixed_block_burstiness([w for ln in streams["Natural_Latin_Celsus"] for w in ln], seed=1805),
        "Natural_OldItalian_Dante": evaluate_fixed_block_burstiness([w for ln in streams["Natural_OldItalian_Dante"] for w in ln], seed=1806),
        "Natural_Chinese_Pinyin_Bencao": evaluate_fixed_block_burstiness([w for ln in streams["Natural_Chinese_Pinyin_Bencao"] for w in ln], seed=1807),
        "Gen_LineReset_Domino_FST": evaluate_fixed_block_burstiness([w for ln in streams["Gen_LineReset_Domino_FST"] for w in ln], seed=1808),
        "Gen_Rugg_Cardan_Grille_Table": evaluate_fixed_block_burstiness([w for ln in streams["Gen_Rugg_Cardan_Grille_Table"] for w in ln], seed=1809),
    }

    for k, v in burst_table.items():
        print(
            f"  [18B] {k:36s} | Fano={v['obs_mean_fano_dispersion']:.3f} (null {v['shuffled_null_fano']:.3f}, z={v['fano_z_score']:+.2f}, p={v['fano_perm_p']:.4f}) "
            f"| RepeatBoost={v['church_gale_repeat_boost_ratio']:.2f}x ({v['obs_church_gale_p_ge2_given_ge1_pct']:.1f}% vs {v['null_church_gale_p_ge2_given_ge1_pct']:.1f}%)"
        )

    func_vs_content = extract_function_vs_content_candidates(lines, fmeta)

    out = {
        "18A_within_folio_paragraph_coherence": {
            "All_MultiParagraph_Folios": para_all,
            "Quire20_Starred_Recipes_Only": para_q20,
        },
        "18B_fixed_100word_block_burstiness_comparison": burst_table,
        "18C_unsupervised_function_vs_content_separation": func_vs_content,
    }
    (ROOT / "results/exp18_paragraph_and_burstiness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp18()
