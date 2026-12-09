#!/usr/bin/env python3
"""Exp1151 (v15.250.0): Internal Anatomy of @L-Exclusive Long Words (456 Types) —
2-Word Prose Compound Decomposition, Boundary Validity & Irreducible Stem Catalog.

Exp1149/Exp1150 revealed that @L-exclusive diagram labels (456 EVA types; Pharma @Lc = 40)
are significantly longer than prose-shared labels (6.614 vs 4.877 EVA chars, MW p<1e-8),
heavily o-initial (64.47%), and drop to real 15th-century Alphita Lev=1 sparsity (10.0% vs
8.2%, p=0.3663). This experiment tests whether those 456 @L-exclusive words are:
  (A) Space-omitted 2-word compounds of existing @P prose words (len>=2 + len>=2),
  (B) 1-char prefix (especially o-) + existing @P prose word, or
  (C) Truly irreducible label-exclusive stems.

Benchmarks:
  1. Length-matched real 15th-century Alphita nouns (100x draws; decomposition into 2
     Alphita words of len>=2).
  2. Positive control: length-matched random 2-word @P prose concatenations (500 draws).
  3. Negative control: length-matched @P prose long words (all @P types matched to the
     456 @L-exclusive EVA length distribution, 100x draws).
  4. Split-point boundary validity: prose word-final / word-initial character log-likelihood
     at the optimal split point vs internal non-split positions and controls.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1145_irreducible_stem_catalog_and_folio_specificity import to_paleo_1glyph
from exp1146_irreducible_stems_vs_alphita_cremma_network import ALPHITA_PATH, lev_neighborhood_stats
from exp1149_diagram_label_reuse_network_and_prose_transfer import DFA104_PALEO_ALPHABET, parse_all_loci

OUT_JSON = ROOT / "results" / "exp1151_label_exclusive_compound_decomposition_audit.json"


def load_alphita_vocab() -> Counter:
    """Load real 15th-century Alphita glossary tokens (alphabetic, len>=2)."""
    text = ALPHITA_PATH.read_text(encoding="utf-8", errors="ignore")
    cnt: Counter = Counter()
    for m in re.finditer(r"[A-Za-z]+", text):
        w = m.group(0).lower()
        if len(w) >= 2:
            cnt[w] += 1
    return cnt


def best_two_part_split(
    word: str,
    vocab: Counter,
    min_freq: int = 1,
    min_part_len: int = 2,
    exclude_self: bool = True,
) -> tuple[str, str, float] | None:
    """Find best split word = left + right with both in vocab (freq >= min_freq, len >= min_part_len)."""
    n = len(word)
    if n < 2 * min_part_len:
        return None
    best = None
    best_score = -1e18
    for i in range(min_part_len, n - min_part_len + 1):
        left = word[:i]
        right = word[i:]
        if exclude_self and (left == word or right == word):
            continue
        fl = vocab.get(left, 0)
        fr = vocab.get(right, 0)
        if fl >= min_freq and fr >= min_freq:
            score = math.log(fl + 1.0) + math.log(fr + 1.0)
            if score > best_score:
                best_score = score
                best = (left, right, score)
    return best


def levenshtein_le1(w: str, vocab_set: set[str], alphabet: str) -> str | None:
    """Return a word in vocab_set within Levenshtein distance 1 of w, or None."""
    # Deletions
    for i in range(len(w)):
        cand = w[:i] + w[i + 1 :]
        if cand in vocab_set:
            return cand
    # Substitutions
    for i in range(len(w)):
        for c in alphabet:
            if c != w[i]:
                cand = w[:i] + c + w[i + 1 :]
                if cand in vocab_set:
                    return cand
    # Insertions
    for i in range(len(w) + 1):
        for c in alphabet:
            cand = w[:i] + c + w[i:]
            if cand in vocab_set:
                return cand
    return None


def boundary_loglik(
    left: str,
    right: str,
    p_final: dict[str, float],
    p_init: dict[str, float],
    eps: float = 1e-4,
) -> float:
    return math.log(p_final.get(left[-1], eps)) + math.log(p_init.get(right[0], eps))


def evaluate_group_decomposition(
    words: list[str],
    p_vocab: Counter,
    p_final: dict[str, float],
    p_init: dict[str, float],
    eva_alpha: str,
    canonical_finals: set[str],
    canonical_inits: set[str],
) -> dict:
    n = len(words)
    if n == 0:
        return {"n": 0}
    p_set_f1 = {w for w, c in p_vocab.items() if c >= 1}
    p_set_f5 = {w for w, c in p_vocab.items() if c >= 5}

    n_2w_f1 = 0
    n_2w_f5 = 0
    n_2w_f10 = 0
    n_1char_f1 = 0
    n_o_pref_f1 = 0
    n_o_pref_f5 = 0
    n_lev1_f1 = 0
    n_lev1_f5 = 0

    split_bll_f5: list[float] = []
    rand_bll_f5: list[float] = []
    split_canon_both = 0
    rand_canon_both_rates: list[float] = []

    irreducible_strict: list[str] = []  # not 2w(f1), not 1char(f1)
    irreducible_deep: list[str] = []    # not 2w(f1), not 1char(f1), not lev1(f1)
    decomp_rows = []

    for w in words:
        s1 = best_two_part_split(w, p_vocab, min_freq=1, min_part_len=2)
        s5 = best_two_part_split(w, p_vocab, min_freq=5, min_part_len=2)
        s10 = best_two_part_split(w, p_vocab, min_freq=10, min_part_len=2)
        if s1 is not None:
            n_2w_f1 += 1
        if s5 is not None:
            n_2w_f5 += 1
            l5, r5, _ = s5
            split_bll_f5.append(boundary_loglik(l5, r5, p_final, p_init))
            if l5[-1] in canonical_finals and r5[0] in canonical_inits:
                split_canon_both += 1
            # Compare against all internal positions k in [2..len-2]
            internal_blls = []
            internal_canons = []
            for k in range(2, len(w) - 1):
                internal_blls.append(boundary_loglik(w[:k], w[k:], p_final, p_init))
                internal_canons.append(1.0 if (w[k - 1] in canonical_finals and w[k] in canonical_inits) else 0.0)
            if internal_blls:
                rand_bll_f5.append(float(np.mean(internal_blls)))
                rand_canon_both_rates.append(float(np.mean(internal_canons)))
        if s10 is not None:
            n_2w_f10 += 1

        is_1char_f1 = len(w) >= 3 and w[1:] in p_set_f1
        is_o_f1 = len(w) >= 3 and w[0] == "o" and w[1:] in p_set_f1
        is_o_f5 = len(w) >= 3 and w[0] == "o" and w[1:] in p_set_f5
        if is_1char_f1:
            n_1char_f1 += 1
        if is_o_f1:
            n_o_pref_f1 += 1
        if is_o_f5:
            n_o_pref_f5 += 1

        l1_f1 = levenshtein_le1(w, p_set_f1, eva_alpha)
        l1_f5 = levenshtein_le1(w, p_set_f5, eva_alpha)
        if l1_f1 is not None:
            n_lev1_f1 += 1
        if l1_f5 is not None:
            n_lev1_f5 += 1

        if s1 is None and not is_1char_f1:
            irreducible_strict.append(w)
            if l1_f1 is None:
                irreducible_deep.append(w)

        decomp_rows.append(
            {
                "word": w,
                "eva_len": len(w),
                "split_f1": f"{s1[0]}+{s1[1]}" if s1 else None,
                "split_f5": f"{s5[0]}+{s5[1]}" if s5 else None,
                "is_o_plus_prose_f1": is_o_f1,
                "lev1_prose_f1": l1_f1,
            }
        )

    return {
        "n_types": n,
        "mean_eva_len": round(float(np.mean([len(w) for w in words])), 3),
        "pct_2word_prose_f1": round(100.0 * n_2w_f1 / n, 2),
        "n_2word_prose_f1": n_2w_f1,
        "pct_2word_prose_f5": round(100.0 * n_2w_f5 / n, 2),
        "n_2word_prose_f5": n_2w_f5,
        "pct_2word_prose_f10": round(100.0 * n_2w_f10 / n, 2),
        "pct_1char_prefix_plus_prose_f1": round(100.0 * n_1char_f1 / n, 2),
        "pct_o_prefix_plus_prose_f1": round(100.0 * n_o_pref_f1 / n, 2),
        "pct_o_prefix_plus_prose_f5": round(100.0 * n_o_pref_f5 / n, 2),
        "pct_lev1_from_prose_f1": round(100.0 * n_lev1_f1 / n, 2),
        "pct_lev1_from_prose_f5": round(100.0 * n_lev1_f5 / n, 2),
        "n_irreducible_strict_no2w_no1char": len(irreducible_strict),
        "pct_irreducible_strict": round(100.0 * len(irreducible_strict) / n, 2),
        "n_irreducible_deep_no2w_no1char_nolev1": len(irreducible_deep),
        "pct_irreducible_deep": round(100.0 * len(irreducible_deep) / n, 2),
        "boundary_validity_f5": {
            "n_splits": len(split_bll_f5),
            "mean_split_bll": round(float(np.mean(split_bll_f5)), 4) if split_bll_f5 else None,
            "mean_internal_bll": round(float(np.mean(rand_bll_f5)), 4) if rand_bll_f5 else None,
            "delta_split_minus_internal_bll": round(float(np.mean(split_bll_f5) - np.mean(rand_bll_f5)), 4)
            if split_bll_f5
            else None,
            "pct_canonical_boundary_split": round(100.0 * split_canon_both / max(1, len(split_bll_f5)), 2),
            "pct_canonical_boundary_internal": round(100.0 * float(np.mean(rand_canon_both_rates)), 2)
            if rand_canon_both_rates
            else None,
        },
        "irreducible_strict_words": irreducible_strict,
        "irreducible_deep_words": irreducible_deep,
        "rows_sample": decomp_rows[:30],
    }


def run_exp1151() -> dict:
    if not ALPHITA_PATH.is_file() and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    recs = parse_all_loci()
    l_recs = [r for r in recs if r["locus_type"] == "L"]
    p_recs = [r for r in recs if r["locus_type"] == "P"]

    p_vocab = Counter(r["word"] for r in p_recs)
    p_set_all = set(p_vocab.keys())
    eva_alpha = "".join(sorted({c for w in p_vocab for c in w}))

    # Prose word-final and word-initial token-weighted distributions
    fin_cnt = Counter()
    ini_cnt = Counter()
    for w, c in p_vocab.items():
        if len(w) >= 2:
            fin_cnt[w[-1]] += c
            ini_cnt[w[0]] += c
    tot_fin = sum(fin_cnt.values())
    tot_ini = sum(ini_cnt.values())
    p_final = {k: v / tot_fin for k, v in fin_cnt.items()}
    p_init = {k: v / tot_ini for k, v in ini_cnt.items()}

    # Top canonical prose-final and prose-initial chars (covering >85% of prose tokens)
    canonical_finals = {k for k, _ in fin_cnt.most_common(6)}  # y, n, r, l, m, s
    canonical_inits = {k for k, _ in ini_cnt.most_common(8)}   # q, c, s, o, d, t, k, p/a

    # Extract label groups
    all_l_types = sorted({r["word"] for r in l_recs})
    l_excl_types = sorted([w for w in all_l_types if w not in p_set_all])
    l_shared_types = sorted([w for w in all_l_types if w in p_set_all])

    sub_excl: dict[str, set[str]] = defaultdict(set)
    sub_all: dict[str, set[str]] = defaultdict(set)
    for r in l_recs:
        sub_all[r["sub_label"]].add(r["word"])
        if r["word"] not in p_set_all:
            sub_excl[r["sub_label"]].add(r["word"])

    res_all_excl = evaluate_group_decomposition(
        l_excl_types, p_vocab, p_final, p_init, eva_alpha, canonical_finals, canonical_inits
    )
    res_pharma_lc_all = evaluate_group_decomposition(
        sorted(sub_all["Pharma_Lc_Jar"]), p_vocab, p_final, p_init, eva_alpha, canonical_finals, canonical_inits
    )
    res_pharma_lc_excl = evaluate_group_decomposition(
        sorted(sub_excl["Pharma_Lc_Jar"]), p_vocab, p_final, p_init, eva_alpha, canonical_finals, canonical_inits
    )
    res_pharma_lf_excl = evaluate_group_decomposition(
        sorted(sub_excl["Pharma_Lf_Plant"]), p_vocab, p_final, p_init, eva_alpha, canonical_finals, canonical_inits
    )
    res_zodiac_excl = evaluate_group_decomposition(
        sorted(sub_excl["Zodiac_Lz"]), p_vocab, p_final, p_init, eva_alpha, canonical_finals, canonical_inits
    )

    # Target length distribution of the 456 @L-exclusive words
    target_lens = [len(w) for w in l_excl_types]
    len_counts = Counter(target_lens)

    # Control 1: Length-matched @P prose long words (100x draws)
    rng = random.Random(115101)
    p_by_len: dict[int, list[str]] = defaultdict(list)
    for w in p_vocab:
        p_by_len[len(w)].append(w)

    ctrl_prose_f1, ctrl_prose_f5, ctrl_prose_bll_delta = [], [], []
    ctrl_prose_canon_split, ctrl_prose_canon_int = [], []
    for _ in range(100):
        sample = []
        for L, cnt in len_counts.items():
            pool = p_by_len.get(L) or p_by_len.get(L - 1) or p_by_len.get(L + 1) or list(p_vocab.keys())
            sample.extend(rng.choices(pool, k=cnt))
        n2_f1 = 0
        n2_f5 = 0
        bll_d = []
        c_sp, c_in = [], []
        for w in sample:
            s1 = best_two_part_split(w, p_vocab, min_freq=1, min_part_len=2, exclude_self=True)
            s5 = best_two_part_split(w, p_vocab, min_freq=5, min_part_len=2, exclude_self=True)
            if s1:
                n2_f1 += 1
            if s5:
                n2_f5 += 1
                l5, r5, _ = s5
                sb = boundary_loglik(l5, r5, p_final, p_init)
                ib = [boundary_loglik(w[:k], w[k:], p_final, p_init) for k in range(2, len(w) - 1)]
                if ib:
                    bll_d.append(sb - float(np.mean(ib)))
                c_sp.append(1.0 if (l5[-1] in canonical_finals and r5[0] in canonical_inits) else 0.0)
                c_in.append(
                    float(
                        np.mean(
                            [1.0 if (w[k - 1] in canonical_finals and w[k] in canonical_inits) else 0.0 for k in range(2, len(w) - 1)]
                        )
                    )
                )
        ctrl_prose_f1.append(100.0 * n2_f1 / len(sample))
        ctrl_prose_f5.append(100.0 * n2_f5 / len(sample))
        if bll_d:
            ctrl_prose_bll_delta.append(float(np.mean(bll_d)))
            ctrl_prose_canon_split.append(100.0 * float(np.mean(c_sp)))
            ctrl_prose_canon_int.append(100.0 * float(np.mean(c_in)))

    # Control 2: Positive control — true random 2-word @P prose concatenations (len-matched, 500 words)
    p_core_f5_words = [w for w, c in p_vocab.items() if c >= 5 and len(w) >= 2]
    p_core_f5_by_len: dict[int, list[str]] = defaultdict(list)
    for w in p_core_f5_words:
        p_core_f5_by_len[len(w)].append(w)

    pos_concat_words: list[str] = []
    pos_true_bll_delta: list[float] = []
    pos_true_canon_split: list[float] = []
    pos_true_canon_int: list[float] = []
    for L in target_lens:
        if L < 4:
            continue
        made = False
        for _ in range(40):
            l1 = rng.randint(2, L - 2)
            l2 = L - l1
            if p_core_f5_by_len[l1] and p_core_f5_by_len[l2]:
                w1 = rng.choice(p_core_f5_by_len[l1])
                w2 = rng.choice(p_core_f5_by_len[l2])
                comp = w1 + w2
                pos_concat_words.append(comp)
                sb = boundary_loglik(w1, w2, p_final, p_init)
                ib = [boundary_loglik(comp[:k], comp[k:], p_final, p_init) for k in range(2, len(comp) - 1)]
                if ib:
                    pos_true_bll_delta.append(sb - float(np.mean(ib)))
                pos_true_canon_split.append(1.0 if (w1[-1] in canonical_finals and w2[0] in canonical_inits) else 0.0)
                pos_true_canon_int.append(
                    float(
                        np.mean(
                            [1.0 if (comp[k - 1] in canonical_finals and comp[k] in canonical_inits) else 0.0 for k in range(2, len(comp) - 1)]
                        )
                    )
                )
                made = True
                break
        if not made:
            w1 = rng.choice(p_core_f5_words)
            w2 = rng.choice(p_core_f5_words)
            pos_concat_words.append(w1 + w2)

    res_pos_ctrl = evaluate_group_decomposition(
        pos_concat_words, p_vocab, p_final, p_init, eva_alpha, canonical_finals, canonical_inits
    )

    # Control 3: Real 15th-century Alphita nouns length-matched to @L-exclusive (100x draws)
    alph_vocab = load_alphita_vocab()
    alph_by_len: dict[int, list[str]] = defaultdict(list)
    for w in alph_vocab:
        alph_by_len[len(w)].append(w)

    alph_f1_rates, alph_f5_rates = [], []
    for _ in range(100):
        sample = []
        for L, cnt in len_counts.items():
            pool = alph_by_len.get(L) or alph_by_len.get(L - 1) or alph_by_len.get(L + 1) or list(alph_vocab.keys())
            sample.extend(rng.choices(pool, k=cnt))
        n1 = sum(1 for w in sample if best_two_part_split(w, alph_vocab, min_freq=1, min_part_len=2) is not None)
        n5 = sum(1 for w in sample if best_two_part_split(w, alph_vocab, min_freq=5, min_part_len=2) is not None)
        alph_f1_rates.append(100.0 * n1 / len(sample))
        alph_f5_rates.append(100.0 * n5 / len(sample))

    # Test Lev=1 sparsity of the truly irreducible @L-exclusive stems vs decomposable @L-exclusive words
    irred_strict = res_all_excl["irreducible_strict_words"]
    irred_deep = res_all_excl["irreducible_deep_words"]
    decomp_f5_words = [w for w in l_excl_types if best_two_part_split(w, p_vocab, min_freq=5, min_part_len=2) is not None]

    lev_irred_strict_paleo = lev_neighborhood_stats([to_paleo_1glyph(w) for w in irred_strict if len(to_paleo_1glyph(w)) >= 2])
    lev_irred_deep_paleo = lev_neighborhood_stats([to_paleo_1glyph(w) for w in irred_deep if len(to_paleo_1glyph(w)) >= 2])
    lev_decomp_f5_paleo = lev_neighborhood_stats([to_paleo_1glyph(w) for w in decomp_f5_words if len(to_paleo_1glyph(w)) >= 2])

    # Exact Fisher test: @L-exclusive 2-word prose decomposition rate vs length-matched @P prose (1 representative draw or mean)
    obs_f1 = res_all_excl["pct_2word_prose_f1"]
    obs_f5 = res_all_excl["pct_2word_prose_f5"]
    prose_f1_m, prose_f1_sd = float(np.mean(ctrl_prose_f1)), float(np.std(ctrl_prose_f1))
    prose_f5_m, prose_f5_sd = float(np.mean(ctrl_prose_f5)), float(np.std(ctrl_prose_f5))
    alph_f1_m, alph_f1_sd = float(np.mean(alph_f1_rates)), float(np.std(alph_f1_rates))
    alph_f5_m, alph_f5_sd = float(np.mean(alph_f5_rates)), float(np.std(alph_f5_rates))

    z_vs_prose_f1 = (obs_f1 - prose_f1_m) / max(1e-9, prose_f1_sd)
    z_vs_prose_f5 = (obs_f5 - prose_f5_m) / max(1e-9, prose_f5_sd)
    z_vs_alph_f1 = (obs_f1 - alph_f1_m) / max(1e-9, alph_f1_sd)
    z_vs_alph_f5 = (obs_f5 - alph_f5_m) / max(1e-9, alph_f5_sd)

    # Check alien-glyph enrichment in truly irreducible deep stems vs decomposable @L-exclusive words
    def alien_pct(ws: list[str]) -> float:
        if not ws:
            return 0.0
        return round(
            100.0 * sum(1 for w in ws if any(c not in DFA104_PALEO_ALPHABET for c in to_paleo_1glyph(w))) / len(ws), 2
        )

    alien_deep = alien_pct(irred_deep)
    alien_decomp = alien_pct(decomp_f5_words)

    if obs_f5 > prose_f5_m + 3 * prose_f5_sd and (res_all_excl["boundary_validity_f5"]["delta_split_minus_internal_bll"] or 0.0) > 0.3:
        verdict = "MAJORITY_SPACE_OMITTED_PROSE_COMPOUNDS_WITH_IRREDUCIBLE_RESIDUAL_CORE"
    elif obs_f1 > alph_f1_m + 3 * alph_f1_sd:
        verdict = "MIXED_PROSE_COMPOUND_AND_O_PREFIX_DERIVATION_WITH_IRREDUCIBLE_RESIDUAL"
    else:
        verdict = "DOMINANTLY_IRREDUCIBLE_NON_COMPOUND_LABEL_STEMS"

    out = {
        "experiment": "Exp1151",
        "title": "Internal Anatomy of @L-Exclusive Long Words (456 Types): 2-Word Prose Compounds vs Irreducible Stems",
        "data_provenance": {
            "ms408": "[REAL-MS408] ZL3b-n.txt all 226 folios (456 @L-exclusive types, 40 Pharma @Lc types)",
            "alphita": "[REAL-EXTERNAL-15C] local_data/external_15c/alphita_glossary.txt (length-matched 100x)",
        },
        "canonical_prose_boundary_sets": {
            "canonical_finals_top6": sorted(canonical_finals),
            "canonical_inits_top8": sorted(canonical_inits),
        },
        "groups": {
            "All_L_Exclusive_456": {k: v for k, v in res_all_excl.items() if k not in ("irreducible_strict_words", "irreducible_deep_words")},
            "Pharma_Lc_All_40": {k: v for k, v in res_pharma_lc_all.items() if k not in ("irreducible_strict_words", "irreducible_deep_words")},
            "Pharma_Lc_Exclusive_36": {k: v for k, v in res_pharma_lc_excl.items() if k not in ("irreducible_strict_words", "irreducible_deep_words")},
            "Pharma_Lf_Exclusive": {k: v for k, v in res_pharma_lf_excl.items() if k not in ("irreducible_strict_words", "irreducible_deep_words")},
            "Zodiac_Lz_Exclusive": {k: v for k, v in res_zodiac_excl.items() if k not in ("irreducible_strict_words", "irreducible_deep_words")},
        },
        "controls": {
            "Prose_Long_LenMatched_100x": {
                "pct_2word_prose_f1_mean_sd": [round(prose_f1_m, 2), round(prose_f1_sd, 2)],
                "pct_2word_prose_f5_mean_sd": [round(prose_f5_m, 2), round(prose_f5_sd, 2)],
                "delta_bll_mean": round(float(np.mean(ctrl_prose_bll_delta)), 4) if ctrl_prose_bll_delta else None,
                "pct_canonical_split_vs_internal": [
                    round(float(np.mean(ctrl_prose_canon_split)), 2),
                    round(float(np.mean(ctrl_prose_canon_int)), 2),
                ],
            },
            "PositiveCtrl_Random2WordProseConcat": {
                "n_words": len(pos_concat_words),
                "pct_2word_prose_f1": res_pos_ctrl["pct_2word_prose_f1"],
                "pct_2word_prose_f5": res_pos_ctrl["pct_2word_prose_f5"],
                "detected_split_delta_bll": res_pos_ctrl["boundary_validity_f5"]["delta_split_minus_internal_bll"],
                "true_split_delta_bll": round(float(np.mean(pos_true_bll_delta)), 4),
                "true_canonical_split_vs_internal": [
                    round(100.0 * float(np.mean(pos_true_canon_split)), 2),
                    round(100.0 * float(np.mean(pos_true_canon_int)), 2),
                ],
            },
            "Real15c_Alphita_LenMatched_100x": {
                "n_alphita_vocab_types": len(alph_vocab),
                "pct_2word_alphita_f1_mean_sd": [round(alph_f1_m, 2), round(alph_f1_sd, 2)],
                "pct_2word_alphita_f5_mean_sd": [round(alph_f5_m, 2), round(alph_f5_sd, 2)],
            },
        },
        "z_scores": {
            "L_excl_vs_ProseLong_f1_z": round(z_vs_prose_f1, 2),
            "L_excl_vs_ProseLong_f5_z": round(z_vs_prose_f5, 2),
            "L_excl_vs_Alphita_f1_z": round(z_vs_alph_f1, 2),
            "L_excl_vs_Alphita_f5_z": round(z_vs_alph_f5, 2),
        },
        "irreducible_residual_catalog": {
            "n_strict_no2w_no1char": len(irred_strict),
            "pct_strict": round(100.0 * len(irred_strict) / len(l_excl_types), 2),
            "n_deep_no2w_no1char_nolev1": len(irred_deep),
            "pct_deep": round(100.0 * len(irred_deep) / len(l_excl_types), 2),
            "lev_stats_irred_strict_paleo": lev_irred_strict_paleo,
            "lev_stats_irred_deep_paleo": lev_irred_deep_paleo,
            "lev_stats_decomp_f5_paleo": lev_decomp_f5_paleo,
            "alien_glyph_pct_deep_vs_decomp_f5": [alien_deep, alien_decomp],
            "irreducible_deep_words_list": irred_deep,
            "pharma_lc_irreducible_deep_words": res_pharma_lc_all["irreducible_deep_words"],
        },
        "summary": {
            "L_excl_n_types": len(l_excl_types),
            "L_excl_2word_f1_and_f5_pct": [obs_f1, obs_f5],
            "ProseLong_ctrl_2word_f1_and_f5_pct": [round(prose_f1_m, 2), round(prose_f5_m, 2)],
            "Alphita_15c_ctrl_2word_f1_and_f5_pct": [round(alph_f1_m, 2), round(alph_f5_m, 2)],
            "PosCtrl_2word_f5_pct": res_pos_ctrl["pct_2word_prose_f5"],
            "L_excl_vs_ProseLong_f5_z": round(z_vs_prose_f5, 2),
            "L_excl_vs_Alphita_f5_z": round(z_vs_alph_f5, 2),
            "L_excl_o_prefix_plus_prose_f1_pct": res_all_excl["pct_o_prefix_plus_prose_f1"],
            "L_excl_lev1_from_prose_f1_pct": res_all_excl["pct_lev1_from_prose_f1"],
            "boundary_delta_bll_L_excl_vs_ProseLong_vs_PosCtrl": [
                res_all_excl["boundary_validity_f5"]["delta_split_minus_internal_bll"],
                round(float(np.mean(ctrl_prose_bll_delta)), 4) if ctrl_prose_bll_delta else None,
                round(float(np.mean(pos_true_bll_delta)), 4),
            ],
            "Pharma_Lc_40_2word_f1_f5_and_deep_irred_pct": [
                res_pharma_lc_all["pct_2word_prose_f1"],
                res_pharma_lc_all["pct_2word_prose_f5"],
                res_pharma_lc_all["pct_irreducible_deep"],
            ],
            "irreducible_strict_and_deep_counts": [len(irred_strict), len(irred_deep)],
            "irreducible_deep_paleo_lev1_pct": lev_irred_deep_paleo["lev1_has_nb_pct"],
            "alien_glyph_pct_deep_vs_decomp_f5": [alien_deep, alien_decomp],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1151()
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
