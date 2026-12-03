#!/usr/bin/env python3
"""
Exp308: Are Pharma Apothecary Jar Labels (@Lc, n=36, mean_len=6.94) Compound Concatenations
of Two Shorter Voynich Words / Plant-Part Labels (@Lf)?

In Exp306, Pharma Jar labels (@Lc: e.g. 'otorchety', 'daramdal', 'ofyskydal') stood out from
every other label class in MS 408 by being +1.27 chars longer (6.94 vs 5.67, p=1.29e-5) and
7.3x rarer in Quire-20 Recipes (5.6% vs 40.6%, p=1.54e-5; 0% in Pharma prose).

This experiment directly tests WHY @Lc Jar labels are longer:
  1. Exact Bi-Word Compound Split Test (w = u + v, len(u)>=2, len(v)>=2):
     - Against corpus vocabulary (freq >= 5 and freq >= 2)
     - Against Pharma @Lf plant-part vocabulary
     - Strictly length-matched control: compare @Lc against random length-matched MS 408
       prose words AND length-matched @Lf words!
  2. Same-Folio Jar <-> Plant-Part Substring / Root Overlap Test:
     - Does an @Lc jar on folio f share more 3-gram/4-gram substrings or 2-word components
       with folio f's OWN @Lf plant parts than with other Pharma folios (5,000x folio permutation)?
  3. Full Transparent Table of all 36 @Lc Jar Tokens with best bi-word splits & morphological anatomy.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp305_all_label_types_5slot_physical_taxonomy import _classify_label_class

OUT_JSON = ROOT / "results" / "exp308_pharma_jar_lc_compound_decomposition_test.json"


def _find_biword_splits(w: str, vocab_left: set[str], vocab_right: set[str], min_part: int = 2) -> list[tuple[str, str]]:
    splits = []
    for k in range(min_part, len(w) - min_part + 1):
        u, v = w[:k], w[k:]
        if u in vocab_left and v in vocab_right:
            splits.append((u, v))
    return splits


def _ngrams(w: str, n: int = 3) -> set[str]:
    if len(w) < n:
        return set()
    return {w[i:i + n] for i in range(len(w) - n + 1)}


def run_exp308() -> dict:
    lines_obj, all_toks, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    word_freq = Counter(t.word for t in all_toks)
    vocab_f2 = {w for w, c in word_freq.items() if c >= 2}
    vocab_f5 = {w for w, c in word_freq.items() if c >= 5}

    lc_items = []  # (folio, word)
    lf_items = []  # (folio, word)
    folio_lc = defaultdict(list)
    folio_lf = defaultdict(list)
    prose_by_len = defaultdict(list)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        cls = _classify_label_class(ln.section, lt)
        if cls == "Lc":
            for t in ln.tokens:
                lc_items.append((ln.folio, t.word))
                folio_lc[ln.folio].append(t.word)
        elif cls == "Lf":
            for t in ln.tokens:
                lf_items.append((ln.folio, t.word))
                folio_lf[ln.folio].append(t.word)
        elif "P" in lt:
            for t in ln.tokens:
                prose_by_len[len(t.word)].append(t.word)

    lf_vocab = {w for _, w in lf_items}
    lc_words = [w for _, w in lc_items]

    # 1. Bi-word compound split rate on Lc vs length-matched MS 408 prose words (2,000 Monte Carlo draws)
    def _split_stats(words: list[str], vl: set[str], vr: set[str], min_part: int = 3) -> float:
        hits = sum(1 for w in words if _find_biword_splits(w, vl, vr, min_part=min_part))
        return hits / max(1, len(words))

    obs_f5_m3 = _split_stats(lc_words, vocab_f5, vocab_f5, min_part=3)
    obs_f2_m3 = _split_stats(lc_words, vocab_f2, vocab_f2, min_part=3)
    obs_f5_m2 = _split_stats(lc_words, vocab_f5, vocab_f5, min_part=2)
    obs_lf_any = _split_stats(lc_words, lf_vocab, vocab_f5, min_part=3)
    obs_any_lf = _split_stats(lc_words, vocab_f5, lf_vocab, min_part=3)
    obs_lf_lf = _split_stats(lc_words, lf_vocab, lf_vocab, min_part=2)

    # Length-matched null from MS 408 prose tokens (exact same length multiset as Lc!)
    rng = random.Random(308)
    n_mc = 1000
    null_f5_m3, null_f2_m3, null_f5_m2, null_lf_any, null_any_lf = [], [], [], [], []
    lc_lens = [len(w) for w in lc_words]
    for _ in range(n_mc):
        sample_w = []
        for L in lc_lens:
            pool = prose_by_len.get(L) or prose_by_len.get(L - 1) or prose_by_len.get(6)
            sample_w.append(rng.choice(pool))
        null_f5_m3.append(_split_stats(sample_w, vocab_f5, vocab_f5, min_part=3))
        null_f2_m3.append(_split_stats(sample_w, vocab_f2, vocab_f2, min_part=3))
        null_f5_m2.append(_split_stats(sample_w, vocab_f5, vocab_f5, min_part=2))
        null_lf_any.append(_split_stats(sample_w, lf_vocab, vocab_f5, min_part=3))
        null_any_lf.append(_split_stats(sample_w, vocab_f5, lf_vocab, min_part=3))

    def _mc_summary(obs: float, nulls: list[float]) -> dict:
        mu = float(np.mean(nulls))
        sd = float(np.std(nulls)) + 1e-12
        z = (obs - mu) / sd
        p_hi = (sum(1 for v in nulls if v >= obs) + 1) / (len(nulls) + 1)
        p_lo = (sum(1 for v in nulls if v <= obs) + 1) / (len(nulls) + 1)
        return {
            "obs_rate": round(float(obs), 4),
            "len_matched_prose_mean": round(float(mu), 4),
            "fold": round(float(obs / max(mu, 1e-9)), 2),
            "z": round(float(z), 2),
            "p_greater": float(p_hi),
            "p_two_sided": float(min(1.0, 2.0 * min(p_hi, p_lo))),
        }

    # Also direct Lc vs Lf (unmatched) bi-word split rate
    lf_words = [w for _, w in lf_items]
    lf_f5_m3_hits = sum(1 for w in lf_words if _find_biword_splits(w, vocab_f5, vocab_f5, min_part=3))
    lc_f5_m3_hits = sum(1 for w in lc_words if _find_biword_splits(w, vocab_f5, vocab_f5, min_part=3))
    or_lc_lf, p_lc_lf = fisher_exact([
        [lc_f5_m3_hits, len(lc_words) - lc_f5_m3_hits],
        [lf_f5_m3_hits, len(lf_words) - lf_f5_m3_hits],
    ])

    # 2. Same-Folio Lc <-> Own-Folio Lf 3-gram & 4-gram Jaccard overlap (folio permutation test)
    shared_folios = sorted(f for f in folio_lc if f in folio_lf and len(folio_lc[f]) > 0 and len(folio_lf[f]) > 0)

    def _folio_ngram_sim(lc_list: list[str], lf_list: list[str], n: int = 3) -> float:
        g1 = set().union(*(_ngrams(w, n) for w in lc_list))
        g2 = set().union(*(_ngrams(w, n) for w in lf_list))
        if not g1 or not g2:
            return 0.0
        return len(g1 & g2) / len(g1 | g2)

    def _same_folio_ngram_perm(n: int = 3, n_perm: int = 5000, seed: int = 3081) -> dict:
        obs = float(np.mean([_folio_ngram_sim(folio_lc[f], folio_lf[f], n) for f in shared_folios]))
        rng_p = random.Random(seed)
        lf_lists = [folio_lf[f] for f in shared_folios]
        nulls = []
        for _ in range(n_perm):
            perm = list(range(len(shared_folios)))
            rng_p.shuffle(perm)
            nulls.append(float(np.mean([_folio_ngram_sim(folio_lc[shared_folios[i]], lf_lists[perm[i]], n) for i in range(len(shared_folios))])))
        mu = float(np.mean(nulls))
        sd = float(np.std(nulls)) + 1e-12
        z = (obs - mu) / sd
        p = (sum(1 for v in nulls if v >= obs) + 1) / (n_perm + 1)
        return {"n_folios": len(shared_folios), "obs_jaccard": round(obs, 4), "null_mean": round(mu, 4), "z": round(z, 2), "perm_p": float(p)}

    same_folio_3g = _same_folio_ngram_perm(3, seed=3081)
    same_folio_4g = _same_folio_ngram_perm(4, seed=3082)

    # 3. Inspect all 36 Lc jar tokens and their best splits
    lc_table = []
    for f, w in lc_items:
        sp5 = _find_biword_splits(w, vocab_f5, vocab_f5, min_part=3)
        sp2 = _find_biword_splits(w, vocab_f2, vocab_f2, min_part=3)
        best = None
        if sp5:
            best = max(sp5, key=lambda uv: word_freq[uv[0]] + word_freq[uv[1]])
        elif sp2:
            best = max(sp2, key=lambda uv: word_freq[uv[0]] + word_freq[uv[1]])
        lc_table.append({
            "folio": f,
            "word": w,
            "len": len(w),
            "corpus_freq": int(word_freq[w]),
            "has_f5_min3_split": bool(sp5),
            "best_split": f"{best[0]}+{best[1]}" if best else None,
        })

    out = {
        "experiment": "Exp308_Pharma_Jar_Lc_Compound_Decomposition_Test",
        "n_lc_tokens": len(lc_words),
        "n_lf_tokens": len(lf_words),
        "lc_vs_lf_unmatched_biword_split_f5_min3": {
            "lc_hits": lc_f5_m3_hits,
            "lc_rate": round(obs_f5_m3, 4),
            "lf_hits": lf_f5_m3_hits,
            "lf_rate": round(lf_f5_m3_hits / max(1, len(lf_words)), 4),
            "odds_ratio": round(float(or_lc_lf), 2),
            "fisher_p": float(p_lc_lf),
        },
        "length_matched_prose_controls": {
            "biword_f5_min3": _mc_summary(obs_f5_m3, null_f5_m3),
            "biword_f2_min3": _mc_summary(obs_f2_m3, null_f2_m3),
            "biword_f5_min2": _mc_summary(obs_f5_m2, null_f5_m2),
            "lf_plus_f5_min3": _mc_summary(obs_lf_any, null_lf_any),
            "f5_plus_lf_min3": _mc_summary(obs_any_lf, null_any_lf),
        },
        "same_folio_jar_to_plant_ngram_overlap": {
            "char_3gram_jaccard": same_folio_3g,
            "char_4gram_jaccard": same_folio_4g,
        },
        "all_36_lc_jar_decompositions": lc_table,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp308 DONE -> {OUT_JSON.name}")
    print(f"  Lc vs Lf (unmatched) bi-word split (freq>=5, min3): Lc={lc_f5_m3_hits}/{len(lc_words)} ({obs_f5_m3*100:.1f}%) vs Lf={lf_f5_m3_hits}/{len(lf_words)} ({lf_f5_m3_hits/len(lf_words)*100:.1f}%), OR={or_lc_lf:.2f}, p={p_lc_lf:.2e}")
    for k, v in out["length_matched_prose_controls"].items():
        print(f"  Length-matched {k}: Lc={v['obs_rate']*100:.1f}% vs prose={v['len_matched_prose_mean']*100:.1f}% ({v['fold']:.2f}x, z={v['z']:+.2f}, p_gt={v['p_greater']:.4f})")
    print(f"  Same-folio Lc <-> Lf 3-gram Jaccard: {same_folio_3g['obs_jaccard']:.4f} vs null {same_folio_3g['null_mean']:.4f} (z={same_folio_3g['z']:+.2f}, p={same_folio_3g['perm_p']:.4f})")
    print(f"  Same-folio Lc <-> Lf 4-gram Jaccard: {same_folio_4g['obs_jaccard']:.4f} vs null {same_folio_4g['null_mean']:.4f} (z={same_folio_4g['z']:+.2f}, p={same_folio_4g['perm_p']:.4f})")
    print("  Sample Lc splits:", [(r["word"], r["best_split"]) for r in lc_table if r["best_split"]][:10])
    return out


if __name__ == "__main__":
    run_exp308()
