#!/usr/bin/env python3
"""
Exp502: Atomic DAG-Block Vocabulary Compression, Entropy & Within-Folio Cohesion!

Recursively splits every MS 408 dual-peeled core stem at every Odd-learned
backward DAG step (`pos(c_i) > pos(c_{i+1})`) so that every resulting piece is
a 100% forward-ordered ATOMIC DAG BLOCK.
Measures:
  1. Vocabulary compression across all 34,685 prose core stems:
     Raw Words (6,961) -> Dual-Peeled Core (2,840) -> Atomic DAG Blocks (V_atomic).
  2. Block-level unigram entropy H1(block) and conditional bigram entropy H2(block)
     compared directly against Mandarin Pinyin syllables, Latin Celsus syllables,
     and Old Italian syllables (matched N=20,000 tokens)!
  3. Within-folio topic cohesion (1,000x permutation test) of Atomic DAG Blocks
     across Herbal-A, Balneo, and Q20.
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
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp486_syllabary_1char_per_syllable_latin_italian_compression_test import _syllabify
from exp489_compact_13to25_symbol_encoding_mechanisms_showdown import _load_words, _load_pinyin
from exp492_vowel_neutralized_consonant_skeleton_cohesion_and_compression import _same_folio_cohesion
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order

OUT_JSON = ROOT / "results" / "exp502_atomic_dag_block_vocabulary_compression_and_typology.json"


def _split_atomic(w: str, pos: dict[str, int], cset: set[str]) -> list[str]:
    if len(w) <= 1:
        return [w]
    blocks = []
    cur = w[0]
    for i in range(1, len(w)):
        a, b = w[i - 1], w[i]
        if a != b and a in cset and b in cset and pos[a] > pos[b]:
            blocks.append(cur)
            cur = b
        else:
            cur += b
    blocks.append(cur)
    return blocks


def _unit_stats(units: list[str], n_match: int = 20000) -> dict:
    u = units[:n_match]
    cnt = Counter(u)
    tot = max(len(u), 1)
    h1 = float(-sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0))

    bi = Counter()
    ctx = Counter()
    for i in range(len(u) - 1):
        bi[(u[i], u[i + 1])] += 1
        ctx[u[i]] += 1
    tot_bi = max(sum(bi.values()), 1)
    h2 = float(-sum((c / tot_bi) * math.log2(c / ctx[k[0]]) for k, c in bi.items() if c > 0))

    cum = 0
    v95 = 0
    for _, c in cnt.most_common():
        cum += c
        v95 += 1
        if cum / tot >= 0.95:
            break

    top50_cov = sum(c for _, c in cnt.most_common(50)) / tot * 100.0
    hapax_pct = sum(1 for c in cnt.values() if c == 1) / max(len(cnt), 1) * 100.0
    return {
        "n_tokens": len(u),
        "vocab_unique": len(cnt),
        "vocab_95pct_cov": int(v95),
        "top50_cov_pct": round(top50_cov, 2),
        "hapax_type_pct": round(hapax_pct, 2),
        "H1_bits": round(h1, 3),
        "H2_bits": round(h2, 3),
        "mean_unit_len_chars": round(float(np.mean([len(x) for x in u])), 3),
    }


def run_exp502() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    all_core = []
    sec_blocks = defaultdict(lambda: defaultdict(list))

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        for t in ln.tokens:
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            all_core.append(pl)
            if fn % 2 == 1:
                odd_core.append(pl)

    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    all_blocks = []
    n_splits_total = 0
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        sec = (
            "Herbal_A" if (ln.section == "H" and str(ln.language) == "A")
            else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        )
        for t in ln.tokens:
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            blks = _split_atomic(pl, pos, cset)
            if len(blks) > 1:
                n_splits_total += 1
            all_blocks.extend(blks)
            if sec in ("Herbal_A", "Balneo", "Q20"):
                sec_blocks[sec][ln.folio].extend(blks)

    # Benchmarks (matched 20,000 syllable/block tokens)
    lat = _load_words(ROOT / "data/corpora_compact/celsus_latin_words.txt", 12000)
    ita = _load_words(ROOT / "data/corpora_compact/italian_old_words.txt", 15000)
    pin = _load_pinyin(ROOT / "data/corpora_compact/pinyin_mandarin.tsv", 20000)

    lat_syls = [s for w in lat for s in _syllabify(w)]
    ita_syls = [s for w in ita for s in _syllabify(w)]

    comp_20k = {
        "MS408_Atomic_DAG_Blocks": _unit_stats(all_blocks, 20000),
        "MS408_DualPeeled_Core": _unit_stats(all_core, 20000),
        "Mandarin_Pinyin_Syllables": _unit_stats(pin, 20000),
        "Latin_Celsus_Syllables": _unit_stats(lat_syls, 20000),
        "Old_Italian_Syllables": _unit_stats(ita_syls, 20000),
    }

    cohesion = {
        sec: _same_folio_cohesion(sec_blocks[sec], n_perm=1000, seed=502 + i)
        for i, sec in enumerate(("Herbal_A", "Balneo", "Q20"))
    }

    full_cnt = Counter(all_blocks)
    out = {
        "experiment": "Exp502",
        "full_corpus_compression": {
            "n_core_stems_in": len(all_core),
            "n_core_stems_split": int(n_splits_total),
            "pct_core_stems_split": round(n_splits_total / max(len(all_core), 1) * 100.0, 2),
            "n_atomic_blocks_out": len(all_blocks),
            "mean_blocks_per_stem": round(len(all_blocks) / max(len(all_core), 1), 3),
            "vocab_core_stems": len(set(all_core)),
            "vocab_atomic_blocks": len(full_cnt),
            "vocab_reduction_pct": round((1.0 - len(full_cnt) / max(len(set(all_core)), 1)) * 100.0, 2),
            "top15_atomic_blocks": [[k, int(v)] for k, v in full_cnt.most_common(15)],
        },
        "matched_20k_unit_typology": comp_20k,
        "within_folio_cohesion": cohesion,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    fc = out["full_corpus_compression"]
    print(f"Exp502 (Atomic DAG-Block Compression & Typology) saved to {OUT_JSON}")
    print(f"  Full: {fc['vocab_core_stems']} core stems -> {fc['vocab_atomic_blocks']} atomic blocks (-{fc['vocab_reduction_pct']:.1f}%, {fc['pct_core_stems_split']:.1f}% split, {fc['mean_blocks_per_stem']:.2f} blk/stem)")
    for k, m in comp_20k.items():
        print(f"  {k:26s}: V={m['vocab_unique']:4d} | V95={m['vocab_95pct_cov']:3d} | Top50={m['top50_cov_pct']:5.1f}% | H1={m['H1_bits']:.2f}b | H2={m['H2_bits']:.2f}b | len={m['mean_unit_len_chars']:.2f}")
    for sec, c in cohesion.items():
        print(f"  Cohesion {sec:8s}: lift={c['lift']:.2f}x (p={c['perm_p']})")
    return out


if __name__ == "__main__":
    run_exp502()
