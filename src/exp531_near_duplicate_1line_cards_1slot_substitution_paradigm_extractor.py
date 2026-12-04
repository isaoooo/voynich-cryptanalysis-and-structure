#!/usr/bin/env python3
"""
Exp531: Minimal-Pair 1-Line Card Substitution Extractor — Discovering
Interchangeable Pure-68 Root Couples ([A, B, X, D] <-> [A, B, Y, D])!

Searches all MS 408 prose lines (encoded as pure-68 root sequences of length
L = 4..8) for exact 1-slot minimal pairs: two lines of identical length that
match on L-1 aligned positions and differ at EXACTLY ONE slot (X <-> Y).
Tests:
  1. How many exact 1-slot minimal-pair line couples occur across Odd vs Even folios?
  2. Blind Odd -> Even distributional validation: do root couples (X, Y) extracted
     as minimal-pair substitutes strictly on Odd folios have significantly HIGHER
     Blind Even-folio context cosine similarity than random root pairs (Mann-Whitney U)?
  3. Export Top-15 most frequent interchangeable root-pair substitutions!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp531_near_duplicate_1line_cards_1slot_substitution_paradigm_extractor.json"


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in keys)
    n1 = float(np.sqrt(sum(v * v for v in c1.values())))
    n2 = float(np.sqrt(sum(v * v for v in c2.values())))
    return float(num / max(n1 * n2, 1e-9))


def _extract_1slot_pairs(seqs: list[tuple[str, ...]]) -> Counter:
    # Group by (length, masked_tuple_with_slot_j_blanked) -> exact O(N*L) minimal-pair finder!
    pair_cnt = Counter()
    by_len = defaultdict(list)
    for s in seqs:
        if 4 <= len(s) <= 8:
            by_len[len(s)].append(s)

    for L, slist in by_len.items():
        # Deduplicate exact identical lines so we count distinct minimal-pair frames
        uniq_s = sorted(set(slist))
        for j in range(L):
            buckets = defaultdict(list)
            for s in uniq_s:
                key = s[:j] + ("*",) + s[j + 1:]
                buckets[key].append(s[j])
            for vals in buckets.values():
                if len(vals) >= 2:
                    uvals = sorted(set(vals))
                    for a_i in range(len(uvals)):
                        for b_i in range(a_i + 1, len(uvals)):
                            pair_cnt[(uvals[a_i], uvals[b_i])] += 1
    return pair_cnt


def run_exp531() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    parsed = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 4:
            continue
        is_odd = (_fnum(ln.folio) % 2 == 1)
        tb = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset) for t in ln.tokens]
        for blks in tb:
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        parsed.append((is_odd, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = [b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50)]
    rset = set(roots68)

    all_seqs, odd_seqs, even_seqs = [], [], []
    even_ctx = defaultdict(Counter)
    for is_odd, tb in parsed:
        seq = tuple(cands[-1] for blks in tb if (cands := [b for b in blks if b in rset]))
        if len(seq) < 4:
            continue
        all_seqs.append(seq)
        if is_odd:
            odd_seqs.append(seq)
        else:
            even_seqs.append(seq)
            for j, r in enumerate(seq):
                if j > 0:
                    even_ctx[r]["L:" + seq[j - 1]] += 1
                if j + 1 < len(seq):
                    even_ctx[r]["R:" + seq[j + 1]] += 1

    # Also extract 3-gram context minimal pairs [L, X, R] <-> [L, Y, R] if full-line L=4..8 is sparse
    pairs_all = _extract_1slot_pairs(all_seqs)
    pairs_odd = _extract_1slot_pairs(odd_seqs)

    # Also extract exact 4-gram window minimal pairs (L1, L2, X, R1) <-> (L1, L2, Y, R1) for high statistical power
    def _extract_4gram_mp(seqs):
        buckets = defaultdict(list)
        for s in seqs:
            for i in range(len(s) - 3):
                w = s[i:i + 4]
                buckets[(w[0], w[1], w[3])].append(w[2])
        pc = Counter()
        for vals in buckets.values():
            uv = sorted(set(vals))
            if 2 <= len(uv) <= 8:
                for a_i in range(len(uv)):
                    for b_i in range(a_i + 1, len(uv)):
                        pc[(uv[a_i], uv[b_i])] += 1
        return pc

    mp4_all = _extract_4gram_mp(all_seqs)
    mp4_odd = _extract_4gram_mp(odd_seqs)

    # Blind Even distributional validation of Odd-discovered 4-gram minimal pairs (count >= 2)
    odd_subst = [p for p, c in mp4_odd.items() if c >= 2]
    subst_set = set(odd_subst)
    subst_cos = [_cos(even_ctx[a], even_ctx[b]) for a, b in odd_subst]
    nonsubst_cos = [
        _cos(even_ctx[roots68[i]], even_ctx[roots68[j]])
        for i in range(len(roots68)) for j in range(i + 1, len(roots68))
        if (roots68[i], roots68[j]) not in subst_set and (roots68[j], roots68[i]) not in subst_set
    ]
    mw = mannwhitneyu(subst_cos, nonsubst_cos, alternative="greater") if (len(subst_cos) >= 5 and len(nonsubst_cos) >= 5) else None

    out = {
        "experiment": "Exp531",
        "full_line_L4to8_1slot_minimal_pairs": {
            "n_total_occurrences": int(sum(pairs_all.values())),
            "n_unique_root_couples": len(pairs_all),
            "top10_couples": [{"pair": f"{a}<->{b}", "count": int(c)} for (a, b), c in pairs_all.most_common(10)],
        },
        "context_4gram_1slot_minimal_pairs": {
            "n_total_occurrences": int(sum(mp4_all.values())),
            "n_unique_root_couples": len(mp4_all),
            "n_odd_couples_ge2": len(odd_subst),
            "blind_even_subst_mean_cos": round(float(np.mean(subst_cos)), 4) if subst_cos else 0.0,
            "blind_even_nonsubst_mean_cos": round(float(np.mean(nonsubst_cos)), 4) if nonsubst_cos else 0.0,
            "mw_p_subst_gt_nonsubst": float(f"{mw.pvalue:.3e}") if (mw and mw.pvalue < 1e-4) else (round(float(mw.pvalue), 5) if mw else 1.0),
            "top15_interchangeable_couples": [
                {"pair": f"{a}<->{b}", "count": int(c), "even_ctx_cos": round(_cos(even_ctx[a], even_ctx[b]), 3)}
                for (a, b), c in mp4_all.most_common(15)
            ],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp531 (Minimal-Pair 1-Line Card Substitution Extractor) saved to {OUT_JSON}")
    print(f"  Full-line L4..8 1-slot pairs: {out['full_line_L4to8_1slot_minimal_pairs']['n_total_occurrences']} occs ({len(pairs_all)} unique)")
    mp4 = out["context_4gram_1slot_minimal_pairs"]
    print(f"  4-gram minimal pairs: {mp4['n_total_occurrences']} occs | Blind Even cos: subst={mp4['blind_even_subst_mean_cos']:.4f} vs non={mp4['blind_even_nonsubst_mean_cos']:.4f} (p={mp4['mw_p_subst_gt_nonsubst']})")
    print(f"  Top-8 couples: {[x['pair'] + ':' + str(x['count']) for x in mp4['top15_interchangeable_couples'][:8]]}")
    return out


if __name__ == "__main__":
    run_exp531()
