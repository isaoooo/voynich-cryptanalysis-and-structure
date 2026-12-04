#!/usr/bin/env python3
"""
Exp515: Pure 68-Root Inline Order & Section Skeleton Grammar (Stripping All
Left-Head & Right-Core Wrappers)!

Once we peel outer affixes AND strip Left-Head (15) and Right-Core (14) atomic
blocks, every prose line becomes a pure sequence of 68 Standalone Roots.
Tests:
  1. Do the pure 68 roots STILL have a strong, blind-replicated inline position
     order (Odd -> Even Spearman r) and cross-section stability (Herbal-A vs Q20,
     Balneo vs Q20)?
  2. Do adjacent pure roots inside a line have real sequential transition PMI
     (top-25x25 Odd -> Even replication) and directional ordering asymmetry
     (within-line excess MI vs 500x within-line shuffled null)?
  3. Extract the Top-5 Early (<0.33), Mid (0.33-0.67), and Late (>=0.67) pure
     roots for Herbal-A, Balneo, and Q20 to expose each section's 3-zone
     content skeleton!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp515_pure_68roots_inline_order_and_section_skeleton_grammar.json"


def _sec(folio: str) -> str:
    n = _fnum(folio)
    if n <= 57:
        return "Herbal_A"
    if 75 <= n <= 84:
        return "Balneo"
    if 103 <= n <= 116:
        return "Q20"
    return "Other"


def _mi_pairs(pairs: list) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    mi = 0.0
    for (a, b), c in cab.items():
        mi += (c / n) * math.log2((c * n) / (ca[a] * cb[b]))
    return float(mi)


def _pmi_vec(pairs: list, top25: list) -> list:
    n = max(len(pairs), 1)
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    vec = []
    for a in top25:
        for b in top25:
            pab = (cab[(a, b)] + 0.5) / (n + 0.5 * len(top25) * len(top25))
            pa = (ca[a] + 0.5) / (n + 0.5 * len(top25))
            pb = (cb[b] + 0.5) / (n + 0.5 * len(top25))
            vec.append(math.log2(pab / (pa * pb)))
    return vec


def run_exp515() -> dict:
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
    parsed_lines = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        sec = _sec(ln.folio)
        is_odd = (_fnum(ln.folio) % 2 == 1)
        tok_blks = []
        for t in ln.tokens:
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            blks = _split_atomic(pl, pos, cset)
            tok_blks.append(blks)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                r_lbl = "STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")
                role_cnt[b][r_lbl] += 1
        parsed_lines.append((sec, is_odd, tok_blks))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = [b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50)]
    roots68_set = set(roots68)

    # Extract pure 68-root sequence per line (picking the first block in roots68 if present)
    pos_odd = defaultdict(list)
    pos_even = defaultdict(list)
    pos_sec = {s: defaultdict(list) for s in ("Herbal_A", "Balneo", "Q20")}
    zone_sec = {s: {z: Counter() for z in ("Early", "Mid", "Late")} for s in ("Herbal_A", "Balneo", "Q20")}
    pairs_odd, pairs_even = [], []
    even_root_lines = []
    root_freq = Counter()

    for sec, is_odd, tok_blks in parsed_lines:
        n = len(tok_blks)
        seq = []
        for j, blks in enumerate(tok_blks):
            rel = j / (n - 1)
            # Find core standalone root inside token (strip left/right non-root wrappers)
            cands = [b for b in blks if b in roots68_set]
            if not cands:
                continue
            rt = cands[-1]
            seq.append(rt)
            root_freq[rt] += 1
            (pos_odd if is_odd else pos_even)[rt].append(rel)
            if sec in pos_sec:
                pos_sec[sec][rt].append(rel)
                z = "Early" if rel < 0.334 else ("Late" if rel >= 0.667 else "Mid")
                zone_sec[sec][z][rt] += 1
        if len(seq) >= 2:
            if is_odd:
                for k in range(len(seq) - 1):
                    pairs_odd.append((seq[k], seq[k + 1]))
            else:
                even_root_lines.append(seq)
                for k in range(len(seq) - 1):
                    pairs_even.append((seq[k], seq[k + 1]))

    # 1. Blind Odd -> Even line-position replication of the 68 pure roots
    common_oe = [r for r in roots68 if len(pos_odd[r]) >= 5 and len(pos_even[r]) >= 5]
    r_pos_oe, p_pos_oe = spearmanr(
        [float(np.mean(pos_odd[r])) for r in common_oe],
        [float(np.mean(pos_even[r])) for r in common_oe],
    )

    # Cross-section pure-root inline position correlation
    def _sec_corr(s1: str, s2: str):
        cm = [r for r in roots68 if len(pos_sec[s1][r]) >= 5 and len(pos_sec[s2][r]) >= 5]
        if len(cm) < 8:
            return {"n_shared": len(cm), "spearman_r": 0.0, "p_value": 1.0}
        rv, pv = spearmanr([float(np.mean(pos_sec[s1][r])) for r in cm], [float(np.mean(pos_sec[s2][r])) for r in cm])
        return {"n_shared": len(cm), "spearman_r": round(float(rv), 4), "p_value": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5)}

    # 2. Blind Even sequential root-to-root MI vs 200x within-line shuffled null + top-25x25 PMI Odd->Even
    real_mi = _mi_pairs(pairs_even)
    rng = np.random.default_rng(515)
    null_mis = []
    for _ in range(200):
        shuf_pairs = []
        for seq in even_root_lines:
            arr = list(seq)
            rng.shuffle(arr)
            for k in range(len(arr) - 1):
                shuf_pairs.append((arr[k], arr[k + 1]))
        null_mis.append(_mi_pairs(shuf_pairs))
    null_mean = float(np.mean(null_mis))
    p_mi = float((1 + sum(1 for nm in null_mis if nm >= real_mi)) / (len(null_mis) + 1))

    top25 = [r for r, _ in root_freq.most_common(25)]
    pmi_o = _pmi_vec(pairs_odd, top25)
    pmi_e = _pmi_vec(pairs_even, top25)
    r_pmi_oe, p_pmi_oe = spearmanr(pmi_o, pmi_e)

    # 3. Section 3-zone pure-root skeletons (enrichment over section baseline)
    skeletons = {}
    for s in ("Herbal_A", "Balneo", "Q20"):
        tot_z = {z: max(sum(zone_sec[s][z].values()), 1) for z in ("Early", "Mid", "Late")}
        tot_s = max(sum(tot_z.values()), 1)
        sec_sk = {}
        for z in ("Early", "Mid", "Late"):
            scored = []
            for r in roots68:
                cz = zone_sec[s][z][r]
                cs = sum(zone_sec[s][zz][r] for zz in ("Early", "Mid", "Late"))
                if cs >= 15 and cz >= 5:
                    lift = (cz / tot_z[z]) / (cs / tot_s)
                    scored.append((lift, r, int(cz)))
            scored.sort(reverse=True)
            sec_sk[z] = [{"root": r, "lift": round(lf, 2), "count": c} for lf, r, c in scored[:5]]
        skeletons[s] = sec_sk

    out = {
        "experiment": "Exp515",
        "n_pure_root_tokens": int(sum(root_freq.values())),
        "n_even_root_bigrams": len(pairs_even),
        "blind_odd_even_pure68_line_pos": {
            "n_roots_tested": len(common_oe),
            "spearman_r": round(float(r_pos_oe), 4),
            "p_value": float(f"{p_pos_oe:.3e}") if p_pos_oe < 1e-4 else round(float(p_pos_oe), 5),
        },
        "cross_section_pure68_line_pos": {
            "HerbalA_vs_Q20": _sec_corr("Herbal_A", "Q20"),
            "Balneo_vs_Q20": _sec_corr("Balneo", "Q20"),
            "HerbalA_vs_Balneo": _sec_corr("Herbal_A", "Balneo"),
        },
        "pure68_inline_bigram_syntax": {
            "blind_even_real_mi_bits": round(real_mi, 4),
            "within_line_shuffled_null_mi_bits": round(null_mean, 4),
            "excess_mi_bits": round(real_mi - null_mean, 4),
            "perm_p_200x": round(p_mi, 4),
            "top25x25_pmi_odd_even_r": round(float(r_pmi_oe), 4),
            "top25x25_pmi_odd_even_p": float(f"{p_pmi_oe:.3e}") if p_pmi_oe < 1e-4 else round(float(p_pmi_oe), 5),
        },
        "section_3zone_pure_root_skeletons": skeletons,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp515 (Pure 68-Root Inline Order & Section Skeletons) saved to {OUT_JSON}")
    print(f"  Odd->Even pure-68 line pos: r={r_pos_oe:+.4f} (p={p_pos_oe:.3e}, n={len(common_oe)})")
    print(f"  Cross-section pos: H-vs-Q20={out['cross_section_pure68_line_pos']['HerbalA_vs_Q20']['spearman_r']:+.3f} | B-vs-Q20={out['cross_section_pure68_line_pos']['Balneo_vs_Q20']['spearman_r']:+.3f}")
    print(f"  Inline root bigram MI: real={real_mi:.4f}b vs null={null_mean:.4f}b (excess={real_mi-null_mean:+.4f}b, p={p_mi:.4f}) | 25x25 PMI Odd->Even r={r_pmi_oe:+.4f} (p={p_pmi_oe:.3e})")
    return out


if __name__ == "__main__":
    run_exp515()
