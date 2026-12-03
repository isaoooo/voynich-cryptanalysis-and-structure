#!/usr/bin/env python3
"""
Exp227: Complete Circumfix Frame `(Prefix, Suffix)` Inventory & Blind Odd->Even Replication.

Exp226 discovered that MS 408 exhibits massive stem- and slot-invariant circumfix coupling
(`I(Prefix; Suffix | Exact Core, Slot) = +0.1597b, z = +63.47, p = 0.002` — 4.1x Latin
prepositional government!).

Exp227 extracts MS 408's complete `(Prefix, Suffix)` circumfix inventory across all `@P`
tokens (excluding `NONE`+`NONE`), measures:
  1. Exact coverage of Top-15, Top-25, and Top-40 circumfix frames over all affixed `@P` tokens
  2. Exact PMI(Prefix, Suffix) for each frame on Odd Quires vs. Held-Out Even Quires
  3. Blind Odd->Even replication of the full Prefix x Suffix PMI matrix (Spearman r & perm p)
  4. Top-20 most frequent & strongly coupled circumfix frames (with slot, count, Odd/Even PMI)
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
from exp207_galenic_humoral_antipmi_grid import _folio_num
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix

OUT_JSON = ROOT / "results" / "exp227_circumfix_inventory_and_replication.json"


def _pmi_dict(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
    n = len(pairs) + 1e-12
    cp = Counter(p for p, _ in pairs)
    cs = Counter(s for _, s in pairs)
    cj = Counter(pairs)
    out = {}
    for (p, s), c in cj.items():
        out[(p, s)] = math.log2((c * n) / (cp[p] * cs[s]))
    return out


def run_exp227() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_pairs, odd_pairs, even_pairs = [], [], []
    frame_slots: dict[tuple[str, str], list[float]] = defaultdict(list)
    frame_examples: dict[tuple[str, str], Counter] = defaultdict(Counter)

    total_p_tokens = 0
    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        L = len(toks)
        if L < 3:
            continue
        is_odd = (_folio_num(ln.folio) % 2 == 1)
        for j, w in enumerate(toks):
            total_p_tokens += 1
            p = _extract_ms_prefix(w)
            s = _extract_ms_suffix(w)
            if p == "NONE" or s == "NONE":
                continue
            pair = (p, s)
            all_pairs.append(pair)
            if is_odd:
                odd_pairs.append(pair)
            else:
                even_pairs.append(pair)
            frame_slots[pair].append(j / max(L - 1, 1))
            frame_examples[pair][w] += 1

    cnt_all = Counter(all_pairs)
    n_both_affixed = len(all_pairs)
    pct_both_affixed = round(100.0 * n_both_affixed / max(total_p_tokens, 1), 2)

    pmi_all = _pmi_dict(all_pairs)
    pmi_odd = _pmi_dict(odd_pairs)
    pmi_even = _pmi_dict(even_pairs)

    # Blind Odd->Even replication on all frames appearing >= 5 times in both Odd and Even
    cnt_odd = Counter(odd_pairs)
    cnt_even = Counter(even_pairs)
    shared_frames = sorted(k for k in cnt_all if cnt_odd[k] >= 5 and cnt_even[k] >= 5)
    v_odd = np.array([pmi_odd[k] for k in shared_frames], dtype=float)
    v_even = np.array([pmi_even[k] for k in shared_frames], dtype=float)
    r_oe, p_oe = spearmanr(v_odd, v_even)

    # Permutation p for Odd->Even PMI matrix replication (1000 perms)
    rng = np.random.default_rng(42)
    perm_ge = 0
    for _ in range(1000):
        rp, _ = spearmanr(v_odd, rng.permutation(v_even))
        if rp >= r_oe:
            perm_ge += 1
    perm_p = float((perm_ge + 1) / 1001)

    # Coverage of Top-15, Top-25, Top-40 circumfix frames
    ranked_freq = cnt_all.most_common()
    cov15 = round(100.0 * sum(c for _, c in ranked_freq[:15]) / max(n_both_affixed, 1), 2)
    cov25 = round(100.0 * sum(c for _, c in ranked_freq[:25]) / max(n_both_affixed, 1), 2)
    cov40 = round(100.0 * sum(c for _, c in ranked_freq[:40]) / max(n_both_affixed, 1), 2)

    # Top-20 strongly positive-PMI frequent circumfix frames (count >= 50, sorted by count * max(pmi, 0))
    pos_frames = []
    for (p, s), c in ranked_freq:
        if c >= 40:
            pos_frames.append({
                "frame": f"{p}-...-{s}",
                "prefix": p,
                "suffix": s,
                "count": int(c),
                "share_of_affixed_pct": round(100.0 * c / max(n_both_affixed, 1), 2),
                "pmi_all": round(pmi_all[(p, s)], 3),
                "pmi_odd": round(pmi_odd.get((p, s), 0.0), 3),
                "pmi_even": round(pmi_even.get((p, s), 0.0), 3),
                "mean_slot": round(float(np.mean(frame_slots[(p, s)])), 3),
                "top3_words": [w for w, _ in frame_examples[(p, s)].most_common(3)],
            })
    top20_by_freq = pos_frames[:20]
    top15_by_pmi = sorted([x for x in pos_frames if x["pmi_all"] > 0.3], key=lambda x: -x["pmi_all"])[:15]

    res = {
        "experiment": "Exp227_Circumfix_Inventory_And_Blind_Replication",
        "total_p_tokens_len_ge3": total_p_tokens,
        "n_both_prefix_and_suffix_tokens": n_both_affixed,
        "pct_tokens_with_circumfix": pct_both_affixed,
        "n_unique_circumfix_frames": len(cnt_all),
        "coverage_of_affixed_tokens_pct": {
            "top15_frames_pct": cov15,
            "top25_frames_pct": cov25,
            "top40_frames_pct": cov40,
        },
        "blind_odd_even_pmi_replication": {
            "n_shared_frames_ge5_each": len(shared_frames),
            "spearman_r": round(float(r_oe), 4),
            "analytic_p": float(f"{p_oe:.3e}"),
            "perm_p_1000x": round(perm_p, 5),
        },
        "top20_circumfix_frames_by_freq": top20_by_freq,
        "top15_circumfix_frames_by_pmi": top15_by_pmi,
        "headline_metrics": {
            "pct_tokens_with_circumfix": pct_both_affixed,
            "top25_frames_coverage_pct": cov25,
            "top40_frames_coverage_pct": cov40,
            "blind_odd_even_pmi_r": round(float(r_oe), 4),
            "blind_odd_even_pmi_perm_p": round(perm_p, 5),
            "top1_pmi_frame": top15_by_pmi[0]["frame"] if top15_by_pmi else "NONE",
            "top1_pmi_val": top15_by_pmi[0]["pmi_all"] if top15_by_pmi else 0.0,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp227 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    print("  Top-8 Circumfix Frames by PMI:")
    for x in top15_by_pmi[:8]:
        print(f"    {x['frame']:12s} | n={x['count']:4d} | PMI={x['pmi_all']:+.2f} (Odd {x['pmi_odd']:+.2f} / Even {x['pmi_even']:+.2f}) | slot={x['mean_slot']:.2f} | {x['top3_words']}")
    return res


if __name__ == "__main__":
    run_exp227()
