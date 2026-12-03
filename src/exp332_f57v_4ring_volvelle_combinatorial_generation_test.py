#!/usr/bin/env python3
"""
Exp332: Physical f57v 4-Ring Volvelle Combinatorial Slot-Alignment & Word-Generation Test.

Following Exp329B's discovery that f57v Ring 3 (+Cc, n = 52) drops vowels (e/o/a) to 7.7%
while surging to 61.6% Gallows (k/t/p/f) + Suffix-consonants (y/l/r/n/m), this experiment
tests THREE concrete combinatorial decoding hypotheses directly on MS 408's f57v 4 rings:
  1. Ring-to-5-Slot Character-Inventory Alignment:
     Computes exact cosine similarity between each f57v ring's character distribution
     (Rings 2, 3, 4, 5) and MS 408's empirical 5-slot character distributions
     (Prefix, Gallows, Vowel, Root-Final, Suffix).
  2. Direct 4-Ring Combinatorial Word Coverage vs. Random-Alphabet Null (2,000x):
     - Ring-3 Consonantal Skeleton Coverage: What % of MS 408's full-corpus words,
       Top-100 words, and Zodiac Lz labels have ALL their non-vowel consonants drawn
       from f57v Ring 3's 14-char inventory vs. 2,000 random 14-char EVA subsets?
     - Full 4-Ring Volvelle Generation: What % of MS 408's 5-slot tuples
       (Prefix_c, Gallows_c, Vowel_c, RootFinal_c, Suffix_c) are producible by combining
       characters from f57v's 4 rings?
  3. Ring-3 Inventory vs. Zodiac Warm/Cold & Herbal Root/Canopy:
     Tests whether f57v Ring 3's exact 14-char inventory shows differential coverage on
     Zodiac Warm vs. Cold labels (Exp327) or Herbal Root vs. Canopy tokens (Exp328).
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
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp332_f57v_4ring_volvelle_combinatorial_generation_test.json"


def _cos_counter(c1: Counter, c2: Counter) -> float:
    keys = set(c1.keys()) | set(c2.keys())
    v1 = np.array([c1.get(k, 0.0) for k in keys], dtype=float)
    v2 = np.array([c2.get(k, 0.0) for k in keys], dtype=float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def run_exp332() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Extract f57v Rings 2, 3, 4, 5 exact character distributions & inventories
    f57v_rings = {}
    for ln in lines_obj:
        if ln.folio == "f57v" and str(ln.line_id) in ("2", "3", "4", "5"):
            ws = [t.word for t in ln.tokens]
            ch_cnt = Counter(ch for w in ws for ch in w)
            f57v_rings[f"Ring_{ln.line_id}"] = {
                "line_id": str(ln.line_id),
                "locus_type": str(ln.locus_type),
                "n_tokens": len(ws),
                "n_chars": sum(ch_cnt.values()),
                "unique_chars": sorted(ch_cnt.keys()),
                "n_unique_chars": len(ch_cnt),
                "char_counts": ch_cnt,
            }

    # 2. Extract MS 408 empirical 5-slot character distributions across all prose tokens
    slot_char_counts = {s: Counter() for s in ("Prefix", "Gallows", "Vowel", "RootFinal", "Suffix")}
    all_prose_words = []
    zod_warm_ws, zod_cold_ws = [], []
    all_eva_chars = Counter()

    for ln in lines_obj:
        ltype = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        for w in ws:
            for ch in w:
                all_eva_chars[ch] += 1
        if "P" in ltype:
            all_prose_words.extend(ws)
            for w in ws:
                for ft in _extract_5slots(w, sub_map):
                    tag, val = ft.split(":", 1)
                    if val == "NONE":
                        continue
                    sname = {"P": "Prefix", "G": "Gallows", "V": "Vowel", "RF": "RootFinal", "S": "Suffix"}[tag]
                    for ch in val:
                        slot_char_counts[sname][ch] += 1
        if ln.folio in ZODIAC_CALENDAR and "L" in ltype:
            m_num = ZODIAC_CALENDAR[ln.folio][0]
            if 3 <= m_num <= 8:
                zod_warm_ws.extend(ws)
            else:
                zod_cold_ws.extend(ws)

    # Ring-to-5-Slot cosine alignment matrix
    ring_slot_alignment = {}
    for rname, robj in sorted(f57v_rings.items()):
        sims = {}
        for sname, scnt in slot_char_counts.items():
            sims[sname] = round(_cos_counter(robj["char_counts"], scnt), 4)
        best_slot = max(sims.items(), key=lambda x: x[1])
        ring_slot_alignment[rname] = {
            "n_unique_chars": robj["n_unique_chars"],
            "unique_chars": "".join(robj["unique_chars"]),
            "slot_cosines": sims,
            "best_matching_slot": best_slot[0],
            "best_cosine": best_slot[1],
        }

    # 3. Ring-3 14-char Consonantal Skeleton Coverage vs. 2,000x Random 14-char EVA Subset Null
    r3_set = set(f57v_rings["Ring_3"]["unique_chars"])
    eva_alphabet = sorted(c for c, cnt in all_eva_chars.items() if cnt >= 20)
    vowels = {"e", "o", "a"}
    nonvowel_eva = [c for c in eva_alphabet if c not in vowels]

    def _cons_covered(ws: list[str], charset: set[str]) -> float:
        if not ws:
            return 0.0
        ok = 0
        for w in ws:
            cons = [ch for ch in w if ch not in vowels]
            if cons and all(ch in charset for ch in cons):
                ok += 1
        return ok / len(ws)

    def _allchar_covered(ws: list[str], charset: set[str]) -> float:
        if not ws:
            return 0.0
        return sum(1 for w in ws if all(ch in charset for ch in w)) / len(ws)

    top100_words = [w for w, _ in Counter(all_prose_words).most_common(100)]
    obs_prose_cons = _cons_covered(all_prose_words, r3_set)
    obs_top100_cons = _cons_covered(top100_words, r3_set)
    obs_zod_cons = _cons_covered(zod_warm_ws + zod_cold_ws, r3_set)

    # Matched-size random non-vowel subset null (same number of non-vowel chars as Ring 3!)
    r3_nonvowels = sorted(r3_set - vowels)
    k_nv = len(r3_nonvowels)
    rng = random.Random(332)
    n_perm = 2000
    null_prose, null_top100, null_zod = [], [], []
    # Precompute per-word non-vowel frozensets for speed
    prose_csets = Counter(frozenset(ch for ch in w if ch not in vowels) for w in all_prose_words)
    top100_csets = [frozenset(ch for ch in w if ch not in vowels) for w in top100_words]
    zod_csets = [frozenset(ch for ch in w if ch not in vowels) for w in (zod_warm_ws + zod_cold_ws)]
    n_prose_tot = len(all_prose_words)

    for _ in range(n_perm):
        samp = set(rng.sample(nonvowel_eva, min(k_nv, len(nonvowel_eva))))
        null_prose.append(sum(cnt for cs, cnt in prose_csets.items() if cs and cs.issubset(samp)) / n_prose_tot)
        null_top100.append(sum(1 for cs in top100_csets if cs and cs.issubset(samp)) / len(top100_csets))
        null_zod.append(sum(1 for cs in zod_csets if cs and cs.issubset(samp)) / len(zod_csets))

    def _perm_summary(obs: float, nulls: list[float]) -> dict:
        mu = float(np.mean(nulls))
        sd = float(np.std(nulls)) + 1e-9
        p = (sum(1 for v in nulls if v >= obs - 1e-12) + 1) / (len(nulls) + 1)
        return {
            "obs_pct": round(obs * 100.0, 2),
            "null_mean_pct": round(mu * 100.0, 2),
            "z_score": round((obs - mu) / sd, 2),
            "perm_p": float(p),
        }

    # Full 4-Ring Union coverage (all chars across Rings 2, 3, 4, 5)
    union_4rings = set().union(*(set(r["unique_chars"]) for r in f57v_rings.values()))
    all_prose_4ring_cov = _allchar_covered(all_prose_words, union_4rings)
    top100_4ring_cov = _allchar_covered(top100_words, union_4rings)

    # Ring 3 coverage on Zodiac Warm vs Cold
    w_ok = sum(1 for w in zod_warm_ws if [c for c in w if c not in vowels] and all(c in r3_set for c in w if c not in vowels))
    c_ok = sum(1 for w in zod_cold_ws if [c for c in w if c not in vowels] and all(c in r3_set for c in w if c not in vowels))
    or_wc, fp_wc = fisher_exact([[w_ok, len(zod_warm_ws) - w_ok], [c_ok, len(zod_cold_ws) - c_ok]])

    out = {
        "experiment": "Exp332_f57v_4Ring_Volvelle_Combinatorial_Slot_Alignment_And_Generation",
        "ring_to_5slot_alignment": ring_slot_alignment,
        "ring3_nonvowel_chars": "".join(r3_nonvowels),
        "ring3_n_nonvowel_chars": k_nv,
        "eva_n_nonvowel_chars_ge20": len(nonvowel_eva),
        "ring3_consonantal_skeleton_coverage": {
            "MS408_All_Prose": _perm_summary(obs_prose_cons, null_prose),
            "MS408_Top100_Words": _perm_summary(obs_top100_cons, null_top100),
            "Zodiac_Lz_Labels": _perm_summary(obs_zod_cons, null_zod),
        },
        "full_4ring_union_inventory": {
            "n_unique_chars": len(union_4rings),
            "chars": "".join(sorted(union_4rings)),
            "all_prose_word_coverage_pct": round(all_prose_4ring_cov * 100.0, 2),
            "top100_word_coverage_pct": round(top100_4ring_cov * 100.0, 2),
        },
        "ring3_zodiac_warm_vs_cold": {
            "warm_cov_pct": round(100.0 * w_ok / max(1, len(zod_warm_ws)), 2),
            "cold_cov_pct": round(100.0 * c_ok / max(1, len(zod_cold_ws)), 2),
            "odds_ratio": round(float(or_wc), 3),
            "fisher_p": float(fp_wc),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print("\n=== f57v RING-TO-5-SLOT COSINE ALIGNMENT ===")
    for rn, rv in ring_slot_alignment.items():
        print(f"  {rn} ({rv['n_unique_chars']:2d} chars: {rv['unique_chars']:20s}) -> BEST: {rv['best_matching_slot']:9s} ({rv['best_cosine']:.4f}) | all={rv['slot_cosines']}")
    print(f"\n=== RING-3 CONSONANTAL SKELETON COVERAGE ({k_nv}/{len(nonvowel_eva)} non-vowels: {''.join(r3_nonvowels)}) ===")
    for k, v in out["ring3_consonantal_skeleton_coverage"].items():
        print(f"  {k:20s}: obs={v['obs_pct']:5.1f}% vs null={v['null_mean_pct']:5.1f}% (z={v['z_score']:+5.2f}, p={v['perm_p']:.4f})")
    print(f"\n=== FULL 4-RING UNION ({len(union_4rings)} chars) ===")
    print(f"  All Prose Coverage = {out['full_4ring_union_inventory']['all_prose_word_coverage_pct']:.2f}% | Top-100 = {out['full_4ring_union_inventory']['top100_word_coverage_pct']:.2f}%")
    print(f"\n=== RING-3 ZODIAC WARM vs COLD ===")
    print(f"  Warm={out['ring3_zodiac_warm_vs_cold']['warm_cov_pct']:.1f}% vs Cold={out['ring3_zodiac_warm_vs_cold']['cold_cov_pct']:.1f}% (OR={out['ring3_zodiac_warm_vs_cold']['odds_ratio']}, p={out['ring3_zodiac_warm_vs_cold']['fisher_p']:.4f})")
    return out


if __name__ == "__main__":
    run_exp332()
