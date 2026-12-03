#!/usr/bin/env python3
"""
Exp314: Dissecting the Final 0.6571 b/tok Decipherment Wall — What Lives Inside Identical
5-Slot Signatures (Prefix, Gallows, Vowel, Root-Final, Suffix)?

Exp301 proved that MS 408's 5-slot code captures 91.1% of word entropy and 80.1% of folio MI,
leaving exactly 0.6571 bits/token locked inside residual word identity within identical 5-slot cells.

This experiment directly tests whether that 0.6571 b/tok residual is:
  (H_noise) Free scribal spelling noise / orthographic variation, OR
  (H_lex)   Real folio-specific lexical identity (specific plant/substance/recipe IDs).

Tests:
  1. Exact Within-5-Slot Residual Inventory & Edit-Distance Breakdown:
     - Computes exact H(Word | 5-Slot) across MS 408 and classifies within-cell word pairs into
       d=1 orthographic/vowel-length tweaks (e/ee, i/ii, o/a) vs. d>=2 consonant-core lexical pairs.
  2. Single-Scribe Folio-Locking Test GIVEN Exact 5-Slot Signature:
     - Strictly within Scribe 1 (Herbal A), Scribe 2 (Balneo B), and Scribe 3 (Quire-20 Recipes B),
       measures how often two tokens from the SAME 5-slot cell on the SAME folio are the EXACT SAME
       word, compared against 1,000x within-scribe within-5-slot-cell folio permutations!
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp314_within_5slot_residual_0657bits_anatomy.json"


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def _within_scribe_folio_locking(records: list[tuple[str, tuple, str]], n_perm: int = 1000, seed: int = 314) -> dict:
    """Given (folio, sig, word) strictly within ONE scribe:
    For every 5-slot cell sig with >=2 word types and >=10 tokens, compute the probability that
    two tokens drawn from the SAME (folio, sig) are the EXACT SAME word, vs. shuffling word
    identities across folios strictly WITHIN each 5-slot cell sig!"""
    by_sig = defaultdict(list)  # sig -> list of (folio, word)
    for f, sig, w in records:
        by_sig[sig].append((f, w))

    active_sigs = {}
    for sig, fw_list in by_sig.items():
        if len(fw_list) >= 10 and len({w for _, w in fw_list}) >= 2:
            active_sigs[sig] = fw_list

    def _same_word_pair_rate(sig_map: dict) -> tuple[int, int]:
        same_pairs = 0
        tot_pairs = 0
        for fw_list in sig_map.values():
            by_f = defaultdict(Counter)
            for f, w in fw_list:
                by_f[f][w] += 1
            for cnts in by_f.values():
                n = sum(cnts.values())
                if n >= 2:
                    tot_pairs += n * (n - 1) // 2
                    same_pairs += sum(c * (c - 1) // 2 for c in cnts.values())
        return same_pairs, tot_pairs

    obs_same, obs_tot = _same_word_pair_rate(active_sigs)
    obs_rate = obs_same / max(1, obs_tot)

    rng = random.Random(seed)
    null_rates = []
    # Pre-extract folios and words per active sig for fast permutation
    sig_folios = {sig: [f for f, _ in fw] for sig, fw in active_sigs.items()}
    sig_words = {sig: [w for _, w in fw] for sig, fw in active_sigs.items()}
    for _ in range(n_perm):
        shuf_same = 0
        for sig, flist in sig_folios.items():
            wlist = list(sig_words[sig])
            rng.shuffle(wlist)
            by_f = defaultdict(Counter)
            for f, w in zip(flist, wlist):
                by_f[f][w] += 1
            for cnts in by_f.values():
                shuf_same += sum(c * (c - 1) // 2 for c in cnts.values())
        null_rates.append(shuf_same / max(1, obs_tot))

    mu = float(np.mean(null_rates))
    sd = float(np.std(null_rates)) + 1e-12
    z = (obs_rate - mu) / sd
    p = (sum(1 for v in null_rates if v >= obs_rate) + 1) / (n_perm + 1)
    return {
        "n_tokens_in_active_cells": sum(len(v) for v in active_sigs.values()),
        "n_active_5slot_cells": len(active_sigs),
        "n_within_folio_cell_pairs": int(obs_tot),
        "obs_same_word_rate": round(float(obs_rate), 4),
        "null_same_word_rate": round(float(mu), 4),
        "excess_pp": round(float((obs_rate - mu) * 100.0), 2),
        "fold": round(float(obs_rate / max(mu, 1e-9)), 3),
        "perm_z": round(float(z), 2),
        "perm_p": float(p),
    }


def run_exp314() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    slot_words = defaultdict(Counter)
    slot_tot = Counter()
    N_all = 0
    by_hand_sec = defaultdict(list)  # key -> list of (folio, sig, word)

    for ln in lines_obj:
        for t in ln.tokens:
            sig = tuple(sorted(_extract_5slots(t.word, sub_map)))
            slot_words[sig][t.word] += 1
            slot_tot[sig] += 1
            N_all += 1
            if "P" in str(ln.locus_type or ""):
                key = f"Hand{ln.hand}_{ln.section}"
                by_hand_sec[key].append((ln.folio, sig, t.word))

    # 1. Exact H(Word | 5-Slot) & Edit-Distance Breakdown inside multi-word 5-slot cells
    h_cond = 0.0
    multi_cells = 0
    d1_pairs, d2_pairs, d3p_pairs = 0, 0, 0
    ee_ii_pairs = 0
    top_ambiguous_cells = []

    for sig, tot in slot_tot.items():
        p_sig = tot / max(1, N_all)
        cnts = slot_words[sig]
        h_s = -sum((c / tot) * math.log2(c / tot) for c in cnts.values())
        h_cond += p_sig * h_s
        if len(cnts) >= 2:
            multi_cells += 1
            freq_ws = [w for w, c in cnts.most_common(12) if c >= 5]
            for i in range(len(freq_ws)):
                for j in range(i + 1, len(freq_ws)):
                    w1, w2 = freq_ws[i], freq_ws[j]
                    d = _levenshtein(w1, w2)
                    if d == 1:
                        d1_pairs += 1
                        # check if pure e/ee or i/ii length tweak
                        if w1.replace("ee", "e").replace("ii", "i") == w2.replace("ee", "e").replace("ii", "i"):
                            ee_ii_pairs += 1
                    elif d == 2:
                        d2_pairs += 1
                    else:
                        d3p_pairs += 1
            if tot >= 80:
                top_ambiguous_cells.append({
                    "sig": "|".join(sig),
                    "n_tokens": int(tot),
                    "n_types": len(cnts),
                    "h_bits": round(h_s, 3),
                    "top_words": [f"{w}({c})" for w, c in cnts.most_common(5)],
                })

    top_ambiguous_cells.sort(key=lambda x: -x["n_tokens"] * x["h_bits"])
    tot_pairs_ed = max(1, d1_pairs + d2_pairs + d3p_pairs)

    # 2. Single-Scribe, Single-Section Folio-Locking Test GIVEN exact 5-slot signature
    scribe_tests = {
        "Scribe1_Herbal_A": _within_scribe_folio_locking(by_hand_sec["Hand1_H"], n_perm=1000, seed=3141),
        "Scribe2_Balneo_B": _within_scribe_folio_locking(by_hand_sec["Hand2_B"], n_perm=1000, seed=3142),
        "Scribe3_Recipes_S": _within_scribe_folio_locking(by_hand_sec["Hand3_S"], n_perm=1000, seed=3143),
    }

    out = {
        "experiment": "Exp314_Within_5Slot_Residual_0657Bits_Anatomy",
        "total_tokens": N_all,
        "total_5slot_cells": len(slot_tot),
        "multi_word_5slot_cells": multi_cells,
        "exact_H_word_given_5slot_bits": round(float(h_cond), 4),
        "within_cell_pair_edit_distance_freq_ge5": {
            "total_pairs": int(d1_pairs + d2_pairs + d3p_pairs),
            "d1_pct": round(100.0 * d1_pairs / tot_pairs_ed, 2),
            "d1_pure_ee_ii_pct": round(100.0 * ee_ii_pairs / tot_pairs_ed, 2),
            "d2_pct": round(100.0 * d2_pairs / tot_pairs_ed, 2),
            "d3plus_pct": round(100.0 * d3p_pairs / tot_pairs_ed, 2),
        },
        "single_scribe_within_5slot_folio_locking": scribe_tests,
        "top_10_highest_entropy_mass_5slot_cells": top_ambiguous_cells[:10],
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp314 DONE -> {OUT_JSON.name}")
    print(f"  Exact H(Word | 5-Slot) = {h_cond:.4f} b/tok across {len(slot_tot)} cells ({multi_cells} multi-word cells)")
    ed = out["within_cell_pair_edit_distance_freq_ge5"]
    print(f"  Within-Cell Pairs (freq>=5, n={ed['total_pairs']}): d=1 {ed['d1_pct']}% (pure ee/ii={ed['d1_pure_ee_ii_pct']}%), d=2 {ed['d2_pct']}%, d>=3 {ed['d3plus_pct']}%")
    print("  Single-Scribe Folio-Locking GIVEN Exact 5-Slot Signature:")
    for k, v in scribe_tests.items():
        print(f"    {k:18s}: obs={v['obs_same_word_rate']*100:.2f}% vs null={v['null_same_word_rate']*100:.2f}% ({v['excess_pp']:+.2f}pp, {v['fold']:.3f}x, z={v['perm_z']:+.2f}, p={v['perm_p']:.4f})")
    return out


if __name__ == "__main__":
    run_exp314()
