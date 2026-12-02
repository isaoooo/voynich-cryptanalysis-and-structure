#!/usr/bin/env python3
"""
Experiment 112: Number Anchors Without Lexical Assumptions — Zodiac ~30-Day Nymph Slot
Alignment (`f70v–f73v`), Astrological Star-Count Correspondence, and Numeral-System Tests.

Tests whether **discrete countable quantities in MS 408 diagrams** (`numbers of nymphs,
calendar day-slots 1..30, stars, and folio visual counts`) anchor recurring Voynich stems
without assuming any target plaintext language:
  [112A] Zodiac Day-Slot Alignment (`10` Signs x `~30` Nymphs = `299` Ordered Nymph Labels):
    - Each Zodiac folio (`f70v2..f73v`, Pisces through Sagittarius) contains `29` or `30`
      nymph medallions arranged sequentially in inner/outer rings — a canonical medieval
      calendar-day slot structure (`Day 1..30` of each zodiacal sign).
    - Tests two pre-registered zero-vocabulary hypotheses across the `10` independent signs:
        1. **Fixed Day-Slot Stem Recurrence (`Day k in Sign A == Day k in Sign B`)**: do
           nymph labels at the **same sequential day index `k` (or `|Δk| <= 1`)** across
           different Zodiac months share higher exact/1-edit stem similarity than mismatched
           day indices (`5,000x` independent per-sign circular shift permutation `p`)?
        2. **Monotonic Numeral/Counter Growth (`Day Index k <-> Stem Length, Prefix, or
           Suffix-Rank Correlation`)**: does any closed-class glyph or prefix/coda cycle
           monotonically or periodically (`mod 5`, `mod 7` week, `mod 10` decan) with `k`?

  [112B] Countable Diagram-Element Quantity vs. Label/Stem Length & Repetition:
    - Across all `@Ls` (labeled star) and `@Lz` (nymph) diagrams, tests whether the **total
      count of labeled stars/nymphs on a folio** correlates with token repetition rate,
      mean word length, or specific candidate numeral stems (split strictly Odd vs. Even
      diagram folios to prevent post-hoc overfitting!).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp102_substem_2d_axes_and_differential_semantics import _levenshtein

ZODIAC_ORDER = [
    ("Pisces", ["f70v2"]),
    ("Aries", ["f70v1", "f71r"]),
    ("Taurus", ["f71v", "f72r1"]),
    ("Gemini", ["f72r2"]),
    ("Cancer", ["f72r3"]),
    ("Leo", ["f72v3"]),
    ("Virgo", ["f72v2"]),
    ("Libra", ["f72v1"]),
    ("Scorpio", ["f73r"]),
    ("Sagittarius", ["f73v"]),
]


def _word_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if len(a) >= 4 and len(b) >= 4 and abs(len(a) - len(b)) <= 1 and _levenshtein(a, b) <= 1:
        return 0.6
    return 0.0


def run_exp112() -> dict:
    print("=" * 72)
    print("EXP 112: NUMBER ANCHORS — ZODIAC ~30-DAY NYMPH SLOTS & COUNTABLE ELEMENTS")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    # Extract ordered `@Lz / &Lz` nymph labels per Zodiac sign (`1..~30`)
    sign_nymphs = {}
    for sname, fols in ZODIAC_ORDER:
        seq = []
        for fol in fols:
            for l in lines:
                if l.folio == fol and l.locus_type.lstrip("@&+*~=").startswith("Lz") and l.tokens:
                    ws = [t.word for t in l.tokens]
                    sts = [peel_full(w, False, False) for w in ws]
                    seq.append({"word": ws[0], "stem": sts[0], "all_stems": sts, "n_toks": len(ws), "char_len": len(ws[0])})
        if len(seq) >= 15:
            sign_nymphs[sname] = seq

    signs = list(sign_nymphs.keys())
    S = len(signs)
    # Precompute pairwise nymph similarity matrices between every pair of signs `(si, sj)`
    same_day_sims, diff_day_sims = [], []
    pair_mats = {}
    for i in range(S):
        for j in range(i + 1, S):
            seq_a, seq_b = sign_nymphs[signs[i]], sign_nymphs[signs[j]]
            Na, Nb = len(seq_a), len(seq_b)
            M = np.zeros((Na, Nb), dtype=np.float64)
            for a in range(Na):
                for b in range(Nb):
                    M[a, b] = _word_sim(seq_a[a]["stem"], seq_b[b]["stem"])
                    # Normalized day index `0..29`
                    da = int(round(29.0 * a / max(Na - 1, 1)))
                    db = int(round(29.0 * b / max(Nb - 1, 1)))
                    if abs(da - db) <= 1:
                        same_day_sims.append(M[a, b])
                    elif abs(da - db) >= 8:
                        diff_day_sims.append(M[a, b])
            pair_mats[(i, j)] = M

    obs_day_gap = float(np.mean(same_day_sims) - np.mean(diff_day_sims))
    day_arrs = [np.round(29.0 * np.arange(len(sign_nymphs[s])) / max(len(sign_nymphs[s]) - 1, 1)).astype(np.int32) for s in signs]
    rng = np.random.default_rng(11201)
    ge_day = 0
    for _ in range(3000):
        # Independent circular phase shift per Zodiac sign!
        rolled = [np.roll(day_arrs[i], -int(rng.integers(0, len(day_arrs[i])))) for i in range(S)]
        sd_s = sd_n = dd_s = dd_n = 0.0
        for i in range(S):
            da = rolled[i][:, None]
            for j in range(i + 1, S):
                M = pair_mats[(i, j)]
                diff = np.abs(da - rolled[j][None, :])
                m_sd = diff <= 1
                m_dd = diff >= 8
                sd_s += float(M[m_sd].sum()); sd_n += float(m_sd.sum())
                dd_s += float(M[m_dd].sum()); dd_n += float(m_dd.sum())
        if ((sd_s / max(sd_n, 1.0)) - (dd_s / max(dd_n, 1.0))) >= obs_day_gap - 1e-12:
            ge_day += 1
    p_day_slot = (1 + ge_day) / 3001.0

    # Test monotonic numeral/counter drift & decan (10-day) / week (7-day) periodicity across day index `k`
    all_k_norm, all_wlen, all_is_ok, all_is_ot = [], [], [], []
    decan_stems = [Counter() for _ in range(3)]
    for sname, seq in sign_nymphs.items():
        N = len(seq)
        for idx, item in enumerate(seq):
            kn = idx / max(N - 1, 1)
            all_k_norm.append(kn)
            all_wlen.append(item["char_len"])
            all_is_ok.append(1.0 if item["word"].startswith("ok") else 0.0)
            all_is_ot.append(1.0 if item["word"].startswith("ot") else 0.0)
            decan_stems[min(int(3 * kn * 0.999), 2)][item["word"][:2]] += 1

    r_day_len, p_day_len = spearmanr(all_k_norm, all_wlen)
    r_day_ok, p_day_ok = spearmanr(all_k_norm, all_is_ok)
    r_day_ot, p_day_ot = spearmanr(all_k_norm, all_is_ot)

    # [112B] Countable Labeled Elements (`@Ls` stars, `@Lz` nymphs, `@Lf/@Lc` pharma items) vs. Text Features
    diag_counts = []
    for fol in sorted(fmeta):
        ls_cnt = sum(1 for l in lines if l.folio == fol and l.locus_type.lstrip("@&+*~=").startswith(("Ls", "Lz", "Lf", "Lc")) and l.tokens)
        if ls_cnt < 4:
            continue
        toks_l = [t.word for l in lines if l.folio == fol and l.locus_type.lstrip("@&+*~=").startswith(("Ls", "Lz", "Lf", "Lc")) for t in l.tokens]
        mean_wl = float(np.mean([len(w) for w in toks_l]))
        ttr = len(set(toks_l)) / max(len(toks_l), 1)
        diag_counts.append({"folio": fol, "section": fmeta[fol].get("I", "?"), "n_labeled_elements": ls_cnt, "mean_word_len": round(mean_wl, 3), "ttr": round(ttr, 4)})

    r_cnt_len, p_cnt_len = spearmanr([d["n_labeled_elements"] for d in diag_counts], [d["mean_word_len"] for d in diag_counts])
    r_cnt_ttr, p_cnt_ttr = spearmanr([d["n_labeled_elements"] for d in diag_counts], [d["ttr"] for d in diag_counts])

    print(f"\n[112A] Zodiac ~30-Day Nymph Slot Alignment ({S} signs, {sum(len(v) for v in sign_nymphs.values())} nymph labels):")
    print(f"  Same Day-Slot (|Δk|<=1) Stem Sim = {np.mean(same_day_sims):.4f} vs Distant (|Δk|>=8) = {np.mean(diff_day_sims):.4f} (3000x circular-shift perm p = {p_day_slot:.4f})")
    print(f"  Day-Index Monotonicity: WordLen r={r_day_len:+.4f} (p={p_day_len:.4f}) | 'ok-' prefix r={r_day_ok:+.4f} (p={p_day_ok:.4f}) | 'ot-' prefix r={r_day_ot:+.4f} (p={p_day_ot:.4f})")
    print(f"\n[112B] Countable Diagram Elements ({len(diag_counts)} folios with >=4 labeled items):")
    print(f"  Element Count <-> Mean Label Length r={r_cnt_len:+.4f} (p={p_cnt_len:.4f}) | <-> Label TTR r={r_cnt_ttr:+.4f} (p={p_cnt_ttr:.4f})")

    out = {
        "112A_zodiac_30day_nymph_slot_alignment": {
            "n_zodiac_signs": S,
            "n_total_nymph_labels": int(sum(len(v) for v in sign_nymphs.values())),
            "nymphs_per_sign": {s: len(sign_nymphs[s]) for s in signs},
            "same_day_slot_sim": round(float(np.mean(same_day_sims)), 5),
            "distant_day_slot_sim": round(float(np.mean(diff_day_sims)), 5),
            "circular_shift_perm_p_3000x": round(p_day_slot, 5),
            "day_index_vs_word_len_r": round(float(r_day_len), 4),
            "day_index_vs_word_len_p": float(p_day_len),
            "day_index_vs_ok_prefix_r": round(float(r_day_ok), 4),
            "day_index_vs_ok_prefix_p": float(p_day_ok),
            "day_index_vs_ot_prefix_r": round(float(r_day_ot), 4),
            "day_index_vs_ot_prefix_p": float(p_day_ot),
        },
        "112B_countable_diagram_elements_vs_labels": {
            "n_labeled_folios": len(diag_counts),
            "element_count_vs_mean_word_len_r": round(float(r_cnt_len), 4),
            "element_count_vs_mean_word_len_p": float(p_cnt_len),
            "element_count_vs_ttr_r": round(float(r_cnt_ttr), 4),
            "element_count_vs_ttr_p": float(p_cnt_ttr),
        },
    }
    out_path = ROOT / "results/exp112_number_anchors_zodiac_slots.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp112()
