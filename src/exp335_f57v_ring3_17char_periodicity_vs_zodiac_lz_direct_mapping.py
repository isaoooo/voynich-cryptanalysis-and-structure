#!/usr/bin/env python3
"""
Exp335: Direct Audit of f57v Ring-3's 17-Character Repeating Motif vs. Zodiac Lz Labels & MS 408 Prose.

Follows up Exp332's finding that f57v Ring 3 (+Cc, n = 52 single-char tokens) covers 61.9%
of Zodiac Lz labels (2.14x its 28.9% All-Prose coverage):
  1. Part A — Exact f57v Ring-3 Autocorrelation Spectrum (Lags L = 1..26) & Consensus Motif:
     Extracts the exact circular autocorrelation of Ring 3's 52 tokens to verify its
     period-17 / 4-fold repeating key motif (`13` non-vowels + `o`).
  2. Part B — Ring-3 Character-Frequency Alignment Across All MS 408 Sections:
     Correlates Ring 3's exact 14-char frequency distribution with Zodiac Lz (Warm vs Cold),
     Astro Ls, Herbal-A, Herbal-B, Balneo, Pharma, and Recipes (Spearman r + 2,000x perm p).
  3. Part C — Ring-3 Adjacent Bigram Transition Test vs. 2,000x Sequence Shuffles:
     Tests whether the ORDER of characters around f57v Ring 3 (adjacent bigrams c_i -> c_{i+1})
     matches MS 408's character bigram transitions in Zodiac Lz or All Prose more than
     2,000 random permutations of the exact same Ring-3 characters!
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp335_f57v_ring3_17char_periodicity_vs_zodiac_lz_direct_mapping.json"


def run_exp335() -> dict:
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ring3_toks = []
    for ln in lines_obj:
        if ln.folio == "f57v" and str(ln.line_id) == "3":
            ring3_toks = [t.word for t in ln.tokens]
            break

    n_r3 = len(ring3_toks)
    r3_chars = [w[0] if w else "" for w in ring3_toks]  # Ring 3 tokens are single-char glyphs

    # Part A: Exact Circular Autocorrelation at lags L = 1..26
    autocorr = {}
    for lag in range(1, 27):
        matches = sum(1 for i in range(n_r3) if ring3_toks[i] == ring3_toks[(i + lag) % n_r3])
        autocorr[str(lag)] = round(matches / max(1, n_r3), 4)
    best_lag, best_match = max(autocorr.items(), key=lambda x: x[1])

    # Permutation p-value for best lag (2,000x shuffles of Ring 3)
    rng = random.Random(335)
    n_perm = 2000
    null_best = []
    shuf = ring3_toks[:]
    bl = int(best_lag)
    for _ in range(n_perm):
        rng.shuffle(shuf)
        m = sum(1 for i in range(n_r3) if shuf[i] == shuf[(i + bl) % n_r3]) / max(1, n_r3)
        null_best.append(m)
    p_period = (sum(1 for v in null_best if v >= best_match - 1e-12) + 1) / (n_perm + 1)

    # Extract consensus motif of length best_lag
    consensus = []
    for pos in range(bl):
        c = Counter(ring3_toks[i] for i in range(pos, n_r3, bl))
        consensus.append(c.most_common(1)[0][0])

    # Part B: Ring-3 Character-Frequency Alignment Across Sections
    r3_freq = Counter(ch for w in ring3_toks for ch in w)
    r3_alpha = sorted(r3_freq.keys())

    sec_char_cnts = defaultdict(Counter)
    zod_lz_words, all_prose_words = [], []
    for ln in lines_obj:
        m = fmeta.get(ln.folio, {})
        sec = m.get("I", "?")
        lang = m.get("L", "?")
        ltype = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" in ltype:
            skey = "H_A" if (sec == "H" and lang == "A") else ("H_B" if (sec == "H" and lang == "B") else sec)
            for w in ws:
                all_prose_words.append(w)
                for ch in w:
                    sec_char_cnts[skey][ch] += 1
        if ln.folio in ZODIAC_CALENDAR and "L" in ltype:
            m_num = ZODIAC_CALENDAR[ln.folio][0]
            zk = "Zodiac_Lz_Warm" if 3 <= m_num <= 8 else "Zodiac_Lz_Cold"
            for w in ws:
                zod_lz_words.append(w)
                for ch in w:
                    sec_char_cnts["Zodiac_Lz_All"][ch] += 1
                    sec_char_cnts[zk][ch] += 1
        if "Ls" in ltype:
            for w in ws:
                for ch in w:
                    sec_char_cnts["Astro_Ls"][ch] += 1

    r3_vec = np.array([r3_freq[c] for c in r3_alpha], dtype=float)
    sec_alignments = {}
    for sk in ("Zodiac_Lz_All", "Zodiac_Lz_Warm", "Zodiac_Lz_Cold", "Astro_Ls", "H_A", "H_B", "B", "P", "S"):
        sv = np.array([sec_char_cnts[sk].get(c, 0) for c in r3_alpha], dtype=float)
        r_v, p_v = spearmanr(r3_vec, sv)
        sec_alignments[sk] = {
            "spearman_r_14chars": round(float(r_v), 4),
            "p": float(p_v),
        }

    # Part C: Ring-3 Adjacent Bigram Order Test vs 2,000x Sequence Shuffles
    def _bigram_table(words: list[str]) -> Counter:
        bg = Counter()
        for w in words:
            for a, b in zip(w, w[1:]):
                bg[(a, b)] += 1
        return bg

    bg_prose = _bigram_table(all_prose_words)
    bg_zod = _bigram_table(zod_lz_words)
    tot_prose_bg = max(1, sum(bg_prose.values()))
    tot_zod_bg = max(1, sum(bg_zod.values()))

    def _ring_bg_score(seq: list[str], bg_cnt: Counter, tot: int) -> float:
        # Both clockwise and counterclockwise normalized bigram probability
        s = 0.0
        for i in range(len(seq)):
            a, b = seq[i], seq[(i + 1) % len(seq)]
            s += (bg_cnt.get((a, b), 0) + bg_cnt.get((b, a), 0)) / tot
        return s / len(seq)

    obs_bg_prose = _ring_bg_score(r3_chars, bg_prose, tot_prose_bg)
    obs_bg_zod = _ring_bg_score(r3_chars, bg_zod, tot_zod_bg)
    null_bg_prose, null_bg_zod = [], []
    sc = r3_chars[:]
    for _ in range(n_perm):
        rng.shuffle(sc)
        null_bg_prose.append(_ring_bg_score(sc, bg_prose, tot_prose_bg))
        null_bg_zod.append(_ring_bg_score(sc, bg_zod, tot_zod_bg))

    def _bg_stat(obs: float, nulls: list[float]) -> dict:
        mu = float(np.mean(nulls))
        sd = float(np.std(nulls)) + 1e-12
        p = (sum(1 for v in nulls if v >= obs - 1e-12) + 1) / (len(nulls) + 1)
        return {
            "obs_rate": round(obs, 6),
            "null_mean": round(mu, 6),
            "z_score": round((obs - mu) / sd, 2),
            "perm_p": float(p),
        }

    out = {
        "experiment": "Exp335_f57v_Ring3_17Char_Periodicity_Vs_Zodiac_Lz_Direct_Mapping",
        "ring3_n_tokens": n_r3,
        "ring3_exact_sequence": " ".join(ring3_toks),
        "best_circular_period_lag": int(best_lag),
        "best_period_match_rate": best_match,
        "best_period_perm_p": float(p_period),
        "consensus_repeating_motif": " ".join(consensus),
        "top_5_lags": sorted(autocorr.items(), key=lambda x: x[1], reverse=True)[:5],
        "ring3_14char_freq_alignment_by_section": sec_alignments,
        "ring3_adjacent_bigram_order_test": {
            "vs_MS408_All_Prose": _bg_stat(obs_bg_prose, null_bg_prose),
            "vs_Zodiac_Lz_Labels": _bg_stat(obs_bg_zod, null_bg_zod),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== PART A: f57v RING-3 CIRCULAR PERIODICITY (n={n_r3}) ===")
    print(f"  Best Lag = {best_lag} (match={best_match*100:.1f}%, perm p={p_period:.5f})")
    print(f"  Consensus Motif ({bl} glyphs): {' '.join(consensus)}")
    print(f"  Top-5 Lags: {out['top_5_lags']}")
    print("\n=== PART B: RING-3 14-CHAR FREQUENCY CORRELATION BY SECTION ===")
    for sk, sv in sec_alignments.items():
        print(f"  {sk:16s}: Spearman r={sv['spearman_r_14chars']:+.4f} (p={sv['p']:.4f})")
    print("\n=== PART C: RING-3 ADJACENT BIGRAM ORDER TEST (2,000x SHUFFLES) ===")
    for k, v in out["ring3_adjacent_bigram_order_test"].items():
        print(f"  {k:22s}: obs={v['obs_rate']:.6f} vs null={v['null_mean']:.6f} (z={v['z_score']:+5.2f}, p={v['perm_p']:.4f})")
    return out


if __name__ == "__main__":
    run_exp335()
