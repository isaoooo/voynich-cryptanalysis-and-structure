#!/usr/bin/env python3
"""
Exp685 (ブレイクスルー3・外部物理アンカー直撃): 6-Language 12-Month & 12-Zodiac Blind Alignment
Against MS 408's 10 Surviving Zodiac Months (`f70v2`–`f73v`) With 10,000x Permutation Controls
==============================================================================================
MS 408's Zodiac section (`f70v2`–`f73v`) provides 100% objective external ground-truth anchors
for 10 consecutive months (Pisces/March through Sagittarius/December; Aquarius & Capricorn lost).

Here we test ALL 6 historical European candidate languages (`Latin`, `Italian`, `French`,
`German`, `Occitan`, `Spanish`) for BOTH Month Names AND Zodiac Sign Names (12 candidate sets):
  1. Extract MS 408's 10-month structural profile from the Zodiac folios:
     - `month_mean_len` (mean length of month-exclusive label & ring words)
     - `month_char_sim` (10x10 pairwise character-bigram cosine similarity matrix across months!)
  2. Test TWO blind alignment metrics against each of the 12 historical 10-name sequences using
     10,000x exact permutation tests (with Bonferroni correction across 12 candidates):
     - Metric A: Spearman correlation of 10-month word-length vector vs historical name lengths.
     - Metric B: Mantel correlation of 10x10 pairwise month-similarity matrix vs historical
       10x10 character-bigram overlap matrix (e.g., Septem-ber/Octo-ber/Novem-ber/Decem-ber!).
  3. POSITIVE CONTROL: Run the EXACT SAME Mantel & Length detector between `Latin` and `Italian`
     months/signs to prove our detector fires at p < 0.001 when real cognate names are present!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

# 10 surviving Zodiac months in MS 408 (folio -> canonical month index 0..9 = Mar..Dec)
ZODIAC_MAP = {
    "f70v2": 0,  # Pisces / March
    "f70v1": 1,  # Aries / April (light)
    "f71r":  1,  # Aries / April (dark)
    "f71v":  2,  # Taurus / May (light)
    "f72r1": 2,  # Taurus / May (dark)
    "f72r2": 3,  # Gemini / June
    "f72r3": 4,  # Cancer / July
    "f72v3": 5,  # Leo / August
    "f72v2": 6,  # Virgo / September
    "f72v1": 7,  # Libra / October
    "f73r":  8,  # Scorpio / November
    "f73v":  9,  # Sagittarius / December
}

CANDIDATES = {
    "Latin_Months":     ["martius", "aprilis", "maius", "iunius", "iulius", "augustus", "september", "october", "november", "december"],
    "Italian_Months":   ["marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"],
    "French_Months":    ["mars", "avril", "mai", "juin", "juillet", "aout", "septembre", "octobre", "novembre", "decembre"],
    "German_Months":    ["marz", "april", "mai", "juni", "juli", "august", "september", "oktober", "november", "dezember"],
    "Occitan_Months":   ["mars", "abril", "mai", "junh", "julh", "agost", "setembre", "octobre", "novembre", "desembre"],
    "Spanish_Months":   ["marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"],
    "Latin_Zodiac":     ["pisces", "aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra", "scorpius", "sagittarius"],
    "Italian_Zodiac":   ["pesci", "ariete", "toro", "gemelli", "cancro", "leone", "vergine", "bilancia", "scorpione", "sagittario"],
    "French_Zodiac":    ["poissons", "belier", "taureau", "gemeaux", "cancer", "lion", "vierge", "balance", "scorpion", "sagittaire"],
    "German_Zodiac":    ["fische", "widder", "stier", "zwillinge", "krebs", "lowe", "jungfrau", "waage", "skorpion", "schutze"],
    "Occitan_Zodiac":   ["peisses", "aret", "taure", "geminis", "canc", "leon", "verge", "balanca", "escorpion", "sagitari"],
    "Spanish_Zodiac":   ["piscis", "aries", "tauro", "geminis", "cancer", "leo", "virgo", "libra", "escorpio", "sagitario"],
}


def char_bigrams(s: str) -> Counter:
    t = "^" + s + "$"
    return Counter(t[i:i + 2] for i in range(len(t) - 1))


def cos_c(a: Counter, b: Counter) -> float:
    keys = set(a) & set(b)
    if not keys:
        return 0.0
    num = sum(a[k] * b[k] for k in keys)
    da = np.sqrt(sum(v * v for v in a.values()))
    db = np.sqrt(sum(v * v for v in b.values()))
    return float(num / (da * db)) if (da > 0 and db > 0) else 0.0


def build_sim_matrix(counters: list[Counter]) -> np.ndarray:
    n = len(counters)
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                M[i, j] = cos_c(counters[i], counters[j])
    return M


def upper_tri(M: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(M.shape[0], k=1)
    return M[idx]


def mantel_perm(M1: np.ndarray, M2: np.ndarray, n_perm: int = 10000, seed: int = 42) -> tuple[float, float]:
    v1 = upper_tri(M1)
    v2 = upper_tri(M2)
    obs, _ = spearmanr(v1, v2)
    if np.isnan(obs):
        return 0.0, 1.0
    rng = np.random.default_rng(seed)
    n = M1.shape[0]
    ge = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        vp = upper_tri(M2[np.ix_(p, p)])
        r, _ = spearmanr(v1, vp)
        if not np.isnan(r) and r >= obs:
            ge += 1
    return float(obs), float((ge + 1) / (n_perm + 1))


def len_perm(v1: np.ndarray, v2: np.ndarray, n_perm: int = 10000, seed: int = 42) -> tuple[float, float]:
    obs, _ = spearmanr(v1, v2)
    if np.isnan(obs):
        return 0.0, 1.0
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        r, _ = spearmanr(v1, rng.permutation(v2))
        if not np.isnan(r) and r >= obs:
            ge += 1
    return float(obs), float((ge + 1) / (n_perm + 1))


def run_exp685() -> dict:
    print("=" * 72)
    print("EXP 685 (BREAKTHROUGH 3): 6-LANGUAGE 10-MONTH ZODIAC BLIND ALIGNMENT")
    print("=" * 72)

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect per-month tokens (labels + rings)
    m_words = defaultdict(list)
    word_months = defaultdict(set)
    for ln in lines:
        if ln.folio not in ZODIAC_MAP:
            continue
        mi = ZODIAC_MAP[ln.folio]
        for t in ln.tokens:
            m_words[mi].append(t.word)
            word_months[t.word].add(mi)

    # Build month-exclusive (unique to 1 month!) mean length & char-bigram profile
    ms_lens = []
    ms_bgs = []
    for mi in range(10):
        uniq = [w for w in m_words[mi] if len(word_months[w]) == 1]
        ms_lens.append(float(np.mean([len(w) for w in uniq])) if uniq else 5.0)
        bg = Counter()
        for w in uniq:
            bg.update(char_bigrams(w))
        ms_bgs.append(bg)
    ms_lens_arr = np.array(ms_lens, dtype=np.float64)
    M_ms = build_sim_matrix(ms_bgs)

    # Positive Control: Latin vs Italian Months & Zodiac Signs!
    M_lat_m = build_sim_matrix([char_bigrams(w) for w in CANDIDATES["Latin_Months"]])
    M_ita_m = build_sim_matrix([char_bigrams(w) for w in CANDIDATES["Italian_Months"]])
    r_pos_m, p_pos_m = mantel_perm(M_lat_m, M_ita_m, n_perm=5000)
    r_pos_l, p_pos_l = len_perm(
        np.array([len(w) for w in CANDIDATES["Latin_Months"]], dtype=np.float64),
        np.array([len(w) for w in CANDIDATES["Italian_Months"]], dtype=np.float64),
        n_perm=5000,
    )
    print(f"  [POSITIVE CONTROL: Latin vs Italian Months]")
    print(f"    Mantel Char-Bigram Matrix: r={r_pos_m:+.4f} (perm p={p_pos_m:.4g}) | Length r={r_pos_l:+.4f} (perm p={p_pos_l:.4g})")

    # Test ALL 12 Historical Candidates against MS 408's 10 Zodiac Months!
    cand_out = {}
    print(f"\n  [MS 408 10 Zodiac Months vs 12 Historical Candidates (10,000x Perm, Bonf alpha=0.0042)]:")
    print(f"  {'Candidate':18s} | {'Mantel r':9s} | {'Mantel p':9s} | {'Length r':9s} | {'Length p':9s}")
    print("  " + "-" * 66)
    for cname, names in CANDIDATES.items():
        M_c = build_sim_matrix([char_bigrams(w) for w in names])
        L_c = np.array([len(w) for w in names], dtype=np.float64)
        rm, pm = mantel_perm(M_ms, M_c, n_perm=10000)
        rl, pl = len_perm(ms_lens_arr, L_c, n_perm=10000)
        cand_out[cname] = {
            "mantel_r": round(rm, 4), "mantel_p": float(f"{pm:.4g}"),
            "length_r": round(rl, 4), "length_p": float(f"{pl:.4g}"),
        }
        print(f"  {cname:18s} | {rm:+9.4f} | {pm:9.4g} | {rl:+9.4f} | {pl:9.4g}")

    best_m = min(cand_out.items(), key=lambda kv: kv[1]["mantel_p"])
    best_l = min(cand_out.items(), key=lambda kv: kv[1]["length_p"])
    n_bonf = sum(1 for d in cand_out.values() if d["mantel_p"] < 0.05 / 12 or d["length_p"] < 0.05 / 12)
    print(f"\n  Best Mantel: {best_m[0]} (r={best_m[1]['mantel_r']:+.4f}, p={best_m[1]['mantel_p']}) | Best Length: {best_l[0]} (r={best_l[1]['length_r']:+.4f}, p={best_l[1]['length_p']})")
    print(f"  Candidates surviving Bonferroni (<0.0042): {n_bonf}/12")

    out = {
        "experiment": "Exp685 (Breakthrough 3): 6-Language 10-Month & 10-Zodiac Blind Alignment Against MS 408 Zodiac",
        "positive_control_latin_vs_italian_months": {
            "mantel_r": round(r_pos_m, 4), "mantel_p": float(f"{p_pos_m:.4g}"),
            "length_r": round(r_pos_l, 4), "length_p": float(f"{p_pos_l:.4g}"),
        },
        "ms408_10month_unique_mean_lens": [round(x, 2) for x in ms_lens],
        "candidates": cand_out,
        "best_mantel": {"name": best_m[0], **best_m[1]},
        "best_length": {"name": best_l[0], **best_l[1]},
        "n_surviving_bonferroni_0042": n_bonf,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp685_6lang_10month_zodiac_blind_alignment.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp685()
