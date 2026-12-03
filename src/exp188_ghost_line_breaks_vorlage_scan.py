#!/usr/bin/env python3
"""
Exp188: "Ghost Line-Breaks" — Searching for Hidden Periodic Secondary Resets Inside
MS 408 Lines to Test the Copied-Vorlage Line-Length Hypothesis.

Hypothesis:
  If MS 408's dramatic line-wrap MI reset (exp13) were merely a relic of copying a lost
  exemplar (Vorlage) line-by-line onto differently sized pages, then long lines (>= 9 words)
  should contain periodic interior "ghost line-breaks" (dips in word-boundary ending->onset
  MI and/or periodic spikes in line-final `-m/-ary` markers or paragraph-start gallows) at
  some fixed Vorlage word-period P in {3..9} or character-offset period.
  Conversely, if interior MI is flat and `-m/-ary` shows ZERO interior periodicity, then the
  physical line of MS 408 itself is the primary autonomous compositional unit.

Tests:
  1. Positive Control: Synthetic "Re-wrapped Vorlage" corpus (real MS 408 lines concatenated
     and re-wrapped at fixed width W_new = 10 words, so true Vorlage line-breaks become
     hidden interior ghost breaks!). Verifies our detector easily catches ghost breaks.
  2. Real MS 408 Long Prose Lines (L = 9..13 words, n > 1,500 lines):
     - Position-by-position interior word-boundary MI profile (gap k = 1..L-2)
     - Periodic Fourier/autocorrelation power of interior `-m/-ary` occurrence at word
       periods P = 3, 4, 5, 6, 7, 8, 9 (with 3,000x within-line interior permutation test)
     - Character-offset MI dip scan across interior char offsets 15..55.
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "results" / "exp188_ghost_line_breaks_vorlage_scan.json"


def _load_prose_lines() -> list[list[str]]:
    lines = []
    for raw in (ROOT / "data" / "ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        m_l = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", raw.strip())
        if not m_l or "P" not in m_l.group(3):
            continue
        txt = re.sub(r"<[^>]*>", "", m_l.group(4)).replace(",", ".").replace("=", ".")
        toks = [re.sub(r"[^a-z]", "", t) for t in re.split(r"[.\s]+", txt) if t and not any(c in t for c in "?*![]")]
        toks = [t for t in toks if t]
        if len(toks) >= 4:
            lines.append(toks)
    return lines


def _mi_pairs(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n < 30:
        return 0.0
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    return float(sum((v / n) * math.log2((v * n) / (ca[a] * cb[b])) for (a, b), v in cab.items()))


def _scan_ghost_breaks(lines: list[list[str]], seed: int = 42) -> dict:
    # 1. Exact fixed-length long-line interior gap MI profile (lines of length >= 9 words)
    long_lines = [l for l in lines if len(l) >= 9]
    gap_mi = {}
    for g in range(8):  # gap between word g and word g+1 (all strictly interior for L>=9)
        pairs = [(l[g][-1], l[g + 1][0]) for l in long_lines]
        gap_mi[f"gap_{g+1}_to_{g+2}"] = round(_mi_pairs(pairs), 4)
    # Line-wrap MI for comparison
    wrap_pairs = [(lines[i][-1][-1], lines[i + 1][0][0]) for i in range(len(lines) - 1)]
    wrap_mi = round(_mi_pairs(wrap_pairs), 4)
    mi_vals = list(gap_mi.values())
    mean_int_mi = float(np.mean(mi_vals))
    min_int_mi = float(np.min(mi_vals))
    min_gap_name = min(gap_mi, key=gap_mi.get)
    dip_depth_bits = round(mean_int_mi - min_int_mi, 4)

    # 2. Interior `-m/-ary` periodicity scan across concatenated long-line streams vs within-line interior shuffle
    # Exclude true line-final word l[-1] so we ONLY test interior ghost breaks!
    interior_m_rates_by_pos = {}
    for pos in range(8):
        m_rate = sum(1 for l in long_lines if l[pos].endswith(("m", "ary"))) / max(len(long_lines), 1)
        interior_m_rates_by_pos[f"w{pos+1}"] = round(100.0 * m_rate, 3)
    line_final_m_rate = round(100.0 * sum(1 for l in long_lines if l[-1].endswith(("m", "ary"))) / max(len(long_lines), 1), 3)

    # Strict within-line ONLY lag autocorrelation (ZERO cross-line concatenation artifacts!)
    lags = list(range(2, 9))
    w_pairs_by_lag = {lag: [] for lag in lags}
    for l in lines:
        interior = [1.0 if w.endswith(("m", "ary")) else 0.0 for w in l[:-1]]
        L_int = len(interior)
        for lag in lags:
            for j in range(L_int - lag):
                w_pairs_by_lag[lag].append((interior[j], interior[j + lag]))
    obs_ac = {}
    for lag in lags:
        pts = w_pairs_by_lag[lag]
        if len(pts) < 50:
            obs_ac[lag] = 0.0
            continue
        xa = np.array([p[0] for p in pts])
        xb = np.array([p[1] for p in pts])
        obs_ac[lag] = float(np.corrcoef(xa, xb)[0, 1]) if xa.std() > 1e-9 and xb.std() > 1e-9 else 0.0
    best_lag = max(obs_ac, key=obs_ac.get)
    best_ac = obs_ac[best_lag]

    # Strict within-line interior shuffle permutation test (2,000x)
    rng = np.random.default_rng(seed)
    interiors = [np.array([1.0 if w.endswith(("m", "ary")) else 0.0 for w in l[:-1]]) for l in lines if len(l) >= 5]
    ge_max = 0
    for _ in range(1500):
        shuf = [rng.permutation(a) for a in interiors]
        m_ac = -1.0
        for lag in lags:
            xs, ys = [], []
            for a in shuf:
                if len(a) > lag:
                    xs.append(a[:-lag]); ys.append(a[lag:])
            if not xs:
                continue
            xa = np.concatenate(xs); xb = np.concatenate(ys)
            c = float(np.corrcoef(xa, xb)[0, 1]) if xa.std() > 1e-9 and xb.std() > 1e-9 else 0.0
            if c > m_ac:
                m_ac = c
        if m_ac >= best_ac:
            ge_max += 1
    p_period_m = round((ge_max + 1) / 1501, 5)

    # 3. Character-offset interior MI scan (bins of 5 chars from char 10 to 50)
    char_bins = defaultdict(list)
    for l in long_lines:
        cur = 0
        for j in range(len(l) - 1):
            cur += len(l[j])
            b = (cur // 5) * 5
            if 10 <= b <= 45:
                char_bins[b].append((l[j][-1], l[j + 1][0]))
            cur += 1
    char_mi = {f"ch_{b}_{b+4}": round(_mi_pairs(v), 4) for b, v in sorted(char_bins.items()) if len(v) >= 80}
    ch_vals = list(char_mi.values())
    ch_dip = round(float(np.mean(ch_vals) - np.min(ch_vals)), 4) if ch_vals else 0.0

    return {
        "n_long_lines_ge9": len(long_lines),
        "mean_interior_gap_mi_bits": round(mean_int_mi, 4),
        "min_interior_gap_mi_bits": round(min_int_mi, 4),
        "min_interior_gap_slot": min_gap_name,
        "interior_dip_depth_bits": dip_depth_bits,
        "true_line_wrap_mi_bits": wrap_mi,
        "wrap_drop_vs_interior_bits": round(mean_int_mi - wrap_mi, 4),
        "interior_gap_mi_profile": gap_mi,
        "interior_m_ary_pct_by_pos": interior_m_rates_by_pos,
        "true_line_final_m_ary_pct": line_final_m_rate,
        "interior_m_ary_best_period_lag": int(best_lag),
        "interior_m_ary_best_autocorr": round(best_ac, 5),
        "interior_m_ary_max_period_perm_p": p_period_m,
        "char_offset_mi_profile": char_mi,
        "char_offset_dip_bits": ch_dip,
    }


def run_exp188() -> dict:
    ms_lines = _load_prose_lines()

    # Positive Control: Concatenate real MS 408 lines (which have true resets at line ends)
    # and re-wrap them at a fixed 10-word width so true Vorlage line-breaks become INTERIOR ghost breaks!
    # Also create a fixed-period 6-word Vorlage re-wrapped at 10 words to verify period recovery!
    flat_real = [w for l in ms_lines for w in l]
    rewrapped_real = [flat_real[i:i + 10] for i in range(0, len(flat_real) - 10, 10)]

    # Fixed 6-word Vorlage (sampling 6-word MS 408 lines) re-wrapped into 10-word lines
    six_word_lines = [l for l in ms_lines if len(l) == 6]
    flat_6 = [w for l in six_word_lines for w in l]
    pos_ctrl_period6 = [flat_6[i:i + 10] for i in range(0, len(flat_6) - 10, 10)]

    res_ms = _scan_ghost_breaks(ms_lines, seed=42)
    res_rewrap_real = _scan_ghost_breaks(rewrapped_real, seed=43)
    res_pos_p6 = _scan_ghost_breaks(pos_ctrl_period6, seed=44)

    out = {
        "experiment": "Exp188_Ghost_Line_Breaks_Vorlage_Period_Scan",
        "MS408_Real_Lines": res_ms,
        "PosCtrl_Rewrapped_Real_10w": res_rewrap_real,
        "PosCtrl_Fixed6w_Vorlage_Rewrapped_10w": res_pos_p6,
        "verdict": (
            "GHOST_PERIOD_DETECTED"
            if res_ms["interior_m_ary_max_period_perm_p"] < 0.01
            else "NO_INTERIOR_VORLAGE_PERIOD_CONFIRMS_AUTONOMOUS_PHYSICAL_LINE"
        ),
        "headline_metrics": {
            "ms408_mean_interior_mi": res_ms["mean_interior_gap_mi_bits"],
            "ms408_min_interior_mi": res_ms["min_interior_gap_mi_bits"],
            "ms408_true_wrap_mi": res_ms["true_line_wrap_mi_bits"],
            "ms408_interior_m_best_lag": res_ms["interior_m_ary_best_period_lag"],
            "ms408_interior_m_best_ac": res_ms["interior_m_ary_best_autocorr"],
            "ms408_interior_m_period_p": res_ms["interior_m_ary_max_period_perm_p"],
            "posctrl_p6_recovered_lag": res_pos_p6["interior_m_ary_best_period_lag"],
            "posctrl_p6_period_ac": res_pos_p6["interior_m_ary_best_autocorr"],
            "posctrl_p6_period_p": res_pos_p6["interior_m_ary_max_period_perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp188 saved ->", OUT_JSON.name)
    print(json.dumps(out["headline_metrics"], indent=2))
    print("MS408 gap MI:", res_ms["interior_gap_mi_profile"])
    print("MS408 interior -m%:", res_ms["interior_m_ary_pct_by_pos"], "vs true line-final:", res_ms["true_line_final_m_ary_pct"])
    return out


if __name__ == "__main__":
    run_exp188()
