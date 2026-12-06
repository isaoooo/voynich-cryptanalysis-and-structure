#!/usr/bin/env python3
"""
Exp640 (640-Experiment Milestone / External Real-Language Showdown — 勝負手, W3):
Direct Confrontation of MS 408's 4 Liquid Nominal Suffixes (`-al, -ol, -ar, -or`) Against
Authentic 15c Latin 4 Case/Declension Endings (`-us, -a, -um, -is` in Celsus, Macer, Apicius)
& Old Italian 4 Gender/Number Endings (`-a, -o, -e, -i` in Old Italian Prose & Dante) +
Within-Line Shuffled MS 408 Negative Control!

Prior-check context (src/check_prior_experiments.py):
  - Directly tests whether MS 408's 4-liquid 2D factorial grammar (Exp634/636/637/639: massive
    line-position spread `V:a vs V:o`, same-stem minimal-pair shifts, W_0/W_last concentration,
    and neighbor JSD) behaves like natural-language nominal inflection (Latin case / Italian
    gender+number) OR occupies a distinct regime of line-slot-locked nominal classification!
  - Evaluates EVERY corpus on 5 identical, apples-to-apples structural metrics:
      1. Line-position spread across the 4 endings (`max_pos - min_pos`, Kruskal-Wallis H & p).
      2. Same-stem minimal-pair line-position shifts (`max |Δpos|` & fraction of 6 pairs p < 0.05).
      3. Boundary concentration spread (`W_0` spread pp + `W_last` spread pp).
      4. Lexical neighbor divergence (`mean pairwise JSD` across the 4 endings on Top-25 Left &
         Right neighbor words — natural languages have STRONG neighbor JSD!).
      5. Blind Odd->Even 16-cell profile replication (`Spearman r` across 4 endings × 4 metrics).
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import kruskal, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp640_640exp_milestone_external_4ending_latin_italian_showdown.json"


def _alpha_words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z]+", text)]


def _chunk(words: list[str], n: int = 9) -> list[list[str]]:
    return [words[i:i + n] for i in range(0, len(words) - n + 1, n)]


def _split_4sufs(w: str, sufs: list[str]):
    # Match longest suffix first so -um/-us/-is beat -a/-o/-e/-i
    for s in sorted(sufs, key=len, reverse=True):
        if w.endswith(s) and len(w) > len(s) + 1:
            return w[:-len(s)], s
    return None, None


def _jsd(c1: np.ndarray, c2: np.ndarray) -> float:
    p = (c1 + 0.5) / (c1.sum() + 0.5 * len(c1))
    q = (c2 + 0.5) / (c2.sum() + 0.5 * len(c2))
    return float(jensenshannon(p, q, base=2.0) ** 2)


def _eval_corpus(label: str, family: str, lines: list[list[str]], sufs: list[str]) -> dict:
    sub = [ws for ws in lines if len(ws) >= 4][:2500]
    top25 = [w for w, _ in Counter(w for ws in sub for w in ws).most_common(25)]
    top25_idx = {w: i for i, w in enumerate(top25)}
    n_nb = len(top25) + 2  # + BOUNDARY, + OTHER

    by_s_pos = {s: [] for s in sufs}
    by_s_w0 = {s: [] for s in sufs}
    by_s_wl = {s: [] for s in sufs}
    by_s_par = {(s, p): [[], [], []] for s in sufs for p in (0, 1)}
    stem_pos = defaultdict(lambda: defaultdict(list))
    left_cnt = {s: np.zeros(n_nb, dtype=float) for s in sufs}
    right_cnt = {s: np.zeros(n_nb, dtype=float) for s in sufs}

    for li, ws in enumerate(sub):
        L = len(ws)
        par = li % 2
        for j, w in enumerate(ws):
            st, s = _split_4sufs(w, sufs)
            if s is None:
                continue
            rel = j / max(L - 1, 1)
            w0 = 1 if j == 0 else 0
            wl = 1 if j == L - 1 else 0
            by_s_pos[s].append(rel)
            by_s_w0[s].append(w0)
            by_s_wl[s].append(wl)
            by_s_par[(s, par)][0].append(rel)
            by_s_par[(s, par)][1].append(w0)
            by_s_par[(s, par)][2].append(wl)
            stem_pos[st][s].append(rel)
            li_idx = n_nb - 2 if j == 0 else top25_idx.get(ws[j - 1], n_nb - 1)
            ri_idx = n_nb - 2 if j == L - 1 else top25_idx.get(ws[j + 1], n_nb - 1)
            left_cnt[s][li_idx] += 1
            right_cnt[s][ri_idx] += 1

    # 1. Line-position spread & Kruskal-Wallis
    means = {s: float(np.mean(by_s_pos[s])) if by_s_pos[s] else 0.5 for s in sufs}
    w0s = {s: 100.0 * float(np.mean(by_s_w0[s])) if by_s_w0[s] else 0.0 for s in sufs}
    wls = {s: 100.0 * float(np.mean(by_s_wl[s])) if by_s_wl[s] else 0.0 for s in sufs}
    pos_spread = max(means.values()) - min(means.values())
    w0_spread = max(w0s.values()) - min(w0s.values())
    wl_spread = max(wls.values()) - min(wls.values())
    valid_groups = [by_s_pos[s] for s in sufs if len(by_s_pos[s]) >= 10]
    kw_h, kw_p = kruskal(*valid_groups) if len(valid_groups) >= 2 else (0.0, 1.0)

    # 2. Same-stem minimal-pair line-position shifts across all 6 pairs
    pair_deltas = []
    n_sig_pairs = 0
    total_shared_pairs = 0
    for i in range(len(sufs)):
        for j in range(i + 1, len(sufs)):
            s1, s2 = sufs[i], sufs[j]
            diffs = [
                float(np.mean(sd[s1])) - float(np.mean(sd[s2]))
                for sd in stem_pos.values()
                if len(sd[s1]) >= 4 and len(sd[s2]) >= 4
            ]
            total_shared_pairs += len(diffs)
            if len(diffs) >= 6:
                d_mean = abs(float(np.mean(diffs)))
                _, pv = wilcoxon(diffs) if any(x != 0 for x in diffs) else (0.0, 1.0)
                pair_deltas.append(d_mean)
                if pv < 0.05:
                    n_sig_pairs += 1
    max_same_stem_delta = max(pair_deltas) if pair_deltas else 0.0

    # 3. Mean pairwise Left & Right neighbor JSD (strictly excluding BOUNDARY column for pure lexical syntax!)
    jsd_l, jsd_r = [], []
    for i in range(len(sufs)):
        for j in range(i + 1, len(sufs)):
            s1, s2 = sufs[i], sufs[j]
            # Exclude BOUNDARY (index n_nb - 2) to measure pure lexical neighbor context
            idx_lex = [k for k in range(n_nb) if k != n_nb - 2]
            jsd_l.append(_jsd(left_cnt[s1][idx_lex], left_cnt[s2][idx_lex]))
            jsd_r.append(_jsd(right_cnt[s1][idx_lex], right_cnt[s2][idx_lex]))
    mean_lex_jsd_l = float(np.mean(jsd_l))
    mean_lex_jsd_r = float(np.mean(jsd_r))

    # 4. Blind Odd->Even replication across 4 endings x 3 positional metrics (12 cells, z-scored per metric)
    vo, ve = [], []
    for mi in range(3):
        ov = np.array([float(np.mean(by_s_par[(s, 1)][mi])) if by_s_par[(s, 1)][mi] else 0.0 for s in sufs])
        ev = np.array([float(np.mean(by_s_par[(s, 0)][mi])) if by_s_par[(s, 0)][mi] else 0.0 for s in sufs])
        if ov.std() > 0 and ev.std() > 0:
            vo.extend(((ov - ov.mean()) / ov.std()).tolist())
            ve.extend(((ev - ev.mean()) / ev.std()).tolist())
    r_oe, p_oe = spearmanr(vo, ve) if len(vo) >= 8 else (0.0, 1.0)

    return {
        "label": label,
        "family": family,
        "suffixes": sufs,
        "n_lines": len(sub),
        "n_4ending_tokens": sum(len(by_s_pos[s]) for s in sufs),
        "pos_spread": round(pos_spread, 4),
        "kruskal_H": round(float(kw_h), 2),
        "kruskal_p": float(f"{kw_p:.3e}"),
        "w0_spread_pp": round(w0_spread, 2),
        "wlast_spread_pp": round(wl_spread, 2),
        "same_stem_max_abs_delta_pos": round(max_same_stem_delta, 4),
        "same_stem_n_sig_pairs_of_6": n_sig_pairs,
        "same_stem_total_stem_pairs": total_shared_pairs,
        "mean_lexical_left_jsd_bits": round(mean_lex_jsd_l, 5),
        "mean_lexical_right_jsd_bits": round(mean_lex_jsd_r, 5),
        "blind_odd_even_pos12_r": round(0.0 if np.isnan(r_oe) else float(r_oe), 4),
        "blind_odd_even_pos12_p": float(f"{(1.0 if np.isnan(p_oe) else p_oe):.3e}"),
        "per_suffix_mean_pos": {f"-{s}": round(means[s], 4) for s in sufs},
    }


def run_exp640() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 4 and str(ln.language) == "B"]
    ms_a = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 4 and str(ln.language) == "A"]
    rng = random.Random(42)
    ms_b_shuf = [rng.sample(ws, len(ws)) for ws in ms_b]

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())["corpora"]
    ce_w = _alpha_words((ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text())
    it_w = _alpha_words((ROOT / "data/corpora_compact/italian_old_words.txt").read_text())
    da_raw = (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text()
    da_lines = [_alpha_words(ln) for ln in da_raw.splitlines() if len(_alpha_words(ln)) >= 4]
    if len(da_lines) < 200:
        da_lines = _chunk(_alpha_words(da_raw), 9)

    macer_w = [w.lower() for w in lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apicius_w = [w.lower() for w in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]

    ms_sufs = ["al", "ol", "ar", "or"]
    lat_sufs = ["us", "a", "um", "is"]
    it_sufs = ["a", "o", "e", "i"]

    results = [
        _eval_corpus("MS408_Currier_A_4Liquids", "MS408", ms_a, ms_sufs),
        _eval_corpus("MS408_Currier_B_4Liquids", "MS408", ms_b, ms_sufs),
        _eval_corpus("Latin_Celsus_4Cases_9w", "Latin", _chunk(ce_w, 9), lat_sufs),
        _eval_corpus("Latin_Macer_4Cases_Hexameter7w", "Latin_Verse", _chunk(macer_w, 7), lat_sufs),
        _eval_corpus("Latin_Apicius_4Cases_9w", "Latin_Recipes", _chunk(apicius_w, 9), lat_sufs),
        _eval_corpus("Old_Italian_Prose_4Endings_9w", "Italian", _chunk(it_w, 9), it_sufs),
        _eval_corpus("Italian_Dante_4Endings_Verse", "Italian_Verse", da_lines, it_sufs),
        _eval_corpus("NegCtrl_Shuffled_MS408_CurB", "NegCtrl", ms_b_shuf, ms_sufs),
    ]

    # Compute summary gap: MS 408 vs Natural Languages on Line-Position Spread vs Lexical Neighbor JSD
    nat = [r for r in results if r["family"] not in ("MS408", "NegCtrl")]
    ms = [r for r in results if r["family"] == "MS408"]
    summary = {
        "ms408_mean_pos_spread": round(float(np.mean([r["pos_spread"] for r in ms])), 4),
        "natlang_mean_pos_spread": round(float(np.mean([r["pos_spread"] for r in nat])), 4),
        "ms408_over_natlang_pos_spread_ratio": round(
            float(np.mean([r["pos_spread"] for r in ms])) / max(float(np.mean([r["pos_spread"] for r in nat])), 1e-6), 2
        ),
        "ms408_mean_same_stem_max_delta": round(float(np.mean([r["same_stem_max_abs_delta_pos"] for r in ms])), 4),
        "natlang_mean_same_stem_max_delta": round(float(np.mean([r["same_stem_max_abs_delta_pos"] for r in nat])), 4),
        "ms408_mean_lexical_jsd_bits": round(float(np.mean([0.5 * (r["mean_lexical_left_jsd_bits"] + r["mean_lexical_right_jsd_bits"]) for r in ms])), 5),
        "natlang_mean_lexical_jsd_bits": round(float(np.mean([0.5 * (r["mean_lexical_left_jsd_bits"] + r["mean_lexical_right_jsd_bits"]) for r in nat])), 5),
    }

    out = {
        "experiment": "Exp640 (640-Exp Milestone / 勝負手): Direct External Showdown — MS 408 4 Liquid Suffixes vs Latin 4 Cases & Old Italian 4 Gender/Number Endings",
        "summary_ms408_vs_natural_languages": summary,
        "corpora": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp640()
