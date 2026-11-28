#!/usr/bin/env python3
"""
Experiment 30: Scribal Ergonomics — Within-Folio Fatigue, Right-Margin Visual Anticipation
(`L-4 -> L-3 -> L-2 -> L-1`), and Oral-Reading Cadence / Alliteration & Rhyme.

Investigates three direct physical/cognitive signatures of 15th-century quill writing:
  30A. Within-Folio Scribal Fatigue (First Half vs. Second Half of Long Folios):
       Across long `@P` folios (`>= 120` tokens, evaluated globally and separately inside
       homogeneous Quire 13 Balneo [Scribe 2] and Quire 20 Starred Recipes [Scribe 3], vs.
       matched-length chunks of Celsus Latin & Dante Italian), compares Top Half vs. Bottom Half
       via paired folio-clustered Wilcoxon signed-rank tests on word entropy H1, TTR, exact
       adjacent repetition, and mean word length.
  30B. Right-Margin Visual Anticipation (`pos = L-4, L-3, L-2, L-1`):
       On interior lines (`len >= 6`, excluding Line 1), measures whether word length, `-m`
       ending rate, `-y` ending rate, `-in/-iin` ending rate, and hapax rate ramp gradually
       as the scribe approaches the right margin (`L-3 -> L-2 -> L-1`) OR jump as a discrete
       step function strictly on the final word `L-1`!
  30C. Oral-Reading Cadence & Sound/Glyph Patterning:
       Compares MS 408 vs. Celsus Latin and Dante Old Italian (each against its own within-folio
       word-order shuffle null) on:
         1. Lag-1 Word-Length Autocorrelation `r(len_i, len_{i+1})`
         2. Within-Line Alliteration (same initial char at Lag 1 & Lag 2)
         3. Within-Line Rhyme / Homoioteleuton (same 2-char suffix at Lag 1 & Lag 2)
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams


def word_entropy_bits(words: list[str]) -> float:
    n = len(words)
    if n == 0:
        return 0.0
    c = Counter(words)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def eval_half_folio_fatigue(chunks: list[list[str]]) -> dict:
    """Paired Wilcoxon test of Top Half vs. Bottom Half across matched-size folio chunks."""
    h1_top, h1_bot = [], []
    ttr_top, ttr_bot = [], []
    len_top, len_bot = [], []
    rep_top, rep_bot = [], []

    for ws in chunks:
        half = len(ws) // 2
        if half < 40:
            continue
        top = ws[:half]
        bot = ws[half:2 * half]
        h1_top.append(word_entropy_bits(top))
        h1_bot.append(word_entropy_bits(bot))
        ttr_top.append(100.0 * len(set(top)) / half)
        ttr_bot.append(100.0 * len(set(bot)) / half)
        len_top.append(float(np.mean([len(w) for w in top])))
        len_bot.append(float(np.mean([len(w) for w in bot])))
        rep_top.append(100.0 * sum(1 for i in range(half - 1) if top[i] == top[i + 1]) / (half - 1))
        rep_bot.append(100.0 * sum(1 for i in range(half - 1) if bot[i] == bot[i + 1]) / (half - 1))

    def paired_stat(a, b):
        diff = np.array(b) - np.array(a)
        if len(diff) < 6 or np.allclose(diff, 0.0):
            return {"top_mean": round(float(np.mean(a)), 4), "bot_mean": round(float(np.mean(b)), 4), "delta_bot_minus_top": round(float(diff.mean()), 4), "wilcoxon_p": 1.0}
        _, p = wilcoxon(diff)
        return {
            "top_mean": round(float(np.mean(a)), 4),
            "bot_mean": round(float(np.mean(b)), 4),
            "delta_bot_minus_top": round(float(diff.mean()), 4),
            "wilcoxon_p": float(p),
        }

    return {
        "n_folios_or_chunks": len(h1_top),
        "word_entropy_H1_bits": paired_stat(h1_top, h1_bot),
        "type_token_ratio_pct": paired_stat(ttr_top, ttr_bot),
        "mean_word_len_chars": paired_stat(len_top, len_bot),
        "adjacent_exact_repeat_pct": paired_stat(rep_top, rep_bot),
    }


def eval_cadence_and_rhyme(lines_words: list[list[str]], n_perm=500, seed=30) -> dict:
    rng = np.random.default_rng(seed)

    def stats_for_lines(lns):
        l1_x, l1_y = [], []
        allit1 = rhyme1 = n1 = 0
        allit2 = rhyme2 = n2 = 0
        for ws in lns:
            L = len(ws)
            for i in range(L - 1):
                u, v = ws[i], ws[i + 1]
                l1_x.append(len(u))
                l1_y.append(len(v))
                n1 += 1
                if u[0] == v[0]:
                    allit1 += 1
                if len(u) >= 2 and len(v) >= 2 and u[-2:] == v[-2:]:
                    rhyme1 += 1
            for i in range(L - 2):
                u, v = ws[i], ws[i + 2]
                n2 += 1
                if u[0] == v[0]:
                    allit2 += 1
                if len(u) >= 2 and len(v) >= 2 and u[-2:] == v[-2:]:
                    rhyme2 += 1
        r_len = float(np.corrcoef(l1_x, l1_y)[0, 1]) if len(l1_x) > 10 else 0.0
        return (
            r_len,
            100.0 * allit1 / max(n1, 1),
            100.0 * rhyme1 / max(n1, 1),
            100.0 * allit2 / max(n2, 1),
            100.0 * rhyme2 / max(n2, 1),
        )

    obs = stats_for_lines(lines_words)
    nulls = np.empty((n_perm, 5), dtype=np.float64)
    # Shuffle word order strictly within each line (`n_perm` times) to control for line-level register!
    for r in range(n_perm):
        shuf_lns = []
        for ws in lines_words:
            c = list(ws)
            rng.shuffle(c)
            shuf_lns.append(c)
        nulls[r] = stats_for_lines(shuf_lns)

    def summarize(ix: int):
        o = obs[ix]
        mu = float(nulls[:, ix].mean())
        sd = float(nulls[:, ix].std()) + 1e-12
        z = (o - mu) / sd
        p_two = float((1 + int(np.sum(np.abs(nulls[:, ix] - mu) >= abs(o - mu) - 1e-12))) / (n_perm + 1))
        return {"obs": round(o, 4), "within_line_shuf_null": round(mu, 4), "z_score": round(z, 2), "perm_p_two_sided": round(p_two, 5)}

    return {
        "lag1_word_length_autocorr": summarize(0),
        "lag1_alliteration_same_initial_pct": summarize(1),
        "lag1_rhyme_same_2char_suffix_pct": summarize(2),
        "lag2_alliteration_same_initial_pct": summarize(3),
        "lag2_rhyme_same_2char_suffix_pct": summarize(4),
    }


def run_exp30():
    print("\n=== EXP 30: SCRIBAL ERGONOMICS — FATIGUE, RIGHT-MARGIN ANTICIPATION & ORAL CADENCE ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]
    p_words = [t.word for ln in p_lines for t in ln.tokens]
    fc = Counter(p_words)
    hapax = {w for w, c in fc.items() if c == 1}

    # ---------- 30A: Within-Folio & Within-Paragraph Top-vs-Bottom Gradient ----------
    fol_words = defaultdict(list)
    fol_words_no_l1 = defaultdict(list)
    para_chunks_no_l1 = []
    cur_p_no_l1 = []
    prev_f = None
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        fol_words[ln.folio].extend(ws)
        if not ln.is_para_start_line:
            fol_words_no_l1[ln.folio].extend(ws)
        if ln.folio != prev_f or ln.is_para_start_line:
            if len(cur_p_no_l1) >= 40:
                para_chunks_no_l1.append(cur_p_no_l1)
            cur_p_no_l1 = [] if ln.is_para_start_line else list(ws)
            prev_f = ln.folio
        else:
            cur_p_no_l1.extend(ws)
        if ln.is_para_end_line:
            if len(cur_p_no_l1) >= 40:
                para_chunks_no_l1.append(cur_p_no_l1)
            cur_p_no_l1 = []
    if len(cur_p_no_l1) >= 40:
        para_chunks_no_l1.append(cur_p_no_l1)

    long_all = [ws for f, ws in sorted(fol_words.items()) if len(ws) >= 120]
    long_no_l1 = [ws for f, ws in sorted(fol_words_no_l1.items()) if len(ws) >= 100]
    long_q13 = [ws for f, ws in sorted(fol_words.items()) if len(ws) >= 120 and fmeta.get(f, {}).get("Q") == "M"]
    long_q20 = [ws for f, ws in sorted(fol_words.items()) if len(ws) >= 120 and fmeta.get(f, {}).get("Q") == "T"]

    streams16 = synthesize_benchmark_streams()
    lat_flat = [w for ln in streams16["Natural_Latin_Celsus"] for w in ln]
    ita_flat = [w for ln in streams16["Natural_OldItalian_Dante"] for w in ln]
    lat_chunks = [lat_flat[i:i + 250] for i in range(0, len(lat_flat) - 250, 250)]
    ita_chunks = [ita_flat[i:i + 250] for i in range(0, len(ita_flat) - 250, 250)]

    fat_all = eval_half_folio_fatigue(long_all)
    fat_no_l1 = eval_half_folio_fatigue(long_no_l1)
    fat_para_no_l1 = eval_half_folio_fatigue(para_chunks_no_l1)
    fat_q13 = eval_half_folio_fatigue(long_q13)
    fat_q20 = eval_half_folio_fatigue(long_q20)
    fat_lat = eval_half_folio_fatigue(lat_chunks)
    fat_ita = eval_half_folio_fatigue(ita_chunks)

    print(
        f"  [30A] Top-vs-Bottom Gradient (All >=120w, n={fat_all['n_folios_or_chunks']}): "
        f"dH1={fat_all['word_entropy_H1_bits']['delta_bot_minus_top']:+.4f}b (p={fat_all['word_entropy_H1_bits']['wilcoxon_p']:.4f}) | "
        f"No-Line1 Folios (n={fat_no_l1['n_folios_or_chunks']}): dH1={fat_no_l1['word_entropy_H1_bits']['delta_bot_minus_top']:+.4f}b (p={fat_no_l1['word_entropy_H1_bits']['wilcoxon_p']:.4f}), "
        f"dLen={fat_no_l1['mean_word_len_chars']['delta_bot_minus_top']:+.3f}c (p={fat_no_l1['mean_word_len_chars']['wilcoxon_p']:.4f}) | "
        f"Within-Para No-Line1 (n={fat_para_no_l1['n_folios_or_chunks']}): dH1={fat_para_no_l1['word_entropy_H1_bits']['delta_bot_minus_top']:+.4f}b (p={fat_para_no_l1['word_entropy_H1_bits']['wilcoxon_p']:.4f})"
    )

    # ---------- 30B: Right-Margin Visual Anticipation (`L-4 -> L-3 -> L-2 -> L-1`) ----------
    # Strictly interior lines (`not is_para_start_line`, `len >= 6`) so Line-1 gallows never confound!
    slots = {"L_minus_4": [], "L_minus_3": [], "L_minus_2": [], "L_minus_1_final": []}
    for ln in p_lines:
        if ln.is_para_start_line or len(ln.tokens) < 6:
            continue
        ws = [t.word for t in ln.tokens]
        slots["L_minus_4"].append(ws[-4])
        slots["L_minus_3"].append(ws[-3])
        slots["L_minus_2"].append(ws[-2])
        slots["L_minus_1_final"].append(ws[-1])

    margin_profile = {}
    for k, ws in slots.items():
        n = max(len(ws), 1)
        margin_profile[k] = {
            "n_tokens": len(ws),
            "mean_char_len": round(float(np.mean([len(w) for w in ws])), 3),
            "ends_with_m_pct": round(100.0 * sum(w.endswith("m") for w in ws) / n, 2),
            "ends_with_y_pct": round(100.0 * sum(w.endswith("y") for w in ws) / n, 2),
            "ends_with_in_pct": round(100.0 * sum(w.endswith("in") for w in ws) / n, 2),
            "global_hapax_pct": round(100.0 * sum(w in hapax for w in ws) / n, 2),
        }

    # Formal step vs ramp checks: L-2 vs L-4 (anticipation before final word?) AND L-1 vs L-2 (discrete terminal jump!)
    def fisher_slot(w_a, w_b, pred):
        ca = sum(pred(w) for w in w_a)
        cb = sum(pred(w) for w in w_b)
        _, p = fisher_exact([[ca, len(w_a) - ca], [cb, len(w_b) - cb]])
        return float(p)

    margin_tests = {
        "m_ending_L2_vs_L4_anticipation_p": fisher_slot(slots["L_minus_2"], slots["L_minus_4"], lambda w: w.endswith("m")),
        "m_ending_L1_vs_L2_terminal_step_p": fisher_slot(slots["L_minus_1_final"], slots["L_minus_2"], lambda w: w.endswith("m")),
        "hapax_L2_vs_L4_anticipation_p": fisher_slot(slots["L_minus_2"], slots["L_minus_4"], lambda w: w in hapax),
        "hapax_L1_vs_L2_terminal_step_p": fisher_slot(slots["L_minus_1_final"], slots["L_minus_2"], lambda w: w in hapax),
    }
    print(
        f"  [30B] Right-Margin Profile (n={len(slots['L_minus_1_final'])} lines >=6w): "
        f"Len L-4..L-1 = {[margin_profile[k]['mean_char_len'] for k in slots]} | "
        f"-m% = {[margin_profile[k]['ends_with_m_pct'] for k in slots]} | "
        f"Hapax% = {[margin_profile[k]['global_hapax_pct'] for k in slots]}"
    )

    # ---------- 30C: Oral-Reading Cadence, Alliteration & Rhyme (+ Domino FST Control!) ----------
    ms_lns = [[t.word for t in ln.tokens] for ln in p_lines if len(ln.tokens) >= 4]
    cad_ms = eval_cadence_and_rhyme(ms_lns, n_perm=400, seed=301)
    cad_lat = eval_cadence_and_rhyme([ln for ln in streams16["Natural_Latin_Celsus"] if len(ln) >= 4], n_perm=400, seed=302)
    cad_ita = eval_cadence_and_rhyme([ln for ln in streams16["Natural_OldItalian_Dante"] if len(ln) >= 4], n_perm=400, seed=303)
    cad_fst = eval_cadence_and_rhyme([ln for ln in streams16["Gen_LineReset_Domino_FST"] if len(ln) >= 4], n_perm=400, seed=304)

    print(
        f"  [30C] Cadence & Sound (vs within-line shuffle): "
        f"MS408 len_r={cad_ms['lag1_word_length_autocorr']['obs']:+.4f} (z={cad_ms['lag1_word_length_autocorr']['z_score']:+.2f}), "
        f"Allit1={cad_ms['lag1_alliteration_same_initial_pct']['obs']:.2f}% (z={cad_ms['lag1_alliteration_same_initial_pct']['z_score']:+.2f}), "
        f"Rhyme1={cad_ms['lag1_rhyme_same_2char_suffix_pct']['obs']:.2f}% (z={cad_ms['lag1_rhyme_same_2char_suffix_pct']['z_score']:+.2f}) | "
        f"DominoFST Rhyme1 z={cad_fst['lag1_rhyme_same_2char_suffix_pct']['z_score']:+.2f}, Latin z={cad_lat['lag1_rhyme_same_2char_suffix_pct']['z_score']:+.2f}, Italian z={cad_ita['lag1_rhyme_same_2char_suffix_pct']['z_score']:+.2f}"
    )

    out = {
        "30A_within_folio_scribal_fatigue": {
            "MS408_All_Long_Folios_ge120w": fat_all,
            "MS408_InteriorLines_NoLine1_ge100w": fat_no_l1,
            "MS408_WithinParagraph_NoLine1_ge40w": fat_para_no_l1,
            "MS408_Quire13_Balneo_Scribe2": fat_q13,
            "MS408_Quire20_Recipes_Scribe3": fat_q20,
            "Control_Celsus_Latin_250w_Chunks": fat_lat,
            "Control_Dante_Italian_250w_Chunks": fat_ita,
        },
        "30B_right_margin_anticipation": {
            "slot_profiles": margin_profile,
            "step_vs_ramp_fisher_tests": margin_tests,
        },
        "30C_oral_cadence_alliteration_rhyme": {
            "Voynich_MS408_P": cad_ms,
            "Control_Gen_LineReset_Domino_FST": cad_fst,
            "Control_Celsus_Latin": cad_lat,
            "Control_Dante_Old_Italian": cad_ita,
        },
    }
    (ROOT / "results/exp30_scribal_ergonomics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp30()
