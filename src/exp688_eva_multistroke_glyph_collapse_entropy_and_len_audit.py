#!/usr/bin/env python3
"""
Exp688 (Breakthrough 3): Testing the EVA Multi-Stroke / Glyph-Decomposition Hypothesis
(Does Collapsing Multi-Stroke EVA Units Restore Natural-Language h2 ~ 2.4 bits & Erase adj_len_r?)
==================================================================================================
Exp684 proved MS 408 spaces are TRUE word boundaries (4.44% merge == Normal Latin 4.41%).
Yet MS 408's word-internal conditional character entropy h2 = 1.61 bits is 0.80 bits lower than
Normal Latin (2.41) & Old Italian (2.29), and its adjacent word-length correlation is +0.1556!

Could BOTH anomalies simply be artifacts of EVA decomposing single multi-stroke Voynich glyphs
(ch, sh, ee, ii, in, iin, aiin, ckh, cth, cph, cfh, qo, dy) into multiple ASCII characters?
We test TWO independent collapse regimes against matched Normal Latin & Old Italian controls:
  - Regime A (Paleographic EVA Ligatures):
      L0 Raw EVA -> L1 Benches & Pedestaled Gallows (ch/sh/ckh/cth/cph/cfh)
      -> L2 + Doubled/Minims (ee/ii/iin/aiin) -> L3 + Common Compound Units (qo/dy/ey/ol/ar/or/al)
  - Regime B (Unsupervised Intra-Word BPE):
      Iteratively merge the top K = 0, 5, 10, 20, 35, 50 most frequent intra-word symbol pairs
      identically on MS 408, Normal Latin (Celsus), and Normal Old Italian!
At every step, measure: mean_glyph_len, h1_bits, h2_bits, and within-line adj_len_r!
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def calc_h1_h2_tokens(seq_list: list[list[str]]) -> tuple[float, float]:
    c1, c2, c3 = Counter(), Counter(), Counter()
    for seq in seq_list:
        s = ["^"] + seq + ["$"]
        for i in range(len(s) - 1):
            c1[s[i]] += 1
            c2[(s[i], s[i + 1])] += 1
        for i in range(len(s) - 2):
            c3[(s[i], s[i + 1], s[i + 2])] += 1
    tot2 = sum(c2.values())
    tot3 = sum(c3.values())
    h1 = -sum((cnt / tot2) * np.log2(cnt / c1[a]) for (a, b), cnt in c2.items()) if tot2 else 0.0
    h2 = -sum((cnt / tot3) * np.log2(cnt / c2[(a, b)]) for (a, b, c), cnt in c3.items()) if tot3 else 0.0
    return float(h1), float(h2)


def eval_seq_lines(lines_seqs: list[list[list[str]]]) -> dict:
    all_seqs = [s for ln in lines_seqs for s in ln if s]
    h1, h2 = calc_h1_h2_tokens(all_seqs)
    m_len = float(np.mean([len(s) for s in all_seqs]))
    alph = len({g for s in all_seqs for g in s})
    l1, l2 = [], []
    for ln in lines_seqs:
        for j in range(len(ln) - 1):
            l1.append(len(ln[j]))
            l2.append(len(ln[j + 1]))
    r, p = spearmanr(l1, l2)
    if np.isnan(r):
        r, p = 0.0, 1.0
    return {
        "alphabet_size": alph,
        "mean_glyph_len": round(m_len, 2),
        "h1_bits": round(h1, 3),
        "h2_bits": round(h2, 3),
        "adj_len_r": round(float(r), 4),
        "adj_len_p": float(f"{p:.3e}"),
    }


def tokenize_paleo(w: str, level: int) -> list[str]:
    if level == 0:
        return list(w)
    if level == 1:
        pat = r"ckh|cth|cph|cfh|ch|sh|."
    elif level == 2:
        pat = r"ckh|cth|cph|cfh|aiin|iin|ch|sh|ee|ii|in|."
    else:
        pat = r"ckh|cth|cph|cfh|aiin|iin|edy|ch|sh|ee|ii|in|qo|dy|ey|ol|ar|or|al|."
    return re.findall(pat, w)


def run_bpe_curve(lines_ws: list[list[str]], checkpoints=(0, 5, 10, 20, 35, 50)) -> list[dict]:
    # Represent each unique word type as tuple of symbols for fast BPE
    type_counts = Counter(w for ln in lines_ws for w in ln)
    type_syms = {w: list(w) for w in type_counts}
    max_k = max(checkpoints)
    curve = []

    def snapshot(k: int, merged_pair: str):
        lines_seqs = [[type_syms[w] for w in ln] for ln in lines_ws]
        res = eval_seq_lines(lines_seqs)
        res["bpe_merges"] = k
        res["last_merge"] = merged_pair
        curve.append(res)

    if 0 in checkpoints:
        snapshot(0, "-")

    for step in range(1, max_k + 1):
        pair_counts = Counter()
        for w, cnt in type_counts.items():
            syms = type_syms[w]
            for j in range(len(syms) - 1):
                pair_counts[(syms[j], syms[j + 1])] += cnt
        if not pair_counts:
            break
        (a, b), _ = pair_counts.most_common(1)[0]
        ab = a + b
        for w in type_counts:
            syms = type_syms[w]
            if len(syms) < 2:
                continue
            new_s = []
            j = 0
            while j < len(syms):
                if j + 1 < len(syms) and syms[j] == a and syms[j + 1] == b:
                    new_s.append(ab)
                    j += 2
                else:
                    new_s.append(syms[j])
                    j += 1
            type_syms[w] = new_s
        if step in checkpoints:
            snapshot(step, f"{a}+{b}")
    return curve


def run_exp688() -> dict:
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = [[t.word for t in ln.tokens] for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    lat_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:34800]
    ita_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())[:34800]
    lat_lines = [lat_words[i:i + 8] for i in range(0, len(lat_words) - 8, 8)]
    ita_lines = [ita_words[i:i + 8] for i in range(0, len(ita_words) - 8, 8)]

    # Regime A: Paleographic EVA Ligatures on MS 408
    paleo = {}
    for lvl, name in [
        (0, "L0_Raw_EVA"),
        (1, "L1_Benches_and_Gallows"),
        (2, "L2_Plus_Minims_ee_ii_iin_aiin"),
        (3, "L3_Plus_Compounds_qo_dy_ey_ol_ar_or_al"),
    ]:
        seqs = [[tokenize_paleo(w, lvl) for w in ln] for ln in ms_lines]
        paleo[name] = eval_seq_lines(seqs)

    # Regime B: Unsupervised BPE K=0..50 on MS 408, Latin, Old Italian
    bpe_ms = run_bpe_curve(ms_lines)
    bpe_lat = run_bpe_curve(lat_lines)
    bpe_ita = run_bpe_curve(ita_lines)

    # Key comparisons at K=20 (matching ~40-symbol alphabet) and K=35
    ms_k0, ms_k20, ms_k35, ms_k50 = bpe_ms[0], bpe_ms[3], bpe_ms[4], bpe_ms[5]
    lat_k0, lat_k20 = bpe_lat[0], bpe_lat[3]
    ita_k0, ita_k20 = bpe_ita[0], bpe_ita[3]

    out = {
        "experiment": "Exp688 (Breakthrough 3): EVA Multi-Stroke Glyph Collapse & Unsupervised BPE Entropy/Length Audit",
        "regime_A_paleographic_ligatures_ms408": paleo,
        "regime_B_bpe_curves": {
            "Voynich_MS408": bpe_ms,
            "Normal_Latin_Celsus": bpe_lat,
            "Normal_Old_Italian": bpe_ita,
        },
        "summary": {
            "ms408_raw_h2": ms_k0["h2_bits"],
            "ms408_paleo_L2_h2": paleo["L2_Plus_Minims_ee_ii_iin_aiin"]["h2_bits"],
            "ms408_paleo_L2_len": paleo["L2_Plus_Minims_ee_ii_iin_aiin"]["mean_glyph_len"],
            "ms408_paleo_L2_adj_len_r": paleo["L2_Plus_Minims_ee_ii_iin_aiin"]["adj_len_r"],
            "ms408_paleo_L3_h2": paleo["L3_Plus_Compounds_qo_dy_ey_ol_ar_or_al"]["h2_bits"],
            "ms408_paleo_L3_adj_len_r": paleo["L3_Plus_Compounds_qo_dy_ey_ol_ar_or_al"]["adj_len_r"],
            "ms408_bpe20_h2": ms_k20["h2_bits"],
            "ms408_bpe20_adj_len_r": ms_k20["adj_len_r"],
            "ms408_bpe50_h2": ms_k50["h2_bits"],
            "ms408_bpe50_adj_len_r": ms_k50["adj_len_r"],
            "latin_raw_h2": lat_k0["h2_bits"],
            "latin_bpe20_h2": lat_k20["h2_bits"],
            "italian_raw_h2": ita_k0["h2_bits"],
            "italian_bpe20_h2": ita_k20["h2_bits"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp688_eva_multistroke_glyph_collapse_entropy_and_len_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 94)
    print("EXP688 — EVA MULTI-STROKE GLYPH COLLAPSE & BPE ENTROPY / ADJ_LEN_R AUDIT")
    print("=" * 94)
    print("Regime A (Paleographic EVA Ligatures on MS 408):")
    for k, v in paleo.items():
        print(f"  {k:40s} | alph={v['alphabet_size']:2d} | len={v['mean_glyph_len']:4.2f} | h1={v['h1_bits']:5.3f} | h2={v['h2_bits']:5.3f} | adj_r={v['adj_len_r']:+.4f}")
    print("\nRegime B (Unsupervised BPE K=0..50):")
    for cname, curve in [("Voynich_MS408", bpe_ms), ("Normal_Latin", bpe_lat), ("Normal_Italian", bpe_ita)]:
        print(f"  [{cname}]")
        for v in curve:
            print(f"    K={v['bpe_merges']:2d} ({v['last_merge']:>8s}) | alph={v['alphabet_size']:2d} | len={v['mean_glyph_len']:4.2f} | h1={v['h1_bits']:5.3f} | h2={v['h2_bits']:5.3f} | adj_r={v['adj_len_r']:+.4f}")
    return out


if __name__ == "__main__":
    run_exp688()
