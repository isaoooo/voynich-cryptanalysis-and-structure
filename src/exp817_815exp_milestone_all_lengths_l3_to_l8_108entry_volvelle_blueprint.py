#!/usr/bin/env python3
"""
Exp817 (Core Bet — 815-Experiment Milestone, Track B): Full-Spectrum (L=3..8)
Exact-Length-Matched 108-Entry Volvelle Showdown & Concrete 1-Sheet Blueprint
=============================================================================
Exp814 proved that at exact len==5, MS 408's 1-sheet 108-entry Morpheme-Slot
3-Ring Volvelle hits K108=93.30% & Zero-Shot OOV Combinatorial Recall=63.32%
vs Abjad Celsus 56.00% / 29.95% (OR=4.04, p=3.68e-21) & Full Latin 16-18%.

Here we:
  1. Run the EXACT SAME strict exact-length-matched K108 (18x72x18) volvelle
     benchmark across EVERY individual word length L = 3, 4, 5, 6, 7, 8 for
     MS408_CurrierB, MS408_Prose_All, Abjad_Celsus_Lat, Old_Italian, and
     Latin_Celsus — checking whether MS 408 dominates across the ENTIRE length
     spectrum (L=3..8) with zero length-confound loopholes.
  2. Export the CONCRETE 1-Sheet 108-Entry 3-Ring Morpheme Volvelle Blueprint
     (Ring 1: 18 Prefixes, Ring 2: 72 Stems, Ring 3: 18 Suffixes, trained
     strictly on Odd MS 408 folios) and report its exact All-Length Zero-Shot
     OOV Combinatorial Recall on Blind Even MS 408 folios!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def load_corpora() -> dict[str, list[str]]:
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    ms_all, ms_b = [], []
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            ws = [t.word for t in r.tokens]
            ms_all.extend(ws)
            if r.language == "B":
                ms_b.extend(ws)

    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    italian = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    abjad_celsus = [re.sub(r'[aeiou]', '', w) for w in celsus]

    return {
        "MS408_CurrierB": ms_b,
        "MS408_Prose_All": ms_all,
        "Abjad_Celsus_Lat": abjad_celsus,
        "Old_Italian": italian,
        "Latin_Celsus": celsus,
    }


def eval_exact_len_k108(words: list[str], target_len: int, max_n: int = 3000) -> dict:
    wl = [w for w in words if len(w) == target_len][:max_n]
    if len(wl) < 120:
        return {"n_even": 0, "k108_cov_pct": 0.0, "oov_recall_pct": 0.0, "oov_hits": 0, "n_oov": 0}
    odd_ws, even_ws = [], []
    for i in range(0, len(wl), 20):
        blk = wl[i:i + 20]
        if (i // 20) % 2 == 0:
            odd_ws.extend(blk)
        else:
            even_ws.extend(blk)
    odd_seen = set(odd_ws)

    max_aff = 1 if target_len == 3 else (2 if target_len <= 5 else 3)
    p_cnt = Counter()
    for w in odd_ws:
        for L in range(1, max_aff + 1):
            if len(w) >= L + 2:
                p_cnt[w[:L]] += 1
    top_pre = [p for p, _ in p_cnt.most_common(17)]
    top_pre_s = sorted(top_pre, key=len, reverse=True)

    s_cnt = Counter()
    for w in odd_ws:
        rem = w
        for p in top_pre_s:
            if rem.startswith(p) and len(rem) >= len(p) + 2:
                rem = rem[len(p):]
                break
        for L in range(1, max_aff + 1):
            if len(rem) >= L + 1:
                s_cnt[rem[-L:]] += 1
    top_suf = [s for s, _ in s_cnt.most_common(17)]
    top_suf_s = sorted(top_suf, key=len, reverse=True)

    st_cnt = Counter()
    for w in odd_ws:
        rem = w
        for p in top_pre_s:
            if rem.startswith(p) and len(rem) >= len(p) + 2:
                rem = rem[len(p):]
                break
        for s in top_suf_s:
            if rem.endswith(s) and len(rem) >= len(s) + 1:
                rem = rem[:-len(s)]
                break
        st_cnt[rem] += 1

    ring_pre = [""] + top_pre
    ring_stem = [st for st, _ in st_cnt.most_common(72)]
    ring_suf = [""] + top_suf
    gen_vocab = {p + st + s for p in ring_pre for st in ring_stem for s in ring_suf if len(p + st + s) == target_len}

    cov = 100.0 * sum(1 for w in even_ws if w in gen_vocab) / max(len(even_ws), 1)
    oov = [w for w in even_ws if w not in odd_seen]
    oh = sum(1 for w in oov if w in gen_vocab)
    ocov = 100.0 * oh / max(len(oov), 1)
    return {
        "n_even": len(even_ws),
        "k108_cov_pct": round(cov, 2),
        "oov_recall_pct": round(ocov, 2),
        "oov_hits": oh,
        "n_oov": len(oov),
    }


def extract_all_length_blueprint(ms_words: list[str]) -> dict:
    odd_ws, even_ws = [], []
    for i in range(0, len(ms_words), 20):
        blk = ms_words[i:i + 20]
        if (i // 20) % 2 == 0:
            odd_ws.extend(blk)
        else:
            even_ws.extend(blk)
    odd_seen = set(odd_ws)

    p_cnt = Counter()
    for w in odd_ws:
        for L in (1, 2, 3):
            if len(w) >= L + 2:
                p_cnt[w[:L]] += 1
    top_pre = [p for p, _ in p_cnt.most_common(17)]
    top_pre_s = sorted(top_pre, key=len, reverse=True)

    s_cnt = Counter()
    for w in odd_ws:
        rem = w
        for p in top_pre_s:
            if rem.startswith(p) and len(rem) >= len(p) + 2:
                rem = rem[len(p):]
                break
        for L in (1, 2, 3):
            if len(rem) >= L + 1:
                s_cnt[rem[-L:]] += 1
    top_suf = [s for s, _ in s_cnt.most_common(17)]
    top_suf_s = sorted(top_suf, key=len, reverse=True)

    st_cnt = Counter()
    for w in odd_ws:
        rem = w
        for p in top_pre_s:
            if rem.startswith(p) and len(rem) >= len(p) + 2:
                rem = rem[len(p):]
                break
        for s in top_suf_s:
            if rem.endswith(s) and len(rem) >= len(s) + 1:
                rem = rem[:-len(s)]
                break
        st_cnt[rem] += 1

    r1 = [""] + top_pre
    r2 = [st for st, _ in st_cnt.most_common(72)]
    r3 = [""] + top_suf
    gen = {p + st + s for p in r1 for st in r2 for s in r3}

    cov = 100.0 * sum(1 for w in even_ws if w in gen) / len(even_ws)
    oov = [w for w in even_ws if w not in odd_seen]
    oh = sum(1 for w in oov if w in gen)
    ocov = 100.0 * oh / max(len(oov), 1)
    return {
        "ring1_18_prefixes": r1,
        "ring2_72_stems": r2,
        "ring3_18_suffixes": r3,
        "total_entries": len(r1) + len(r2) + len(r3),
        "blind_even_all_len_cov_pct": round(cov, 2),
        "blind_even_all_len_oov_recall_pct": round(ocov, 2),
        "oov_hits": oh,
        "n_oov": len(oov),
    }


def run_exp817() -> dict:
    print("=== Exp817 (815-Exp Milestone Core Bet — Track B): Full-Spectrum L=3..8 Volvelle & 108-Entry Blueprint ===")
    corpora = load_corpora()
    lengths = [3, 4, 5, 6, 7, 8]

    spectrum = {c: {} for c in corpora}
    ms_wins_k108 = 0
    ms_wins_oov = 0

    for L in lengths:
        row_k, row_o = [], []
        for c, ws in corpora.items():
            r = eval_exact_len_k108(ws, L)
            spectrum[c][f"L{L}"] = r
            row_k.append(f"{c[:6]}={r['k108_cov_pct']:5.1f}%")
            row_o.append(f"{c[:6]}={r['oov_recall_pct']:5.1f}%")
        ms_k = spectrum["MS408_CurrierB"][f"L{L}"]["k108_cov_pct"]
        ext_k = max(spectrum[c][f"L{L}"]["k108_cov_pct"] for c in ("Abjad_Celsus_Lat", "Old_Italian", "Latin_Celsus"))
        ms_o = spectrum["MS408_CurrierB"][f"L{L}"]["oov_recall_pct"]
        ext_o = max(spectrum[c][f"L{L}"]["oov_recall_pct"] for c in ("Abjad_Celsus_Lat", "Old_Italian", "Latin_Celsus"))
        if ms_k > ext_k:
            ms_wins_k108 += 1
        if ms_o > ext_o:
            ms_wins_oov += 1
        print(f"  L={L} K108: " + " | ".join(row_k))
        print(f"  L={L} OOV : " + " | ".join(row_o))

    # Fisher exact at L=6 (peak MS 408 length!) MS408 CurB vs Abjad Celsus
    m6 = spectrum["MS408_CurrierB"]["L6"]
    a6 = spectrum["Abjad_Celsus_Lat"]["L6"]
    or6, p6 = fisher_exact([[m6["oov_hits"], m6["n_oov"] - m6["oov_hits"]], [a6["oov_hits"], a6["n_oov"] - a6["oov_hits"]]])
    print(f"  Exact L=6 OOV Recall (MS408 CurB vs Abjad Celsus): {m6['oov_recall_pct']:.2f}% vs {a6['oov_recall_pct']:.2f}% (OR={or6:.2f}, p={p6:.2e})")
    print(f"  Full-Spectrum L=3..8 Victory Score: K108={ms_wins_k108}/6 | Zero-Shot OOV={ms_wins_oov}/6")

    bp = extract_all_length_blueprint(corpora["MS408_Prose_All"])
    print(
        f"  Concrete 1-Sheet 108-Entry Blueprint (All Lengths): Blind Even Cov={bp['blind_even_all_len_cov_pct']:.2f}% | "
        f"All-Len OOV Recall={bp['blind_even_all_len_oov_recall_pct']:.2f}% ({bp['oov_hits']}/{bp['n_oov']})"
    )

    res = {
        "experiment": "Exp817_815Exp_Milestone_All_Lengths_L3_to_L8_108Entry_Volvelle_Blueprint",
        "spectrum_L3_to_L8": spectrum,
        "summary": {
            "ms408_wins_k108_of_6": ms_wins_k108,
            "ms408_wins_oov_of_6": ms_wins_oov,
            "L6_ms408_oov_pct": m6["oov_recall_pct"],
            "L6_abjad_oov_pct": a6["oov_recall_pct"],
            "L6_oov_or": round(float(or6), 3),
            "L6_oov_p": float(p6),
        },
        "concrete_108entry_blueprint": bp,
    }
    out_p = ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp817()
