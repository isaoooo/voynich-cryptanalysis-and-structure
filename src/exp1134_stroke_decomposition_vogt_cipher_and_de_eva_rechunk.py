#!/usr/bin/env python3
"""
Exp1134 (v15.244.0 — Breaking the EVA Character-Unit Assumption: Paleographic Stroke-Primitive
Decomposition & Vogt-Style Stroke-Expansion Cipher Bidirectional Attack):

Breaks the standard "1 EVA character (or 1 Paleo glyph) = 1 symbol" assumption with a bidirectional test:
  Part 1 (Forward Test — Vogt 2010-Style Stroke-Expansion Cipher):
    Maps real Medieval Latin (Celsus / UD Latin), Old Italian, and German plaintext letters into
    7 historical 15th-century cursive pen-stroke primitives (I=minim, O=loop, C=c-curve, A=ascender,
    D=descender, H=bar/ligature, U=hook/turn), then encodes stroke bigrams/unigrams into EVA-like
    glyphs under BOTH:
      (a) Raw Plaintext Vogt Stroke-Expansion
      (b) Vowel-Elided / Abbreviated Vogt Stroke-Expansion (testing compressed word lengths)
    Evaluates all 6 forward streams on W=10,291: h2, mean/std word length, Heaps beta, Hapax %,
    FP8, Two-Tier, and exact length-matched Minimal DFA (|Q|, forbidden bigram %, Top-3 bottleneck %).

  Part 2 (Reverse Test — MS 408 Stroke Deconstruction -> Cross-Glyph BPE/MDL Re-Chunking & Blind QAP):
    Deconstructs MS 408 (Q20 & Herbal A) glyphs into physical Davis-2020-style stroke primitives
    (i=minim, c=c-curve, o=loop, g=gallows-stem, b=bench-arch, d=descender, h=hook/bar), then
    applies unsupervised BPE re-chunking (V=22 and V=26) CROSSING original glyph boundaries.
    Runs Odd->Even blind transition-matrix QAP (Simulated Annealing) against real Medieval Latin,
    Old Italian, and German, benchmarked directly against a Positive Control (Vogt-encoded Latin
    passed through the EXACT same stroke deconstruction -> BPE re-chunking -> blind QAP pipeline!).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import _basic_fp8_metrics
from exp1118_twotier_core_hapax_8of8_calibrated_wfsa_vs_high_hapax_hybrids import _twotier_metrics
from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import match_length_histogram
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import analyze_minimal_dfa_topology
from exp1129_euro_syllable_split_and_dfa104_decompiled_blueprint import decompile_minimal_dfa

ZL_PATH = ROOT / "data/ZL3b-n.txt"
OUT_JSON = ROOT / "results/exp1134_stroke_decomposition_vogt_cipher_and_de_eva_rechunk.json"

# =============================================================================
# PART 1: 15c Cursive 7-Stroke Primitive Map (Latin script a..z -> stroke seq)
# =============================================================================
# Primitives: I=minim, O=loop, C=c-curve, A=ascender, D=descender, H=bar/cross, U=hook/turn
LATIN_TO_STROKES = {
    "a": "CO", "b": "AO", "c": "C",  "d": "CA", "e": "CH", "f": "AH",
    "g": "OD", "h": "AI", "i": "I",  "j": "ID", "k": "AH", "l": "A",
    "m": "III","n": "II", "o": "O",  "p": "DO", "q": "OD", "r": "IU",
    "s": "CU", "t": "IH", "u": "UU", "v": "UI", "w": "UUI","x": "HH",
    "y": "UD", "z": "HU",
}

# Stroke-pair -> single cipher glyph (Vogt-style 2-stroke chunking onto 22-glyph alphabet)
# Maps 2-stroke pairs deterministically onto Voynich-like lowercase glyphs; leftover single strokes
# map to base glyphs.
STROKE_PAIR_GLYPHS = {
    "II": "i", "IO": "o", "IC": "e", "IA": "k", "ID": "y", "IH": "t", "IU": "r",
    "OI": "a", "OO": "o", "OC": "e", "OA": "k", "OD": "d", "OH": "l", "OU": "s",
    "CI": "e", "CO": "a", "CC": "c", "CA": "d", "CD": "y", "CH": "e", "CU": "s",
    "AI": "k", "AO": "p", "AC": "t", "AA": "k", "AD": "f", "AH": "t", "AU": "l",
    "DI": "y", "DO": "q", "DC": "d", "DA": "p", "DD": "y", "DH": "m", "DU": "n",
    "HI": "t", "HO": "o", "HC": "c", "HA": "k", "HD": "y", "HH": "h", "HU": "r",
    "UI": "i", "UO": "o", "UC": "e", "UA": "l", "UD": "y", "UH": "r", "UU": "n",
}
SINGLE_STROKE_GLYPH = {"I": "i", "O": "o", "C": "e", "A": "k", "D": "y", "H": "t", "U": "r"}


def vogt_stroke_encode_word(word: str, vowel_elide: bool = False) -> str:
    w = word.lower()
    if vowel_elide and len(w) >= 3:
        # Keep initial char + all consonants (medieval abbreviation / abjad compression)
        w = w[0] + re.sub(r"[aeiou]", "", w[1:])
    strokes = "".join(LATIN_TO_STROKES.get(ch, "") for ch in w)
    if not strokes:
        return "o"
    out = []
    i = 0
    while i < len(strokes):
        if i + 1 < len(strokes):
            out.append(STROKE_PAIR_GLYPHS.get(strokes[i:i + 2], "e"))
            i += 2
        else:
            out.append(SINGLE_STROKE_GLYPH.get(strokes[i], "i"))
            i += 1
    return "".join(out)


# =============================================================================
# PART 2: MS 408 Davis-2020-Style Physical Pen-Stroke Decomposition
# =============================================================================
# Primitives:
#   i = minim (short vertical stroke)
#   c = c-curve (left-facing crescent, base of e/c/d/a)
#   o = closed oval/loop
#   g = tall gallows stem (k/t/p/f vertical)
#   b = bench arch / plume (ch/sh/pedestal)
#   d = descender / tail (y/q/n/m final hook)
#   h = top bar / loop flourish (t/f/sh/l/r)
MS408_EVA_TO_STROKES = {
    "e": "c",
    "i": "i",
    "a": "ci",
    "o": "o",
    "d": "co",
    "y": "od",
    "c": "c",
    "h": "bh",
    "k": "gg",
    "t": "ggh",
    "p": "gdh",
    "f": "gdh",
    "l": "ih",
    "r": "ib",
    "s": "cb",
    "n": "id",
    "m": "iid",
    "q": "od",
    "v": "ib",
    "x": "gh",
    "g": "od",
    "z": "ch",
}

# For positive control: inverse stroke decomposition of Vogt cipher glyphs (each glyph -> 2 strokes)
GLYPH_TO_STROKES_REV = {}
for pair, gl in STROKE_PAIR_GLYPHS.items():
    if gl not in GLYPH_TO_STROKES_REV:
        GLYPH_TO_STROKES_REV[gl] = pair.lower()
for st, gl in SINGLE_STROKE_GLYPH.items():
    if gl not in GLYPH_TO_STROKES_REV:
        GLYPH_TO_STROKES_REV[gl] = st.lower()


def bpe_rechunk_words(stroke_words: list[str], target_vocab: int = 24) -> tuple[list[str], list[str]]:
    """
    Unsupervised BPE re-chunking on stroke sequences (crossing original glyph boundaries within words!).
    Returns (rechunked_words_using_single_char_symbols, vocab_list).
    """
    # Represent each word as a tuple of current tokens
    word_counts = Counter(stroke_words)
    split_map = {w: list(w) for w in word_counts}
    vocab = sorted({ch for w in word_counts for ch in w})

    while len(vocab) < target_vocab:
        pair_counts = Counter()
        for w, cnt in word_counts.items():
            toks = split_map[w]
            for j in range(len(toks) - 1):
                pair_counts[(toks[j], toks[j + 1])] += cnt
        if not pair_counts:
            break
        best_pair, best_cnt = pair_counts.most_common(1)[0]
        if best_cnt < 10:
            break
        merged = best_pair[0] + best_pair[1]
        vocab.append(merged)
        a, b = best_pair
        for w in split_map:
            toks = split_map[w]
            new_toks = []
            j = 0
            while j < len(toks):
                if j + 1 < len(toks) and toks[j] == a and toks[j + 1] == b:
                    new_toks.append(merged)
                    j += 2
                else:
                    new_toks.append(toks[j])
                    j += 1
            split_map[w] = new_toks

    # Map each BPE unit to a single ASCII symbol for uniform DFA / QAP / h2 analysis
    sym_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    used_units = sorted({u for toks in split_map.values() for u in toks})
    u2c = {u: sym_chars[idx % len(sym_chars)] for idx, u in enumerate(used_units)}
    rechunked = ["".join(u2c[u] for u in split_map[w]) for w in stroke_words]
    return rechunked, used_units


def char_transition_matrix(words: list[str], top_k: int = 18) -> tuple[list[str], np.ndarray]:
    """Builds normalized KxK character-transition matrix (with word boundary '#')."""
    ch_cnt = Counter(ch for w in words for ch in w)
    alpha = [c for c, _ in ch_cnt.most_common(top_k - 1)]
    syms = ["#"] + alpha
    idx = {c: i for i, c in enumerate(syms)}
    K = len(syms)
    M = np.zeros((K, K), dtype=float)
    for w in words:
        seq = ["#"] + [c for c in w if c in idx] + ["#"]
        for i in range(len(seq) - 1):
            M[idx[seq[i]], idx[seq[i + 1]]] += 1.0
    # Log-PMI normalized matrix (scale-invariant across corpora)
    tot = M.sum() + 1e-12
    p_xy = (M + 0.5) / (tot + 0.5 * K * K)
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    pmi = np.log2(p_xy / (p_x @ p_y + 1e-12))
    return syms, pmi


def odd_even_blind_qap(
    src_words: list[str],
    tgt_words: list[str],
    top_k: int = 18,
    n_restarts: int = 10,
    n_steps: int = 2500,
    seed: int = 1134,
) -> dict:
    """
    Strict Odd->Even Blind Character-Transition QAP:
      - Fits permutation pi (fixing boundary '#') on Odd-indexed words of src & tgt via Simulated Annealing.
      - Evaluates out-of-sample Pearson r on Even-indexed words (ZERO data leakage!).
      - Computes permutation z-score against 500 random permutations on Even-indexed matrices.
    """
    rng = np.random.default_rng(seed)
    src_odd, src_even = src_words[0::2], src_words[1::2]
    tgt_odd, tgt_even = tgt_words[0::2], tgt_words[1::2]

    s_syms, A_odd = char_transition_matrix(src_odd, top_k=top_k)
    t_syms, B_odd = char_transition_matrix(tgt_odd, top_k=top_k)
    K = min(len(s_syms), len(t_syms))
    s_syms, t_syms = s_syms[:K], t_syms[:K]
    A_odd, B_odd = A_odd[:K, :K], B_odd[:K, :K]

    # Build Even matrices using the EXACT same symbol orders from Odd
    def build_fixed(words, syms):
        idx = {c: i for i, c in enumerate(syms)}
        M = np.zeros((K, K), dtype=float)
        for w in words:
            seq = ["#"] + [c for c in w if c in idx] + ["#"]
            for i in range(len(seq) - 1):
                M[idx[seq[i]], idx[seq[i + 1]]] += 1.0
        tot = M.sum() + 1e-12
        p_xy = (M + 0.5) / (tot + 0.5 * K * K)
        return np.log2(p_xy / (p_xy.sum(axis=1, keepdims=True) @ p_xy.sum(axis=0, keepdims=True) + 1e-12))

    A_even = build_fixed(src_even, s_syms)
    B_even = build_fixed(tgt_even, t_syms)

    def corr(M1, M2, perm):
        P = M2[np.ix_(perm, perm)]
        x, y = M1.ravel(), P.ravel()
        return float(np.corrcoef(x, y)[0, 1])

    best_perm = np.arange(K)
    best_odd = -1e9
    for _ in range(n_restarts):
        perm = np.arange(K)
        perm[1:] = rng.permutation(perm[1:])
        cur = corr(A_odd, B_odd, perm)
        for step in range(n_steps):
            temp = 0.08 * ((0.002 / 0.08) ** (step / max(1, n_steps - 1)))
            i, j = rng.integers(1, K, size=2)
            if i == j:
                continue
            perm[i], perm[j] = perm[j], perm[i]
            nxt = corr(A_odd, B_odd, perm)
            if nxt >= cur or rng.random() < np.exp((nxt - cur) / max(temp, 1e-6)):
                cur = nxt
            else:
                perm[i], perm[j] = perm[j], perm[i]
        if cur > best_odd:
            best_odd = cur
            best_perm = perm.copy()

    even_r = corr(A_even, B_even, best_perm)
    null_rs = []
    for _ in range(400):
        rp = np.arange(K)
        rp[1:] = rng.permutation(rp[1:])
        null_rs.append(corr(A_even, B_even, rp))
    null_arr = np.array(null_rs)
    z = float((even_r - null_arr.mean()) / (null_arr.std() + 1e-12))
    p = float((np.sum(null_arr >= even_r - 1e-12) + 1) / (len(null_arr) + 1))
    return {
        "K": K,
        "odd_train_r": round(best_odd, 4),
        "even_blind_r": round(even_r, 4),
        "null_mean_r": round(float(null_arr.mean()), 4),
        "even_z": round(z, 2),
        "even_p": round(p, 4),
    }


def load_corpora_for_exp1134() -> dict[str, list[str]]:
    corpora: dict[str, list[str]] = {}
    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    ital = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    corpora["Latin_Celsus"] = celsus[:12000]
    corpora["OldItalian"] = ital[:12000]

    # Load real German from local_data/corpora_full/german.conllu if present; graceful fallback if absent
    de_path = ROOT / "local_data/corpora_full/german.conllu"
    de_words = []
    if de_path.is_file():
        for ln in de_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln and not ln.startswith("#"):
                cols = ln.split("\t")
                if len(cols) >= 2 and cols[1].isalpha():
                    w = re.sub(r"[^a-z]", "", cols[1].lower())
                    if w:
                        de_words.append(w)
                if len(de_words) >= 12000:
                    break
    if len(de_words) < 5000:
        corpora["German_or_Fallback"] = celsus[:12000]
    else:
        corpora["German_UD"] = de_words[:12000]
    return corpora


def evaluate_stream_metrics(label: str, words: list[str], ms_paleo_hist: Counter) -> dict:
    w_win = words[:10291]
    fp8 = _basic_fp8_metrics(w_win)
    tt = _twotier_metrics(w_win)
    cnt = Counter(w_win)
    sampled, exact_ok = match_length_histogram(cnt, ms_paleo_hist)
    topo = analyze_minimal_dfa_topology(sampled)
    decomp = decompile_minimal_dfa(sampled, label)
    top3_bn = round(sum(b["pct_of_core_words"] for b in decomp["top5_bottlenecks"][:3]), 2)
    lens = np.array([len(w) for w in w_win], dtype=float)
    return {
        "label": label,
        "n_tokens": len(w_win),
        "mean_len": round(float(lens.mean()), 2),
        "std_len": round(float(lens.std()), 2),
        "h2": fp8["h2_char_bits"],
        "heaps_beta": fp8["heaps_beta"],
        "hapax_pct": fp8["hapax_type_pct"],
        "fp8_pass": bool(fp8["passes_fp8_double_paradox"]),
        "core_h2": tt["core_h2"],
        "hapax_h2": tt["hapax_h2"],
        "twotier_pass": bool(tt["passes_twotier"]),
        "min_dfa_q": topo["min_dfa_states"],
        "dfa_ratio_vs_ms408": round(topo["min_dfa_states"] / 104.0, 2),
        "exact_hist": bool(exact_ok),
        "forbidden_bigram_pct": decomp["forbidden_glyph_bigram_pct"],
        "top3_bottleneck_pct": top3_bn,
    }


def run_exp1134() -> dict:
    lines, _, _ = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    q20_ws = [t.word for ln in lines if ln.locus_class == "P" and ln.section == "S" and ln.quire == "T" for t in ln.tokens if re.match(r"^[a-z]+$", t.word)]
    ha_ws = [t.word for ln in lines if ln.locus_class == "P" and ln.section == "H" and ln.language == "A" for t in ln.tokens if re.match(r"^[a-z]+$", t.word)]

    q20_paleo = [to_paleo_1glyph(w) for w in q20_ws[:10291]]
    ms_paleo_core = sorted([w for w, c in Counter(q20_paleo).items() if c >= 5])
    ms_paleo_hist = Counter(len(w) for w in ms_paleo_core)

    corpora = load_corpora_for_exp1134()
    de_key = "German_UD" if "German_UD" in corpora else "German_or_Fallback"

    # --- PART 1: Forward Test (Vogt Stroke-Expansion Cipher) ---
    part1_rows = []
    part1_rows.append(evaluate_stream_metrics("MS408_Q20_Paleo1G", q20_paleo, ms_paleo_hist))
    part1_rows.append(evaluate_stream_metrics("MS408_Q20_RawEVA", q20_ws[:10291], ms_paleo_hist))

    vogt_streams: dict[str, list[str]] = {}
    for cname in ("Latin_Celsus", "OldItalian", de_key):
        raw_ws = corpora[cname]
        v_raw = [vogt_stroke_encode_word(w, vowel_elide=False) for w in raw_ws]
        v_abj = [vogt_stroke_encode_word(w, vowel_elide=True) for w in raw_ws]
        vogt_streams[f"VogtRaw_{cname}"] = v_raw
        vogt_streams[f"VogtAbjad_{cname}"] = v_abj
        part1_rows.append(evaluate_stream_metrics(f"VogtRaw_{cname}", v_raw, ms_paleo_hist))
        part1_rows.append(evaluate_stream_metrics(f"VogtAbjad_{cname}", v_abj, ms_paleo_hist))

    # --- PART 2: Reverse Test (Stroke Deconstruction -> Cross-Glyph BPE Re-Chunking & Blind QAP) ---
    # 2A. Positive control: VogtRaw_Latin & VogtAbjad_Latin -> stroke deconstruct -> BPE V=24 -> QAP vs Latin
    pos_lat_raw_strokes = ["".join(GLYPH_TO_STROKES_REV.get(ch, "i") for ch in w) for w in vogt_streams["VogtRaw_Latin_Celsus"][:10291]]
    pos_lat_raw_bpe24, _ = bpe_rechunk_words(pos_lat_raw_strokes, target_vocab=24)

    pos_lat_abj_strokes = ["".join(GLYPH_TO_STROKES_REV.get(ch, "i") for ch in w) for w in vogt_streams["VogtAbjad_Latin_Celsus"][:10291]]
    pos_lat_abj_bpe24, _ = bpe_rechunk_words(pos_lat_abj_strokes, target_vocab=24)

    # 2B. MS 408 Q20 & Herbal A -> Davis-2020 physical stroke decomposition -> BPE V=22 & V=26
    q20_strokes = ["".join(MS408_EVA_TO_STROKES.get(ch, "c") for ch in w) for w in q20_ws[:10291]]
    ha_strokes = ["".join(MS408_EVA_TO_STROKES.get(ch, "c") for ch in w) for w in ha_ws[:10291]]

    q20_bpe22, q20_v22 = bpe_rechunk_words(q20_strokes, target_vocab=22)
    q20_bpe26, q20_v26 = bpe_rechunk_words(q20_strokes, target_vocab=26)
    ha_bpe22, _ = bpe_rechunk_words(ha_strokes, target_vocab=22)

    part2_dfa_rows = [
        evaluate_stream_metrics("MS408_Q20_DeEVA_BPE22", q20_bpe22, ms_paleo_hist),
        evaluate_stream_metrics("MS408_Q20_DeEVA_BPE26", q20_bpe26, ms_paleo_hist),
        evaluate_stream_metrics("MS408_HerbalA_DeEVA_BPE22", ha_bpe22, ms_paleo_hist),
        evaluate_stream_metrics("PosCtrl_VogtRawLatin_BPE24", pos_lat_raw_bpe24, ms_paleo_hist),
        evaluate_stream_metrics("PosCtrl_VogtAbjadLatin_BPE24", pos_lat_abj_bpe24, ms_paleo_hist),
    ]

    # Blind Odd->Even Transition-Matrix QAP comparisons
    qap_rows = []
    qap_pairs = [
        ("PosCtrl_TrueLatin_vs_Latin", corpora["Latin_Celsus"][:10291], corpora["Latin_Celsus"][:10291]),
        ("PosCtrl_VogtRawLatin_BPE24_vs_Latin", pos_lat_raw_bpe24, corpora["Latin_Celsus"][:10291]),
        ("PosCtrl_VogtAbjadLatin_BPE24_vs_Latin", pos_lat_abj_bpe24, corpora["Latin_Celsus"][:10291]),
        ("MS408_Q20_RawEVA_vs_Latin", q20_ws[:10291], corpora["Latin_Celsus"][:10291]),
        ("MS408_Q20_DeEVA_BPE22_vs_Latin", q20_bpe22, corpora["Latin_Celsus"][:10291]),
        ("MS408_Q20_DeEVA_BPE26_vs_Latin", q20_bpe26, corpora["Latin_Celsus"][:10291]),
        ("MS408_Q20_DeEVA_BPE22_vs_OldItalian", q20_bpe22, corpora["OldItalian"][:10291]),
        (f"MS408_Q20_DeEVA_BPE22_vs_{de_key}", q20_bpe22, corpora[de_key][:10291]),
        ("MS408_HerbalA_DeEVA_BPE22_vs_Latin", ha_bpe22, corpora["Latin_Celsus"][:10291]),
    ]
    for idx, (qlabel, s_w, t_w) in enumerate(qap_pairs):
        qr = odd_even_blind_qap(s_w, t_w, top_k=18, n_restarts=10, n_steps=2200, seed=113400 + idx)
        qr["pair"] = qlabel
        qap_rows.append(qr)

    # Summary counts
    fwd_rows = part1_rows[2:]
    summary = {
        "n_forward_vogt_models": len(fwd_rows),
        "forward_fp8_passers": sum(1 for r in fwd_rows if r["fp8_pass"]),
        "forward_twotier_passers": sum(1 for r in fwd_rows if r["twotier_pass"]),
        "forward_dfa_compact_le_150": sum(1 for r in fwd_rows if r["min_dfa_q"] <= 150),
        "forward_h2_range": [min(r["h2"] for r in fwd_rows), max(r["h2"] for r in fwd_rows)],
        "forward_dfa_q_range": [min(r["min_dfa_q"] for r in fwd_rows), max(r["min_dfa_q"] for r in fwd_rows)],
        "q20_de_eva_bpe22_q": part2_dfa_rows[0]["min_dfa_q"],
        "q20_de_eva_bpe26_q": part2_dfa_rows[1]["min_dfa_q"],
        "posctrl_vogtraw_qap_r": qap_rows[1]["even_blind_r"],
        "ms408_raweva_latin_qap_r": qap_rows[3]["even_blind_r"],
        "ms408_deeva22_latin_qap_r": qap_rows[4]["even_blind_r"],
        "ms408_deeva26_latin_qap_r": qap_rows[5]["even_blind_r"],
    }

    result = {
        "experiment": "Exp1134",
        "version": "v15.244.0",
        "title": "Paleographic Stroke-Primitive Decomposition & Vogt-Style Stroke-Expansion Cipher Bidirectional Attack (Forward DFA/FP8 + Reverse De-EVA BPE Re-Chunking QAP)",
        "part1_forward_vogt_stroke_cipher": part1_rows,
        "part2_de_eva_rechunk_dfa": part2_dfa_rows,
        "part2_blind_qap_alignment": qap_rows,
        "q20_bpe22_units": q20_v22,
        "summary": summary,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_exp1134()
    print("=== Exp1134 Part 1: Forward Vogt Stroke-Expansion Cipher vs MS 408 ===")
    for r in res["part1_forward_vogt_stroke_cipher"]:
        print(
            f"{r['label']:<28} |Q|={r['min_dfa_q']:>3} ({r['dfa_ratio_vs_ms408']:.2f}x) Forb={r['forbidden_bigram_pct']:>5.1f}% Top3={r['top3_bottleneck_pct']:>5.1f}% | "
            f"len={r['mean_len']:.2f}±{r['std_len']:.2f} h2={r['h2']:.2f} b={r['heaps_beta']:.3f} Hpx={r['hapax_pct']:.1f}% | FP8={str(r['fp8_pass']):<5} TT={str(r['twotier_pass']):<5}"
        )
    print("\n=== Exp1134 Part 2A: De-EVA Stroke BPE Re-Chunking DFA/FP8 ===")
    for r in res["part2_de_eva_rechunk_dfa"]:
        print(
            f"{r['label']:<30} |Q|={r['min_dfa_q']:>3} ({r['dfa_ratio_vs_ms408']:.2f}x) Forb={r['forbidden_bigram_pct']:>5.1f}% | "
            f"len={r['mean_len']:.2f} h2={r['h2']:.2f} b={r['heaps_beta']:.3f} Hpx={r['hapax_pct']:.1f}% | FP8={str(r['fp8_pass']):<5} TT={str(r['twotier_pass']):<5}"
        )
    print("\n=== Exp1134 Part 2B: Odd->Even Blind Transition QAP ===")
    for q in res["part2_blind_qap_alignment"]:
        print(
            f"{q['pair']:<42} odd_r={q['odd_train_r']:+.4f} even_r={q['even_blind_r']:+.4f} (null={q['null_mean_r']:+.4f}, z={q['even_z']:+.2f}, p={q['even_p']:.4f})"
        )
