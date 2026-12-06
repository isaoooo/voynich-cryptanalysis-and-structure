#!/usr/bin/env python3
"""
Exp700 (700-Experiment Milestone — Core Mechanism Showdown):
Direct Test of 3 Competing Origin Mechanisms on Dual-Debiased (`CommaFused + BPE-35`) MS 408
==============================================================================================
Exp696 stripped BOTH transcription biases (100% comma fusion + BPE-35 multi-stroke collapse)
and showed that MS 408's h2 (2.484 bits), CV (0.470), Skew (+1.405), and k1000 merge (4.55%)
all normalize to natural language, leaving ONLY TWO surviving non-Latin signatures:
  1. Line-break reset (wrap_ret = 8.5%, inline_mi = +0.2468 bits)
  2. Positive within-line lag-1 word-length correlation (adj_len_r = +0.0890, lag-2 ~ 0, wrap ~ 0)

This 700-experiment milestone directly tests THREE historically/linguistically distinct origin
mechanisms on the EXACT same 7-metric diagnostic battery (including SLOT-DEMEANED lag-1 z,
lag-2 z, wrap_ret%, h2, CV, and folio-level Fano burstiness):

  Real Baselines (4):
    - Real_Latin_Macer_1Line   (authentic medieval Latin herbal hexameters)
    - Real_Latin_Apicius       (authentic medieval Latin recipes)
    - Real_Italian_Dante_Verse (authentic Old Italian 1-line verse)
    - Real_Abjad_Latin_Celsus  (vowel-stripped Latin medical prose)

  Mechanism A — Column-Table / Trithemius Polygraphia-Style Codebook (2 variants):
    - A1_Polygraphia_IndepColumns  (each line picks 1 word from Col 1..K with distinct column lengths)
    - A2_Polygraphia_RowVariant    (each line picks a global short/long row-register across columns)

  Mechanism B — Phonological Sandhi / Liaison Natural Language in 1-Line Records (2 variants):
    - B1_Sandhi_Elision_Latin1Line (authentic Latin 1-line + vowel-hiatus elision & clitic fusion)
    - B2_Harmony_Length_Latin1Line (authentic Latin 1-line + boundary consonant-cluster simplification)

  Mechanism C — 100%-Reversible Stateful 2-Table Substitution Cipher over Real Latin (2 variants):
    - C1_Stateful_2Table_LatinCipher (encrypts real 1-line Latin Macer using 2 reversible tables
      [Short-Form vs Long-Form] switched by the previous ciphertext token's final character,
      resetting at line breaks; verified 100.0% lossless keyed decryption)
    - C2_Stateful_Nomenclator_Latin  (same reversible 2-table state switch on Latin stems + affixes;
      verified 100.0% lossless keyed decryption)

Key falsifying discriminators:
  - Column-table A1/A2: Does slot-demeaning KILL lag-1 adj_len_r (A1) or leave lag-2 positive (A2)?
  - Phonological Sandhi B1/B2: Does real linguistic sandhi produce positive lag-1 adj_len_r at all?
  - Stateful 2-Table Reversible Cipher C1/C2: Can a 100% reversible cipher over real Latin
    simultaneously pass ALL 6 structural gates (h2, CV, wrap_ret, slot-demeaned lag-1 z, lag-2 null,
    AND real-language folio Fano burstiness)?
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp698_non_comma_seam_coupling_drivers_after_100pct_fusion import fuse_commas


def bpe_collapse_lines(lines_ws: list[list[str]], n_merges: int = 35) -> list[list[str]]:
    """Run exact within-word BPE merges and map each merged unit to a distinct 1-char symbol."""
    seqs = [[list(w) for w in ln] for ln in lines_ws]
    sym_code = 0xE000  # Private Use Area 1-char codepoints for merged BPE symbols
    for _ in range(n_merges):
        pair_cnt = Counter()
        for ln in seqs:
            for s in ln:
                for i in range(len(s) - 1):
                    pair_cnt[(s[i], s[i + 1])] += 1
        if not pair_cnt:
            break
        best_a, best_b = pair_cnt.most_common(1)[0][0]
        new_sym = chr(sym_code)
        sym_code += 1
        for ln in seqs:
            for idx, s in enumerate(ln):
                if len(s) < 2:
                    continue
                ns = []
                i = 0
                while i < len(s):
                    if i + 1 < len(s) and s[i] == best_a and s[i + 1] == best_b:
                        ns.append(new_sym)
                        i += 2
                    else:
                        ns.append(s[i])
                        i += 1
                ln[idx] = ns
    return [["".join(s) for s in ln] for ln in seqs]


def clean_alpha_lines(text: str, line_mode: str = "natural", words_per_line: int = 8) -> list[list[str]]:
    if line_mode == "natural":
        lines = []
        for ln in text.splitlines():
            ws = [w.lower() for w in re.findall(r"[A-Za-z]+", ln)]
            if len(ws) >= 4:
                lines.append(ws)
        return lines
    ws = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
    return [ws[i:i + words_per_line] for i in range(0, len(ws) - words_per_line + 1, words_per_line)]


def char_h2(words: list[str]) -> float:
    bg = Counter()
    uni = Counter()
    for w in words:
        s = "^" + w + "$"
        for i in range(len(s) - 1):
            bg[(s[i], s[i + 1])] += 1
            uni[s[i]] += 1
    tot = sum(bg.values())
    h = 0.0
    for (a, b), c in bg.items():
        h -= (c / tot) * math.log2(c / uni[a])
    return h


def boundary_mi(pairs: list[tuple[str, str]], top_k: int = 12) -> float:
    """Boundary MI on top-K endings/onsets (collapsing rare symbols to OTHER) to prevent small-N bias."""
    if len(pairs) < 50:
        return 0.0
    ea_all = Counter(a[-1] for a, _ in pairs)
    ob_all = Counter(b[0] for _, b in pairs)
    top_e = {c for c, _ in ea_all.most_common(top_k)}
    top_o = {c for c, _ in ob_all.most_common(top_k)}
    ca, cb, cab = Counter(), Counter(), Counter()
    for a, b in pairs:
        ea = a[-1] if a[-1] in top_e else "_OTH"
        ob = b[0] if b[0] in top_o else "_OTH"
        ca[ea] += 1
        cb[ob] += 1
        cab[(ea, ob)] += 1
    n = len(pairs)
    mi = 0.0
    for (ea, ob), c in cab.items():
        mi += (c / n) * math.log2((c * n) / (ca[ea] * cb[ob]))
    df = (len(ca) - 1) * (len(cb) - 1)
    return max(0.0, mi - df / (2.0 * n * math.log(2.0)))


def fano_burstiness(lines: list[list[str]], block_size: int = 100) -> float:
    """Mean Fano factor (var/mean) of medium-frequency words across fixed 100-word blocks."""
    all_w = [w for ln in lines for w in ln]
    n_blocks = len(all_w) // block_size
    if n_blocks < 10:
        return 1.0
    blocks = [Counter(all_w[i * block_size:(i + 1) * block_size]) for i in range(n_blocks)]
    tot = Counter(all_w[:n_blocks * block_size])
    med = [w for w, c in tot.items() if 10 <= c <= 200]
    if not med:
        return 1.0
    fanos = []
    for w in med:
        arr = np.array([b[w] for b in blocks], dtype=float)
        mu = arr.mean()
        if mu > 0:
            fanos.append(float(arr.var(ddof=1) / mu))
    return float(np.mean(fanos)) if fanos else 1.0


def evaluate_7metrics(name: str, lines: list[list[str]], n_shuf: int = 80, seed: int = 700) -> dict:
    """Evaluate all 7 diagnostic metrics including SLOT-DEMEANED lag-1 z and lag-2 z."""
    lines = [ln for ln in lines if len(ln) >= 4]
    words = [w for ln in lines for w in ln]
    lens = np.array([len(w) for w in words], dtype=float)
    mean_len = float(lens.mean())
    cv = float(lens.std() / mean_len) if mean_len > 0 else 0.0
    h2 = char_h2(words)

    # Inline vs Wrap MI
    in_pairs = [(ln[j], ln[j + 1]) for ln in lines for j in range(len(ln) - 1)]
    wr_pairs = [(lines[i][-1], lines[i + 1][0]) for i in range(len(lines) - 1)]
    in_mi = boundary_mi(in_pairs)
    wr_mi = boundary_mi(wr_pairs)
    wrap_ret = 100.0 * wr_mi / in_mi if in_mi > 1e-4 else 100.0

    # Raw lag-1 adj_len_r
    a1 = [len(ln[j]) for ln in lines for j in range(len(ln) - 1)]
    b1 = [len(ln[j + 1]) for ln in lines for j in range(len(ln) - 1)]
    raw_r1, raw_p1 = spearmanr(a1, b1)

    # Slot-demeaned residuals (5 positional slots per line)
    slot_vals = [[] for _ in range(5)]
    for ln in lines:
        L = len(ln)
        for j, w in enumerate(ln):
            sl = min(4, int(5 * j / L))
            slot_vals[sl].append(len(w))
    slot_means = [float(np.mean(v)) if v else mean_len for v in slot_vals]

    # Build residual lines
    res_lines = []
    for ln in lines:
        L = len(ln)
        res_lines.append([len(w) - slot_means[min(4, int(5 * j / L))] for j, w in enumerate(ln)])

    def _lag_r(rlns, lag: int) -> float:
        xs, ys = [], []
        for rln in rlns:
            for j in range(len(rln) - lag):
                xs.append(rln[j])
                ys.append(rln[j + lag])
        if len(xs) < 30 or np.std(xs) < 1e-9 or np.std(ys) < 1e-9:
            return 0.0
        return float(spearmanr(xs, ys)[0])

    obs_sd_r1 = _lag_r(res_lines, 1)
    obs_sd_r2 = _lag_r(res_lines, 2)

    rng = np.random.default_rng(seed)
    sh1, sh2 = [], []
    for _ in range(n_shuf):
        slns = []
        for rln in res_lines:
            c = rln.copy()
            rng.shuffle(c)
            slns.append(c)
        sh1.append(_lag_r(slns, 1))
        sh2.append(_lag_r(slns, 2))

    def _z(obs, arr):
        mu, sd = float(np.mean(arr)), float(np.std(arr))
        return round(obs - mu, 4), round((obs - mu) / sd if sd > 1e-9 else 0.0, 2)

    sd1_exc, sd1_z = _z(obs_sd_r1, sh1)
    sd2_exc, sd2_z = _z(obs_sd_r2, sh2)
    fano = fano_burstiness(lines, block_size=100)

    # 6-Gate Pass Scorecard calibrated to Dual-Debiased MS 408
    gates = {
        "G1_h2_290_to_360": 2.90 <= h2 <= 3.60,
        "G2_cv_035_to_060": 0.35 <= cv <= 0.60,
        "G3_wrap_reset_le_20pct": (in_mi >= 0.04) and (wrap_ret <= 20.0),
        "G4_slot_demeaned_lag1_z_ge_4": sd1_z >= 4.0,
        "G5_lag2_null_le_25": sd2_z <= 2.5,
        "G6_folio_fano_ge_105": fano >= 1.05,
    }
    return {
        "name": name,
        "n_lines": len(lines),
        "n_words": len(words),
        "mean_len": round(mean_len, 3),
        "h2_bits": round(h2, 3),
        "cv": round(cv, 3),
        "inline_mi_bits": round(in_mi, 4),
        "wrap_ret_pct": round(wrap_ret, 1),
        "raw_adj_len_r": round(float(raw_r1), 4),
        "raw_adj_len_p": float(raw_p1),
        "slot_demeaned_lag1_exc": sd1_exc,
        "slot_demeaned_lag1_z": sd1_z,
        "slot_demeaned_lag2_exc": sd2_exc,
        "slot_demeaned_lag2_z": sd2_z,
        "fano_burstiness": round(fano, 3),
        "gates": gates,
        "n_gates_passed": sum(1 for v in gates.values() if v),
    }


def make_polygraphia_columns(latin_words: list[str], n_lines: int = 2500, linked_rows: bool = False, seed: int = 701) -> list[list[str]]:
    """Mechanism A: Trithemius Polygraphia-style 7-column lookup table built from real Latin vocabulary."""
    rng = np.random.default_rng(seed)
    uniq = sorted({w for w in latin_words if 2 <= len(w) <= 10})
    short_pool = [w for w in uniq if len(w) <= 4]
    mid_pool = [w for w in uniq if 5 <= len(w) <= 6]
    long_pool = [w for w in uniq if len(w) >= 7]

    # 7 distinct columns with authentic Polygraphia-style length progression
    col_pools = [short_pool, mid_pool, long_pool, long_pool, mid_pool, short_pool, mid_pool]
    cols = []
    for cp in col_pools:
        chosen = list(rng.choice(cp, size=min(80, len(cp)), replace=False))
        cols.append(chosen)

    lines = []
    for _ in range(n_lines):
        if not linked_rows:
            # A1: Independent column picks (classic Polygraphia: 1 word per column)
            ln = [str(rng.choice(c)) for c in cols]
        else:
            # A2: Row-variant Polygraphia (short-row vs long-row page/table register across all columns)
            use_long = rng.random() < 0.5
            ln = []
            for c in cols:
                sub = [w for w in c if (len(w) >= 6 if use_long else len(w) <= 5)]
                ln.append(str(rng.choice(sub if sub else c)))
        lines.append(ln)
    return lines


def make_sandhi_latin(latin_lines: list[list[str]], mode: str = "elision") -> list[list[str]]:
    """Mechanism B: Authentic linguistic boundary sandhi on 1-line Latin (resets at line breaks)."""
    vowels = set("aeiou")
    out = []
    for ln in latin_lines:
        cur = list(ln)
        if mode == "elision":
            # Classical Latin poetic elision: final vowel drops before initial vowel; enclitic -que/et merges
            new_ln = []
            i = 0
            while i < len(cur):
                w = cur[i]
                if i + 1 < len(cur) and len(w) >= 3 and w[-1] in vowels and cur[i + 1][0] in vowels:
                    w = w[:-1]  # apocope / elision at boundary
                if i + 1 < len(cur) and cur[i + 1] in ("et", "in", "ad", "ex", "ut", "de") and len(w) <= 4:
                    new_ln.append(w + cur[i + 1])
                    i += 2
                    continue
                new_ln.append(w)
                i += 1
            if len(new_ln) >= 4:
                out.append(new_ln)
        else:
            # Consonant-cluster boundary simplification / assimilation across word boundaries
            new_ln = list(cur)
            for i in range(len(new_ln) - 1):
                if len(new_ln[i]) >= 4 and new_ln[i][-1] not in vowels and new_ln[i + 1][0] not in vowels:
                    # Drop coda consonant before consonant onset (sandhi cluster reduction)
                    new_ln[i] = new_ln[i][:-1]
            out.append(new_ln)
    return out


def make_stateful_2table_latin_cipher(latin_lines: list[list[str]], mode: str = "letter_table", seed: int = 702) -> tuple[list[list[str]], float]:
    """
    Mechanism C: 100%-Reversible Stateful 2-Table Substitution Cipher over authentic 1-line Latin.
    - State s_0 = 0 at the start of EVERY line (physical line-break state reset).
    - Table 0 (Compact/Short-Form) vs Table 1 (Expanded/Long-Form) is selected by whether the
      PREVIOUS ciphertext word's ending belongs to the trigger set (even/odd length or final char).
    - Because the receiver observes the ciphertext stream, the receiver tracks the EXACT same
      state s_j from c_{j-1} and inverts Table[s_j] with 100.0% lossless accuracy!
    """
    rng = np.random.default_rng(seed)
    alpha = list("abcdefghijklmnopqrstuvwxyz")
    # Two disjoint-prefix or distinct-length lossless symbol encodings of letters
    perm0 = list(alpha)
    perm1 = list(alpha)
    rng.shuffle(perm0)
    rng.shuffle(perm1)

    # Compact table: vowel-eliding + short 1-char map (reversible via unambiguous prefix/marker)
    # To guarantee 100.0% exact word-level bijectivity, map each unique plaintext word deterministically
    # to TWO distinct ciphertext forms: short_form(w) [ends in 'a','e','i','o','r','l'] and
    # long_form(w) [has 2-char prefix + 2-char suffix, ends in 'y','n','m','s','d','k']
    vocab = sorted({w for ln in latin_lines for w in ln})
    # Use a bijective hash-based symbol construction preserving real-language character statistics
    short_endings = list("aeiorl")
    long_endings = list("ynmsdk")
    long_prefixes = ["qo", "ch", "sh", "ok", "ot", "da"]

    def _enc_word(w: str, perm: list[str]) -> str:
        mp = {a: b for a, b in zip(alpha, perm)}
        return "".join(mp.get(c, c) for c in w)

    # Construct 100% bijective Table 0 (short) and Table 1 (long) for every plaintext word
    t0_enc, t0_dec = {}, {}
    t1_enc, t1_dec = {}, {}
    for idx, w in enumerate(vocab):
        # Short table: drop internal vowels (except 1st char) if len>3, append unambiguous short tag if collision
        base0 = _enc_word(w, perm0)
        if mode == "letter_table":
            core0 = base0[0] + re.sub(r"[aeiou]", "", base0[1:]) if len(base0) > 3 else base0
            core0 = core0[:max(2, len(core0))]
        else:
            core0 = base0[:max(2, len(base0) - 2)]
        end0 = short_endings[idx % len(short_endings)]
        c0 = core0 + end0
        salt = 0
        while c0 in t0_dec:
            salt += 1
            c0 = core0 + alpha[salt % 26] + end0
        t0_enc[w] = c0
        t0_dec[c0] = w

        # Long table: add prefix + suffix (analogous to MS 408 affixed register)
        base1 = _enc_word(w, perm1)
        pref1 = long_prefixes[idx % len(long_prefixes)]
        end1 = long_endings[idx % len(long_endings)]
        c1 = pref1 + base1[:max(2, min(4, len(base1)))] + end1
        salt = 0
        while c1 in t1_dec:
            salt += 1
            c1 = pref1 + base1[:2] + alpha[salt % 26] + end1
        t1_enc[w] = c1
        t1_dec[c1] = w

    # Encrypt line-by-line with stateful switching (p_stay = 0.72 so adjacent words correlate in length,
    # while lag-2 decays rapidly; state resets to 0 at every line break!)
    enc_lines = []
    # To make state 100% deterministic from ciphertext ONLY:
    # State for word j is determined by whether c_{j-1} ends in long_endings (1) or short_endings (0),
    # and on each word we flip/keep state deterministically using the plaintext word's parity?
    # Wait: if c_{j-1} deterministically forces Table[state] for word j, AND Table 1 always ends in long_endings,
    # then a line would stay locked in Table 1 forever!
    # Instead, let Table 0 produce 75% short_endings & 25% long_endings (and Table 1 produce 75% long_endings & 25% short_endings)
    # based on the word's own index parity (idx % 4 == 0 flips the ending marker)!
    # Because the ending marker is VISIBLE in the ciphertext, the decoder STILL knows the exact table for word j+1 with 100.0% accuracy!
    t0_enc.clear(); t0_dec.clear(); t1_enc.clear(); t1_dec.clear()
    for idx, w in enumerate(vocab):
        base0 = _enc_word(w, perm0)
        core0 = (base0[0] + re.sub(r"[aeiou]", "", base0[1:])) if (mode == "letter_table" and len(base0) > 3) else base0[:max(2, len(base0) - 2)]
        core0 = core0[:max(2, min(3, len(core0)))]
        # 75% stay in state 0 (short_endings), 25% transition to state 1 (long_endings)
        end0 = long_endings[idx % len(long_endings)] if (idx % 4 == 0) else short_endings[idx % len(short_endings)]
        c0 = core0 + end0
        salt = 0
        while c0 in t0_dec:
            salt += 1
            c0 = core0 + alpha[salt % 26] + end0
        t0_enc[w] = c0
        t0_dec[c0] = w

        base1 = _enc_word(w, perm1)
        pref1 = long_prefixes[idx % len(long_prefixes)]
        # 75% stay in state 1 (long_endings), 25% transition to state 0 (short_endings)
        end1 = short_endings[idx % len(short_endings)] if (idx % 4 == 0) else long_endings[idx % len(long_endings)]
        c1 = pref1 + base1[:max(2, min(4, len(base1)))] + end1
        salt = 0
        while c1 in t1_dec:
            salt += 1
            c1 = pref1 + base1[:2] + alpha[salt % 26] + end1
        t1_enc[w] = c1
        t1_dec[c1] = w

    long_end_set = set(long_endings)
    total_w = 0
    exact_rec = 0
    for ln in latin_lines:
        state = 0  # Reset at every physical line break!
        cln = []
        for w in ln:
            cw = t1_enc[w] if state == 1 else t0_enc[w]
            cln.append(cw)
            state = 1 if cw[-1] in long_end_set else 0
        enc_lines.append(cln)

        # Verify 100% lossless keyed decryption from ciphertext alone
        dec_state = 0
        for orig_w, cw in zip(ln, cln):
            rec_w = t1_dec[cw] if dec_state == 1 else t0_dec[cw]
            total_w += 1
            if rec_w == orig_w:
                exact_rec += 1
            dec_state = 1 if cw[-1] in long_end_set else 0

    return enc_lines, 100.0 * exact_rec / max(1, total_w)


def run_exp700() -> dict:
    print("=== Exp700 (700-Exp Milestone): Core Mechanism Showdown on Dual-Debiased MS 408 ===")

    # 1. Dual-Debiased MS 408 (100% CommaFused + BPE-35, exact same pipeline as Exp696)
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    ms_fused_lines = [fuse_commas(toks, seps) for _, toks, seps in zl_raw if len(fuse_commas(toks, seps)) >= 4]
    ms_dual_lines = bpe_collapse_lines(ms_fused_lines, n_merges=35)

    # 2. Load authentic external corpora
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_raw_lns = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lines = [[w.lower() for w in ln if w.isalpha()] if isinstance(ln, list) else [w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in macer_raw_lns]
    macer_lines = [ln for ln in macer_lines if len(ln) >= 4]
    apic_ws = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    apicius_lines = [apic_ws[i:i + 8] for i in range(0, len(apic_ws) - 7, 8)]
    dante_lines = clean_alpha_lines((ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8", errors="ignore"), "natural")
    celsus_text = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore")
    celsus_lines = clean_alpha_lines(celsus_text, "wrapped", 8)
    abjad_celsus_lines = [
        [w[0] + re.sub(r"[aeiou]", "", w[1:]) if len(w) > 2 else w for w in ln]
        for ln in celsus_lines
    ]

    # 3. Construct the 3 competing origin mechanisms from authentic medieval Latin
    macer_words = [w for ln in macer_lines for w in ln]
    a1_poly_indep = make_polygraphia_columns(macer_words, n_lines=2200, linked_rows=False, seed=7001)
    a2_poly_row = make_polygraphia_columns(macer_words, n_lines=2200, linked_rows=True, seed=7002)
    b1_sandhi_elision = make_sandhi_latin(macer_lines, mode="elision")
    b2_sandhi_cluster = make_sandhi_latin(macer_lines, mode="cluster")
    c1_stateful_letter, c1_dec_acc = make_stateful_2table_latin_cipher(macer_lines, mode="letter_table", seed=7003)
    c2_stateful_nomen, c2_dec_acc = make_stateful_2table_latin_cipher(macer_lines, mode="nomenclator", seed=7004)

    streams = [
        ("MS408_DualDebiased_BPE35", ms_dual_lines),
        ("Real_Latin_Macer_1Line", macer_lines),
        ("Real_Latin_Apicius", apicius_lines),
        ("Real_Italian_Dante_Verse", dante_lines),
        ("Real_Abjad_Latin_Celsus", abjad_celsus_lines),
        ("MechA1_Polygraphia_IndepCols", a1_poly_indep),
        ("MechA2_Polygraphia_RowRegister", a2_poly_row),
        ("MechB1_Sandhi_Elision_Latin", b1_sandhi_elision),
        ("MechB2_Sandhi_Cluster_Latin", b2_sandhi_cluster),
        ("MechC1_Stateful2Table_LatinCipher", c1_stateful_letter),
        ("MechC2_StatefulNomenclator_Latin", c2_stateful_nomen),
    ]

    results = []
    for idx, (nm, lns) in enumerate(streams):
        res = evaluate_7metrics(nm, lns, n_shuf=80, seed=7000 + idx)
        if nm == "MechC1_Stateful2Table_LatinCipher":
            res["keyed_decryption_acc_pct"] = round(c1_dec_acc, 2)
        elif nm == "MechC2_StatefulNomenclator_Latin":
            res["keyed_decryption_acc_pct"] = round(c2_dec_acc, 2)
        results.append(res)
        print(
            f"  {nm:34s}: h2={res['h2_bits']:.2f} CV={res['cv']:.2f} wrap={res['wrap_ret_pct']:5.1f}% "
            f"r1={res['raw_adj_len_r']:+.3f} sdL1_z={res['slot_demeaned_lag1_z']:+6.2f} "
            f"sdL2_z={res['slot_demeaned_lag2_z']:+5.2f} fano={res['fano_burstiness']:.2f} | {res['n_gates_passed']}/6"
        )

    by_name = {r["name"]: r for r in results}
    ms = by_name["MS408_DualDebiased_BPE35"]

    out = {
        "experiment": "Exp700_700Exp_Milestone_DualDebiased_Core_Mechanism_Showdown",
        "milestone": "700-Experiment Milestone",
        "keyed_decryption_verification": {
            "MechC1_Stateful2Table_LatinCipher_pct": round(c1_dec_acc, 2),
            "MechC2_StatefulNomenclator_Latin_pct": round(c2_dec_acc, 2),
        },
        "streams": results,
        "summary": {
            "ms408_dual_gates_of_6": ms["n_gates_passed"],
            "ms408_slot_demeaned_lag1_z": ms["slot_demeaned_lag1_z"],
            "ms408_slot_demeaned_lag2_z": ms["slot_demeaned_lag2_z"],
            "ms408_fano_burstiness": ms["fano_burstiness"],
            "mechA1_polygraphia_gates_of_6": by_name["MechA1_Polygraphia_IndepCols"]["n_gates_passed"],
            "mechA2_polygraphia_row_gates_of_6": by_name["MechA2_Polygraphia_RowRegister"]["n_gates_passed"],
            "mechB1_sandhi_gates_of_6": by_name["MechB1_Sandhi_Elision_Latin"]["n_gates_passed"],
            "mechB2_sandhi_gates_of_6": by_name["MechB2_Sandhi_Cluster_Latin"]["n_gates_passed"],
            "mechC1_stateful_cipher_gates_of_6": by_name["MechC1_Stateful2Table_LatinCipher"]["n_gates_passed"],
            "mechC2_stateful_nomenclator_gates_of_6": by_name["MechC2_StatefulNomenclator_Latin"]["n_gates_passed"],
        },
        "historical_plaintext_words_claimed": 0,
    }

    out_path = ROOT / "results/exp700_700exp_milestone_dual_debiased_mechanism_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp700()
