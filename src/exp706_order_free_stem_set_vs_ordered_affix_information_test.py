#!/usr/bin/env python3
"""
Exp706 (Core Decipherment/Origin Bet):
Order-Free Root Set vs. Ordered Affix Grammar — Blind Bit-Level Decomposition of MS 408 vs.
Natural Languages & Unordered-List Controls
===========================================================================================
Exp703 found that MS 408's peeled stems have only 5.0% top-50 co-occurrence antisymmetry
(6-8x lower than Latin/Italian 32%-42%). This raises a fundamental question about what MS 408 IS:
  Are MS 408's stems an ORDERED sentence (like Latin/Italian prose), OR are they an
  ORDER-FREE SET / ITEM LIST whose sequential order within a line carries almost zero bits
  while ONLY the affixes (prefixes/suffixes) carry the sequential grammar?

Method (strictly blind Odd->Even Witten-Bell bigram cross-entropy in bits/token):
  For every corpus, split each word into (Stem, Affix) — using MS 408's morphological peel for
  MS 408, and a matched Latin/Italian inflectional peel (last 2 chars as suffix, prefix/root as
  stem) for European languages — and measure:
    1. dH_stem  = H(Stem_Shuffled_Within_Line) - H(Stem_Intact)   [bits/word carried by stem order]
    2. dH_affix = H(Affix_Shuffled_Within_Line) - H(Affix_Intact) [bits/word carried by affix order]
    3. dH_whole = H(Word_Shuffled_Within_Line) - H(Word_Intact)   [bits/word carried by whole-word order]
    4. Stem_Share_of_Order = dH_stem / (dH_stem + dH_affix)

Controls:
  - PosCtrl_Ordered_Latin (Macer, Apicius, Celsus, Old Italian Dante)
  - PosCtrl_Cipher_Latin  (Exp703 Stem-Invariant Stateful-Affix Cipher over Apicius)
  - NegCtrl_Unordered_IngredientList (Apicius with stems shuffled inside each line, affixes intact)
  - Mandarin Pinyin Bencao (non-European tonal/syllabic medical text)
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp703_stem_invariant_stateful_affix_and_inverse_stem_showdown import (
    load_pinyin_lines,
    make_stem_invariant_stateful_affix_cipher,
)


def euro_split(w: str) -> tuple[str, str]:
    """Matched morphological split for Latin/Italian: (stem, affix) using 2-char inflectional ending."""
    if len(w) <= 3:
        return w, "BARE"
    return w[:-2], w[-2:]


def ms_split(w: str) -> tuple[str, str]:
    p, st, s = split_morph(w)
    aff = f"{p or '_'}+{s or '_'}"
    return (st or w), aff


def wb_bigram_ce(train_lines: list[list[str]], test_lines: list[list[str]]) -> float:
    """Blind Odd->Even Witten-Bell smoothed bigram cross-entropy (bits/token), including <BOS>/<EOS>."""
    uni = Counter()
    bg = Counter()
    cont_types = defaultdict(set)
    tot_uni = 0
    for ln in train_lines:
        seq = ["<BOS>"] + ln + ["<EOS>"]
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            uni[a] += 1
            bg[(a, b)] += 1
            cont_types[a].add(b)
            tot_uni += 1
        uni["<EOS>"] += 1
        tot_uni += 1

    V = max(len(uni) + 1, 2)
    tot_bits = 0.0
    n_pred = 0
    for ln in test_lines:
        seq = ["<BOS>"] + ln + ["<EOS>"]
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            # Unigram smoothed P(b)
            p_u = (uni[b] + 0.5) / (tot_uni + 0.5 * V)
            ca = uni[a]
            if ca > 0:
                T = len(cont_types[a])
                lam = ca / (ca + T)
                p_b = lam * (bg[(a, b)] / ca) + (1.0 - lam) * p_u
            else:
                p_b = p_u
            tot_bits -= math.log2(max(p_b, 1e-12))
            n_pred += 1
    return tot_bits / max(1, n_pred)


def eval_order_bits(name: str, lines: list[list[str]], splitter, n_shuf: int = 15, seed: int = 706) -> dict:
    """Measure blind Odd->Even order information (bits/token) in Whole Word, Stem-Only, and Affix-Only streams."""
    lines = [ln for ln in lines if len(ln) >= 4]
    stems = [[splitter(w)[0] for w in ln] for ln in lines]
    affs = [[splitter(w)[1] for w in ln] for ln in lines]

    def _delta(seqs, s_seed):
        tr, te = seqs[0::2], seqs[1::2]
        h_intact = wb_bigram_ce(tr, te)
        rng = np.random.default_rng(s_seed)
        h_shs = []
        for _ in range(n_shuf):
            # Shuffle WITHIN EACH LINE in both train and test (destroys within-line order, preserves line bag-of-items)
            tr_s = [list(rng.permutation(ln)) for ln in tr]
            te_s = [list(rng.permutation(ln)) for ln in te]
            h_shs.append(wb_bigram_ce(tr_s, te_s))
        h_shuf = float(np.mean(h_shs))
        return round(h_intact, 4), round(h_shuf, 4), round(h_shuf - h_intact, 4)

    hw_i, hw_s, dw = _delta(lines, seed + 1)
    hs_i, hs_s, ds = _delta(stems, seed + 2)
    ha_i, ha_s, da = _delta(affs, seed + 3)

    # Also test: Keep Affix intact, shuffle ONLY stems vs Keep Stem intact, shuffle ONLY affixes (reconstructed)
    denom = max(ds, 0.0) + max(da, 0.0)
    stem_share = round(100.0 * max(ds, 0.0) / denom, 1) if denom > 1e-6 else 0.0

    # Relative order gain % of intact CE
    stem_rel_pct = round(100.0 * ds / hs_s, 2) if hs_s > 0 else 0.0
    aff_rel_pct = round(100.0 * da / ha_s, 2) if ha_s > 0 else 0.0

    return {
        "name": name,
        "n_lines": len(lines),
        "whole_intact_bpt": hw_i,
        "whole_order_bits": dw,
        "stem_intact_bpt": hs_i,
        "stem_shuf_bpt": hs_s,
        "stem_order_bits": ds,
        "stem_order_rel_pct": stem_rel_pct,
        "affix_intact_bpt": ha_i,
        "affix_shuf_bpt": ha_s,
        "affix_order_bits": da,
        "affix_order_rel_pct": aff_rel_pct,
        "stem_share_of_order_pct": stem_share,
    }


def run_exp706() -> dict:
    print("=== Exp706 (Core Test): Order-Free Root Set vs. Ordered Affix Grammar (Bits/Word) ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}

    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = set()
    for _, toks, seps in zl_raw:
        for idx, w in enumerate(toks):
            if not (idx > 0 and seps[idx - 1] == ",") and not (idx < len(seps) and seps[idx] == ","):
                clear_zl.add(w)

    ms_all, ms_A, ms_B = [], [], []
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) < 4:
            continue
        ms_all.append(ws)
        if fol_dial.get(fol) == "A":
            ms_A.append(ws)
        elif fol_dial.get(fol) == "B":
            ms_B.append(ws)

    # Authentic external corpora
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_raw = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lines = [[w.lower() for w in ln if w.isalpha()] if isinstance(ln, list) else [w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in macer_raw]
    macer_lines = [ln for ln in macer_lines if len(ln) >= 4]

    apic_ws = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    apic_lines = [apic_ws[i:i + 8] for i in range(0, len(apic_ws) - 7, 8)]

    cels_ws = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))]
    cels_lines = [cels_ws[i:i + 8] for i in range(0, len(cels_ws) - 7, 8)]

    dante_lines = [[w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8", errors="ignore").splitlines()]
    dante_lines = [ln for ln in dante_lines if len(ln) >= 4]

    pinyin_lines = load_pinyin_lines()

    # Positive Control 1: Ciphered Apicius (Exp703 stem-invariant stateful affix cipher)
    c_apic, _, _ = make_stem_invariant_stateful_affix_cipher(apic_lines, seed=7061)
    def cipher_split(w: str) -> tuple[str, str]:
        if len(w) <= 2:
            return w, "BARE"
        if w[0] in ("q", "k", "t"):
            return w[1:-1], f"{w[0]}+{w[-1]}"
        return w[:-1], f"_+{w[-1]}"

    # Negative Control: True Unordered Ingredient List (Apicius with stems shuffled inside each line, affixes intact)
    rng = np.random.default_rng(7062)
    unord_apic = []
    for ln in apic_lines:
        sts = [euro_split(w)[0] for w in ln]
        afs = [euro_split(w)[1] for w in ln]
        rng.shuffle(sts)
        unord_apic.append([s + ("" if a == "BARE" else a) for s, a in zip(sts, afs)])

    specs = [
        ("MS408_All_SelFused", ms_all, ms_split),
        ("MS408_Currier_A", ms_A, ms_split),
        ("MS408_Currier_B", ms_B, ms_split),
        ("Latin_Macer_1Line", macer_lines, euro_split),
        ("Latin_Apicius_Recipes", apic_lines, euro_split),
        ("Latin_Celsus_Prose", cels_lines, euro_split),
        ("OldItalian_Dante", dante_lines, euro_split),
        ("Mandarin_Pinyin_Bencao", pinyin_lines, lambda w: (w[:-1] if len(w) > 1 else w, w[-1])),
        ("PosCtrl_StatefulCipher_Apicius", c_apic, cipher_split),
        ("NegCtrl_UnorderedStemList_Apicius", unord_apic, euro_split),
    ]

    results = []
    for idx, (nm, lns, sp) in enumerate(specs):
        r = eval_order_bits(nm, lns, sp, n_shuf=15, seed=70600 + idx * 10)
        results.append(r)
        print(
            f"  {nm:34s}: Whole={r['whole_order_bits']:+.3f}b | Stem={r['stem_order_bits']:+.3f}b ({r['stem_order_rel_pct']:5.2f}%) "
            f"| Affix={r['affix_order_bits']:+.3f}b ({r['affix_order_rel_pct']:5.2f}%) | StemShare={r['stem_share_of_order_pct']:5.1f}%"
        )

    by_nm = {r["name"]: r for r in results}
    ms = by_nm["MS408_All_SelFused"]
    lat_mean_share = float(np.mean([by_nm[k]["stem_share_of_order_pct"] for k in ("Latin_Macer_1Line", "Latin_Apicius_Recipes", "Latin_Celsus_Prose", "OldItalian_Dante")]))

    out = {
        "experiment": "Exp706_OrderFree_StemSet_vs_Ordered_Affix_Information_Test",
        "corpora": results,
        "summary": {
            "ms408_stem_order_bits": ms["stem_order_bits"],
            "ms408_affix_order_bits": ms["affix_order_bits"],
            "ms408_stem_share_pct": ms["stem_share_of_order_pct"],
            "ms408_curA_stem_share_pct": by_nm["MS408_Currier_A"]["stem_share_of_order_pct"],
            "ms408_curB_stem_share_pct": by_nm["MS408_Currier_B"]["stem_share_of_order_pct"],
            "euro4_mean_stem_share_pct": round(lat_mean_share, 1),
            "posctrl_cipher_stem_share_pct": by_nm["PosCtrl_StatefulCipher_Apicius"]["stem_share_of_order_pct"],
            "negctrl_unordered_stem_share_pct": by_nm["NegCtrl_UnorderedStemList_Apicius"]["stem_share_of_order_pct"],
        },
        "historical_plaintext_words_claimed": 0,
    }

    out_path = ROOT / "results/exp706_order_free_stem_set_vs_ordered_affix_information_test.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp706()
