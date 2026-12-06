#!/usr/bin/env python3
"""
Exp778 (Core Bet — 245-Figure Milestone): De-Mutated MS 408 Core Lexicon
Audit — Does Removing Local Page-Mutations Reveal Hidden Layer-4 Order?
========================================================================
Exp775 showed that collapsing S2 (Lev==1) tokens onto active same-folio
Top-100 parents improves MS 408 blind Odd->Even coherence (+31.2%) while
destroying Abjad Latin (-10.6pp).

Here we test the crucial Layer 3 vs Layer 4 fork on the resulting
De-Mutated MS 408 stream (vs Raw Peeled MS 408 & Abjad Latin):
  1. Effective Vocabulary Size (V, Hapax%, Chao1 V) before vs after de-mutation.
  2. Blind Odd->Even Within-Line Interior Stem-Order Bits (excluding w_0 &
     W_last, Exp707 metric): Does removing local mutations reveal hidden
     natural-language stem order, or does interior stem order remain ~0 bits?
  3. Cross-Dialect Currier A <-> Currier B Top-100 Stem Jaccard & Spearman r
     before vs after de-mutation!
Zero historical plaintext words are claimed.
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
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev
from exp770_770exp_milestone_length_matched_abjad_latin_and_lev1_control import to_abjad


def chao1_and_hapax(ws: list[str]) -> dict:
    c = Counter(ws)
    V = len(c)
    f1 = sum(1 for v in c.values() if v == 1)
    f2 = sum(1 for v in c.values() if v == 2)
    chao1 = V + (f1 * f1) / max(2.0 * f2, 1.0)
    return {
        "n_tokens": len(ws),
        "vocab_V": V,
        "hapax_pct": round(100.0 * f1 / max(V, 1), 2),
        "chao1_V": round(float(chao1), 1),
    }


def blind_interior_order_bits(fol_lines_list: list[list[list[str]]], alpha: float = 0.05) -> float:
    """Blind Odd->Even folio-split interior stem-order bits (H_unigram - H_bigram on interior bigrams)."""
    odd_bi, odd_uni, even_bi = Counter(), Counter(), []
    for fi, lns in enumerate(fol_lines_list):
        is_odd = (fi % 2 == 0)
        for ln in lns:
            interior = ln[1:-1] if len(ln) >= 4 else []
            if len(interior) < 2:
                continue
            if is_odd:
                for w in interior:
                    odd_uni[w] += 1
                for a, b in zip(interior, interior[1:]):
                    odd_bi[(a, b)] += 1
            else:
                for a, b in zip(interior, interior[1:]):
                    even_bi.append((a, b))

    V = len(odd_uni) + 1
    tot_u = sum(odd_uni.values()) + alpha * V
    row_tot = Counter()
    for (a, _), cnt in odd_bi.items():
        row_tot[a] += cnt

    h_uni = h_bi = 0.0
    for a, b in even_bi:
        p_u = (odd_uni[b] + alpha) / tot_u
        p_b = (odd_bi[(a, b)] + alpha) / (row_tot[a] + alpha * V)
        h_uni -= np.log2(p_u)
        h_bi -= np.log2(p_b)
    n = max(len(even_bi), 1)
    return round(float((h_uni - h_bi) / n), 4)


def demutate_folios(fol_lines_list: list[list[list[str]]]) -> list[list[list[str]]]:
    all_cnt = Counter(w for lns in fol_lines_list for ln in lns for w in ln if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = top100 - top30

    parents = {}
    for s in all_cnt:
        if s in top100 or len(s) < 3:
            continue
        ps = [t for t in r31_100 if lev(s, t) == 1]
        if ps:
            parents[s] = ps

    out_fols = []
    for lns in fol_lines_list:
        active = {w for ln in lns for w in ln if w in r31_100}
        new_lns = []
        for ln in lns:
            nl = []
            for w in ln:
                if w in parents:
                    ps = [p for p in parents[w] if p in active]
                    if ps:
                        nl.append(max(ps, key=lambda x: all_cnt[x]))
                        continue
                nl.append(w)
            new_lns.append(nl)
        out_fols.append(new_lns)
    return out_fols


def run_exp778() -> dict:
    print("=== Exp778 (245-Fig Milestone Core Bet): De-Mutated MS 408 Core Lexicon & Interior Order Audit ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    fol_lines = defaultdict(list)
    fol_lang = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_lang[r.folio] = meta.get(r.folio, {}).get("L", "?")
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    valid_fols = [f for f in sorted(fol_lines.keys()) if sum(len(l) for l in fol_lines[f]) >= 40]
    ms_raw_fols = [fol_lines[f] for f in valid_fols]
    ms_dem_fols = demutate_folios(ms_raw_fols)

    raw_ws = [w for lns in ms_raw_fols for ln in lns for w in ln]
    dem_ws = [w for lns in ms_dem_fols for ln in lns for w in ln]
    ms_raw_lex = chao1_and_hapax(raw_ws)
    ms_dem_lex = chao1_and_hapax(dem_ws)
    ms_raw_ord = blind_interior_order_bits(ms_raw_fols)
    ms_dem_ord = blind_interior_order_bits(ms_dem_fols)

    # Currier A <-> B Top-100 Jaccard & freq correlation before vs after
    def ab_overlap(fol_list):
        ca, cb = Counter(), Counter()
        for f, lns in zip(valid_fols, fol_list):
            tgt = ca if fol_lang[f] == "A" else (cb if fol_lang[f] == "B" else None)
            if tgt is not None:
                for ln in lns:
                    for w in ln:
                        tgt[w] += 1
        t100a = {w for w, _ in ca.most_common(100)}
        t100b = {w for w, _ in cb.most_common(100)}
        jacc = len(t100a & t100b) / max(len(t100a | t100b), 1)
        sh = sorted(t100a & t100b)
        r_ab, _ = spearmanr([ca[w] for w in sh], [cb[w] for w in sh])
        return round(jacc, 4), round(float(r_ab), 4)

    ab_raw_j, ab_raw_r = ab_overlap(ms_raw_fols)
    ab_dem_j, ab_dem_r = ab_overlap(ms_dem_fols)

    # Abjad Medieval Latin positive control for blind interior order bits
    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_ws = [to_abjad(w) for w in lat_json["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and to_abjad(w)]
    apicius_ws = [to_abjad(w) for w in lat_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha() and to_abjad(w)]
    celsus_ws = [to_abjad(w) for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and to_abjad(w)]
    lat_raw_fols = []
    for ws in (macer_ws, apicius_ws, celsus_ws):
        for i in range(0, min(len(ws) - 160, 50 * 160), 160):
            blk = ws[i : i + 160]
            lat_raw_fols.append([blk[j : j + 8] for j in range(0, len(blk), 8)])
    lat_dem_fols = demutate_folios(lat_raw_fols)
    lat_raw_ord = blind_interior_order_bits(lat_raw_fols)
    lat_dem_ord = blind_interior_order_bits(lat_dem_fols)

    print(f"  MS 408 Raw Peeled : V={ms_raw_lex['vocab_V']} (Chao1={ms_raw_lex['chao1_V']}, Hapax={ms_raw_lex['hapax_pct']:.1f}%) | IntOrder={ms_raw_ord:+.4f}b | A<->B Jacc={ab_raw_j:.4f} r={ab_raw_r:+.4f}")
    print(f"  MS 408 De-Mutated : V={ms_dem_lex['vocab_V']} (Chao1={ms_dem_lex['chao1_V']}, Hapax={ms_dem_lex['hapax_pct']:.1f}%) | IntOrder={ms_dem_ord:+.4f}b | A<->B Jacc={ab_dem_j:.4f} r={ab_dem_r:+.4f}")
    print(f"  Abjad Latin Ctrl  : Raw IntOrder={lat_raw_ord:+.4f}b -> De-Mutated IntOrder={lat_dem_ord:+.4f}b")

    res = {
        "experiment": "Exp778_245Fig_Milestone_DeMutated_Core_Lexicon_Order_Bits_and_Bridge",
        "ms408_raw": {**ms_raw_lex, "interior_order_bits": ms_raw_ord, "ab_top100_jacc": ab_raw_j, "ab_top100_r": ab_raw_r},
        "ms408_demutated": {**ms_dem_lex, "interior_order_bits": ms_dem_ord, "ab_top100_jacc": ab_dem_j, "ab_top100_r": ab_dem_r},
        "abjad_latin_control": {"raw_interior_order_bits": lat_raw_ord, "demutated_interior_order_bits": lat_dem_ord},
        "summary": {
            "ms408_vocab_drop_pct": round(100.0 * (ms_raw_lex["vocab_V"] - ms_dem_lex["vocab_V"]) / max(ms_raw_lex["vocab_V"], 1), 2),
            "ms408_raw_int_bits": ms_raw_ord,
            "ms408_dem_int_bits": ms_dem_ord,
            "latin_raw_int_bits": lat_raw_ord,
            "ab_jacc_raw": ab_raw_j,
            "ab_jacc_dem": ab_dem_j,
        },
    }
    out = ROOT / "results/exp778_245fig_milestone_demutated_core_lexicon_order_bits_and_bridge.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp778()
