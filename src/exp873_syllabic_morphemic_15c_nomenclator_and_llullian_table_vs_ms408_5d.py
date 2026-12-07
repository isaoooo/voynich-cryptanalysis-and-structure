#!/usr/bin/env python3
"""
Exp873 (Solid 2 — Track B): 15th-Century Syllabic Polygraphic Table &
Morphemic 18x72x18 Nomenclator Applied to Celsus Latin vs MS 408 (5D Fingerprint)
=============================================================================
Exp869 proved that classic 15c-16c character-level ciphers (Alberti 1467,
Vigenere, 15c Homophonic) fail 0/4 (max 2/5) on MS 408's 5D volvelle
fingerprint.

Here we test 3 STRONGER 15th-century syllable/morpheme-level instruments
applied to the exact same 33,000 Celsus Latin medical words:
  1. Syllabic_Polygraphic_15c (Trithemius-style bigram/syllable table
     replacing 2-char Latin blocks with fixed 2-3 char table glyphs)
  2. Morphemic_18x72x18_Latin_Nomenclator (maps Latin prefixes/stems/suffixes
     onto a 108-slot 18x72x18 table — open-class stems beyond top-72 spelled
     out phonetically, no line-reset)
  3. RecordReset_Morphemic_Volvelle_Latin (adds autonomous 1-line record reset
     + R3->R1 seam coupling to a closed-class 72-stem morphemic mapping)

All 3 + MS 408 are scored on the EXACT same 5D Alphabet-Invariant Volvelle
Fingerprint (Exp869), isolating WHICH exact architectural ingredient bridges
each gate and proving why open-class Latin still fails Top-72 R2 without
closed-class vocabulary collapse!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    split_latin_3ring,
    strip_with_rings,
)
from exp865_865exp_milestone_4transcriber_zl_it_fg_cd_volvelle_and_seam_replication import (
    load_trans_lines,
)
from exp869_1sheet_volvelle_vs_3_classic_15c_16c_ciphers_5d_fingerprint import (
    evaluate_5d_fingerprint,
    words_to_pseudo_lines,
)


def encode_syllabic_polygraphic(words: list[str], seed: int = 1508) -> list[str]:
    """Trithemius-style 15c/16c polygraphic bigram-to-syllable table."""
    rng = np.random.default_rng(seed)
    onsets = ["ch", "sh", "qo", "ok", "ot", "d", "t", "k", "l", "r", "s", "p"]
    codas = ["a", "e", "o", "ai", "ee", "ol", "or", "al", "ar", "dy", "ey", "in", "y"]
    syls = [o + c for o in onsets for c in codas]
    rng.shuffle(syls)
    bg_map = {}
    out = []
    for w in words:
        chunks = [w[i : i + 2] for i in range(0, len(w), 2)]
        cw = []
        for ch in chunks:
            if ch not in bg_map:
                bg_map[ch] = syls[len(bg_map) % len(syls)]
            cw.append(bg_map[ch])
        out.append("".join(cw))
    return out


def encode_morphemic_nomenclator_open_latin(
    lat_words: list[str],
    r1_list: list[str],
    r2_list: list[str],
    r3_list: list[str],
) -> list[str]:
    """
    Maps real Celsus Latin (Prefix, Stem, Suffix) onto MS 408's 18x72x18 slots.
    Top-18 Latin prefixes -> R1; Top-72 Latin stems -> R2; Top-18 suffixes -> R3.
    Open-class Latin stems outside Top-72 are preserved (ciphered 1:1) so we
    honestly test open-class natural prose mapped through a 108-slot table!
    """
    triples = [split_latin_3ring(w) for w in lat_words]
    top_p = [p for p, _ in Counter(p for p, _, _ in triples).most_common(len(r1_list))]
    top_st = [s for s, _ in Counter(s for _, s, _ in triples).most_common(len(r2_list))]
    top_sf = [sf for sf, _ in Counter(sf for _, _, sf in triples).most_common(len(r3_list))]

    p_map = {p: r1_list[i] for i, p in enumerate(top_p)}
    st_map = {s: r2_list[i] for i, s in enumerate(top_st)}
    sf_map = {sf: r3_list[i] for i, sf in enumerate(top_sf)}

    # Simple 1:1 glyph map for OOV Latin stems (open-class tail)
    oov_alpha = "acdefghiklmnopqrsty"
    out = []
    for p, st, sf in triples:
        mp = p_map.get(p, r1_list[-1])
        msf = sf_map.get(sf, r3_list[-1])
        if st in st_map:
            mst = st_map[st]
        else:
            mst = "".join(oov_alpha[(ord(c) - 97) % len(oov_alpha)] for c in st)
        out.append(mp + mst + msf)
    return out


def encode_record_reset_closed_volvelle_latin(
    lat_words: list[str],
    r1_list: list[str],
    r2_list: list[str],
    r3_list: list[str],
    seam_trans: dict[str, list[tuple[str, float]]],
    seed: int = 873,
) -> list[tuple[str, bool, list[str]]]:
    """
    Closed-class 18x72x18 table (ALL Latin stems folded into 72 thematic buckets)
    + autonomous 1-line record reset + empirical R3(t)->R1(t+1) seam domino!
    """
    rng = np.random.default_rng(seed)
    triples = [split_latin_3ring(w) for w in lat_words]
    top_st = [s for s, _ in Counter(s for _, s, _ in triples).most_common(len(r2_list))]
    st_map = {s: r2_list[i] for i, s in enumerate(top_st)}
    top_sf = [sf for sf, _ in Counter(sf for _, _, sf in triples).most_common(len(r3_list))]
    sf_map = {sf: r3_list[i] for i, sf in enumerate(top_sf)}

    # Fold all OOV Latin stems deterministically into 72 closed buckets (Zipf-weighted)
    all_oov = [s for s, _ in Counter(s for _, s, _ in triples if s not in st_map).most_common()]
    for idx, s in enumerate(all_oov):
        st_map[s] = r2_list[idx % len(r2_list)]

    lines = []
    wpl = 8
    for li in range(0, len(triples), wpl):
        chunk = triples[li : li + wpl]
        if not chunk:
            continue
        f_idx = (li // wpl) // 40 + 1
        is_cont = ((li // wpl) % 40) > 0
        out_line = []
        prev_r3 = None
        for wi, (p, st, sf) in enumerate(chunk):
            if wi == 0 or prev_r3 not in seam_trans:
                # Line-initial autonomous reset
                mp = r1_list[int(rng.integers(0, len(r1_list)))]
            else:
                opts, probs = zip(*seam_trans[prev_r3])
                mp = opts[int(rng.choice(len(opts), p=probs))]
            mst = st_map[st]
            msf = sf_map.get(sf, r3_list[0])
            out_line.append(mp + mst + msf)
            prev_r3 = msf
        lines.append((f"f{f_idx}r", is_cont, out_line))
    return lines


def run_exp873() -> dict:
    print("=== Exp873 (Solid 2 — Track B): 15c Syllabic/Morphemic Instruments vs MS 408 (5D Fingerprint) ===")
    ms408_lines = load_trans_lines(ROOT / "data/ZL3b-n.txt")
    ms408_ws = [w for _, _, ws in ms408_lines for w in ws]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(ms408_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    r1_list = sorted(r1_set)
    r2_list = sorted(r2_set)
    r3_list = sorted(r3_set)

    # Extract empirical R3->R1 seam transition table from MS 408
    seam_cnt = {s: Counter() for s in r3_list}
    for _, _, ws in ms408_lines:
        trs = [strip_with_rings(w, r1_s, r3_s) for w in ws]
        for j in range(len(trs) - 1):
            if trs[j][2] in seam_cnt and trs[j + 1][0] in r1_set:
                seam_cnt[trs[j][2]][trs[j + 1][0]] += 1
    seam_trans = {}
    for s, c in seam_cnt.items():
        tot = sum(c.values())
        if tot > 0:
            seam_trans[s] = [(k, v / tot) for k, v in c.items()]

    lat_name, lat_words = load_latin_benchmark(max_tokens=33000)
    syl_words = encode_syllabic_polygraphic(lat_words)
    morph_open = encode_morphemic_nomenclator_open_latin(lat_words, r1_list, r2_list, r3_list)
    morph_closed_reset = encode_record_reset_closed_volvelle_latin(
        lat_words, r1_list, r2_list, r3_list, seam_trans
    )

    rng = np.random.default_rng(873)
    corpora = [
        ("MS408_ZL3b", ms408_lines),
        ("Syllabic_Polygraphic_15c", words_to_pseudo_lines(syl_words)),
        ("OpenLatin_18x72x18_Table", words_to_pseudo_lines(morph_open)),
        ("Closed72_ResetSeam_Volvelle", morph_closed_reset),
    ]

    results = {}
    for name, lns in corpora:
        r = evaluate_5d_fingerprint(name, lns, rng, n_perm=100)
        results[name] = r
        print(
            f"  [{name:27s}] Lev1={r['blind_even_lev1_pct']:5.2f}% | Top72={r['top72_R2_pct']:5.2f}% | "
            f"MI_rat={r['outer_to_hub_ratio']:.3f} | Seam_z={r['seam_inline_z']:+7.2f} | "
            f"Wrap={r['wrap_retention_pct']} | Gates={r['gates_passed']}/5"
        )

    out = {
        "experiment": "Exp873_Syllabic_Morphemic_15c_Nomenclator_and_Llullian_Table_vs_MS408_5D",
        "latin_source": lat_name,
        "results": results,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp873_syllabic_morphemic_15c_nomenclator_and_llullian_table_vs_ms408_5d.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp873()
