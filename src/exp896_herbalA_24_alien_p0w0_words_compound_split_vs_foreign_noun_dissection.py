#!/usr/bin/env python3
"""
Exp896 ([Hole L4-1 Critical Dissection]): Full Anatomy of the 24 Alien
Herbal-A P0_w0 Heading Words — Fused 2-Word Voynichese Compounds OR Truly
Foreign / Non-Voynichese Proper Nouns?
=============================================================================
Exp893 discovered that the 24 gallows-free folio-specific Herbal-A P0_w0
words (mean len 7.62c) break MS 408's standard 3-part grammar (<=L1 = 8.3%
vs 83.8% length-matched interior, BPC +1.216 b/ch).

Here we inspect ALL 24 words individually and test whether they are:
  (A) Fused 2-word compounds of ordinary attested MS 408 words (w = w1 + w2
      where BOTH w1 and w2 are attested MS 408 words of len>=2, or in the
      108-slot grammar), OR
  (B) Genuinely unsplit / non-Voynichese foreign proper nouns!

Compared against:
  - Length-matched ordinary Herbal-A interior words (len >= 6)
  - Positive control: 44 real Macer Floridus Latin plant names tested for
    accidental 2-word splits in Celsus Latin!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    strip_with_rings,
)
from exp893_herbalA_p0w0_and_pharma_bridge_internal_structure_vs_foreign_nouns import (
    MACER_PLANT_NAMES,
)


def find_2word_split(w: str, vocab: set[str], min_part: int = 2) -> tuple[str, str] | None:
    best = None
    for i in range(min_part, len(w) - min_part + 1):
        a, b = w[:i], w[i:]
        if a in vocab and b in vocab:
            # Prefer more balanced split
            if best is None or abs(len(a) - len(b)) < abs(len(best[0]) - len(best[1])):
                best = (a, b)
    return best


def run_exp896() -> dict:
    print("=== Exp896 ([Hole L4-1 Critical]): 24 Alien Herbal-A P0_w0 — Compound Split vs Foreign Nouns ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, _, r3_set, gv_108 = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Attested frequent MS 408 prose words (freq >= 3)
    w_cnt = Counter(all_ws)
    att_vocab = {w for w, c in w_cnt.items() if c >= 3 and len(w) >= 2}

    def gallows_free_core(w: str) -> str:
        w_ng = re.sub(r"[pftk]", "", w)
        if not w_ng:
            return w
        _, st, _ = strip_with_rings(w_ng, r1_s, r3_s)
        return st if st else w_ng

    ha_folios = {r.folio for r in lines if r.section == "H" and r.language == "A"}
    ha_p0_pairs = []  # (folio, word)
    ha_int = []
    df_ng = defaultdict(set)
    for r in lines:
        if r.folio not in ha_folios or r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens]
        for w in ws:
            df_ng[gallows_free_core(w)].add(r.folio)
        if r.locus_type.startswith("@"):
            ha_p0_pairs.append((r.folio, ws[0]))
            if len(ws) >= 3:
                ha_int.extend(ws[1:-1])
        else:
            if len(ws) >= 3:
                ha_int.extend(ws[1:-1])

    rare_ng = {s for s, fs in df_ng.items() if len(fs) <= 3}
    rare24 = [(f, w) for f, w in ha_p0_pairs if gallows_free_core(w) in rare_ng]

    records = []
    n_att_split = 0
    n_gv_split = 0
    for fol, w in rare24:
        sp_att = find_2word_split(w, att_vocab, min_part=2)
        sp_gv = find_2word_split(w, gv_108, min_part=2)
        # Also test gallows-normalized (replace p/f with t/k) 2-word split
        w_norm = w.replace("p", "t").replace("f", "k")
        sp_norm = find_2word_split(w_norm, gv_108, min_part=2)
        if sp_att:
            n_att_split += 1
        if sp_gv or sp_norm:
            n_gv_split += 1
        records.append({
            "folio": fol,
            "word": w,
            "len": len(w),
            "gallows_free_core": gallows_free_core(w),
            "attested_2word_split": f"{sp_att[0]}+{sp_att[1]}" if sp_att else None,
            "volvelle_2part_split": f"{sp_gv[0]}+{sp_gv[1]}" if sp_gv else (f"norm:{sp_norm[0]}+{sp_norm[1]}" if sp_norm else None),
        })
        print(
            f"  {fol:5s} | {w:12s} (len={len(w):2d}) | att2w={str(records[-1]['attested_2word_split']):14s} | "
            f"gv2p={str(records[-1]['volvelle_2part_split']):18s}"
        )

    # Compare against length-matched ordinary Herbal-A interior words (len >= 6)
    long_int = [w for w in ha_int if len(w) >= 6]
    int_att = sum(1 for w in long_int if find_2word_split(w, att_vocab, min_part=2) is not None)
    int_gv = sum(1 for w in long_int if find_2word_split(w, gv_108, min_part=2) is not None)
    or_att, p_att = fisher_exact([[n_att_split, len(rare24) - n_att_split], [int_att, len(long_int) - int_att]])
    or_gv, p_gv = fisher_exact([[n_gv_split, len(rare24) - n_gv_split], [int_gv, len(long_int) - int_gv]])

    # Positive control: Macer Latin plant names tested for accidental 2-word splits in Celsus Latin (freq>=3)
    _, lat_ws = load_latin_benchmark(max_tokens=33000)
    lat_att = {w for w, c in Counter(lat_ws).items() if c >= 3 and len(w) >= 2}
    mac_sp = sum(1 for w in MACER_PLANT_NAMES if find_2word_split(w, lat_att, min_part=2) is not None)

    print(
        f"  Summary (n={len(rare24)}): Attested-2Word Split={n_att_split}/{len(rare24)} ({100*n_att_split/len(rare24):.1f}%) "
        f"vs LongInt {100*int_att/len(long_int):.1f}% (OR={or_att:.2f}, p={p_att:.4f})"
    )
    print(
        f"  Volvelle-2Part Split (incl p/f->t/k): {n_gv_split}/{len(rare24)} ({100*n_gv_split/len(rare24):.1f}%) "
        f"vs LongInt {100*int_gv/len(long_int):.1f}% (OR={or_gv:.2f}, p={p_gv:.4f})"
    )
    print(f"  PosCtrl Macer Latin Plant Names accidental 2-word split: {mac_sp}/{len(MACER_PLANT_NAMES)} ({100*mac_sp/len(MACER_PLANT_NAMES):.1f}%)")

    out = {
        "experiment": "Exp896_HerbalA_24_Alien_P0w0_Words_Compound_Split_vs_Foreign_Noun_Dissection",
        "n_rare_p0w0": len(rare24),
        "attested_2word_split_n": n_att_split,
        "attested_2word_split_pct": round(100.0 * n_att_split / max(len(rare24), 1), 1),
        "long_interior_attested_2word_pct": round(100.0 * int_att / max(len(long_int), 1), 1),
        "attested_split_or": round(float(or_att), 3),
        "attested_split_p": float(p_att),
        "volvelle_2part_split_n": n_gv_split,
        "volvelle_2part_split_pct": round(100.0 * n_gv_split / max(len(rare24), 1), 1),
        "long_interior_volvelle_2part_pct": round(100.0 * int_gv / max(len(long_int), 1), 1),
        "macer_latin_accidental_2word_pct": round(100.0 * mac_sp / len(MACER_PLANT_NAMES), 1),
        "records": records,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp896_herbalA_24_alien_p0w0_words_compound_split_vs_foreign_noun_dissection.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp896()
