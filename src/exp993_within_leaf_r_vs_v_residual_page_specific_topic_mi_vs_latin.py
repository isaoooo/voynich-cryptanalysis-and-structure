#!/usr/bin/env python3
"""
Exp993 ([Hole L4-1 Decisive Test]): Within-Leaf Recto-vs-Verso Residual
Page-Specific Topic MI I_excess(Stem ; Side | Leaf) vs Total Folio MI
=======================================================================
Exp990 proved that MS 408's K=2 modes lock across Recto & Verso of the SAME
physical leaf (Stars 100%, Herbal-A 95.2% even with DIFFERENT plants on R vs V!).

This raises a decisive Layer-4 question:
  After conditioning out the physical leaf (`R+V` pooled), how much TRUE
  page-specific information `I_excess(Stem ; Side | Leaf)` remains to
  distinguish Recto from Verso (e.g., Plant R vs Plant V in Herbal-A)?

We compute exact shuffle-subtracted mutual information:
  - Total Folio MI:       I_excess(Stem ; Folio)          [all 2L pages]
  - Leaf-Level MI:        I_excess(Stem ; Leaf)           [L physical leaves]
  - Within-Leaf R/V MI:   I_excess(Stem ; Side | Leaf)    [strictly within each leaf!]
  - Within-Leaf Share %:  100 * I(Side | Leaf) / I(Folio)

Evaluated across MS 408 Herbal-A (42 leaves), Stars (12 leaves), Herbal-B
(15 leaves), Balneo (9 leaves), plus Celsus (12 synthetic leaf pairs) and
Macer Floridus (12 synthetic leaf pairs — different herbs!).

Zero historical plaintext words are claimed.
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
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp978_three_part_word_entropy_decomposition_prefix_stem_suffix_vs_latin import (
    LAT_PREFS,
    LAT_SUFS,
    split_affixes,
)


def raw_mi_from_docs(docs: list[list[str]]) -> float:
    tot = sum(len(d) for d in docs)
    if tot == 0:
        return 0.0
    tok_cnt = Counter()
    for d in docs:
        tok_cnt.update(d)
    mi = 0.0
    for d in docs:
        nd = len(d)
        if nd == 0:
            continue
        dc = Counter(d)
        for w, c in dc.items():
            mi += (c / tot) * math.log2((c * tot) / (nd * tok_cnt[w]))
    return mi


def excess_mi_docs(docs: list[list[str]], rng: np.random.Generator, n_shuf: int = 40) -> tuple[float, float]:
    obs = raw_mi_from_docs(docs)
    flat = [w for d in docs for w in d]
    lens = [len(d) for d in docs]
    nulls = []
    for _ in range(n_shuf):
        perm = rng.permutation(len(flat))
        idx = 0
        sdocs = []
        for ln in lens:
            sdocs.append([flat[p] for p in perm[idx : idx + ln]])
            idx += ln
        nulls.append(raw_mi_from_docs(sdocs))
    mu = float(np.mean(nulls))
    sd = max(float(np.std(nulls)), 1e-6)
    return max(0.0, obs - mu), (obs - mu) / sd


def eval_leaf_vs_side(name: str, leaf_pairs: list[tuple[list[str], list[str]]], seed: int) -> dict:
    rng = np.random.default_rng(seed)
    # 1. Total Folio MI across 2L pages
    all_pages = [side for r, v in leaf_pairs for side in (r, v)]
    mi_folio, z_folio = excess_mi_docs(all_pages, rng, n_shuf=30)

    # 2. Leaf-Level MI across L pooled leaves
    pooled_leaves = [r + v for r, v in leaf_pairs]
    mi_leaf, z_leaf = excess_mi_docs(pooled_leaves, rng, n_shuf=30)

    # 3. Strictly Within-Leaf R vs V MI: weighted average of excess MI(Stem ; Side) inside each leaf
    tot_tok = sum(len(r) + len(v) for r, v in leaf_pairs)
    obs_sum = 0.0
    null_sums = np.zeros(40, dtype=float)
    for r, v in leaf_pairs:
        nr, nv = len(r), len(v)
        n_tot = nr + nv
        if nr == 0 or nv == 0:
            continue
        w_leaf = n_tot / tot_tok
        obs_sum += w_leaf * raw_mi_from_docs([r, v])
        flat = r + v
        for s_i in range(40):
            perm = rng.permutation(n_tot)
            sr = [flat[p] for p in perm[:nr]]
            sv = [flat[p] for p in perm[nr:]]
            null_sums[s_i] += w_leaf * raw_mi_from_docs([sr, sv])

    null_mu = float(np.mean(null_sums))
    null_sd = max(float(np.std(null_sums)), 1e-6)
    mi_side_given_leaf = max(0.0, obs_sum - null_mu)
    z_side = (obs_sum - null_mu) / null_sd

    # Also compute within-leaf R/V MI strictly on RARE stems (excluding Top-50 of section)
    all_cnt = Counter(w for p in all_pages for w in p)
    top50 = {w for w, _ in all_cnt.most_common(50)}
    obs_rare = 0.0
    null_rare = np.zeros(40, dtype=float)
    tot_rare = sum(sum(1 for w in (r + v) if w not in top50) for r, v in leaf_pairs)
    for r, v in leaf_pairs:
        rr = [w for w in r if w not in top50]
        rv = [w for w in v if w not in top50]
        nr, nv = len(rr), len(rv)
        n_tot = nr + nv
        if nr < 5 or nv < 5 or tot_rare == 0:
            continue
        wl = n_tot / tot_rare
        obs_rare += wl * raw_mi_from_docs([rr, rv])
        flat = rr + rv
        for s_i in range(40):
            perm = rng.permutation(n_tot)
            null_rare[s_i] += wl * raw_mi_from_docs([[flat[p] for p in perm[:nr]], [flat[p] for p in perm[nr:]]])
    r_mu = float(np.mean(null_rare))
    r_sd = max(float(np.std(null_rare)), 1e-6)
    mi_rare_side = max(0.0, obs_rare - r_mu)
    z_rare_side = (obs_rare - r_mu) / r_sd

    side_share = 100.0 * mi_side_given_leaf / max(mi_folio, 1e-6)
    leaf_share = 100.0 * mi_leaf / max(mi_folio, 1e-6)
    return {
        "name": name,
        "n_leaves": len(leaf_pairs),
        "n_tokens": tot_tok,
        "mi_folio_bits": round(mi_folio, 4),
        "mi_leaf_bits": round(mi_leaf, 4),
        "mi_side_given_leaf_bits": round(mi_side_given_leaf, 4),
        "z_side_given_leaf": round(z_side, 2),
        "leaf_share_of_folio_pct": round(leaf_share, 1),
        "side_share_of_folio_pct": round(side_share, 1),
        "rare_mi_side_given_leaf_bits": round(mi_rare_side, 4),
        "z_rare_side": round(z_rare_side, 2),
    }


def run_exp993() -> dict:
    print("=== Exp993 ([Hole L4-1]): Within-Leaf R-vs-V Residual Page-Specific Topic MI ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    sec_fol = defaultdict(lambda: defaultdict(list))
    for r in lines:
        if r.locus_class != "P":
            continue
        key = None
        if r.section == "H" and r.language == "A":
            key = "MS408_Herbal_A"
        elif r.section == "S":
            key = "MS408_Stars"
        elif r.section == "H" and r.language == "B":
            key = "MS408_Herbal_B"
        elif r.section == "B":
            key = "MS408_Balneo"
        if not key:
            continue
        for t in r.tokens:
            if re.match(r"^[a-z]+$", t.word):
                _, rem, _ = strip_with_rings(t.word, r1_s, r3_s)
                sec_fol[key][r.folio].append(rem if rem else t.word)

    rows = []
    for idx, (sec_name, min_tok) in enumerate([
        ("MS408_Herbal_A", 40),
        ("MS408_Stars", 100),
        ("MS408_Herbal_B", 50),
        ("MS408_Balneo", 80),
    ]):
        fmap = sec_fol[sec_name]
        leaves = sorted({f[:-1] for f in fmap})
        pairs = []
        for lf in leaves:
            fr, fv = lf + "r", lf + "v"
            if len(fmap.get(fr, [])) >= min_tok and len(fmap.get(fv, [])) >= min_tok:
                pairs.append((fmap[fr], fmap[fv]))
        rows.append(eval_leaf_vs_side(sec_name, pairs, seed=993 + idx * 10))

    # Matched European controls (12 synthetic leaf pairs = 24 pages of 350 words each)
    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:8400]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:8400]
    for idx, (cname, ws) in enumerate([("Ctrl_Celsus_12L", celsus), ("Ctrl_Macer_12L", macer)]):
        stems = [split_affixes(w, LAT_PREFS, LAT_SUFS)[1] for w in ws]
        pairs = [(stems[2 * k * 350 : (2 * k + 1) * 350], stems[(2 * k + 1) * 350 : (2 * k + 2) * 350]) for k in range(12)]
        rows.append(eval_leaf_vs_side(cname, pairs, seed=9980 + idx * 10))

    for r in rows:
        print(
            f"  {r['name']:18s} ({r['n_leaves']:2d}L): Folio={r['mi_folio_bits']:.4f}b | Leaf={r['mi_leaf_bits']:.4f}b ({r['leaf_share_of_folio_pct']:4.1f}%) "
            f"| Side|Leaf={r['mi_side_given_leaf_bits']:.4f}b (z={r['z_side_given_leaf']:+5.1f}, {r['side_share_of_folio_pct']:4.1f}%) "
            f"| RareSide={r['rare_mi_side_given_leaf_bits']:.4f}b (z={r['z_rare_side']:+4.1f})"
        )

    out = {
        "experiment": "Exp993_Within_Leaf_R_vs_V_Residual_Page_Specific_Topic_MI_vs_Latin",
        "results": rows,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp993_within_leaf_r_vs_v_residual_page_specific_topic_mi_vs_latin.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp993()
