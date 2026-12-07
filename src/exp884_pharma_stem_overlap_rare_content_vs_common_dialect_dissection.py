#!/usr/bin/env python3
"""
Exp884 ([Hole L2-1 Resolution]): Dissecting Pharma's +3.83pp Peeled-Stem
Label->Prose Overlap — Rare Content Stems vs High-Freq/Dialect Artifact
=============================================================================
Exp881 found that Pharma (f88r-f102v) exact-word 1-to-1 label->prose matching
is NULL (p=0.985), while peeled-stem matching showed a weak positive excess
(SameBlock +3.83pp p=0.018; SameFolio +3.59pp p=0.012).

Here we resolve whether that +3.83pp signal is:
  (A) Genuine local content-stem correspondence between illustrated plants/jars
      and the prose directly underneath them, OR
  (B) A frequency/dialect artifact driven by Top-20 function stems or Currier
      A vs B folio differences.

Tests (1,000x block/folio permutations each):
  1. All peeled stems (Exp881 baseline)
  2. Drop Top-20 global stems (content stems)
  3. Drop Top-50 global stems (strictly rare/medium content stems)
  4. Strictly within-Currier-A Pharma blocks ONLY (eliminating A/B dialect)
Zero historical plaintext words are claimed.
"""
import json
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


def run_exp884() -> dict:
    print("=== Exp884 ([Hole L2-1 Resolution]): Pharma Stem Overlap — Rare Content vs Dialect Artifact ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def get_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(get_stem(w) for w in all_ws)
    top20 = {s for s, _ in stem_freq.most_common(20)}
    top50 = {s for s, _ in stem_freq.most_common(50)}

    pharma_by_fol = defaultdict(list)
    fol_lang = {}
    for r in lines:
        if r.section == "P" and r.tokens:
            lc = re.sub(r"^[@+*=~&]+", "", r.locus_type)
            pharma_by_fol[r.folio].append((r.locus_class, lc, [t.word for t in r.tokens]))
            if r.language in ("A", "B"):
                fol_lang[r.folio] = r.language

    blocks = []
    folios = []
    for fol, seq in sorted(pharma_by_fol.items()):
        lang = fol_lang.get(fol, "A")
        cur_l, cur_p, fol_l, fol_p = [], [], [], []
        in_p = False
        for cls, lc, ws in seq:
            if cls == "L" and lc in ("Lf", "Lc"):
                if in_p and cur_l and cur_p:
                    blocks.append((fol, lang, cur_l, cur_p))
                    cur_l, cur_p, in_p = [], [], False
                cur_l.extend(ws)
                fol_l.extend(ws)
            elif cls == "P":
                in_p = True
                cur_p.extend(ws)
                fol_p.extend(ws)
        if cur_l and cur_p:
            blocks.append((fol, lang, cur_l, cur_p))
        if fol_l and fol_p:
            folios.append((fol, lang, fol_l, fol_p))

    def eval_stem_pairs(pairs, drop_set: set[str], rng: np.random.Generator, n_perm: int = 1000) -> dict:
        lab_l, prs_s = [], []
        for _, _, labs, prs in pairs:
            ls = [get_stem(w) for w in labs if get_stem(w) not in drop_set]
            ps = {get_stem(w) for w in prs if get_stem(w) not in drop_set}
            lab_l.append(ls)
            prs_s.append(ps)

        def score(perm):
            h = t = 0
            for i, pj in enumerate(perm):
                pset = prs_s[pj]
                for st in lab_l[i]:
                    t += 1
                    if st in pset:
                        h += 1
            return 100.0 * h / max(t, 1), t

        n = len(pairs)
        obs, n_tok = score(list(range(n)))
        nulls = [score(rng.permutation(n).tolist())[0] for _ in range(n_perm)]
        mu = float(np.mean(nulls))
        sd = max(float(np.std(nulls)), 1e-6)
        z = (obs - mu) / sd
        p = (sum(1 for v in nulls if v >= obs) + 1) / (n_perm + 1)
        return {
            "n_label_tokens": n_tok,
            "obs_pct": round(obs, 2),
            "null_pct": round(mu, 2),
            "excess_pp": round(obs - mu, 2),
            "z": round(z, 2),
            "p": round(p, 5),
        }

    rng = np.random.default_rng(884)
    blocks_a = [b for b in blocks if b[1] == "A"]
    folios_a = [f for f in folios if f[1] == "A"]

    configs = [
        ("01_All_Stems", blocks, folios, set()),
        ("02_Drop_Top20_Content", blocks, folios, top20),
        ("03_Drop_Top50_Rare", blocks, folios, top50),
        ("04_CurA_Only_AllStems", blocks_a, folios_a, set()),
        ("05_CurA_Only_DropTop20", blocks_a, folios_a, top20),
        ("06_CurA_Only_DropTop50", blocks_a, folios_a, top50),
    ]

    results = {}
    for name, blks, fols, dset in configs:
        sb = eval_stem_pairs(blks, dset, rng, n_perm=1000)
        sf = eval_stem_pairs(fols, dset, rng, n_perm=1000)
        results[name] = {"same_block": sb, "same_folio": sf}
        print(
            f"  [{name:22s}] Blk(n={sb['n_label_tokens']:3d}): {sb['obs_pct']:5.2f}% vs {sb['null_pct']:5.2f}% "
            f"({sb['excess_pp']:+5.2f}pp, z={sb['z']:+5.2f}, p={sb['p']:.4f}) | "
            f"Fol: {sf['obs_pct']:5.2f}% vs {sf['null_pct']:5.2f}% ({sf['excess_pp']:+5.2f}pp, p={sf['p']:.4f})"
        )

    out = {
        "experiment": "Exp884_Pharma_Stem_Overlap_Rare_Content_vs_Common_Dialect_Dissection",
        "n_blocks_all": len(blocks),
        "n_blocks_curA": len(blocks_a),
        "results": results,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp884_pharma_stem_overlap_rare_content_vs_common_dialect_dissection.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp884()
