#!/usr/bin/env python3
"""
Exp447: Gallows-Stripped Herbal-A P0_w0 Paragraph Titles — Do Stripped `p/f -> t/k/base`
Title Roots Reappear on the Same Plant Page, in Pharma Lf, and in Q20 Recipes?

Exp444 proved that 46.0% of Herbal-A P0_w0 paragraph-opening words are global hapaxes and
40.2% carry tall p/f gallows (OR=155.5), yet their Lev<=1 variants echo on the same page
(32.8% vs 26.4%, p=0.0070).
Tests the exact gallows-substitution rule (replacing initial/internal `p`->`t` or `k`, `f`->`t` or `k`,
or stripping `p`/`f` to `ch`/`sh`/`""`):
  1. What % of p/f-bearing P0_w0 global hapaxes collapse to an ATTESTED non-initial word in MS 408?
  2. Do those collapsed base forms reappear on the SAME Herbal-A folio significantly above
     1,000x cross-folio permutation?
  3. How many collapsed P0_w0 plant-title roots ALSO appear verbatim in Pharma Lf (f88r-f102v)
     and Q20 Recipes (f103r-f116r)?
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp447_herbalA_p0_gallows_stripped_plant_title_roots.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _collapse_candidates(w: str) -> set[str]:
    """Generate minimal gallows-allomorph collapse candidates by replacing p/f with t/k/ch/sh/empty."""
    cands = set()
    for g in ("p", "f"):
        if g in w:
            for rep in ("t", "k", "ch", "sh", ""):
                w2 = w.replace(g, rep, 1)
                if len(w2) >= 2 and w2 != w:
                    cands.add(w2)
    return cands


def run_exp447() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    global_cnt = Counter()
    non_p0_cnt = Counter()
    lf_set, q20_set = set(), set()
    folio_p0_pf = defaultdict(list)
    folio_body = defaultdict(set)

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        for idx, w in enumerate(ws):
            global_cnt[w] += 1
            if not (ln.is_para_start_line and idx == 0):
                non_p0_cnt[w] += 1
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif 103 <= fn <= 116 and "P" in lt:
            q20_set.update(ws)
        if ln.section == "H" and "P" in lt and str(ln.language) == "A" and len(ws) >= 4:
            if ln.is_para_start_line and ("p" in ws[0] or "f" in ws[0]):
                folio_p0_pf[ln.folio].append(ws[0])
            folio_body[ln.folio].update(ws[1:])

    all_p0_pf = [(f, w) for f, ws in sorted(folio_p0_pf.items()) for w in ws]
    hapax_p0_pf = [(f, w) for f, w in all_p0_pf if global_cnt[w] == 1]

    # 1. Collapse rate of p/f P0_w0 hapaxes to attested non-P0 words (freq >= 2)
    collapsed_records = []
    n_coll_hap = 0
    for f, w in hapax_p0_pf:
        cands = [c for c in _collapse_candidates(w) if non_p0_cnt[c] >= 2]
        if cands:
            n_coll_hap += 1
            best = max(cands, key=lambda c: non_p0_cnt[c])
            collapsed_records.append({
                "folio": f,
                "p0_word": w,
                "best_collapsed_base": best,
                "base_non_p0_cnt": int(non_p0_cnt[best]),
                "in_same_folio_body": best in folio_body[f],
                "in_pharma_Lf": best in lf_set,
                "in_q20_recipes": best in q20_set,
            })

    # 2. Same-folio match rate of collapsed candidates vs 1,000x cross-folio permutation
    f_list = sorted(f for f in folio_p0_pf if len(folio_body[f]) >= 10)
    cand_map = {f: [_collapse_candidates(w) for w in folio_p0_pf[f]] for f in f_list}

    def _same_f_hit(f_order: list[str]) -> float:
        hits = tot = 0
        for f_src, f_tgt in zip(f_list, f_order):
            bset = folio_body[f_tgt]
            for cset in cand_map[f_src]:
                tot += 1
                if cset & bset:
                    hits += 1
        return hits / max(tot, 1)

    obs_hit = _same_f_hit(f_list)
    rng = random.Random(447)
    null_hits = []
    for _ in range(1000):
        f2 = list(f_list)
        rng.shuffle(f2)
        null_hits.append(_same_f_hit(f2))
    perm_p = (1 + sum(x >= obs_hit - 1e-12 for x in null_hits)) / 1001.0

    # 3. 3-section bridge candidates (P0_w0 collapsed -> same-folio + Pharma Lf + Q20)
    in_lf = [r for r in collapsed_records if r["in_pharma_Lf"]]
    in_all3 = [r for r in collapsed_records if r["in_same_folio_body"] and r["in_pharma_Lf"] and r["in_q20_recipes"]]

    result = {
        "experiment": "Exp447",
        "n_p0_pf_words_herbalA": len(all_p0_pf),
        "n_p0_pf_global_hapaxes": len(hapax_p0_pf),
        "hapax_collapse_to_attested_ge2_pct": round(n_coll_hap / max(len(hapax_p0_pf), 1) * 100.0, 2),
        "same_folio_collapsed_echo_test": {
            "n_folios": len(f_list),
            "obs_same_folio_hit_pct": round(obs_hit * 100.0, 2),
            "null_cross_folio_hit_pct": round(float(np.mean(null_hits)) * 100.0, 2),
            "lift_ratio": round(obs_hit / max(float(np.mean(null_hits)), 1e-9), 3),
            "perm_p_gt": round(float(perm_p), 4),
        },
        "n_collapsed_in_pharma_Lf": len(in_lf),
        "n_collapsed_in_all3_sameFolio_Lf_Q20": len(in_all3),
        "top_collapsed_examples": sorted(collapsed_records, key=lambda x: (x["in_same_folio_body"], x["in_pharma_Lf"], x["base_non_p0_cnt"]), reverse=True)[:12],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp447 (Gallows-Stripped Herbal-A P0_w0 Title Roots) saved to {OUT_JSON}")
    print(f"  p/f P0_w0 hapaxes: {len(hapax_p0_pf)}/{len(all_p0_pf)} | Collapse to attested (>=2): {result['hapax_collapse_to_attested_ge2_pct']}% ({n_coll_hap}/{len(hapax_p0_pf)})")
    sf = result["same_folio_collapsed_echo_test"]
    print(f"  Same-Folio Collapsed Echo: {sf['obs_same_folio_hit_pct']}% vs null {sf['null_cross_folio_hit_pct']}% ({sf['lift_ratio']}x, perm p={sf['perm_p_gt']:.4f})")
    print(f"  Bridge counts: in Pharma Lf={len(in_lf)} | in ALL 3 (SameFolio+Lf+Q20)={len(in_all3)}")
    for r in result["top_collapsed_examples"][:5]:
        print(f"    {r['folio']:5s}: {r['p0_word']:10s} -> {r['best_collapsed_base']:8s} (sameF={r['in_same_folio_body']}, Lf={r['in_pharma_Lf']}, Q20={r['in_q20_recipes']})")
    return result


if __name__ == "__main__":
    run_exp447()
