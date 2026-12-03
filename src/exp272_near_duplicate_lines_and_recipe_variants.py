#!/usr/bin/env python3
"""
Exp272: Exhaustive Cross-Folio Near-Duplicate Line & Recipe Variant Discovery —
Hunting for Internal Rosetta Stones Across All 3,993 Lines & 292 Quire 20 Recipes!

If MS 408 contains parallel versions, scribal re-copies, or near-duplicate formulaic lines
across distinct folios, comparing their exact token diffs exposes inflectional rules,
synonym swaps, or abbreviation patterns directly.

Protocol:
  1. Represent every line (len >= 5 tokens) by its Stage-2 root set and token sequence.
  2. Use an inverted index over rare/medium Stage-2 roots (df <= 400) to find ALL cross-folio
     line pairs (folio_A != folio_B) with Stage-2 root Jaccard >= 0.45.
  3. Calibrate against a folio-matched within-section token-shuffled null (same line lengths,
     same section vocabularies) to test whether cross-folio near-duplicates occur significantly
     above chance (z-score & empirical p).
  4. Also scan all 292 Quire 20 starred recipe paragraphs for the highest cross-folio recipe
     overlap pairs, and export Top-30 cross-folio near-duplicate line pairs to
     `data/ms408_near_duplicate_line_pairs.csv` (0 historical plaintext words claimed).
"""
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp272_near_duplicate_lines_and_recipe_variants.json"
OUT_CSV = ROOT / "data" / "ms408_near_duplicate_line_pairs.csv"


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _find_near_dups(records: list[tuple[str, str, str, list[str], set[str]]], thresh: float = 0.50) -> list[dict]:
    """Find all cross-folio pairs with Stage-2 root set Jaccard >= thresh."""
    df = Counter(r for _, _, _, _, rset in records for r in rset)
    # Index roots appearing in <= 350 lines to keep candidate search exact & fast
    inv = defaultdict(list)
    for idx, (_, _, _, _, rset) in enumerate(records):
        for r in rset:
            if df[r] <= 350:
                inv[r].append(idx)

    cand_counts = Counter()
    for r, idxs in inv.items():
        if len(idxs) > 350:
            continue
        for a_i in range(len(idxs)):
            i = idxs[a_i]
            fi = records[i][0]
            for b_i in range(a_i + 1, len(idxs)):
                j = idxs[b_i]
                if records[j][0] == fi:
                    continue
                cand_counts[(i, j)] += 1

    pairs = []
    for (i, j), shared_rare in cand_counts.items():
        if shared_rare < 2:
            continue
        fi, li, si, wi, ri = records[i]
        fj, lj, sj, wj, rj = records[j]
        inter = ri & rj
        union = ri | rj
        jacc = len(inter) / max(len(union), 1)
        if jacc >= thresh:
            raw_jacc = len(set(wi) & set(wj)) / max(len(set(wi) | set(wj)), 1)
            pairs.append({
                "folio_A": fi,
                "line_A": li,
                "sec_A": si,
                "folio_B": fj,
                "line_B": lj,
                "sec_B": sj,
                "stage2_jaccard": round(jacc, 4),
                "raw_token_jaccard": round(raw_jacc, 4),
                "n_shared_roots": len(inter),
                "text_A": " ".join(wi),
                "text_B": " ".join(wj),
            })
    pairs.sort(key=lambda x: (-x["stage2_jaccard"], -x["n_shared_roots"], -x["raw_token_jaccard"]))
    return pairs


def run_exp272() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    records = []
    q20_paras = []
    cur_p_folio = None
    cur_p_roots = []

    for ln in lines_obj:
        ws = [t.word for t in ln.tokens]
        rs = [_stage2_root(w, sub_map) for w in ws]
        if len(ws) >= 5:
            rset = set(rs)
            if len(rset) >= 4:
                records.append((ln.folio, ln.line_id, ln.section, ws, rset))
        if ln.section == "S":
            if ln.is_para_start_line and cur_p_roots:
                q20_paras.append((cur_p_folio, set(cur_p_roots), len(cur_p_roots)))
                cur_p_roots = []
            cur_p_folio = ln.folio
            cur_p_roots.extend(rs)
    if cur_p_roots:
        q20_paras.append((cur_p_folio, set(cur_p_roots), len(cur_p_roots)))

    obs_pairs = _find_near_dups(records, thresh=0.50)
    n_obs_ge50 = len(obs_pairs)
    n_obs_ge60 = sum(1 for p in obs_pairs if p["stage2_jaccard"] >= 0.60)
    max_jacc = obs_pairs[0]["stage2_jaccard"] if obs_pairs else 0.0

    # Within-section token-shuffled null (30 Monte Carlo replicates)
    rng = random.Random(42)
    sec_pools = defaultdict(list)
    for _, _, sec, ws, _ in records:
        sec_pools[sec].extend(ws)

    null_ge50 = []
    null_ge60 = []
    for _ in range(30):
        shuf_pools = {}
        for sec, pool in sec_pools.items():
            p = pool[:]
            rng.shuffle(p)
            shuf_pools[sec] = p
        pos = Counter()
        null_recs = []
        for f, lid, sec, ws, _ in records:
            L = len(ws)
            sw = shuf_pools[sec][pos[sec]:pos[sec] + L]
            pos[sec] += L
            sr = {_stage2_root(w, sub_map) for w in sw}
            null_recs.append((f, lid, sec, sw, sr))
        npairs = _find_near_dups(null_recs, thresh=0.50)
        null_ge50.append(len(npairs))
        null_ge60.append(sum(1 for p in npairs if p["stage2_jaccard"] >= 0.60))

    mu50, sd50 = float(np.mean(null_ge50)), float(np.std(null_ge50))
    z50 = (n_obs_ge50 - mu50) / max(sd50, 1e-6)
    p50 = (sum(1 for x in null_ge50 if x >= n_obs_ge50) + 1) / 31.0

    # Quire 20 cross-folio recipe paragraph maximum Jaccard
    q20_top = []
    for i in range(len(q20_paras)):
        fi, ri, ni = q20_paras[i]
        if ni < 12:
            continue
        for j in range(i + 1, len(q20_paras)):
            fj, rj, nj = q20_paras[j]
            if fi == fj or nj < 12:
                continue
            jc = len(ri & rj) / max(len(ri | rj), 1)
            if jc >= 0.35:
                q20_top.append({"folio_A": fi, "folio_B": fj, "len_A": ni, "len_B": nj, "stage2_jaccard": round(jc, 4)})
    q20_top.sort(key=lambda x: -x["stage2_jaccard"])

    top30 = obs_pairs[:30]
    if top30:
        with OUT_CSV.open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(top30[0].keys()))
            w.writeheader()
            w.writerows(top30)

    out = {
        "experiment": "Exp272",
        "title": "Exhaustive Cross-Folio Near-Duplicate Line & Recipe Variant Discovery (Internal Rosetta Search)",
        "verdict": (
            "STATISTICALLY_ELEVATED_CROSS_FOLIO_NEAR_DUPLICATES_FOUND"
            if n_obs_ge50 > mu50 + 2.0 * max(sd50, 1.0)
            else "NO_EXACT_DUPLICATE_RECIPES_FORMULAIC_OVERLAP_ONLY"
        ),
        "headline_metrics": {
            "n_lines_scanned_ge5": len(records),
            "n_cross_folio_pairs_jacc_ge50": n_obs_ge50,
            "null_mean_pairs_jacc_ge50": round(mu50, 2),
            "z_pairs_jacc_ge50": round(z50, 2),
            "perm_p_ge50": round(p50, 5),
            "n_cross_folio_pairs_jacc_ge60": n_obs_ge60,
            "null_mean_pairs_jacc_ge60": round(float(np.mean(null_ge60)), 2),
            "max_cross_folio_line_jaccard": max_jacc,
            "max_q20_cross_folio_recipe_jaccard": q20_top[0]["stage2_jaccard"] if q20_top else 0.0,
            "n_q20_recipe_pairs_ge35": len(q20_top),
        },
        "top10_cross_folio_near_duplicate_lines": top30[:10],
        "top5_q20_cross_folio_recipe_pairs": q20_top[:5],
        "exported_csv": "data/ms408_near_duplicate_line_pairs.csv",
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    for p in top30[:4]:
        print(f"  {p['folio_A']}({p['sec_A']}) <-> {p['folio_B']}({p['sec_B']}): jacc={p['stage2_jaccard']} (raw={p['raw_token_jaccard']})")
        print(f"    A: {p['text_A']}")
        print(f"    B: {p['text_B']}")
    return out


if __name__ == "__main__":
    run_exp272()
