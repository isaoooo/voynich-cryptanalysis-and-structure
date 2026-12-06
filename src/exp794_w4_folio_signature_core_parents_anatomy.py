#!/usr/bin/env python3
"""
Exp794 (Solid 1): Dissecting MS 408's W4 Folio-Signature Core Parents
— Which Sections & Which Ranks 31..100 Stems Drive the 2.00x Top-1 Jump?
========================================================================
Exp793 showed that ALL zero-meaning folio-bag mutation models (Hoax8-11)
failed W4: MS 408's r=0->2 reverse-collapse DOUBLED blind Odd->Even Top-1
folio retrieval (2.66% -> 5.32%, 2.00x), whereas Hoax11 stayed flat (1.02x).

Here we dissect the exact carriers of W4 inside MS 408:
  1. Section-by-section breakdown of blind Odd->Even Top-1 hits at r=0 vs r=2.
  2. Within-Section Odd->Even Top-3 TF-IDF Signature Parent Match Rate (500x
     within-section folio shuffle): Do individual folios carry 1-3 dominant
     "signature core parents" that persist across Odd & Even lines?
  3. Identify the Top-15 Ranks 31..100 Signature Core Parents (highest
     within-section folio specificity) and test their overlap with physical
     diagram labels (@Lf, @Lz, @Lt, @Ln, @Ls, @Lc).
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev


def run_exp794() -> dict:
    print("=== Exp794 (Solid 1): Dissecting MS 408's W4 Folio-Signature Core Parents ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    fol_lines = defaultdict(list)
    fol_sec = {}
    label_stems = Counter()
    for r in lines:
        if not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        if r.locus_class == "P" and sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
            fol_sec[r.folio] = sec
            fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])
        elif r.locus_class == "L":
            for t in r.tokens:
                label_stems[ms_split(t.word)[0]] += 1

    valid_fols = [f for f in sorted(fol_lines.keys()) if len(fol_lines[f]) >= 6 and sum(len(l) for l in fol_lines[f]) >= 40]
    all_cnt = Counter(w for f in valid_fols for ln in fol_lines[f] for w in ln if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = sorted(top100 - top30)
    r31_set = set(r31_100)

    # Precompute Lev==1 and Lev==2 parent maps
    p1_map, p2_map = {}, {}
    for s in all_cnt:
        if s in top100 or len(s) < 3:
            continue
        ps1 = [t for t in r31_100 if lev(s, t) == 1]
        if ps1:
            p1_map[s] = ps1
        else:
            ps2 = [t for t in r31_100 if lev(s, t) == 2]
            if ps2:
                p2_map[s] = ps2

    def collapse_half(ws: list[str], radius: int) -> list[str]:
        if radius == 0:
            return ws
        active = {w for w in ws if w in r31_set}
        out = []
        for w in ws:
            if w in p1_map:
                ps = [p for p in p1_map[w] if p in active]
                if ps:
                    out.append(max(ps, key=lambda x: all_cnt[x]))
                    continue
            if radius >= 2 and w in p2_map:
                ps = [p for p in p2_map[w] if p in active]
                if ps:
                    out.append(max(ps, key=lambda x: all_cnt[x]))
                    continue
            out.append(w)
        return out

    # 1. Section-by-section Top-1 retrieval at r=0 vs r=2 (exact Exp777 zero-leakage protocol)
    sec_top1 = {sec: {"n": 0, "r0_hits": 0, "r2_hits": 0} for sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars")}
    odd_r2_cnts, even_r2_cnts = [], []

    for rad in (0, 2):
        oc_list, ec_list = [], []
        for f in valid_fols:
            lns = fol_lines[f]
            ow = [w for li, ln in enumerate(lns) if li % 2 == 0 for w in ln if w not in top30 and len(w) >= 3]
            ew = [w for li, ln in enumerate(lns) if li % 2 == 1 for w in ln if w not in top30 and len(w) >= 3]
            oc = Counter(collapse_half(ow, rad))
            ec = Counter(collapse_half(ew, rad))
            oc_list.append(oc)
            ec_list.append(ec)
            if rad == 2:
                odd_r2_cnts.append(oc)
                even_r2_cnts.append(ec)

        # Build TF-IDF-free cosine matrix (exact Exp775/777 metric)
        vocab = sorted({w for c in oc_list + ec_list for w in c})
        v2i = {w: i for i, w in enumerate(vocab)}
        O = np.zeros((len(valid_fols), len(vocab)))
        E = np.zeros((len(valid_fols), len(vocab)))
        for i, (oc, ec) in enumerate(zip(oc_list, ec_list)):
            for w, v in oc.items():
                O[i, v2i[w]] = v
            for w, v in ec.items():
                E[i, v2i[w]] = v
        O /= np.maximum(np.linalg.norm(O, axis=1, keepdims=True), 1e-9)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        sim = O @ E.T
        for i, f in enumerate(valid_fols):
            sec = fol_sec[f]
            if rad == 0:
                sec_top1[sec]["n"] += 1
            if int(np.argmax(sim[i])) == i:
                sec_top1[sec][f"r{rad}_hits"] += 1

    print("  --- 1. Blind Odd->Even Top-1 Hits by Section (r=0 -> r=2) ---")
    for sec, v in sec_top1.items():
        print(f"    {sec:8s} (n={v['n']:2d}): r0={v['r0_hits']:2d} ({100*v['r0_hits']/v['n']:4.1f}%) -> r2={v['r2_hits']:2d} ({100*v['r2_hits']/v['n']:4.1f}%)")

    # 2. Within-Section Odd->Even Top-3 TF-IDF Signature Parent Persistence (500x shuffle)
    # Compute IDF of each r31_100 parent within each section on full r2 counts
    sec_fols_idx = defaultdict(list)
    for i, f in enumerate(valid_fols):
        sec_fols_idx[fol_sec[f]].append(i)

    sec_idf = {}
    for sec, idxs in sec_fols_idx.items():
        N = len(idxs)
        idf = {}
        for p in r31_100:
            df = sum(1 for i in idxs if odd_r2_cnts[i][p] + even_r2_cnts[i][p] > 0)
            idf[p] = float(np.log((N + 1.0) / (df + 1.0)) + 1.0)
        sec_idf[sec] = idf

    def topk_sig(cnt: Counter, sec: str, k: int = 3) -> set[str]:
        scored = [(cnt[p] * sec_idf[sec][p], p) for p in r31_100 if cnt[p] > 0]
        scored.sort(reverse=True)
        return {p for _, p in scored[:k]}

    odd_sigs = [topk_sig(odd_r2_cnts[i], fol_sec[valid_fols[i]], k=3) for i in range(len(valid_fols))]
    even_sigs = [topk_sig(even_r2_cnts[i], fol_sec[valid_fols[i]], k=3) for i in range(len(valid_fols))]

    def sig_overlap(perm: list[int]) -> float:
        ov = tot = 0
        for i in range(len(valid_fols)):
            if odd_sigs[i] and even_sigs[perm[i]]:
                tot += 1
                if odd_sigs[i] & even_sigs[perm[i]]:
                    ov += 1
        return 100.0 * ov / max(tot, 1)

    obs_sig = sig_overlap(list(range(len(valid_fols))))
    rng = np.random.default_rng(794)
    n_perm = 500
    nulls = []
    for _ in range(n_perm):
        pm = list(range(len(valid_fols)))
        for idxs in sec_fols_idx.values():
            sh = list(idxs)
            rng.shuffle(sh)
            for a, b in zip(idxs, sh):
                pm[a] = b
        nulls.append(sig_overlap(pm))
    nulls = np.array(nulls)
    sig_z = float((obs_sig - nulls.mean()) / max(nulls.std(ddof=1), 1e-9))
    sig_p = float((np.sum(nulls >= obs_sig) + 1) / (n_perm + 1))

    # Per-section signature persistence
    sec_sig = {}
    for sec, idxs in sec_fols_idx.items():
        obs_s = 100.0 * sum(1 for i in idxs if odd_sigs[i] & even_sigs[i]) / max(len(idxs), 1)
        ns = []
        for _ in range(200):
            sh = list(idxs)
            rng.shuffle(sh)
            ns.append(100.0 * sum(1 for a, b in zip(idxs, sh) if odd_sigs[a] & even_sigs[b]) / max(len(idxs), 1))
        nm = float(np.mean(ns))
        sec_sig[sec] = {"obs_pct": round(obs_s, 1), "null_pct": round(nm, 1), "excess_pp": round(obs_s - nm, 1)}

    print(f"  --- 2. Within-Section Odd->Even Top-3 Signature Parent Match (n={len(valid_fols)}) ---")
    print(f"    ALL MS 408: Obs={obs_sig:.1f}% vs Shuf={nulls.mean():.1f}% (delta={obs_sig-nulls.mean():+.1f}pp, z={sig_z:+.2f}, p={sig_p:.4f})")
    for sec, v in sec_sig.items():
        print(f"    {sec:8s}: Obs={v['obs_pct']:4.1f}% vs Shuf={v['null_pct']:4.1f}% ({v['excess_pp']:+5.1f}pp)")

    # 3. Rank the 70 R31..100 parents by Odd->Even folio-signature persistence (how many folios where p is in BOTH Odd & Even Top-3!)
    parent_hits = Counter()
    parent_sec_hits = defaultdict(Counter)
    for i, f in enumerate(valid_fols):
        for p in (odd_sigs[i] & even_sigs[i]):
            parent_hits[p] += 1
            parent_sec_hits[p][fol_sec[f]] += 1

    top15 = []
    for p, cnt in parent_hits.most_common(15):
        dom_sec = parent_sec_hits[p].most_common(1)[0][0]
        top15.append({
            "stem": p,
            "oe_sig_folios": cnt,
            "dom_section": dom_sec,
            "total_prose_cnt": all_cnt[p],
            "in_diagram_labels_cnt": label_stems[p],
        })
    n_top15_in_labels = sum(1 for x in top15 if x["in_diagram_labels_cnt"] > 0)
    print(f"  --- 3. Top-15 Folio-Signature Core Parents ({n_top15_in_labels}/15 also appear in Diagram Labels!) ---")
    for x in top15[:10]:
        print(f"    {x['stem']:8s}: O&E_Top3={x['oe_sig_folios']:2d} fols ({x['dom_section']:8s}) | prose={x['total_prose_cnt']:3d} | labels={x['in_diagram_labels_cnt']:2d}")

    res = {
        "experiment": "Exp794_W4_Folio_Signature_Core_Parents_Anatomy",
        "section_top1_r0_vs_r2": sec_top1,
        "within_section_top3_sig_match": {
            "obs_pct": round(obs_sig, 2),
            "null_pct": round(float(nulls.mean()), 2),
            "excess_pp": round(obs_sig - float(nulls.mean()), 2),
            "z_score": round(sig_z, 2),
            "perm_p": round(sig_p, 4),
            "by_section": sec_sig,
        },
        "top15_signature_parents": top15,
        "top15_in_diagram_labels": n_top15_in_labels,
    }
    out_p = ROOT / "results/exp794_w4_folio_signature_core_parents_anatomy.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp794()
