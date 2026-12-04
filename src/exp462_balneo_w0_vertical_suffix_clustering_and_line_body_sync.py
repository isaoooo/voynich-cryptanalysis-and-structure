#!/usr/bin/env python3
"""
Exp462: Dissecting Balneo's Vertical w0 Suffix Repetition (1.28x, p=0.001) —
Which Suffixes Cluster Vertically, Is It Paragraph-Driven, and Does w0 Suffix
Track the Rest of the Line (w2..wLast)?

Tests on Balneo (Scribe 2, f75r-f84v, body lines):
  1. Per-suffix vertical lag-1 repetition rate (S:edy, S:ey, S:ol, S:aiin, S:al, S:ar, S:none)
     vs 1000x within-folio shuffle.
  2. Strictly Within-Paragraph vs Folio-Wide check (does w0 suffix repeat inside paragraphs
     OR only across paragraph boundaries on the same folio?).
  3. Within-folio coupling I(w0_suffix ; w2..wLast_suffix) vs 1000x within-folio shuffle:
     Unlike w0's prefix (which was 100% decoupled in Exp457!), does w0's SUFFIX sync with
     the line's interior suffix distribution?
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp462_balneo_w0_vertical_suffix_clustering_and_line_body_sync.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _mi_bits(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    cx = Counter(x for x, _ in pairs)
    cy = Counter(y for _, y in pairs)
    cxy = Counter(pairs)
    mi = 0.0
    for (x, y), c in cxy.items():
        p_xy = c / n
        mi += p_xy * math.log2(p_xy / ((cx[x] / n) * (cy[y] / n)))
    return float(mi)


def _eval_grp_repeat(grps: list[list[str]], seed: int) -> dict:
    gs = [g for g in grps if len(g) >= 3]

    def _rate(seqs):
        tot = hit = 0
        for g in seqs:
            for i in range(len(g) - 1):
                tot += 1
                if g[i] == g[i + 1]:
                    hit += 1
        return hit / max(tot, 1), tot

    obs, n_pairs = _rate(gs)
    rng = random.Random(seed)
    nulls = []
    for _ in range(1000):
        sh = []
        for g in gs:
            g2 = list(g)
            rng.shuffle(g2)
            sh.append(g2)
        nulls.append(_rate(sh)[0])
    nm = float(np.mean(nulls))
    p_gt = (1 + sum(x >= obs - 1e-12 for x in nulls)) / 1001.0
    return {
        "n_groups": len(gs),
        "n_pairs": n_pairs,
        "obs_pct": round(obs * 100.0, 2),
        "null_pct": round(nm * 100.0, 2),
        "ratio": round(obs / max(nm, 1e-9), 3),
        "perm_p_gt": round(float(p_gt), 4),
    }


def run_exp462() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    bal_folios = defaultdict(list)  # folio -> list of (w0_suf, rest_sufs)
    bal_paras = []
    cur_p = []
    last_f = None

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        if not (75 <= fn <= 84 and str(ln.hand) == "2"):
            continue
        s0 = _extract_5slots(ws[0], sub_map)[4]
        rest_s = [_extract_5slots(w, sub_map)[4] for w in ws[2:]]
        if not ln.is_para_start_line:
            bal_folios[ln.folio].append((s0, rest_s))
        if ln.folio != last_f or ln.is_para_start_line:
            if len(cur_p) >= 3:
                bal_paras.append(cur_p)
            cur_p = [] if ln.is_para_start_line else [s0]
            last_f = ln.folio
        else:
            cur_p.append(s0)
    if len(cur_p) >= 3:
        bal_paras.append(cur_p)

    folio_s_seqs = [[x[0] for x in rows] for _, rows in sorted(bal_folios.items())]

    # 1. Per-suffix vertical lag-1 repeat rate (folio-wide)
    all_s_counts = Counter(s for g in folio_s_seqs for s in g)
    top_sufs = [s for s, c in all_s_counts.most_common(8) if c >= 15]

    def _per_suf(seqs):
        out = {}
        for s in top_sufs:
            tot = hit = 0
            for g in seqs:
                for i in range(len(g) - 1):
                    if g[i] == s:
                        tot += 1
                        if g[i + 1] == s:
                            hit += 1
            out[s] = (hit / max(tot, 1), tot)
        return out

    obs_ps = _per_suf(folio_s_seqs)
    rng = random.Random(4621)
    null_ps = {s: [] for s in top_sufs}
    for _ in range(1000):
        sh = []
        for g in folio_s_seqs:
            g2 = list(g)
            rng.shuffle(g2)
            sh.append(g2)
        nps = _per_suf(sh)
        for s in top_sufs:
            null_ps[s].append(nps[s][0])

    per_suffix_out = {}
    for s in top_sufs:
        ov, nt = obs_ps[s]
        arr = np.array(null_ps[s])
        nm = float(np.mean(arr))
        p_gt = (1 + sum(x >= ov - 1e-12 for x in arr)) / 1001.0
        per_suffix_out[s] = {
            "n_occ": nt,
            "obs_pct": round(ov * 100.0, 2),
            "null_pct": round(nm * 100.0, 2),
            "ratio": round(ov / max(nm, 1e-9), 3),
            "perm_p_gt": round(float(p_gt), 4),
        }

    # 2. Folio-wide vs Within-Paragraph repeat
    folio_wide_rep = _eval_grp_repeat(folio_s_seqs, seed=4622)
    within_para_rep = _eval_grp_repeat(bal_paras, seed=4623)

    # 3. Within-folio I(w0_suffix ; w2..wLast_suffix)
    def _w0_body_mi(f_dict):
        pairs = []
        same_hits = tot = 0
        for rows in f_dict.values():
            for s0, rs in rows:
                for r in rs:
                    pairs.append((s0, r))
                    tot += 1
                    if s0 == r:
                        same_hits += 1
        return _mi_bits(pairs), same_hits / max(tot, 1)

    obs_mi, obs_match = _w0_body_mi(bal_folios)
    rng_b = random.Random(4624)
    null_mis, null_matches = [], []
    for _ in range(1000):
        f_sh = {}
        for f, rows in bal_folios.items():
            s0s = [r[0] for r in rows]
            rng_b.shuffle(s0s)
            f_sh[f] = [(s0s[i], rows[i][1]) for i in range(len(rows))]
        m, mt = _w0_body_mi(f_sh)
        null_mis.append(m)
        null_matches.append(mt)

    result = {
        "experiment": "Exp462",
        "folio_wide_w0_suffix_repeat": folio_wide_rep,
        "within_paragraph_w0_suffix_repeat": within_para_rep,
        "per_suffix_vertical_repeat": per_suffix_out,
        "w0_suffix_to_line_interior_w2plus_sync": {
            "obs_MI_bits": round(obs_mi, 5),
            "within_folio_null_MI_bits": round(float(np.mean(null_mis)), 5),
            "excess_MI_bits": round(obs_mi - float(np.mean(null_mis)), 5),
            "perm_p_MI_gt": round(float((1 + sum(x >= obs_mi - 1e-12 for x in null_mis)) / 1001.0), 4),
            "obs_exact_suffix_match_pct": round(obs_match * 100.0, 2),
            "within_folio_null_match_pct": round(float(np.mean(null_matches)) * 100.0, 2),
            "perm_p_match_gt": round(float((1 + sum(x >= obs_match - 1e-12 for x in null_matches)) / 1001.0), 4),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp462 (Balneo w0 Vertical Suffix Clustering & Line-Interior Sync) saved to {OUT_JSON}")
    print(f"  Folio-wide repeat:   {folio_wide_rep['obs_pct']}% vs {folio_wide_rep['null_pct']}% ({folio_wide_rep['ratio']}x, p={folio_wide_rep['perm_p_gt']})")
    print(f"  Within-para repeat:  {within_para_rep['obs_pct']}% vs {within_para_rep['null_pct']}% ({within_para_rep['ratio']}x, p={within_para_rep['perm_p_gt']})")
    print("  Per-suffix vertical repeat:")
    for s, d in per_suffix_out.items():
        print(f"    {s:8s}: {d['obs_pct']:5.2f}% vs {d['null_pct']:5.2f}% ({d['ratio']:.2f}x, p_gt={d['perm_p_gt']:.4f}, n={d['n_occ']})")
    sy = result["w0_suffix_to_line_interior_w2plus_sync"]
    print(f"  w0_suffix -> w2..wLast sync: excess_MI={sy['excess_MI_bits']:+.5f}b (p={sy['perm_p_MI_gt']:.4f}) | exact match={sy['obs_exact_suffix_match_pct']}% vs {sy['within_folio_null_match_pct']}% (p={sy['perm_p_match_gt']:.4f})")
    return result


if __name__ == "__main__":
    run_exp462()
