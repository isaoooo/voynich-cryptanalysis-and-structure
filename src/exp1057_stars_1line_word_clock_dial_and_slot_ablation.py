#!/usr/bin/env python3
"""
Exp1057 (Layer-4 Pivot — Dissecting Stars' 1-Line-Level Word-Count Clock:
Dial-by-Dial Decomposition & L0 / L_last Structural Line-Slot Ablation):
In Exp1052 Part B, Stars was the ONLY corpus with significant 1-line Lag-2 word-count decay
(All N=1,097 exc=-0.0706, p=6.99e-3; WithinPara N=565 exc=-0.0803, p=0.017), even though
Stars' paragraph-level Lag-2 word-count clock is completely NULL (N=242, p=0.301).

Here we decompose Stars' 1-line Lag-2 word-count clock along TWO orthogonal axes (1,000x
within-paragraph / within-folio line-order permutation calibration):
  1. Dial-by-Dial: L18 (Left-18 Prefixes), T50 (Top-50 Stems), R18 (Right-18 Suffixes), C86
  2. Structural Line-Slot Ablation:
     - All_Folio_Lines     (baseline)
     - WithinPara_All      (triples inside same paragraph, including L0 and L_last)
     - WithinPara_No_Llast (excluding short paragraph-final lines L_last!)
     - WithinPara_PureBody (excluding BOTH L0 AND L_last — strictly interior body lines!)
This isolates whether the 1-line clock is a genuine Left-18 word-count decay inside body
lines OR a layout artifact of short paragraph-final lines (L_last) and headers (L0).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    r, _ = spearmanr(ex, ey)
    return float(r)


def eval_subset(units: list[list[dict]], dial: str, mode: str, n_perm: int = 1000, seed: int = 42) -> dict:
    """
    mode: 'All_Folio', 'WithinPara_All', 'WithinPara_No_Llast', 'WithinPara_PureBody'
    """
    rng = np.random.default_rng(seed)
    filtered = []
    for lns in units:
        if mode == "WithinPara_No_Llast":
            sub = [x for x in lns if x["slot"] != "L_last"]
        elif mode == "WithinPara_PureBody":
            sub = [x for x in lns if x["slot"] not in ("L0", "L_last")]
        else:
            sub = lns
        if len(sub) >= 3:
            filtered.append(sub)

    wp_only = (mode != "All_Folio")

    def calc(blocks):
        s_l2, mt, et = [], [], []
        for sub in blocks:
            for i in range(len(sub) - 2):
                if wp_only:
                    if not (sub[i]["pid"] == sub[i + 1]["pid"] == sub[i + 2]["pid"]):
                        continue
                    if not (sub[i + 1]["li"] == sub[i]["li"] + 1 and sub[i + 2]["li"] == sub[i]["li"] + 2):
                        continue
                s_l2.append(cos_sim(sub[i]["r1"][dial], sub[i + 2]["r1"][dial]))
                mt.append(sub[i + 1]["len"])
                et.append(sub[i]["len"] + sub[i + 2]["len"])
        if len(s_l2) < 15:
            return 0.0, len(s_l2)
        return partial_spearman(np.array(s_l2), np.array(mt), np.array(et)), len(s_l2)

    obs_r, n_p = calc(filtered)
    if n_p < 15:
        return {"n_lag2": n_p, "obs_rho": None, "perm_null_rho": None, "excess_rho": None, "perm_p_less": 1.0}

    null_rs = []
    for _ in range(n_perm):
        shuf = []
        for sub in filtered:
            if wp_only:
                # Permute lines within each paragraph
                by_p = defaultdict(list)
                for idx, x in enumerate(sub):
                    by_p[x["pid"]].append(idx)
                new_sub = list(sub)
                for pid, idxs in by_p.items():
                    if len(idxs) >= 3:
                        p_idxs = rng.permutation(idxs)
                        for dst, src in zip(idxs, p_idxs):
                            # Keep li slot intact so adjacency check matches, swap vector & len
                            new_sub[dst] = {**sub[dst], "r1": sub[src]["r1"], "len": sub[src]["len"]}
                shuf.append(new_sub)
            else:
                perm = rng.permutation(len(sub))
                shuf.append([sub[k] for k in perm])
        r_s, _ = calc(shuf)
        null_rs.append(r_s)
    arr = np.array(null_rs)
    return {
        "n_lag2": n_p,
        "obs_rho": round(obs_r, 4),
        "perm_null_rho": round(float(arr.mean()), 4),
        "excess_rho": round(obs_r - float(arr.mean()), 4),
        "perm_p_less": float(f"{(np.sum(arr <= obs_r) + 1) / (n_perm + 1):.4e}"),
    }


def run_exp1057() -> dict:
    print("=== Exp1057 (Layer-4 Pivot): Stars 1-Line Word-Count Clock — Dial & L0/L_last Ablation ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    def feat_vecs(ws: list[str]) -> dict[str, np.ndarray]:
        vl, vt, vr = np.zeros(18), np.zeros(50), np.zeros(18)
        n = len(ws)
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            vl[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
            vr[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
            st = rem if rem else w
            if st in t50_idx:
                vt[t50_idx[st]] += 1.0 / n
        return {"L18": vl, "T50": vt, "R18": vr, "C86": np.concatenate([vl, vt, vr])}

    fol_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None:
                fol_paras[cur["folio"]].append(cur["lines"])
            cur = {"folio": r.folio, "lines": []}
        cur["lines"].append(ws)
    if cur is not None:
        fol_paras[cur["folio"]].append(cur["lines"])

    # Compute R1 line-position slot deltas across Stars
    slot_vecs = {k: defaultdict(list) for k in ("L18", "T50", "R18", "C86")}
    raw_units = []
    for fol, paras in sorted(fol_paras.items()):
        lns, pid = [], 0
        for pr in paras:
            pid += 1
            m_pr = len(pr)
            for li, lw in enumerate(pr):
                if len(lw) < 4:
                    continue
                slot = "L0" if li == 0 else ("L_last" if li == m_pr - 1 else ("L1" if li == 1 else "L_mid"))
                fv = feat_vecs(lw)
                for k in slot_vecs:
                    slot_vecs[k][slot].append(fv[k])
                lns.append({"pid": pid, "li": li, "slot": slot, "len": len(lw), "fv": fv})
        if len(lns) >= 4:
            raw_units.append(lns)

    g_mu = {k: np.mean([v for vs in slot_vecs[k].values() for v in vs], axis=0) for k in ("L18", "T50", "R18", "C86")}
    slot_delta = {k: {s: np.mean(vs, axis=0) - g_mu[k] for s, vs in slot_vecs[k].items()} for k in ("L18", "T50", "R18", "C86")}

    units = []
    for lns in raw_units:
        u = []
        for x in lns:
            r1 = {k: x["fv"][k] - g_mu[k] - slot_delta[k][x["slot"]] for k in ("L18", "T50", "R18", "C86")}
            u.append({"pid": x["pid"], "li": x["li"], "slot": x["slot"], "len": x["len"], "r1": r1})
        units.append(u)

    modes = ["All_Folio", "WithinPara_All", "WithinPara_No_Llast", "WithinPara_PureBody"]
    dials = ["L18", "T50", "R18", "C86"]
    grid = {}
    for m in modes:
        grid[m] = {}
        row_s = []
        for d in dials:
            res = eval_subset(units, d, m, n_perm=1000, seed=42)
            grid[m][d] = res
            row_s.append(f"{d}: exc={res['excess_rho']:+.4f} (p={res['perm_p_less']:.2e})")
        print(f"  [{m:19s} N={grid[m]['C86']['n_lag2']:4d}] " + " | ".join(row_s))

    out = {
        "experiment": "Exp1057",
        "title": "Stars 1-Line-Level Word-Count Clock Dissection: Dial-by-Dial & L0/L_last Ablation",
        "grid": grid,
    }
    out_path = ROOT / "results/exp1057_stars_1line_word_clock_dial_and_slot_ablation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1057()
