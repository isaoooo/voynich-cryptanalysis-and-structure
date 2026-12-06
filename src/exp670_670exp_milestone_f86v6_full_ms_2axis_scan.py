#!/usr/bin/env python3
"""
Exp670 (670-Experiment Milestone・勝負手・W3/W4): Full-Manuscript 226-Folio Nearest-Neighbor &
2-Axis Hybrid Scan for Starred `f86v6` (`H_B` Substrate + 6.6x `W_0 qo-` + 4.4x `Line-0 p/f`)
=============================================================================================
Exp667 proved that Hand-2's starred folio `f86v6` sits on an exact Herbal-B (`H_B`) substrate
(Vocab, `aiin% 85.4%`, 4-Liquid `-l 34.4% / V:a 62.9%`) yet surges 6.63x in `W_0 P:qo` (20.0%) and
4.44x in `Line-0 p/f` (66.7%) across long paragraphs (11.25 lines/para).

Here we map EVERY folio in MS 408 (all prose folios with >=40 tokens) on TWO orthogonal axes:
  - Axis 1 (Substrate Vector, 4D): `-l%`, `V:a%`, `aiin%`, `H_B_minus_B_vocab_cos`.
  - Axis 2 (Paragraph-Mode Vector, 3D): `W_0 P:qo%`, `Line-0 p/f%`, `lines_per_para`.

Tests:
  1. Top-10 Nearest Neighbors of `f86v6` across the ENTIRE manuscript on:
     (a) Substrate 4D alone, (b) Paragraph-Mode 3D alone, and (c) Combined 7D Joint Profile!
  2. Statistical Outlier Audit of `f86v6`: What is `f86v6`'s z-score on `W_0 P:qo%` and `Line-0 p/f%`
     strictly within all `H_B + Q14` folios, and within all `S` (Quire 20) folios?
  3. Section-Level 2-Axis Separation & Blind Odd->Even Centroid Replication across all 5 sections + Q14!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 0.0


def cos_counter(a: Counter, b: Counter) -> float:
    keys = set(a) & set(b)
    if not keys:
        return 0.0
    num = sum(a[k] * b[k] for k in keys)
    da = np.sqrt(sum(v * v for v in a.values()))
    db = np.sqrt(sum(v * v for v in b.values()))
    return float(num / (da * db)) if (da > 0 and db > 0) else 0.0


def run_exp670() -> dict:
    print("=" * 72)
    print("EXP 670 (670-EXP MILESTONE): FULL-MS 2-AXIS NEAREST-NEIGHBOR SCAN FOR f86v6")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    global_wc = Counter(t.word for ln in lines for t in ln.tokens)
    stop20 = {w for w, _ in global_wc.most_common(20)}

    fol_ws = defaultdict(list)
    fol_plines = defaultdict(list)
    sec_vocab = defaultdict(Counter)

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        ws = [t.word for t in ln.tokens]
        fol_ws[fol].extend(ws)
        if ln.locus_class == "P" and len(ws) >= 1:
            fol_plines[fol].append(ln)
        if sec_key in ("H_B", "B", "S", "H_A") and fol != "f86v6":
            for w in ws:
                if len(w) >= 4 and w not in stop20:
                    sec_vocab[sec_key][w] += 1

    # Compute 2-axis features for EVERY prose folio with >= 40 tokens and >= 4 prose lines
    rows = []
    for fol in sorted(fol_ws):
        ws = fol_ws[fol]
        plns = fol_plines[fol]
        if len(ws) < 40 or len(plns) < 4:
            continue
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "?")
        dial = fm.get("L", "?")
        hand = fm.get("H", "?")
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec

        # Axis 1: Substrate 4D
        al = sum(1 for w in ws if w.endswith("al"))
        ol = sum(1 for w in ws if w.endswith("ol"))
        ar = sum(1 for w in ws if w.endswith("ar"))
        or_c = sum(1 for w in ws if w.endswith("or"))
        liq_tot = al + ol + ar + or_c
        l_pct = 100.0 * (al + ol) / max(1, liq_tot)
        va_pct = 100.0 * (al + ar) / max(1, liq_tot)

        aiin = sum(1 for w in ws if w.endswith("aiin"))
        ain = sum(1 for w in ws if w.endswith("ain") and not w.endswith("aiin"))
        aiin_pct = 100.0 * aiin / max(1, aiin + ain) if (aiin + ain) >= 3 else 75.0

        fc = Counter(w for w in ws if len(w) >= 4 and w not in stop20)
        # Leave-self-out for H_B/B reference vocab
        hb_ref = sec_vocab["H_B"] - fc if sec_key == "H_B" else sec_vocab["H_B"]
        b_ref = sec_vocab["B"] - fc if sec_key == "B" else sec_vocab["B"]
        hb_minus_b = cos_counter(fc, hb_ref) - cos_counter(fc, b_ref)

        # Axis 2: Paragraph-Mode 3D
        n_para = max(1, sum(1 for ln in plns if ln.is_para_start_line))
        lpp = len(plns) / n_para
        l0_ws = [t.word for ln in plns if ln.is_para_start_line for t in ln.tokens]
        l0_pf = 100.0 * sum(1 for w in l0_ws if ("p" in w or "f" in w)) / max(1, len(l0_ws))
        w0_qo = 100.0 * sum(1 for ln in plns if ln.tokens[0].word.startswith("qo")) / len(plns)

        rows.append({
            "folio": fol, "sec": sec_key, "hand": f"H{hand}", "dial": dial, "n_tokens": len(ws),
            "sub_vec": [l_pct, va_pct, aiin_pct, hb_minus_b],
            "mode_vec": [w0_qo, l0_pf, lpp],
            "l_pct": round(l_pct, 2), "va_pct": round(va_pct, 2), "aiin_pct": round(aiin_pct, 2),
            "hb_minus_b": round(hb_minus_b, 4),
            "w0_qo_pct": round(w0_qo, 2), "l0_pf_pct": round(l0_pf, 2), "lines_per_para": round(lpp, 2),
        })

    # Standardize both axes across all prose folios
    X_sub = np.array([r["sub_vec"] for r in rows], dtype=np.float64)
    X_mod = np.array([r["mode_vec"] for r in rows], dtype=np.float64)
    Z_sub = (X_sub - X_sub.mean(axis=0)) / np.where(X_sub.std(axis=0) > 1e-9, X_sub.std(axis=0), 1.0)
    Z_mod = (X_mod - X_mod.mean(axis=0)) / np.where(X_mod.std(axis=0) > 1e-9, X_mod.std(axis=0), 1.0)
    Z_all = np.hstack([Z_sub, Z_mod])

    idx_86 = next(i for i, r in enumerate(rows) if r["folio"] == "f86v6")

    def top_nn(Z: np.ndarray, k: int = 10) -> list[dict]:
        v0 = Z[idx_86]
        scored = []
        for i, r in enumerate(rows):
            if i == idx_86:
                continue
            scored.append((cos_sim(v0, Z[i]), r))
        scored.sort(key=lambda x: -x[0])
        return [
            {
                "folio": r["folio"], "sec": r["sec"], "hand": r["hand"],
                "cos": round(c, 4), "l_pct": r["l_pct"], "aiin_pct": r["aiin_pct"],
                "w0_qo_pct": r["w0_qo_pct"], "l0_pf_pct": r["l0_pf_pct"], "lpp": r["lines_per_para"],
            }
            for c, r in scored[:k]
        ]

    nn_sub = top_nn(Z_sub, 10)
    nn_mod = top_nn(Z_mod, 10)
    nn_all = top_nn(Z_all, 10)

    print(f"  Total Prose Folios Scanned: n={len(rows)}")
    r86 = rows[idx_86]
    print(f"  f86v6 Profile: -l={r86['l_pct']}%, V:a={r86['va_pct']}%, aiin={r86['aiin_pct']}% | W0_qo={r86['w0_qo_pct']}%, L0_pf={r86['l0_pf_pct']}%, L/P={r86['lines_per_para']}")

    for title, nn in [("Substrate 4D Alone", nn_sub), ("Paragraph-Mode 3D Alone", nn_mod), ("Joint 7D Profile", nn_all)]:
        sec_c = Counter(x["sec"] for x in nn)
        print(f"\n  Top-10 Nearest Neighbors of f86v6 ({title}) | Sections={dict(sec_c)}:")
        for x in nn[:6]:
            print(f"    {x['folio']:7s} ({x['sec']:3s}, {x['hand']}): cos={x['cos']:+.3f} | -l={x['l_pct']:4.1f}% aiin={x['aiin_pct']:4.1f}% | qo={x['w0_qo_pct']:4.1f}% pf={x['l0_pf_pct']:4.1f}% L/P={x['lpp']:4.1f}")

    # Statistical Outlier Z-Score of f86v6 within H_B (n~30) and within S (n~23)
    hb_rows = [r for r in rows if r["sec"] == "H_B"]
    s_rows = [r for r in rows if r["sec"] == "S"]
    b_rows = [r for r in rows if r["sec"] == "B"]

    def z_in_group(val: float, arr: list[float]) -> float:
        a = np.array(arr, dtype=np.float64)
        return round(float((val - a.mean()) / max(1e-9, a.std())), 2)

    outliers = {
        "in_H_B": {
            "n_folios": len(hb_rows),
            "z_w0_qo": z_in_group(r86["w0_qo_pct"], [r["w0_qo_pct"] for r in hb_rows]),
            "z_l0_pf": z_in_group(r86["l0_pf_pct"], [r["l0_pf_pct"] for r in hb_rows]),
            "z_lpp": z_in_group(r86["lines_per_para"], [r["lines_per_para"] for r in hb_rows]),
            "z_l_pct": z_in_group(r86["l_pct"], [r["l_pct"] for r in hb_rows]),
            "z_aiin_pct": z_in_group(r86["aiin_pct"], [r["aiin_pct"] for r in hb_rows]),
        },
        "in_S": {
            "n_folios": len(s_rows),
            "z_w0_qo": z_in_group(r86["w0_qo_pct"], [r["w0_qo_pct"] for r in s_rows]),
            "z_l0_pf": z_in_group(r86["l0_pf_pct"], [r["l0_pf_pct"] for r in s_rows]),
            "z_lpp": z_in_group(r86["lines_per_para"], [r["lines_per_para"] for r in s_rows]),
            "z_l_pct": z_in_group(r86["l_pct"], [r["l_pct"] for r in s_rows]),
            "z_aiin_pct": z_in_group(r86["aiin_pct"], [r["aiin_pct"] for r in s_rows]),
        },
    }
    print(f"\n  f86v6 Z-Score Within H_B (n={len(hb_rows)}): W0_qo z={outliers['in_H_B']['z_w0_qo']:+.2f}, L0_pf z={outliers['in_H_B']['z_l0_pf']:+.2f}, L/P z={outliers['in_H_B']['z_lpp']:+.2f} | Substrate: -l z={outliers['in_H_B']['z_l_pct']:+.2f}, aiin z={outliers['in_H_B']['z_aiin_pct']:+.2f}")
    print(f"  f86v6 Z-Score Within S   (n={len(s_rows)}): W0_qo z={outliers['in_S']['z_w0_qo']:+.2f}, L0_pf z={outliers['in_S']['z_l0_pf']:+.2f}, L/P z={outliers['in_S']['z_lpp']:+.2f} | Substrate: -l z={outliers['in_S']['z_l_pct']:+.2f}, aiin z={outliers['in_S']['z_aiin_pct']:+.2f}")

    # Blind Odd->Even Centroid Replication of the 7D Joint Space across 5 major sections
    maj5 = ["H_A", "P", "H_B", "B", "S"]
    odd_c, ev_c = [], []
    for s in maj5:
        o_idx = [i for i, r in enumerate(rows) if r["sec"] == s and folio_num(r["folio"]) % 2 == 1]
        e_idx = [i for i, r in enumerate(rows) if r["sec"] == s and folio_num(r["folio"]) % 2 == 0]
        if o_idx and e_idx:
            odd_c.append(Z_all[o_idx].mean(axis=0))
            ev_c.append(Z_all[e_idx].mean(axis=0))
    r_oe, p_oe = spearmanr(np.concatenate(odd_c), np.concatenate(ev_c))
    print(f"  7D Joint Space Odd->Even 5-Section Centroid Stability: r={r_oe:+.4f} (p={p_oe:.3e})")

    out = {
        "experiment": "Exp670 (670-Exp Milestone): Full-Manuscript 2-Axis Nearest-Neighbor & Outlier Scan for Starred f86v6",
        "n_folios_scanned": len(rows),
        "f86v6_profile": {k: v for k, v in r86.items() if k not in ("sub_vec", "mode_vec")},
        "nearest_neighbors": {
            "substrate_4d": nn_sub,
            "substrate_4d_sec_counts": dict(Counter(x["sec"] for x in nn_sub)),
            "paragraph_mode_3d": nn_mod,
            "paragraph_mode_3d_sec_counts": dict(Counter(x["sec"] for x in nn_mod)),
            "joint_7d": nn_all,
            "joint_7d_sec_counts": dict(Counter(x["sec"] for x in nn_all)),
        },
        "f86v6_zscores": outliers,
        "joint_7d_odd_even_centroid_r": round(float(r_oe), 4),
        "joint_7d_odd_even_centroid_p": float(f"{p_oe:.4g}"),
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp670_670exp_milestone_f86v6_full_ms_2axis_scan.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp670()
