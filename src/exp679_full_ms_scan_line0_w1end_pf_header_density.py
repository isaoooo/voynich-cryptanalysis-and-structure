#!/usr/bin/env python3
"""
Exp679 (勝負手・W3): Full-Manuscript 206-Folio Scan of `Line-0 W_1..end` `p/f` Header Density (`Exp675`)
========================================================================================================
Exp675 proved that `f86v6`'s extreme Line-0 `p/f` surge (66.7%, 48.1x own body) is driven by
sustaining standard `p/f` header vocabulary across `W_1..end` (62.5% vs H_B 25.3%, S 16.3%).

Here we scan EVERY prose folio in MS 408 (all folios with >=10 `Line-0 W_1..end` tokens) to map
where high `Line-0 W_1..end` `p/f` density occurs across the entire manuscript:
  1. Top-15 Highest `Line-0 W_1..end` `p/f%` Folios Codex-Wide (where does `f86v6` rank among ALL folios?).
  2. Section (H_A, P, H_B, B, S, Q14) & Scribe (H1-H5) Breakdown + blind Odd->Even section stability!
  3. Codicological Boundary Controls: Quire Start/End leaf vs Interior leaf, Recto vs Verso, and
     correlation with folio `Body p/f%`!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def has_pf(w: str) -> bool:
    return ("p" in w) or ("f" in w)


def run_exp679() -> dict:
    print("=" * 72)
    print("EXP 679 (勝負手): FULL-MS SCAN OF LINE-0 W_1..end p/f HEADER DENSITY")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_l0_w1e = defaultdict(list)
    fol_body = defaultdict(list)
    for ln in lines:
        if ln.locus_class != "P" or not ln.tokens:
            continue
        ws = [t.word for t in ln.tokens]
        if ln.is_para_start_line:
            if len(ws) >= 2:
                fol_l0_w1e[ln.folio].extend(ws[1:])
        else:
            fol_body[ln.folio].extend(ws)

    rows = []
    for fol in sorted(fol_l0_w1e):
        w1e = fol_l0_w1e[fol]
        if len(w1e) < 10:
            continue
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "?")
        dial = fm.get("L", "?")
        hand = fm.get("H", "?")
        quire = fm.get("Q", "?")
        pos_q = fm.get("F", "?")  # 'a' = first leaf of quire, 'z' = last leaf of quire
        sec_key = "Q14" if quire == "N" else (f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec)

        pf_h = sum(1 for w in w1e if has_pf(w))
        bd = fol_body[fol]
        bd_pf = sum(1 for w in bd if has_pf(w))

        rows.append({
            "folio": fol, "sec": sec_key, "hand": f"H{hand}", "quire": quire,
            "is_q_boundary": pos_q in ("a", "z"),
            "side": "R" if fol.endswith("r") else "V",
            "is_odd": (folio_num(fol) % 2 == 1),
            "w1e_pf": pf_h, "w1e_n": len(w1e),
            "w1e_pf_pct": round(100.0 * pf_h / len(w1e), 2),
            "body_pf_pct": round(100.0 * bd_pf / max(1, len(bd)), 2),
        })

    rows_sorted = sorted(rows, key=lambda r: (-r["w1e_pf_pct"], -r["w1e_pf"]))
    rank_86 = next((i + 1 for i, r in enumerate(rows_sorted) if r["folio"] == "f86v6"), -1)

    print(f"  Folios Scanned (>=10 Line-0 W_1..end tokens): n={len(rows)} | f86v6 Rank = #{rank_86}/{len(rows)}")
    print("  Top-15 Highest Line-0 W_1..end p/f% Folios Codex-Wide:")
    for idx, r in enumerate(rows_sorted[:15], 1):
        qb = "Q-BND" if r["is_q_boundary"] else "     "
        print(f"    #{idx:2d} {r['folio']:7s} ({r['sec']:3s}, {r['hand']}, Q={r['quire']} {qb}): W1..end p/f = {r['w1e_pf_pct']:5.1f}% ({r['w1e_pf']:2d}/{r['w1e_n']:2d}) | Body={r['body_pf_pct']:4.1f}%")

    # 2. Section & Scribe Breakdown + Blind Odd->Even Section Stability
    sec_order = ["Q14", "H_B", "P", "B", "S", "H_A"]
    sec_out = {}
    mat_sec = []
    odd_v, ev_v = [], []
    print("\n  [2] Section Breakdown (Line-0 W_1..end p/f%):")
    for s in sec_order:
        sub = [r for r in rows if r["sec"] == s]
        h = sum(r["w1e_pf"] for r in sub)
        n = sum(r["w1e_n"] for r in sub)
        mat_sec.append([h, n - h])
        ho = sum(r["w1e_pf"] for r in sub if r["is_odd"])
        no = sum(r["w1e_n"] for r in sub if r["is_odd"])
        he = sum(r["w1e_pf"] for r in sub if not r["is_odd"])
        ne = sum(r["w1e_n"] for r in sub if not r["is_odd"])
        if no >= 10 and ne >= 10:
            odd_v.append(ho / no)
            ev_v.append(he / ne)
        sec_out[s] = {"n_folios": len(sub), "hits": h, "n": n, "pct": round(100.0 * h / max(1, n), 2)}
        print(f"      {s:4s} (n={len(sub):2d} fols): {sec_out[s]['pct']:5.2f}% ({h:3d}/{n:4d})")
    chi2_s, p_s, _, _ = chi2_contingency(mat_sec)
    r_oe, p_oe = spearmanr(odd_v, ev_v) if len(odd_v) >= 4 else (0.0, 1.0)
    print(f"      6-Section chi2={chi2_s:.2f}, p={p_s:.3e} | Odd->Even Section r={r_oe:+.4f} (p={p_oe:.3e})")

    # Scribe Breakdown (H1-H5)
    scr_out = {}
    mat_scr = []
    for h_lbl in ["H1", "H2", "H3", "H4", "H5"]:
        sub = [r for r in rows if r["hand"] == h_lbl]
        if not sub:
            continue
        hh = sum(r["w1e_pf"] for r in sub)
        nn = sum(r["w1e_n"] for r in sub)
        mat_scr.append([hh, nn - hh])
        scr_out[h_lbl] = {"n_folios": len(sub), "hits": hh, "n": nn, "pct": round(100.0 * hh / max(1, nn), 2)}
    chi2_h, p_h, _, _ = chi2_contingency(mat_scr)
    print(f"      5-Scribe  chi2={chi2_h:.2f}, p={p_h:.3e} | " + ", ".join(f"{k}={v['pct']:.1f}%" for k, v in scr_out.items()))

    # 3. Codicological Controls: Quire Boundary vs Interior, Recto vs Verso, Body p/f correlation
    qb_h = sum(r["w1e_pf"] for r in rows if r["is_q_boundary"])
    qb_n = sum(r["w1e_n"] for r in rows if r["is_q_boundary"])
    qi_h = sum(r["w1e_pf"] for r in rows if not r["is_q_boundary"])
    qi_n = sum(r["w1e_n"] for r in rows if not r["is_q_boundary"])
    or_qb, p_qb = fisher_exact([[qb_h, qb_n - qb_h], [qi_h, qi_n - qi_h]])

    rv_r = [r["w1e_pf_pct"] for r in rows if r["side"] == "R"]
    rv_v = [r["w1e_pf_pct"] for r in rows if r["side"] == "V"]
    _, p_rv = mannwhitneyu(rv_r, rv_v, alternative="two-sided")

    r_body, p_body = spearmanr([r["w1e_pf_pct"] for r in rows], [r["body_pf_pct"] for r in rows])

    print(f"\n  [3] Codicological Controls:")
    print(f"      Quire Boundary vs Interior: {100*qb_h/max(1,qb_n):.2f}% vs {100*qi_h/max(1,qi_n):.2f}% | OR={or_qb:.3f}, p={p_qb:.3e}")
    print(f"      Recto vs Verso mean%      : {np.mean(rv_r):.2f}% vs {np.mean(rv_v):.2f}% (MW p={p_rv:.3e})")
    print(f"      Line-0 W1..end vs Body p/f: Spearman r={r_body:+.4f} (p={p_body:.3e})")

    out = {
        "experiment": "Exp679 (勝負手): Full-Manuscript Scan of Line-0 W_1..end p/f Header Density",
        "n_folios_scanned": len(rows),
        "f86v6_rank": rank_86,
        "top15_folios": rows_sorted[:15],
        "section_breakdown": {
            "by_section": sec_out,
            "chi2": round(float(chi2_s), 2), "p": float(f"{p_s:.4g}"),
            "odd_even_r": round(float(r_oe), 4), "odd_even_p": float(f"{p_oe:.4g}"),
        },
        "scribe_breakdown": {
            "by_scribe": scr_out,
            "chi2": round(float(chi2_h), 2), "p": float(f"{p_h:.4g}"),
        },
        "codicological_controls": {
            "quire_boundary_pct": round(100.0 * qb_h / max(1, qb_n), 2),
            "quire_interior_pct": round(100.0 * qi_h / max(1, qi_n), 2),
            "quire_boundary_or": round(float(or_qb), 3), "quire_boundary_p": float(f"{p_qb:.4g}"),
            "recto_mean_pct": round(float(np.mean(rv_r)), 2),
            "verso_mean_pct": round(float(np.mean(rv_v)), 2),
            "recto_verso_p": float(f"{p_rv:.4g}"),
            "body_pf_r": round(float(r_body), 4), "body_pf_p": float(f"{p_body:.4g}"),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp679_full_ms_scan_line0_w1end_pf_header_density.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp679()
