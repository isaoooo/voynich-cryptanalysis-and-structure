#!/usr/bin/env python3
"""
Exp572: Decomposing the Independent Drivers of Paragraph-Level `-edy` vs `-ey` Register Switching.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (what drives paragraph-level -edy vs -ey register mode?).
  - Exp569 proved -edy/-ey self-chains cross mid-paragraph line wraps (OR=2.49, p=1.57e-20) via
    paragraph/folio-level register rather than 1-word switches (p=0.175).
  - Exp561 proved Line-0 suffixes preview body suffixes (p=5.98e-7).

Tests on multi-paragraph Currier-B/Other folios (body lines 1..N, >= 3 edy+ey tokens):
  1. Raw vs Folio-Centered correlations of body `-edy / (-edy + -ey)` with:
     (a) Leave-one-out same-folio peer mean (folio-level driver)
     (b) Own Line-0 `-edy / (-edy + -ey)` (within-folio centered!)
     (c) Immediately preceding paragraph on same folio (within-folio lag-1 carryover!)
     (d) Normalized vertical position on folio (top -> bottom drift!)
  2. Blind Odd -> Even out-of-sample R^2 comparison of Folio-only vs Folio+Line0 vs Folio+PrevPara.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp572_edy_ey_paragraph_register_drivers_decomposition.json"


def _edy_ratio(words: list[str]) -> tuple[float | None, int]:
    ne = sum(1 for w in words if w.endswith("edy") and len(w) > 4)
    ny = sum(1 for w in words if w.endswith("ey") and not w.endswith("edy") and len(w) > 3)
    tot = ne + ny
    return (ne / tot if tot >= 1 else None), tot


def run_exp572() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    paras_by_fol = defaultdict(list)
    cur, cur_fol, cur_ok = [], None, False
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 2 and cur_ok:
                paras_by_fol[cur_fol].append(cur)
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 2 and cur_ok:
        paras_by_fol[cur_fol].append(cur)

    # Extract paragraph records with >= 3 body (edy+ey) tokens
    recs = []
    for fol, plist in sorted(paras_by_fol.items()):
        odd = _fnum(fol) % 2 == 1
        valid_p = []
        for pidx, pl in enumerate(plist):
            l0_r, l0_n = _edy_ratio(pl[0])
            bd_words = [w for ln_ in pl[1:] for w in ln_]
            bd_r, bd_n = _edy_ratio(bd_words)
            if bd_n >= 3 and bd_r is not None:
                valid_p.append({
                    "fol": fol, "odd": odd, "pidx": pidx,
                    "vpos": pidx / max(len(plist) - 1, 1),
                    "bd_r": bd_r, "bd_n": bd_n,
                    "l0_r": l0_r, "l0_n": l0_n,
                })
        if len(valid_p) < 2:
            continue
        vals = [p["bd_r"] for p in valid_p]
        fmean = float(np.mean(vals))
        for i, p in enumerate(valid_p):
            peer_mean = float(np.mean([vals[j] for j in range(len(vals)) if j != i]))
            prev_r = valid_p[i - 1]["bd_r"] if i > 0 else None
            p["folio_peer_mean"] = peer_mean
            p["bd_centered"] = p["bd_r"] - fmean
            p["l0_centered"] = (p["l0_r"] - fmean) if (p["l0_r"] is not None and p["l0_n"] >= 2) else None
            p["prev_centered"] = (prev_r - fmean) if prev_r is not None else None
            p["prev_raw"] = prev_r
            recs.append(p)

    # 1. Raw folio-level clustering: body vs leave-one-out same-folio peer mean
    r_fol, p_fol = spearmanr([r["bd_r"] for r in recs], [r["folio_peer_mean"] for r in recs])
    r_fol_o, _ = spearmanr([r["bd_r"] for r in recs if r["odd"]], [r["folio_peer_mean"] for r in recs if r["odd"]])
    r_fol_e, _ = spearmanr([r["bd_r"] for r in recs if not r["odd"]], [r["folio_peer_mean"] for r in recs if not r["odd"]])

    # 2. Within-folio centered Line-0 -> Body correlation
    l0_sub = [r for r in recs if r["l0_centered"] is not None]
    r_l0, p_l0 = spearmanr([r["l0_centered"] for r in l0_sub], [r["bd_centered"] for r in l0_sub])
    r_l0_o, p_l0_o = spearmanr([r["l0_centered"] for r in l0_sub if r["odd"]], [r["bd_centered"] for r in l0_sub if r["odd"]])
    r_l0_e, p_l0_e = spearmanr([r["l0_centered"] for r in l0_sub if not r["odd"]], [r["bd_centered"] for r in l0_sub if not r["odd"]])

    # 3. Within-folio centered Previous Paragraph -> Body correlation (note: subtracting folio mean induces -1/(K-1) bias!
    #    So we test RAW prev vs next on >=3-para folios using leave-2-out peer mean!)
    #    Even cleaner: compare adjacent-pair |diff| vs non-adjacent-pair |diff| within the SAME folio!
    adj_diffs, nonadj_diffs = [], []
    adj_o, nonadj_o, adj_e, nonadj_e = [], [], [], []
    by_f = defaultdict(list)
    for r in recs:
        by_f[r["fol"]].append(r)
    for fol, flist in by_f.items():
        if len(flist) < 3:
            continue
        odd = flist[0]["odd"]
        for i in range(len(flist)):
            for j in range(i + 1, len(flist)):
                d = abs(flist[i]["bd_r"] - flist[j]["bd_r"])
                if j == i + 1:
                    adj_diffs.append(d)
                    (adj_o if odd else adj_e).append(d)
                else:
                    nonadj_diffs.append(d)
                    (nonadj_o if odd else nonadj_e).append(d)
    from scipy.stats import mannwhitneyu
    _, p_adj = mannwhitneyu(adj_diffs, nonadj_diffs, alternative="less")

    # 4. Vertical page position (top -> bottom) vs folio-centered body -edy ratio
    r_vp, p_vp = spearmanr([r["vpos"] for r in recs], [r["bd_centered"] for r in recs])

    # 5. Blind Odd -> Even OLS out-of-sample R^2 (on l0_sub where both folio peer & Line-0 exist)
    tr = [r for r in l0_sub if r["odd"]]
    te = [r for r in l0_sub if not r["odd"]]

    def _fit_r2(cols: list[str]) -> float:
        X_tr = np.column_stack([np.ones(len(tr))] + [[r[c] for r in tr] for c in cols])
        y_tr = np.array([r["bd_r"] for r in tr])
        beta, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
        X_te = np.column_stack([np.ones(len(te))] + [[r[c] for r in te] for c in cols])
        y_te = np.array([r["bd_r"] for r in te])
        pred = X_te @ beta
        ss_res = float(np.sum((y_te - pred) ** 2))
        ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
        return round(1.0 - ss_res / max(ss_tot, 1e-9), 4)

    r2_folio = _fit_r2(["folio_peer_mean"])
    r2_l0 = _fit_r2(["l0_r"])
    r2_both = _fit_r2(["folio_peer_mean", "l0_r"])
    r2_all3 = _fit_r2(["folio_peer_mean", "l0_r", "vpos"])

    out = {
        "experiment": "Exp572: Decomposing Independent Drivers of Paragraph-Level -edy vs -ey Register Switching",
        "n_paragraphs": len(recs),
        "n_with_line0_ge2": len(l0_sub),
        "driver1_same_folio_peer_mean": {
            "all_r": round(float(r_fol), 4), "all_p": float(f"{p_fol:.3e}"),
            "odd_r": round(float(r_fol_o), 4), "even_r": round(float(r_fol_e), 4),
        },
        "driver2_within_folio_line0_centered": {
            "all_r": round(float(r_l0), 4), "all_p": float(f"{p_l0:.3e}"),
            "odd_r": round(float(r_l0_o), 4), "odd_p": float(f"{p_l0_o:.3e}"),
            "even_r": round(float(r_l0_e), 4), "even_p": float(f"{p_l0_e:.3e}"),
        },
        "driver3_within_folio_adjacent_vs_nonadjacent_para_diff": {
            "n_adj": len(adj_diffs), "n_nonadj": len(nonadj_diffs),
            "adj_mean_abs_diff": round(float(np.mean(adj_diffs)), 4),
            "nonadj_mean_abs_diff": round(float(np.mean(nonadj_diffs)), 4),
            "mwu_p_less": float(f"{p_adj:.3e}"),
        },
        "driver4_vertical_page_order_centered": {
            "all_r": round(float(r_vp), 4), "all_p": float(f"{p_vp:.3e}"),
        },
        "blind_odd_to_even_oos_r2": {
            "n_train_odd": len(tr), "n_test_even": len(te),
            "folio_peer_only": r2_folio,
            "line0_only": r2_l0,
            "folio_plus_line0": r2_both,
            "folio_plus_line0_plus_vpos": r2_all3,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp572 (n={len(recs)} paras): Folio Peer r={r_fol:+.4f} (p={p_fol:.2e}) | "
          f"Centered Line-0 r={r_l0:+.4f} (p={p_l0:.2e}; Odd {r_l0_o:+.3f} / Even {r_l0_e:+.3f})")
    print(f"  Adjacent vs Non-Adj Para |diff|: {np.mean(adj_diffs):.4f} vs {np.mean(nonadj_diffs):.4f} (p={p_adj:.2e}) | "
          f"Page Top->Bot r={r_vp:+.4f} (p={p_vp:.2e})")
    print(f"  Blind Odd->Even OOS R^2: Folio={r2_folio:.4f} | Line0={r2_l0:.4f} | Folio+Line0={r2_both:.4f} | +vpos={r2_all3:.4f}")
    return out


if __name__ == "__main__":
    run_exp572()
