#!/usr/bin/env python3
"""
Exp641: Standalone Particles (`ol, al, or, ar`) vs True Stemmed Nouns (`len >= 4`, `X+ol/al/or/ar`)
Dissection of the 4-Liquid 2D Left/Right Neighbor Grammar Split in Currier-B & Currier-A Prose!

Prior-check context (src/check_prior_experiments.py):
  - Directly tests Exp639's clean Currier-B Left/Right division of labor (Left = V:a/V:o 2.22x,
    Right = -l/-r 1.90x, where -l launches -edy +6.67pp & qo- +3.94pp; O->E r=+0.810).
  - Strictly partitions all liquid-ending tokens into:
      1. `Standalone_2char`: exact 2-letter tokens (`al, ol, ar, or`)
      2. `Short_3char`: 3-letter tokens (`dal, dol, dar, dor, sal, sol, kal, kol...`)
      3. `Stemmed_ge4char`: true multi-char stemmed nouns (`len >= 4`, stem `len >= 2`)
  - Tests whether Left=`V:a/V:o`, Right=`-l/-r`, `-l -> edy/qo`, and line-position `V:a > V:o`
    hold independently on `Stemmed_ge4char` nouns OR are driven purely by standalone particles!
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum
from exp639_prose_4liquid_10class_left_right_neighbor_grammar_atlas import LIQUIDS, NB_CATS, _nb_cat, _jsd_bits

OUT_JSON = ROOT / "results" / "exp641_standalone_vs_stemmed_4liquid_left_right_grammar_dissection.json"


def _liq_with_len_class(w: str):
    for s in LIQUIDS:
        if w.endswith(s):
            if len(w) == 2:
                return s, "Standalone_2char"
            if len(w) == 3:
                return s, "Short_3char"
            return s, "Stemmed_ge4char"
    return None, None


def run_exp641() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Store per (lang, len_class) records
    buckets = {
        (lang, lc): {
            "left": {p: {s: Counter() for s in LIQUIDS} for p in ("all", "odd", "even")},
            "right": {p: {s: Counter() for s in LIQUIDS} for p in ("all", "odd", "even")},
            "pos": {s: [] for s in LIQUIDS},
        }
        for lang in ("B", "A")
        for lc in ("Standalone_2char", "Short_3char", "Stemmed_ge4char")
    }

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        lang = str(ln.language)
        if lang not in ("A", "B"):
            continue
        par = "odd" if (_fnum(ln.folio) % 2 == 1) else "even"
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            s, lc = _liq_with_len_class(w)
            if s is None:
                continue
            b = buckets[(lang, lc)]
            lcat = _nb_cat(ws[j - 1] if j > 0 else None)
            rcat = _nb_cat(ws[j + 1] if j + 1 < L else None)
            b["left"]["all"][s][lcat] += 1
            b["left"][par][s][lcat] += 1
            b["right"]["all"][s][rcat] += 1
            b["right"][par][s][rcat] += 1
            b["pos"][s].append(j / max(L - 1, 1))

    def _summarize(lang: str, lc: str) -> dict:
        b = buckets[(lang, lc)]
        n_by_s = {f"-{s}": len(b["pos"][s]) for s in LIQUIDS}
        n_tot = sum(n_by_s.values())
        if n_tot < 20:
            return {"n_tokens": n_tot, "counts": n_by_s}

        def _side(sd: str) -> dict:
            mat = np.array([[b[sd]["all"][s][c] for c in NB_CATS] for s in LIQUIDS], dtype=float)
            valid_r = mat.sum(axis=1) > 0
            valid_c = mat.sum(axis=0) > 0
            if valid_r.sum() >= 2 and valid_c.sum() >= 2:
                c2, pv, _, _ = chi2_contingency(mat[valid_r][:, valid_c])
            else:
                c2, pv = 0.0, 1.0
            va = mat[0] + mat[2]
            vo = mat[1] + mat[3]
            vl = mat[0] + mat[1]
            vr = mat[2] + mat[3]
            jsd_ao = _jsd_bits(va, vo)
            jsd_lr = _jsd_bits(vl, vr)

            # Blind Odd->Even 40-cell
            mo = np.array([[b[sd]["odd"][s][c] for c in NB_CATS] for s in LIQUIDS], dtype=float)
            me = np.array([[b[sd]["even"][s][c] for c in NB_CATS] for s in LIQUIDS], dtype=float)
            po = mo / np.maximum(mo.sum(axis=1, keepdims=True), 1.0)
            pe = me / np.maximum(me.sum(axis=1, keepdims=True), 1.0)
            r_oe, p_oe = spearmanr((po - po.mean(axis=0, keepdims=True)).ravel(), (pe - pe.mean(axis=0, keepdims=True)).ravel())

            extra = {}
            if sd == "right":
                # Fisher test for -l vs -r launching S:edy and P:qo
                i_edy = NB_CATS.index("S:edy")
                i_qo = NB_CATS.index("P:qo")
                for nm, ci in (("next_S_edy", i_edy), ("next_P_qo", i_qo)):
                    a_c, b_c = int(vl[ci]), int(vl.sum() - vl[ci])
                    c_c, d_c = int(vr[ci]), int(vr.sum() - vr[ci])
                    orv, fp = fisher_exact([[a_c, b_c], [c_c, d_c]])
                    extra[f"L_vs_R_{nm}"] = {
                        "L_pct": round(100.0 * a_c / max(a_c + b_c, 1), 2),
                        "R_pct": round(100.0 * c_c / max(c_c + d_c, 1), 2),
                        "fisher_or": round(float(orv), 3),
                        "fisher_p": float(f"{fp:.3e}"),
                    }
            return {
                "chi2_4x10": round(float(c2), 3),
                "p_4x10": float(f"{pv:.3e}"),
                "jsd_Va_vs_Vo": round(jsd_ao, 5),
                "jsd_L_vs_R": round(jsd_lr, 5),
                "ratio_VaVo_over_LR": round(jsd_ao / max(jsd_lr, 1e-9), 3),
                "odd_even_40cell_r": round(0.0 if np.isnan(r_oe) else float(r_oe), 4),
                "odd_even_40cell_p": float(f"{(1.0 if np.isnan(p_oe) else p_oe):.3e}"),
                **extra,
            }

        va_pos = b["pos"]["al"] + b["pos"]["ar"]
        vo_pos = b["pos"]["ol"] + b["pos"]["or"]
        _, p_pos = mannwhitneyu(va_pos, vo_pos) if va_pos and vo_pos else (0.0, 1.0)
        return {
            "n_tokens": n_tot,
            "counts": n_by_s,
            "mean_pos": {f"-{s}": round(float(np.mean(b["pos"][s])), 4) if b["pos"][s] else None for s in LIQUIDS},
            "Va_minus_Vo_pos": round(float(np.mean(va_pos) - np.mean(vo_pos)), 4) if va_pos and vo_pos else 0.0,
            "Va_vs_Vo_pos_mwu_p": float(f"{p_pos:.3e}"),
            "left_neighbors": _side("left"),
            "right_neighbors": _side("right"),
        }

    out = {
        "experiment": "Exp641: Standalone Particles (`ol, al, or, ar`) vs True Stemmed Nouns (`len >= 4`) Dissection of the 4-Liquid Left/Right Grammar",
        "Currier_B": {lc: _summarize("B", lc) for lc in ("Standalone_2char", "Short_3char", "Stemmed_ge4char")},
        "Currier_A": {lc: _summarize("A", lc) for lc in ("Standalone_2char", "Short_3char", "Stemmed_ge4char")},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp641()
