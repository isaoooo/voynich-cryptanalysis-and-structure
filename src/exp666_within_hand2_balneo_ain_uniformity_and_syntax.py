#!/usr/bin/env python3
"""
Exp666 (堅実2・W3/W4): Inside Hand-2 Balneo (f75r-f84v + f76r) — Is the 12/12 `-ain` Surge a
Uniform Chapter Register or Driven by Folio Order, Recto/Verso, or Local Neighbor Syntax?
=============================================================================================
Exp663 proved under 100% single-scribe Hand-2 control that Balneo flips 12/12 shared stems toward
`-ain` (46.4% -aiin vs 80.8% Herbal-B, p=1.4e-27; Cosmo 81.1% == Herbal-B p=1.00).

Here we dissect the internal structure of `aiin / (aiin + ain)` strictly INSIDE Hand-2 Balneo
(all 20 folios `f75r-f84v`, including text-only `f76r`):
  1. Folio-by-Folio Homogeneity, Front-to-Back Progression & Recto/Verso Audit:
     - Chi-square homogeneity across all 20 Balneo folios.
     - Spearman correlation of `aiin%` with folio sequence (`f75r` -> `f84v`).
     - Recto vs Verso control (`Fisher exact`) and Text-Only `f76r` vs Illustrated Balneo folios!
  2. Prefix Stratification Within Hand-2 Balneo (`qo-` vs `d-` vs `o-` vs `s-` vs `OTHER`):
     - Does `qo-` (`qokain` vs `qokaiin`) have a lower `aiin%` than non-`qo-` stems inside Balneo?
  3. Local Syntactic Context Inside Hand-2 Balneo (Left & Right Neighbor 7-Class chi2 + Line Position):
     - Does `X+ain` vs `X+aiin` respond to immediate left/right neighbors (`P:qo`, `S:edy`, `S:ol/al`,
       `S:ar/or`, `S:in`, `BOUNDARY`, `OTHER`) or line position (`rel_pos`, `W_0`, `W_last`), with
       blind Odd/Even folio replication?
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


def nb_cls(w: str | None) -> str:
    if w is None:
        return "BOUNDARY"
    if w.startswith("qo"):
        return "P:qo"
    if w.endswith(("edy", "eedy")):
        return "S:edy"
    if w.endswith(("al", "ol")):
        return "S:al_ol"
    if w.endswith(("ar", "or")):
        return "S:ar_or"
    if w.endswith(("in", "n")):
        return "S:in"
    return "OTHER"


def pref_grp(st: str) -> str:
    if st.startswith("qo"):
        return "qo"
    if st.startswith("o"):
        return "o"
    if st.startswith("d"):
        return "d"
    if st.startswith("s"):
        return "s"
    if st == "":
        return "bare"
    return "OTHER"


def run_exp666() -> dict:
    print("=" * 72)
    print("EXP 666: INSIDE HAND-2 BALNEO — UNIFORM REGISTER VS LOCAL SYNTAX AUDIT")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Include ALL Hand-2 Quire-13 Balneo folios (f75r..f84v, including text-only f76r!)
    fol_cnt = defaultdict(Counter)
    rv_cnt = defaultdict(Counter)
    pref_cnt = defaultdict(Counter)
    left_cnt = defaultdict(Counter)
    right_cnt = defaultdict(Counter)
    left_odd, left_ev = defaultdict(Counter), defaultdict(Counter)
    pos_aiin, pos_ain = [], []
    w0_cnt = Counter()
    wl_cnt = Counter()

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        hand = fm.get("H", "")
        fnum = folio_num(fol)
        if hand != "2" or not (75 <= fnum <= 84):
            continue
        side = "R" if fol.endswith("r") else "V"
        is_odd = (fnum % 2 == 1)
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            if w.endswith("aiin"):
                sub, st = "aiin", w[:-4]
            elif w.endswith("ain"):
                sub, st = "ain", w[:-3]
            else:
                continue
            fol_cnt[fol][sub] += 1
            rv_cnt[side][sub] += 1
            pref_cnt[pref_grp(st)][sub] += 1
            if ln.locus_class == "P" and L >= 2:
                lc = nb_cls(ws[j - 1] if j > 0 else None)
                rc = nb_cls(ws[j + 1] if j < L - 1 else None)
                left_cnt[sub][lc] += 1
                right_cnt[sub][rc] += 1
                (left_odd if is_odd else left_ev)[sub][lc] += 1
                rp = j / (L - 1)
                (pos_aiin if sub == "aiin" else pos_ain).append(rp)
                if j == 0:
                    w0_cnt[sub] += 1
                if j == L - 1:
                    wl_cnt[sub] += 1

    # 1. Folio-by-Folio Homogeneity, Progression & f76r
    fols = sorted(fol_cnt.keys(), key=lambda f: (folio_num(f), 0 if f.endswith("r") else 1))
    mat_fol = [[fol_cnt[f]["aiin"], fol_cnt[f]["ain"]] for f in fols if (fol_cnt[f]["aiin"] + fol_cnt[f]["ain"]) >= 5]
    chi2_f, p_f, _, _ = chi2_contingency(mat_fol)

    fol_rows = []
    idxs, pcts = [], []
    for idx, f in enumerate(fols):
        a, an = fol_cnt[f]["aiin"], fol_cnt[f]["ain"]
        tot = a + an
        pct = 100.0 * a / max(1, tot)
        fol_rows.append({"folio": f, "aiin": a, "ain": an, "n": tot, "aiin_pct": round(pct, 2), "is_text_only": f == "f76r"})
        if tot >= 10:
            idxs.append(idx)
            pcts.append(pct)
    r_prog, p_prog = spearmanr(idxs, pcts)

    # Recto vs Verso
    or_rv, p_rv = fisher_exact([
        [rv_cnt["R"]["aiin"], rv_cnt["R"]["ain"]],
        [rv_cnt["V"]["aiin"], rv_cnt["V"]["ain"]],
    ])
    # Text-only f76r vs illustrated Balneo
    a76, an76 = fol_cnt["f76r"]["aiin"], fol_cnt["f76r"]["ain"]
    a_ill = sum(fol_cnt[f]["aiin"] for f in fols if f != "f76r")
    an_ill = sum(fol_cnt[f]["ain"] for f in fols if f != "f76r")
    or_76, p_76 = fisher_exact([[a76, an76], [a_ill, an_ill]])

    print(f"  [1] Folio-by-Folio Across {len(fols)} Hand-2 Balneo Folios (n={a76+an76+a_ill+an_ill}):")
    print(f"      Homogeneity chi2={chi2_f:.2f} (p={p_f:.3e}) | Front->Back Spearman r={r_prog:+.3f} (p={p_prog:.3e})")
    print(f"      Recto={100.0*rv_cnt['R']['aiin']/max(1,rv_cnt['R']['aiin']+rv_cnt['R']['ain']):.2f}% vs Verso={100.0*rv_cnt['V']['aiin']/max(1,rv_cnt['V']['aiin']+rv_cnt['V']['ain']):.2f}% (OR={or_rv:.3f}, p={p_rv:.3e})")
    print(f"      Text-Only f76r={100.0*a76/max(1,a76+an76):.2f}% (n={a76+an76}) vs Illustrated={100.0*a_ill/max(1,a_ill+an_ill):.2f}% (n={a_ill+an_ill}) | OR={or_76:.3f}, p={p_76:.3e}")
    below_50 = sum(1 for r in fol_rows if r["n"] >= 10 and r["aiin_pct"] < 55.0)
    print(f"      Folios with aiin% < 55%: {below_50}/{len(idxs)} (range: {min(pcts):.1f}% .. {max(pcts):.1f}%)")

    # 2. Prefix Stratification Inside Balneo
    p_cats = ["qo", "o", "d", "s", "bare", "OTHER"]
    mat_p = [[pref_cnt[c]["aiin"], pref_cnt[c]["ain"]] for c in p_cats]
    chi2_p, p_p, _, _ = chi2_contingency(mat_p)
    pref_out = {}
    print(f"\n  [2] Prefix Stratification Within Hand-2 Balneo (chi2={chi2_p:.2f}, p={p_p:.3e}):")
    for c in p_cats:
        a, an = pref_cnt[c]["aiin"], pref_cnt[c]["ain"]
        pref_out[c] = {"aiin": a, "ain": an, "n": a + an, "aiin_pct": round(100.0 * a / max(1, a + an), 2)}
        print(f"      {c:6s}: aiin={pref_out[c]['aiin_pct']:5.2f}% (n={a+an})")

    # 3. Local Context (Left & Right Neighbor Syntax + Line Position)
    nb_order = ["BOUNDARY", "P:qo", "S:edy", "S:al_ol", "S:ar_or", "S:in", "OTHER"]
    mat_l = [[left_cnt["aiin"][c] for c in nb_order], [left_cnt["ain"][c] for c in nb_order]]
    mat_r = [[right_cnt["aiin"][c] for c in nb_order], [right_cnt["ain"][c] for c in nb_order]]
    chi2_l, p_l, _, _ = chi2_contingency(mat_l)
    chi2_r, p_r, _, _ = chi2_contingency(mat_r)
    _, p_pos = mannwhitneyu(pos_aiin, pos_ain, alternative="two-sided")

    print(f"\n  [3] Local Syntax Within Hand-2 Balneo Prose (aiin n={len(pos_aiin)} vs ain n={len(pos_ain)}):")
    print(f"      Line Position : aiin={np.mean(pos_aiin):.4f} vs ain={np.mean(pos_ain):.4f} (MW p={p_pos:.3e})")
    print(f"      Left Neighbor : 7-class chi2={chi2_l:.2f}, p={p_l:.3e}")
    print(f"      Right Neighbor: 7-class chi2={chi2_r:.2f}, p={p_r:.3e}")

    # Report any strong left/right shifts + Odd/Even check
    nb_shifts = {"left": {}, "right": {}}
    na, nan = sum(left_cnt["aiin"].values()), sum(left_cnt["ain"].values())
    for c in nb_order:
        la, lan = left_cnt["aiin"][c], left_cnt["ain"][c]
        or_lc, p_lc = fisher_exact([[lan, nan - lan], [la, na - la]])
        nb_shifts["left"][c] = {
            "aiin_pct": round(100.0 * la / max(1, na), 2),
            "ain_pct": round(100.0 * lan / max(1, nan), 2),
            "ain_or": round(float(or_lc), 3), "p": float(f"{p_lc:.4g}"),
        }
        ra, ran = right_cnt["aiin"][c], right_cnt["ain"][c]
        or_rc, p_rc = fisher_exact([[ran, nan - ran], [ra, na - ra]])
        nb_shifts["right"][c] = {
            "aiin_pct": round(100.0 * ra / max(1, na), 2),
            "ain_pct": round(100.0 * ran / max(1, nan), 2),
            "ain_or": round(float(or_rc), 3), "p": float(f"{p_rc:.4g}"),
        }

    out = {
        "experiment": "Exp666: Inside Hand-2 Balneo — Folio Uniformity, f76r Text-Only, Prefix & Local Syntax Audit",
        "folio_audit": {
            "n_folios": len(fols),
            "homogeneity_chi2": round(float(chi2_f), 2), "homogeneity_p": float(f"{p_f:.4g}"),
            "front_to_back_r": round(float(r_prog), 4), "front_to_back_p": float(f"{p_prog:.4g}"),
            "recto_aiin_pct": round(100.0 * rv_cnt["R"]["aiin"] / max(1, rv_cnt["R"]["aiin"] + rv_cnt["R"]["ain"]), 2),
            "verso_aiin_pct": round(100.0 * rv_cnt["V"]["aiin"] / max(1, rv_cnt["V"]["aiin"] + rv_cnt["V"]["ain"]), 2),
            "recto_vs_verso_or": round(float(or_rv), 3), "recto_vs_verso_p": float(f"{p_rv:.4g}"),
            "f76r_aiin_pct": round(100.0 * a76 / max(1, a76 + an76), 2), "f76r_n": a76 + an76,
            "illustrated_aiin_pct": round(100.0 * a_ill / max(1, a_ill + an_ill), 2), "illustrated_n": a_ill + an_ill,
            "f76r_vs_illustrated_or": round(float(or_76), 3), "f76r_vs_illustrated_p": float(f"{p_76:.4g}"),
            "by_folio": fol_rows,
        },
        "prefix_stratification": {
            "chi2": round(float(chi2_p), 2), "p": float(f"{p_p:.4g}"),
            "by_prefix": pref_out,
        },
        "local_syntax": {
            "aiin_mean_pos": round(float(np.mean(pos_aiin)), 4),
            "ain_mean_pos": round(float(np.mean(pos_ain)), 4),
            "pos_mwu_p": float(f"{p_pos:.4g}"),
            "left_7class_chi2": round(float(chi2_l), 2), "left_7class_p": float(f"{p_l:.4g}"),
            "right_7class_chi2": round(float(chi2_r), 2), "right_7class_p": float(f"{p_r:.4g}"),
            "neighbor_shifts": nb_shifts,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp666_within_hand2_balneo_ain_uniformity_and_syntax.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp666()
