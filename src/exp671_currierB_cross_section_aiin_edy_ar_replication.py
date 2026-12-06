#!/usr/bin/env python3
"""
Exp671 (堅実1・W4): Does Balneo's `aiin% <-> -edy / -ar` 2-Register Coupling (`Exp668`) Replicate
Across ALL Currier-B Sections (Stars `S` & Herbal-B `H_B`)?
=================================================================================================
Exp668 discovered that inside Hand-2 Balneo (20 folios), folio `aiin%` strongly tracks 2-register
composition: `-edy%` (r=+0.678, p=0.0010) vs `-ar%` (r=-0.644, p=0.0022), holding identically
even after removing 100% of `qo-` stems (r=+0.627 / -0.608).

Here we test whether this exact coupling is Balneo-specific OR a universal Currier-B law across:
  1. Hand-2 Balneo (`B`, n=20 folios) — reference from Exp668
  2. Hand-3 Stars/Recipes (`S`, n=23 folios) — single-scribe unseen section!
  3. Herbal-B (`H_B`, n~28 folios with >=8 aiin/ain tokens) — multi-scribe (H2/H3/H5) + H2-only!
  4. Pooled Currier-B (section-demeaned residuals so cross-section means cannot confound!) +
     blind Odd vs Even folio split replication!
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def run_exp671() -> dict:
    print("=" * 72)
    print("EXP 671: DOES BALNEO'S aiin% <-> -edy/-ar COUPLING REPLICATE IN S & H_B?")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_ws = defaultdict(list)
    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        if fm.get("L") == "B":
            fol_ws[fol].extend(t.word for t in ln.tokens)

    rows = []
    for f in sorted(fol_ws):
        ws = fol_ws[f]
        nt = len(ws)
        if nt < 40:
            continue
        fm = fmeta.get(f, {})
        sec = fm.get("I", "")
        hand = fm.get("H", "")
        # Include f76r (I=T, H=2) in B as in Exp668
        if f == "f76r":
            sec_key = "B"
        elif sec == "H":
            sec_key = "H_B"
        elif sec in ("B", "S"):
            sec_key = sec
        else:
            continue

        aiin = sum(1 for w in ws if w.endswith("aiin"))
        ain = sum(1 for w in ws if w.endswith("ain") and not w.endswith("aiin"))
        if (aiin + ain) < 6:
            continue
        aiin_nq = sum(1 for w in ws if w.endswith("aiin") and not w.startswith("qo"))
        ain_nq = sum(1 for w in ws if w.endswith("ain") and not w.endswith("aiin") and not w.startswith("qo"))

        qo_p = 100.0 * sum(1 for w in ws if w.startswith("qo")) / nt
        edy_p = 100.0 * sum(1 for w in ws if w.endswith(("edy", "eedy"))) / nt
        ey_p = 100.0 * sum(1 for w in ws if w.endswith(("ey", "eey")) and not w.endswith(("edy", "eedy"))) / nt
        ol_p = 100.0 * sum(1 for w in ws if w.endswith("ol")) / nt
        ar_p = 100.0 * sum(1 for w in ws if w.endswith("ar")) / nt
        in_p = 100.0 * sum(1 for w in ws if w.endswith(("in", "n"))) / nt
        comm_a = (qo_p + edy_p) - (ol_p + ar_p + ey_p)

        rows.append({
            "folio": f, "sec": sec_key, "hand": f"H{hand}", "is_odd": (folio_num(f) % 2 == 1),
            "aiin_n": aiin + ain,
            "aiin_pct": 100.0 * aiin / (aiin + ain),
            "aiin_noqo_pct": 100.0 * aiin_nq / max(1, aiin_nq + ain_nq),
            "edy_pct": edy_p, "ar_pct": ar_p, "ol_pct": ol_p, "ey_pct": ey_p,
            "qo_pct": qo_p, "in_n_pct": in_p, "comm_a": comm_a,
        })

    feats = ["edy_pct", "ar_pct", "comm_a", "ol_pct", "ey_pct", "qo_pct", "in_n_pct"]

    def eval_subset(sub: list[dict], demean_by_sec: bool = False) -> dict:
        if len(sub) < 6:
            return {"n_folios": len(sub)}
        y = np.array([r["aiin_pct"] for r in sub], dtype=np.float64)
        ynq = np.array([r["aiin_noqo_pct"] for r in sub], dtype=np.float64)
        if demean_by_sec:
            secs = [r["sec"] for r in sub]
            for s in set(secs):
                idx = [i for i, x in enumerate(secs) if x == s]
                y[idx] -= y[idx].mean()
                ynq[idx] -= ynq[idx].mean()
        out_f = {}
        for k in feats:
            x = np.array([r[k] for r in sub], dtype=np.float64)
            if demean_by_sec:
                secs = [r["sec"] for r in sub]
                for s in set(secs):
                    idx = [i for i, sx in enumerate(secs) if sx == s]
                    x[idx] -= x[idx].mean()
            ra, pa = spearmanr(x, y)
            rn, pn = spearmanr(x, ynq)
            out_f[k] = {
                "all_r": round(float(ra), 4), "all_p": float(f"{pa:.4g}"),
                "noqo_r": round(float(rn), 4), "noqo_p": float(f"{pn:.4g}"),
            }
        return {"n_folios": len(sub), "correlations": out_f}

    subsets = {
        "Balneo_B_H2": ([r for r in rows if r["sec"] == "B"], False),
        "Stars_S_H3": ([r for r in rows if r["sec"] == "S" and r["hand"] == "H3"], False),
        "HerbalB_All": ([r for r in rows if r["sec"] == "H_B"], False),
        "HerbalB_H2_only": ([r for r in rows if r["sec"] == "H_B" and r["hand"] == "H2"], False),
        "CurB_Pooled_SecDemeaned": (rows, True),
        "CurB_Odd_SecDemeaned": ([r for r in rows if r["is_odd"]], True),
        "CurB_Even_SecDemeaned": ([r for r in rows if not r["is_odd"]], True),
    }

    res = {}
    for nm, (sub, dm) in subsets.items():
        d = eval_subset(sub, demean_by_sec=dm)
        res[nm] = d
        c = d.get("correlations", {})
        if c:
            print(
                f"  {nm:24s} (n={d['n_folios']:2d}): "
                f"-edy r={c['edy_pct']['all_r']:+.3f} (p={c['edy_pct']['all_p']:.2e}, noqo={c['edy_pct']['noqo_r']:+.3f}) | "
                f"-ar r={c['ar_pct']['all_r']:+.3f} (p={c['ar_pct']['all_p']:.2e}) | "
                f"CommA r={c['comm_a']['all_r']:+.3f} (p={c['comm_a']['all_p']:.2e})"
            )

    out = {
        "experiment": "Exp671: Cross-Section Replication of Balneo's aiin% <-> -edy/-ar 2-Register Coupling Across Currier-B (B, S, H_B)",
        "subsets": res,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp671_currierB_cross_section_aiin_edy_ar_replication.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp671()
