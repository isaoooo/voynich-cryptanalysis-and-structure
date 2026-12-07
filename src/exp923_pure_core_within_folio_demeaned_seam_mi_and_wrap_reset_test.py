#!/usr/bin/env python3
"""
Exp923 ([Hole L4-2 / L3-1]): Within-Folio Demeaned Audit of Exp920's Pure-Core
29.6% Seam MI & +21.6% Line-Wrap Carryover
==============================================================================
Exp920 showed that stripping all 18x18 affixes down to pure bare core stems
still left 29.6% of raw within-line Seam MI (0.05571b, z=+107.2, led by
`-e -> e-` 34.0%) AND lifted mid-paragraph line-wrap retention from 2.1% (NULL)
to +21.6% (z=+2.7).

Critical confound test:
  Exp920 pooled all sections/folios together, so adjacent words on the same
  folio share the folio's Currier A/B dialect (`e`-rich vs `o/a`-rich).
  Here we test:
    1. Strictly WITHIN-FOLIO shuffled null (shuffling b[0] ONLY inside the
       same folio) for Raw, 7buf, and Pure Core 18x18 on both InLine & Wrap!
    2. Section-stratified breakdown (Currier A, Currier B, Herbal A, Balneo,
       Stars) under strictly within-folio shuffling.
    3. Within-folio demeaned `-e -> e-` lift vs pooled lift.

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def mutual_info(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n < 20:
        return 0.0
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    mi = 0.0
    for (a, b), c in cab.items():
        mi += (c / n) * math.log2((c * n) / (ca[a] * cb[b]))
    return mi


def within_folio_excess_mi(
    folio_pairs: dict[str, list[tuple[str, str]]],
    n_shuf: int = 50,
    seed: int = 923,
) -> dict:
    all_pairs = [p for ps in folio_pairs.values() for p in ps]
    if len(all_pairs) < 40:
        return {"n_pairs": len(all_pairs), "raw_mi": 0.0, "wf_null_mi": 0.0, "wf_excess_mi": 0.0, "wf_z": 0.0, "wf_p": 1.0}
    obs = mutual_info(all_pairs)
    rng = np.random.default_rng(seed)

    # Pre-extract per-folio a/b lists
    fol_ab = [( [a for a, _ in ps], [b for _, b in ps] ) for ps in folio_pairs.values() if ps]
    shufs = []
    for _ in range(n_shuf):
        spairs = []
        for al, bl in fol_ab:
            bp = list(bl)
            rng.shuffle(bp)
            spairs.extend(zip(al, bp))
        shufs.append(mutual_info(spairs))
    sm = float(np.mean(shufs))
    sd = float(np.std(shufs))
    ge = sum(1 for v in shufs if v >= obs)
    pval = (ge + 1) / (n_shuf + 1)
    return {
        "n_pairs": len(all_pairs),
        "raw_mi": round(obs, 5),
        "wf_null_mi": round(sm, 5),
        "wf_excess_mi": round(obs - sm, 5),
        "wf_z": round((obs - sm) / max(sd, 1e-6), 2),
        "wf_p": round(pval, 4),
    }


def ee_lift_within_folio(folio_pairs: dict[str, list[tuple[str, str]]]) -> dict:
    all_p = [p for ps in folio_pairs.values() for p in ps]
    n = len(all_p)
    obs_ee = sum(1 for a, b in all_p if a == "e" and b == "e")
    ca_e = sum(1 for a, _ in all_p if a == "e")
    cb_e = sum(1 for _, b in all_p if b == "e")
    pooled_exp = (ca_e * cb_e) / max(n, 1)

    wf_exp = 0.0
    for ps in folio_pairs.values():
        nf = len(ps)
        if nf == 0:
            continue
        fa = sum(1 for a, _ in ps if a == "e")
        fb = sum(1 for _, b in ps if b == "e")
        wf_exp += (fa * fb) / nf
    return {
        "obs_ee": obs_ee,
        "pooled_exp": round(pooled_exp, 1),
        "pooled_lift": round(obs_ee / max(pooled_exp, 1e-9), 3),
        "within_folio_exp": round(wf_exp, 1),
        "within_folio_lift": round(obs_ee / max(wf_exp, 1e-9), 3),
    }


def run_exp923() -> dict:
    print("=== Exp923 ([Hole L4-2/L3-1]): Within-Folio Demeaned Pure-Core Seam MI & Wrap Reset ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # Group continuous @P prose lines by (folio, section, language)
    paras = []  # (folio, section, lang, list[list[str]])
    cur_meta = None
    cur_para = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_para:
                paras.append((*cur_meta, cur_para))
                cur_para = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        meta = (r.folio, r.section, r.language)
        if cur_meta is None or r.folio != cur_meta[0] or r.is_para_start_line:
            if cur_para:
                paras.append((*cur_meta, cur_para))
            cur_para = [ws]
            cur_meta = meta
        else:
            cur_para.append(ws)
    if cur_para:
        paras.append((*cur_meta, cur_para))

    all_ws = [w for _, _, _, p in paras for ws in p for w in ws]
    cnt = Counter(all_ws)
    att5 = {w for w, c in cnt.items() if c >= 5 and len(w) >= 2}
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_7buf(w: str) -> str:
        for p in ("s", "d", "y", "t", "p", "r", "l"):
            if w.startswith(p) and len(w) > len(p) + 1 and w[len(p) :] in att5:
                return w[len(p) :]
        return w

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    modes = [
        ("00_Raw", lambda w: w),
        ("01_Strip_7buf", strip_7buf),
        ("02_Pure_Core_18x18", strip_core),
    ]

    overall = {}
    base_wf_inline = None
    core_ee_stats = {}

    for mname, fn in modes:
        in_by_fol = defaultdict(list)
        wr_by_fol = defaultdict(list)
        for fol, sec, lang, p in paras:
            tp = [[fn(w) for w in ws] for ws in p]
            for li, ws in enumerate(tp):
                for a, b in zip(ws, ws[1:]):
                    in_by_fol[fol].append((a[-1], b[0]))
                if li + 1 < len(tp):
                    wr_by_fol[fol].append((ws[-1][-1], tp[li + 1][0][0]))

        in_res = within_folio_excess_mi(in_by_fol, n_shuf=50, seed=923)
        wr_res = within_folio_excess_mi(wr_by_fol, n_shuf=50, seed=924)
        if base_wf_inline is None:
            base_wf_inline = in_res["wf_excess_mi"]
        ret_raw = in_res["wf_excess_mi"] / max(base_wf_inline, 1e-9) * 100.0
        wr_ret = wr_res["wf_excess_mi"] / max(in_res["wf_excess_mi"], 1e-9) * 100.0
        overall[mname] = {
            "inline": in_res,
            "wrap": wr_res,
            "wf_inline_retained_vs_raw_pct": round(ret_raw, 1),
            "wf_wrap_retention_pct": round(wr_ret, 2),
        }
        if mname == "02_Pure_Core_18x18":
            core_ee_stats["inline"] = ee_lift_within_folio(in_by_fol)
            core_ee_stats["wrap"] = ee_lift_within_folio(wr_by_fol)
        print(
            f"  [{mname:18s}] WF-Demeaned InLine MI={in_res['wf_excess_mi']:.5f}b "
            f"(z={in_res['wf_z']:+6.1f}, {ret_raw:5.1f}% Raw) | "
            f"WF-Wrap MI={wr_res['wf_excess_mi']:+.5f}b (z={wr_res['wf_z']:+4.1f}, p={wr_res['wf_p']:.3f}, ret={wr_ret:+5.1f}%)"
        )

    print(
        f"  Pure Core `-e -> e-` InLine: pooled lift={core_ee_stats['inline']['pooled_lift']:.3f}x -> "
        f"within-folio lift={core_ee_stats['inline']['within_folio_lift']:.3f}x "
        f"(Wrap: pooled={core_ee_stats['wrap']['pooled_lift']:.3f}x -> wf={core_ee_stats['wrap']['within_folio_lift']:.3f}x)"
    )

    # Stratified Pure Core within-folio audit by Currier A/B and major sections
    strata_defs = [
        ("Currier_A", lambda sec, lang: lang == "A"),
        ("Currier_B", lambda sec, lang: lang == "B"),
        ("Herbal_A", lambda sec, lang: sec == "H" and lang == "A"),
        ("Balneo", lambda sec, lang: sec == "B"),
        ("Stars", lambda sec, lang: sec == "S"),
    ]
    strata = {}
    for sname, pred in strata_defs:
        in_f = defaultdict(list)
        wr_f = defaultdict(list)
        for fol, sec, lang, p in paras:
            if not pred(sec, lang):
                continue
            tp = [[strip_core(w) for w in ws] for ws in p]
            for li, ws in enumerate(tp):
                for a, b in zip(ws, ws[1:]):
                    in_f[fol].append((a[-1], b[0]))
                if li + 1 < len(tp):
                    wr_f[fol].append((ws[-1][-1], tp[li + 1][0][0]))
        ir = within_folio_excess_mi(in_f, n_shuf=50, seed=925)
        wr = within_folio_excess_mi(wr_f, n_shuf=50, seed=926)
        wret = wr["wf_excess_mi"] / max(ir["wf_excess_mi"], 1e-9) * 100.0
        strata[sname] = {"inline": ir, "wrap": wr, "wf_wrap_retention_pct": round(wret, 2)}
        print(
            f"    Stratum [{sname:10s}] Core WF-InLine={ir['wf_excess_mi']:.5f}b (z={ir['wf_z']:+5.1f}) | "
            f"WF-Wrap={wr['wf_excess_mi']:+.5f}b (z={wr['wf_z']:+4.1f}, p={wr['wf_p']:.3f}, ret={wret:+5.1f}%)"
        )

    out = {
        "experiment": "Exp923_Pure_Core_Within_Folio_Demeaned_Seam_MI_and_Wrap_Reset",
        "overall_within_folio_demeaned": overall,
        "pure_core_ee_lift": core_ee_stats,
        "pure_core_strata": strata,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp923_pure_core_within_folio_demeaned_seam_mi_and_wrap_reset_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp923()
