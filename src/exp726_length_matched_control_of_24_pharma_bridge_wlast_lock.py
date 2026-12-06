#!/usr/bin/env python3
"""
Exp726 (Solid 2): Strict Stem-Length-Matched Control of the 24 Pharma Bridge W_last Lock
========================================================================================
Exp722 showed the 24 Pharma @Lf pure-content bridge hubs sit strongly at W_last (OR=3.00,
p=4.4e-18) and avoid -edy/-ey (OR=0.14, p=1.5e-27). Because many of the 24 hubs are short
2-char stems (ls, ld, an, tc, pc), this experiment tests whether W_last enrichment and
-edy/-ey avoidance survive strict stem-length stratification (len==2, len==3, len>=4) and
computes the Mantel-Haenszel length-stratified common Odds Ratio!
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
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def mantel_haenszel_or(tables: list[list[list[int]]]) -> float:
    num = den = 0.0
    for tab in tables:
        a, b = tab[0]
        c, d = tab[1]
        n = a + b + c + d
        if n > 0:
            num += (a * d) / n
            den += (b * c) / n
    return float(num / max(den, 1e-12))


def run_exp726() -> dict:
    print("=== Exp726: Strict Stem-Length-Matched Control of 24 Pharma Bridge W_last Lock ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    prose_cnt = Counter()
    ha_fols, q20_fols = defaultdict(set), defaultdict(set)
    occ_by_stem = defaultdict(list)

    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if not ws:
            continue
        sec = fol_sec.get(fol, "Other")
        L = len(ws)
        for idx, w in enumerate(ws):
            pr, _, sf = split_morph(w)
            st = ms_split(w)[0]
            prose_cnt[st] += 1
            if sec == "Herbal_A":
                ha_fols[st].add(fol)
            elif sec == "Stars":
                q20_fols[st].add(fol)
            occ_by_stem[st].append((idx == L - 1, sf in ("edy", "ey", "dy")))

    top30 = {w for w, _ in prose_cnt.most_common(30)}
    lf_stems = {ms_split(tok.word)[0] for r in meta_lines if r.section == "P" and r.locus_type.endswith("Lf") for tok in r.tokens if ms_split(tok.word)[0] not in top30 and len(ms_split(tok.word)[0]) >= 2}
    univ = {w for w, c in prose_cnt.items() if w not in top30 and 2 <= c <= 50}
    bridge24 = sorted(w for w in (lf_stems & univ) if ha_fols[w] and q20_fols[w])
    ctrl = sorted(w for w in (univ - lf_stems) if prose_cnt[w] >= 5)

    bins = [("len_eq_2", lambda s: len(s) == 2), ("len_eq_3", lambda s: len(s) == 3), ("len_ge_4", lambda s: len(s) >= 4)]
    strata = {}
    wl_tabs, edy_tabs = [], []
    for bname, pred in bins:
        bs = [s for s in bridge24 if pred(s)]
        cs = [s for s in ctrl if pred(s)]
        b_occ = [r for s in bs for r in occ_by_stem[s]]
        c_occ = [r for s in cs for r in occ_by_stem[s]]
        b_wl = sum(1 for r in b_occ if r[0])
        c_wl = sum(1 for r in c_occ if r[0])
        b_ed = sum(1 for r in b_occ if r[1])
        c_ed = sum(1 for r in c_occ if r[1])
        t_wl = [[b_wl, len(b_occ) - b_wl], [c_wl, len(c_occ) - c_wl]]
        t_ed = [[b_ed, len(b_occ) - b_ed], [c_ed, len(c_occ) - c_ed]]
        wl_tabs.append(t_wl)
        edy_tabs.append(t_ed)
        or_wl, p_wl = fisher_exact(t_wl)
        or_ed, p_ed = fisher_exact(t_ed)
        strata[bname] = {
            "n_bridge_stems": len(bs),
            "n_bridge_occ": len(b_occ),
            "n_ctrl_stems": len(cs),
            "n_ctrl_occ": len(c_occ),
            "bridge_wlast_pct": round(100.0 * b_wl / max(len(b_occ), 1), 2),
            "ctrl_wlast_pct": round(100.0 * c_wl / max(len(c_occ), 1), 2),
            "wlast_or": round(float(or_wl), 3),
            "wlast_p": float(p_wl),
            "bridge_edy_pct": round(100.0 * b_ed / max(len(b_occ), 1), 2),
            "ctrl_edy_pct": round(100.0 * c_ed / max(len(c_occ), 1), 2),
            "edy_or": round(float(or_ed), 3),
            "edy_p": float(p_ed),
        }
        print(
            f"  {bname:8s} ({len(bs):2d} vs {len(cs):3d} stems): "
            f"W_last {strata[bname]['bridge_wlast_pct']:5.1f}% vs {strata[bname]['ctrl_wlast_pct']:5.1f}% (OR={or_wl:.2f}, p={p_wl:.2e}) | "
            f"edy/ey {strata[bname]['bridge_edy_pct']:4.1f}% vs {strata[bname]['ctrl_edy_pct']:4.1f}% (OR={or_ed:.2f}, p={p_ed:.2e})"
        )

    mh_wl = mantel_haenszel_or(wl_tabs)
    mh_ed = mantel_haenszel_or(edy_tabs)
    print(f"  Mantel-Haenszel length-stratified common OR: W_last={mh_wl:.3f} | edy/ey={mh_ed:.3f}")

    out = {
        "experiment": "Exp726_Length_Matched_Control_of_24_Pharma_Bridge_Wlast_Lock",
        "strata": strata,
        "mh_common_or_wlast": round(mh_wl, 3),
        "mh_common_or_edy_ey": round(mh_ed, 3),
        "summary": {
            "mh_wlast_or": round(mh_wl, 3),
            "mh_edy_ey_or": round(mh_ed, 3),
            "len2_wlast_or": strata["len_eq_2"]["wlast_or"],
            "len2_wlast_p": strata["len_eq_2"]["wlast_p"],
            "len3_wlast_or": strata["len_eq_3"]["wlast_or"],
            "len3_wlast_p": strata["len_eq_3"]["wlast_p"],
            "len4_wlast_or": strata["len_ge_4"]["wlast_or"],
            "len4_wlast_p": strata["len_ge_4"]["wlast_p"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp726_length_matched_control_of_24_pharma_bridge_wlast_lock.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp726()
