#!/usr/bin/env python3
"""
Exp737 (Solid 1): Strict Frequency-Matched Re-Audit of the Diagram-Label W_last Lock
====================================================================================
Exp734 caught a frequency-floor confound in Exp728/731 (diagram labels included prose_cnt
2..4 while controls required >=5). Here we enforce 100% IDENTICAL frequency bands on BOTH
sides (2..4 vs 2..4, 5..10 vs 5..10, 11..20 vs 11..20, 21..50 vs 21..50; len>=3, zero-m)
and compute the exact Mantel-Haenszel frequency-stratified common OR for W_last and -edy/-ey!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp726_length_matched_control_of_24_pharma_bridge_wlast_lock import mantel_haenszel_or


def run_exp737() -> dict:
    print("=== Exp737: Strict Frequency-Matched Re-Audit of Diagram-Label W_last Lock ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    prose_cnt = Counter()
    occ_by_stem = defaultdict(list)
    for _, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if not ws:
            continue
        L = len(ws)
        for idx, w in enumerate(ws):
            _, _, sf = split_morph(w)
            st = ms_split(w)[0]
            prose_cnt[st] += 1
            if not (w.endswith("m") or w.endswith("g")):
                occ_by_stem[st].append((idx == L - 1, sf in ("edy", "ey", "dy")))

    top30 = {w for w, _ in prose_cnt.most_common(30)}
    label_stems = set()
    for r in meta_lines:
        if any(r.locus_type.endswith(s) for s in ("Lf", "Lc", "Ln", "Lt", "Lz", "Ls")):
            for tok in r.tokens:
                st = ms_split(tok.word)[0]
                if st not in top30 and len(st) >= 3:
                    label_stems.add(st)

    bands = [("f2_4", 2, 4), ("f5_10", 5, 10), ("f11_20", 11, 20), ("f21_50", 21, 50)]
    strata = {}
    wl_tabs_all, ed_tabs_all = [], []
    wl_tabs_5p, ed_tabs_5p = [], []

    for bname, lo, hi in bands:
        pool = {w for w, c in prose_cnt.items() if w not in top30 and len(w) >= 3 and lo <= c <= hi}
        ls = sorted(pool & label_stems)
        cs = sorted(pool - label_stems)
        bo = [r for s in ls for r in occ_by_stem[s]]
        co = [r for s in cs for r in occ_by_stem[s]]
        b_wl = sum(1 for r in bo if r[0])
        c_wl = sum(1 for r in co if r[0])
        b_ed = sum(1 for r in bo if r[1])
        c_ed = sum(1 for r in co if r[1])
        t_wl = [[b_wl, len(bo) - b_wl], [c_wl, len(co) - c_wl]]
        t_ed = [[b_ed, len(bo) - b_ed], [c_ed, len(co) - c_ed]]
        wl_tabs_all.append(t_wl)
        ed_tabs_all.append(t_ed)
        if lo >= 5:
            wl_tabs_5p.append(t_wl)
            ed_tabs_5p.append(t_ed)
        or_wl, p_wl = fisher_exact(t_wl)
        or_ed, p_ed = fisher_exact(t_ed)
        strata[bname] = {
            "n_lab_stems": len(ls),
            "n_ctrl_stems": len(cs),
            "lab_wlast_pct": round(100.0 * b_wl / max(len(bo), 1), 2),
            "ctrl_wlast_pct": round(100.0 * c_wl / max(len(co), 1), 2),
            "wlast_or": round(float(or_wl), 3),
            "wlast_p": float(p_wl),
            "lab_edy_pct": round(100.0 * b_ed / max(len(bo), 1), 2),
            "ctrl_edy_pct": round(100.0 * c_ed / max(len(co), 1), 2),
            "edy_or": round(float(or_ed), 3),
            "edy_p": float(p_ed),
        }
        print(
            f"  {bname:6s} ({len(ls):3d} vs {len(cs):4d} stems): "
            f"W_last {strata[bname]['lab_wlast_pct']:5.1f}% vs {strata[bname]['ctrl_wlast_pct']:5.1f}% (OR={or_wl:.2f}, p={p_wl:.2e}) | "
            f"edy/ey {strata[bname]['lab_edy_pct']:4.1f}% vs {strata[bname]['ctrl_edy_pct']:4.1f}% (OR={or_ed:.2f}, p={p_ed:.2e})"
        )

    mh_wl_all = mantel_haenszel_or(wl_tabs_all)
    mh_wl_5p = mantel_haenszel_or(wl_tabs_5p)
    mh_ed_all = mantel_haenszel_or(ed_tabs_all)
    mh_ed_5p = mantel_haenszel_or(ed_tabs_5p)

    # Pooled exact 5..50 Fisher on BOTH sides
    p5_b = [r for bname, lo, hi in bands if lo >= 5 for s in sorted({w for w, c in prose_cnt.items() if w not in top30 and len(w) >= 3 and lo <= c <= hi} & label_stems) for r in occ_by_stem[s]]
    p5_c = [r for bname, lo, hi in bands if lo >= 5 for s in sorted({w for w, c in prose_cnt.items() if w not in top30 and len(w) >= 3 and lo <= c <= hi} - label_stems) for r in occ_by_stem[s]]
    or5_wl, p5_wl = fisher_exact([[sum(r[0] for r in p5_b), len(p5_b) - sum(r[0] for r in p5_b)], [sum(r[0] for r in p5_c), len(p5_c) - sum(r[0] for r in p5_c)]])
    or5_ed, p5_ed = fisher_exact([[sum(r[1] for r in p5_b), len(p5_b) - sum(r[1] for r in p5_b)], [sum(r[1] for r in p5_c), len(p5_c) - sum(r[1] for r in p5_c)]])

    print(f"  Pooled strict 5..50 BOTH sides: W_last OR={or5_wl:.2f} (p={p5_wl:.2e}) | edy/ey OR={or5_ed:.2f} (p={p5_ed:.2e})")
    print(f"  MH Freq-Stratified Common OR: W_last All={mh_wl_all:.3f} (5+={mh_wl_5p:.3f}) | edy/ey All={mh_ed_all:.3f} (5+={mh_ed_5p:.3f})")

    out = {
        "experiment": "Exp737_Strict_Freq_Matched_ReAudit_of_Diagram_Wlast_Lock",
        "strata": strata,
        "pooled_5_to_50_both_sides": {
            "wlast_or": round(float(or5_wl), 3),
            "wlast_p": float(p5_wl),
            "edy_or": round(float(or5_ed), 3),
            "edy_p": float(p5_ed),
        },
        "mh_wlast_all": round(mh_wl_all, 3),
        "mh_wlast_5p": round(mh_wl_5p, 3),
        "mh_edy_all": round(mh_ed_all, 3),
        "mh_edy_5p": round(mh_ed_5p, 3),
        "summary": {
            "mh_wlast_all": round(mh_wl_all, 3),
            "mh_wlast_5p": round(mh_wl_5p, 3),
            "pooled_5_50_wlast_or": round(float(or5_wl), 3),
            "pooled_5_50_wlast_p": float(p5_wl),
            "pooled_5_50_edy_or": round(float(or5_ed), 3),
            "pooled_5_50_edy_p": float(p5_ed),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp737_strict_freq_matched_reaudit_of_diagram_wlast_lock.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp737()
