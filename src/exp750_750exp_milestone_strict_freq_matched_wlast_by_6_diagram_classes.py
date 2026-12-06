#!/usr/bin/env python3
"""
Exp750 (Solid 2 — 750-Experiment Milestone): Strict Frequency-Matched (5..50)
Diagram W_last Lock Broken Down by Each of the 6 Physical Diagram Classes
=============================================================================
Exp737 vindicated the pooled diagram-label W_last lock under strictly identical
5..50 frequency bands on both sides (OR=2.63, p=1.01e-12; MH 5+ OR=2.754).
Here we test EACH of the 6 physical diagram classes individually (Lf, Lc, Lt,
Ln, Lz, Ls) plus Non-Pharma Pooled (Lt+Ln+Lz+Ls) under the exact same strict
5..50 frequency-matched protocol (len>=3, zero-m, NoTop30)!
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


def run_exp750() -> dict:
    print("=== Exp750 (750-Exp Milestone): Strict 5..50 Freq-Matched W_last Lock by 6 Diagram Classes ===")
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
    classes = ("Lf", "Lc", "Lt", "Ln", "Lz", "Ls")
    cls_stems = {c: set() for c in classes}
    for r in meta_lines:
        for c in classes:
            if r.locus_type.endswith(c):
                for tok in r.tokens:
                    st = ms_split(tok.word)[0]
                    if st not in top30 and len(st) >= 3:
                        cls_stems[c].add(st)

    all_lab_stems = set().union(*cls_stems.values())
    non_pharma_stems = cls_stems["Lt"] | cls_stems["Ln"] | cls_stems["Lz"] | cls_stems["Ls"]
    bands = [("f5_10", 5, 10), ("f11_20", 11, 20), ("f21_50", 21, 50)]

    def eval_class(name: str, target_set: set[str]) -> dict:
        wl_tabs, ed_tabs = [], []
        tot_b, tot_c = [], []
        n_stems = 0
        for _, lo, hi in bands:
            pool = {w for w, cnt in prose_cnt.items() if w not in top30 and len(w) >= 3 and lo <= cnt <= hi}
            ls = sorted(pool & target_set)
            cs = sorted(pool - all_lab_stems)
            n_stems += len(ls)
            bo = [r for s in ls for r in occ_by_stem[s]]
            co = [r for s in cs for r in occ_by_stem[s]]
            tot_b.extend(bo)
            tot_c.extend(co)
            b_wl, c_wl = sum(r[0] for r in bo), sum(r[0] for r in co)
            b_ed, c_ed = sum(r[1] for r in bo), sum(r[1] for r in co)
            if bo and co:
                wl_tabs.append([[b_wl, len(bo) - b_wl], [c_wl, len(co) - c_wl]])
                ed_tabs.append([[b_ed, len(bo) - b_ed], [c_ed, len(co) - c_ed]])
        b_wl, c_wl = sum(r[0] for r in tot_b), sum(r[0] for r in tot_c)
        b_ed, c_ed = sum(r[1] for r in tot_b), sum(r[1] for r in tot_c)
        or_wl, p_wl = fisher_exact([[b_wl, len(tot_b) - b_wl], [c_wl, len(tot_c) - c_wl]]) if tot_b else (1.0, 1.0)
        or_ed, p_ed = fisher_exact([[b_ed, len(tot_b) - b_ed], [c_ed, len(tot_c) - c_ed]]) if tot_b else (1.0, 1.0)
        mh_wl = mantel_haenszel_or(wl_tabs) if wl_tabs else 1.0
        mh_ed = mantel_haenszel_or(ed_tabs) if ed_tabs else 1.0
        res = {
            "n_stems_5_50": n_stems,
            "n_occ": len(tot_b),
            "lab_wlast_pct": round(100.0 * b_wl / max(len(tot_b), 1), 2),
            "ctrl_wlast_pct": round(100.0 * c_wl / max(len(tot_c), 1), 2),
            "pooled_wlast_or": round(float(or_wl), 3),
            "pooled_wlast_p": float(p_wl),
            "mh_wlast_or": round(float(mh_wl), 3),
            "pooled_edy_or": round(float(or_ed), 3),
            "pooled_edy_p": float(p_ed),
            "mh_edy_or": round(float(mh_ed), 3),
        }
        print(
            f"  {name:18s} (stems={n_stems:2d}, occ={len(tot_b):4d}): "
            f"W_last {res['lab_wlast_pct']:5.1f}% vs {res['ctrl_wlast_pct']:5.1f}% (OR={or_wl:.2f}, MH={mh_wl:.2f}, p={p_wl:.2e}) | "
            f"edy OR={or_ed:.2f} (p={p_ed:.2e})"
        )
        return res

    per_class = {c: eval_class(c, cls_stems[c]) for c in classes}
    non_pharma = eval_class("NonPharma_4Class", non_pharma_stems)
    n_sig_05 = sum(1 for c in classes if per_class[c]["pooled_wlast_p"] < 0.05 and per_class[c]["pooled_wlast_or"] > 1.0)
    n_pos_or = sum(1 for c in classes if per_class[c]["mh_wlast_or"] > 1.5)
    print(f"  Summary: {n_sig_05}/6 classes p<0.05 | {n_pos_or}/6 classes MH OR > 1.5 | Non-Pharma 4-class OR={non_pharma['pooled_wlast_or']} (p={non_pharma['pooled_wlast_p']:.2e})")

    out = {
        "experiment": "Exp750_750Exp_Milestone_Strict_FreqMatched_Wlast_By_6_Diagram_Classes",
        "milestone": "750-Experiment Milestone",
        "per_class": per_class,
        "non_pharma_pooled": non_pharma,
        "summary": {
            "n_classes_sig_05_of_6": n_sig_05,
            "n_classes_mh_gt_15_of_6": n_pos_or,
            "non_pharma_wlast_or": non_pharma["pooled_wlast_or"],
            "non_pharma_wlast_p": non_pharma["pooled_wlast_p"],
            "non_pharma_mh_or": non_pharma["mh_wlast_or"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp750_750exp_milestone_strict_freq_matched_wlast_by_6_diagram_classes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp750()
