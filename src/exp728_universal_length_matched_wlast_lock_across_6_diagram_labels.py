#!/usr/bin/env python3
"""
Exp728 (Solid 1): Universal Length-Matched W_last Nominal Lock Across All 6 Diagram Label Classes
=================================================================================================
Exp726 proved the 24 Pharma @Lf bridge hubs obey a strong length-matched W_last lock in prose
(len==3 OR=4.26, len>=4 OR=5.72, MH OR=2.30) and repel -edy/-ey (MH OR=0.24).
Here we test ALL 6 physical diagram label classes (@Lf Pharma Plants, @Lc Pharma Jars,
@Ln Balneo Nymphs, @Lt Balneo Tubes, @Lz Zodiac Nymphs, @Ls Astro Stars) on their pure-content
stems (not in Top-30, len>=2, 2<=prose_cnt<=50) under strict stem-length stratification!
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


def run_exp728() -> dict:
    print("=== Exp728: Universal Length-Matched W_last Lock Across All 6 Diagram Label Classes ===")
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
            occ_by_stem[st].append((idx == L - 1, sf in ("edy", "ey", "dy")))

    top30 = {w for w, _ in prose_cnt.most_common(30)}
    univ = {w for w, c in prose_cnt.items() if w not in top30 and 2 <= c <= 50}

    label_specs = [
        ("Lf_Pharma_Plants", lambda r: r.section == "P" and r.locus_type.endswith("Lf")),
        ("Lc_Pharma_Jars", lambda r: r.section == "P" and r.locus_type.endswith("Lc")),
        ("Ln_Balneo_Nymphs", lambda r: r.section == "B" and r.locus_type.endswith("Ln")),
        ("Lt_Balneo_Tubes", lambda r: r.section == "B" and r.locus_type.endswith("Lt")),
        ("Lz_Zodiac_Nymphs", lambda r: r.section == "Z" and r.locus_type.endswith("Lz")),
        ("Ls_Astro_Stars", lambda r: r.section in ("A", "C", "S") and r.locus_type.endswith("Ls")),
    ]

    all_label_stems = set()
    class_stems = {}
    for cname, pred in label_specs:
        sts = set()
        for r in meta_lines:
            if pred(r):
                for tok in r.tokens:
                    st = ms_split(tok.word)[0]
                    if st in univ and len(st) >= 2:
                        sts.add(st)
        class_stems[cname] = sorted(sts)
        all_label_stems |= sts

    ctrl = sorted(w for w in (univ - all_label_stems) if prose_cnt[w] >= 5)
    bins = [("len2", lambda s: len(s) == 2), ("len3", lambda s: len(s) == 3), ("len4p", lambda s: len(s) >= 4)]

    results = {}
    n_sig_wl = 0
    n_sig_ed = 0
    for cname, _ in label_specs:
        sts = class_stems[cname]
        wl_tabs, ed_tabs = [], []
        for _, pred in bins:
            bs = [s for s in sts if pred(s)]
            cs = [s for s in ctrl if pred(s)]
            bo = [r for s in bs for r in occ_by_stem[s]]
            co = [r for s in cs for r in occ_by_stem[s]]
            if bo and co:
                bwl = sum(1 for r in bo if r[0])
                cwl = sum(1 for r in co if r[0])
                bed = sum(1 for r in bo if r[1])
                ced = sum(1 for r in co if r[1])
                wl_tabs.append([[bwl, len(bo) - bwl], [cwl, len(co) - cwl]])
                ed_tabs.append([[bed, len(bo) - bed], [ced, len(co) - ced]])

        mh_wl = mantel_haenszel_or(wl_tabs) if wl_tabs else 1.0
        mh_ed = mantel_haenszel_or(ed_tabs) if ed_tabs else 1.0

        # Pooled len>=3 exact Fisher test (zero short-stem confound)
        b3 = [r for s in sts if len(s) >= 3 for r in occ_by_stem[s]]
        c3 = [r for s in ctrl if len(s) >= 3 for r in occ_by_stem[s]]
        if b3 and c3:
            b3_wl = sum(1 for r in b3 if r[0])
            c3_wl = sum(1 for r in c3 if r[0])
            b3_ed = sum(1 for r in b3 if r[1])
            c3_ed = sum(1 for r in c3 if r[1])
            or3_wl, p3_wl = fisher_exact([[b3_wl, len(b3) - b3_wl], [c3_wl, len(c3) - c3_wl]])
            or3_ed, p3_ed = fisher_exact([[b3_ed, len(b3) - b3_ed], [c3_ed, len(c3) - c3_ed]])
        else:
            or3_wl, p3_wl, or3_ed, p3_ed = 1.0, 1.0, 1.0, 1.0

        if or3_wl > 1.0 and p3_wl < 0.05:
            n_sig_wl += 1
        if or3_ed < 1.0 and p3_ed < 0.05:
            n_sig_ed += 1

        results[cname] = {
            "n_stems_in_prose": len(sts),
            "n_occ_len3p": len(b3),
            "mh_wlast_or": round(mh_wl, 3),
            "mh_edy_ey_or": round(mh_ed, 3),
            "len3p_wlast_or": round(float(or3_wl), 3),
            "len3p_wlast_p": float(p3_wl),
            "len3p_edy_ey_or": round(float(or3_ed), 3),
            "len3p_edy_ey_p": float(p3_ed),
        }
        print(
            f"  {cname:18s} (stems={len(sts):3d}, occ3+={len(b3):4d}): "
            f"MH_Wlast={mh_wl:.2f} (len3+ OR={or3_wl:.2f}, p={p3_wl:.2e}) | "
            f"MH_edy={mh_ed:.2f} (len3+ OR={or3_ed:.2f}, p={p3_ed:.2e})"
        )

    out = {
        "experiment": "Exp728_Universal_Length_Matched_Wlast_Lock_Across_6_Diagram_Labels",
        "classes": results,
        "summary": {
            "n_classes_sig_wlast_of_6": n_sig_wl,
            "n_classes_sig_repel_edy_of_6": n_sig_ed,
            "lf_len3p_wlast_or": results["Lf_Pharma_Plants"]["len3p_wlast_or"],
            "lf_len3p_wlast_p": results["Lf_Pharma_Plants"]["len3p_wlast_p"],
            "lz_len3p_wlast_or": results["Lz_Zodiac_Nymphs"]["len3p_wlast_or"],
            "lz_len3p_wlast_p": results["Lz_Zodiac_Nymphs"]["len3p_wlast_p"],
            "ls_len3p_wlast_or": results["Ls_Astro_Stars"]["len3p_wlast_or"],
            "ls_len3p_wlast_p": results["Ls_Astro_Stars"]["len3p_wlast_p"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp728_universal_length_matched_wlast_lock_across_6_diagram_labels.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp728()
