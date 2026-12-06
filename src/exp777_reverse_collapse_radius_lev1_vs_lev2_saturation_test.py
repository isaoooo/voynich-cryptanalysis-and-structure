#!/usr/bin/env python3
"""
Exp777 (Solid 2): Zero-Leakage Reverse-Collapse Radius Sweep (r=0 Raw vs
r=1 Lev==1 vs r=2 Lev<=2) on MS 408 vs Abjad Medieval Latin
=========================================================================
Exp775 showed that zero-leakage Odd-only / Even-only reverse-collapse at
Lev==1 BOOSTED MS 408 blind Odd->Even cosine (+31.2%, p=0.0033) & Top-1
retrieval (2.66% -> 4.26%, 1.60x) while CRUSHING Abjad Latin Top-1 (-10.6pp).

Here we sweep radius r = 0 (Raw), r = 1 (Lev==1), and r = 2 (Lev<=2,
preferring Lev==1 active parents before Lev==2) to determine whether MS 408's
true local mutation radius is strictly 1 char or extends to 2 chars!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev
from exp769_whole_ms_nontop100_orthodist_topic_and_latin_control import lofo_centroid_acc
from exp770_770exp_milestone_length_matched_abjad_latin_and_lev1_control import to_abjad
from exp775_775exp_milestone_reverse_collapse_s2_to_active_parent_test import eval_odd_even_retrieval


def run_radius_sweep(docs_lines: list[tuple[str, list[list[str]]]]) -> dict:
    all_cnt = Counter(w for _, lns in docs_lines for ln in lns for w in ln if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = top100 - top30

    p1_map, p2_map = {}, {}
    for s in all_cnt:
        if s in top100 or len(s) < 3:
            continue
        ps1 = [t for t in r31_100 if lev(s, t) == 1]
        if ps1:
            p1_map[s] = ps1
        else:
            ps2 = [t for t in r31_100 if lev(s, t) == 2]
            if ps2:
                p2_map[s] = ps2

    def collapse_half(ws: list[str], radius: int) -> list[str]:
        if radius == 0:
            return ws
        active = {w for w in ws if w in r31_100}
        out = []
        for w in ws:
            if w in p1_map:
                ps = [p for p in p1_map[w] if p in active]
                if ps:
                    out.append(max(ps, key=lambda x: all_cnt[x]))
                    continue
            if radius >= 2 and w in p2_map:
                ps = [p for p in p2_map[w] if p in active]
                if ps:
                    out.append(max(ps, key=lambda x: all_cnt[x]))
                    continue
            out.append(w)
        return out

    results = {}
    cos_by_r = {}
    for rad in (0, 1, 2):
        odd_c, even_c, full_c = [], [], []
        n_col = n_tot = 0
        for sec, lns in docs_lines:
            ow = [w for li, ln in enumerate(lns) if li % 2 == 0 for w in ln if w not in top30 and len(w) >= 3]
            ew = [w for li, ln in enumerate(lns) if li % 2 == 1 for w in ln if w not in top30 and len(w) >= 3]
            oc = collapse_half(ow, rad)
            ec = collapse_half(ew, rad)
            n_tot += len(ow) + len(ew)
            n_col += sum(1 for a, b in zip(ow + ew, oc + ec) if a != b)
            odd_c.append(Counter(oc))
            even_c.append(Counter(ec))
            full_c.append((sec, Counter(oc + ec)))
        cos_arr, top1 = eval_odd_even_retrieval(odd_c, even_c)
        cos_by_r[rad] = cos_arr
        results[f"r{rad}"] = {
            "collapsed_pct_of_content": round(100.0 * n_col / max(n_tot, 1), 2),
            "odd_even_cos": round(float(cos_arr.mean()), 4),
            "odd_even_top1_pct": top1,
            "lofo_pct": lofo_centroid_acc(full_c),
        }

    # Paired Wilcoxon r2 vs r1 on Odd->Even cosine
    diff_21 = cos_by_r[2] - cos_by_r[1]
    nz = [x for x in diff_21 if abs(x) > 1e-9]
    p_2vs1 = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
    results["r2_vs_r1_cos_delta"] = round(float(diff_21.mean()), 4)
    results["r2_vs_r1_cos_wilc_p"] = p_2vs1
    return results


def run_exp777() -> dict:
    print("=== Exp777 (Solid 2): Zero-Leakage Reverse-Collapse Radius Sweep (r=0 vs r=1 vs r=2) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lines = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    ms_docs = [(fol_sec[f], fol_lines[f]) for f in sorted(fol_lines.keys()) if len(fol_lines[f]) >= 6 and sum(len(l) for l in fol_lines[f]) >= 40]
    ms_res = run_radius_sweep(ms_docs)

    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_ws = [to_abjad(w) for w in lat_json["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and to_abjad(w)]
    apicius_ws = [to_abjad(w) for w in lat_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha() and to_abjad(w)]
    celsus_ws = [to_abjad(w) for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and to_abjad(w)]
    lat_docs = []
    for sec, ws in [("Macer", macer_ws), ("Apicius", apicius_ws), ("Celsus", celsus_ws)]:
        for i in range(0, min(len(ws) - 160, 50 * 160), 160):
            blk = ws[i : i + 160]
            lns = [blk[j : j + 8] for j in range(0, len(blk), 8)]
            lat_docs.append((sec, lns))
    lat_res = run_radius_sweep(lat_docs)

    for lbl, d in [("MS 408", ms_res), ("Abjad Latin", lat_res)]:
        print(f"  --- {lbl} ---")
        for r in ("r0", "r1", "r2"):
            v = d[r]
            print(f"    {r}: col={v['collapsed_pct_of_content']:5.1f}% | O->E Cos={v['odd_even_cos']:.4f} | Top1={v['odd_even_top1_pct']:5.2f}% | LOFO={v['lofo_pct']:5.1f}%")
        print(f"    r2 vs r1 Cos delta={d['r2_vs_r1_cos_delta']:+.4f} (Wilc p={d['r2_vs_r1_cos_wilc_p']:.2e})")

    res = {
        "experiment": "Exp777_Reverse_Collapse_Radius_Lev1_vs_Lev2_Saturation_Test",
        "ms408_peeled": ms_res,
        "abjad_latin_control": lat_res,
        "summary": {
            "ms408_r0_top1": ms_res["r0"]["odd_even_top1_pct"],
            "ms408_r1_top1": ms_res["r1"]["odd_even_top1_pct"],
            "ms408_r2_top1": ms_res["r2"]["odd_even_top1_pct"],
            "ms408_r2_vs_r1_p": ms_res["r2_vs_r1_cos_wilc_p"],
            "latin_r0_top1": lat_res["r0"]["odd_even_top1_pct"],
            "latin_r2_top1": lat_res["r2"]["odd_even_top1_pct"],
        },
    }
    out = ROOT / "results/exp777_reverse_collapse_radius_lev1_vs_lev2_saturation_test.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp777()
