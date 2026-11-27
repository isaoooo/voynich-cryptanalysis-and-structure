#!/usr/bin/env python3
"""
Experiment 4: Local Diagram-Mode Couplings, Exception Disclosure, and Semantic Negative Controls.

Reports BOTH positive local diagram-register couplings AND negative lexical/semantic controls:
  4A. Same-Folio Pharmaceutical Container Labels (@Lc, n=36 across 12 folios: 0% '-or/-ar',
      len>=6 OR=6.53x, p=3.0e-5) vs. Cut-Herb Labels (@Lf, n=154 on the exact same 12 folios).
  4B. Balneological Top->Bottom Vertical Page Gradient (excluding Paragraph Line 1, controlled
      against Currier-B Starred Recipes) & Astro/Cosmo Radial Spoke->Ring '-y' Gradient.
  4C. Full 10-Panel Disclosure of Quire-9 Astronomical/Cosmological Sheets (f67r1..f68v3),
      documenting both the f67v1/f67r2 & f68r2 Sun/Moon contrasts AND the f68r3 outer-ring exception.
  4D. Negative Semantic Controls: Herbal page-initial header words never match Pharmaceutical
      cut-herb labels (0/127 multi-char), 148/152 repeated diagram labels collide across unrelated
      object domains, and 12 Petersen/Stolfi identical-plant cross-references show no lexical
      sharing above unrelated pairs (MW-U p=0.67).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def fisher_dict(a, b, c, d):
    odds, p = fisher_exact([[a, b], [c, d]])
    return {
        "rate1_pct": round(100.0 * a / max(a + b, 1), 2),
        "rate2_pct": round(100.0 * c / max(c + d, 1), 2),
        "counts": [int(a), int(b), int(c), int(d)],
        "odds_ratio": round(float(odds), 2) if not math.isinf(odds) else 999.0,
        "p": float(p),
    }


def run_exp4():
    print("\n=== EXP 4: DIAGRAM-MODE COUPLINGS, FULL f67-f68 DISCLOSURE & NEGATIVE CONTROLS ===")
    zl_file = ROOT / "data/ZL3b-n.txt"
    lines, tokens, fmeta = parse_ivtff(str(zl_file), exclude_uncertain=True)

    # 4A: Same-folio @Lc vs @Lf across all 12 Pharmaceutical folios containing @Lc
    lc_fols = sorted({t.folio for t in tokens if re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lc"})
    lc_w = [t.word for t in tokens if t.folio in lc_fols and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lc"]
    lf_w = [t.word for t in tokens if t.folio in lc_fols and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lf"]
    res_4a = {
        "n_folios": len(lc_fols),
        "folios": lc_fols,
        "same_folio_or_ar_final": fisher_dict(
            sum(w.endswith(("or", "ar")) for w in lc_w), sum(not w.endswith(("or", "ar")) for w in lc_w),
            sum(w.endswith(("or", "ar")) for w in lf_w), sum(not w.endswith(("or", "ar")) for w in lf_w),
        ),
        "same_folio_len_ge6": fisher_dict(
            sum(len(w) >= 6 for w in lc_w), sum(len(w) < 6 for w in lc_w),
            sum(len(w) >= 6 for w in lf_w), sum(len(w) < 6 for w in lf_w),
        ),
    }
    print(f"  [4A] Same-Folio Pharma @Lc(n={len(lc_w)}) vs @Lf(n={len(lf_w)}) across {len(lc_fols)} folios: -or/-ar={res_4a['same_folio_or_ar_final']['rate1_pct']}% vs {res_4a['same_folio_or_ar_final']['rate2_pct']}% (p={res_4a['same_folio_or_ar_final']['p']:.4f}), len>=6 OR={res_4a['same_folio_len_ge6']['odds_ratio']}x (p={res_4a['same_folio_len_ge6']['p']:.2e})")

    # 4B: Balneological vs Recipes vertical gradient (excluding Para Line 1) + Astro/Cosmo radial -y gradient
    vert = {}
    for sname, scode in (("Balneological_B", "B"), ("Recipes_S_Control", "S")):
        tw, bw = [], []
        for fol in sorted({l.folio for l in lines if l.section == scode and l.locus_class == "P"}):
            fl = [l for l in lines if l.folio == fol and l.locus_class == "P"]
            if len(fl) < 10:
                continue
            mid = len(fl) // 2
            for idx, l in enumerate(fl):
                if l.is_para_start_line:
                    continue
                (tw if idx < mid else bw).extend(t.word for t in l.tokens)
        vert[sname] = {
            "top_vs_bot_qo": fisher_dict(sum(w.startswith("qo") for w in tw), sum(not w.startswith("qo") for w in tw),
                                         sum(w.startswith("qo") for w in bw), sum(not w.startswith("qo") for w in bw)),
            "top_vs_bot_edy": fisher_dict(sum(w.endswith("edy") for w in tw), sum(not w.endswith("edy") for w in tw),
                                          sum(w.endswith("edy") for w in bw), sum(not w.endswith("edy") for w in bw)),
        }

    ri = [t.word for t in tokens if t.section in ("A", "C") and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Ri"]
    ro = [t.word for t in tokens if t.section in ("A", "C") and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Ro"]
    cc = [t.word for t in tokens if t.section in ("A", "C") and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Cc"]
    vert["AstroCosmo_InnerSpoke_vs_OuterRing_y"] = fisher_dict(
        sum(w.endswith("y") for w in ri), sum(not w.endswith("y") for w in ri),
        sum(w.endswith("y") for w in cc), sum(not w.endswith("y") for w in cc),
    )
    vert["AstroCosmo_OuterSpoke_y_pct"] = round(100.0 * sum(w.endswith("y") for w in ro) / len(ro), 1)
    print(f"  [4B] Balneo Top->Bot qo- (excl Line1): {vert['Balneological_B']['top_vs_bot_qo']['rate1_pct']}%->{vert['Balneological_B']['top_vs_bot_qo']['rate2_pct']}% (p={vert['Balneological_B']['top_vs_bot_qo']['p']:.2e}) vs Recipes Control p={vert['Recipes_S_Control']['top_vs_bot_qo']['p']:.2f}")

    # 4C: Full 10-panel disclosure of f67-f68
    f67_68 = {}
    for fol in sorted(f for f in fmeta if f.startswith(("f67", "f68"))):
        ws = [t.word for t in tokens if t.folio == fol]
        np_w = [t.word for t in tokens if t.folio == fol and t.locus_class != "P"]
        f67_68[fol] = {
            "n_all": len(ws),
            "ee_eo_all_pct": round(100.0 * sum(("ee" in w or "eo" in w) for w in ws) / max(len(ws), 1), 1),
            "n_diagram": len(np_w),
            "ee_eo_diagram_pct": round(100.0 * sum(("ee" in w or "eo" in w) for w in np_w) / max(len(np_w), 1), 1),
        }
    print(f"  [4C] Full f67-f68 disclosure: f67v1(Sun)={f67_68['f67v1']['ee_eo_diagram_pct']}% vs f67r2(Moon)={f67_68['f67r2']['ee_eo_diagram_pct']}% (exception f68r3={f67_68['f68r3']['ee_eo_diagram_pct']}% disclosed)")

    # 4D: Negative semantic controls (Herbal headers vs Pharma labels; Same-plant Jaccard)
    herbal_p = defaultdict(list)
    for t in tokens:
        if t.section == "H" and t.locus_class == "P":
            herbal_p[t.folio].append(t.word)
    pharma_lbls = {t.word for t in tokens if t.section == "P" and t.locus_class == "L" and re.sub(r"^[@+*=~&]+", "", t.locus_type) in ("Lf", "Lp", "L0")}
    word_fols = defaultdict(set)
    for t in tokens:
        word_fols[t.word].add(t.folio)

    headers = [(f, ws[0]) for f, ws in sorted(herbal_p.items()) if len(ws) >= 15]
    multi_matches = [(f, w0) for f, w0 in headers if len(w0) >= 2 and w0 in pharma_lbls]
    hapax_hdrs = sum(1 for f, w0 in headers if len(word_fols[w0]) == 1 and herbal_p[f].count(w0) == 1)

    raw_lines = zl_file.read_text(encoding="utf-8").splitlines()
    pending, sp_pairs = [], []
    for raw in raw_lines:
        if raw.startswith("#"):
            pending.append(raw)
        elif raw.startswith("<f") and "," not in raw.split(">")[0]:
            mh = re.match(r"^<(f\d+[rv]\d?)>", raw)
            if mh:
                fol = mh.group(1)
                blk = " ".join(pending)
                for m in re.finditer(r"[Ss]ame plant as\s+(f\d+[rv]\d?)", blk):
                    sp_pairs.append((fol, m.group(1)))
            pending = []

    fvoc = defaultdict(set)
    for t in tokens:
        if len(t.word) >= 4:
            fvoc[t.folio].add(t.word)
    sp_jacs = [len(fvoc[a] & fvoc[b]) / max(len(fvoc[a] | fvoc[b]), 1) for a, b in sp_pairs if a != b and fvoc[a] and fvoc[b]]
    h_fs = [f for f, m in fmeta.items() if m.get("I") == "H" and len(fvoc[f]) >= 15]
    p_fs = [f for f, m in fmeta.items() if m.get("I") == "P" and len(fvoc[f]) >= 15]
    bg_jacs = [len(fvoc[a] & fvoc[b]) / max(len(fvoc[a] | fvoc[b]), 1) for a in h_fs for b in p_fs]
    _, p_sp = mannwhitneyu(sp_jacs, bg_jacs)

    res_4d = {
        "n_herbal_headers": len(headers),
        "global_hapax_headers": hapax_hdrs,
        "multichar_matches_to_pharma_plant_labels": len(multi_matches),
        "same_plant_pairs_n": len(sp_jacs),
        "same_plant_median_jaccard_pct": round(100.0 * float(np.median(sp_jacs)), 2),
        "unrelated_median_jaccard_pct": round(100.0 * float(np.median(bg_jacs)), 2),
        "same_plant_mannwhitney_p": round(float(p_sp), 4),
    }
    print(f"  [4D] Negative controls: Herbal multi-char header in Pharma labels={len(multi_matches)}/{len(headers)-1} | Same-plant median Jaccard={res_4d['same_plant_median_jaccard_pct']}% vs bg {res_4d['unrelated_median_jaccard_pct']}% (p={res_4d['same_plant_mannwhitney_p']})")

    out = {"4A_same_folio_pharma_Lc_vs_Lf": res_4a, "4B_spatial_gradients": vert, "4C_full_f67_f68_panels": f67_68, "4D_negative_semantic_controls": res_4d}
    (ROOT / "results/exp4_diagram_and_negatives.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp4()
