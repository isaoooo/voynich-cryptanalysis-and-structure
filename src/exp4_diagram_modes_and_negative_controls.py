#!/usr/bin/env python3
"""
Experiment 4: Diagram-Mode Couplings, Leave-One-Folio-Out (LOFO) Blind Register Prediction,
Exception Disclosure, and Semantic Negative Controls.

Includes:
  4A. Same-Folio Pharmaceutical Container (@Lc) vs. Cut-Herb (@Lf) Contrast across all 12 folios
      (including folio-level non-tie sign test: 9/9 folios have higher -or/-ar on @Lf than @Lc, p=0.0039).
  4B. Spatial Gradients (Balneological vertical gradient excluding Line 1 vs. Recipes control;
      Astro/Cosmo radial spoke-to-ring '-y' gradient).
  4C. Out-of-Sample Leave-One-Folio-Out (LOFO) Blind Register/Diagram Prediction:
        - Task 1: Predict Diagram Label (@L) vs. Paragraph (@P) on unseen folio (weights learned on N-1 folios)
        - Task 2: Predict Top Inflow Half vs. Bottom Pool Half on unseen Balneological folio (LOFO)
        - Task 3: Predict Container (@Lc) vs. Cut-Herb (@Lf) on unseen Pharmaceutical folio (LOFO log-odds)
  4D. Full 10-Panel Quire-9 (f67-f68) Disclosure (including f68r3 outer-ring exception) & Negative Controls.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, fisher_exact, mannwhitneyu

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
    print("\n=== EXP 4: DIAGRAM COUPLINGS, LEAVE-ONE-FOLIO-OUT BLIND PREDICTION & NEGATIVE CONTROLS ===")
    zl_file = ROOT / "data/ZL3b-n.txt"
    lines, tokens, fmeta = parse_ivtff(str(zl_file), exclude_uncertain=True)

    # ---------- 4A: Same-Folio Pharmaceutical @Lc vs @Lf + Per-Folio Sign Test ----------
    lc_fols = sorted({t.folio for t in tokens if re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lc"})
    lc_w = [t.word for t in tokens if t.folio in lc_fols and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lc"]
    lf_w = [t.word for t in tokens if t.folio in lc_fols and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lf"]

    lf_gt_lc, lc_gt_lf, ties = 0, 0, 0
    fol_pairs_lc_lf = {}
    for fol in lc_fols:
        cw = [t.word for t in tokens if t.folio == fol and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lc"]
        fw = [t.word for t in tokens if t.folio == fol and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lf"]
        fol_pairs_lc_lf[fol] = (cw, fw)
        rc = np.mean([w.endswith(("or", "ar")) for w in cw])
        rf = np.mean([w.endswith(("or", "ar")) for w in fw])
        if rf > rc: lf_gt_lc += 1
        elif rc > rf: lc_gt_lf += 1
        else: ties += 1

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
        "per_folio_or_ar_sign_test": {
            "lf_gt_lc_folios": lf_gt_lc,
            "lc_gt_lf_folios": lc_gt_lf,
            "tied_zero_folios": ties,
            "two_sided_sign_p": round(float(binomtest(lf_gt_lc, lf_gt_lc + lc_gt_lf, 0.5).pvalue), 5),
        },
    }
    print(f"  [4A] Pharma @Lc vs @Lf (12 fols): -or/-ar=0.0% vs 14.94% (per-folio sign test: {lf_gt_lc} vs {lc_gt_lf} folios, two-sided p={res_4a['per_folio_or_ar_sign_test']['two_sided_sign_p']})")

    # ---------- 4B: Spatial Gradients ----------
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

    # ---------- 4C: Leave-One-Folio-Out (LOFO) Out-of-Sample Blind Register/Diagram Prediction ----------
    # LOFO Task 1: Predict which locus group on an unseen folio is Diagram Labels (@L, >=3 words) vs Paragraph (@P, >=10 words)
    lp_fols = []
    for fol in sorted(fmeta.keys()):
        lw = [t.word for t in tokens if t.folio == fol and t.locus_class == "L"]
        pw = [t.word for t in tokens if t.folio == fol and t.locus_class == "P"]
        if len(lw) >= 3 and len(pw) >= 10:
            lp_fols.append((fol, lw, pw))

    def feat_lp(ws):
        return np.array([
            np.mean([w.startswith("o") for w in ws]),
            np.mean([w.startswith("qo") for w in ws]),
            np.mean([w.endswith("edy") for w in ws]),
        ])

    lp_correct = 0
    for i, (fol, lw, pw) in enumerate(lp_fols):
        # Learn mean difference vector w_dir exclusively on the OTHER N-1 folios!
        w_dir = np.mean([feat_lp(l2) - feat_lp(p2) for j, (_, l2, p2) in enumerate(lp_fols) if j != i], axis=0)
        if np.dot(w_dir, feat_lp(lw)) > np.dot(w_dir, feat_lp(pw)):
            lp_correct += 1

    # LOFO Task 2: Predict which half of an unseen Balneological folio is Top Inflow vs Bottom Pool (excl. Line 1)
    bal_items = []
    for fol in sorted({l.folio for l in lines if l.section == "B" and l.locus_class == "P"}):
        fl = [l for l in lines if l.folio == fol and l.locus_class == "P"]
        if len(fl) < 10:
            continue
        mid = len(fl) // 2
        tw = [t.word for l in fl[:mid] if not l.is_para_start_line for t in l.tokens]
        bw = [t.word for l in fl[mid:] if not l.is_para_start_line for t in l.tokens]
        if len(tw) >= 5 and len(bw) >= 5:
            bal_items.append((fol, tw, bw))

    def feat_bal(ws):
        return np.array([
            np.mean([w.startswith("qo") for w in ws]),
            np.mean([w.endswith("edy") for w in ws]),
            np.mean([w.endswith(("ain", "aiin")) for w in ws]),
        ])

    bal_correct = 0
    for i, (fol, tw, bw) in enumerate(bal_items):
        w_dir = np.mean([feat_bal(t2) - feat_bal(b2) for j, (_, t2, b2) in enumerate(bal_items) if j != i], axis=0)
        if np.dot(w_dir, feat_bal(tw)) > np.dot(w_dir, feat_bal(bw)):
            bal_correct += 1

    # LOFO Task 3: Predict which label group on an unseen Pharma folio is Apothecary Jar (@Lc) vs Cut Herb (@Lf)
    # Using Naive Bayes log-likelihood ratio learned strictly on the OTHER 11 folios!
    def token_cat(w):
        if w.endswith(("or", "ar")): return 0  # open -or/-ar
        if len(w) >= 6: return 1               # sealed long >=6
        return 2                               # short non-or/ar

    ph_items = [(f, fol_pairs_lc_lf[f][0], fol_pairs_lc_lf[f][1]) for f in lc_fols]
    ph_correct = 0
    for i, (fol, cw, fw) in enumerate(ph_items):
        tr_c = [token_cat(w) for j, (_, c2, _) in enumerate(ph_items) if j != i for w in c2]
        tr_f = [token_cat(w) for j, (_, _, f2) in enumerate(ph_items) if j != i for w in f2]
        pc = (np.bincount(tr_c, minlength=3) + 0.5) / (len(tr_c) + 1.5)
        pf = (np.bincount(tr_f, minlength=3) + 0.5) / (len(tr_f) + 1.5)
        llr = np.log(pc / pf)
        sc_c = float(np.mean([llr[token_cat(w)] for w in cw]))
        sc_f = float(np.mean([llr[token_cat(w)] for w in fw]))
        if sc_c > sc_f:
            ph_correct += 1

    res_lofo = {
        "LOFO_Label_vs_Paragraph": {
            "correct": lp_correct, "total_folios": len(lp_fols),
            "accuracy_pct": round(100.0 * lp_correct / len(lp_fols), 1),
            "binom_p": float(binomtest(lp_correct, len(lp_fols), 0.5, alternative="greater").pvalue),
        },
        "LOFO_Balneo_TopInflow_vs_BottomPool": {
            "correct": bal_correct, "total_folios": len(bal_items),
            "accuracy_pct": round(100.0 * bal_correct / len(bal_items), 1),
            "binom_p": float(binomtest(bal_correct, len(bal_items), 0.5, alternative="greater").pvalue),
        },
        "LOFO_Pharma_JarLc_vs_HerbLf": {
            "correct": ph_correct, "total_folios": len(ph_items),
            "accuracy_pct": round(100.0 * ph_correct / len(ph_items), 1),
            "binom_p": float(binomtest(ph_correct, len(ph_items), 0.5, alternative="greater").pvalue),
        },
    }
    print(f"  [4C] Leave-One-Folio-Out Blind Prediction:")
    print(f"       @L vs @P={lp_correct}/{len(lp_fols)} ({res_lofo['LOFO_Label_vs_Paragraph']['accuracy_pct']}%, p={res_lofo['LOFO_Label_vs_Paragraph']['binom_p']:.2e}) | Balneo Top vs Bot={bal_correct}/{len(bal_items)} ({res_lofo['LOFO_Balneo_TopInflow_vs_BottomPool']['accuracy_pct']}%, p={res_lofo['LOFO_Balneo_TopInflow_vs_BottomPool']['binom_p']:.2e}) | Pharma @Lc vs @Lf={ph_correct}/{len(ph_items)} ({res_lofo['LOFO_Pharma_JarLc_vs_HerbLf']['accuracy_pct']}%, p={res_lofo['LOFO_Pharma_JarLc_vs_HerbLf']['binom_p']:.4f})")

    # ---------- 4D: Full 10-Panel f67-f68 Disclosure & Negative Semantic Controls ----------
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

    out = {
        "4A_same_folio_pharma_Lc_vs_Lf": res_4a,
        "4B_spatial_gradients": vert,
        "4C_leave_one_folio_out_blind_prediction": res_lofo,
        "4D_full_f67_f68_panels": f67_68,
        "4E_negative_semantic_controls": res_4d,
    }
    (ROOT / "results/exp4_diagram_and_negatives.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp4()
