#!/usr/bin/env python3
"""
Exp654 (堅実2・W3): Reverse-Searching the `Lc` Pharma Jar Container Frame (`o-` + `G:k` + Non-Liquid)
Across All MS 408 Prose & Physical Labels
=====================================================================================================
Exp649 & Exp652 showed that `Lc` Pharma Jars are built from Currier-A cores (77.4% in Herbal-A prose)
wrapped in a distinctive container frame: `starts_o` + `contains G:k` + `non-liquid (-y_bare / OTHER_cons)`.

Here we reverse-search this exact morphological frame (`Lc_Frame`) across all 35,000+ prose tokens and
all 789 physical labels, comparing against TWO matched morphological controls:
  - `Ctrl1_o_Gk_Liquid`: `starts_o` + `G:k` + `liquid (-al/-ol/-ar/-or)` (same onset+gallows, liquid suffix)
  - `Ctrl2_NonO_Gk_NonLiq`: `NOT starts_o` + `G:k` + `non-liquid (-y_bare/OTHER_cons)` (same gallows+suffix, no o-)

We test:
  1. Physical Label Cross-Check (n=789): Does `Lc_Frame` peak #1 in `Lc` Pharma Jars?
  2. Prose Section Distribution: Where does `Lc_Frame` concentrate across H_A, P, H_B, B, S?
  3. Line-Position & Boundary Profile (rel_pos, W_0, W_last, Line-0) vs Ctrl1 & Ctrl2 (Odd->Even replicated!).
  4. Left & Right Neighbor Context in Currier-A and Currier-B prose (what launches/follows `Lc_Frame`?).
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

LIQ4 = ("al", "ol", "ar", "or")


def classify_suf10(w: str) -> str:
    if w.endswith("edy") or w.endswith("eedy"):
        return "edy"
    if w.endswith("ey") or w.endswith("eey"):
        return "ey"
    if w.endswith("dy"):
        return "dy_other"
    if w.endswith("al"):
        return "al"
    if w.endswith("ol"):
        return "ol"
    if w.endswith("ar"):
        return "ar"
    if w.endswith("or"):
        return "or"
    if w.endswith("in") or w.endswith("n"):
        return "in_n"
    if w.endswith("y"):
        return "y_bare"
    return "OTHER_cons"


def classify_frame(w: str) -> str | None:
    if "k" not in w:
        return None
    s10 = classify_suf10(w)
    is_o = w.startswith("o")
    if is_o and s10 in ("y_bare", "OTHER_cons"):
        return "Lc_Frame_o_Gk_NonLiq"
    if is_o and s10 in LIQ4:
        return "Ctrl1_o_Gk_Liquid"
    if (not is_o) and s10 in ("y_bare", "OTHER_cons"):
        return "Ctrl2_NonO_Gk_NonLiq"
    return None


def neighbor_cls(w: str | None) -> str:
    if w is None:
        return "BOUNDARY"
    if w.startswith("qo"):
        return "P:qo"
    if w.endswith("edy") or w.endswith("eedy"):
        return "S:edy"
    if w.endswith("ey") or w.endswith("eey"):
        return "S:ey"
    if w.endswith("in") or w.endswith("n"):
        return "S:in"
    if w.endswith(("al", "ol")):
        return "S:al_ol"
    if w.endswith(("ar", "or")):
        return "S:ar_or"
    if w.startswith(("ch", "sh")):
        return "P:ch_sh"
    return "OTHER"


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def run_exp654() -> dict:
    print("=" * 72)
    print("EXP 654: REVERSE-SEARCHING Lc CONTAINER FRAME (o- + G:k + NonLiq) IN PROSE")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Check across all 6 physical label classes
    lbl_tot = Counter()
    lbl_hit = Counter()

    # 2. Collect prose occurrences with position, dialect, section, neighbors
    prose_sec_tot = Counter()
    prose_sec_hit = defaultdict(Counter)
    recs = defaultdict(list)

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        lt = ln.locus_type.lstrip("@+*&~=")
        ws = [t.word for t in ln.tokens]

        if ln.locus_class != "P":
            if lt.startswith(("Lc", "Lf", "Lz", "Ln", "Lt", "Ls")):
                cls = lt[:2]
                for w in ws:
                    lbl_tot[cls] += 1
                    if classify_frame(w) == "Lc_Frame_o_Gk_NonLiq":
                        lbl_hit[cls] += 1
            continue

        sec_key = f"H_{dial}" if sec == "H" else sec
        L = len(ws)
        is_odd = (folio_num(fol) % 2 == 1)
        for j, w in enumerate(ws):
            prose_sec_tot[sec_key] += 1
            fr = classify_frame(w)
            if fr:
                prose_sec_hit[fr][sec_key] += 1
                rel_pos = j / (L - 1) if L > 1 else 0.5
                left_c = neighbor_cls(ws[j - 1] if j > 0 else None)
                right_c = neighbor_cls(ws[j + 1] if j < L - 1 else None)
                recs[fr].append({
                    "word": w, "folio": fol, "sec": sec_key, "dial": dial,
                    "rel_pos": rel_pos, "is_w0": j == 0, "is_wlast": j == L - 1,
                    "is_line0": bool(ln.is_para_start_line), "is_odd": is_odd,
                    "left": left_c, "right": right_c,
                })

    # Physical label enrichment: Lc vs all other 5 label classes
    lc_h, lc_t = lbl_hit["Lc"], lbl_tot["Lc"]
    oth_h = sum(lbl_hit[k] for k in ("Lf", "Lz", "Ln", "Lt", "Ls"))
    oth_t = sum(lbl_tot[k] for k in ("Lf", "Lz", "Ln", "Lt", "Ls"))
    or_lbl, p_lbl = fisher_exact([[lc_h, lc_t - lc_h], [oth_h, oth_t - oth_h]])

    lbl_rates = {k: {"hits": lbl_hit[k], "total": lbl_tot[k], "pct": round(100.0 * lbl_hit[k] / lbl_tot[k], 2)} for k in ("Lc", "Lf", "Lz", "Ln", "Lt", "Ls")}

    # Prose section rates for Lc_Frame vs Ctrl1 vs Ctrl2
    maj_secs = ["H_A", "P", "H_B", "B", "S"]
    sec_rates = {}
    for fr in ("Lc_Frame_o_Gk_NonLiq", "Ctrl1_o_Gk_Liquid", "Ctrl2_NonO_Gk_NonLiq"):
        sec_rates[fr] = {
            s: {
                "hits": prose_sec_hit[fr][s],
                "total": prose_sec_tot[s],
                "pct": round(100.0 * prose_sec_hit[fr][s] / prose_sec_tot[s], 2) if prose_sec_tot[s] else 0.0,
            }
            for s in maj_secs
        }

    # Chi2 across 5 major sections for Lc_Frame
    mat_sec = np.array([[prose_sec_hit["Lc_Frame_o_Gk_NonLiq"][s], prose_sec_tot[s] - prose_sec_hit["Lc_Frame_o_Gk_NonLiq"][s]] for s in maj_secs])
    chi2_sec, p_sec, _, _ = chi2_contingency(mat_sec)

    # Currier-A (H_A + P) vs Currier-B (H_B + B + S) enrichment of Lc_Frame
    ca_h = prose_sec_hit["Lc_Frame_o_Gk_NonLiq"]["H_A"] + prose_sec_hit["Lc_Frame_o_Gk_NonLiq"]["P"]
    ca_t = prose_sec_tot["H_A"] + prose_sec_tot["P"]
    cb_h = prose_sec_hit["Lc_Frame_o_Gk_NonLiq"]["H_B"] + prose_sec_hit["Lc_Frame_o_Gk_NonLiq"]["B"] + prose_sec_hit["Lc_Frame_o_Gk_NonLiq"]["S"]
    cb_t = prose_sec_tot["H_B"] + prose_sec_tot["B"] + prose_sec_tot["S"]
    or_ab, p_ab = fisher_exact([[ca_h, ca_t - ca_h], [cb_h, cb_t - cb_h]])

    # Positional & Boundary comparisons vs Ctrl1 & Ctrl2 (All, Odd, Even)
    def pos_summary(fr_name: str, dial_filt: str | None = None) -> dict:
        sub = [r for r in recs[fr_name] if (dial_filt is None or r["dial"] == dial_filt)]
        n = len(sub)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "mean_rel_pos": round(float(np.mean([r["rel_pos"] for r in sub])), 4),
            "w0_pct": round(100.0 * sum(r["is_w0"] for r in sub) / n, 2),
            "wlast_pct": round(100.0 * sum(r["is_wlast"] for r in sub) / n, 2),
            "line0_pct": round(100.0 * sum(r["is_line0"] for r in sub) / n, 2),
            "odd_mean_pos": round(float(np.mean([r["rel_pos"] for r in sub if r["is_odd"]])), 4),
            "even_mean_pos": round(float(np.mean([r["rel_pos"] for r in sub if not r["is_odd"]])), 4),
        }

    pos_all = {fr: pos_summary(fr) for fr in ("Lc_Frame_o_Gk_NonLiq", "Ctrl1_o_Gk_Liquid", "Ctrl2_NonO_Gk_NonLiq")}
    pos_A = {fr: pos_summary(fr, "A") for fr in ("Lc_Frame_o_Gk_NonLiq", "Ctrl1_o_Gk_Liquid", "Ctrl2_NonO_Gk_NonLiq")}
    pos_B = {fr: pos_summary(fr, "B") for fr in ("Lc_Frame_o_Gk_NonLiq", "Ctrl1_o_Gk_Liquid", "Ctrl2_NonO_Gk_NonLiq")}

    _, p_pos_vs_c1 = mannwhitneyu([r["rel_pos"] for r in recs["Lc_Frame_o_Gk_NonLiq"]], [r["rel_pos"] for r in recs["Ctrl1_o_Gk_Liquid"]])
    _, p_pos_vs_c2 = mannwhitneyu([r["rel_pos"] for r in recs["Lc_Frame_o_Gk_NonLiq"]], [r["rel_pos"] for r in recs["Ctrl2_NonO_Gk_NonLiq"]])

    # W_last enrichment vs Ctrl1 and Ctrl2
    wl_lc = sum(r["is_wlast"] for r in recs["Lc_Frame_o_Gk_NonLiq"])
    n_lc_p = len(recs["Lc_Frame_o_Gk_NonLiq"])
    wl_c1 = sum(r["is_wlast"] for r in recs["Ctrl1_o_Gk_Liquid"])
    n_c1_p = len(recs["Ctrl1_o_Gk_Liquid"])
    wl_c2 = sum(r["is_wlast"] for r in recs["Ctrl2_NonO_Gk_NonLiq"])
    n_c2_p = len(recs["Ctrl2_NonO_Gk_NonLiq"])
    or_wl_c1, p_wl_c1 = fisher_exact([[wl_lc, n_lc_p - wl_lc], [wl_c1, n_c1_p - wl_c1]])
    or_wl_c2, p_wl_c2 = fisher_exact([[wl_lc, n_lc_p - wl_lc], [wl_c2, n_c2_p - wl_c2]])

    # Neighbor profiles in Currier-B (Lc_Frame vs Ctrl1 & Ctrl2)
    nb_classes = ["BOUNDARY", "P:qo", "S:edy", "S:ey", "S:in", "S:al_ol", "S:ar_or", "P:ch_sh", "OTHER"]
    def nb_dist(fr_name: str, side: str, dial: str) -> dict:
        sub = [r[side] for r in recs[fr_name] if r["dial"] == dial]
        c = Counter(sub)
        n = max(1, len(sub))
        return {k: round(100.0 * c[k] / n, 2) for k in nb_classes}

    # Test Right-neighbor P:qo & S:edy in Currier-B: Lc_Frame vs Ctrl1_o_Gk_Liquid
    cb_lc = [r for r in recs["Lc_Frame_o_Gk_NonLiq"] if r["dial"] == "B"]
    cb_c1 = [r for r in recs["Ctrl1_o_Gk_Liquid"] if r["dial"] == "B"]
    or_r_qo, p_r_qo = fisher_exact([
        [sum(r["right"] == "P:qo" for r in cb_lc), sum(r["right"] != "P:qo" for r in cb_lc)],
        [sum(r["right"] == "P:qo" for r in cb_c1), sum(r["right"] != "P:qo" for r in cb_c1)],
    ])
    or_r_edy, p_r_edy = fisher_exact([
        [sum(r["right"] == "S:edy" for r in cb_lc), sum(r["right"] != "S:edy" for r in cb_lc)],
        [sum(r["right"] == "S:edy" for r in cb_c1), sum(r["right"] != "S:edy" for r in cb_c1)],
    ])

    top_lc_frame_words = Counter(r["word"] for r in recs["Lc_Frame_o_Gk_NonLiq"]).most_common(15)

    print(f"  Physical Labels (n=789): Lc_Frame peaks in Lc={lbl_rates['Lc']['pct']}% ({lc_h}/{lc_t}) vs others={100*oth_h/oth_t:.1f}% (OR={or_lbl:.3f}, p={p_lbl:.4g})")
    for k, v in lbl_rates.items():
        print(f"    {k}: {v['hits']:2d}/{v['total']:3d} ({v['pct']:5.1f}%)")
    print(f"\n  Prose Section Rates of Lc_Frame (n={n_lc_p}, chi2={chi2_sec:.2f}, p={p_sec:.3e}):")
    for s in maj_secs:
        print(f"    {s:4s}: Lc_Frame={sec_rates['Lc_Frame_o_Gk_NonLiq'][s]['pct']:4.2f}% | Ctrl1_Liq={sec_rates['Ctrl1_o_Gk_Liquid'][s]['pct']:4.2f}% | Ctrl2_NonO={sec_rates['Ctrl2_NonO_Gk_NonLiq'][s]['pct']:4.2f}%")
    print(f"  Currier-A vs Currier-B enrichment: OR={or_ab:.3f}, p={p_ab:.3e}")
    print(f"  Line Position: Lc_Frame={pos_all['Lc_Frame_o_Gk_NonLiq']['mean_rel_pos']:.4f} (Odd={pos_all['Lc_Frame_o_Gk_NonLiq']['odd_mean_pos']:.4f}, Even={pos_all['Lc_Frame_o_Gk_NonLiq']['even_mean_pos']:.4f})")
    print(f"    vs Ctrl1_Liq={pos_all['Ctrl1_o_Gk_Liquid']['mean_rel_pos']:.4f} (MW p={p_pos_vs_c1:.3e}) | vs Ctrl2_NonO={pos_all['Ctrl2_NonO_Gk_NonLiq']['mean_rel_pos']:.4f} (MW p={p_pos_vs_c2:.3e})")
    print(f"  W_last rate: Lc_Frame={pos_all['Lc_Frame_o_Gk_NonLiq']['wlast_pct']}% vs Ctrl1={pos_all['Ctrl1_o_Gk_Liquid']['wlast_pct']}% (OR={or_wl_c1:.3f}, p={p_wl_c1:.3e}) vs Ctrl2={pos_all['Ctrl2_NonO_Gk_NonLiq']['wlast_pct']}% (OR={or_wl_c2:.3f}, p={p_wl_c2:.3e})")
    print(f"  CurB Right neighbor vs Ctrl1: P:qo OR={or_r_qo:.3f} (p={p_r_qo:.4g}) | S:edy OR={or_r_edy:.3f} (p={p_r_edy:.4g})")
    print(f"  Top-10 Lc_Frame prose words: {top_lc_frame_words[:10]}")

    out = {
        "experiment": "Exp654: Reverse-Searching the Lc Pharma Jar Container Frame (o- + G:k + Non-Liquid) in Prose & Labels",
        "physical_label_crosscheck": {
            "by_class": lbl_rates,
            "Lc_vs_other5_or": round(float(or_lbl), 3),
            "Lc_vs_other5_p": float(f"{p_lbl:.4g}"),
        },
        "prose_section_distribution": {
            "n_Lc_Frame_prose": n_lc_p,
            "5section_chi2": round(float(chi2_sec), 2),
            "5section_p": float(f"{p_sec:.4g}"),
            "CurrierA_vs_CurrierB_or": round(float(or_ab), 3),
            "CurrierA_vs_CurrierB_p": float(f"{p_ab:.4g}"),
            "by_frame_and_section": sec_rates,
        },
        "line_position_and_boundary": {
            "all_prose": pos_all,
            "currier_A": pos_A,
            "currier_B": pos_B,
            "pos_LcFrame_vs_Ctrl1_mw_p": float(f"{p_pos_vs_c1:.4g}"),
            "pos_LcFrame_vs_Ctrl2_mw_p": float(f"{p_pos_vs_c2:.4g}"),
            "wlast_LcFrame_vs_Ctrl1": {"or": round(float(or_wl_c1), 3), "p": float(f"{p_wl_c1:.4g}")},
            "wlast_LcFrame_vs_Ctrl2": {"or": round(float(or_wl_c2), 3), "p": float(f"{p_wl_c2:.4g}")},
        },
        "currier_b_neighbors": {
            "Lc_Frame_left": nb_dist("Lc_Frame_o_Gk_NonLiq", "left", "B"),
            "Lc_Frame_right": nb_dist("Lc_Frame_o_Gk_NonLiq", "right", "B"),
            "Ctrl1_right": nb_dist("Ctrl1_o_Gk_Liquid", "right", "B"),
            "Ctrl2_right": nb_dist("Ctrl2_NonO_Gk_NonLiq", "right", "B"),
            "right_P_qo_vs_Ctrl1": {"or": round(float(or_r_qo), 3), "p": float(f"{p_r_qo:.4g}")},
            "right_S_edy_vs_Ctrl1": {"or": round(float(or_r_edy), 3), "p": float(f"{p_r_edy:.4g}")},
        },
        "top15_prose_words": [{"word": w, "count": int(c)} for w, c in top_lc_frame_words],
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp654_lc_container_frame_o_gk_nonliquid_prose_reverse_search.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp654()
