#!/usr/bin/env python3
"""
Exp652 (勝負手・W3): Confronting `Lc` Pharma Jars (`n = 36`, 91.7% Prose-Absent) Against MS 408's
Other Specialized Header/Key Vocabularies (`@P0_w0` Headers, `Pharma @P0_w0`, `f66r` Margin Key, `f57v` Rings)
=============================================================================================================
Exp649 proved `Lc` Pharma Jars are a diagram-exclusive, long (6.94 chars), non-liquid (0% -ol/-ar/-or),
91.7% prose-absent vocabulary (LOFO AUROC=0.723 vs same-folio Lf Plants).

Here we ask: Does `Lc` share its distinctive "long, gallows-rich, prose-absent, non-liquid" grammar with
MS 408's OTHER specialized header/key registers — specifically:
  - `All_P0_w0`: Paragraph-opening header words across MS 408
  - `Pharma_P0_w0`: Paragraph-opening header words on the EXACT SAME Pharmaceutical folios!
  - `HerbalA_P0_w0`: Paragraph-opening header words in Herbal-A
  - `f66r_Margin`: Left-margin & top-margin key tokens on f66r
  - `f57v_Rings`: 4-ring circular key tokens on f57v
  - `Lf_Plants` & `HerbalA_Body`: Baselines
We measure:
  1. Standardized 6D Morphological Distance to `Lc` (`mean_len`, `prose_absent_pct`, `ol_ar_or_pct`,
     `y_bare_pct`, `OTHER_cons_pct`, `any_gallows_pct`).
  2. Exact Fisher tests comparing `Lc` vs `Pharma_P0_w0` and `All_P0_w0` on every signature marker.
  3. 4-char core-stem & prefix/gallows overlap between `Lc` and `P0_w0` vs length-matched Herbal-A body controls.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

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


def run_exp652() -> dict:
    print("=" * 72)
    print("EXP 652 (勝負手): Lc PHARMA JARS vs P0_w0 HEADERS, f66r & f57v SPECIAL VOCABS")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # First collect all non-P0_w0 body prose words so "prose_absent" is non-circular for P0_w0 too!
    body_prose_cnt = Counter()
    for ln in lines:
        if ln.locus_class == "P":
            for j, t in enumerate(ln.tokens):
                if not (ln.is_para_start_line and j == 0):
                    body_prose_cnt[t.word] += 1

    groups = defaultdict(list)
    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        lt = ln.locus_type.lstrip("@+*&~=")
        ws = [t.word for t in ln.tokens]

        if lt.startswith("Lc"):
            groups["Lc_Pharma_Jars"].extend(ws)
        elif lt.startswith("Lf"):
            groups["Lf_Pharma_Plants"].extend(ws)
        elif fol == "f66r" and ln.locus_class != "P":
            groups["f66r_Margin_Key"].extend(ws)
        elif fol == "f57v" and ln.locus_class != "P":
            groups["f57v_4Ring_Key"].extend(ws)
        elif ln.locus_class == "P":
            if ln.is_para_start_line and ws:
                w0 = ws[0]
                groups["All_P0_w0"].append(w0)
                if sec == "P":
                    groups["Pharma_P0_w0"].append(w0)
                elif sec == "H" and dial == "A":
                    groups["HerbalA_P0_w0"].append(w0)
                elif sec == "S":
                    groups["Q20_P0_w0"].append(w0)
                elif sec == "B":
                    groups["Balneo_P0_w0"].append(w0)
            if sec == "H" and dial == "A":
                for j, w in enumerate(ws):
                    if not (ln.is_para_start_line and j == 0):
                        groups["HerbalA_Body"].append(w)
            elif sec == "P":
                for j, w in enumerate(ws):
                    if not (ln.is_para_start_line and j == 0):
                        groups["Pharma_Body"].append(w)

    g_order = [
        "Lc_Pharma_Jars",
        "Pharma_P0_w0",
        "HerbalA_P0_w0",
        "Q20_P0_w0",
        "Balneo_P0_w0",
        "All_P0_w0",
        "Lf_Pharma_Plants",
        "f66r_Margin_Key",
        "f57v_4Ring_Key",
        "Pharma_Body",
        "HerbalA_Body",
    ]

    def profile_6d(ws: list[str]) -> dict:
        n = len(ws)
        if n == 0:
            return {}
        mean_len = float(np.mean([len(w) for w in ws]))
        body_absent = 100.0 * sum(1 for w in ws if body_prose_cnt[w] == 0) / n
        ol_ar_or = 100.0 * sum(1 for w in ws if classify_suf10(w) in ("ol", "ar", "or")) / n
        y_bare = 100.0 * sum(1 for w in ws if classify_suf10(w) == "y_bare") / n
        other_c = 100.0 * sum(1 for w in ws if classify_suf10(w) == "OTHER_cons") / n
        any_gal = 100.0 * sum(1 for w in ws if any(g in w for g in "ktpf")) / n
        pf_gal = 100.0 * sum(1 for w in ws if ("p" in w or "f" in w)) / n
        gk_gal = 100.0 * sum(1 for w in ws if "k" in w) / n
        starts_o = 100.0 * sum(1 for w in ws if w.startswith("o")) / n
        return {
            "n_tokens": n,
            "mean_len": round(mean_len, 3),
            "body_prose_absent_pct": round(body_absent, 2),
            "ol_ar_or_pct": round(ol_ar_or, 2),
            "y_bare_pct": round(y_bare, 2),
            "OTHER_cons_pct": round(other_c, 2),
            "any_gallows_pct": round(any_gal, 2),
            "pf_gallows_pct": round(pf_gal, 2),
            "gk_pct": round(gk_gal, 2),
            "starts_o_pct": round(starts_o, 2),
            "vec6": [mean_len, body_absent, ol_ar_or, y_bare, other_c, any_gal],
        }

    profiles = {g: profile_6d(groups[g]) for g in g_order}

    # Standardize 6D features across all 11 registers and compute Euclidean distance to Lc_Pharma_Jars
    M = np.array([profiles[g]["vec6"] for g in g_order], dtype=np.float64)
    mu = M.mean(axis=0)
    sd = np.where(M.std(axis=0) > 1e-9, M.std(axis=0), 1.0)
    Z = (M - mu) / sd
    z_lc = Z[0]

    ranked = []
    for i, g in enumerate(g_order):
        d6 = float(np.linalg.norm(Z[i] - z_lc))
        profiles[g]["dist_6d_to_Lc"] = round(d6, 4)
        del profiles[g]["vec6"]
        if g != "Lc_Pharma_Jars":
            ranked.append({"register": g, "dist_6d_to_Lc": round(d6, 4), "n_tokens": profiles[g]["n_tokens"]})
    ranked.sort(key=lambda x: x["dist_6d_to_Lc"])

    # Direct statistical comparisons: Lc vs Pharma_P0_w0 and Lc vs HerbalA_P0_w0 and Lc vs All_P0_w0
    lc_ws = groups["Lc_Pharma_Jars"]
    pp0_ws = groups["Pharma_P0_w0"]
    hp0_ws = groups["HerbalA_P0_w0"]
    ap0_ws = groups["All_P0_w0"]

    def compare_pair(ws1: list[str], ws2: list[str]) -> dict:
        _, p_len = mannwhitneyu([len(w) for w in ws1], [len(w) for w in ws2])
        def _f(fn):
            a = sum(1 for w in ws1 if fn(w))
            b = len(ws1) - a
            c = sum(1 for w in ws2 if fn(w))
            d = len(ws2) - c
            ov, pv = fisher_exact([[a, b], [c, d]])
            return {"pct1": round(100*a/len(ws1), 2), "pct2": round(100*c/len(ws2), 2), "or": round(float(ov), 3) if np.isfinite(ov) else 999.0, "p": float(f"{pv:.4g}")}
        return {
            "len_mw_p": float(f"{p_len:.4g}"),
            "body_absent": _f(lambda w: body_prose_cnt[w] == 0),
            "ol_ar_or": _f(lambda w: classify_suf10(w) in ("ol", "ar", "or")),
            "pf_gallows": _f(lambda w: ("p" in w or "f" in w)),
            "gk_gallows": _f(lambda w: "k" in w),
            "starts_o": _f(lambda w: w.startswith("o")),
        }

    cmp_lc_vs_pharma_p0 = compare_pair(lc_ws, pp0_ws)
    cmp_lc_vs_herbalA_p0 = compare_pair(lc_ws, hp0_ws)
    cmp_lc_vs_all_p0 = compare_pair(lc_ws, ap0_ws)
    # Also Pharma_P0_w0 vs Pharma_Body (does Pharma_P0_w0 show the same header signature?)
    cmp_pharma_p0_vs_body = compare_pair(pp0_ws, groups["Pharma_Body"])

    # 3-char / 4-char stem overlap between Lc and All_P0_w0 vs HerbalA_Body
    lc_c4 = {w[:4] for w in lc_ws if len(w) >= 4}
    p0_c4 = {w[:4] for w in ap0_ws if len(w) >= 4}
    lf_c4 = {w[:4] for w in groups["Lf_Pharma_Plants"] if len(w) >= 4}
    hb_c4 = {w[:4] for w in groups["HerbalA_Body"] if len(w) >= 4}
    ov_lc_p0_c4 = len(lc_c4 & p0_c4)
    ov_lc_lf_c4 = len(lc_c4 & lf_c4)
    ov_lc_hb_c4 = len(lc_c4 & hb_c4)

    print("  6D Morphological Proximity Ranking to Lc_Pharma_Jars (lower = closer):")
    for idx, r in enumerate(ranked):
        p = profiles[r["register"]]
        print(f"    #{idx+1:2d} {r['register']:18s}: d6D={r['dist_6d_to_Lc']:.3f} | len={p['mean_len']:.2f}, abs={p['body_prose_absent_pct']:5.1f}%, ol/ar/or={p['ol_ar_or_pct']:4.1f}%, gal={p['any_gallows_pct']:4.1f}%, pf={p['pf_gallows_pct']:4.1f}%")
    print(f"\n  Lc vs Pharma_P0_w0 (n={len(pp0_ws)}): len p={cmp_lc_vs_pharma_p0['len_mw_p']}, absent={cmp_lc_vs_pharma_p0['body_absent']['pct1']}% vs {cmp_lc_vs_pharma_p0['body_absent']['pct2']}% (p={cmp_lc_vs_pharma_p0['body_absent']['p']}), pf={cmp_lc_vs_pharma_p0['pf_gallows']['pct1']}% vs {cmp_lc_vs_pharma_p0['pf_gallows']['pct2']}% (p={cmp_lc_vs_pharma_p0['pf_gallows']['p']}), starts_o={cmp_lc_vs_pharma_p0['starts_o']['pct1']}% vs {cmp_lc_vs_pharma_p0['starts_o']['pct2']}% (p={cmp_lc_vs_pharma_p0['starts_o']['p']})")
    print(f"  Lc vs All_P0_w0 (n={len(ap0_ws)}): pf={cmp_lc_vs_all_p0['pf_gallows']['pct1']}% vs {cmp_lc_vs_all_p0['pf_gallows']['pct2']}% (OR={cmp_lc_vs_all_p0['pf_gallows']['or']}, p={cmp_lc_vs_all_p0['pf_gallows']['p']}) | starts_o={cmp_lc_vs_all_p0['starts_o']['pct1']}% vs {cmp_lc_vs_all_p0['starts_o']['pct2']}% (OR={cmp_lc_vs_all_p0['starts_o']['or']}, p={cmp_lc_vs_all_p0['starts_o']['p']})")
    print(f"  Lc 4-char core overlap ({len(lc_c4)} cores): {ov_lc_p0_c4} in All_P0_w0, {ov_lc_lf_c4} in Lf, {ov_lc_hb_c4} in HerbalA_Body")

    out = {
        "experiment": "Exp652 (勝負手): Lc Pharma Jars vs Special Non-Prose/Header Vocabularies (P0_w0, f66r, f57v)",
        "ranked_6d_proximity_to_Lc": ranked,
        "register_profiles": profiles,
        "direct_comparisons": {
            "Lc_vs_Pharma_P0_w0": cmp_lc_vs_pharma_p0,
            "Lc_vs_HerbalA_P0_w0": cmp_lc_vs_herbalA_p0,
            "Lc_vs_All_P0_w0": cmp_lc_vs_all_p0,
            "Pharma_P0_w0_vs_Pharma_Body": cmp_pharma_p0_vs_body,
        },
        "core4_overlap": {
            "n_Lc_core4": len(lc_c4),
            "overlap_All_P0_w0": ov_lc_p0_c4,
            "overlap_Lf": ov_lc_lf_c4,
            "overlap_HerbalA_Body": ov_lc_hb_c4,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp652_lc_pharma_jars_vs_special_nonprose_headers_p0_f66r_f57v.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp652()
