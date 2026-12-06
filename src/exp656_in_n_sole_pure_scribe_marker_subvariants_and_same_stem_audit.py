#!/usr/bin/env python3
"""
Exp656 (堅実1・W4): Dissecting `-in_n` — The SOLE Pure-Scribe Suffix Marker in Currier-B
========================================================================================
Exp653 proved that within Currier-B, 5/10 suffixes are PURE_DOMAIN while `-in_n` is the
SOLE PURE_SCRIBE marker (Scribe|Section +22.72%, p=1.99e-5 vs Section|Scribe +5.07%, p=0.139 NULL).

Here we dissect `-in_n` into 4 mutually exclusive sub-variants:
  - `-aiin` (e.g., daiin, qokaiin, okaiin)
  - `-ain`  (e.g., dain, qokain, okain)
  - `-iin_in` (ends in iin/in not preceded by 'a', e.g., oiin, chein)
  - `-n_other` (ends in 'n' not preceded by 'i', e.g., dan, okan)

We test:
  1. 100% Same-Section Herbal-B Control (H2 vs H3 vs H5): which sub-variant drives scribal separation?
  2. Currier-B Scribe x Sub-Variant orthogonal ANOVA (Sec|Scr vs Scr|Sec for each sub-variant).
  3. Exact Same-Stem `-aiin <-> -ain` Orthographic Switching across H2, H3, H5 (and H1..H5):
     do the EXACT SAME STEMS (d-, qok-, ok-, ot-, ch-, sh-, s-, k-, t-...) flip `X+aiin <-> X+ain` by scribe?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, f as f_dist, fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

SUB4 = ["aiin", "ain", "iin_in", "n_other"]


def classify_in_sub(w: str) -> str | None:
    if w.endswith("aiin"):
        return "aiin"
    if w.endswith("ain"):
        return "ain"
    if w.endswith("in"):
        return "iin_in"
    if w.endswith("n"):
        return "n_other"
    return None


def strip_in_stem(w: str, sub: str) -> str:
    if sub == "aiin":
        return w[:-4]
    if sub == "ain":
        return w[:-3]
    if sub == "iin_in":
        return w[:-3] if w.endswith("iin") else w[:-2]
    return w[:-1]


def ols_r2(X: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    return (1.0 - sse / sst if sst > 0 else 0.0), sse, int(rank)


def build_design(labels: list[str], cats: list[str]) -> np.ndarray:
    n = len(labels)
    cols = [np.array([1.0 if lb == c else 0.0 for lb in labels], dtype=np.float64) for c in cats[1:]]
    return np.column_stack(cols) if cols else np.zeros((n, 0), dtype=np.float64)


def run_exp656() -> dict:
    print("=" * 72)
    print("EXP 656: DISSECTING -in_n (SOLE PURE-SCRIBE MARKER) BY SUB-VARIANT & STEM")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect per-scribe, per-folio, and Herbal-B same-section counts
    scribe_tot = Counter()
    scribe_sub = defaultdict(Counter)
    hb_tot = Counter()
    hb_sub = defaultdict(Counter)
    fol_tot = Counter()
    fol_sub = defaultdict(Counter)
    fol_info = {}

    # Stem-level aiin vs ain per scribe (Currier-B only, plus all)
    stem_h2 = defaultdict(Counter)
    stem_h3 = defaultdict(Counter)
    stem_h5 = defaultdict(Counter)

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        hand = fm.get("H", "")
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        if hand not in ("1", "2", "3", "4", "5"):
            continue
        hkey = f"H{hand}"
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        fol_info[fol] = (hkey, sec_key, dial)

        for t in ln.tokens:
            w = t.word
            scribe_tot[hkey] += 1
            fol_tot[fol] += 1
            if sec_key == "H_B":
                hb_tot[hkey] += 1
            sub = classify_in_sub(w)
            if sub:
                scribe_sub[hkey][sub] += 1
                fol_sub[fol][sub] += 1
                if sec_key == "H_B":
                    hb_sub[hkey][sub] += 1
                if dial == "B" and sub in ("aiin", "ain"):
                    st = strip_in_stem(w, sub)
                    if len(st) >= 1:
                        if hkey == "H2":
                            stem_h2[st][sub] += 1
                        elif hkey == "H3":
                            stem_h3[st][sub] += 1
                        elif hkey == "H5":
                            stem_h5[st][sub] += 1

    # 1. All 5 Scribes summary
    scribe_profiles = {}
    for h in ("H1", "H2", "H3", "H4", "H5"):
        nt = scribe_tot[h]
        ni = sum(scribe_sub[h].values())
        aiin_share = 100.0 * scribe_sub[h]["aiin"] / max(1, scribe_sub[h]["aiin"] + scribe_sub[h]["ain"])
        scribe_profiles[h] = {
            "n_tokens": nt,
            "n_in_n": ni,
            "in_n_pct_of_all": round(100.0 * ni / nt, 2) if nt else 0.0,
            "sub_pct_of_all": {s: round(100.0 * scribe_sub[h][s] / nt, 2) if nt else 0.0 for s in SUB4},
            "sub_counts": {s: int(scribe_sub[h][s]) for s in SUB4},
            "aiin_over_aiin_plus_ain_pct": round(aiin_share, 2),
        }
        print(f"  {h} (n={nt:5d}): in_n={scribe_profiles[h]['in_n_pct_of_all']:5.2f}% | "
              f"-aiin={scribe_profiles[h]['sub_pct_of_all']['aiin']:4.2f}%, -ain={scribe_profiles[h]['sub_pct_of_all']['ain']:4.2f}%, "
              f"-in={scribe_profiles[h]['sub_pct_of_all']['iin_in']:4.2f}%, -n={scribe_profiles[h]['sub_pct_of_all']['n_other']:4.2f}% | aiin/(aiin+ain)={aiin_share:5.1f}%")

    # 2. Strict Same-Section Herbal-B Control (H2 vs H3 vs H5)
    hb_profiles = {}
    hb_mat_total = []
    hb_mat_aiin_ain = []
    for h in ("H2", "H3", "H5"):
        nt = hb_tot[h]
        ni = sum(hb_sub[h].values())
        a_c, an_c = hb_sub[h]["aiin"], hb_sub[h]["ain"]
        hb_mat_total.append([ni, nt - ni])
        hb_mat_aiin_ain.append([a_c, an_c])
        hb_profiles[h] = {
            "n_tokens": nt,
            "n_in_n": ni,
            "in_n_pct": round(100.0 * ni / nt, 2) if nt else 0.0,
            "aiin_cnt": int(a_c), "ain_cnt": int(an_c),
            "aiin_pct_of_all": round(100.0 * a_c / nt, 2) if nt else 0.0,
            "ain_pct_of_all": round(100.0 * an_c / nt, 2) if nt else 0.0,
            "aiin_share_pct": round(100.0 * a_c / max(1, a_c + an_c), 2),
        }
    chi2_hb_tot, p_hb_tot, _, _ = chi2_contingency(np.array(hb_mat_total))
    chi2_hb_aa, p_hb_aa, _, _ = chi2_contingency(np.array(hb_mat_aiin_ain))
    # Direct H2 vs H3 within Herbal-B on total in_n and aiin vs ain
    or_hb_h23_tot, p_hb_h23_tot = fisher_exact([hb_mat_total[0], hb_mat_total[1]])
    or_hb_h23_aa, p_hb_h23_aa = fisher_exact([hb_mat_aiin_ain[0], hb_mat_aiin_ain[1]])

    # 3. Within Currier-B Orthogonal ANOVA on each of the 4 sub-variants + aiin/(aiin+ain) ratio
    cb_rows = []
    for fol, (hkey, skey, dial) in sorted(fol_info.items()):
        if dial == "B" and hkey in ("H2", "H3", "H5") and fol_tot[fol] >= 25:
            nt = fol_tot[fol]
            a_c, an_c = fol_sub[fol]["aiin"], fol_sub[fol]["ain"]
            cb_rows.append({
                "folio": fol, "scribe": hkey, "section": skey,
                "aiin": a_c / nt, "ain": an_c / nt,
                "iin_in": fol_sub[fol]["iin_in"] / nt, "n_other": fol_sub[fol]["n_other"] / nt,
                "aiin_ratio": a_c / (a_c + an_c) if (a_c + an_c) >= 3 else np.nan,
            })

    def run_sub_anova(y_vals: np.ndarray, scr_list: list[str], sec_list: list[str]) -> dict:
        n_f = len(y_vals)
        u_scr, u_sec = sorted(set(scr_list)), sorted(set(sec_list))
        ones = np.ones((n_f, 1))
        X_scr = np.hstack([ones, build_design(scr_list, u_scr)])
        X_sec = np.hstack([ones, build_design(sec_list, u_sec)])
        X_both = np.hstack([ones, build_design(scr_list, u_scr), build_design(sec_list, u_sec)])
        r2_scr, sse_scr, rk_scr = ols_r2(X_scr, y_vals)
        r2_sec, sse_sec, rk_sec = ols_r2(X_sec, y_vals)
        r2_both, sse_both, rk_both = ols_r2(X_both, y_vals)
        d_sec = r2_both - r2_scr
        d_scr = r2_both - r2_sec
        df_res = max(1, n_f - rk_both)
        f_sec = ((sse_scr - sse_both) / max(1, rk_both - rk_scr)) / (sse_both / df_res) if sse_both > 0 else 0.0
        p_sec = float(f_dist.sf(f_sec, max(1, rk_both - rk_scr), df_res))
        f_scr = ((sse_sec - sse_both) / max(1, rk_both - rk_sec)) / (sse_both / df_res) if sse_both > 0 else 0.0
        p_scr = float(f_dist.sf(f_scr, max(1, rk_both - rk_sec), df_res))
        return {
            "n_folios": n_f,
            "unique_section_pct": round(100.0 * d_sec, 2), "unique_section_p": float(f"{p_sec:.4g}"),
            "unique_scribe_pct": round(100.0 * d_scr, 2), "unique_scribe_p": float(f"{p_scr:.4g}"),
        }

    sub_anova = {}
    for k in ("aiin", "ain", "iin_in", "n_other", "aiin_ratio"):
        valid = [r for r in cb_rows if not np.isnan(r[k])]
        sub_anova[k] = run_sub_anova(
            np.array([r[k] for r in valid], dtype=np.float64),
            [r["scribe"] for r in valid],
            [r["section"] for r in valid],
        )

    # 4. Exact Same-Stem `X+aiin <-> X+ain` Tracking: H2 vs H3 across Currier-B
    shared_stems = sorted(
        st for st in stem_h2
        if st in stem_h3 and (stem_h2[st]["aiin"] + stem_h2[st]["ain"]) >= 5 and (stem_h3[st]["aiin"] + stem_h3[st]["ain"]) >= 5
    )
    h2_rates, h3_rates = [], []
    p_h2_a, p_h2_an, p_h3_a, p_h3_an = 0, 0, 0, 0
    stem_details = []
    for st in shared_stems:
        a2, n2 = stem_h2[st]["aiin"], stem_h2[st]["ain"]
        a3, n3 = stem_h3[st]["aiin"], stem_h3[st]["ain"]
        r2 = a2 / (a2 + n2)
        r3 = a3 / (a3 + n3)
        h2_rates.append(r2)
        h3_rates.append(r3)
        p_h2_a += a2; p_h2_an += n2; p_h3_a += a3; p_h3_an += n3
        stem_details.append({
            "stem": st, "H2_aiin": int(a2), "H2_ain": int(n2), "H2_aiin_pct": round(100*r2, 1),
            "H3_aiin": int(a3), "H3_ain": int(n3), "H3_aiin_pct": round(100*r3, 1),
            "H3_minus_H2_pp": round(100*(r3 - r2), 1),
        })
    _, p_stem_wilc = wilcoxon(h3_rates, h2_rates) if len(shared_stems) >= 5 else (0.0, 1.0)
    or_stem_pool, p_stem_pool = fisher_exact([[p_h3_a, p_h3_an], [p_h2_a, p_h2_an]])
    n_h3_higher = sum(1 for r3, r2 in zip(h3_rates, h2_rates) if r3 > r2)

    print(f"\n  Same-Section Herbal-B Control (H2 vs H3 vs H5):")
    for h in ("H2", "H3", "H5"):
        d = hb_profiles[h]
        print(f"    {h}: in_n={d['in_n_pct']}% | -aiin={d['aiin_pct_of_all']}% ({d['aiin_cnt']}), -ain={d['ain_pct_of_all']}% ({d['ain_cnt']}), aiin_share={d['aiin_share_pct']}%")
    print(f"    3-scribe chi2: total in_n p={p_hb_tot:.4g} | aiin vs ain p={p_hb_aa:.4g} (H2 vs H3 aiin/ain OR={or_hb_h23_aa:.3f}, p={p_hb_h23_aa:.4g})")
    print(f"\n  Currier-B Sub-Variant Orthogonal ANOVA:")
    for k, v in sub_anova.items():
        print(f"    {k:10s}: Sec|Scr=+{v['unique_section_pct']:5.2f}% (p={v['unique_section_p']:.2e}) | Scr|Sec=+{v['unique_scribe_pct']:5.2f}% (p={v['unique_scribe_p']:.2e})")
    print(f"\n  Same-Stem X+aiin vs X+ain (H2 vs H3, {len(shared_stems)} stems): H3>H2 in {n_h3_higher}/{len(shared_stems)} stems, "
          f"mean H2 {100*np.mean(h2_rates):.1f}% -> H3 {100*np.mean(h3_rates):.1f}% (Wilcoxon p={p_stem_wilc:.4g}, pooled OR={or_stem_pool:.3f}, p={p_stem_pool:.3e})")

    out = {
        "experiment": "Exp656: Dissecting -in_n (Sole Pure-Scribe Marker) by Sub-Variant (-aiin/-ain/-in/-n) & Same-Stem Switching",
        "all_5_scribes": scribe_profiles,
        "same_section_herbalB_control": {
            "by_scribe": hb_profiles,
            "3scribe_total_in_n_chi2": round(float(chi2_hb_tot), 3),
            "3scribe_total_in_n_p": float(f"{p_hb_tot:.4g}"),
            "3scribe_aiin_vs_ain_chi2": round(float(chi2_hb_aa), 3),
            "3scribe_aiin_vs_ain_p": float(f"{p_hb_aa:.4g}"),
            "H2_vs_H3_total_in_n": {"or": round(float(or_hb_h23_tot), 3), "p": float(f"{p_hb_h23_tot:.4g}")},
            "H2_vs_H3_aiin_vs_ain": {"or": round(float(or_hb_h23_aa), 3), "p": float(f"{p_hb_h23_aa:.4g}")},
        },
        "currier_b_subvariant_anova": sub_anova,
        "same_stem_H2_vs_H3_aiin_vs_ain": {
            "n_shared_stems": len(shared_stems),
            "n_stems_H3_gt_H2_aiin": n_h3_higher,
            "mean_H2_aiin_pct": round(100.0 * float(np.mean(h2_rates)), 2) if h2_rates else 0.0,
            "mean_H3_aiin_pct": round(100.0 * float(np.mean(h3_rates)), 2) if h3_rates else 0.0,
            "wilcoxon_p": float(f"{p_stem_wilc:.4g}"),
            "pooled_H3_over_H2_or": round(float(or_stem_pool), 3),
            "pooled_H3_over_H2_p": float(f"{p_stem_pool:.4g}"),
            "stems": sorted(stem_details, key=lambda x: -abs(x["H3_minus_H2_pp"]))[:15],
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp656_in_n_sole_pure_scribe_marker_subvariants_and_same_stem_audit.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp656()
