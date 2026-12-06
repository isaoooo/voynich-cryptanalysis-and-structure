#!/usr/bin/env python3
"""
Exp659 (堅実1・W4): Dissecting the Pure-Domain `aiin / (aiin + ain)` Ratio Across Sections,
Same-Stem Minimal Pairs, Line Position & Neighbor Syntax
===========================================================================================
Exp656 discovered a striking twist: total `-in_n` rate is the SOLE pure-scribe marker in Currier-B,
yet its internal ratio `aiin / (aiin + ain)` flips back to a PURE_DOMAIN marker
(Section|Scribe +32.68%, p=4.45e-6 vs Scribe|Section +2.19%, p=0.297 NULL).

Here we dissect `X+aiin` vs `X+ain` across:
  1. All 8 manuscript sections (H_A, P, H_B, B, S, A, C, Z) + blind Odd->Even replication.
  2. Exact Same-Stem Minimal Pairs (all stems with >=5 X+aiin AND >=5 X+ain in Currier-B & All Prose:
     d-, qok-, ok-, ot-, ch-, sh-, s-, k-, t-, ol-, or-, l-, r-...):
     - Line position (`rel_pos`), `W_0`, `W_last` (paired Wilcoxon across stems + pooled MWU).
     - Left & Right neighbor class distributions (8-class chi2 & P:qo / S:edy / BOUNDARY shifts).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def nb_cls(w: str | None) -> str:
    if w is None:
        return "BOUNDARY"
    if w.startswith("qo"):
        return "P:qo"
    if w.endswith(("edy", "eedy")):
        return "S:edy"
    if w.endswith(("ey", "eey")):
        return "S:ey"
    if w.endswith(("al", "ol")):
        return "S:al_ol"
    if w.endswith(("ar", "or")):
        return "S:ar_or"
    if w.endswith(("in", "n")):
        return "S:in"
    return "OTHER"


def run_exp659() -> dict:
    print("=" * 72)
    print("EXP 659: PURE-DOMAIN aiin/(aiin+ain) RATIO — SECTIONS, MINIMAL PAIRS & SYNTAX")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    sec_cnt = defaultdict(Counter)
    sec_odd = defaultdict(Counter)
    sec_even = defaultdict(Counter)
    stem_recs = defaultdict(lambda: {"aiin": [], "ain": []})
    curB_recs = {"aiin": [], "ain": []}

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        if not sec_key:
            continue
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        is_odd = (folio_num(fol) % 2 == 1)

        for j, w in enumerate(ws):
            if w.endswith("aiin"):
                sub, st = "aiin", w[:-4]
            elif w.endswith("ain"):
                sub, st = "ain", w[:-3]
            else:
                continue

            sec_cnt[sec_key][sub] += 1
            if is_odd:
                sec_odd[sec_key][sub] += 1
            else:
                sec_even[sec_key][sub] += 1

            if ln.locus_class == "P" and len(st) >= 1:
                rel_pos = j / (L - 1) if L > 1 else 0.5
                rec = {
                    "word": w, "stem": st, "sec": sec_key, "dial": dial,
                    "rel_pos": rel_pos, "is_w0": j == 0, "is_wlast": j == L - 1,
                    "is_odd": is_odd,
                    "left": nb_cls(ws[j - 1] if j > 0 else None),
                    "right": nb_cls(ws[j + 1] if j < L - 1 else None),
                }
                stem_recs[st][sub].append(rec)
                if dial == "B":
                    curB_recs[sub].append(rec)

    # 1. Section profile & blind Odd->Even replication
    sec_order = ["H_A", "P", "H_B", "B", "S", "A", "C", "Z"]
    sec_out = {}
    mat_sec = []
    odd_vec, even_vec = [], []
    for s in sec_order:
        a, an = sec_cnt[s]["aiin"], sec_cnt[s]["ain"]
        tot = a + an
        mat_sec.append([a, an])
        oa, oan = sec_odd[s]["aiin"], sec_odd[s]["ain"]
        ea, ean = sec_even[s]["aiin"], sec_even[s]["ain"]
        if (oa + oan) >= 10 and (ea + ean) >= 10:
            odd_vec.append(oa / (oa + oan))
            even_vec.append(ea / (ea + ean))
        sec_out[s] = {
            "aiin": int(a), "ain": int(an), "total": int(tot),
            "aiin_pct": round(100.0 * a / tot, 2) if tot else 0.0,
            "odd_aiin_pct": round(100.0 * oa / (oa + oan), 1) if (oa + oan) else 0.0,
            "even_aiin_pct": round(100.0 * ea / (ea + ean), 1) if (ea + ean) else 0.0,
        }
        print(f"  Sec {s:3s}: aiin={a:4d}, ain={an:4d} -> aiin%={sec_out[s]['aiin_pct']:5.1f}% (O:{sec_out[s]['odd_aiin_pct']:4.1f} / E:{sec_out[s]['even_aiin_pct']:4.1f})")

    chi2_s, p_s, _, _ = chi2_contingency(np.array(mat_sec))
    r_oe, p_oe = spearmanr(odd_vec, even_vec) if len(odd_vec) >= 4 else (0.0, 1.0)

    # Key within-Currier-B section contrast: Herbal-B vs Balneo vs Q20
    or_hb_b, p_hb_b = fisher_exact([[sec_cnt["H_B"]["aiin"], sec_cnt["H_B"]["ain"]], [sec_cnt["B"]["aiin"], sec_cnt["B"]["ain"]]])
    or_s_b, p_s_b = fisher_exact([[sec_cnt["S"]["aiin"], sec_cnt["S"]["ain"]], [sec_cnt["B"]["aiin"], sec_cnt["B"]["ain"]]])

    # 2. Same-Stem Minimal Pairs (All stems with >= 10 aiin AND >= 10 ain in prose)
    valid_stems = sorted(st for st, d in stem_recs.items() if len(d["aiin"]) >= 10 and len(d["ain"]) >= 10)
    pos_aiin, pos_ain = [], []
    wl_aiin, wl_ain = [], []
    w0_aiin, w0_ain = [], []
    pair_rows = []
    for st in valid_stems:
        ra, ran = stem_recs[st]["aiin"], stem_recs[st]["ain"]
        pa = float(np.mean([r["rel_pos"] for r in ra]))
        pan = float(np.mean([r["rel_pos"] for r in ran]))
        wa = float(np.mean([r["is_wlast"] for r in ra]))
        wan = float(np.mean([r["is_wlast"] for r in ran]))
        w0a = float(np.mean([r["is_w0"] for r in ra]))
        w0an = float(np.mean([r["is_w0"] for r in ran]))
        pos_aiin.append(pa); pos_ain.append(pan)
        wl_aiin.append(wa); wl_ain.append(wan)
        w0_aiin.append(w0a); w0_ain.append(w0an)
        _, p_mw_st = mannwhitneyu([r["rel_pos"] for r in ra], [r["rel_pos"] for r in ran])
        pair_rows.append({
            "stem": st, "n_aiin": len(ra), "n_ain": len(ran),
            "pos_aiin": round(pa, 4), "pos_ain": round(pan, 4), "delta_pos_ain_minus_aiin": round(pan - pa, 4),
            "wlast_aiin_pct": round(100*wa, 1), "wlast_ain_pct": round(100*wan, 1),
            "pos_mw_p": float(f"{p_mw_st:.4g}"),
        })

    _, p_wilc_pos = wilcoxon(pos_ain, pos_aiin) if len(valid_stems) >= 5 else (0.0, 1.0)
    _, p_wilc_wl = wilcoxon(wl_ain, wl_aiin) if len(valid_stems) >= 5 else (0.0, 1.0)
    n_ain_later = sum(1 for a, b in zip(pos_ain, pos_aiin) if a > b)

    # 3. Currier-B Pooled Syntax (aiin vs ain: line pos, W_last, Left/Right neighbors)
    cb_a, cb_an = curB_recs["aiin"], curB_recs["ain"]
    _, p_cb_pos = mannwhitneyu([r["rel_pos"] for r in cb_a], [r["rel_pos"] for r in cb_an])
    nb_keys = ["BOUNDARY", "P:qo", "S:edy", "S:ey", "S:al_ol", "S:ar_or", "S:in", "OTHER"]
    l_a = Counter(r["left"] for r in cb_a); l_an = Counter(r["left"] for r in cb_an)
    r_a = Counter(r["right"] for r in cb_a); r_an = Counter(r["right"] for r in cb_an)
    chi2_l, p_l, _, _ = chi2_contingency(np.array([[l_a[k] for k in nb_keys], [l_an[k] for k in nb_keys]]))
    chi2_r, p_r, _, _ = chi2_contingency(np.array([[r_a[k] for k in nb_keys], [r_an[k] for k in nb_keys]]))
    # Specific W_last and Right-BOUNDARY & Right-P:qo Fisher in Currier-B
    or_cb_wl, p_cb_wl = fisher_exact([
        [sum(r["is_wlast"] for r in cb_an), sum(not r["is_wlast"] for r in cb_an)],
        [sum(r["is_wlast"] for r in cb_a), sum(not r["is_wlast"] for r in cb_a)],
    ])
    or_cb_rqo, p_cb_rqo = fisher_exact([
        [r_an["P:qo"], len(cb_an) - r_an["P:qo"]],
        [r_a["P:qo"], len(cb_a) - r_a["P:qo"]],
    ])

    print(f"\n  8-Section chi2={chi2_s:.1f} (p={p_s:.3e}) | Blind Odd->Even r={r_oe:+.4f} (p={p_oe:.4g})")
    print(f"  Within Currier-B: H_B vs Balneo OR={or_hb_b:.3f} (p={p_hb_b:.3e}) | Q20 vs Balneo OR={or_s_b:.3f} (p={p_s_b:.3e})")
    print(f"  Same-Stem Minimal Pairs ({len(valid_stems)} stems >=10 each): ain>aiin pos in {n_ain_later}/{len(valid_stems)} stems, "
          f"mean aiin={np.mean(pos_aiin):.4f} vs ain={np.mean(pos_ain):.4f} (Wilcoxon p={p_wilc_pos:.4g}, W_last p={p_wilc_wl:.4g})")
    print(f"  Currier-B Syntax: pos aiin={np.mean([r['rel_pos'] for r in cb_a]):.4f} vs ain={np.mean([r['rel_pos'] for r in cb_an]):.4f} (MW p={p_cb_pos:.4g}), "
          f"W_last ain/aiin OR={or_cb_wl:.3f} (p={p_cb_wl:.4g}), Left chi2={chi2_l:.1f} (p={p_l:.3e}), Right chi2={chi2_r:.1f} (p={p_r:.3e})")

    out = {
        "experiment": "Exp659: Pure-Domain aiin/(aiin+ain) Ratio Across Sections, Same-Stem Minimal Pairs & Syntax",
        "section_profile": {
            "by_section": sec_out,
            "8section_chi2": round(float(chi2_s), 2),
            "8section_p": float(f"{p_s:.4g}"),
            "blind_odd_even_r": round(float(r_oe), 4),
            "blind_odd_even_p": float(f"{p_oe:.4g}"),
            "CurB_HerbalB_vs_Balneo": {"or": round(float(or_hb_b), 3), "p": float(f"{p_hb_b:.4g}")},
            "CurB_Q20_vs_Balneo": {"or": round(float(or_s_b), 3), "p": float(f"{p_s_b:.4g}")},
        },
        "same_stem_minimal_pairs": {
            "n_stems_ge10_each": len(valid_stems),
            "n_stems_ain_later_than_aiin": n_ain_later,
            "mean_pos_aiin": round(float(np.mean(pos_aiin)), 4) if pos_aiin else 0.0,
            "mean_pos_ain": round(float(np.mean(pos_ain)), 4) if pos_ain else 0.0,
            "pos_wilcoxon_p": float(f"{p_wilc_pos:.4g}"),
            "wlast_wilcoxon_p": float(f"{p_wilc_wl:.4g}"),
            "stems": sorted(pair_rows, key=lambda x: -(x["n_aiin"] + x["n_ain"])),
        },
        "currier_b_syntax": {
            "n_aiin": len(cb_a), "n_ain": len(cb_an),
            "mean_pos_aiin": round(float(np.mean([r["rel_pos"] for r in cb_a])), 4),
            "mean_pos_ain": round(float(np.mean([r["rel_pos"] for r in cb_an])), 4),
            "pos_mw_p": float(f"{p_cb_pos:.4g}"),
            "wlast_ain_over_aiin_or": round(float(or_cb_wl), 3),
            "wlast_ain_over_aiin_p": float(f"{p_cb_wl:.4g}"),
            "left_8class_chi2": round(float(chi2_l), 2),
            "left_8class_p": float(f"{p_l:.4g}"),
            "right_8class_chi2": round(float(chi2_r), 2),
            "right_8class_p": float(f"{p_r:.4g}"),
            "right_P_qo_ain_over_aiin_or": round(float(or_cb_rqo), 3),
            "right_P_qo_ain_over_aiin_p": float(f"{p_cb_rqo:.4g}"),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp659_aiin_vs_ain_minimal_pairs_domain_position_and_syntax.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp659()
