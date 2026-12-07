#!/usr/bin/env python3
"""
Exp798 (Solid 2 — Track A): Connecting W4 Stars Folio Signatures (+26.3pp)
to W10 Zodiac Solar Dial (V:a/V:e) & Quire-20 Starred Paragraph Structure
==========================================================================
Exp794 showed that Quire 20 Stars (f103r-f116r, 25 folios) has the strongest
within-section folio-specific core signatures in MS 408 (+26.3pp), while
Exp760 showed Zodiac's vowel-neutral base V:a% transfers to Prose (r=+0.757).

Here we test whether Quire 20's 25 starred-recipe folios & ~290 paragraphs
are organized along the Zodiac V:a/V:e (Hot/Cold) or -edy/-ey dial:
  1. Folio-level Odd->Even reliability of V:a/(V:a+V:e) and -edy/(-edy+-ey)
     across all 25 Stars folios.
  2. Within-Folio vs Between-Folio Paragraph Variance (ANOVA F-test) of
     V:a/(V:a+V:e) and -edy%: Are starred recipes grouped into seasonal/
     humoral folios, OR do individual recipes switch mode on the same folio?
  3. Quire-20 Progression & Starred-Paragraph Density: Does V:a%, -edy%, or
     the top W4 signature parents (ched, lkch, pched, ksh) track folio order
     (f103r -> f116r) or number of starred paragraphs per folio?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import f_oneway, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def va_and_edy_rates(words: list[str]) -> tuple[float, float]:
    na = sum(1 for w in words if ("al" in w or "ar" in w or "aiin" in w or "ain" in w) and not ("ey" in w or "ee" in w or "edy" in w))
    ne = sum(1 for w in words if ("ey" in w or "ee" in w or "edy" in w) and not ("al" in w or "ar" in w or "aiin" in w or "ain" in w))
    n_edy = sum(1 for w in words if "edy" in w)
    n_ey = sum(1 for w in words if ("ey" in w or "ee" in w) and "edy" not in w)
    return 100.0 * na / max(na + ne, 1), 100.0 * n_edy / max(n_edy + n_ey, 1)


def run_exp798() -> dict:
    print("=== Exp798 (Solid 2 — Track A): Stars W4 Signature Folios vs Zodiac V:a/V:e Dial & Q20 Structure ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # Preserve manuscript folio order for Quire 20 Stars
    fol_order = []
    fol_lines_w = defaultdict(list)
    fol_paras_w = defaultdict(list)

    cur_fol = None
    cur_para = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        if sec != "Stars":
            continue
        if r.folio not in fol_lines_w:
            fol_order.append(r.folio)
        ws = [t.word for t in r.tokens]
        fol_lines_w[r.folio].append(ws)
        if r.is_para_start_line or r.folio != cur_fol:
            if cur_para and cur_fol is not None:
                fol_paras_w[cur_fol].append(cur_para)
            cur_para = list(ws)
            cur_fol = r.folio
        else:
            cur_para.extend(ws)
    if cur_para and cur_fol is not None:
        fol_paras_w[cur_fol].append(cur_para)

    stars_fols = [f for f in fol_order if len(fol_lines_w[f]) >= 6]
    n_f = len(stars_fols)

    # 1. Odd->Even folio reliability of V:a% and -edy%
    odd_va, even_va, odd_edy, even_edy = [], [], [], []
    full_va, full_edy, n_paras, fol_idx = [], [], [], []
    w4_stems = ("ched", "lkch", "pched", "ksh")
    w4_rates = {s: [] for s in w4_stems}

    for idx, f in enumerate(stars_fols):
        lns = fol_lines_w[f]
        ow = [w for li, ln in enumerate(lns) if li % 2 == 0 for w in ln]
        ew = [w for li, ln in enumerate(lns) if li % 2 == 1 for w in ln]
        aw = [w for ln in lns for w in ln]
        ova, oed = va_and_edy_rates(ow)
        eva, eed = va_and_edy_rates(ew)
        fva, fed = va_and_edy_rates(aw)
        odd_va.append(ova); even_va.append(eva)
        odd_edy.append(oed); even_edy.append(eed)
        full_va.append(fva); full_edy.append(fed)
        n_paras.append(len(fol_paras_w[f]))
        fol_idx.append(idx)

        stems = Counter(ms_split(w)[0] for w in aw)
        for s in w4_stems:
            w4_rates[s].append(100.0 * stems[s] / max(len(aw), 1))

    r_oe_va, p_oe_va = spearmanr(odd_va, even_va)
    r_oe_edy, p_oe_edy = spearmanr(odd_edy, even_edy)
    print(f"  1. Stars Odd->Even Folio Reliability (n={n_f}): V:a r={r_oe_va:+.4f} (p={p_oe_va:.2e}) | -edy r={r_oe_edy:+.4f} (p={p_oe_edy:.2e})")

    # 2. Within-Folio vs Between-Folio Paragraph Variance (ANOVA)
    va_groups, edy_groups = [], []
    n_valid_paras = 0
    for f in stars_fols:
        vg, eg = [], []
        for pws in fol_paras_w[f]:
            if len(pws) >= 12:
                va_p, ed_p = va_and_edy_rates(pws)
                vg.append(va_p)
                eg.append(ed_p)
                n_valid_paras += 1
        if len(vg) >= 2:
            va_groups.append(vg)
            edy_groups.append(eg)

    f_va, pf_va = f_oneway(*va_groups)
    f_ed, pf_ed = f_oneway(*edy_groups)
    # Eta-squared (share of paragraph variance explained by folio)
    def eta_sq(groups):
        all_v = np.concatenate(groups)
        gm = all_v.mean()
        ss_b = sum(len(g) * (np.mean(g) - gm) ** 2 for g in groups)
        ss_t = float(np.sum((all_v - gm) ** 2))
        return round(float(ss_b / max(ss_t, 1e-12)), 4)

    eta_va = eta_sq(va_groups)
    eta_ed = eta_sq(edy_groups)
    print(f"  2. Paragraph ANOVA (n={n_valid_paras} paras across {len(va_groups)} fols): V:a F={f_va:.2f} (p={pf_va:.2e}, eta2={eta_va:.3f}) | -edy F={f_ed:.2f} (p={pf_ed:.2e}, eta2={eta_ed:.3f})")

    # 3. Quire-20 Progression, Paragraph Density & W4 Signature Parent Coupling
    r_ord_va, p_ord_va = spearmanr(fol_idx, full_va)
    r_ord_ed, p_ord_ed = spearmanr(fol_idx, full_edy)
    r_np_va, p_np_va = spearmanr(n_paras, full_va)
    r_np_ed, p_np_ed = spearmanr(n_paras, full_edy)
    r_va_ed, p_va_ed = spearmanr(full_va, full_edy)

    print(f"  3. Q20 Folio Order (f103r->f116r): V:a r={r_ord_va:+.4f} (p={p_ord_va:.4f}) | -edy r={r_ord_ed:+.4f} (p={p_ord_ed:.4f})")
    print(f"     Starred Para Count / Folio    : V:a r={r_np_va:+.4f} (p={p_np_va:.4f}) | -edy r={r_np_ed:+.4f} (p={p_np_ed:.4f}) | V:a vs -edy r={r_va_ed:+.4f} (p={p_va_ed:.4f})")

    w4_links = {}
    for s in w4_stems:
        rv, pv = spearmanr(w4_rates[s], full_va)
        re, pe = spearmanr(w4_rates[s], full_edy)
        w4_links[s] = {"vs_va_r": round(float(rv), 4), "vs_va_p": round(float(pv), 4), "vs_edy_r": round(float(re), 4), "vs_edy_p": round(float(pe), 4)}
        print(f"     W4 sig '{s:5s}': vs V:a r={rv:+.3f} (p={pv:.4f}) | vs -edy r={re:+.3f} (p={pe:.4f})")

    res = {
        "experiment": "Exp798_Stars_W4_Signature_Folios_vs_Zodiac_Solar_Dial_and_Q20_Structure",
        "n_folios": n_f,
        "n_valid_paragraphs": n_valid_paras,
        "odd_even_reliability": {
            "va_r": round(float(r_oe_va), 4), "va_p": float(p_oe_va),
            "edy_r": round(float(r_oe_edy), 4), "edy_p": float(p_oe_edy),
        },
        "paragraph_anova": {
            "va_F": round(float(f_va), 3), "va_p": float(pf_va), "va_eta2": eta_va,
            "edy_F": round(float(f_ed), 3), "edy_p": float(pf_ed), "edy_eta2": eta_ed,
        },
        "q20_correlations": {
            "order_vs_va_r": round(float(r_ord_va), 4), "order_vs_va_p": round(float(p_ord_va), 4),
            "order_vs_edy_r": round(float(r_ord_ed), 4), "order_vs_edy_p": round(float(p_ord_ed), 4),
            "nparas_vs_va_r": round(float(r_np_va), 4), "nparas_vs_va_p": round(float(p_np_va), 4),
            "nparas_vs_edy_r": round(float(r_np_ed), 4), "nparas_vs_edy_p": round(float(p_np_ed), 4),
            "va_vs_edy_r": round(float(r_va_ed), 4), "va_vs_edy_p": round(float(p_va_ed), 4),
        },
        "w4_signature_parent_links": w4_links,
    }
    out_p = ROOT / "results/exp798_stars_w4_signature_folios_vs_zodiac_solar_dial_and_q20_structure.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp798()
