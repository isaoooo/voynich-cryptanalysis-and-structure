#!/usr/bin/env python3
"""
Exp562 (External Decipherment Probe / 勝負手): Confronting MS 408's Prose-Predicate (-edy/-ey) vs
Diagram-Noun (-or/-ol) Split Against Authentic Latin Verb/Noun Inflections & Physical Illustration Features.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3 directly via external Latin corpora AND physical illustration descriptors
    (strictly avoiding already-falsified naive whole-page Mantel / color palette scans).
  - Exp557/559: In MS 408, -edy/-ey are the #1 prose paragraph-switching suffixes (blind O->E r=+0.651)
    yet appear 0.0%-1.2% on physical @Lf/@Lc diagram labels, whereas -or/-ol appear 5.5%-6.4% on @Lf.

Part A (External Authentic Latin POS/Inflection Benchmark):
  On authentic 11c Macer Floridus (76 chapters) & Apicius recipes (34 multi-line blocks), compare
  folio-centered within-page trade-off & dispersion of:
    - Latin Verbal Inflections (-at, -et, -it, -nt, -tur, -re, -to, -te)
    - Latin Nominal Case Endings (-us, -um, -am, -ae, -is, -os, -as, -ibus)
  against MS 408's (-edy + -ey) vs (-or + -ol)!

Part B (Targeted Physical Illustration Anchor Test — Pre-Registered Single Index):
  Test whether MS 408's folio-level Prose-Predicate Index = (-edy + -ey) / (-edy + -ey + -or + -ol)
  correlates with physical illustration features in:
    - Balneo (n=19 folios): blue_pigment_pct (water), total_illustration_pct
    - Herbal-B (n=24 folios): green_foliage_pct, root_to_canopy_ratio, total_illustration_pct
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp562_external_latin_verb_noun_and_visual_predicate_ratio_showdown.json"
LAT_VERB_SUFS = ("ntur", "tur", "tis", "mus", "at", "et", "it", "nt", "re", "to", "te")
LAT_NOUN_SUFS = ("ibus", "orum", "arum", "us", "um", "am", "em", "ae", "as", "os", "is")


def _get_suf(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s
    return ""


def _lat_class(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    if len(w) < 4:
        return ""
    for s in LAT_VERB_SUFS:
        if w.endswith(s):
            return "VERB"
    for s in LAT_NOUN_SUFS:
        if w.endswith(s):
            return "NOUN"
    return ""


def _latin_verb_noun_tradeoff(paras_lines: list[list[list[str]]], group_size: int = 6) -> dict:
    # Compute folio-centered VERB vs NOUN rate correlation across paragraphs
    raw = []
    for pl in paras_lines:
        ws = [w for ln_ in pl for w in ln_]
        if len(ws) < 15:
            continue
        c = Counter(_lat_class(w) for w in ws)
        raw.append((c["VERB"] / len(ws), c["NOUN"] / len(ws)))
    cv, cn = [], []
    for start in range(0, len(raw), group_size):
        grp = raw[start:start + group_size]
        if len(grp) < 3:
            continue
        mv = float(np.mean([x[0] for x in grp]))
        mn = float(np.mean([x[1] for x in grp]))
        for v, n in grp:
            cv.append(v - mv)
            cn.append(n - mn)
    r, p = spearmanr(cv, cn)
    return {
        "n_paragraphs": len(cv),
        "mean_verb_pct": round(100.0 * float(np.mean([x[0] for x in raw])), 2),
        "mean_noun_pct": round(100.0 * float(np.mean([x[1] for x in raw])), 2),
        "folio_centered_verb_vs_noun_r": round(float(r), 4),
        "p_value": float(f"{p:.3e}") if p < 1e-4 else round(float(p), 5),
    }


def run_exp562() -> dict:
    # Part A: Authentic Latin Macer & Apicius vs MS 408
    corp = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]

    macer_p = []
    for ch in corp["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]:
        raw = ch.get("lines") or ch.get("authentic_hexameter_lines") or str(ch.get("text", "")).splitlines() if isinstance(ch, dict) else (ch if isinstance(ch, list) else str(ch).splitlines())
        if raw and isinstance(raw[0], str) and (" " not in raw[0].strip()):
            lns = [raw[i:i + 7] for i in range(0, len(raw), 7) if len(raw[i:i + 7]) >= 4]
        else:
            lns = [re.findall(r"[A-Za-z]+", str(ln)) for ln in raw]
            lns = [ln for ln in lns if len(ln) >= 4]
        if len(lns) >= 4:
            macer_p.append(lns[:10])

    ap_raw = corp["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]
    ap_lns = [re.findall(r"[A-Za-z]+", str(ln)) for ln in ap_raw if len(re.findall(r"[A-Za-z]+", str(ln))) >= 4]
    ap_p = [ap_lns[i:i + 6] for i in range(0, len(ap_lns) - 5, 6)]

    # MS 408 folio-centered (-edy + -ey) vs (-or + -ol)
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    paras = []
    cur, cur_fol, cur_ok = [], None, False
    folio_sufs = {}
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        c_f = folio_sufs.setdefault(ln.folio, Counter())
        for t in ln.tokens:
            if (s := _get_suf(t.word)):
                c_f[s] += 1
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    by_fol = {}
    for fol, pl in paras:
        ws = [w for ln_ in pl[1:] for w in ln_]
        if len(ws) < 10:
            continue
        c = Counter(_get_suf(w) for w in ws)
        pred_r = (c["edy"] + c["ey"]) / len(ws)
        noun_r = (c["or"] + c["ol"]) / len(ws)
        by_fol.setdefault(fol, []).append((pred_r, noun_r))

    cp, cn = [], []
    all_p, all_n = [], []
    for fol, vals in by_fol.items():
        for p_, n_ in vals:
            all_p.append(p_); all_n.append(n_)
        if len(vals) < 2:
            continue
        mp = float(np.mean([x[0] for x in vals]))
        mn = float(np.mean([x[1] for x in vals]))
        for p_, n_ in vals:
            cp.append(p_ - mp); cn.append(n_ - mn)
    r_ms, p_ms = spearmanr(cp, cn)

    # Part B: Physical visual descriptors (Balneo & Herbal-B) vs pre-registered Predicate Index
    vis = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    fnames = vis["feature_names_16d"]
    fidx = {nm: i for i, nm in enumerate(fnames)}

    def _vis_check(sec_filter, target_feats):
        rows = []
        for fol, vinfo in vis["folios"].items():
            fm = fmeta.get(fol, {})
            if not sec_filter(fol, fm, vinfo):
                continue
            sc = folio_sufs.get(fol)
            if not sc:
                continue
            pred = sc["edy"] + sc["ey"]
            noun = sc["or"] + sc["ol"]
            if pred + noun < 10:
                continue
            pred_idx = pred / (pred + noun)
            edy_share = sc["edy"] / max(pred, 1)
            rows.append((fol, pred_idx, edy_share, vinfo["features_16d"]))
        out = {"n_folios": len(rows), "tests": {}}
        if len(rows) < 6:
            return out
        p_vec = [r[1] for r in rows]
        e_vec = [r[2] for r in rows]
        for fnm in target_feats:
            fv = [r[3][fnm] for r in rows]
            rp, pp = spearmanr(p_vec, fv)
            re_, pe = spearmanr(e_vec, fv)
            out["tests"][fnm] = {
                "predicate_idx_r": round(float(rp), 4),
                "predicate_idx_p": round(float(pp), 5),
                "edy_over_edyey_r": round(float(re_), 4),
                "edy_over_edyey_p": round(float(pe), 5),
            }
        return out

    bal_vis = _vis_check(lambda fol, fm, vi: vi.get("section") == "B", ["blue_pigment_pct", "total_illustration_pct"])
    hb_vis = _vis_check(
        lambda fol, fm, vi: fm.get("I") == "H" and fm.get("L") == "B",
        ["green_foliage_pct", "root_to_canopy_ratio", "total_illustration_pct"],
    )

    res = {
        "experiment": "Exp562",
        "title": "External Probe: MS 408 (-edy/-ey vs -or/-ol) vs Latin Verb/Noun Trade-Off & Physical Illustration Descriptors",
        "prior_check": ["Exp302", "Exp538", "Exp557", "Exp559"],
        "partA_verb_vs_noun_tradeoff": {
            "MS408_CurrierB_edyey_vs_orol": {
                "n_paragraphs": len(cp),
                "mean_edy_ey_pct": round(100.0 * float(np.mean(all_p)), 2),
                "mean_or_ol_pct": round(100.0 * float(np.mean(all_n)), 2),
                "folio_centered_r": round(float(r_ms), 4),
                "p_value": float(f"{p_ms:.3e}") if p_ms < 1e-4 else round(float(p_ms), 5),
            },
            "Latin_Macer_Floridus_11c": _latin_verb_noun_tradeoff(macer_p, group_size=6),
            "Latin_Apicius_Recipes": _latin_verb_noun_tradeoff(ap_p, group_size=6),
        },
        "partB_physical_illustration_bridge": {
            "Balneo_folios": bal_vis,
            "Herbal_B_folios": hb_vis,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp562()
