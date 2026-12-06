#!/usr/bin/env python3
"""
Exp592 (External Corpus Decipherment Confrontation / 勝負手):
Direct Head-to-Head Confrontation of MS 408's Closed-Class Function-Word Split
(`daiin` vs `[or/ar/ol/al/s + aiin]`) Against Authentic Medieval Latin & Old Italian Corpora.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3 (confronting Exp584+Exp587's exact structural signature against real historical
    medieval corpora: Apicius recipes, Macer Floridus herbal verse, Celsus medicine, Old Italian,
    plus shuffled negative controls).
  - Exp584+Exp587 proved MS 408's `daiin` vs `[P + aiin]` exhibits a sharp ASYMMETRY:
      (1) STRONG Left-context divergence (JSD_left = 0.103b, LINE_START OR=0.17, bare stem OR=3.08),
      (2) NEAR-IDENTICAL Right-context continuation (JSD_right << JSD_left, cos_right = 0.945),
      (3) Matched within-line position (~0.42 vs 0.45).
  - Test: In authentic medieval Latin (Apicius, Macer, Celsus) & Old Italian, compare:
      * Top conjunction (`et` / `e`) vs top prepositions (`in`, `cum`, `de`, `ad` / `in`, `con`, `di`, `a`)
      * AND top 2-word function pairs vs standalone conjunction
    on exact matched metrics: `JSD_left`, `JSD_right`, `Left/Right Asymmetry Ratio (JSD_L / JSD_R)`,
    `Right Cosine Similarity`, `Line-Start OR`, and `Shuffled Negative Control` (within-line shuffle).
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp592_external_medieval_corpora_closed_class_trigger_showdown.json"
PARTICLES = {"or", "ar", "ol", "al", "s"}


def _jsd_bits(c1: Counter, c2: Counter) -> float:
    keys = set(c1) | set(c2)
    t1, t2 = sum(c1.values()), sum(c2.values())
    if t1 == 0 or t2 == 0:
        return 0.0
    jsd = 0.0
    for k in keys:
        p = c1[k] / t1
        q = c2[k] / t2
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return jsd


def _cos_sim(c1: Counter, c2: Counter) -> float:
    keys = set(c1) | set(c2)
    num = sum(c1[k] * c2[k] for k in keys)
    d1 = math.sqrt(sum(v * v for v in c1.values()))
    d2 = math.sqrt(sum(v * v for v in c2.values()))
    return num / (d1 * d2) if d1 > 0 and d2 > 0 else 0.0


def _ending2(w: str) -> str:
    return w[-2:] if len(w) >= 2 else w


def _eval_pair_on_lines(lines: list[list[str]], is_a, is_b, label: str, n_perm: int = 500, seed: int = 42) -> dict:
    """Evaluate Class A vs Class B left/right 2-char-ending context JSD, cosine, line-start OR, and position."""
    la, lb = Counter(), Counter()
    ra, rb = Counter(), Counter()
    pos_a, pos_b = [], []
    ls_a, ls_b = [0, 0], [0, 0]  # [line_start, non_start]

    for ws in lines:
        L = len(ws)
        if L < 3:
            continue
        for i in range(L):
            a_span = is_a(ws, i)  # returns span length (1 or 2) or 0
            b_span = is_b(ws, i)
            if a_span:
                lcat = "LINE_START" if i == 0 else _ending2(ws[i - 1])
                rcat = "LINE_END" if i + a_span >= L else _ending2(ws[i + a_span])
                la[lcat] += 1
                ra[rcat] += 1
                ls_a[0 if i == 0 else 1] += 1
                pos_a.append(i / max(L - 1, 1))
            elif b_span:
                lcat = "LINE_START" if i == 0 else _ending2(ws[i - 1])
                rcat = "LINE_END" if i + b_span >= L else _ending2(ws[i + b_span])
                lb[lcat] += 1
                rb[rcat] += 1
                ls_b[0 if i == 0 else 1] += 1
                pos_b.append(i / max(L - 1, 1))

    jsd_l = _jsd_bits(la, lb)
    jsd_r = _jsd_bits(ra, rb)
    cos_l = _cos_sim(la, lb)
    cos_r = _cos_sim(ra, rb)
    or_ls, p_ls = fisher_exact([ls_b, ls_a])

    # Permutation test for JSD_L - JSD_R asymmetry (shuffling class labels A/B)
    # Build per-occurrence (lcat, rcat) tuples
    occ = []
    for ws in lines:
        L = len(ws)
        if L < 3:
            continue
        for i in range(L):
            a_span = is_a(ws, i)
            b_span = is_b(ws, i)
            if a_span:
                occ.append((0, "LINE_START" if i == 0 else _ending2(ws[i - 1]),
                            "LINE_END" if i + a_span >= L else _ending2(ws[i + a_span])))
            elif b_span:
                occ.append((1, "LINE_START" if i == 0 else _ending2(ws[i - 1]),
                            "LINE_END" if i + b_span >= L else _ending2(ws[i + b_span])))

    rng = random.Random(seed)
    na = sum(1 for o in occ if o[0] == 0)
    obs_asym = jsd_l - jsd_r
    # Also compute shuffled-line negative control (preserving line lengths & word multisets)
    shuf_lines = [rng.sample(ws, len(ws)) for ws in lines]
    sla, slb, sra, srb = Counter(), Counter(), Counter(), Counter()
    for ws in shuf_lines:
        L = len(ws)
        if L < 3:
            continue
        for i in range(L):
            a_span = is_a(ws, i)
            b_span = is_b(ws, i)
            if a_span:
                sla["LINE_START" if i == 0 else _ending2(ws[i - 1])] += 1
                sra["LINE_END" if i + a_span >= L else _ending2(ws[i + a_span])] += 1
            elif b_span:
                slb["LINE_START" if i == 0 else _ending2(ws[i - 1])] += 1
                srb["LINE_END" if i + b_span >= L else _ending2(ws[i + b_span])] += 1

    # Bootstrap 95% CI on (jsd_l - jsd_r)
    boot_asym = []
    idx_a = [k for k, o in enumerate(occ) if o[0] == 0]
    idx_b = [k for k, o in enumerate(occ) if o[0] == 1]
    if idx_a and idx_b:
        for _ in range(n_perm):
            ba_l, bb_l, ba_r, bb_r = Counter(), Counter(), Counter(), Counter()
            for k in rng.choices(idx_a, k=len(idx_a)):
                ba_l[occ[k][1]] += 1
                ba_r[occ[k][2]] += 1
            for k in rng.choices(idx_b, k=len(idx_b)):
                bb_l[occ[k][1]] += 1
                bb_r[occ[k][2]] += 1
            boot_asym.append(_jsd_bits(ba_l, bb_l) - _jsd_bits(ba_r, bb_r))
    p_asym_gt0 = float(np.mean([x <= 0.0 for x in boot_asym])) if boot_asym else 1.0

    return {
        "label": label,
        "n_a": len(pos_a),
        "n_b": len(pos_b),
        "jsd_left_bits": round(jsd_l, 4),
        "jsd_right_bits": round(jsd_r, 4),
        "asym_left_minus_right_bits": round(obs_asym, 4),
        "ratio_left_over_right": round(jsd_l / max(jsd_r, 1e-4), 3),
        "boot_p_left_gt_right": round(p_asym_gt0, 4),
        "cos_left": round(cos_l, 4),
        "cos_right": round(cos_r, 4),
        "line_start_a_pct": round(100.0 * ls_a[0] / max(sum(ls_a), 1), 2),
        "line_start_b_pct": round(100.0 * ls_b[0] / max(sum(ls_b), 1), 2),
        "line_start_or_b_over_a": round(float(or_ls), 3),
        "line_start_p": float(f"{p_ls:.3e}"),
        "mean_pos_a": round(float(np.mean(pos_a)), 3) if pos_a else 0.0,
        "mean_pos_b": round(float(np.mean(pos_b)), 3) if pos_b else 0.0,
        "shuf_negctrl_jsd_left": round(_jsd_bits(sla, slb), 4),
        "shuf_negctrl_jsd_right": round(_jsd_bits(sra, srb), 4),
    }


def _chunk_words(words: list[str], line_len: int = 9) -> list[list[str]]:
    return [words[i:i + line_len] for i in range(0, len(words) - line_len + 1, line_len)]


def run_exp592() -> dict:
    # 1. MS 408 Currier-B/Other prose
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [
        [t.word for t in ln.tokens]
        for ln in lines_obj
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3
        and not (ln.section == "H" and str(ln.language) == "A")
    ]
    ms_a = [
        [t.word for t in ln.tokens]
        for ln in lines_obj
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3
        and str(ln.language) == "A"
    ]

    # 2. External authentic medieval corpora
    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())
    apicius_w = [w.lower() for w in lat_data["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    macer_w = [w.lower() for w in lat_data["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    celsus_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text().split() if w.isalpha()]
    ital_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text().split() if w.isalpha()]

    # Match MS 408 Currier-B mean line length (~9 words)
    ap_l = _chunk_words(apicius_w, 9)
    mc_l = _chunk_words(macer_w, 7)     # hexameter ~7 words/line
    ce_l = _chunk_words(celsus_w, 9)
    it_l = _chunk_words(ital_w, 9)

    results = []
    # MS 408 Currier-B: daiin vs [P + aiin]
    results.append(_eval_pair_on_lines(
        ms_b,
        lambda ws, i: 1 if ws[i] == "daiin" else 0,
        lambda ws, i: 2 if (i + 1 < len(ws) and ws[i] in PARTICLES and ws[i + 1] == "aiin") else 0,
        "MS408_CurrierB: daiin vs [P + aiin]",
    ))
    # MS 408 Currier-A: daiin vs [P + aiin]
    results.append(_eval_pair_on_lines(
        ms_a,
        lambda ws, i: 1 if ws[i] == "daiin" else 0,
        lambda ws, i: 2 if (i + 1 < len(ws) and ws[i] in PARTICLES and ws[i + 1] == "aiin") else 0,
        "MS408_CurrierA: daiin vs [P + aiin]",
    ))
    # Latin Apicius: conjunction `et` vs prepositions `in/cum/de/ad`
    results.append(_eval_pair_on_lines(
        ap_l,
        lambda ws, i: 1 if ws[i] == "et" else 0,
        lambda ws, i: 1 if ws[i] in ("in", "cum", "de", "ad") else 0,
        "Latin_Apicius: et vs {in,cum,de,ad}",
    ))
    # Latin Apicius: `et` vs `cum` (single preposition)
    results.append(_eval_pair_on_lines(
        ap_l,
        lambda ws, i: 1 if ws[i] == "et" else 0,
        lambda ws, i: 1 if ws[i] == "cum" else 0,
        "Latin_Apicius: et vs cum",
    ))
    # Latin Macer Floridus: `et` vs `{in,cum,de,ad}`
    results.append(_eval_pair_on_lines(
        mc_l,
        lambda ws, i: 1 if ws[i] == "et" else 0,
        lambda ws, i: 1 if ws[i] in ("in", "cum", "de", "ad") else 0,
        "Latin_Macer: et vs {in,cum,de,ad}",
    ))
    # Latin Celsus: `et` vs `{in,cum,de,ad}`
    results.append(_eval_pair_on_lines(
        ce_l,
        lambda ws, i: 1 if ws[i] == "et" else 0,
        lambda ws, i: 1 if ws[i] in ("in", "cum", "de", "ad") else 0,
        "Latin_Celsus: et vs {in,cum,de,ad}",
    ))
    # Old Italian: `e` vs `{in,con,di,a}`
    results.append(_eval_pair_on_lines(
        it_l,
        lambda ws, i: 1 if ws[i] == "e" else 0,
        lambda ws, i: 1 if ws[i] in ("in", "con", "di", "a") else 0,
        "OldItalian: e vs {in,con,di,a}",
    ))
    # Positive control: Phonologically conditioned allomorphs in Latin (`ab` vs `a`, `ex` vs `e` -> RIGHT-conditioned!)
    # and English/Italian elision (`in` vs `nel/nella` -> RIGHT-conditioned!)
    results.append(_eval_pair_on_lines(
        ce_l,
        lambda ws, i: 1 if ws[i] in ("a", "e") else 0,
        lambda ws, i: 1 if ws[i] in ("ab", "ex") else 0,
        "Latin_Celsus_PosCtrl_RightAllomorph: {a,e} vs {ab,ex}",
    ))
    # Positive control: Latin enclitic/post-nominal `autem/enim/vero` (second-position, LEFT-conditioned!) vs `et`
    results.append(_eval_pair_on_lines(
        ce_l,
        lambda ws, i: 1 if ws[i] == "et" else 0,
        lambda ws, i: 1 if ws[i] in ("autem", "enim", "vero") else 0,
        "Latin_Celsus_PosCtrl_2ndPos: et vs {autem,enim,vero}",
    ))

    out = {
        "experiment": "Exp592 (External Decipherment Confrontation): MS 408 Closed-Class Left>>Right Asymmetry vs Authentic Medieval Latin & Old Italian",
        "comparisons": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp592()
