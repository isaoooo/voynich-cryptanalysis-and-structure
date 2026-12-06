#!/usr/bin/env python3
"""
Exp595 (External Decipherment Confrontation / 勝負手):
Fine-Grained Micro-Syntactic Showdown — MS 408 `daiin` vs `[P+aiin]` Against
Authentic Latin Wackernagel 2nd-Position Postpositive Discourse Particles
(`autem / enim / vero / igitur / quidem / quoque`) Across Celsus, Apicius, Macer Floridus,
and Old Italian.

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp592's breakthrough: out of all external medieval natural-language
    function-word contrasts, ONLY Latin 2nd-position postpositives (`Celsus` `et` vs
    `{autem, enim, vero}`) matched MS 408's `Left >> Right` asymmetry (L/R = 1.687x vs 2.274x),
    whereas ALL 4 Latin/Italian preposition contrasts went strictly opposite (Right >> Left).
  - Tests whether MS 408's `daiin` vs `[P+aiin]` truly matches Latin Wackernagel 2nd-position
    micro-syntax on 5 fine-grained structural axes:
      1. Exact slot profile (#1 / #2 / #3 / #4+ in line/clause): do `[P+aiin]` and Latin 2nd-pos
         both avoid slot #1 while peaking at slot #2/#3?
      2. Left vs Right JSD asymmetry (`JSD_L - JSD_R` and `L/R` ratio)
      3. Right-context preservation (`cos_right`) vs Left-context divergence (`cos_left`)
      4. Left-vs-Right context entropy drop (`H_left - H_right`)
      5. Inter-occurrence spacing regularity (CV = std/mean of token gaps) & Lag-1 avoidance
    Computes standardized Euclidean distance from MS 408 Currier-B to every external class
    (+ within-line shuffled negative control).
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp595_external_latin_wackernagel_2ndpos_microsyntax_showdown.json"
PARTICLES = {"or", "ar", "ol", "al", "s"}
LAT_WACKERNAGEL = {"autem", "enim", "vero", "igitur", "quidem", "quoque", "tamen"}
LAT_PREPS = {"in", "cum", "de", "ad"}
IT_POST = {"poi", "anche", "dunque", "pero", "però", "quindi"}
IT_PREPS = {"in", "con", "di", "a"}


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


def _entropy_bits(c: Counter) -> float:
    tot = sum(c.values())
    if tot == 0:
        return 0.0
    return -sum((v / tot) * math.log2(v / tot) for v in c.values() if v > 0)


def _ending2(w: str) -> str:
    return w[-2:] if len(w) >= 2 else w


def _chunk_words(words: list[str], line_len: int = 9) -> list[list[str]]:
    return [words[i:i + line_len] for i in range(0, len(words) - line_len + 1, line_len)]


def _analyze_microsyntax(lines: list[list[str]], is_a, is_b, label: str) -> dict:
    la, lb, ra, rb = Counter(), Counter(), Counter(), Counter()
    slots_a, slots_b = Counter(), Counter()
    idx_a, idx_b = [], []
    tok_cursor = 0

    for ws in lines:
        L = len(ws)
        if L < 3:
            tok_cursor += L
            continue
        for i in range(L):
            sa = is_a(ws, i)
            sb = is_b(ws, i)
            slot_key = f"slot_{min(i + 1, 4)}" if i < 3 else "slot_4plus"
            if sa:
                la["LINE_START" if i == 0 else _ending2(ws[i - 1])] += 1
                ra["LINE_END" if i + sa >= L else _ending2(ws[i + sa])] += 1
                slots_a[slot_key] += 1
                idx_a.append(tok_cursor + i)
            elif sb:
                lb["LINE_START" if i == 0 else _ending2(ws[i - 1])] += 1
                rb["LINE_END" if i + sb >= L else _ending2(ws[i + sb])] += 1
                slots_b[slot_key] += 1
                idx_b.append(tok_cursor + i)
        tok_cursor += L

    na, nb = sum(slots_a.values()), sum(slots_b.values())
    if na < 15 or nb < 15:
        return {"label": label, "n_a": na, "n_b": nb, "skipped": True}

    jsd_l = _jsd_bits(la, lb)
    jsd_r = _jsd_bits(ra, rb)
    cos_l = _cos_sim(la, lb)
    cos_r = _cos_sim(ra, rb)
    h_lb, h_rb = _entropy_bits(lb), _entropy_bits(rb)
    h_la, h_ra = _entropy_bits(la), _entropy_bits(ra)

    slot1_a = slots_a["slot_1"] / na
    slot1_b = slots_b["slot_1"] / nb
    slot2_a = slots_a["slot_2"] / na
    slot2_b = slots_b["slot_2"] / nb
    slot3_b = slots_b["slot_3"] / nb

    gaps_b = [idx_b[k + 1] - idx_b[k] for k in range(len(idx_b) - 1)]
    gap_cv_b = float(np.std(gaps_b) / np.mean(gaps_b)) if len(gaps_b) >= 5 and np.mean(gaps_b) > 0 else 0.0
    lag1_b_pct = 100.0 * sum(1 for g in gaps_b if g <= 2) / max(len(gaps_b), 1)

    return {
        "label": label,
        "n_a": na,
        "n_b": nb,
        "jsd_left_bits": round(jsd_l, 4),
        "jsd_right_bits": round(jsd_r, 4),
        "asym_l_minus_r": round(jsd_l - jsd_r, 4),
        "ratio_lr": round(jsd_l / max(jsd_r, 1e-4), 3),
        "cos_left": round(cos_l, 4),
        "cos_right": round(cos_r, 4),
        "cos_r_minus_l": round(cos_r - cos_l, 4),
        "slot1_a_pct": round(100.0 * slot1_a, 2),
        "slot1_b_pct": round(100.0 * slot1_b, 2),
        "slot1_diff_b_minus_a_pp": round(100.0 * (slot1_b - slot1_a), 2),
        "slot2_a_pct": round(100.0 * slot2_a, 2),
        "slot2_b_pct": round(100.0 * slot2_b, 2),
        "slot3_b_pct": round(100.0 * slot3_b, 2),
        "h_left_b": round(h_lb, 3),
        "h_right_b": round(h_rb, 3),
        "h_drop_left_minus_right_b": round(h_lb - h_rb, 3),
        "h_drop_left_minus_right_a": round(h_la - h_ra, 3),
        "gap_cv_b": round(gap_cv_b, 3),
        "lag2_cluster_b_pct": round(lag1_b_pct, 2),
    }


def run_exp595() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [
        [t.word for t in ln.tokens]
        for ln in lines_obj
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3
        and not (ln.section == "H" and str(ln.language) == "A")
    ]
    rng = random.Random(42)
    ms_b_shuf = [rng.sample(ws, len(ws)) for ws in ms_b]

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())
    apicius_w = [w.lower() for w in lat_data["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    macer_w = [w.lower() for w in lat_data["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    celsus_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text().split() if w.isalpha()]
    ital_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text().split() if w.isalpha()]

    # Clause-like segmentation for Latin/Italian: chunk at 9 words (MS408 line length) AND sentence-like 12 words
    ce_l = _chunk_words(celsus_w, 9)
    ap_l = _chunk_words(apicius_w, 9)
    mc_l = _chunk_words(macer_w, 7)
    it_l = _chunk_words(ital_w, 9)

    # Also test genuine clause-initial segmentation in Celsus using punctuation-free heuristic?
    # Wait: celsus_latin_words.txt is stripped of punctuation, so 9-word line chunking matches MS 408's
    # exact physical line length without any artificial punctuation advantage.

    rows = [
        _analyze_microsyntax(
            ms_b,
            lambda ws, i: 1 if ws[i] == "daiin" else 0,
            lambda ws, i: 2 if (i + 1 < len(ws) and ws[i] in PARTICLES and ws[i + 1] == "aiin") else 0,
            "MS408_CurrierB: daiin vs [P+aiin]",
        ),
        _analyze_microsyntax(
            ms_b,
            lambda ws, i: 1 if ws[i] == "daiin" else 0,
            lambda ws, i: 1 if (ws[i] == "aiin" and i > 0 and ws[i - 1] in PARTICLES) else 0,
            "MS408_CurrierB: daiin vs post-P `aiin` (exact slot of aiin)",
        ),
        _analyze_microsyntax(
            ms_b_shuf,
            lambda ws, i: 1 if ws[i] == "daiin" else 0,
            lambda ws, i: 2 if (i + 1 < len(ws) and ws[i] in PARTICLES and ws[i + 1] == "aiin") else 0,
            "MS408_NegCtrl_Shuffled: daiin vs [P+aiin]",
        ),
        _analyze_microsyntax(
            ce_l,
            lambda ws, i: 1 if ws[i] == "et" else 0,
            lambda ws, i: 1 if ws[i] in LAT_WACKERNAGEL else 0,
            "Latin_Celsus_Wackernagel: et vs {autem,enim,vero,igitur,quidem,quoque,tamen}",
        ),
        _analyze_microsyntax(
            ce_l,
            lambda ws, i: 1 if ws[i] == "et" else 0,
            lambda ws, i: 1 if ws[i] == "autem" else 0,
            "Latin_Celsus_Wackernagel: et vs autem",
        ),
        _analyze_microsyntax(
            mc_l,
            lambda ws, i: 1 if ws[i] == "et" else 0,
            lambda ws, i: 1 if ws[i] in LAT_WACKERNAGEL else 0,
            "Latin_Macer_Wackernagel: et vs {autem,enim,vero,igitur,quidem,quoque,tamen}",
        ),
        _analyze_microsyntax(
            ap_l,
            lambda ws, i: 1 if ws[i] == "et" else 0,
            lambda ws, i: 1 if ws[i] in LAT_WACKERNAGEL else 0,
            "Latin_Apicius_Wackernagel: et vs {autem,enim,vero,igitur,quidem,quoque,tamen}",
        ),
        _analyze_microsyntax(
            ce_l,
            lambda ws, i: 1 if ws[i] == "et" else 0,
            lambda ws, i: 1 if ws[i] in LAT_PREPS else 0,
            "Latin_Celsus_Preps: et vs {in,cum,de,ad}",
        ),
        _analyze_microsyntax(
            ap_l,
            lambda ws, i: 1 if ws[i] == "et" else 0,
            lambda ws, i: 1 if ws[i] in LAT_PREPS else 0,
            "Latin_Apicius_Preps: et vs {in,cum,de,ad}",
        ),
        _analyze_microsyntax(
            ce_l,
            lambda ws, i: 1 if ws[i] in ("a", "e") else 0,
            lambda ws, i: 1 if ws[i] in ("ab", "ex") else 0,
            "Latin_Celsus_RightAllomorph: {a,e} vs {ab,ex}",
        ),
        _analyze_microsyntax(
            it_l,
            lambda ws, i: 1 if ws[i] == "e" else 0,
            lambda ws, i: 1 if ws[i] in IT_POST else 0,
            "OldItalian_Discourse: e vs {poi,anche,dunque,pero,quindi}",
        ),
        _analyze_microsyntax(
            it_l,
            lambda ws, i: 1 if ws[i] == "e" else 0,
            lambda ws, i: 1 if ws[i] in IT_PREPS else 0,
            "OldItalian_Preps: e vs {in,con,di,a}",
        ),
    ]

    valid = [r for r in rows if not r.get("skipped")]
    # Compute standardized 5-axis micro-syntax distance to MS408_CurrierB: daiin vs [P+aiin]
    feat_keys = ["asym_l_minus_r", "cos_r_minus_l", "slot1_diff_b_minus_a_pp", "h_drop_left_minus_right_b", "gap_cv_b"]
    mat = np.array([[r[k] for k in feat_keys] for r in valid], dtype=float)
    mu = mat.mean(axis=0)
    sd = np.where(mat.std(axis=0) > 1e-9, mat.std(axis=0), 1.0)
    zmat = (mat - mu) / sd
    ref_z = zmat[0]
    for i, r in enumerate(valid):
        r["z_dist_to_ms408"] = round(float(np.linalg.norm(zmat[i] - ref_z)), 3)

    ranking = sorted(
        [{"label": r["label"], "z_dist_to_ms408": r["z_dist_to_ms408"],
          "asym_l_minus_r": r["asym_l_minus_r"], "cos_r_minus_l": r["cos_r_minus_l"],
          "slot1_diff_pp": r["slot1_diff_b_minus_a_pp"], "h_drop_b": r["h_drop_left_minus_right_b"],
          "gap_cv_b": r["gap_cv_b"]}
         for r in valid[2:]],
        key=lambda x: x["z_dist_to_ms408"],
    )

    out = {
        "experiment": "Exp595 (External Decipherment Confrontation): MS 408 vs Latin Wackernagel 2nd-Position Micro-Syntax Showdown",
        "feature_axes": feat_keys,
        "comparisons": rows,
        "closest_external_class_ranking": ranking,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp595()
