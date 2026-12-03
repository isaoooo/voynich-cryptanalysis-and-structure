#!/usr/bin/env python3
"""
Exp352: Positive-Control Calibration of Exp350's "Zero Ingredient Echo" Finding Against
Authentic Medieval Latin Recipes (*Apicius*, *Macer Floridus*, *Celsus*) & *Old Italian*!

Exp350 discovered that in Q20's 280 star-paragraphs, content roots appearing in `Start` (first 20%)
do NOT recur in the body (`Middle`/`End`) of the same paragraph any more often than in a DIFFERENT
paragraph on the same folio (17.58% vs 16.71%, lift = 1.052x, p = 0.470).

Is 1.05x simply what happens in short medieval recipes of the same length (~35 words), OR do real
Latin recipes / herbals show a massive within-paragraph ingredient echo that MS 408 lacks?
  1. Part A — Exact Length- & Folio-Structure-Matched Positive Controls (280 paragraphs across 23
     pseudo-folios matching the EXACT token length of every Q20 paragraph!):
     - MS 408 Q20 (Stage-2 Peeled Roots AND Raw Surface Words)
     - Authentic *Apicius* (`De Re Coquinaria` Libri I-III, recipes!)
     - Authentic *Macer Floridus* (`De Viribus Herbarum` 11c, herbal chapters!)
     - Authentic *Celsus* (`De Medicina`, medical prose!)
     - Authentic *Old Italian* (vernacular prose!)
     - MS 408 Q20 Within-Folio Shuffled Negative Control (exact ~1.00x floor)
  2. Part B — Any-Position Within-Paragraph Burstiness (Split-Half First-50% -> Second-50% Content
     Root/Stem Echo) across MS 408 Q20 vs. all 4 authentic historical corpora!
     Tests whether MS 408 Q20 has ANY paragraph-level lexical burstiness beyond folio-level topic!
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp352_q20_ingredient_echo_vs_authentic_latin_recipe_positive_controls.json"


def _latin_stem(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    return w[:4] if len(w) >= 4 else w


def _measure_echo(folio_paras: dict[str, list[list[str]]], split_frac: float = 0.20) -> dict:
    """Measure Start(split_frac)->Body(1-split_frac) content-item echo (same-para vs other-same-folio)."""
    all_paras = [p for plist in folio_paras.values() for p in plist]
    n_p = len(all_paras)
    df = Counter()
    for p in all_paras:
        for tok in set(p):
            df[tok] += 1
    content = {t for t, c in df.items() if c <= 0.50 * n_p and len(t) >= 2}

    same_rates, other_rates = [], []
    for f, plist in folio_paras.items():
        if len(plist) < 2:
            continue
        splits = []
        for p in plist:
            k = max(2, int(round(split_frac * len(p))))
            st = set(p[:k]) & content
            bd = set(p[k:]) & content
            splits.append((st, bd))
        for i in range(len(plist)):
            st, bd = splits[i]
            if not st:
                continue
            same = len(st & bd) / len(st)
            other = float(np.mean([
                len(st & splits[j][1]) / len(st)
                for j in range(len(plist)) if j != i
            ]))
            same_rates.append(same)
            other_rates.append(other)

    sm = float(np.mean(same_rates))
    om = float(np.mean(other_rates))
    _, p_w = wilcoxon(same_rates, other_rates, alternative="greater")
    return {
        "n_paragraphs": len(same_rates),
        "n_content_types": len(content),
        "same_para_echo_pct": round(100.0 * sm, 2),
        "other_same_folio_echo_pct": round(100.0 * om, 2),
        "diff_pp": round(100.0 * (sm - om), 2),
        "lift_ratio": round(sm / max(om, 1e-12), 3),
        "wilcoxon_p_greater": float(p_w),
    }


def _slice_stream_like_q20(stream: list[str], folio_lengths: list[tuple[str, list[int]]]) -> dict[str, list[list[str]]]:
    """Slice a real historical token stream into the EXACT (folio, para_len) geometry of Q20."""
    n = len(stream)
    out: dict[str, list[list[str]]] = {}
    pos = 0
    for f, lens in folio_lengths:
        plist = []
        for L in lens:
            if pos + L > n:
                pos = 0
            plist.append(stream[pos:pos + L])
            pos += L
        out[f] = plist
    return out


def run_exp352() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Extract Q20 star paragraphs (>= 15 tokens)
    raw_by_folio: dict[str, list[list[str]]] = defaultdict(list)
    cur_f = None
    cur_w: list[str] = []

    def _flush():
        nonlocal cur_w
        if cur_f and len(cur_w) >= 15:
            raw_by_folio[cur_f].append(list(cur_w))
        cur_w = []

    for ln in lines_obj:
        if ln.section != "S" or str(ln.quire) != "T":
            continue
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if ln.folio != cur_f:
            _flush()
            cur_f = ln.folio
        elif ln.is_para_start_line:
            _flush()
        cur_w.extend(ws)
    _flush()

    folio_lengths = [(f, [len(p) for p in raw_by_folio[f]]) for f in sorted(raw_by_folio)]

    # Build Q20 peeled roots & within-folio shuffled control
    peeled_by_folio: dict[str, list[list[str]]] = {}
    shuf_peeled_by_folio: dict[str, list[list[str]]] = {}
    rng = random.Random(352)
    for f, plist in raw_by_folio.items():
        peeled_plist = []
        flat = []
        for p in plist:
            rs = []
            for w in p:
                c = _peel_voynich_core(w)
                sk = _skeletonize_core(c, sub_map)
                rs.append(sk if sk else c)
            peeled_plist.append(rs)
            flat.extend(rs)
        peeled_by_folio[f] = peeled_plist
        rng.shuffle(flat)
        sp = []
        pos = 0
        for p in peeled_plist:
            sp.append(flat[pos:pos + len(p)])
            pos += len(p)
        shuf_peeled_by_folio[f] = sp

    # Load authentic historical corpora
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_words = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    macer_words = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    celsus_words = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    italian_words = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]

    corpora_streams = {
        "MS408_Q20_PeeledRoots": peeled_by_folio,
        "MS408_Q20_SurfaceWords": raw_by_folio,
        "MS408_Q20_WithinFolio_ShuffledNull": shuf_peeled_by_folio,
        "Apicius_Recipes_Latin_4charStem": _slice_stream_like_q20([_latin_stem(w) for w in apicius_words], folio_lengths),
        "Apicius_Recipes_Latin_RawWords": _slice_stream_like_q20(apicius_words, folio_lengths),
        "Macer_Herbal_Latin_4charStem": _slice_stream_like_q20([_latin_stem(w) for w in macer_words], folio_lengths),
        "Celsus_Medical_Latin_4charStem": _slice_stream_like_q20([_latin_stem(w) for w in celsus_words], folio_lengths),
        "OldItalian_Prose_4charStem": _slice_stream_like_q20([_latin_stem(w) for w in italian_words], folio_lengths),
    }

    partA_20_80 = {}
    partB_50_50 = {}
    for name, fdict in corpora_streams.items():
        partA_20_80[name] = _measure_echo(fdict, split_frac=0.20)
        partB_50_50[name] = _measure_echo(fdict, split_frac=0.50)

    # Direct Mann-Whitney comparison of MS408 Q20 PeeledRoots lift vs Apicius & Macer (by computing per-paragraph excess)
    def _excess_vec(fdict: dict[str, list[list[str]]], frac: float) -> list[float]:
        all_p = [p for plist in fdict.values() for p in plist]
        df = Counter(t for p in all_p for t in set(p))
        content = {t for t, c in df.items() if c <= 0.50 * len(all_p) and len(t) >= 2}
        ex = []
        for plist in fdict.values():
            if len(plist) < 2:
                continue
            sp = [(set(p[:max(2, int(round(frac * len(p))))]) & content,
                   set(p[max(2, int(round(frac * len(p)))):]) & content) for p in plist]
            for i, (st, bd) in enumerate(sp):
                if not st:
                    continue
                same = len(st & bd) / len(st)
                other = float(np.mean([len(st & sp[j][1]) / len(st) for j in range(len(sp)) if j != i]))
                ex.append(same - other)
        return ex

    ex_q20_20 = _excess_vec(peeled_by_folio, 0.20)
    ex_api_20 = _excess_vec(corpora_streams["Apicius_Recipes_Latin_4charStem"], 0.20)
    ex_mac_20 = _excess_vec(corpora_streams["Macer_Herbal_Latin_4charStem"], 0.20)
    _, p_api_gt_q20_20 = mannwhitneyu(ex_api_20, ex_q20_20, alternative="greater")
    _, p_mac_gt_q20_20 = mannwhitneyu(ex_mac_20, ex_q20_20, alternative="greater")

    ex_q20_50 = _excess_vec(peeled_by_folio, 0.50)
    ex_api_50 = _excess_vec(corpora_streams["Apicius_Recipes_Latin_4charStem"], 0.50)
    ex_mac_50 = _excess_vec(corpora_streams["Macer_Herbal_Latin_4charStem"], 0.50)
    _, p_api_gt_q20_50 = mannwhitneyu(ex_api_50, ex_q20_50, alternative="greater")
    _, p_mac_gt_q20_50 = mannwhitneyu(ex_mac_50, ex_q20_50, alternative="greater")

    result = {
        "experiment": "Exp352",
        "q20_geometry": {
            "n_folios": len(folio_lengths),
            "n_paragraphs": sum(len(lens) for _, lens in folio_lengths),
            "mean_tokens_per_para": round(float(np.mean([L for _, lens in folio_lengths for L in lens])), 2),
        },
        "partA_start20_to_body80_echo": partA_20_80,
        "partB_first50_to_second50_burstiness": partB_50_50,
        "direct_control_vs_q20_tests": {
            "apicius_gt_q20_start20_mw_p": float(p_api_gt_q20_20),
            "macer_gt_q20_start20_mw_p": float(p_mac_gt_q20_20),
            "apicius_gt_q20_half50_mw_p": float(p_api_gt_q20_50),
            "macer_gt_q20_half50_mw_p": float(p_mac_gt_q20_50),
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp352 saved to {OUT_JSON}")
    print("  --- Part A: Start(20%) -> Body(80%) Echo ---")
    for k, v in partA_20_80.items():
        print(f"    {k:36s}: same={v['same_para_echo_pct']:5.2f}% vs other={v['other_same_folio_echo_pct']:5.2f}% (lift={v['lift_ratio']:.3f}x, p={v['wilcoxon_p_greater']:.2e})")
    print("  --- Part B: First(50%) -> Second(50%) Burstiness ---")
    for k, v in partB_50_50.items():
        print(f"    {k:36s}: same={v['same_para_echo_pct']:5.2f}% vs other={v['other_same_folio_echo_pct']:5.2f}% (lift={v['lift_ratio']:.3f}x, p={v['wilcoxon_p_greater']:.2e})")
    print(f"  Direct MW (Apicius > Q20): 20/80 p={p_api_gt_q20_20:.3e} | 50/50 p={p_api_gt_q20_50:.3e}")
    return result


if __name__ == "__main__":
    run_exp352()
