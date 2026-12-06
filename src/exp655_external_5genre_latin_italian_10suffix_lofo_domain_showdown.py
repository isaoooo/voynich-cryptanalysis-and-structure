#!/usr/bin/env python3
"""
Exp655 (勝負手・W1/W4): External 5-Genre Latin & Old Italian Showdown on Zero-Stem 10-Suffix LOFO Classification
===============================================================================================================
Exp650 proved that MS 408's 10-suffix vector ALONE (zero stems, zero prefixes, zero words!) classifies
unseen folios across 5 manuscript sections at Top-1 = 80.21% (Top-2 = 95.72%, p = 0.001).

Is 80.2% zero-stem suffix-only domain classification normal for natural languages across 5 genres/authors,
or is MS 408 uniquely suffix-partitioned?
We construct EXACT folio-count & per-folio-token-length-matched 187-folio pseudo-manuscripts
(matching MS 408's exact [95, 16, 32, 19, 25] folio counts & exact word counts per folio!) from:
  1. `MS408_Real_5Sections` (H_A / P / H_B / B / S, n=187 folios, 10 suffixes)
  2. `MS408_CurrierB_Only_3Sections` (H_B 32 / B 19 / S 25, n=76 folios — ZERO A/B dialect split!)
  3. `Latin_5Authors_5Genres_Top10Endings` (Macer Herbal Verse [95], Apicius Recipes [16],
      Pliny Natural History [32], Celsus Medicine [19], Vitruvius Architecture [25])
  4. `Latin_5Authors_5Genres_CanonicalCase10` (canonical Latin inflectional endings:
      -us, -a, -um, -is, -i, -ae, -o, -es, -e, OTHER)
  5. `Latin_3Medical_Authors_MatchedToCurB` (Macer [32], Celsus [19], Apicius [25] — matched to CurB!)
  6. `Latin_SingleAuthor_Celsus_5Blocks` (5 contiguous blocks of Celsus — single-author control!)
  7. `OldItalian_5Blocks_Top10Endings` (Old Italian prose split into 5 matched blocks)
  8. `MS408_Shuffled_Null` (random section labels)

Every corpus is evaluated with the EXACT SAME LOFO cosine centroid classifier (Top-1, Top-2, Macro-F1,
5x10 Cramer's V, and Odd->Even 50-cell r).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

SUF10_MS = ["al", "ol", "ar", "or", "edy", "ey", "dy_other", "y_bare", "in_n", "OTHER_cons"]


def classify_ms_suf10(w: str) -> str:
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


def classify_latin_canon10(w: str) -> str:
    for suf in ("us", "um", "is", "ae", "es"):
        if w.endswith(suf) and len(w) > len(suf):
            return suf
    for suf in ("a", "i", "o", "e"):
        if w.endswith(suf) and len(w) > 1:
            return suf
    return "OTHER"


def build_top9_ending_classifier(all_words: list[str]):
    c = Counter(w[-2:] for w in all_words if len(w) >= 3)
    top9 = [k for k, _ in c.most_common(9)]
    top9_set = set(top9)
    cats = top9 + ["OTHER"]
    def _clf(w: str) -> str:
        e2 = w[-2:] if len(w) >= 3 else ""
        return e2 if e2 in top9_set else "OTHER"
    return _clf, cats


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 0.0


def evaluate_lofo_corpus(name: str, folios: list[tuple[str, list[str]]], clf, cats: list[str]) -> dict:
    """folios = list of (section_label, word_list)."""
    secs = sorted({s for s, _ in folios})
    n_f = len(folios)
    vecs = []
    sec_counts = defaultdict(Counter)
    odd_counts = defaultdict(Counter)
    even_counts = defaultdict(Counter)

    for idx, (s, ws) in enumerate(folios):
        c = Counter(clf(w) for w in ws)
        v = np.array([c[k] for k in cats], dtype=np.float64)
        v = v / v.sum() if v.sum() > 0 else v
        vecs.append(v)
        sec_counts[s].update(c)
        if idx % 2 == 0:
            odd_counts[s].update(c)
        else:
            even_counts[s].update(c)

    # LOFO cosine centroid classification
    top1, top2 = 0, 0
    tp = Counter()
    fp = Counter()
    fn = Counter()
    for i, (true_s, _) in enumerate(folios):
        cents = {}
        for s in secs:
            tr = [vecs[j] for j in range(n_f) if j != i and folios[j][0] == s]
            cents[s] = np.mean(tr, axis=0)
        ranked = sorted(secs, key=lambda s: -cos_sim(vecs[i], cents[s]))
        pred = ranked[0]
        if pred == true_s:
            top1 += 1
            tp[true_s] += 1
        else:
            fp[pred] += 1
            fn[true_s] += 1
        if true_s in ranked[:2]:
            top2 += 1

    f1s = []
    for s in secs:
        denom = 2 * tp[s] + fp[s] + fn[s]
        f1s.append((2 * tp[s] / denom) if denom > 0 else 0.0)
    macro_f1 = 100.0 * float(np.mean(f1s))

    # Global contingency Cramer's V
    mat = np.array([[sec_counts[s][k] for k in cats] for s in secs], dtype=np.int64)
    nz = mat.sum(axis=0) > 0
    chi2_v, p_v, _, _ = chi2_contingency(mat[:, nz])
    cramers_v = float(np.sqrt(chi2_v / (mat.sum() * (min(mat[:, nz].shape) - 1))))

    # Odd -> Even correlation
    ov, ev = [], []
    for s in secs:
        no = max(1, sum(odd_counts[s].values()))
        ne = max(1, sum(even_counts[s].values()))
        for k in cats:
            ov.append(odd_counts[s][k] / no)
            ev.append(even_counts[s][k] / ne)
    oe_r, oe_p = spearmanr(ov, ev)

    return {
        "corpus": name,
        "n_sections": len(secs),
        "n_folios": n_f,
        "top1_acc_pct": round(100.0 * top1 / n_f, 2),
        "top2_acc_pct": round(100.0 * top2 / n_f, 2),
        "macro_f1_pct": round(macro_f1, 2),
        "cramers_v": round(cramers_v, 4),
        "odd_even_r": round(float(oe_r), 4),
        "odd_even_p": float(f"{oe_p:.4g}"),
    }


def slice_to_folio_lengths(words: list[str], target_lengths: list[int], sec_label: str) -> list[tuple[str, list[str]]]:
    """Slice a continuous token stream into folios matching exact target_lengths (wrapping cleanly if needed)."""
    n_w = len(words)
    out = []
    pos = 0
    for L in target_lengths:
        chunk = []
        for _ in range(L):
            chunk.append(words[pos % n_w])
            pos += 1
        out.append((sec_label, chunk))
    return out


def clean_alpha_words(obj) -> list[str]:
    if isinstance(obj, dict):
        text = " ".join(str(v) for v in obj.values())
    elif isinstance(obj, list):
        text = " ".join(str(v) for v in obj)
    else:
        text = str(obj)
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 2]


def run_exp655() -> dict:
    print("=" * 72)
    print("EXP 655 (勝負手): EXTERNAL 5-GENRE LATIN & ITALIAN 10-SUFFIX LOFO SHOWDOWN")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    major_secs = ["H_A", "P", "H_B", "B", "S"]
    fol_ws = defaultdict(list)
    fol_sec = {}
    for ln in lines:
        if ln.locus_class != "P":
            continue
        fol = ln.folio
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        skey = f"H_{dial}" if sec == "H" else sec
        if skey in major_secs:
            fol_ws[fol].extend(t.word for t in ln.tokens)
            fol_sec[fol] = skey

    ms_folios = [(fol_sec[f], fol_ws[f]) for f in sorted(fol_ws) if len(fol_ws[f]) >= 25]
    ms_curB_folios = [(s, ws) for s, ws in ms_folios if s in ("H_B", "B", "S")]

    lens_by_sec = defaultdict(list)
    for s, ws in ms_folios:
        lens_by_sec[s].append(len(ws))

    # Load authentic external Latin & Old Italian corpora
    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    w_macer = clean_alpha_words(lat_json["Macer_Floridus_DeViribusHerbarum_11c"])
    w_pliny = clean_alpha_words(lat_json["Pliny_NaturalisHistoria_XXV_XXVI"])
    w_apicius = clean_alpha_words(lat_json["Apicius_DeReCoquinaria_LibriI_III"])
    w_vitruv = clean_alpha_words(lat_json["Vitruvius_DeArchitectura_LiberII_NegCtrl"])
    w_celsus = clean_alpha_words((ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8"))
    w_ital = clean_alpha_words((ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8"))

    # Build exact-length-matched 5-genre Latin pseudo-manuscript (187 folios!)
    lat5_folios = (
        slice_to_folio_lengths(w_macer, lens_by_sec["H_A"], "Macer_Herbal")
        + slice_to_folio_lengths(w_apicius, lens_by_sec["P"], "Apicius_Recipes")
        + slice_to_folio_lengths(w_pliny, lens_by_sec["H_B"], "Pliny_NatHist")
        + slice_to_folio_lengths(w_celsus, lens_by_sec["B"], "Celsus_Med")
        + slice_to_folio_lengths(w_vitruv, lens_by_sec["S"], "Vitruvius_Arch")
    )
    lat5_all_words = [w for _, ws in lat5_folios for w in ws]
    clf_lat_top9, cats_lat_top9 = build_top9_ending_classifier(lat5_all_words)
    cats_lat_canon = ["us", "um", "is", "ae", "es", "a", "i", "o", "e", "OTHER"]

    # 3-Genre Medical Latin matched to Currier-B Only (76 folios: H_B 32, B 19, S 25)
    lat3_folios = (
        slice_to_folio_lengths(w_macer, lens_by_sec["H_B"], "Macer_Herbal")
        + slice_to_folio_lengths(w_celsus, lens_by_sec["B"], "Celsus_Med")
        + slice_to_folio_lengths(w_apicius, lens_by_sec["S"], "Apicius_Recipes")
    )

    # Single-Author Celsus 5 Contiguous Blocks (matched to 187 folios)
    c5_sz = len(w_celsus) // 5
    celsus5_folios = []
    for idx, s in enumerate(major_secs):
        blk = w_celsus[idx * c5_sz : (idx + 1) * c5_sz]
        celsus5_folios.extend(slice_to_folio_lengths(blk, lens_by_sec[s], f"Celsus_Blk{idx+1}"))
    clf_cel_top9, cats_cel_top9 = build_top9_ending_classifier([w for _, ws in celsus5_folios for w in ws])

    # Old Italian 5 Contiguous Blocks (matched to 187 folios)
    i5_sz = len(w_ital) // 5
    ital5_folios = []
    for idx, s in enumerate(major_secs):
        blk = w_ital[idx * i5_sz : (idx + 1) * i5_sz]
        ital5_folios.extend(slice_to_folio_lengths(blk, lens_by_sec[s], f"OldIt_Blk{idx+1}"))
    clf_it_top9, cats_it_top9 = build_top9_ending_classifier([w for _, ws in ital5_folios for w in ws])

    # Shuffled MS 408 Null
    rng = np.random.default_rng(65501)
    shuf_secs = rng.permutation([s for s, _ in ms_folios]).tolist()
    ms_shuf_folios = [(s, ws) for s, (_, ws) in zip(shuf_secs, ms_folios)]

    results = [
        evaluate_lofo_corpus("MS408_Real_5Sections_10Suf", ms_folios, classify_ms_suf10, SUF10_MS),
        evaluate_lofo_corpus("MS408_CurrierB_Only_3Sections", ms_curB_folios, classify_ms_suf10, SUF10_MS),
        evaluate_lofo_corpus("Latin_5Authors_5Genres_Top10End", lat5_folios, clf_lat_top9, cats_lat_top9),
        evaluate_lofo_corpus("Latin_5Authors_5Genres_Canon10", lat5_folios, classify_latin_canon10, cats_lat_canon),
        evaluate_lofo_corpus("Latin_3MedAuthors_MatchedCurB", lat3_folios, clf_lat_top9, cats_lat_top9),
        evaluate_lofo_corpus("Latin_SingleAuthor_Celsus_5Blk", celsus5_folios, clf_cel_top9, cats_cel_top9),
        evaluate_lofo_corpus("OldItalian_5Contiguous_Blocks", ital5_folios, clf_it_top9, cats_it_top9),
        evaluate_lofo_corpus("MS408_Shuffled_Labels_Null", ms_shuf_folios, classify_ms_suf10, SUF10_MS),
    ]

    print(f"\n  {'Corpus':34s} | {'K':2s} | {'Top-1':6s} | {'Top-2':6s} | {'MacF1':6s} | {'CramV':6s} | {'O->E r':7s}")
    print("  " + "-" * 84)
    for r in results:
        print(f"  {r['corpus']:34s} | {r['n_sections']:2d} | {r['top1_acc_pct']:5.1f}% | {r['top2_acc_pct']:5.1f}% | {r['macro_f1_pct']:5.1f}% | {r['cramers_v']:.4f} | {r['odd_even_r']:+.4f}")

    # Direct gap metrics
    ms5 = results[0]
    ms3 = results[1]
    lat5_t = results[2]
    lat5_c = results[3]
    lat3 = results[4]
    cel5 = results[5]
    it5 = results[6]

    out = {
        "experiment": "Exp655 (勝負手): External 5-Genre Latin & Old Italian Zero-Stem 10-Suffix LOFO Showdown",
        "benchmarks": results,
        "key_ratios": {
            "MS408_5sec_vs_Latin5Authors_Top10_acc_diff_pp": round(ms5["top1_acc_pct"] - lat5_t["top1_acc_pct"], 2),
            "MS408_5sec_vs_Latin5Authors_Canon10_acc_diff_pp": round(ms5["top1_acc_pct"] - lat5_c["top1_acc_pct"], 2),
            "MS408_5sec_vs_Latin5Authors_CramersV_ratio": round(ms5["cramers_v"] / max(1e-6, lat5_t["cramers_v"]), 2),
            "MS408_CurB3_vs_Latin3Med_acc_diff_pp": round(ms3["top1_acc_pct"] - lat3["top1_acc_pct"], 2),
            "MS408_CurB3_vs_Latin3Med_CramersV_ratio": round(ms3["cramers_v"] / max(1e-6, lat3["cramers_v"]), 2),
            "MS408_5sec_vs_SingleAuthorCelsus_acc_diff_pp": round(ms5["top1_acc_pct"] - cel5["top1_acc_pct"], 2),
            "MS408_5sec_vs_OldItalian_acc_diff_pp": round(ms5["top1_acc_pct"] - it5["top1_acc_pct"], 2),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp655_external_5genre_latin_italian_10suffix_lofo_domain_showdown.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp655()
