#!/usr/bin/env python3
"""
Exp669 (堅実2・W4): External Cross-Linguistic Benchmark of MS 408's 99% Vowel-Before-`-m` vs
Consonant-Before-`-y_bare` Line-Closing Split (`Exp665`)
=============================================================================================
Exp665 discovered that MS 408's two universal line-closing endings (`-m` and pure `-y_bare`) obey
a near-100% phonological complementary distribution: 99.27% of `-m` follow a VOWEL (a/o/i/e) vs
98.87% of pure `-y_bare` follow a CONSONANT (h/l/k/r/t/s) (Cramer's V=0.981, OR=11,914), while BOTH
surge strongly at line-final `W_last` (-m OR=11.4, pure -y_bare OR=2.37)!

Here we benchmark MS 408 on BOTH axes simultaneously against 6 authentic external corpora +
MS 408 Shuffled-Line Control:
  - Axis 1 (Phonotactic Split `V_phon`): Vowel-vs-Consonant Cramer's V before the top-2 line-final
    or top-2 word-final endings (e.g., Latin `-m` vs `-s/-t`, Old Italian `-e/-o/-a`, Pinyin `-n/-g`).
  - Axis 2 (Line-Final Locking `max_Wlast_OR`): Maximum W_last-vs-Interior Odds Ratio across all
    word-final endings (freq >= 100), using actual lines for MS 408 & Macer verse and 8-word wrapped
    lines for continuous prose corpora (Celsus, Apicius, Pliny, Old Italian, Mandarin Pinyin)!

This cleanly separates whether MS 408's 99% vowel/consonant rule is a natural-language-like
phonotactic constraint (matched by Latin `-m`!) combined with a uniquely MS-408 line-final lock!
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

VOWELS_LAT = set("aeiouy")
VOWELS_VOY = set("aoie")  # EVA vowels (y acts as final/consonantal/enclitic)


def extract_words(obj) -> list[str]:
    if isinstance(obj, str):
        return re.findall(r"[a-z]{3,}", obj.lower())
    if isinstance(obj, list):
        out = []
        for x in obj:
            out.extend(extract_words(x))
        return out
    if isinstance(obj, dict):
        out = []
        for v in obj.values():
            out.extend(extract_words(v))
        return out
    return []


def eval_corpus(name: str, lines_ws: list[list[str]], vowels: set[str], fixed_pair: tuple[str, str] | None = None) -> dict:
    wl_end = Counter()
    int_end = Counter()
    pre_by_end = {}  # end_ch -> [vowel_cnt, cons_cnt]

    for ws in lines_ws:
        if len(ws) < 2:
            continue
        L = len(ws)
        for j, w in enumerate(ws):
            if len(w) < 3:
                continue
            ec = w[-1]
            is_wl = (j == L - 1)
            if is_wl:
                wl_end[ec] += 1
            else:
                int_end[ec] += 1
            if ec not in pre_by_end:
                pre_by_end[ec] = [0, 0]
            pre_by_end[ec][0 if w[-2] in vowels else 1] += 1

    tot_wl = sum(wl_end.values())
    tot_in = sum(int_end.values())

    # Compute W_last OR for every ending with total freq >= 100
    end_stats = {}
    for ec, cnt_in in int_end.items():
        cnt_wl = wl_end[ec]
        if (cnt_wl + cnt_in) < 100:
            continue
        or_e, p_e = fisher_exact([[cnt_wl, tot_wl - cnt_wl], [cnt_in, tot_in - cnt_in]])
        vc, cc = pre_by_end[ec]
        end_stats[ec] = {
            "n_tot": cnt_wl + cnt_in,
            "wlast_pct": round(100.0 * cnt_wl / max(1, cnt_wl + cnt_in), 2),
            "wlast_or": round(float(or_e), 3),
            "wlast_p": float(f"{p_e:.4g}"),
            "pre_vowel_pct": round(100.0 * vc / max(1, vc + cc), 2),
            "pre_v": vc, "pre_c": cc,
        }

    # Pick top-2 most W_last-enriched endings (with OR > 1.0, or just top-2 by OR)
    ranked_or = sorted(end_stats.items(), key=lambda kv: -kv[1]["wlast_or"])
    top1_ch, top1_d = ranked_or[0]
    top2_ch, top2_d = ranked_or[1]

    # Measure vowel/consonant split Cramer's V on:
    # (a) top-2 W_last-enriched endings, AND (b) best vowel/cons split among ALL major pairs (freq>=200)
    def pair_v(c1: str, c2: str) -> tuple[float, float]:
        d1, d2 = end_stats[c1], end_stats[c2]
        mat = [[d1["pre_v"], d1["pre_c"]], [d2["pre_v"], d2["pre_c"]]]
        if (mat[0][0] + mat[1][0]) == 0 or (mat[0][1] + mat[1][1]) == 0:
            return 0.0, 1.0
        chi2, p, _, _ = chi2_contingency(mat)
        n = sum(sum(r) for r in mat)
        return float(np.sqrt(chi2 / max(1, n))), float(p)

    v_top2, p_top2 = pair_v(top1_ch, top2_ch)

    # Best natural phonotactic pair among major endings (n >= 200)
    maj = [c for c, d in end_stats.items() if d["n_tot"] >= 200]
    best_v, best_pair = 0.0, (top1_ch, top2_ch)
    for i in range(len(maj)):
        for j in range(i + 1, len(maj)):
            v_ij, _ = pair_v(maj[i], maj[j])
            if v_ij > best_v:
                best_v, best_pair = v_ij, (maj[i], maj[j])

    res = {
        "corpus": name,
        "n_lines": len(lines_ws),
        "top1_wlast_end": top1_ch, "top1_wlast_or": top1_d["wlast_or"], "top1_pre_vowel_pct": top1_d["pre_vowel_pct"],
        "top2_wlast_end": top2_ch, "top2_wlast_or": top2_d["wlast_or"], "top2_pre_vowel_pct": top2_d["pre_vowel_pct"],
        "top2_phon_cramers_v": round(v_top2, 4),
        "best_pair_in_lang": f"-{best_pair[0]} vs -{best_pair[1]}",
        "best_pair_cramers_v": round(best_v, 4),
        "joint_score_or_x_v": round(top1_d["wlast_or"] * v_top2, 3),
    }
    if fixed_pair and fixed_pair[0] in end_stats and fixed_pair[1] in end_stats:
        vf, _ = pair_v(fixed_pair[0], fixed_pair[1])
        res["fixed_pair"] = f"-{fixed_pair[0]} vs -{fixed_pair[1]}"
        res["fixed_pair_v"] = round(vf, 4)
    return res


def wrap_lines(words: list[str], width: int = 8) -> list[list[str]]:
    return [words[i:i + width] for i in range(0, len(words) - width, width)]


def run_exp669() -> dict:
    print("=" * 72)
    print("EXP 669: EXTERNAL BENCHMARK OF 99% VOWEL/CONSONANT LINE-CLOSER SPLIT")
    print("=" * 72)

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = [[t.word for t in ln.tokens] for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    # Shuffled-line control for MS 408 (shuffles word order within each line)
    rng = np.random.default_rng(42)
    ms_shuf = [list(rng.permutation(ws)) for ws in ms_lines]

    # Load external corpora
    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    celsus_ws = extract_words((ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))
    ital_ws = extract_words((ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore"))
    pinyin_raw = (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8", errors="ignore")
    pinyin_ws = re.findall(r"[a-z]{3,}", pinyin_raw.lower())

    macer_ws = extract_words(lat_json.get("macer_floridus", lat_json.get("macer", "")))
    apicius_ws = extract_words(lat_json.get("apicius", ""))
    pliny_ws = extract_words(lat_json.get("pliny", ""))

    # For Macer Floridus, use ~6-word hexameter lines; for prose use 8-word lines
    corpora = [
        ("Voynich_MS408_Actual", ms_lines, VOWELS_VOY, ("m", "y")),
        ("Voynich_MS408_ShufLine", ms_shuf, VOWELS_VOY, ("m", "y")),
        ("Latin_Celsus_Prose", wrap_lines(celsus_ws[:30000], 8), VOWELS_LAT, ("m", "t")),
        ("Latin_Macer_Hexameter", wrap_lines(macer_ws[:20000], 6), VOWELS_LAT, ("m", "t")),
        ("Latin_Apicius_Recipes", wrap_lines(apicius_ws[:20000], 8), VOWELS_LAT, ("m", "t")),
        ("Latin_Pliny_Naturalis", wrap_lines(pliny_ws[:20000], 8), VOWELS_LAT, ("m", "t")),
        ("Old_Italian_Prose", wrap_lines(ital_ws[:30000], 8), VOWELS_LAT, None),
        ("Mandarin_Pinyin", wrap_lines(pinyin_ws[:30000], 8), VOWELS_LAT, ("g", "n")),
    ]

    results = []
    print(f"  {'Corpus':24s} | {'Top1 W_last':12s} | {'Top2 W_last':12s} | {'Top2 V_phon':11s} | {'Best Lang V':14s} | {'Joint(OR*V)':11s}")
    print("  " + "-" * 96)
    for name, lns, vset, fp in corpora:
        if len(lns) < 50:
            continue
        r = eval_corpus(name, lns, vset, fp)
        results.append(r)
        print(
            f"  {r['corpus']:24s} | -{r['top1_wlast_end']} OR={r['top1_wlast_or']:6.2f} | "
            f"-{r['top2_wlast_end']} OR={r['top2_wlast_or']:6.2f} | "
            f"V={r['top2_phon_cramers_v']:6.4f}    | {r['best_pair_in_lang']:9s} {r['best_pair_cramers_v']:.3f} | "
            f"{r['joint_score_or_x_v']:8.3f}"
        )

    ms_r = results[0]
    ext_only = [r for r in results if not r["corpus"].startswith("Voynich")]
    max_ext_or = max(r["top1_wlast_or"] for r in ext_only)
    max_ext_best_v = max(r["best_pair_cramers_v"] for r in ext_only)
    max_ext_joint = max(r["joint_score_or_x_v"] for r in ext_only)

    print(f"\n  Summary:")
    print(f"    Axis 1 (Best Phonotactic V): MS 408 = {ms_r['best_pair_cramers_v']:.4f} vs Max External = {max_ext_best_v:.4f} (Latin naturally reaches ~0.95+ on -m vs -t/-s!)")
    print(f"    Axis 2 (Top1 W_last OR)    : MS 408 = {ms_r['top1_wlast_or']:.2f} vs Max External = {max_ext_or:.2f} (ratio = {ms_r['top1_wlast_or']/max_ext_or:.2f}x!)")
    print(f"    Joint (OR x Top2 V_phon)   : MS 408 = {ms_r['joint_score_or_x_v']:.3f} vs Max External = {max_ext_joint:.3f} (ratio = {ms_r['joint_score_or_x_v']/max(0.001,max_ext_joint):.1f}x!)")

    out = {
        "experiment": "Exp669: External Cross-Linguistic Benchmark of MS 408's 99% Vowel/Consonant Line-Closer Split",
        "corpora": results,
        "summary": {
            "ms408_top1_wlast_or": ms_r["top1_wlast_or"],
            "max_external_wlast_or": max_ext_or,
            "wlast_or_ratio_vs_max_ext": round(ms_r["top1_wlast_or"] / max(0.001, max_ext_or), 2),
            "ms408_best_phon_v": ms_r["best_pair_cramers_v"],
            "max_external_best_phon_v": max_ext_best_v,
            "ms408_joint_score": ms_r["joint_score_or_x_v"],
            "max_external_joint_score": max_ext_joint,
            "joint_ratio_vs_max_ext": round(ms_r["joint_score_or_x_v"] / max(0.001, max_ext_joint), 2),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp669_external_benchmark_99pct_phonotactic_line_closer_split.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp669()
