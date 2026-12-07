#!/usr/bin/env python3
"""
Exp811 (Core Bet — 810-Experiment Milestone, Track B): 108-Entry 1-Sheet
Morpheme-Slot 3-Ring Volvelle Showdown — MS 408 vs Medieval Latin, Old Italian
& Abjad Latin Under 100% Language-Agnostic Unsupervised Splitting
==============================================================================
Exp808 showed that a 1-sheet 108-entry Morpheme-Slot 3-Ring Volvelle
(18 Prefixes x 72 Stems x 18 Suffixes) trained on ODD folios covers 82.02% of
BLIND EVEN MS 408 prose tokens (z=+32.44).

CRITICAL NATURAL-LANGUAGE CONTROL (Track B):
Could real medieval natural languages ALSO be compressed onto a single
108-entry 3-ring morpheme volvelle?

To eliminate 100% of hand-crafted bias, we apply the EXACT SAME unsupervised,
language-agnostic 3-ring morpheme volvelle extractor (trained strictly on the
ODD 50% of each corpus, evaluated ZERO-LEAKAGE on the BLIND EVEN 50%, all
token-count matched to N=16,000 tokens where available):
  - Step 1 (ODD 50% only): Find the top 17 most frequent 1-to-3-char word-initial
    prefixes (+ "" = 18 entries) and top 17 most frequent 1-to-3-char word-final
    suffixes (+ "" = 18 entries) via greedy frequency-weighted stripping.
  - Step 2 (ODD 50% only): Peel those affixes from all ODD tokens and place
    the top 72 remaining core stems on Ring 2 (total = 18 + 72 + 18 = 108 entries).
  - Step 3 (BLIND EVEN 50%): Measure exact blind token WordCov% across
    ring budgets K = 54 (9x36x9), K = 108 (18x72x18), and K = 216 (24x168x24)!

Corpora tested under the EXACT same unsupervised algorithm:
  1. MS408_Prose_All (ZL3b-n)
  2. MS408_CurrierB_Prose
  3. Latin_Macer_Floridus_11c (Medieval Herbal)
  4. Latin_Celsus_DeMedicina (Medical Prose)
  5. Latin_Apicius_Recipes (Culinary Recipes)
  6. Old_Italian_Prose
  7. Abjad_Latin_Macer (vowel-stripped Latin, length-matched to MS 408!)
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def load_corpora() -> dict[str, list[str]]:
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    ms_all, ms_b = [], []
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            ws = [t.word for t in r.tokens]
            ms_all.extend(ws)
            if r.language == "B":
                ms_b.extend(ws)

    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apicius = [w.lower() for w in med_lat["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    italian = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    abjad_macer = [re.sub(r'[aeiou]', '', w) for w in macer]
    abjad_macer = [w for w in abjad_macer if len(w) >= 2]

    return {
        "MS408_Prose_All": ms_all,
        "MS408_CurrierB": ms_b,
        "Latin_Macer_11c": macer,
        "Latin_Celsus": celsus,
        "Latin_Apicius": apicius,
        "Old_Italian": italian,
        "Abjad_Latin_Macer": abjad_macer,
    }


def unsupervised_volvelle_eval(words: list[str], n_pre: int, n_stem: int, n_suf: int, max_n: int = 16000) -> dict:
    """Strictly language-agnostic Odd->Even 3-ring morpheme volvelle evaluation."""
    ws = words[:max_n]
    # Split into 20-word blocks, Odd blocks train, Even blocks blind test (no local burst leakage)
    odd_ws, even_ws = [], []
    for i in range(0, len(ws), 20):
        blk = ws[i:i + 20]
        if (i // 20) % 2 == 0:
            odd_ws.extend(blk)
        else:
            even_ws.extend(blk)

    # Unsupervised prefix discovery (1..3 chars leaving >=2 chars)
    p_cnt = Counter()
    for w in odd_ws:
        for L in (1, 2, 3):
            if len(w) >= L + 2:
                p_cnt[w[:L]] += 1
    top_pre = [p for p, _ in p_cnt.most_common(n_pre - 1)]
    top_pre_sorted = sorted(top_pre, key=len, reverse=True)

    # Peel prefixes, then discover suffixes (1..3 chars leaving >=1 char)
    s_cnt = Counter()
    for w in odd_ws:
        rem = w
        for p in top_pre_sorted:
            if rem.startswith(p) and len(rem) >= len(p) + 2:
                rem = rem[len(p):]
                break
        for L in (1, 2, 3):
            if len(rem) >= L + 1:
                s_cnt[rem[-L:]] += 1
    top_suf = [s for s, _ in s_cnt.most_common(n_suf - 1)]
    top_suf_sorted = sorted(top_suf, key=len, reverse=True)

    # Peel both to rank stems on ODD only
    st_cnt = Counter()
    for w in odd_ws:
        rem = w
        for p in top_pre_sorted:
            if rem.startswith(p) and len(rem) >= len(p) + 2:
                rem = rem[len(p):]
                break
        for s in top_suf_sorted:
            if rem.endswith(s) and len(rem) >= len(s) + 1:
                rem = rem[:-len(s)]
                break
        st_cnt[rem] += 1

    ring_pre = [""] + top_pre
    ring_stem = [st for st, _ in st_cnt.most_common(n_stem)]
    ring_suf = [""] + top_suf

    # Generate all 3-ring combinations
    gen_vocab = set()
    for p in ring_pre:
        for st in ring_stem:
            for s in ring_suf:
                gen_vocab.add(p + st + s)

    cov = 100.0 * sum(1 for w in even_ws if w in gen_vocab) / max(len(even_ws), 1)
    mean_len = sum(len(w) for w in even_ws) / max(len(even_ws), 1)
    return {
        "n_even_tok": len(even_ws),
        "mean_word_len": round(mean_len, 2),
        "vocab_gen": len(gen_vocab),
        "blind_even_cov_pct": round(cov, 2),
    }


def run_exp811() -> dict:
    print("=== Exp811 (810-Exp Milestone Core Bet — Track B): Unsupervised 108-Entry Volvelle Showdown ===")
    corpora = load_corpora()

    budgets = {
        "K54_9x36x9": (9, 36, 9),
        "K108_18x72x18": (18, 72, 18),
        "K216_24x168x24": (24, 168, 24),
    }

    results = {}
    for cname, ws in corpora.items():
        results[cname] = {}
        row_str = []
        for bname, (np_, ns_, nf_) in budgets.items():
            r = unsupervised_volvelle_eval(ws, np_, ns_, nf_)
            results[cname][bname] = r
            row_str.append(f"{bname.split('_')[0]}={r['blind_even_cov_pct']:5.2f}%")
        ml = results[cname]["K108_18x72x18"]["mean_word_len"]
        print(f"  [{cname:18s}] (len={ml:4.2f}c) | " + " | ".join(row_str))

    ms_108 = results["MS408_Prose_All"]["K108_18x72x18"]["blind_even_cov_pct"]
    ext_108 = [
        results[k]["K108_18x72x18"]["blind_even_cov_pct"]
        for k in ("Latin_Macer_11c", "Latin_Celsus", "Latin_Apicius", "Old_Italian", "Abjad_Latin_Macer")
    ]
    max_ext_108 = max(ext_108)
    ratio_vs_max = round(ms_108 / max(max_ext_108, 1e-6), 2)
    print(f"  108-Entry Volvelle Gap: MS408={ms_108:.2f}% vs Max Natural/Abjad={max_ext_108:.2f}% ({ratio_vs_max:.2f}x higher!)")

    res = {
        "experiment": "Exp811_810Exp_Milestone_108Entry_Morpheme_Volvelle_MS408_vs_Natural_Languages",
        "results": results,
        "summary": {
            "ms408_k108_cov_pct": ms_108,
            "ms408_curB_k108_cov_pct": results["MS408_CurrierB"]["K108_18x72x18"]["blind_even_cov_pct"],
            "max_natural_k108_cov_pct": max_ext_108,
            "ratio_ms408_over_max_natural": ratio_vs_max,
        },
    }
    out_p = ROOT / "results/exp811_810exp_milestone_108entry_morpheme_volvelle_ms408_vs_natural_languages.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp811()
