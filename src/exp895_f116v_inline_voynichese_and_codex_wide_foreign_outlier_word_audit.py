#!/usr/bin/env python3
"""
Exp895 ([Hole L4-2 First External/Marginalia Audit]): Audit of f116v Inline
Voynichese Words ('oror', 'sheey') & Codex-Wide Non-Voynichese Outlier Scan
=============================================================================
Folio f116v contains the manuscript's only substantial non-Voynichese text
(a Middle High German / Latin charm: "valsch vbren so nim gaf mich o"), with
TWO Voynichese words written directly inline: 'oror' and 'sheey'.

Here we launch Hole L4-2 with two concrete empirical audits:
  1. Exact Codex Profile of f116v's inline words ('oror', 'sheey'): where do
     they occur in MS 408 (Currier A vs B, sections, line positions, labels)?
     Are they rare magical/foreign words OR ordinary everyday MS 408 words?
  2. Codex-Wide Alien/Foreign Outlier Scan: fit an Out-of-Fold char trigram
     LM on MS 408 prose and score EVERY recurring word type (len>=4, freq>=2)
     to extract the Top-25 most statistically "alien" recurring words in MS 408,
     testing whether they cluster in Labels/Headers (loanword/proper-noun
     hypothesis) or scatter across prose!
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def fit_trigram_lm(words: list[str]) -> tuple[dict, dict, float]:
    tg = Counter()
    bg = Counter()
    vocab = set()
    for w in words:
        s = "^^" + w + "$"
        for ch in s:
            vocab.add(ch)
        for i in range(len(s) - 2):
            tg[(s[i], s[i + 1], s[i + 2])] += 1
            bg[(s[i], s[i + 1])] += 1
    return tg, bg, float(len(vocab))


def word_trig_bpc(w: str, tg: dict, bg: dict, v_sz: float) -> float:
    s = "^^" + w + "$"
    tot = 0.0
    for i in range(len(s) - 2):
        p = (tg.get((s[i], s[i + 1], s[i + 2]), 0) + 0.5) / (bg.get((s[i], s[i + 1]), 0) + 0.5 * v_sz)
        tot -= math.log2(p)
    return tot / max(len(s) - 2, 1)


def run_exp895() -> dict:
    print("=== Exp895 ([Hole L4-2]): f116v Inline Voynichese ('oror', 'sheey') & Codex-Wide Alien Outlier Scan ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # 1. Exact profile of f116v inline words 'oror' and 'sheey'
    f116v_targets = ["oror", "sheey"]
    f116v_prof = {}
    for tgt in f116v_targets:
        secs = Counter()
        langs = Counter()
        lcls = Counter()
        pos_l = []
        fols = set()
        for r in lines:
            if not r.tokens or r.folio == "f116v":
                continue
            n = len(r.tokens)
            for j, t in enumerate(r.tokens):
                if t.word == tgt:
                    secs[r.section] += 1
                    langs[r.language] += 1
                    lcls[r.locus_class] += 1
                    fols.add(r.folio)
                    if n >= 2:
                        pos_l.append(j / (n - 1))
        f116v_prof[tgt] = {
            "codex_count": sum(secs.values()),
            "n_folios": len(fols),
            "sections": dict(secs),
            "languages": dict(langs),
            "locus_classes": dict(lcls),
            "mean_line_pos": round(float(np.mean(pos_l)), 3) if pos_l else None,
        }
        print(
            f"  [f116v '{tgt:5s}'] count={sum(secs.values()):3d} across {len(fols):2d} folios | "
            f"Lang={dict(langs)} | Sec={dict(secs)} | Pos={f116v_prof[tgt]['mean_line_pos']}"
        )

    # 2. Codex-wide recurring word (len>=4, freq>=2) trigram surprisal scan
    all_toks = [t.word for r in lines if r.tokens for t in r.tokens]
    word_cnt = Counter(all_toks)
    word_locs = defaultdict(Counter)
    word_secs = defaultdict(Counter)
    word_p0w0 = Counter()
    for r in lines:
        if not r.tokens:
            continue
        for j, t in enumerate(r.tokens):
            word_locs[t.word][r.locus_class] += 1
            word_secs[t.word][r.section] += 1
            if r.locus_class == "P" and r.locus_type.startswith("@") and j == 0:
                word_p0w0[t.word] += 1

    tg, bg, v_sz = fit_trigram_lm(all_toks)
    scored = []
    for w, c in word_cnt.items():
        if len(w) >= 4 and c >= 2:
            bpc = word_trig_bpc(w, tg, bg, v_sz)
            scored.append({
                "word": w,
                "freq": c,
                "bpc": round(bpc, 3),
                "label_n": word_locs[w]["L"],
                "p0w0_n": word_p0w0[w],
                "top_sec": word_secs[w].most_common(1)[0][0],
            })
    scored.sort(key=lambda x: x["bpc"], reverse=True)
    top25 = scored[:25]
    rest = scored[25:]

    # Test whether Top-25 most "alien" recurring words are enriched in Labels or P0_w0 headers vs Rest
    t25_lab = sum(1 for x in top25 if x["label_n"] > 0)
    rst_lab = sum(1 for x in rest if x["label_n"] > 0)
    or_lab, p_lab = fisher_exact([[t25_lab, len(top25) - t25_lab], [rst_lab, len(rest) - rst_lab]])

    t25_p0 = sum(1 for x in top25 if x["p0w0_n"] > 0)
    rst_p0 = sum(1 for x in rest if x["p0w0_n"] > 0)
    or_p0, p_p0 = fisher_exact([[t25_p0, len(top25) - t25_p0], [rst_p0, len(rest) - rst_p0]])

    print(f"  Scored {len(scored)} recurring words (len>=4, freq>=2). Median BPC={np.median([x['bpc'] for x in scored]):.3f}")
    print(f"  Top-25 Alien Words in Labels: {t25_lab}/25 ({100*t25_lab/25:.1f}%) vs Rest {100*rst_lab/len(rest):.1f}% (OR={or_lab:.2f}, p={p_lab:.4f})")
    print(f"  Top-25 Alien Words in P0_w0:  {t25_p0}/25 ({100*t25_p0/25:.1f}%) vs Rest {100*rst_p0/len(rest):.1f}% (OR={or_p0:.2f}, p={p_p0:.4f})")
    print("  Top-10 Most Alien Recurring Words:")
    for x in top25[:10]:
        print(f"    {x['word']:12s} | freq={x['freq']:2d} | bpc={x['bpc']:.3f} | sec={x['top_sec']} | L={x['label_n']} P0w0={x['p0w0_n']}")

    out = {
        "experiment": "Exp895_f116v_Inline_Voynichese_and_CodexWide_Foreign_Outlier_Word_Audit",
        "f116v_inline_words": f116v_prof,
        "n_recurring_words_scored": len(scored),
        "median_bpc": round(float(np.median([x["bpc"] for x in scored])), 3),
        "top25_vs_rest_labels": {"top25_n": t25_lab, "rest_pct": round(100.0 * rst_lab / len(rest), 1), "or": round(float(or_lab), 3), "p": float(p_lab)},
        "top25_vs_rest_p0w0": {"top25_n": t25_p0, "rest_pct": round(100.0 * rst_p0 / len(rest), 1), "or": round(float(or_p0), 3), "p": float(p_p0)},
        "top25_alien_words": top25,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp895_f116v_inline_voynichese_and_codex_wide_foreign_outlier_word_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp895()
