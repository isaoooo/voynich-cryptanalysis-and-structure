#!/usr/bin/env python3
"""
Exp783 (Solid 2): Forensic Audit of Pharma Container Labels (@Lc, 51.7% S3)
— Length-Matched Control, Compounding & Cross-Folio Repeat Test
===========================================================================
Exp780 discovered that across all 6 diagram label classes, @Lc Pharma jar
labels stood out sharply with 51.7% S3 (Lev>2 from Top-100) stems, versus
10.1% in prose and 5.9%-24.2% in all other label classes.

Is @Lc's 51.7% S3 anomaly:
  (A) A string-length / compounding artifact (longer stems naturally sit at
      Lev > 2 from 4-char Top-100 cores), OR
  (B) A genuinely distinct, length-independent lexical inventory with
      cross-folio or cross-section repetition?

We test:
  1. Mean peeled stem length & prefix/gallows profile of @Lc vs @Lf, @Lz, Prose.
  2. Strict exact-length-matched (len == L) S3 rate: @Lc vs length-matched
     Prose & @Lf (1,000x stratified bootstrap).
  3. Substring / 2-stem compound decomposition of @Lc S3 stems vs Prose S3.
  4. Cross-folio repeat rate of @Lc S3 stems within @Lc and across Herbal_A /
     Pharma / Q20 prose.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev


def clean_lclass(ltype: str) -> str:
    return re.sub(r'^[@+*=~&]+', '', ltype)


def run_exp783() -> dict:
    print("=== Exp783 (Solid 2): Forensic Audit of @Lc Pharma Container Labels (51.7% S3) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    prose_stems = []
    prose_by_sec = defaultdict(Counter)
    lbl_tokens = defaultdict(list)  # cls -> list of (folio, raw_word, stem)

    for r in lines:
        if not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        if r.locus_class == "P":
            for t in r.tokens:
                st = ms_split(t.word)[0]
                prose_stems.append(st)
                prose_by_sec[sec][st] += 1
        elif r.locus_class == "L":
            lc = clean_lclass(r.locus_type)
            for t in r.tokens:
                lbl_tokens[lc].append((r.folio, t.word, ms_split(t.word)[0]))

    all_prose_cnt = Counter(w for w in prose_stems if len(w) >= 3)
    top30 = {w for w, _ in all_prose_cnt.most_common(30)}
    top100 = {w for w, _ in all_prose_cnt.most_common(100)}
    top100_len3 = {w for w in top100 if len(w) >= 3}

    def is_s3(w: str) -> bool:
        if w in top100:
            return False
        return all(lev(w, t) > 2 for t in top100)

    # 1. Length & S3 profile across @Lc, @Lf, @Lz, Prose
    lc_content = [(f, rw, st) for f, rw, st in lbl_tokens["Lc"] if len(st) >= 3 and st not in top30]
    lf_content = [(f, rw, st) for f, rw, st in lbl_tokens["Lf"] if len(st) >= 3 and st not in top30]
    lz_content = [(f, rw, st) for f, rw, st in lbl_tokens["Lz"] if len(st) >= 3 and st not in top30]
    pr_content = [st for st in prose_stems if len(st) >= 3 and st not in top30]

    lc_stems = [st for _, _, st in lc_content]
    lf_stems = [st for _, _, st in lf_content]
    lz_stems = [st for _, _, st in lz_content]

    lc_s3_flags = [is_s3(w) for w in lc_stems]
    lc_s3_pct = 100.0 * sum(lc_s3_flags) / max(len(lc_s3_flags), 1)

    # 2. Strict Exact-Length-Matched S3 control in Prose and in @Lf
    pr_by_len = defaultdict(list)
    for w in pr_content:
        pr_by_len[len(w)].append(w)
    pr_s3_rate_by_len = {L: float(np.mean([is_s3(w) for w in ws])) for L, ws in pr_by_len.items()}

    lf_by_len = defaultdict(list)
    for w in lf_stems:
        lf_by_len[len(w)].append(w)

    pr_nonempty = [k for k, v in pr_by_len.items() if v]
    lf_nonempty = [k for k, v in lf_by_len.items() if v]

    # Expected S3% for @Lc given its EXACT stem-length distribution under Prose S3(L)
    rng = np.random.default_rng(783)
    n_boot = 1000
    exp_pr_rates = []
    for _ in range(n_boot):
        hits = 0
        for w in lc_stems:
            L = len(w)
            pool = pr_by_len[L] if L in pr_nonempty else pr_by_len[min(pr_nonempty, key=lambda x: abs(x - L))]
            sample_w = pool[int(rng.integers(0, len(pool)))]
            if is_s3(sample_w):
                hits += 1
        exp_pr_rates.append(100.0 * hits / len(lc_stems))
    exp_pr_mean = float(np.mean(exp_pr_rates))
    exp_pr_p = float((np.sum(np.array(exp_pr_rates) >= lc_s3_pct) + 1) / (n_boot + 1))

    # Also test exact length-matched @Lc vs @Lf
    exp_lf_rates = []
    for _ in range(n_boot):
        hits = 0
        for w in lc_stems:
            L = len(w)
            pool = lf_by_len[L] if L in lf_nonempty else lf_by_len[min(lf_nonempty, key=lambda x: abs(x - L))]
            sample_w = pool[int(rng.integers(0, len(pool)))]
            if is_s3(sample_w):
                hits += 1
        exp_lf_rates.append(100.0 * hits / len(lc_stems))
    exp_lf_mean = float(np.mean(exp_lf_rates))
    exp_lf_p = float((np.sum(np.array(exp_lf_rates) >= lc_s3_pct) + 1) / (n_boot + 1))

    # 3. Compound / Substring Decomposition of @Lc S3 stems
    lc_s3_items = [(f, rw, st) for (f, rw, st), fl in zip(lc_content, lc_s3_flags) if fl]
    lc_s3_stems = [st for _, _, st in lc_s3_items]
    n_contains_top100 = sum(1 for st in lc_s3_stems if any(t in st for t in top100_len3))
    n_starts_o_raw = sum(1 for _, rw, _ in lc_s3_items if rw.startswith("o"))
    n_has_gallows = sum(1 for st in lc_s3_stems if any(g in st for g in ("k", "t", "p", "f")))

    # 4. Cross-Folio & Cross-Section Repeat of @Lc S3 stems
    lc_s3_fols = defaultdict(set)
    for f, _, st in lc_s3_items:
        lc_s3_fols[st].add(f)
    n_cross_folio_lc = sum(1 for st, fs in lc_s3_fols.items() if len(fs) >= 2)
    n_in_any_prose = sum(1 for st in lc_s3_stems if all_prose_cnt[st] > 0)
    n_in_herbalA = sum(1 for st in lc_s3_stems if prose_by_sec["Herbal_A"][st] > 0)
    n_in_stars = sum(1 for st in lc_s3_stems if prose_by_sec["Stars"][st] > 0)
    n_in_lf = sum(1 for st in lc_s3_stems if st in set(lf_stems))

    # 4-char core overlap with Herbal_A prose (cross-check Exp652)
    ha_4cores = {w[i : i + 4] for w in prose_by_sec["Herbal_A"] if len(w) >= 4 for i in range(len(w) - 3)}
    n_4core_in_ha = sum(1 for st in lc_s3_stems if len(st) >= 4 and any(st[i : i + 4] in ha_4cores for i in range(len(st) - 3)))

    print(f"  Mean Peeled Stem Length: @Lc={np.mean([len(w) for w in lc_stems]):.2f}c | @Lf={np.mean([len(w) for w in lf_stems]):.2f}c | @Lz={np.mean([len(w) for w in lz_stems]):.2f}c | Prose={np.mean([len(w) for w in pr_content]):.2f}c")
    print(f"  @Lc S3 Rate: Obs={lc_s3_pct:.1f}% ({len(lc_s3_stems)}/{len(lc_stems)})")
    print(f"    vs Exact-Length-Matched Prose: Exp={exp_pr_mean:.1f}% (boot p={exp_pr_p:.4f})")
    print(f"    vs Exact-Length-Matched @Lf  : Exp={exp_lf_mean:.1f}% (boot p={exp_lf_p:.4f})")
    print(f"  @Lc S3 Anatomy (n={len(lc_s3_stems)}): starts_o={n_starts_o_raw}/{len(lc_s3_stems)} ({100*n_starts_o_raw/len(lc_s3_stems):.1f}%), gallows={n_has_gallows}/{len(lc_s3_stems)}, contains_Top100_substr={n_contains_top100}/{len(lc_s3_stems)} ({100*n_contains_top100/len(lc_s3_stems):.1f}%), 4-char core in Herbal_A={n_4core_in_ha}/{len(lc_s3_stems)}")
    print(f"  @Lc S3 Cross-Repeat: Cross-Folio @Lc={n_cross_folio_lc}/{len(lc_s3_fols)} | Exact in Any Prose={n_in_any_prose}/{len(lc_s3_stems)} | Herbal_A={n_in_herbalA} | Stars={n_in_stars} | @Lf={n_in_lf}")

    res = {
        "experiment": "Exp783_Pharma_Lc_Container_Labels_51pct_S3_Forensic_Audit",
        "mean_stem_len": {
            "Lc": round(float(np.mean([len(w) for w in lc_stems])), 2),
            "Lf": round(float(np.mean([len(w) for w in lf_stems])), 2),
            "Lz": round(float(np.mean([len(w) for w in lz_stems])), 2),
            "Prose": round(float(np.mean([len(w) for w in pr_content])), 2),
        },
        "length_matched_s3_test": {
            "lc_n": len(lc_stems),
            "lc_s3_n": len(lc_s3_stems),
            "lc_s3_pct": round(lc_s3_pct, 1),
            "prose_len_matched_exp_pct": round(exp_pr_mean, 1),
            "prose_len_matched_p": round(exp_pr_p, 4),
            "lf_len_matched_exp_pct": round(exp_lf_mean, 1),
            "lf_len_matched_p": round(exp_lf_p, 4),
        },
        "lc_s3_anatomy": {
            "starts_o_raw_pct": round(100.0 * n_starts_o_raw / max(len(lc_s3_stems), 1), 1),
            "has_gallows_pct": round(100.0 * n_has_gallows / max(len(lc_s3_stems), 1), 1),
            "contains_top100_substr_pct": round(100.0 * n_contains_top100 / max(len(lc_s3_stems), 1), 1),
            "four_char_core_in_herbalA_pct": round(100.0 * n_4core_in_ha / max(len(lc_s3_stems), 1), 1),
            "cross_folio_lc_repeats": n_cross_folio_lc,
            "exact_in_any_prose": n_in_any_prose,
            "exact_in_herbalA": n_in_herbalA,
            "exact_in_stars": n_in_stars,
            "exact_in_lf": n_in_lf,
            "s3_examples": [rw for _, rw, _ in lc_s3_items[:10]],
        },
    }
    out_p = ROOT / "results/exp783_pharma_lc_container_labels_51pct_s3_forensic_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp783()
