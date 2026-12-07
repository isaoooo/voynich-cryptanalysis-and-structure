#!/usr/bin/env python3
"""
Exp812 (Solid 1 — Track A): Exact f57v Outer Ring-1 Shared Word Inventory with
f58r/f58v & Codex-Wide Section / Diagram Distribution Audit
==============================================================================
Exp809 pinpointed f57v's Outer Ring 1 (54 tokens, 33 multi-char types) as the
exact driver of the f58r/f58v bridge (WordHit 11.87% vs Q20 6.15%, OR=2.06,
p=2.39e-8; peaking on f58v at 16.35% words / 51.21% stems).

Here we:
  1. Extract the exact inventory of f57v Ring-1 words appearing in f58r/f58v
     and rank them by frequency & enrichment vs Q20 Stars.
  2. Test what % of Ring-1 shared words belong to the Exp810 Dry/Summer
     paradigm (D1 V:a / otV / okV / chV).
  3. Map the exact hit rate of f57v Ring-1 words across ALL 7 prose sections
     and ALL 6 physical diagram label classes (+ Rosettes & Cosmo) to see
     where else in MS 408 f57v Ring 1 concentrates.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4 import classify_va_ve, vowel_neutral_base


def run_exp812() -> dict:
    print("=== Exp812 (Solid 1 — Track A): Exact f57v Ring-1 Shared Words with f58r/v & Codex Map ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    r1_toks = []
    buckets = defaultdict(list)

    for r in lines:
        if not r.tokens:
            continue
        ws = [t.word for t in r.tokens]
        sec = map_section(r.section, r.language)
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)

        if r.folio == "f57v" and r.locus_type in ("@Cc", "+Cc") and int(r.line_id) == 2:
            r1_toks.extend(w for w in ws if len(w) >= 2)
        elif r.folio in ("f58r", "f58v") and r.locus_class == "P":
            buckets["f58rv_Q8_H3"].extend(ws)
        elif r.folio == "fRos" or r.folio.startswith("f85v"):
            buckets["Rosettes_fRos"].extend(ws)
        elif r.locus_class == "P":
            buckets[f"Prose_{sec}"].extend(ws)
        elif r.locus_class == "L" and lc in ("Lf", "Lc", "Lz", "Ls", "Lt", "Ln"):
            buckets[f"Label_{lc}"].extend(ws)

    r1_set = set(r1_toks)
    f58_c = Counter(buckets["f58rv_Q8_H3"])
    q20_c = Counter(buckets["Prose_Stars"])
    n58 = len(buckets["f58rv_Q8_H3"])
    nq20 = len(buckets["Prose_Stars"])

    shared_list = []
    for w in sorted(r1_set):
        c58 = f58_c[w]
        cq = q20_c[w]
        if c58 > 0:
            rate58 = 100.0 * c58 / n58
            rateq = 100.0 * cq / max(nq20, 1)
            or_v, p_v = fisher_exact([[c58, n58 - c58], [cq, nq20 - cq]])
            shared_list.append({
                "word": w,
                "f58rv_cnt": c58,
                "q20_cnt": cq,
                "f58rv_pct": round(rate58, 2),
                "q20_pct": round(rateq, 2),
                "or_vs_q20": round(float(or_v), 2) if or_v != float("inf") else 999.0,
                "p_vs_q20": float(p_v),
                "va_ve": classify_va_ve(w) or "none",
                "base": vowel_neutral_base(w),
            })
    shared_list.sort(key=lambda x: (-x["f58rv_cnt"], x["p_vs_q20"]))

    print(f"  1. Exact f57v Ring-1 Words Attested in f58r/f58v ({len(shared_list)}/{len(r1_set)} R1 types):")
    for x in shared_list[:12]:
        print(
            f"     {x['word']:10s} | f58r/v={x['f58rv_cnt']:2d} ({x['f58rv_pct']:4.2f}%) vs Q20={x['q20_cnt']:3d} "
            f"({x['q20_pct']:4.2f}%) | OR={x['or_vs_q20']:5.2f} (p={x['p_vs_q20']:.2e}) | D1={x['va_ve']:4s} | base={x['base']}"
        )

    # Check D1(V:a) purity of f57v Ring-1 shared tokens in f58r/v
    sh_toks_in_f58 = [w for w in buckets["f58rv_Q8_H3"] if w in r1_set]
    na = sum(1 for w in sh_toks_in_f58 if classify_va_ve(w) == "A")
    ne = sum(1 for w in sh_toks_in_f58 if classify_va_ve(w) == "E")
    va_pct = round(100.0 * na / max(na + ne, 1), 1)
    print(f"  2. D1(V:a) Purity of f57v Ring-1 Shared Tokens in f58r/v: V:a={na}, V:e={ne} ({va_pct:.1f}% V:a!)")

    # 3. Codex-Wide Hit Rate of f57v Ring-1 Words across all sections & labels
    codex_rates = []
    for k, ws in buckets.items():
        if len(ws) < 20:
            continue
        hit = sum(1 for w in ws if w in r1_set)
        codex_rates.append({
            "domain": k,
            "n_tok": len(ws),
            "r1_hits": hit,
            "r1_hit_pct": round(100.0 * hit / len(ws), 2),
        })
    codex_rates.sort(key=lambda x: -x["r1_hit_pct"])
    print("  3. Codex-Wide Ranking of f57v Ring-1 Word Hit Rate:")
    for row in codex_rates:
        print(f"     {row['domain']:18s} (n={row['n_tok']:5d}): {row['r1_hit_pct']:5.2f}% ({row['r1_hits']} hits)")

    res = {
        "experiment": "Exp812_f57v_Ring1_Shared_Words_with_f58rv_and_Codex_Distribution",
        "n_r1_multichar_types": len(r1_set),
        "n_r1_types_in_f58rv": len(shared_list),
        "shared_words_ranked": shared_list,
        "shared_tokens_va_purity": {"na": na, "ne": ne, "va_pct": va_pct},
        "codex_wide_r1_ranking": codex_rates,
    }
    out_p = ROOT / "results/exp812_f57v_ring1_shared_words_with_f58rv_and_codex_distribution.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp812()
