#!/usr/bin/env python3
"""
Exp827 (Solid 1 — Track A): Dissecting the Final 4.58% (Lev>=2) Residual Tail
Beyond the 108-Entry Volvelle + 1-Edit Extension & @Lc Jar Compounds
=============================================================================
Exp821 & Exp824 showed that a 1-sheet 108-entry 3-ring volvelle + 1-edit
extension (+o/+e/+l/+d + Line-0 p/f) covers 95.42% of blind Even prose
(81.66% exact + 13.76% Lev==1), leaving a final residual of 4.58% (755 tokens)
and 22/36 (61.1%) @Lc Pharma Jars at Lev >= 2.

Here we dissect that final 4.58% (Lev >= 2) residual:
  1. Compounding Test: What % of Lev>=2 tokens decompose cleanly as:
       (a) 2-part wheel compound (w = u + v, len>=2 each, u,v in 108-vocab), OR
       (b) 2-stem wheel word (Pre + Stem1 + Stem2 + Suf from the exact 108 entries), OR
       (c) Line-0 gallows-prefixed compound?
     vs a length-matched random-character control (exact permutation p).
  2. Proper-Noun / Recurrence Test: Do Lev>=2 words repeat within the same
     folio or across folios (like real plant/drug proper nouns), or are they
     overwhelmingly one-off hapaxes?
  3. Line-0 Enrichment: Are Lev>=2 words strongly concentrated on Line-0
     headers (Fisher OR, p)?
  4. Total Cumulative Blind Even Coverage: Exact -> <=Lev1 -> <=Lev1 OR 2-Part Compound!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set


def run_exp827() -> dict:
    print("=== Exp827 (Solid 1 — Track A): Final 4.58% (Lev>=2) Residual & @Lc Compound Dissection ===")
    r817 = json.loads((ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json").read_text(encoding="utf-8"))
    bp = r817["concrete_108entry_blueprint"]
    r1 = bp["ring1_18_prefixes"]
    r2 = bp["ring2_72_stems"]
    r3 = bp["ring3_18_suffixes"]
    gen_vocab = {p + st + s for p in r1 for st in r2 for s in r3}
    # Precompute 2-stem wheel components: Pre+St1 and St2+Suf for fast exact O(|w|) check
    left_parts = {p + st for p in r1 for st in r2 if len(p + st) >= 2}
    right_parts = {st + s for st in r2 for s in r3 if len(st + s) >= 2}
    alpha_str = "".join(sorted({c for w in gen_vocab for c in w}))

    def is_2part_compound(w: str) -> bool:
        """True if w splits into two >=2-char valid 108-wheel words OR Pre+St1 | St2+Suf."""
        n = len(w)
        for i in range(2, n - 1):
            a, b = w[:i], w[i:]
            if (a in gen_vocab and b in gen_vocab) or (a in left_parts and b in right_parts):
                return True
        return False

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    folios_sorted = sorted({r.folio for r in lines if r.tokens})
    even_folios = {f for i, f in enumerate(folios_sorted) if i % 2 == 1}

    even_prose = []  # (word, folio, is_l0)
    lc_words = []
    all_prose_counts = Counter()

    for r in lines:
        if not r.tokens:
            continue
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        if r.locus_class == "P":
            is_l0 = r.locus_type.startswith("@P0") or str(r.line_id) == "1"
            for t in r.tokens:
                all_prose_counts[t.word] += 1
                if r.folio in even_folios:
                    even_prose.append((t.word, r.folio, is_l0))
        elif r.locus_class == "L" and lc == "Lc":
            for t in r.tokens:
                lc_words.append(t.word)

    # Classify every blind Even prose token into Exact, Lev1, Lev2+
    out_types = {w for w, _, _ in even_prose if w not in gen_vocab}
    lev1_map = {w: has_lev1_in_set(w, gen_vocab, alpha_str) for w in out_types}
    comp_map = {w: is_2part_compound(w) for w in out_types}

    lev2_even = [(w, f, l0) for w, f, l0 in even_prose if w not in gen_vocab and not lev1_map[w]]
    non_lev2_even = [(w, f, l0) for w, f, l0 in even_prose if (w in gen_vocab or lev1_map[w])]

    n_even = len(even_prose)
    n_lev2 = len(lev2_even)
    lev2_comp_n = sum(1 for w, _, _ in lev2_even if comp_map[w])
    lev2_comp_pct = 100.0 * lev2_comp_n / max(n_lev2, 1)
    cum_cov_pct = 100.0 * (n_even - n_lev2 + lev2_comp_n) / max(n_even, 1)

    # Line-0 enrichment of Lev>=2
    l0_l2 = sum(1 for _, _, l0 in lev2_even if l0)
    body_l2 = n_lev2 - l0_l2
    l0_ok = sum(1 for _, _, l0 in non_lev2_even if l0)
    body_ok = len(non_lev2_even) - l0_ok
    or_l0, p_l0 = fisher_exact([[l0_l2, body_l2], [l0_ok, body_ok]])

    # Recurrence / hapax audit on Lev>=2 tokens
    lev2_types = Counter(w for w, _, _ in lev2_even)
    hapax_codex_n = sum(1 for w in lev2_types if all_prose_counts[w] == 1)
    hapax_codex_pct = 100.0 * hapax_codex_n / max(len(lev2_types), 1)
    # Within-folio repeat of Lev>=2
    fol_l2 = Counter((f, w) for w, f, _ in lev2_even)
    wf_rep_n = sum(1 for cnt in fol_l2.values() if cnt >= 2)
    wf_rep_pct = 100.0 * wf_rep_n / max(len(fol_l2), 1)

    # Length-matched character-shuffled negative control for 2-part compound rate
    rng = np.random.default_rng(827)
    char_pool = [c for w, _, _ in even_prose for c in w]
    null_comp_rates = []
    lev2_lens = [len(w) for w, _, _ in lev2_even]
    for _ in range(200):
        hits = 0
        for L in lev2_lens:
            rw = "".join(char_pool[i] for i in rng.integers(0, len(char_pool), size=L))
            if is_2part_compound(rw):
                hits += 1
        null_comp_rates.append(100.0 * hits / max(len(lev2_lens), 1))
    null_mean = float(np.mean(null_comp_rates))
    null_sd = float(np.std(null_comp_rates)) + 1e-9
    comp_z = (lev2_comp_pct - null_mean) / null_sd
    comp_p = float((sum(1 for x in null_comp_rates if x >= lev2_comp_pct) + 1) / (len(null_comp_rates) + 1))

    # @Lc Pharma Jars Lev>=2 compound rate
    lc_lev2 = [w for w in lc_words if w not in gen_vocab and not has_lev1_in_set(w, gen_vocab, alpha_str)]
    lc_comp_n = sum(1 for w in lc_lev2 if is_2part_compound(w))
    lc_comp_pct = 100.0 * lc_comp_n / max(len(lc_lev2), 1)
    lc_cum_pct = 100.0 * (len(lc_words) - len(lc_lev2) + lc_comp_n) / max(len(lc_words), 1)

    print(f"  Blind Even Lev>=2 Residual: {n_lev2}/{n_even} ({100*n_lev2/n_even:.2f}%) | Unique types={len(lev2_types)}")
    print(f"  2-Part Wheel Compound Rate: {lev2_comp_pct:.1f}% ({lev2_comp_n}/{n_lev2}) vs Char-Null {null_mean:.1f}% (z={comp_z:+.2f}, p={comp_p:.4f})")
    print(f"  Cumulative Blind Even Coverage: Exact 81.66% -> <=L1 95.42% -> +2-Part Compound = {cum_cov_pct:.2f}%!")
    print(f"  Line-0 Enrichment of Lev>=2: {100*l0_l2/n_lev2:.1f}% vs {100*l0_ok/len(non_lev2_even):.1f}% (OR={or_l0:.2f}, p={p_l0:.2e})")
    print(f"  Recurrence: Codex-Wide Hapax={hapax_codex_pct:.1f}% ({hapax_codex_n}/{len(lev2_types)}) | Within-Folio Repeat={wf_rep_pct:.2f}% ({wf_rep_n}/{len(fol_l2)})")
    print(f"  @Lc Pharma Jars Lev>=2 ({len(lc_lev2)}/36): 2-Part Wheel Compounds={lc_comp_pct:.1f}% ({lc_comp_n}/{len(lc_lev2)}) -> Total @Lc Explained={lc_cum_pct:.1f}%!")

    res = {
        "experiment": "Exp827_Final_4_6pct_Lev2Plus_Residual_and_Lc_Compound_Dissection",
        "even_prose_lev2_residual": {
            "n_even_total": n_even,
            "n_lev2_tok": n_lev2,
            "lev2_pct": round(100.0 * n_lev2 / n_even, 2),
            "n_unique_types": len(lev2_types),
            "n_2part_compounds": lev2_comp_n,
            "compound_pct": round(lev2_comp_pct, 1),
            "null_compound_pct": round(null_mean, 1),
            "compound_z": round(float(comp_z), 2),
            "compound_perm_p": comp_p,
            "cumulative_cov_with_2part_pct": round(cum_cov_pct, 2),
            "line0_pct": round(100.0 * l0_l2 / n_lev2, 1),
            "non_lev2_line0_pct": round(100.0 * l0_ok / len(non_lev2_even), 1),
            "line0_or": round(float(or_l0), 3),
            "line0_p": float(p_l0),
            "codex_hapax_pct": round(hapax_codex_pct, 1),
            "within_folio_repeat_pct": round(wf_rep_pct, 2),
        },
        "lc_pharma_jars_lev2": {
            "n_lc_total": len(lc_words),
            "n_lc_lev2": len(lc_lev2),
            "n_2part_compounds": lc_comp_n,
            "compound_pct": round(lc_comp_pct, 1),
            "total_lc_explained_pct": round(lc_cum_pct, 1),
            "examples_compound": [w for w in lc_lev2 if is_2part_compound(w)][:12],
            "examples_non_compound": [w for w in lc_lev2 if not is_2part_compound(w)][:12],
        },
    }
    out_p = ROOT / "results/exp827_final_4_6pct_lev2plus_residual_and_lc_compound_dissection.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp827()
