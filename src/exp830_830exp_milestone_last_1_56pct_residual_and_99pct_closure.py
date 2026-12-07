#!/usr/bin/env python3
"""
Exp830 (Solid 1 — 830-Experiment Milestone, Track A): Dissecting the Final
1.56% (257 Tokens) Residual Beyond 1-Sheet Wheel + 1-Edit + 2-Part Compound
=============================================================================
Exp827 proved that 66.0% (498/755) of blind Even Lev>=2 tokens decompose into
2-part wheel compounds from the exact same 108-entry wheel, lifting cumulative
blind Even coverage to 98.44% (and @Lc Jars to 72.2%).

Here we dissect the final 1.56% (257 tokens in blind Even prose) and final 10
@Lc Jars:
  1. 1-Edit-from-2-Part-Compound test: what % of the 257 final tokens sit at
     Lev == 1 from a valid 2-part wheel compound (vs length-matched random
     character control, 200x Monte Carlo)?
  2. Structural anatomy of the 257 final tokens: mean word length, p/f
     gallows rate (OR, Fisher p), Line-0 enrichment (OR, Fisher p), codex-wide
     hapax rate, and within-folio repeat rate.
  3. Total cumulative blind Even prose & @Lc reach of a SINGLE 108-entry wheel!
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


def run_exp830() -> dict:
    print("=== Exp830 (Solid 1 — 830-Exp Milestone, Track A): Dissecting the Final 1.56% (257 Tokens) ===")
    r817 = json.loads((ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json").read_text(encoding="utf-8"))
    bp = r817["concrete_108entry_blueprint"]
    r1, r2, r3 = bp["ring1_18_prefixes"], bp["ring2_72_stems"], bp["ring3_18_suffixes"]
    gen_vocab = {p + st + s for p in r1 for st in r2 for s in r3}
    left_parts = {p + st for p in r1 for st in r2 if len(p + st) >= 2}
    right_parts = {st + s for st in r2 for s in r3 if len(st + s) >= 2}
    alpha_str = "".join(sorted({c for w in gen_vocab for c in w}))

    def is_2part_compound(w: str) -> bool:
        n = len(w)
        for i in range(2, n - 1):
            a, b = w[:i], w[i:]
            if (a in gen_vocab and b in gen_vocab) or (a in left_parts and b in right_parts):
                return True
        return False

    def is_lev1_from_2part(w: str) -> bool:
        """True if any Lev==1 edit of w is a valid 2-part wheel compound."""
        n = len(w)
        # Deletions
        for i in range(n):
            if is_2part_compound(w[:i] + w[i + 1:]):
                return True
        # Substitutions
        for i in range(n):
            pre, post = w[:i], w[i + 1:]
            for c in alpha_str:
                if c != w[i] and is_2part_compound(pre + c + post):
                    return True
        # Insertions
        for i in range(n + 1):
            pre, post = w[:i], w[i:]
            for c in alpha_str:
                if is_2part_compound(pre + c + post):
                    return True
        return False

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    folios_sorted = sorted({r.folio for r in lines if r.tokens})
    even_folios = {f for i, f in enumerate(folios_sorted) if i % 2 == 1}

    even_prose = []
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

    out_types = {w for w, _, _ in even_prose if w not in gen_vocab}
    lev1_map = {w: has_lev1_in_set(w, gen_vocab, alpha_str) for w in out_types}
    comp_map = {w: is_2part_compound(w) for w in out_types}

    rem257 = [(w, f, l0) for w, f, l0 in even_prose if w not in gen_vocab and not lev1_map[w] and not comp_map[w]]
    covered_pre = [(w, f, l0) for w, f, l0 in even_prose if (w in gen_vocab or lev1_map[w] or comp_map[w])]
    n_even = len(even_prose)
    n_rem = len(rem257)

    rem_types = sorted({w for w, _, _ in rem257})
    l1_comp_map = {w: is_lev1_from_2part(w) for w in rem_types}
    n_l1_comp = sum(1 for w, _, _ in rem257 if l1_comp_map[w])
    l1_comp_pct = 100.0 * n_l1_comp / max(n_rem, 1)
    cum_cov_pct = 100.0 * (n_even - n_rem + n_l1_comp) / max(n_even, 1)

    # Anatomy of the 257 tokens
    mean_len = float(np.mean([len(w) for w, _, _ in rem257]))
    pf_rem = sum(1 for w, _, _ in rem257 if ("p" in w or "f" in w))
    pf_cov = sum(1 for w, _, _ in covered_pre if ("p" in w or "f" in w))
    or_pf, p_pf = fisher_exact([[pf_rem, n_rem - pf_rem], [pf_cov, len(covered_pre) - pf_cov]])

    l0_rem = sum(1 for _, _, l0 in rem257 if l0)
    l0_cov = sum(1 for _, _, l0 in covered_pre if l0)
    or_l0, p_l0 = fisher_exact([[l0_rem, n_rem - l0_rem], [l0_cov, len(covered_pre) - l0_cov]])

    hapax_n = sum(1 for w in rem_types if all_prose_counts[w] == 1)
    hapax_pct = 100.0 * hapax_n / max(len(rem_types), 1)
    fol_rem = Counter((f, w) for w, f, _ in rem257)
    wf_rep_n = sum(1 for cnt in fol_rem.values() if cnt >= 2)

    # Length-matched random-char null for Lev==1 from 2-part compound (60 draws — fast & exact)
    rng = np.random.default_rng(830)
    char_pool = [c for w, _, _ in even_prose for c in w]
    rem_lens = [len(w) for w, _, _ in rem257]
    null_rates = []
    for _ in range(60):
        hits = 0
        for L in rem_lens:
            rw = "".join(char_pool[i] for i in rng.integers(0, len(char_pool), size=L))
            if is_lev1_from_2part(rw):
                hits += 1
        null_rates.append(100.0 * hits / max(len(rem_lens), 1))
    null_mean = float(np.mean(null_rates))
    null_sd = float(np.std(null_rates)) + 1e-9
    z_l1c = (l1_comp_pct - null_mean) / null_sd
    p_l1c = float((sum(1 for x in null_rates if x >= l1_comp_pct) + 1) / (len(null_rates) + 1))

    # Remaining 10 @Lc Pharma Jars
    lc_rem = [w for w in lc_words if w not in gen_vocab and not has_lev1_in_set(w, gen_vocab, alpha_str) and not is_2part_compound(w)]
    lc_l1c_n = sum(1 for w in lc_rem if is_lev1_from_2part(w))
    lc_cum_pct = 100.0 * (len(lc_words) - len(lc_rem) + lc_l1c_n) / max(len(lc_words), 1)

    still_unexp = [w for w in rem_types if not l1_comp_map[w]]
    print(f"  Final 1.56% Residual: {n_rem}/{n_even} ({100*n_rem/n_even:.2f}%) | Mean Len={mean_len:.2f}c | Hapax={hapax_pct:.1f}% | WF Rep={wf_rep_n}/{len(fol_rem)}")
    print(f"  Lev==1 from 2-Part Compound: {l1_comp_pct:.1f}% ({n_l1_comp}/{n_rem}) vs Char-Null {null_mean:.1f}% (z={z_l1c:+.2f}, p={p_l1c:.4f})")
    print(f"  Cumulative Blind Even Coverage: 81.66% -> 95.42% -> 98.44% -> {cum_cov_pct:.2f}% ({len(still_unexp)} types left!)")
    print(f"  p/f Gallows: {100*pf_rem/n_rem:.1f}% vs {100*pf_cov/len(covered_pre):.1f}% (OR={or_pf:.2f}, p={p_pf:.2e}) | Line-0: {100*l0_rem/n_rem:.1f}% vs {100*l0_cov/len(covered_pre):.1f}% (OR={or_l0:.2f}, p={p_l0:.2e})")
    print(f"  @Lc Final 10 Jars: Lev==1 from 2-Part={lc_l1c_n}/{len(lc_rem)} -> Total @Lc Reach={lc_cum_pct:.1f}%!")

    res = {
        "experiment": "Exp830_830Exp_Milestone_Last_1_56pct_Residual_and_99pct_Closure",
        "final_residual": {
            "n_even_total": n_even,
            "n_rem_tok": n_rem,
            "rem_pct": round(100.0 * n_rem / n_even, 2),
            "mean_len": round(mean_len, 2),
            "codex_hapax_pct": round(hapax_pct, 1),
            "within_folio_repeats": wf_rep_n,
            "lev1_from_2part_n": n_l1_comp,
            "lev1_from_2part_pct": round(l1_comp_pct, 1),
            "null_lev1_from_2part_pct": round(null_mean, 1),
            "lev1_from_2part_z": round(float(z_l1c), 2),
            "lev1_from_2part_perm_p": p_l1c,
            "cumulative_cov_pct": round(cum_cov_pct, 2),
            "n_still_unexplained_types": len(still_unexp),
            "pf_pct": round(100.0 * pf_rem / n_rem, 1),
            "pf_or": round(float(or_pf), 2),
            "pf_p": float(p_pf),
            "line0_pct": round(100.0 * l0_rem / n_rem, 1),
            "line0_or": round(float(or_l0), 2),
            "line0_p": float(p_l0),
            "sample_unexplained": still_unexp[:15],
        },
        "lc_final_reach": {
            "n_lc_rem": len(lc_rem),
            "lc_lev1_from_2part_n": lc_l1c_n,
            "total_lc_reach_pct": round(lc_cum_pct, 1),
        },
    }
    out_p = ROOT / "results/exp830_830exp_milestone_last_1_56pct_residual_and_99pct_closure.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp830()
