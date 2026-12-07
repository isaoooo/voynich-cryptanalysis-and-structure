#!/usr/bin/env python3
"""
Exp833 (Solid 1 — Track A): Exhaustive Audit of the Final 29 Unexplained Word
Types (0.18% of Blind Even Prose) vs 3-Part Wheel Compounds & 15c Latin/Italian
=============================================================================
Exp830 showed that a single 1-sheet 108-entry volvelle + 1-edit + 2-part
compound (+1-edit compound) reaches 99.82% of all 16,491 blind Even prose
tokens, leaving ONLY 29 unexplained word types (0.18%).

Here we inspect EVERY SINGLE ONE of those 29 remaining types:
  1. 3-Part Wheel Compound Test: what % split into 3 valid wheel parts
     (a + b + c, pushing 1-sheet wheel reach toward 99.9%+)?
  2. External 15th-Century European Lexicon Confrontation: do ANY of the 29
     types match authentic Medieval Latin (Macer, Celsus, Apicius) or Old
     Italian (Dante Convivio) words (exact or Lev<=1), or are 0/29 European
     loanwords?
  3. Structural Profile: mean word length, p/f gallows share, Line-0 share,
     and codex-wide hapax rate (are they 100% ultra-long decorative hapaxes?).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set


def run_exp833() -> dict:
    print("=== Exp833 (Solid 1 — Track A): Exhaustive Audit of Final 29 Unexplained Types (0.18%) ===")
    r817 = json.loads((ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json").read_text(encoding="utf-8"))
    r830 = json.loads((ROOT / "results/exp830_830exp_milestone_last_1_56pct_residual_and_99pct_closure.json").read_text(encoding="utf-8"))
    bp = r817["concrete_108entry_blueprint"]
    r1, r2, r3 = bp["ring1_18_prefixes"], bp["ring2_72_stems"], bp["ring3_18_suffixes"]
    gen_vocab = {p + st + s for p in r1 for st in r2 for s in r3}
    left_parts = {p + st for p in r1 for st in r2 if len(p + st) >= 2}
    right_parts = {st + s for st in r2 for s in r3 if len(st + s) >= 2}
    all_parts = gen_vocab | left_parts | right_parts
    alpha_str = "".join(sorted({c for w in gen_vocab for c in w}))

    def is_2part(w: str) -> bool:
        for i in range(2, len(w) - 1):
            a, b = w[:i], w[i:]
            if (a in gen_vocab and b in gen_vocab) or (a in left_parts and b in right_parts):
                return True
        return False

    def is_lev1_2part(w: str) -> bool:
        n = len(w)
        for i in range(n):
            if is_2part(w[:i] + w[i + 1:]):
                return True
        for i in range(n):
            pre, post = w[:i], w[i + 1:]
            for c in alpha_str:
                if c != w[i] and is_2part(pre + c + post):
                    return True
        for i in range(n + 1):
            pre, post = w[:i], w[i:]
            for c in alpha_str:
                if is_2part(pre + c + post):
                    return True
        return False

    def is_3part(w: str) -> bool:
        n = len(w)
        for i in range(2, n - 3):
            if w[:i] not in all_parts:
                continue
            for j in range(i + 2, n - 1):
                if w[i:j] in all_parts and w[j:] in all_parts:
                    return True
        return False

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    folios_sorted = sorted({r.folio for r in lines if r.tokens})
    even_folios = {f for i, f in enumerate(folios_sorted) if i % 2 == 1}

    all_counts = Counter()
    even_prose = []
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            is_l0 = r.locus_type.startswith("@P0") or str(r.line_id) == "1"
            for t in r.tokens:
                all_counts[t.word] += 1
                if r.folio in even_folios:
                    even_prose.append((t.word, is_l0))

    # Reconstruct exact 29 unexplained types from Exp830
    out_types = sorted({w for w, _ in even_prose if w not in gen_vocab})
    rem29 = [w for w in out_types if not has_lev1_in_set(w, gen_vocab, alpha_str) and not is_2part(w) and not is_lev1_2part(w)]

    # Load bundled authentic Medieval Latin & Old Italian vocabularies
    euro_vocab = set()
    for sub in ("corpora_compact", "external_benchmarks"):
        d = ROOT / "data" / sub
        if d.is_dir():
            for p in d.rglob("*.txt"):
                for w in re.findall(r"[a-z]+", p.read_text(encoding="utf-8", errors="ignore").lower()):
                    if len(w) >= 4:
                        euro_vocab.add(w)
    euro_alpha = "abcdefghijklmnopqrstuvwxyz"

    n_3part = sum(1 for w in rem29 if is_3part(w))
    exact_euro = [w for w in rem29 if w in euro_vocab]
    lev1_euro = [w for w in rem29 if has_lev1_in_set(w, euro_vocab, euro_alpha)]
    hapax_29 = sum(1 for w in rem29 if all_counts[w] == 1)
    pf_29 = sum(1 for w in rem29 if ("p" in w or "f" in w))
    mean_len = float(np.mean([len(w) for w in rem29])) if rem29 else 0.0

    # Cumulative blind Even coverage including 3-part compounds
    rem29_set = set(rem29)
    n_rem29_tok = sum(1 for w, _ in even_prose if w in rem29_set)
    n_3part_tok = sum(1 for w, _ in even_prose if w in rem29_set and is_3part(w))
    cum_3part_pct = 100.0 * (len(even_prose) - n_rem29_tok + n_3part_tok) / len(even_prose)

    print(f"  Final Unexplained Types: n={len(rem29)} ({n_rem29_tok}/{len(even_prose)} tokens)")
    print(f"  Mean Len={mean_len:.2f}c | Codex Hapax={hapax_29}/{len(rem29)} ({100*hapax_29/max(len(rem29),1):.1f}%) | p/f={pf_29}/{len(rem29)} ({100*pf_29/max(len(rem29),1):.1f}%)")
    print(f"  3-Part Wheel Compounds: {n_3part}/{len(rem29)} ({100*n_3part/max(len(rem29),1):.1f}%) -> Total 1-Wheel Reach = {cum_3part_pct:.2f}%!")
    print(f"  External Latin/Italian Match (V={len(euro_vocab)}): Exact={len(exact_euro)}/{len(rem29)} | Lev<=1={len(lev1_euro)}/{len(rem29)}")
    print(f"  All {len(rem29)} types: {rem29}")

    res = {
        "experiment": "Exp833_Final_29_Unexplained_Types_and_Loanword_Audit",
        "n_types": len(rem29),
        "n_tokens": n_rem29_tok,
        "mean_len": round(mean_len, 2),
        "codex_hapax_n": hapax_29,
        "codex_hapax_pct": round(100.0 * hapax_29 / max(len(rem29), 1), 1),
        "pf_gallows_n": pf_29,
        "pf_gallows_pct": round(100.0 * pf_29 / max(len(rem29), 1), 1),
        "n_3part_wheel_compounds": n_3part,
        "pct_3part_wheel_compounds": round(100.0 * n_3part / max(len(rem29), 1), 1),
        "cumulative_1wheel_reach_pct": round(cum_3part_pct, 2),
        "euro_vocab_size": len(euro_vocab),
        "euro_exact_matches": exact_euro,
        "euro_lev1_matches": lev1_euro,
        "all_29_types": rem29,
    }
    out_p = ROOT / "results/exp833_final_29_unexplained_types_and_loanword_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp833()
