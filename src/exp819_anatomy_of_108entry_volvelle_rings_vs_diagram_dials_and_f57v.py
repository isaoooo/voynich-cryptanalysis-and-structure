#!/usr/bin/env python3
"""
Exp819 (Solid 2 — Track A): Direct Anatomy of Exp817's Unsupervised 108-Entry
3-Ring Morpheme Volvelle vs Physical Diagram Dials & f57v
=============================================================================
Exp817 extracted a 100% unsupervised 1-sheet 108-entry 3-ring morpheme volvelle
(Ring 1: 18 Prefixes, Ring 2: 72 Stems, Ring 3: 18 Suffixes) strictly from Odd
MS 408 folios, covering 81.03% of blind Even prose and winning 5/5 non-trivial
exact lengths (L=4..8) on zero-shot OOV combinatorial recall.

Here we inspect the ACTUAL 108 entries of those 3 rings to answer:
  1. Ring 1 (18 Prefixes): Do the unsupervised 18 prefixes automatically recover
     MS 408's 5 major thematic diagram prefixes (ot-, ok-, ch-, sh-, qo-)?
  2. Ring 3 (18 Suffixes): Do the unsupervised 18 suffixes automatically recover
     the Solstice D1(V:a vs V:e) and W_last (-y/-m/-r/-l) dials?
  3. Physical Diagram Channel Coverage: What % of f57v Outer Ring 1 (54 tokens),
     Zodiac @Lz, Stars @Ls, Pharma @Lf/@Lc, and Balneo @Lt/@Ln are generated
     directly by this single Odd-prose-trained 108-entry 3-ring volvelle?
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def run_exp819() -> dict:
    print("=== Exp819 (Solid 2 — Track A): Anatomy of 108-Entry Volvelle Rings vs Diagram Dials & f57v ===")
    r817 = json.loads((ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json").read_text(encoding="utf-8"))
    bp = r817["concrete_108entry_blueprint"]
    r1 = bp["ring1_18_prefixes"]
    r2 = bp["ring2_72_stems"]
    r3 = bp["ring3_18_suffixes"]

    gen_vocab = {p + st + s for p in r1 for st in r2 for s in r3}

    print(f"  Ring 1 (18 Prefixes): {r1}")
    print(f"  Ring 3 (18 Suffixes): {r3}")
    print(f"  Ring 2 (Top 20 of 72 Stems): {r2[:20]}")

    # Check recovery of canonical Track A thematic dials in Ring 1 & Ring 3
    pref5 = ("ot", "ok", "ch", "sh", "qo")
    pref5_in_r1 = [p for p in pref5 if p in r1]
    va_sufs = [s for s in r3 if s in ("al", "ar", "aiin", "ain", "iin", "in")]
    ve_sufs = [s for s in r3 if s in ("edy", "eedy", "ey", "dy", "y")]
    print(f"  Dial Recovery: 5 Thematic Prefixes in Ring 1 = {len(pref5_in_r1)}/5 ({pref5_in_r1})")
    print(f"                 Ring 3 V:a/Nasal suffixes = {va_sufs} | V:e/Pred suffixes = {ve_sufs}")

    # Test coverage of physical diagram channels (ZERO diagram tokens were used in Odd prose training!)
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    channels = defaultdict(list)
    for r in lines:
        if not r.tokens:
            continue
        ws = [t.word for t in r.tokens]
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        if r.folio == "f57v" and r.locus_type in ("@Cc", "+Cc") and int(r.line_id) == 2:
            channels["f57v_Ring1_54"].extend(w for w in ws if len(w) >= 2)
        elif r.folio in ("f58r", "f58v") and r.locus_class == "P":
            channels["f58rv_Q8_H3"].extend(ws)
        elif r.locus_class == "L" and lc in ("Lc", "Lf", "Lz", "Ls", "Lt", "Ln"):
            channels[f"Label_{lc}"].extend(ws)
        elif r.locus_type.endswith("Cc"):
            channels["Zodiac_Rings_Cc"].extend(ws)

    cov_res = {}
    print("  Zero-Shot Physical Diagram Coverage by Odd-Prose 108-Entry Volvelle:")
    for ch in ("f57v_Ring1_54", "f58rv_Q8_H3", "Zodiac_Rings_Cc", "Label_Lz", "Label_Ls", "Label_Lf", "Label_Lc", "Label_Lt", "Label_Ln"):
        ws = channels[ch]
        hits = sum(1 for w in ws if w in gen_vocab)
        pct = round(100.0 * hits / max(len(ws), 1), 1)
        cov_res[ch] = {"n_tok": len(ws), "hits": hits, "cov_pct": pct}
        print(f"     {ch:16s} (n={len(ws):4d}): {pct:5.1f}% ({hits}/{len(ws)})")

    res = {
        "experiment": "Exp819_Anatomy_of_108Entry_Volvelle_Rings_vs_Diagram_Dials_and_f57v",
        "ring1_18_prefixes": r1,
        "ring3_18_suffixes": r3,
        "ring2_top20_stems": r2[:20],
        "dial_recovery": {
            "thematic_pref5_in_r1": pref5_in_r1,
            "n_pref5_recovered": len(pref5_in_r1),
            "r3_va_nasal_sufs": va_sufs,
            "r3_ve_pred_sufs": ve_sufs,
        },
        "zero_shot_diagram_coverage": cov_res,
    }
    out_p = ROOT / "results/exp819_anatomy_of_108entry_volvelle_rings_vs_diagram_dials_and_f57v.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp819()
