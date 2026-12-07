#!/usr/bin/env python3
"""
Exp837 (Solid 2 — Track A): Forensic Decomposition of f67r2 (39 Labels) —
The Sole Astronomical Diagram Count Outlier in Exp829 (18/19 = 94.7%)
=============================================================================
Exp829 proved that 18/19 (94.7%, p=0.0001) of MS 408's astronomical diagram
counts across f57v, Astro f67-f70, and Zodiac 12/12 folios hit canonical 15c
European Folding Medical Almanac integers {12, 15, 24, 28, 29, 30, 52} within
+/-1 — with ONLY ONE outlier: f67r2 (39 labels).

Here we decompose f67r2's IVTFF loci by exact locus subtype (@La, @Ls, @Lx,
@Cc, @Cr, etc.) and physical sub-panels to determine what physically produces
the count of 39 on f67r2, and whether its sub-components decompose into
canonical calendrical integers (e.g., 12 sectors + 27/28 labels, or 3x13).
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
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def run_exp837() -> dict:
    print("=== Exp837 (Solid 2 — Track A): Forensic Decomposition of f67r2 (Sole Exp829 Outlier = 39) ===")
    r817 = json.loads((ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json").read_text(encoding="utf-8"))
    bp = r817["concrete_108entry_blueprint"]
    gen_vocab = {p + st + s for p in bp["ring1_18_prefixes"] for st in bp["ring2_72_stems"] for s in bp["ring3_18_suffixes"]}
    alpha_str = "".join(sorted({c for w in gen_vocab for c in w}))

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    subtype_counts = Counter()
    subtype_tokens = Counter()
    f67r2_loci = []
    all_words = []

    for r in lines:
        if r.folio != "f67r2" or not r.tokens:
            continue
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        ws = [t.word for t in r.tokens]
        subtype_counts[f"{r.locus_class}:{lc}"] += 1
        subtype_tokens[f"{r.locus_class}:{lc}"] += len(ws)
        all_words.extend(ws)
        f67r2_loci.append({"line_id": str(r.line_id), "locus_type": r.locus_type, "class": r.locus_class, "n_tok": len(ws), "words": ws})

    print(f"  f67r2 Total Loci: {len(f67r2_loci)} | Total Tokens: {len(all_words)}")
    print("  Breakdown by Locus Class & Subtype:")
    for k, v in sorted(subtype_counts.items()):
        print(f"    {k:12s}: {v:3d} loci ({subtype_tokens[k]:3d} tokens)")

    # Check raw ZL3b-n.txt comments / panel headers on f67r2 for physical diagram structure
    raw_headers = []
    in_f67r2 = False
    for ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("<f67r2>"):
            in_f67r2 = True
            continue
        if in_f67r2 and ln.startswith("<f") and not ln.startswith("<f67r2."):
            break
        if in_f67r2 and (ln.startswith("#") or "<!" in ln):
            raw_headers.append(ln.strip())

    # D1, D2 & 108-wheel coverage on f67r2
    va = sum(1 for w in all_words if classify_d1(w) == "VA")
    ve = sum(1 for w in all_words if classify_d1(w) == "VE")
    ok = sum(1 for w in all_words if w.startswith("ok") and len(w) >= 3)
    ot = sum(1 for w in all_words if w.startswith("ot") and len(w) >= 3)
    ex_n = sum(1 for w in all_words if w in gen_vocab)
    l1_n = sum(1 for w in all_words if w not in gen_vocab and has_lev1_in_set(w, gen_vocab, alpha_str))

    # Count label loci that have 1 word vs multi-word (panel blocks vs single labels!)
    lbl_1w = sum(1 for x in f67r2_loci if x["class"] == "L" and x["n_tok"] == 1)
    lbl_multi = sum(1 for x in f67r2_loci if x["class"] == "L" and x["n_tok"] >= 2)
    print(f"  f67r2 L-class split: 1-word labels = {lbl_1w} | Multi-word loci (>=2w) = {lbl_multi} | Total L = {lbl_1w + lbl_multi}")
    print(f"  f67r2 D1={100*va/max(va+ve,1):.1f}% | D2(ok-)={100*ok/max(ok+ot,1):.1f}% | 108-Wheel Exact={100*ex_n/len(all_words):.1f}% / <=L1={100*(ex_n+l1_n)/len(all_words):.1f}%")
    if raw_headers:
        print(f"  f67r2 IVTFF structural comments ({len(raw_headers)}): {raw_headers[:8]}")

    res = {
        "experiment": "Exp837_Anatomy_of_f67r2_Sole_Astronomical_Count_Outlier_39",
        "n_loci_total": len(f67r2_loci),
        "n_tokens_total": len(all_words),
        "subtype_loci_counts": dict(subtype_counts),
        "subtype_token_counts": dict(subtype_tokens),
        "l_class_1w_vs_multi": {"n_1word_labels": lbl_1w, "n_multiword_loci": lbl_multi},
        "d1_va_pct": round(100.0 * va / max(va + ve, 1), 1),
        "d2_ok_pct": round(100.0 * ok / max(ok + ot, 1), 1),
        "volvelle_exact_pct": round(100.0 * ex_n / max(len(all_words), 1), 1),
        "volvelle_lev1_pct": round(100.0 * (ex_n + l1_n) / max(len(all_words), 1), 1),
        "raw_comments_sample": raw_headers[:12],
    }
    out_p = ROOT / "results/exp837_anatomy_of_f67r2_sole_astronomical_count_outlier_39.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp837()
