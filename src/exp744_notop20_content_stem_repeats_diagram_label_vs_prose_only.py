#!/usr/bin/env python3
"""
Exp744 (Solid 2): Are Repeating Pure Content Stems (NoTop20) Diagram Labels or Prose-Only?
==========================================================================================
Exp740 proved non-Top-20 content stems still repeat on the same line above within-paragraph
shuffle (CurB z=+5.95, CurA z=+4.16 vs Latin Macer z=-5.48). Here we test whether same-line
repeating pure content stems (len>=3, prose_cnt 5..50, not in Top-20) are enriched or
depleted in physical diagram labels (@Lf/@Lc/@Ln/@Lt/@Lz/@Ls) vs frequency-matched non-
repeating content stems, and catalog the Top-10 repeating content stems in CurB & CurA.
"""
import json
import sys
from collections import Counter
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps


def run_exp744() -> dict:
    print("=== Exp744: Are Same-Line Repeating Content Stems (NoTop20) Diagram Labels? ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    prose_cnt = Counter()
    rep_all, rep_B, rep_A = Counter(), Counter(), Counter()
    for _, fol, toks, seps in recs:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) < 5:
            continue
        sts = [ms_split(w)[0] for w in ws[1:-1]]
        prose_cnt.update(sts)
        d = fol_dial.get(fol)
        for st, c in Counter(sts).items():
            if c >= 2:
                rep_all[st] += c - 1
                if d == "B":
                    rep_B[st] += c - 1
                elif d == "A":
                    rep_A[st] += c - 1

    top20 = {w for w, _ in prose_cnt.most_common(20)}
    diag_stems = {
        ms_split(t.word)[0]
        for r in meta_lines
        if any(r.locus_type.endswith(s) for s in ("Lf", "Lc", "Ln", "Lt", "Lz", "Ls"))
        for t in r.tokens
        if len(ms_split(t.word)[0]) >= 3
    }

    # Frequency-matched universe: len>=3, not in Top-20, 5 <= prose_cnt <= 50
    univ = {w for w, c in prose_cnt.items() if w not in top20 and len(w) >= 3 and 5 <= c <= 50}
    rep_u = {w for w in univ if rep_all[w] >= 1}
    nonrep_u = univ - rep_u

    rep_in_diag = sum(1 for w in rep_u if w in diag_stems)
    nonrep_in_diag = sum(1 for w in nonrep_u if w in diag_stems)
    or_d, p_d = fisher_exact([[rep_in_diag, len(rep_u) - rep_in_diag], [nonrep_in_diag, len(nonrep_u) - nonrep_in_diag]])

    # Also check high-repeat (>=2 same-line repeats) vs zero repeats
    rep2_u = {w for w in univ if rep_all[w] >= 2}
    rep2_in_diag = sum(1 for w in rep2_u if w in diag_stems)
    or_d2, p_d2 = fisher_exact([[rep2_in_diag, len(rep2_u) - rep2_in_diag], [nonrep_in_diag, len(nonrep_u) - nonrep_in_diag]])

    top8_B = [{"stem": s, "repeats": c, "in_diagram": bool(s in diag_stems)} for s, c in rep_B.most_common(120) if s not in top20 and len(s) >= 3][:8]
    top8_A = [{"stem": s, "repeats": c, "in_diagram": bool(s in diag_stems)} for s, c in rep_A.most_common(120) if s not in top20 and len(s) >= 3][:8]

    print(
        f"  Univ (5..50, len>=3, n={len(univ)}): Repeating (>=1) in diag={rep_in_diag}/{len(rep_u)} ({100*rep_in_diag/max(len(rep_u),1):.1f}%) "
        f"vs NonRep={nonrep_in_diag}/{len(nonrep_u)} ({100*nonrep_in_diag/max(len(nonrep_u),1):.1f}%) | OR={or_d:.2f}, p={p_d:.4f}"
    )
    print(f"  High-Repeat (>=2) in diag={rep2_in_diag}/{len(rep2_u)} ({100*rep2_in_diag/max(len(rep2_u),1):.1f}%) | OR={or_d2:.2f}, p={p_d2:.4f}")
    print(f"  Top-6 CurB NoTop20 repeating stems: {[(x['stem'], x['repeats'], x['in_diagram']) for x in top8_B[:6]]}")
    print(f"  Top-6 CurA NoTop20 repeating stems: {[(x['stem'], x['repeats'], x['in_diagram']) for x in top8_A[:6]]}")

    out = {
        "experiment": "Exp744_NoTop20_ContentStem_Repeats_DiagramLabel_vs_ProseOnly",
        "n_univ_5_50": len(univ),
        "repeating_ge1_in_diag": rep_in_diag,
        "repeating_ge1_n": len(rep_u),
        "nonrep_in_diag": nonrep_in_diag,
        "nonrep_n": len(nonrep_u),
        "or_ge1_vs_nonrep": round(float(or_d), 3),
        "p_ge1_vs_nonrep": float(p_d),
        "or_ge2_vs_nonrep": round(float(or_d2), 3),
        "p_ge2_vs_nonrep": float(p_d2),
        "top8_curB_notop20": top8_B,
        "top8_curA_notop20": top8_A,
        "summary": {
            "or_ge1": round(float(or_d), 3),
            "p_ge1": float(p_d),
            "or_ge2": round(float(or_d2), 3),
            "p_ge2": float(p_d2),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp744_notop20_content_stem_repeats_diagram_label_vs_prose_only.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp744()
