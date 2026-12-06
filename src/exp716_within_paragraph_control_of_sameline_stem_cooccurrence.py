#!/usr/bin/env python3
"""
Exp716 (Solid 1): Does Exp714's Weak Same-Line Interior Stem Pairing (z = +3.51)
Survive Strictly WITHIN-PARAGRAPH Re-Dealing?
================================================================================
Exp714 showed that MS 408 interior stems co-occur on the same line slightly above
within-folio shuffling (exc = +0.066, z = +3.51, p = 0.0123), 5-13x weaker than Latin.
On multi-paragraph folios (Balneo, Stars/Q20, Herbal-A), paragraph topic shifts alone
can create apparent same-line co-occurrence when shuffled at the folio level.
This experiment pools interior stems strictly WITHIN EACH PARAGRAPH (@P0 boundaries)
and re-deals them into lines of identical lengths (80x).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp714_unordered_same_line_stem_cooccurrence_beyond_folio_bag import same_line_coocc_test


def parse_zl_paragraphs_with_seps(path: Path):
    """Return list of (para_id, folio, tokens, seps) for @P prose lines grouped by @P0 paragraph starts."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    out = []
    cur_folio = None
    para_idx = 0
    for ln in raw.splitlines():
        if not ln.startswith("<f"):
            continue
        m = re.match(r"^<([^>]+)>\s+(.*)$", ln)
        if not m:
            continue
        loc_id, body = m.groups()
        lm = re.search(r"\.[0-9]+,([=@+*]?)P", loc_id)
        if not lm:
            continue
        folio = loc_id.split(".")[0]
        marker = lm.group(1)
        if folio != cur_folio or marker == "@":
            cur_folio = folio
            para_idx += 1
        body = re.sub(r"<[^>]*>", "", body)
        body = re.sub(r"\{[^}]*\}", "", body)
        body = re.sub(r"[!%\[\]\-\s]+", "", body)
        parts = re.split(r"([.,])", body)
        toks, seps = [], []
        for i in range(0, len(parts), 2):
            w = parts[i]
            sep_after = parts[i + 1] if (i + 1 < len(parts)) else None
            if w and w.isalpha() and "?" not in w:
                toks.append(w)
                if sep_after is not None:
                    seps.append(sep_after)
            else:
                if toks and len(seps) == len(toks):
                    seps.pop()
        if len(seps) >= len(toks):
            seps = seps[:max(0, len(toks) - 1)]
        if len(toks) >= 3 and len(seps) == len(toks) - 1:
            out.append((f"{folio}_p{para_idx}", folio, toks, seps))
    return out


def run_exp716() -> dict:
    print("=== Exp716: Within-Paragraph Control of Same-Line Interior Stem Co-Occurrence ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}

    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    by_para_all = defaultdict(list)
    by_para_A = defaultdict(list)
    by_para_B = defaultdict(list)
    for pid, fol, toks, seps in recs:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            st_int = [ms_split(w)[0] for w in ws[1:-1]]
            by_para_all[pid].append(st_int)
            d = fol_dial.get(fol)
            if d == "A":
                by_para_A[pid].append(st_int)
            elif d == "B":
                by_para_B[pid].append(st_int)

    # Keep paragraphs with >= 2 lines so within-paragraph shuffling is meaningful
    p_all = {k: v for k, v in by_para_all.items() if len(v) >= 2}
    p_A = {k: v for k, v in by_para_A.items() if len(v) >= 2}
    p_B = {k: v for k, v in by_para_B.items() if len(v) >= 2}

    r_all = same_line_coocc_test("MS408_WithinPara_All", p_all, n_shuf=80, seed=7161)
    r_A = same_line_coocc_test("MS408_WithinPara_CurA", p_A, n_shuf=80, seed=7162)
    r_B = same_line_coocc_test("MS408_WithinPara_CurB", p_B, n_shuf=80, seed=7163)

    for r in (r_all, r_A, r_B):
        print(f"  {r['name']:22s}: paras={r['n_folios']:3d} obs={r['obs_coocc_score']:.4f} vs para_shuf={r['folio_shuf_mean']:.4f} (exc={r['excess_above_folio_bag']:+.4f}, z={r['perm_z']:+6.2f}, p={r['perm_p']:.4f})")

    out = {
        "experiment": "Exp716_Within_Paragraph_Control_of_SameLine_Stem_Cooccurrence",
        "results": {"All": r_all, "Currier_A": r_A, "Currier_B": r_B},
        "summary": {
            "all_within_para_exc": r_all["excess_above_folio_bag"],
            "all_within_para_z": r_all["perm_z"],
            "all_within_para_p": r_all["perm_p"],
            "curA_within_para_z": r_A["perm_z"],
            "curB_within_para_z": r_B["perm_z"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp716_within_paragraph_control_of_sameline_stem_cooccurrence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp716()
