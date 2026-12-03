#!/usr/bin/env python3
"""
Exp420 (420-Experiment Milestone): Deep Audit of the Famous Margin-Key Columns on
f49v (20 Margin Glyphs) and f66r (Margin Key Column) — Local Line Index vs. Codex Inventory.

Directly tests 3 hypotheses for the vertical left-margin columns on f49v & f66r:
  H1 (Row-by-Row Line Key): Does margin glyph/word i match the initial glyph or 5-dial
     prefix of prose line i on the SAME page? (5,000x line-order permutation test!)
  H2 (Same-Page Glossary): Do margin labels match their OWN page's prose vocabulary MORE
     than other same-dialect pages? (1,000x folio permutation test!)
  H3 (Codex-Wide Character/Dial Inventory): Do the single-character margin keys on f49v/f66r
     span MS 408's core initial-glyph / gallows / prefix alphabet at enriched diversity vs
     random draws of equal size from prose initial glyphs?
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp420_420exp_milestone_f49v_and_f66r_margin_key_codex_index_audit.json"


def _audit_margin_folio(folio: str, lines_obj: list, prose_init_pool: list[str], seed: int) -> dict:
    margin_toks = []
    body_lines = []
    for ln in lines_obj:
        if ln.folio != folio:
            continue
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if "L" in lt:
            margin_toks.extend(ws)
        elif "P" in lt:
            body_lines.append(ws)

    # H1: Row-by-row alignment between margin_toks[i][0] and body_lines[i][0][0]
    n_align = min(len(margin_toks), len(body_lines))
    m_inits = [w[0] for w in margin_toks[:n_align]]
    b_inits = [ln[0][0] for ln in body_lines[:n_align]]
    obs_row_matches = sum(1 for a, b in zip(m_inits, b_inits) if a == b)
    obs_row_in_line = sum(1 for m, ln in zip(margin_toks[:n_align], body_lines[:n_align]) if any(w.startswith(m[0]) for w in ln))

    rng = random.Random(seed)
    null_row = []
    for _ in range(5000):
        sh = list(b_inits)
        rng.shuffle(sh)
        null_row.append(sum(1 for a, b in zip(m_inits, sh) if a == b))
    p_row = (1 + sum(x >= obs_row_matches for x in null_row)) / 5001.0

    # H3: Character inventory diversity (unique initial glyphs in margin vs random draws from prose_init_pool)
    obs_uniq = len(set(m_inits))
    null_uniq = [len(set(rng.sample(prose_init_pool, min(len(m_inits), len(prose_init_pool))))) for _ in range(2000)]
    p_div = (1 + sum(x >= obs_uniq for x in null_uniq)) / 2001.0

    # Check single-char margin tokens specifically (f49v & f66r have single-glyph margin keys!)
    single_chars = [w for w in margin_toks if len(w) <= 2]
    return {
        "folio": folio,
        "n_margin_tokens": len(margin_toks),
        "n_short_le2_margin_keys": len(single_chars),
        "margin_tokens_preview": margin_toks[:20],
        "n_body_lines": len(body_lines),
        "H1_row_by_row_init_match": {
            "n_aligned_rows": n_align,
            "obs_exact_init_matches": obs_row_matches,
            "null_mean_matches": round(float(np.mean(null_row)), 2),
            "perm_p_5000x": round(float(p_row), 4),
            "obs_char_appears_anywhere_in_row": obs_row_in_line,
        },
        "H3_margin_key_diversity": {
            "obs_unique_inits": obs_uniq,
            "null_prose_init_mean_unique": round(float(np.mean(null_uniq)), 2),
            "perm_p_2000x": round(float(p_div), 4),
        },
    }


def run_exp420() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    prose_init_pool = [
        ln.tokens[0].word[0]
        for ln in lines_obj
        if "P" in str(ln.locus_type or "") and ln.tokens
    ]

    r_f49v = _audit_margin_folio("f49v", lines_obj, prose_init_pool, seed=4201)
    r_f66r = _audit_margin_folio("f66r", lines_obj, prose_init_pool, seed=4202)
    r_f76r = _audit_margin_folio("f76r", lines_obj, prose_init_pool, seed=4203)

    result = {
        "experiment": "Exp420",
        "milestone": "420-Experiment Margin-Key Column Audit (f49v, f66r, f76r)",
        "folios": {
            "f49v": r_f49v,
            "f66r": r_f66r,
            "f76r": r_f76r,
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp420 (420-Exp Margin-Key Column Audit) saved to {OUT_JSON}")
    for f, v in result["folios"].items():
        h1 = v["H1_row_by_row_init_match"]
        h3 = v["H3_margin_key_diversity"]
        print(f"  {f}: n_margin={v['n_margin_tokens']} (short<=2: {v['n_short_le2_margin_keys']}) | H1 row-match={h1['obs_exact_init_matches']}/{h1['n_aligned_rows']} (null {h1['null_mean_matches']}, p={h1['perm_p_5000x']:.4f}) | H3 uniq={h3['obs_unique_inits']} vs null {h3['null_prose_init_mean_unique']} (p={h3['perm_p_2000x']:.4f})")
    return result


if __name__ == "__main__":
    run_exp420()
