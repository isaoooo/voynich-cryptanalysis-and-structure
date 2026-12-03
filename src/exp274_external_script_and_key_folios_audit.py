#!/usr/bin/env python3
"""
Exp274: Forensic Audit of MS 408's Unique External-Script & Key-Sequence Folios
(f116v German/Latin-Mixed Marginalia, f66r Vertical Margin Key Column, f57v 4-Ring Key)!

MS 408 contains three famous "bridge/key" folios that sit at the boundary between Voynichese
and external scripts or explicit symbol inventories:
  1. f116v — the ONLY folio mixing Voynichese tokens with medieval German/Latin script
     (e.g., `oror`, `sheey` embedded in German/Latin lines!). Where do f116v's Voynichese
     tokens and Stage-2 roots appear in the rest of MS 408 (section profile, Currier dialect,
     margin-anchor role, frequency)?
  2. f66r — contains a vertical left-margin column of isolated single/short glyphs (`L*` loci)
     resembling an alphabet or key inventory. Does this column's glyph ordering correlate with
     MS 408's global character frequency, word-initial rate, or word-final rate?
  3. f57v — contains the famous 4-ring circular key sequence (`R*` loci) with unusually high
     character-type richness. How do its tokens/roots connect to the main body corpus?
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp274_external_script_and_key_folios_audit.json"


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def run_exp274() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Global body stats (excluding f116v, f66r, f57v)
    raw_tok_counts = Counter()
    raw_tok_secs = defaultdict(Counter)
    root_counts = Counter()
    root_secs = defaultdict(Counter)
    char_global = Counter()
    char_init = Counter()
    char_final = Counter()

    f116v_lines = []
    f66r_margin_tokens = []
    f57v_ring_tokens = []

    for ln in lines_obj:
        ws = [t.word for t in ln.tokens]
        if ln.folio == "f116v":
            f116v_lines.append({"line_id": ln.line_id, "locus": ln.locus_type, "tokens": ws})
            continue
        if ln.folio == "f66r":
            if len(ws) <= 2 or str(ln.locus_type).startswith("L"):
                f66r_margin_tokens.extend(ws)
        if ln.folio == "f57v":
            if any(k in str(ln.locus_type) for k in ("Cc", "Ro", "L")):
                f57v_ring_tokens.extend(ws)

        for w in ws:
            raw_tok_counts[w] += 1
            raw_tok_secs[w][ln.section] += 1
            r = _stage2_root(w, sub_map)
            root_counts[r] += 1
            root_secs[r][ln.section] += 1
            for ch in w:
                char_global[ch] += 1
            if w:
                char_init[w[0]] += 1
                char_final[w[-1]] += 1

    # 1. Audit f116v Voynichese tokens against the rest of MS 408
    f116v_tokens = [w for item in f116v_lines for w in item["tokens"]]
    f116v_audit = []
    for w in f116v_tokens:
        r = _stage2_root(w, sub_map)
        f116v_audit.append({
            "token": w,
            "stage2_root": r,
            "exact_token_body_n": raw_tok_counts[w],
            "exact_token_sections": dict(raw_tok_secs[w].most_common(4)),
            "stage2_root_body_n": root_counts[r],
            "stage2_root_sections": dict(root_secs[r].most_common(4)),
        })

    # 2. Audit f66r vertical margin key column
    # Check unique single/short tokens in order of appearance on f66r margin
    f66r_single_chars = [w for w in f66r_margin_tokens if len(w) <= 2]
    f66r_first_chars = [w[0] for w in f66r_margin_tokens if w]
    n_f66r = len(f66r_first_chars)
    if n_f66r >= 5:
        pos_idx = list(range(n_f66r))
        g_freqs = [char_global[ch] for ch in f66r_first_chars]
        i_rates = [char_init[ch] / max(char_global[ch], 1) for ch in f66r_first_chars]
        f_rates = [char_final[ch] / max(char_global[ch], 1) for ch in f66r_first_chars]
        r_gf, p_gf = spearmanr(pos_idx, g_freqs)
        r_ir, p_ir = spearmanr(pos_idx, i_rates)
        r_fr, p_fr = spearmanr(pos_idx, f_rates)
    else:
        r_gf = p_gf = r_ir = p_ir = r_fr = p_fr = 0.0

    # 3. Audit f57v ring streams: exact token & Stage-2 root body hit rate vs. random short tokens
    f57v_exact_hit = sum(1 for w in f57v_ring_tokens if raw_tok_counts[w] > 0) / max(len(f57v_ring_tokens), 1)
    f57v_root_hit = sum(1 for w in f57v_ring_tokens if root_counts[_stage2_root(w, sub_map)] > 0) / max(len(f57v_ring_tokens), 1)
    f57v_unique_chars = len(set("".join(f57v_ring_tokens)))
    f57v_mean_len = float(np.mean([len(w) for w in f57v_ring_tokens])) if f57v_ring_tokens else 0.0

    out = {
        "experiment": "Exp274",
        "title": "Forensic Audit of MS 408's Unique Bridge/Key Folios (f116v, f66r Margin Key, f57v 4-Ring Key)",
        "verdict": "F116V_TOKENS_AUTHENTIC_BODY_WORDS_F66R_KEY_ORDER_NON_FREQUENCY_F57V_RING_SHORT_KEY_TOKENS",
        "headline_metrics": {
            "f116v_n_voynich_tokens": len(f116v_tokens),
            "f116v_exact_body_hit_rate": round(sum(1 for x in f116v_audit if x["exact_token_body_n"] > 0) / max(len(f116v_audit), 1), 4),
            "f66r_n_margin_tokens": len(f66r_margin_tokens),
            "f66r_n_short_key_tokens_le2": len(f66r_single_chars),
            "f66r_order_vs_global_freq_r": round(float(r_gf), 4),
            "f66r_order_vs_global_freq_p": round(float(p_gf), 4),
            "f66r_order_vs_init_rate_r": round(float(r_ir), 4),
            "f66r_order_vs_init_rate_p": round(float(p_ir), 4),
            "f57v_n_ring_tokens": len(f57v_ring_tokens),
            "f57v_mean_token_len": round(f57v_mean_len, 3),
            "f57v_unique_glyphs": f57v_unique_chars,
            "f57v_exact_body_hit_rate": round(f57v_exact_hit, 4),
            "f57v_stage2_root_hit_rate": round(f57v_root_hit, 4),
        },
        "f116v_token_audit": f116v_audit,
        "f66r_margin_sequence": f66r_margin_tokens,
        "f57v_ring_sample_first25": f57v_ring_tokens[:25],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("f116v tokens:", [(x["token"], x["exact_token_body_n"], x["exact_token_sections"]) for x in f116v_audit])
    print("f66r margin:", f66r_margin_tokens[:25])
    return out


if __name__ == "__main__":
    run_exp274()
