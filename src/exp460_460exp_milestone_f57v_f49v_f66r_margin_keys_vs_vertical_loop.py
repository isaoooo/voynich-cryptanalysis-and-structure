#!/usr/bin/env python3
"""
Exp460 (460-Experiment Milestone): Physical Comparison of MS 408's Margin/Wheel Key
Folios (f49v, f66r, f57v) vs. Herbal-A's Left-Margin Vertical Prefix Loop!

Tests directly from data/ZL3b-n.txt:
  1. f49v left-margin single-glyph key column (*L0/@L0):
     - Does f49v's margin key column obey vertical anti-repetition?
     - Does each margin glyph on f49v correlate with the immediately adjacent =P0 line's w0?
  2. f66r left-margin key column (single-glyph + multi-glyph L0 labels):
     - Vertical anti-repetition rate of f66r's margin column.
  3. f57v 4-ring circular dial (@Cc/+Cc rings):
     - Does f57v's ring sequence obey anti-repetition?
     - Mapping ring/margin glyph initials (o, q, c, s, d) to CORE5 prefixes, does
       f57v / f49v / f66r transition order correlate with Herbal-A's vertical w0 matrix
       or its directed P:o -> P:qo -> P:ch -> P:o loop?
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp460_460exp_milestone_f57v_f49v_f66r_margin_keys_vs_vertical_loop.json"
CORE5_INIT = {"o": "P:o", "q": "P:qo", "c": "P:ch", "s": "P:sh", "d": "P:d"}
CORE5 = ["P:o", "P:ch", "P:sh", "P:d", "P:qo"]


def _seq_antirepeat(seq: list[str], seed: int, circular: bool = False) -> dict:
    if len(seq) < 3:
        return {"n_tokens": len(seq), "obs_pct": 0.0, "null_pct": 0.0, "ratio": 0.0, "perm_p_lt": 1.0}

    def _rate(s):
        n = len(s) if circular else len(s) - 1
        hits = sum(1 for i in range(n) if s[i] == s[(i + 1) % len(s)])
        return hits / max(n, 1)

    obs = _rate(seq)
    rng = random.Random(seed)
    nulls = []
    for _ in range(1000):
        s2 = list(seq)
        rng.shuffle(s2)
        nulls.append(_rate(s2))
    nm = float(np.mean(nulls))
    p_lt = (1 + sum(x <= obs + 1e-12 for x in nulls)) / 1001.0
    return {
        "n_tokens": len(seq),
        "n_unique": len(set(seq)),
        "obs_pct": round(obs * 100.0, 2),
        "null_pct": round(nm * 100.0, 2),
        "ratio": round(obs / max(nm, 1e-9), 3),
        "perm_p_lt": round(float(p_lt), 4),
    }


def run_exp460() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Extract f49v margin chars & paired adjacent P lines
    f49v_lines = [ln for ln in lines_obj if ln.folio == "f49v"]
    f49v_margin = []
    f49v_pairs = []  # (margin_char, adj_w0_first_char, adj_w0_prefix)
    for i, ln in enumerate(f49v_lines):
        if ln.locus_class == "L" and len(ln.tokens) == 1:
            mc = ln.tokens[0].word
            f49v_margin.append(mc)
            if i + 1 < len(f49v_lines) and f49v_lines[i + 1].locus_class == "P" and f49v_lines[i + 1].tokens:
                w0 = f49v_lines[i + 1].tokens[0].word
                f49v_pairs.append((mc, w0[0], _extract_5slots(w0, sub_map)[0]))

    # f49v margin-to-adjacent-w0 match test (does margin char == w0 first char?)
    f49v_exact_match = sum(1 for mc, c0, _ in f49v_pairs if mc == c0)
    rng49 = random.Random(4601)
    null_49_matches = []
    mcs = [x[0] for x in f49v_pairs]
    c0s = [x[1] for x in f49v_pairs]
    for _ in range(1000):
        c2 = list(c0s)
        rng49.shuffle(c2)
        null_49_matches.append(sum(1 for a, b in zip(mcs, c2) if a == b))
    p_49_match = (1 + sum(x >= f49v_exact_match for x in null_49_matches)) / 1001.0

    # Extract f66r L0 column (all L tokens and single-char L tokens)
    f66r_L_all = [ln.tokens[0].word for ln in lines_obj if ln.folio == "f66r" and ln.locus_class == "L" and ln.tokens]
    f66r_L_first_chars = [w[0] for w in f66r_L_all]
    f66r_L_single = [w for w in f66r_L_all if len(w) == 1]

    # Extract f57v circular rings (locus_class == "C")
    f57v_rings = []
    for ln in lines_obj:
        if ln.folio == "f57v" and ln.locus_class == "C":
            toks = [t.word for t in ln.tokens]
            if len(toks) >= 8:
                f57v_rings.append(toks)
    f57v_ring_first_chars = [[w[0] for w in ring] for ring in f57v_rings]

    # Build Herbal-A vertical w0 20-cell off-diagonal transition vector
    ha_f = defaultdict(list)
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            ha_f[ln.folio].append(_extract_5slots(ws[0], sub_map)[0])

    ha_trans = Counter()
    for g in ha_f.values():
        for i in range(len(g) - 1):
            a, b = g[i], g[i + 1]
            if a in CORE5 and b in CORE5 and a != b:
                ha_trans[(a, b)] += 1

    # Compare f49v, f66r, f57v projected onto CORE5_INIT against Herbal-A vertical matrix
    def _proj_compare(name: str, seqs: list[list[str]], circular: bool) -> dict:
        tr = Counter()
        for s in seqs:
            proj = [CORE5_INIT[c] for c in s if c in CORE5_INIT]
            n = len(proj) if circular else len(proj) - 1
            for i in range(max(n, 0)):
                a, b = proj[i], proj[(i + 1) % len(proj)]
                if a != b:
                    tr[(a, b)] += 1
        off_keys = [(a, b) for a in CORE5 for b in CORE5 if a != b]
        v_ha = [ha_trans[k] for k in off_keys]
        v_key = [tr[k] for k in off_keys]
        if sum(v_key) < 3:
            r_val, p_val = 0.0, 1.0
        else:
            r_val, p_val = spearmanr(v_ha, v_key)
            if np.isnan(r_val):
                r_val, p_val = 0.0, 1.0
        # Check loop edges o->qo, qo->ch, ch->o
        loop_fwd = tr[("P:o", "P:qo")] + tr[("P:qo", "P:ch")] + tr[("P:ch", "P:o")]
        loop_rev = tr[("P:qo", "P:o")] + tr[("P:ch", "P:qo")] + tr[("P:o", "P:ch")]
        return {
            "n_core5_offdiag_transitions": int(sum(v_key)),
            "spearman_r_vs_herbalA_20cell": round(float(r_val), 4),
            "p_value": round(float(p_val), 4),
            "loop_o_qo_ch_fwd_vs_rev": f"{loop_fwd} vs {loop_rev}",
        }

    result = {
        "experiment": "Exp460",
        "f49v_margin_key_column": {
            "sequence": f49v_margin,
            "antirepeat_test": _seq_antirepeat(f49v_margin, seed=4602, circular=False),
            "margin_to_adj_P0_w0_match": {
                "n_pairs": len(f49v_pairs),
                "obs_exact_first_char_matches": f49v_exact_match,
                "null_mean_matches": round(float(np.mean(null_49_matches)), 2),
                "perm_p_gt": round(float(p_49_match), 4),
            },
            "vs_herbalA_vertical_loop": _proj_compare("f49v", [f49v_margin], circular=False),
        },
        "f66r_margin_key_column": {
            "n_all_L": len(f66r_L_all),
            "n_single_char_L": len(f66r_L_single),
            "single_char_sequence": f66r_L_single,
            "all_L_first_char_antirepeat": _seq_antirepeat(f66r_L_first_chars, seed=4603, circular=False),
            "single_char_antirepeat": _seq_antirepeat(f66r_L_single, seed=4604, circular=False),
            "vs_herbalA_vertical_loop": _proj_compare("f66r", [f66r_L_first_chars], circular=False),
        },
        "f57v_4ring_wheel": {
            "n_rings": len(f57v_rings),
            "ring_lengths": [len(r) for r in f57v_rings],
            "per_ring_first_char_antirepeat": [
                _seq_antirepeat(rc, seed=4610 + idx, circular=True)
                for idx, rc in enumerate(f57v_ring_first_chars)
            ],
            "vs_herbalA_vertical_loop": _proj_compare("f57v", f57v_ring_first_chars, circular=True),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp460 (460-Exp Milestone: f49v, f66r, f57v Keys vs Herbal-A Vertical Loop) saved to {OUT_JSON}")
    f49 = result["f49v_margin_key_column"]
    print(f"  f49v margin (n={len(f49v_margin)}): antirepeat={f49['antirepeat_test']['obs_pct']}% vs {f49['antirepeat_test']['null_pct']}% (ratio={f49['antirepeat_test']['ratio']}x, p={f49['antirepeat_test']['perm_p_lt']}) | adj_w0 match={f49['margin_to_adj_P0_w0_match']['obs_exact_first_char_matches']}/{f49['margin_to_adj_P0_w0_match']['n_pairs']} (p={f49['margin_to_adj_P0_w0_match']['perm_p_gt']})")
    f66 = result["f66r_margin_key_column"]
    print(f"  f66r margin (n_all={f66['n_all_L']}, n_1ch={f66['n_single_char_L']}): all_L antirepeat={f66['all_L_first_char_antirepeat']['obs_pct']}% vs {f66['all_L_first_char_antirepeat']['null_pct']}% ({f66['all_L_first_char_antirepeat']['ratio']}x, p={f66['all_L_first_char_antirepeat']['perm_p_lt']}) | vs Herbal-A r={f66['vs_herbalA_vertical_loop']['spearman_r_vs_herbalA_20cell']:+.4f} (p={f66['vs_herbalA_vertical_loop']['p_value']})")
    f57 = result["f57v_4ring_wheel"]
    print(f"  f57v 4-ring (lens={f57['ring_lengths']}): vs Herbal-A r={f57['vs_herbalA_vertical_loop']['spearman_r_vs_herbalA_20cell']:+.4f} (p={f57['vs_herbalA_vertical_loop']['p_value']}) | loop fwd vs rev={f57['vs_herbalA_vertical_loop']['loop_o_qo_ch_fwd_vs_rev']}")
    for idx, rr in enumerate(f57["per_ring_first_char_antirepeat"]):
        print(f"    Ring {idx+1} (n={rr['n_tokens']}): {rr['obs_pct']}% vs {rr['null_pct']}% ({rr['ratio']}x, p={rr['perm_p_lt']})")
    return result


if __name__ == "__main__":
    run_exp460()
