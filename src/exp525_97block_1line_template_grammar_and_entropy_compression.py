#!/usr/bin/env python3
"""
Exp525: 1-Line Canonical Template Grammar & Entropy Compression of MS 408's
3-Layer Atomic Block System!

Every prose token maps to a compact functional symbol based on its 3-layer
atomic blocks (Exp509/511/513/516):
  E = Early pure root (<0.44)
  M = Mid pure root (0.44-0.56)
  L = Late pure root (>=0.56)
  O = Other / rare block
Collapsing consecutive identical zone symbols into run-length 1-line templates
(e.g., E-M-L, M-L, E-M-E-M-L), we test:
  1. How many canonical 1-line templates cover 50% and 80% of all MS 408 prose lines?
  2. Blind Odd -> Even template frequency replication (Spearman r across Top-50).
  3. Does real MS 408 have significantly LOWER template entropy (tighter 1-line
     syntactic formula) than a 200x within-line shuffled null?
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp525_97block_1line_template_grammar_and_entropy_compression.json"


def _rle_template(seq: list[str]) -> str:
    out = []
    for s in seq:
        if not out or out[-1] != s:
            out.append(s)
    return "-".join(out)


def _entropy(cnt: Counter) -> float:
    tot = max(sum(cnt.values()), 1)
    return float(-sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0))


def run_exp525() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    parsed = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 4:
            continue
        is_odd = (_fnum(ln.folio) % 2 == 1)
        tb = []
        for t in ln.tokens:
            blks = _split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)
            tb.append(blks)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        parsed.append((is_odd, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))

    # Learn Early / Mid / Late root zones STRICTLY on Odd folios!
    odd_pos = defaultdict(list)
    for is_odd, tb in parsed:
        if not is_odd:
            continue
        n = len(tb)
        for j, blks in enumerate(tb):
            cands = [b for b in blks if b in roots68]
            if cands:
                odd_pos[cands[-1]].append(j / (n - 1))
    r_zone = {}
    for r in roots68:
        mp = float(np.mean(odd_pos[r])) if odd_pos[r] else 0.5
        r_zone[r] = "E" if mp < 0.44 else ("L" if mp >= 0.56 else "M")

    # Build zone sequences for all lines (Odd and Blind Even)
    tpl_odd, tpl_even = Counter(), Counter()
    even_seqs = []
    for is_odd, tb in parsed:
        seq = []
        for blks in tb:
            cands = [b for b in blks if b in roots68]
            if cands:
                seq.append(r_zone[cands[-1]])
        if len(seq) < 3:
            continue
        tpl = _rle_template(seq)
        if is_odd:
            tpl_odd[tpl] += 1
        else:
            tpl_even[tpl] += 1
            even_seqs.append(seq)

    # Coverage stats on Blind Even
    n_even = max(sum(tpl_even.values()), 1)
    acc, n50, n80 = 0, 0, 0
    for i, (_, c) in enumerate(tpl_even.most_common(), 1):
        acc += c
        if n50 == 0 and acc >= 0.50 * n_even:
            n50 = i
        if n80 == 0 and acc >= 0.80 * n_even:
            n80 = i

    # Blind Odd -> Even frequency correlation across Top-50 templates
    top50 = [t for t, _ in (tpl_odd + tpl_even).most_common(50)]
    r_oe, p_oe = spearmanr([tpl_odd[t] for t in top50], [tpl_even[t] for t in top50])

    # Within-line shuffled null entropy test on Blind Even (200x)
    real_h = _entropy(tpl_even)
    rng = np.random.default_rng(525)
    null_hs = []
    for _ in range(200):
        nc = Counter()
        for seq in even_seqs:
            arr = list(seq)
            rng.shuffle(arr)
            nc[_rle_template(arr)] += 1
        null_hs.append(_entropy(nc))
    null_h_mean = float(np.mean(null_hs))
    p_ent = float((1 + sum(1 for h in null_hs if h <= real_h)) / (len(null_hs) + 1))

    # Forward monotonic progression check (starts with E or M, ends with M or L vs reverse)
    n_fwd = sum(1 for s in even_seqs if (s[0] == "E" and s[-1] == "L"))
    n_rev = sum(1 for s in even_seqs if (s[0] == "L" and s[-1] == "E"))

    out = {
        "experiment": "Exp525",
        "n_blind_even_lines": n_even,
        "n_unique_even_templates": len(tpl_even),
        "templates_for_50pct_even_lines": n50,
        "templates_for_80pct_even_lines": n80,
        "blind_odd_even_top50_template_r": round(float(r_oe), 4),
        "blind_odd_even_top50_template_p": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
        "blind_even_template_entropy_bits": round(real_h, 4),
        "shuffled_null_entropy_bits": round(null_h_mean, 4),
        "entropy_compression_bits": round(null_h_mean - real_h, 4),
        "entropy_perm_p_200x": round(p_ent, 4),
        "forward_E_to_L_vs_reverse_L_to_E": {
            "n_E_start_L_end": n_fwd,
            "n_L_start_E_end": n_rev,
            "ratio_fwd_over_rev": round(n_fwd / max(n_rev, 1), 2),
        },
        "top10_blind_even_templates": [
            {"template": t, "count": int(c), "pct": round(100.0 * c / n_even, 2)}
            for t, c in tpl_even.most_common(10)
        ],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp525 (1-Line Canonical Template Grammar) saved to {OUT_JSON}")
    print(f"  Blind Even ({n_even} lines): 50% in {n50} templates, 80% in {n80} | Odd->Even r={r_oe:+.4f} (p={p_oe:.3e})")
    print(f"  Entropy: real={real_h:.3f}b vs null={null_h_mean:.3f}b (saved {null_h_mean - real_h:+.3f}b, p={p_ent:.4f}) | E->L / L->E = {n_fwd}/{n_rev} ({out['forward_E_to_L_vs_reverse_L_to_E']['ratio_fwd_over_rev']}x)")
    return out


if __name__ == "__main__":
    run_exp525()
