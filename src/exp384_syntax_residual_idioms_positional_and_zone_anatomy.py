#!/usr/bin/env python3
"""
Exp384: Positional Locking, Line-Wrap Cohesion & Label-Linkage Anatomy of the
65 Syntax-Residual 5-Dial Idioms (Strict Odd -> Even Blind Validation).

Takes the 65 Odd-discovered syntax-residual 5-dial idioms from Exp383 and tests
strictly BLIND on held-out Even folios:
  1. Line-Wrap Split Resistance: Do these 65 idioms occur significantly more often
     WITHIN lines than ACROSS mid-paragraph line wraps (Fisher exact test)?
  2. Positional Locking (Odd -> Even): Does each idiom's mean relative line position
     in Odd folios replicate blind in Even folios (Spearman r)?
  3. Label (@L) Constituent Composition: Do idioms disproportionately pair a Label-type
     5-dial word (appearing in @L) with a Prose-only 5-dial word?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp383_syntax_controlled_high_pmi_5dial_phrase_and_idiom_atlas import _compute_syntax_residual_stats

OUT_JSON = ROOT / "results" / "exp384_syntax_residual_idioms_positional_and_zone_anatomy.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp384() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect label 5-tuples (@L) and prose lines by folio
    label_tups = Counter()
    odd_bg = []
    odd_pos = defaultdict(list)
    even_pos = defaultdict(list)
    even_inline_bg = Counter()
    even_wrap_bg = Counter()
    n_even_inline = 0
    n_even_wrap = 0

    prev_folio = None
    prev_last_tup = None

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        tups = [_extract_5slots(w, sub_map) for w in ws]
        if "L" in lt:
            for t in tups:
                label_tups[t] += 1
            continue
        if "P" not in lt:
            continue
        is_odd = (_fnum(ln.folio) % 2 == 1)
        nw = len(tups)

        # Mid-paragraph line-wrap bigram on Even folios
        if (not is_odd) and (ln.folio == prev_folio) and (not ln.is_para_start_line) and prev_last_tup is not None:
            even_wrap_bg[(prev_last_tup, tups[0])] += 1
            n_even_wrap += 1

        for i in range(nw - 1):
            pair = (tups[i], tups[i + 1])
            rel_p = i / max(nw - 2, 1) if nw > 2 else 0.5
            if is_odd:
                odd_bg.append(pair)
                odd_pos[pair].append(rel_p)
            else:
                even_inline_bg[pair] += 1
                n_even_inline += 1
                even_pos[pair].append(rel_p)

        prev_folio = ln.folio
        prev_last_tup = tups[-1]

    # Re-discover the exact 65 Odd-only syntax-residual idioms (cnt_odd >= 5, PMI >= +1.5b)
    _, c_odd, exp_odd = _compute_syntax_residual_stats(odd_bg)
    idiom_set = set()
    for pair, cnt_o in c_odd.items():
        if cnt_o >= 5:
            eo = max(exp_odd(*pair), 1e-9)
            if np.log2(cnt_o / eo) >= 1.5:
                idiom_set.add(pair)

    # Part A: Blind Even Line-Wrap Split Resistance (Fisher exact test)
    in_hits = sum(even_inline_bg[p] for p in idiom_set)
    wrap_hits = sum(even_wrap_bg[p] for p in idiom_set)
    in_rate = in_hits / max(n_even_inline, 1)
    wrap_rate = wrap_hits / max(n_even_wrap, 1)
    or_wrap, p_wrap = fisher_exact(
        [[in_hits, n_even_inline - in_hits], [wrap_hits, n_even_wrap - wrap_hits]],
        alternative="greater",
    )

    # Part B: Blind Odd -> Even Positional Locking Replication
    pos_o, pos_e = [], []
    idiom_profiles = []
    for p in sorted(idiom_set, key=lambda x: -even_inline_bg[x]):
        if len(even_pos[p]) >= 3:
            mo = float(np.mean(odd_pos[p]))
            me = float(np.mean(even_pos[p]))
            pos_o.append(mo)
            pos_e.append(me)
            idiom_profiles.append({
                "tup1": "|".join(p[0]),
                "tup2": "|".join(p[1]),
                "even_inline_cnt": int(even_inline_bg[p]),
                "even_wrap_cnt": int(even_wrap_bg[p]),
                "odd_mean_rel_pos": round(mo, 3),
                "even_mean_rel_pos": round(me, 3),
                "w1_in_labels": label_tups[p[0]] > 0,
                "w2_in_labels": label_tups[p[1]] > 0,
            })

    r_pos, p_pos = spearmanr(pos_o, pos_e) if len(pos_o) >= 5 else (0.0, 1.0)

    # Part C: Label Constituent Composition across all 65 idioms
    n_both_lbl = sum(1 for p in idiom_set if label_tups[p[0]] > 0 and label_tups[p[1]] > 0)
    n_w1_only = sum(1 for p in idiom_set if label_tups[p[0]] > 0 and label_tups[p[1]] == 0)
    n_w2_only = sum(1 for p in idiom_set if label_tups[p[0]] == 0 and label_tups[p[1]] > 0)
    n_neither = sum(1 for p in idiom_set if label_tups[p[0]] == 0 and label_tups[p[1]] == 0)

    result = {
        "experiment": "Exp384",
        "n_odd_idioms": len(idiom_set),
        "partA_blind_even_line_wrap_cohesion": {
            "even_inline_hits": int(in_hits),
            "even_inline_total": int(n_even_inline),
            "even_inline_rate_pct": round(in_rate * 100.0, 3),
            "even_wrap_hits": int(wrap_hits),
            "even_wrap_total": int(n_even_wrap),
            "even_wrap_rate_pct": round(wrap_rate * 100.0, 3),
            "inline_vs_wrap_OR": round(float(or_wrap), 3),
            "fisher_p_greater": float(p_wrap),
        },
        "partB_blind_odd_even_positional_locking": {
            "n_idioms_ge3_in_even": len(pos_o),
            "spearman_r": round(float(r_pos), 4),
            "spearman_p": float(p_pos),
        },
        "partC_label_constituent_composition": {
            "both_in_labels": n_both_lbl,
            "w1_only_in_labels": n_w1_only,
            "w2_only_in_labels": n_w2_only,
            "neither_in_labels": n_neither,
        },
        "top_15_blind_even_idioms": idiom_profiles[:15],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp384 saved to {OUT_JSON} (n_idioms={len(idiom_set)})")
    print(f"  Part A Blind Even Line-Wrap Cohesion: Inline={in_hits}/{n_even_inline} ({in_rate*100:.2f}%) vs "
          f"Wrap={wrap_hits}/{n_even_wrap} ({wrap_rate*100:.2f}%), OR={or_wrap:.2f}x (p={p_wrap:.3e})")
    print(f"  Part B Blind Odd->Even Positional Locking (n={len(pos_o)}): r={r_pos:+.4f} (p={p_pos:.3e})")
    print(f"  Part C Label Composition: Both={n_both_lbl}, W1_only={n_w1_only}, W2_only={n_w2_only}, Neither={n_neither}")
    return result


if __name__ == "__main__":
    run_exp384()
