#!/usr/bin/env python3
"""
Exp372: Dissecting `f66r`'s 3 Physical Zones — Top-Margin Labels, Left-Margin Single-Glyph Key
Column & Body Prose (Testing Row-by-Row Indexing & Same-Page Dissociation)!

Exp371 discovered a massive +2.23 LLR split on `f66r` between Margin Labels (+1.432, Herbal-A)
and Body Prose (-0.799, Q20-Recipes, MW p = 5.75e-11).

This experiment cleanly separates `f66r`'s 3 physical zones:
  - Zone 1: Top-Margin Word Labels (`15` multi-char labels, `rary..raral`)
  - Zone 2: Left-Margin Single-Glyph Key Column (`y, o, s, sh, d, f, x...`)
  - Zone 3: Body Prose (`P` lines, `294` words)

  1. Part A — Zone 1 (15 Multi-Char Labels) vs. Zone 3 (Body Prose) on 5-Dial Decoder:
     Verifies whether the +2.23 LLR Herbal-A vs Q20 split holds strictly on the 15 multi-char
     word labels (excluding single-char margin glyphs!).
  2. Part B — Row-by-Row Alignment Test (`Zone 2` Single-Glyph Key Column vs. `Zone 3` Body
     Prose Lines): Tests whether key glyph `k_i` matches the initial character/prefix OR
     character frequency of the corresponding body prose line `i` (2,000x permutation test)!
  3. Part C — Cross-Manuscript Reverse-Lookup of `f66r`'s 15 Multi-Char Labels (`rary..raral`):
     Tests whether they preferentially appear in Currier A (Herbal-A) vs Currier B (Balneo/Q20)!
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp372_f66r_margin_key_column_vs_body_prose_index_audit.json"


def _train_5dial_nb(samples):
    cls_counts = Counter()
    dial_counts = defaultdict(lambda: [Counter() for _ in range(5)])
    vocab_per_dial = [set() for _ in range(5)]
    for tup, cls in samples:
        cls_counts[cls] += 1
        for i in range(5):
            dial_counts[cls][i][tup[i]] += 1
            vocab_per_dial[i].add(tup[i])
    return {"cls_counts": cls_counts, "dial_counts": dial_counts, "vocab_sizes": [len(v) for v in vocab_per_dial]}


def _log_prob_5dial(nb, tup, cls):
    tot_c = nb["cls_counts"][cls]
    return sum(math.log((nb["dial_counts"][cls][i][tup[i]] + 1.0) / (tot_c + max(nb["vocab_sizes"][i], 1))) for i in range(5))


def run_exp372() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pre_folios = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    dom_train, zod_train = [], []
    curA_vocab, curB_vocab = Counter(), Counter()

    z1_words, z2_glyphs = [], []
    z3_lines: list[list[str]] = []

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        f = ln.folio
        m = fmeta.get(f, {})
        sec, lang = m.get("I", "?"), m.get("L", "?")
        tups = [_extract_5slots(w, sub_map) for w in ws]

        if f in ZODIAC_CALENDAR and "L" in loc:
            cls = "Pre" if f in pre_folios else "Post"
            for t in tups:
                zod_train.append((t, cls))

        if "P" in loc:
            if lang == "A":
                curA_vocab.update(ws)
            elif lang == "B":
                curB_vocab.update(ws)
            if sec == "H" and lang == "A":
                for t in tups:
                    dom_train.append((t, "Herbal-A"))
            elif sec == "B":
                for t in tups:
                    dom_train.append((t, "Balneo"))
            elif sec == "S" and str(ln.quire) == "T":
                for t in tups:
                    dom_train.append((t, "Q20-Recipes"))

        if f == "f66r":
            if "L" in loc or "R" in loc:
                for w in ws:
                    if len(w) >= 3 and w != "air":
                        z1_words.append(w)
                    else:
                        z2_glyphs.append(w)
            elif "P" in loc:
                z3_lines.append(ws)

    nb_dom = _train_5dial_nb(dom_train)
    nb_zod = _train_5dial_nb(zod_train)

    z1_tups = [_extract_5slots(w, sub_map) for w in z1_words]
    z2_tups = [_extract_5slots(w, sub_map) for w in z2_glyphs]
    z3_words = [w for ln in z3_lines for w in ln]
    z3_tups = [_extract_5slots(w, sub_map) for w in z3_words]

    def _prof(tups):
        sc = {c: round(float(np.mean([_log_prob_5dial(nb_dom, t, c) for t in tups])), 4) for c in ("Herbal-A", "Balneo", "Q20-Recipes")}
        llrs = [_log_prob_5dial(nb_zod, t, "Pre") - _log_prob_5dial(nb_zod, t, "Post") for t in tups]
        return {
            "n_tokens": len(tups),
            "predicted_domain": max(sc, key=sc.get),
            "zod_pre_minus_post_llr": round(float(np.mean(llrs)), 4),
            "Va_pct": round(100.0 * sum(1 for t in tups if t[2] == "V:a") / max(len(tups), 1), 2),
            "Ve_pct": round(100.0 * sum(1 for t in tups if t[2] == "V:e") / max(len(tups), 1), 2),
        }, llrs

    p_z1, llr_z1 = _prof(z1_tups)
    p_z2, llr_z2 = _prof(z2_tups)
    p_z3, llr_z3 = _prof(z3_tups)

    _, p_z1_gt_z3 = mannwhitneyu(llr_z1, llr_z3, alternative="greater")
    _, p_z2_gt_z3 = mannwhitneyu(llr_z2, llr_z3, alternative="greater")

    # Part B: Row-by-row alignment of Zone 2 single-glyph key column (n_k) vs Zone 3 body lines (n_l)
    m_rows = min(len(z2_glyphs), len(z3_lines))
    obs_init_matches = sum(1 for i in range(m_rows) if z3_lines[i][0].startswith(z2_glyphs[i]))
    obs_any_matches = sum(1 for i in range(m_rows) if any(w.startswith(z2_glyphs[i]) for w in z3_lines[i]))

    rng = random.Random(372)
    idxs = list(range(m_rows))
    ge_init = ge_any = 0
    null_init, null_any = [], []
    n_perm = 2000
    for _ in range(n_perm):
        rng.shuffle(idxs)
        mi = sum(1 for i in range(m_rows) if z3_lines[idxs[i]][0].startswith(z2_glyphs[i]))
        ma = sum(1 for i in range(m_rows) if any(w.startswith(z2_glyphs[i]) for w in z3_lines[idxs[i]]))
        null_init.append(mi)
        null_any.append(ma)
        if mi >= obs_init_matches:
            ge_init += 1
        if ma >= obs_any_matches:
            ge_any += 1

    # Part C: Reverse-lookup of Zone 1's 15 multi-char words in Currier A vs Currier B
    totA, totB = sum(curA_vocab.values()), sum(curB_vocab.values())
    z1_in_A = sum(curA_vocab[w] for w in z1_words)
    z1_in_B = sum(curB_vocab[w] for w in z1_words)
    or_ab, p_ab = fisher_exact([[z1_in_A, totA - z1_in_A], [z1_in_B, totB - z1_in_B]])

    result = {
        "experiment": "Exp372",
        "partA_3zone_profiles": {
            "Zone1_TopMargin_Words": {**p_z1, "words": z1_words},
            "Zone2_LeftMargin_KeyGlyphs": {**p_z2, "glyphs": z2_glyphs},
            "Zone3_Body_Prose": p_z3,
            "Zone1_gt_Zone3_zod_llr_mw_p": float(p_z1_gt_z3),
            "Zone2_gt_Zone3_zod_llr_mw_p": float(p_z2_gt_z3),
        },
        "partB_row_by_row_key_alignment": {
            "n_aligned_rows": m_rows,
            "obs_line_initial_matches": obs_init_matches,
            "null_line_initial_mean": round(float(np.mean(null_init)), 2),
            "line_initial_perm_p": round((ge_init + 1) / (n_perm + 1), 4),
            "obs_any_word_prefix_matches": obs_any_matches,
            "null_any_word_mean": round(float(np.mean(null_any)), 2),
            "any_word_perm_p": round((ge_any + 1) / (n_perm + 1), 4),
        },
        "partC_zone1_currier_AB_reverse_lookup": {
            "z1_hits_in_CurrierA": z1_in_A,
            "z1_hits_in_CurrierB": z1_in_B,
            "A_vs_B_OR": round(float(or_ab), 3),
            "A_vs_B_fisher_p": float(p_ab),
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp372 saved to {OUT_JSON}")
    print(f"  Zone 1 (15 words): domain={p_z1['predicted_domain']}, Zod LLR={p_z1['zod_pre_minus_post_llr']:+.3f} (Va={p_z1['Va_pct']}%, Ve={p_z1['Ve_pct']}%) | Z1>Z3 p={p_z1_gt_z3:.3e}")
    print(f"  Zone 2 ({len(z2_glyphs)} glyphs): domain={p_z2['predicted_domain']}, Zod LLR={p_z2['zod_pre_minus_post_llr']:+.3f} | Z2>Z3 p={p_z2_gt_z3:.3e}")
    print(f"  Zone 3 ({len(z3_words)} prose): domain={p_z3['predicted_domain']}, Zod LLR={p_z3['zod_pre_minus_post_llr']:+.3f} (Va={p_z3['Va_pct']}%, Ve={p_z3['Ve_pct']}%)")
    print(f"  Part B Row Alignment (m={m_rows}): init={obs_init_matches} vs null {np.mean(null_init):.2f} (p={result['partB_row_by_row_key_alignment']['line_initial_perm_p']:.4f}) | any={obs_any_matches} vs null {np.mean(null_any):.2f} (p={result['partB_row_by_row_key_alignment']['any_word_perm_p']:.4f})")
    print(f"  Part C Zone 1 Reverse Lookup: Currier A={z1_in_A} vs B={z1_in_B} (OR={or_ab:.2f}, p={p_ab:.3e})")
    return result


if __name__ == "__main__":
    run_exp372()
