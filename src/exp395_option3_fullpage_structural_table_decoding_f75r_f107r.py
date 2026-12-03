#!/usr/bin/env python3
"""
Exp395 (Option 3): Full-Page Operational Data-Table Decoding of Real Folios f75r (Balneo)
and f107r (Q20 Starred Recipes) — Leave-One-Folio-Out Blind Line-Slot Order & Template Audit.

Instead of forcing a 1-to-1 natural-language translation, decodes EVERY token and EVERY line
of two complete flagship folios — f75r (Balneological) and f107r (Quire 20 Starred Recipes) —
as an operational 5-dial data-table record trained STRICTLY on all OTHER folios (100% blind!):
  1. Predicts each token's expected relative line-slot coordinate strictly from its 5-dial
     tuple trained on all other folios (zero f75r/f107r leakage!) and tests blind monotonicity
     against actual physical word position on the page (Spearman r, p-value!).
  2. Assigns each token a verified operational role tag:
     [PARA_OPEN / LINE_OPEN / ENTITY_O / PROC_QO / CORE_CH / STATE_EDY / CLOSER_M / MOD]
  3. Outputs a complete line-by-line operational table gloss of the first 10 lines of f75r
     and f107r!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp395_option3_fullpage_structural_table_decoding_f75r_f107r.json"


def _op_tag(tup: tuple[str, str, str, str, str]) -> str:
    P, G, V, RF, S = tup
    if P in ("P:p", "P:f", "P:t", "P:k"):
        return f"OPEN[{P[2:]}]"
    if S in ("S:m", "S:am"):
        return f"CLOSE[{S[2:]}]"
    if P == "P:qo":
        return f"PROC[qo/{S[2:]}]"
    if P == "P:o":
        return f"ENT[o/{V[2:]}]"
    if P in ("P:ch", "P:sh"):
        return f"ACT[{P[2:]}/{S[2:]}]"
    if P in ("P:y", "P:d"):
        return f"HEAD[{P[2:]}/{V[2:]}]"
    return f"ITEM[{V[2:]}/{S[2:]}]"


def _decode_folio_blind(lines_obj, sub_map, target_folio: str) -> dict:
    # Train expected relative line position strictly on all OTHER prose folios
    tup_pos_sum = Counter()
    tup_cnt = Counter()
    dial_pos_sum = [Counter() for _ in range(5)]
    dial_cnt = [Counter() for _ in range(5)]
    target_lines = []

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        tups = [_extract_5slots(w, sub_map) for w in ws]
        if ln.folio == target_folio:
            target_lines.append((ln.line_id, bool(ln.is_para_start_line), ws, tups))
            continue
        nw = len(tups)
        for i, tup in enumerate(tups):
            rp = i / max(nw - 1, 1) if nw > 1 else 0.5
            tup_pos_sum[tup] += rp
            tup_cnt[tup] += 1
            for d in range(5):
                dial_pos_sum[d][tup[d]] += rp
                dial_cnt[d][tup[d]] += 1

    # Predict expected relative line position on target_folio strictly BLIND!
    actual_pos, pred_pos = [], []
    line_glosses = []
    role_counts = Counter()

    for lid, is_p0, ws, tups in target_lines:
        nw = len(tups)
        row_tags = []
        for i, (w, tup) in enumerate(zip(ws, tups)):
            rp = i / max(nw - 1, 1) if nw > 1 else 0.5
            # Backoff to mean of 5 dial positions if tuple is rare/unseen
            d_mean = float(np.mean([dial_pos_sum[d][tup[d]] / max(dial_cnt[d][tup[d]], 1) for d in range(5)]))
            pred = (tup_pos_sum[tup] + 3.0 * d_mean) / (tup_cnt[tup] + 3.0)
            actual_pos.append(rp)
            pred_pos.append(pred)
            tag = _op_tag(tup)
            role_counts[tag.split("[")[0]] += 1
            row_tags.append(f"{w}={tag}")
        if len(line_glosses) < 10:
            line_glosses.append({
                "line_id": lid,
                "is_para_start": is_p0,
                "n_words": nw,
                "operational_gloss": " -> ".join(row_tags),
            })

    r_pos, p_pos = spearmanr(actual_pos, pred_pos)
    return {
        "folio": target_folio,
        "n_lines": len(target_lines),
        "n_tokens": len(actual_pos),
        "blind_LOFO_slot_order_spearman_r": round(float(r_pos), 4),
        "blind_LOFO_slot_order_p": float(p_pos),
        "operational_role_distribution": dict(role_counts.most_common()),
        "first_10_lines_decoded": line_glosses,
    }


def run_exp395() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    f75r = _decode_folio_blind(lines_obj, sub_map, "f75r")
    f107r = _decode_folio_blind(lines_obj, sub_map, "f107r")

    result = {
        "experiment": "Exp395",
        "f75r_Balneo_FullPage_Decoding": f75r,
        "f107r_Q20Recipes_FullPage_Decoding": f107r,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp395 (Option 3: Full-Page Operational Table Decoding) saved to {OUT_JSON}")
    for d in (f75r, f107r):
        print(f"  {d['folio']:6s} ({d['n_lines']:2d} lines, {d['n_tokens']:3d} toks): Blind LOFO Slot-Order r={d['blind_LOFO_slot_order_spearman_r']:+.4f} (p={d['blind_LOFO_slot_order_p']:.3e})")
        print(f"    Roles: {d['operational_role_distribution']}")
        print(f"    Line 1: {d['first_10_lines_decoded'][0]['operational_gloss'][:115]}...")
    return result


if __name__ == "__main__":
    run_exp395()
