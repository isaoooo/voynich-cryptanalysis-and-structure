#!/usr/bin/env python3
"""
Exp851 (Solid 1 — Track B): Left-to-Right Line-Position Specialization
Across All 3 Rings (18 R1 x 72 R2 x 18 R3) of the 108-Slot Volvelle Blueprint
=============================================================================
Exp850 completed the 108-slot (18x72x18) physical volvelle blueprint.
Here we map every slot on Ring 1 (18 Prefixes), Ring 2 (72 Stems), and
Ring 3 (18 Suffixes) onto MS 408's left-to-right prose line (lines of
length >= 4 words, normalized position pos = j / (L-1)):
  1. Variance explained (eta^2) & Kruskal-Wallis H of line position by
     Ring 1 vs Ring 2 vs Ring 3 — identifying which physical rings drive
     the scribe's left-to-right line sweep!
  2. Strict blind Odd -> Even quire replication (Spearman r, p) of slot
     mean line position on each ring.
  3. Top line-opening (W_0) and line-closing (W_last) slots per ring.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def run_exp851() -> dict:
    print("=== Exp851 (Solid 1 — Track B): 108-Slot Blueprint Left-to-Right Line-Position Mapping ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_list, r2_list, r3_list, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_list if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_list if s], key=len, reverse=True)
    ring_sets = {"R1": set(r1_list), "R2": set(r2_list), "R3": set(r3_list)}

    pos_all = {rk: defaultdict(list) for rk in ("R1", "R2", "R3")}
    pos_odd = {rk: defaultdict(list) for rk in ("R1", "R2", "R3")}
    pos_evn = {rk: defaultdict(list) for rk in ("R1", "R2", "R3")}
    w0_cnt = {rk: defaultdict(int) for rk in ("R1", "R2", "R3")}
    wl_cnt = {rk: defaultdict(int) for rk in ("R1", "R2", "R3")}

    for r in lines:
        if r.locus_class != "P" or len(r.tokens) < 4:
            continue
        q_str = str(meta.get(r.folio, {}).get("Q", "")).strip()
        if q_str.isdigit():
            q_num = int(q_str)
        elif len(q_str) == 1 and q_str.isalpha():
            q_num = ord(q_str.upper()) - ord("A") + 1
        else:
            q_num = None
        L = len(r.tokens)
        for j, t in enumerate(r.tokens):
            rel = j / (L - 1.0)
            p, st, s = strip_with_rings(t.word, r1_s, r3_s)
            for rk, sl in (("R1", p), ("R2", st), ("R3", s)):
                if sl in ring_sets[rk]:
                    pos_all[rk][sl].append(rel)
                    if j == 0:
                        w0_cnt[rk][sl] += 1
                    if j == L - 1:
                        wl_cnt[rk][sl] += 1
                    if q_num is not None:
                        (pos_odd if q_num % 2 == 1 else pos_evn)[rk][sl].append(rel)

    ring_res = {}
    for rk, rname in (("R1", "Ring1_18_Prefixes"), ("R2", "Ring2_72_Stems"), ("R3", "Ring3_18_Suffixes")):
        groups = [v for v in pos_all[rk].values() if len(v) >= 20]
        all_vals = np.concatenate(groups)
        grand_mean = float(np.mean(all_vals))
        ss_tot = float(np.sum((all_vals - grand_mean) ** 2))
        ss_bet = float(sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups))
        eta2 = ss_bet / max(ss_tot, 1e-9)
        kw_h, kw_p = kruskal(*groups)

        # Odd -> Even blind replication of slot mean position
        oe_pairs = []
        slot_table = []
        for sl, vals in pos_all[rk].items():
            n = len(vals)
            if n < 20:
                continue
            m_all = float(np.mean(vals))
            slot_table.append({
                "slot": sl if sl else "<bare>",
                "n": n,
                "mean_pos": round(m_all, 3),
                "w0_pct": round(100.0 * w0_cnt[rk][sl] / n, 1),
                "wlast_pct": round(100.0 * wl_cnt[rk][sl] / n, 1),
            })
            if len(pos_odd[rk][sl]) >= 10 and len(pos_evn[rk][sl]) >= 10:
                oe_pairs.append((float(np.mean(pos_odd[rk][sl])), float(np.mean(pos_evn[rk][sl]))))

        oe_r, oe_p = spearmanr([a for a, _ in oe_pairs], [b for _, b in oe_pairs])
        slot_table.sort(key=lambda x: x["mean_pos"])
        ring_res[rk] = {
            "label": rname,
            "n_powered_slots": len(groups),
            "eta2_pct": round(100.0 * eta2, 2),
            "kruskal_h": round(float(kw_h), 1),
            "kruskal_p": float(kw_p),
            "odd_even_n": len(oe_pairs),
            "odd_even_r": round(float(oe_r), 4),
            "odd_even_p": float(oe_p),
            "top3_earliest": slot_table[:3],
            "top3_latest": list(reversed(slot_table[-3:])),
        }
        print(
            f"  [{rname:17s}] slots={len(groups):2d} | eta^2={100*eta2:5.2f}% | KW H={kw_h:7.1f} (p={kw_p:.2e}) | "
            f"O->E r={oe_r:+.4f} (p={oe_p:.2e}, n={len(oe_pairs)})"
        )
        print(f"      Earliest: {[(x['slot'], x['mean_pos'], x['w0_pct']) for x in slot_table[:3]]} | Latest: {[(x['slot'], x['mean_pos'], x['wlast_pct']) for x in reversed(slot_table[-3:])]}")

    res = {
        "experiment": "Exp851_108Slot_Blueprint_Left_To_Right_Line_Position_Mapping",
        "rings": ring_res,
    }
    out_p = ROOT / "results/exp851_108slot_blueprint_left_to_right_line_position_mapping.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp851()
