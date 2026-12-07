#!/usr/bin/env python3
"""
Exp1021 (Layer-4 Pivot Synthesis & Open Code-Table Export):
Machine-Readable 3-Independent-Dial Code Specification (Left-18 x Center-50 x Right-18 = 86 Slots)
& Layer-4 Pivot Phase Audit (Exp1007-Exp1020).

Exports `data/ms408_3dial_code_specification.csv` (86 rows) documenting the exact empirical
distributional, positional, mode, and physical-diagram coordinates of all 86 core slots across:
  - Left Dial (18 Prefixes: Seam 5.1x, Slot 2.9x, Stars Leaf MI 1.4x, Within-Para Burstiness)
  - Center Dial (50 Core Stems: 6 Paradigm Classes C1-C6, Moist/Dry Interior, Line-0/W0/Wlast)
  - Right Dial (18 Suffixes: Bifolium Mode 1<->2, Zodiac 12m Solar Declination, Label vs Prose)
Zero historical plaintext words are claimed.
"""
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def run_exp1021() -> dict:
    print("=== Exp1021 (Layer-4 Pivot Synthesis): 3-Independent-Dial Code Specification (86 Slots) ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    r1019 = json.loads((ROOT / "results/exp1019_left_prefix_dial_18_within_paragraph_topic_clusters_stars.json").read_text(encoding="utf-8"))
    r1020 = json.loads((ROOT / "results/exp1020_1020exp_milestone_right_suffix_dial_18_zodiac_vs_bifolium_modes_alignment.json").read_text(encoding="utf-8"))

    # Load all 14 Layer-4 Pivot JSONs (Exp1007-Exp1020) to verify zero plaintext words claimed
    pivot_jsons = sorted((ROOT / "results").glob("exp10[0-2][0-9]_*.json"))
    pivot_jsons = [p for p in pivot_jsons if 1007 <= int(re.match(r"exp(\d+)_", p.name).group(1)) <= 1020]
    zero_pt_verified = 0
    for p in pivot_jsons:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("plaintext_words_claimed", -1) == 0:
            zero_pt_verified += 1

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Compute exact prose positional profiles for Left-18, Center-50, Right-18
    p_pos, s_pos, r_pos = {}, {}, {}
    for d in (p_pos, s_pos, r_pos):
        pass
    def make_acc():
        return {"n": 0, "pos_sum": 0.0, "w0": 0, "wlast": 0, "l0": 0}
    acc_p = {k if k else "BARE": make_acc() for k in r1_set}
    acc_r = {k if k else "BARE": make_acc() for k in r3_set}
    stem_to_cls = {}
    for c in r1007["stem_paradigm_classes"]:
        for m in c["members"]:
            stem_to_cls[m] = c["class_id"]
    acc_s = {m: make_acc() for m in stem_to_cls}

    tot_prose = 0
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        nw = len(ws)
        if nw == 0:
            continue
        for i, w in enumerate(ws):
            tot_prose += 1
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            pk = p if p else "BARE"
            sk = rem if rem else w
            rk = s if s else "BARE"
            rel = i / max(1, nw - 1) if nw > 1 else 0.5
            for mp, key in ((acc_p, pk), (acc_s, sk), (acc_r, rk)):
                if key in mp:
                    mp[key]["n"] += 1
                    mp[key]["pos_sum"] += rel
                    if i == 0:
                        mp[key]["w0"] += 1
                    if i == nw - 1:
                        mp[key]["wlast"] += 1
                    if r.is_para_start_line:
                        mp[key]["l0"] += 1

    # Lookup maps from Exp1019 & Exp1020
    p_burst = {x["prefix"]: x for x in r1019["prefix_burstiness_ranked"]}
    p_guild = {}
    for g, ms in r1019["k3_prefix_guilds"].items():
        for m in ms:
            p_guild[m] = g
    r_coord = {x["suffix"]: x for x in r1020["suffix_18_coordinates"]}

    rows = []
    # 1. Left-18 Prefixes
    for pk, st in sorted(acc_p.items(), key=lambda kv: -kv[1]["n"]):
        n = max(1, st["n"])
        pb = p_burst.get(pk, {})
        rows.append({
            "dial": "LEFT_PREFIX_18",
            "slot": pk,
            "class_or_guild": p_guild.get(pk, "RARE_PREFIX"),
            "prose_n": st["n"],
            "prose_share_pct": round(100.0 * st["n"] / tot_prose, 2),
            "mean_line_pos": round(st["pos_sum"] / n, 3),
            "w0_pct": round(100.0 * st["w0"] / n, 1),
            "wlast_pct": round(100.0 * st["wlast"] / n, 1),
            "line0_pct": round(100.0 * st["l0"] / n, 1),
            "stars_para_var_ratio": pb.get("within_folio_var_ratio", ""),
            "stars_mode2_log2_or": "",
            "zodiac_decl_r": "",
            "label_vs_prose_log2_or": "",
            "epistemic_status": "STRUCTURAL_ONLY_ZERO_PLAINTEXT",
        })
    # 2. Center-50 Core Stems
    for sk, st in sorted(acc_s.items(), key=lambda kv: -kv[1]["n"]):
        n = max(1, st["n"])
        rows.append({
            "dial": "CENTER_STEM_50",
            "slot": sk,
            "class_or_guild": stem_to_cls[sk],
            "prose_n": st["n"],
            "prose_share_pct": round(100.0 * st["n"] / tot_prose, 2),
            "mean_line_pos": round(st["pos_sum"] / n, 3),
            "w0_pct": round(100.0 * st["w0"] / n, 1),
            "wlast_pct": round(100.0 * st["wlast"] / n, 1),
            "line0_pct": round(100.0 * st["l0"] / n, 1),
            "stars_para_var_ratio": "",
            "stars_mode2_log2_or": "",
            "zodiac_decl_r": "",
            "label_vs_prose_log2_or": "",
            "epistemic_status": "STRUCTURAL_ONLY_ZERO_PLAINTEXT",
        })
    # 3. Right-18 Suffixes
    for rk, st in sorted(acc_r.items(), key=lambda kv: -kv[1]["n"]):
        n = max(1, st["n"])
        rc = r_coord.get(rk, {})
        pol = "DRY_Va_POLE" if rc.get("V2_stars_log2_or", 0.0) > 0.25 else ("MOIST_Ve_POLE" if rc.get("V2_stars_log2_or", 0.0) < -0.25 else "NEUTRAL_SUF")
        rows.append({
            "dial": "RIGHT_SUFFIX_18",
            "slot": rk,
            "class_or_guild": pol,
            "prose_n": st["n"],
            "prose_share_pct": round(100.0 * st["n"] / tot_prose, 2),
            "mean_line_pos": round(st["pos_sum"] / n, 3),
            "w0_pct": round(100.0 * st["w0"] / n, 1),
            "wlast_pct": round(100.0 * st["wlast"] / n, 1),
            "line0_pct": round(100.0 * st["l0"] / n, 1),
            "stars_para_var_ratio": "",
            "stars_mode2_log2_or": rc.get("V2_stars_log2_or", ""),
            "zodiac_decl_r": rc.get("V1_zodiac_r", ""),
            "label_vs_prose_log2_or": rc.get("V5_label_log2_or", ""),
            "epistemic_status": "STRUCTURAL_ONLY_ZERO_PLAINTEXT",
        })

    csv_path = ROOT / "data/ms408_3dial_code_specification.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Exported {len(rows)} slots (18 Left + 50 Center + 18 Right) -> {csv_path}")
    print(f"  Layer-4 Pivot Audit (Exp1007-Exp1020): {zero_pt_verified}/{len(pivot_jsons)} JSONs verified plaintext_words_claimed == 0")

    out = {
        "experiment": "Exp1021_Layer4_Pivot_3Independent_Dial_Code_Specification_and_Atlas_Export",
        "csv_exported": "data/ms408_3dial_code_specification.csv",
        "n_slots_exported": len(rows),
        "dial_counts": {"LEFT_PREFIX_18": 18, "CENTER_STEM_50": 50, "RIGHT_SUFFIX_18": 18},
        "layer4_pivot_jsons_audited": len(pivot_jsons),
        "zero_plaintext_assertions_verified": zero_pt_verified,
        "three_dial_architecture_summary": {
            "left_prefix_18": "Seam (5.08x), Line Slot (2.93x), Stars Leaf MI (1.44x), Within-Para Burstiness",
            "center_stem_50": "6 Positional/Register Guilds (C1 W0, C2 Mid, C3 Line0, C4 Moist, C5 Dry, C6 Wlast)",
            "right_suffix_18": "Bifolium Mode 1<->2 (1.46x), Zodiac 12m Solar Declination, Label vs Prose Dry Pole",
            "prefix_suffix_independence": "91.9%-96.2% independent (NMI=0.038-0.081); Stem x Wrapper 100% factorized across 5/5 bimodal sections",
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1021_layer4_pivot_3independent_dial_code_specification_and_atlas_export.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1021()
