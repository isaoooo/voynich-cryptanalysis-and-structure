#!/usr/bin/env python3
"""
Exp974 ([Hole L4-2]): Precision Anatomy of MS 408's Bottom-8 Peripheral /
Specialist Physical Anchors vs Top-8 Central Hubs
==========================================================================
Exp973 proved on Celsus 29x29 PosCtrl that pinning the 5 lowest-centrality
peripheral/specialist nodes yields the highest free-node recovery (40.1%,
9.62x chance), outperforming both Random (28.5%) and Top-5 Hubs (34.4%).

Here we build complete contextual, morphological, and physical-label dossiers
for MS 408's Bottom-8 peripheral anchors from Exp973's 29x29 ranking, and test
whether Peripheral-8 anchors are significantly more section-concentrated
(Herfindahl / max-section share) or slot-polarized than Top-8 central hubs.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def run_exp974() -> dict:
    print("=== Exp974 ([Hole L4-2]): Precision Anatomy of MS 408 Bottom-8 Peripheral Anchors ===")
    r973 = json.loads((ROOT / "results/exp973_29x29_integrated_anchor_graph_centrality_and_optimal_5crib_seeding.json").read_text(encoding="utf-8"))
    full29 = r973["part_a_ms408_29_centrality"]["full_29_ranking"]
    top8 = [x["stem"] for x in full29[:8]]
    bot8 = [x["stem"] for x in full29[-8:]]
    target_set = set(top8) | set(bot8)
    meta_map = {x["stem"]: x for x in full29}

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    prose_data = defaultdict(lambda: {
        "forms": Counter(), "secs": Counter(), "fols": Counter(),
        "slots": [], "w0": 0, "wlast": 0, "left": Counter(), "right": Counter(),
    })
    label_hits = defaultdict(list)

    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.locus_class == "P":
            sec = "H_A" if (r.section == "H" and r.language == "A") else ("H_B" if r.section == "H" else r.section)
            n = len(ws)
            for idx, w in enumerate(ws):
                st = strip_core(w)
                if st not in target_set:
                    continue
                d = prose_data[st]
                d["forms"][w] += 1
                d["secs"][sec] += 1
                d["fols"][r.folio] += 1
                d["slots"].append(idx / max(1, n - 1))
                if idx == 0:
                    d["w0"] += 1
                if idx == n - 1:
                    d["wlast"] += 1
                d["left"][ws[idx - 1] if idx > 0 else "<BOS>"] += 1
                d["right"][ws[idx + 1] if idx < n - 1 else "<EOS>"] += 1
        elif r.locus_class == "L":
            for w in ws:
                st = strip_core(w)
                if st in target_set:
                    label_hits[st].append(f"{r.folio}:{r.locus_type}:{w}")

    def build_dossier(st: str) -> dict:
        d = prose_data[st]
        tot = sum(d["forms"].values())
        sec_shares = [c / max(1, tot) for c in d["secs"].values()]
        hhi = float(sum(p * p for p in sec_shares)) if sec_shares else 0.0
        max_sec_name, max_sec_cnt = d["secs"].most_common(1)[0] if d["secs"] else ("NONE", 0)
        return {
            "stem": st,
            "channel": meta_map[st]["channel"],
            "weighted_degree": meta_map[st]["weighted_degree"],
            "prose_tokens": tot,
            "n_folios": len(d["fols"]),
            "n_sections": len(d["secs"]),
            "dominant_section": max_sec_name,
            "dominant_section_pct": round(max_sec_cnt / max(1, tot) * 100.0, 1),
            "section_hhi": round(hhi, 4),
            "mean_slot": round(float(np.mean(d["slots"])), 3) if d["slots"] else None,
            "w0_pct": round(d["w0"] / max(1, tot) * 100.0, 1),
            "wlast_pct": round(d["wlast"] / max(1, tot) * 100.0, 1),
            "top_forms": [w for w, _ in d["forms"].most_common(5)],
            "top_folios": [f for f, _ in d["fols"].most_common(5)],
            "top_left": [w for w, _ in d["left"].most_common(3)],
            "top_right": [w for w, _ in d["right"].most_common(3)],
            "diagram_labels": label_hits[st][:6],
        }

    bot8_dossiers = [build_dossier(st) for st in bot8]
    top8_dossiers = [build_dossier(st) for st in top8]

    _, p_hhi = mannwhitneyu([x["section_hhi"] for x in bot8_dossiers], [x["section_hhi"] for x in top8_dossiers], alternative="two-sided")
    _, p_dom = mannwhitneyu([x["dominant_section_pct"] for x in bot8_dossiers], [x["dominant_section_pct"] for x in top8_dossiers], alternative="two-sided")
    _, p_slot = mannwhitneyu([abs(x["mean_slot"] - 0.5) for x in bot8_dossiers], [abs(x["mean_slot"] - 0.5) for x in top8_dossiers], alternative="two-sided")

    print("  Bottom-8 Peripheral Specialist Anchors:")
    for x in bot8_dossiers:
        print(
            f"    {x['stem']:6s} ({x['channel']:10s}) WDeg={x['weighted_degree']:.2f} | "
            f"Toks={x['prose_tokens']:2d} Fols={x['n_folios']:2d} DomSec={x['dominant_section']}({x['dominant_section_pct']:5.1f}%) "
            f"HHI={x['section_hhi']:.2f} Slot={x['mean_slot']:.2f} | Labels={x['diagram_labels'][:2]}"
        )
    print(
        f"  Bottom-8 vs Top-8 Hubs: Section HHI {np.mean([x['section_hhi'] for x in bot8_dossiers]):.3f} vs {np.mean([x['section_hhi'] for x in top8_dossiers]):.3f} (MW p={p_hhi:.4f}) | "
        f"DomSec% {np.mean([x['dominant_section_pct'] for x in bot8_dossiers]):.1f}% vs {np.mean([x['dominant_section_pct'] for x in top8_dossiers]):.1f}% (p={p_dom:.4f}) | "
        f"|Slot-0.5| {np.mean([abs(x['mean_slot']-0.5) for x in bot8_dossiers]):.3f} vs {np.mean([abs(x['mean_slot']-0.5) for x in top8_dossiers]):.3f} (p={p_slot:.4f})"
    )

    out = {
        "experiment": "Exp974_MS408_Bottom8_Peripheral_Specialist_Anchors_Precision_Anatomy",
        "bot8_vs_top8_summary": {
            "bot8_mean_section_hhi": round(float(np.mean([x["section_hhi"] for x in bot8_dossiers])), 4),
            "top8_mean_section_hhi": round(float(np.mean([x["section_hhi"] for x in top8_dossiers])), 4),
            "section_hhi_mw_p": round(float(p_hhi), 4),
            "bot8_mean_dom_sec_pct": round(float(np.mean([x["dominant_section_pct"] for x in bot8_dossiers])), 1),
            "top8_mean_dom_sec_pct": round(float(np.mean([x["dominant_section_pct"] for x in top8_dossiers])), 1),
            "dom_sec_mw_p": round(float(p_dom), 4),
            "bot8_mean_slot_pol": round(float(np.mean([abs(x["mean_slot"] - 0.5) for x in bot8_dossiers])), 3),
            "top8_mean_slot_pol": round(float(np.mean([abs(x["mean_slot"] - 0.5) for x in top8_dossiers])), 3),
            "slot_pol_mw_p": round(float(p_slot), 4),
        },
        "bottom8_dossiers": bot8_dossiers,
        "top8_dossiers": top8_dossiers,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp974_ms408_bottom8_peripheral_specialist_anchors_precision_anatomy.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp974()
