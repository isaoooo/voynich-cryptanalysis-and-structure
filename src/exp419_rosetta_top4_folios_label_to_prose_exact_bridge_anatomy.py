#!/usr/bin/env python3
"""
Exp419: Exact Label-to-Prose Word, Core-Root & 5-Dial Bridge Anatomy on the Top-5
Highest-Leverage Rosetta Candidate Folios (f49v, f75v, f67r2, f66r, f99v).

For each top Rosetta folio from Exp418:
  1. Extracts every label/ring token and checks exact surface-word, core-root (G,V,RF),
     and 5-dial tuple (P,G,V,RF,S) re-occurrence in the SAME folio's prose.
  2. Tests whether same-folio label-to-prose overlap exceeds cross-folio null (1,000x
     permutation pairing each folio's labels with other folios' prose!).
  3. Lists the exact shared anchor words and their mean normalized line position in prose.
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
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp419_rosetta_top4_folios_label_to_prose_exact_bridge_anatomy.json"

TARGET_FOLIOS = ["f49v", "f75v", "f67r2", "f66r", "f99v"]


def run_exp419() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    prose_lines = defaultdict(list)
    label_toks = defaultdict(list)
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if "P" in lt:
            prose_lines[ln.folio].append(ws)
        elif "L" in lt or "R" in lt:
            label_toks[ln.folio].extend(ws)

    all_prose_folios = [f for f, lns in prose_lines.items() if sum(len(x) for x in lns) >= 40]

    rng = random.Random(419)
    per_folio = {}
    pooled_obs_exact = []
    pooled_obs_5d = []

    for f in TARGET_FOLIOS:
        lws = label_toks.get(f, [])
        plns = prose_lines.get(f, [])
        pws = [w for ln in plns for w in ln]

        # Track normalized line position of every word/5-dial in prose
        w_pos = defaultdict(list)
        t5_pos = defaultdict(list)
        for ln in plns:
            L = len(ln)
            for idx, w in enumerate(ln):
                pos = idx / max(L - 1, 1)
                w_pos[w].append(pos)
                t5_pos[_extract_5slots(w, sub_map)].append(pos)

        l_set = set(lws)
        p_set = set(pws)
        l5 = {_extract_5slots(w, sub_map) for w in lws}
        p5 = {_extract_5slots(w, sub_map) for w in pws}
        l_root = {_extract_5slots(w, sub_map)[1:4] for w in lws}
        p_root = {_extract_5slots(w, sub_map)[1:4] for w in pws}

        obs_exact_rate = len(l_set & p_set) / max(len(l_set), 1)
        obs_5d_rate = len(l5 & p5) / max(len(l5), 1)
        obs_root_rate = len(l_root & p_root) / max(len(l_root), 1)
        pooled_obs_exact.append(obs_exact_rate)
        pooled_obs_5d.append(obs_5d_rate)

        # 1,000x cross-folio permutation null (compare f's labels against random other prose folios)
        other_fs = [of for of in all_prose_folios if of != f]
        null_exact, null_5d = [], []
        for _ in range(1000):
            of = rng.choice(other_fs)
            opws = [w for ln in prose_lines[of] for w in ln]
            null_exact.append(len(l_set & set(opws)) / max(len(l_set), 1))
            op5 = {_extract_5slots(w, sub_map) for w in opws}
            null_5d.append(len(l5 & op5) / max(len(l5), 1))

        p_exact = (1 + sum(x >= obs_exact_rate - 1e-12 for x in null_exact)) / 1001.0
        p_5d = (1 + sum(x >= obs_5d_rate - 1e-12 for x in null_5d)) / 1001.0

        shared_exact = sorted(l_set & p_set, key=lambda w: len(w_pos[w]), reverse=True)
        anchors = [
            {
                "word": w,
                "prose_count_on_folio": len(w_pos[w]),
                "mean_line_pos": round(float(np.mean(w_pos[w])), 3),
                "five_dial": "|".join(_extract_5slots(w, sub_map)),
            }
            for w in shared_exact[:10]
        ]

        per_folio[f] = {
            "n_label_tokens": len(lws),
            "n_unique_labels": len(l_set),
            "n_prose_tokens": len(pws),
            "exact_surface_overlap_rate": round(obs_exact_rate, 4),
            "exact_null_mean": round(float(np.mean(null_exact)), 4),
            "exact_perm_p_1000x": round(float(p_exact), 4),
            "five_dial_overlap_rate": round(obs_5d_rate, 4),
            "five_dial_null_mean": round(float(np.mean(null_5d)), 4),
            "five_dial_perm_p_1000x": round(float(p_5d), 4),
            "core_root_overlap_rate": round(obs_root_rate, 4),
            "shared_exact_anchor_words": anchors,
        }

    result = {
        "experiment": "Exp419",
        "target_rosetta_folios": TARGET_FOLIOS,
        "pooled_mean_exact_overlap": round(float(np.mean(pooled_obs_exact)), 4),
        "pooled_mean_5dial_overlap": round(float(np.mean(pooled_obs_5d)), 4),
        "per_folio_bridge_anatomy": per_folio,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp419 (Top-5 Rosetta Folios Label-to-Prose Bridge Anatomy) saved to {OUT_JSON}")
    for f in TARGET_FOLIOS:
        v = per_folio[f]
        print(f"  {f:6s}: Exact={v['exact_surface_overlap_rate']:.3f} vs null {v['exact_null_mean']:.3f} (p={v['exact_perm_p_1000x']:.4f}) | 5Dial={v['five_dial_overlap_rate']:.3f} vs null {v['five_dial_null_mean']:.3f} (p={v['five_dial_perm_p_1000x']:.4f}) | anchors={[a['word'] for a in v['shared_exact_anchor_words'][:4]]}")
    return result


if __name__ == "__main__":
    run_exp419()
