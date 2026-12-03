#!/usr/bin/env python3
"""
Exp322: Exporting the 18th SHA-256 CSV Ledger (data/ms408_320exp_q20_3archetypes_structural_gloss.csv) —
Complete Token-by-Token 5-Slot Structural Translations of the 9 Most Prototypical Quire-20
Starred Recipes (3 Balneo/Fluid + 3 Nominal/Timing + 3 Botanical/Pharma; 0 historical plaintext words claimed).
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp305_all_label_types_5slot_physical_taxonomy import _classify_label_class
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22
from exp318_quire20_239_recipes_unsupervised_5slot_clustering import _blind_r2, _kmeans

OUT_JSON = ROOT / "results" / "exp322_q20_3archetypes_structural_translation_catalog_csv.json"
OUT_CSV = ROOT / "data" / "ms408_320exp_q20_3archetypes_structural_gloss.csv"

ARCH_LABELS = {
    0: "Arch0_Balneo_Fluid_Process",
    1: "Arch1_Nominal_Timing_Frame",
    2: "Arch2_Botanical_Pharma_Compound",
}


def run_exp322() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}
    feat_to_tag = {r[1]: r[2] for r in RULEBOOK_22}

    # Physical label sets for flow tagging
    pharma_lf_seq = defaultdict(list)
    balneo_lbl_vocab = set()
    for ln in lines_obj:
        cls = _classify_label_class(ln.section, ln.locus_type)
        if cls == "Lf":
            for t in ln.tokens:
                pharma_lf_seq[ln.folio].append(t.word)
        elif cls in ("Ln", "Lt"):
            for t in ln.tokens:
                balneo_lbl_vocab.add(t.word)
    lf_top_vocab = set()
    for f, ws in pharma_lf_seq.items():
        if len(ws) >= 3:
            for i, w in enumerate(ws):
                if i / max(1, len(ws) - 1) < 0.5:
                    lf_top_vocab.add(w)

    def _flow_tag(w: str) -> str:
        if any(ch in w[:2] for ch in ("p", "f")):
            return "OPENER_PF"
        if w.endswith("aiin"):
            return "AIIN_OPER"
        if w.endswith("edy"):
            return "PROCESS_EDY"
        if w.endswith(("m", "am", "ary", "ar")):
            return "CLOSER_M_AR"
        if w in lf_top_vocab or w.endswith(("ol", "or")):
            return "PLANT_INGR"
        if w in balneo_lbl_vocab:
            return "BALNEO_FLUID"
        return "MEDIAL_BODY"

    # Collect Quire-20 multi-line starred recipes
    paragraphs = []  # (folio, para_idx_on_folio, list_of_lines)
    curr_lines, curr_f = [], None
    f_para_cnt = Counter()
    for ln in lines_obj:
        if ln.section != "S" or "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if ln.is_para_start_line or curr_f is None or ln.folio != curr_f:
            if len(curr_lines) >= 3:
                f_para_cnt[curr_f] += 1
                paragraphs.append((curr_f, f_para_cnt[curr_f], curr_lines))
            curr_lines = [ws]
            curr_f = ln.folio
        else:
            curr_lines.append(ws)
    if len(curr_lines) >= 3:
        f_para_cnt[curr_f] += 1
        paragraphs.append((curr_f, f_para_cnt[curr_f], curr_lines))

    raw_X = np.zeros((len(paragraphs), len(feats_22)), dtype=float)
    folios = []
    for pi, (f, _, lns) in enumerate(paragraphs):
        folios.append(f)
        ws = [w for seq in lns for w in seq]
        n = max(1, len(ws))
        c = Counter()
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    c[f2i[ft]] += 1
        for fi, cnt in c.items():
            raw_X[pi, fi] = cnt / n

    uniq_folios = sorted(set(folios))
    odd_f = set(uniq_folios[0::2])
    odd_idx = [i for i, f in enumerate(folios) if f in odd_f]
    mu = raw_X[odd_idx].mean(axis=0)
    sd = raw_X[odd_idx].std(axis=0) + 1e-6
    Z_all = (raw_X - mu) / sd
    C3, _ = _kmeans(Z_all[odd_idx], 3, seed=321)
    _, labels = _blind_r2(Z_all, C3)

    # Pick the 3 most prototypical (closest to centroid) recipes of length 3..5 lines per archetype
    selected = []
    for a in (0, 1, 2):
        cands = []
        for pi, (f, pid, lns) in enumerate(paragraphs):
            if int(labels[pi]) == a and 3 <= len(lns) <= 6:
                dist = float(np.linalg.norm(Z_all[pi] - C3[a]))
                cands.append((dist, pi, f, pid, lns))
        cands.sort(key=lambda x: x[0])
        selected.extend([(a, c[0], c[2], c[3], c[4]) for c in cands[:3]])

    rows_out = []
    recipe_summaries = []
    for a, dist, f, pid, lns in selected:
        rid = f"{f}_P{pid:02d}"
        flow_cnt = Counter()
        n_toks = 0
        for li, seq in enumerate(lns, 1):
            for ti, w in enumerate(seq, 1):
                ft_list = _extract_5slots(w, sub_map)
                ft_code = "|".join(ft_list)
                fl = _flow_tag(w)
                flow_cnt[fl] += 1
                tags = ";".join(feat_to_tag[ft] for ft in ft_list if ft in feat_to_tag)
                rows_out.append([
                    rid, f, ARCH_LABELS[a], round(dist, 3), li, ti, w, ft_code, fl, tags,
                ])
                n_toks += 1
        recipe_summaries.append({
            "recipe_id": rid,
            "folio": f,
            "archetype": ARCH_LABELS[a],
            "centroid_dist": round(dist, 3),
            "n_lines": len(lns),
            "n_tokens": n_toks,
            "flow_class_counts": dict(flow_cnt),
        })

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["recipe_id", "folio", "archetype", "centroid_dist", "line_idx", "tok_idx", "eva_word", "five_slot_code", "flow_class", "replicated_22rule_tags"])
        w.writerows(rows_out)

    out = {
        "experiment": "Exp322_Q20_3Archetypes_Structural_Translation_Catalog_CSV",
        "csv_ledger_path": "data/ms408_320exp_q20_3archetypes_structural_gloss.csv",
        "n_prototypical_recipes": len(selected),
        "n_total_token_rows": len(rows_out),
        "claimed_historical_plaintext_words": 0,
        "selected_recipes": recipe_summaries,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp322 DONE -> {OUT_JSON.name} + {OUT_CSV.name} ({len(selected)} recipes, {len(rows_out)} token rows)")
    for s in recipe_summaries:
        print(f"  {s['recipe_id']:9s} [{s['archetype']:31s}] ({s['n_lines']}L, {s['n_tokens']:2d}w): {s['flow_class_counts']}")
    return out


if __name__ == "__main__":
    run_exp322()
