#!/usr/bin/env python3
"""
Exp421: Tracing Pharma (f88r-f102v, incl. #5 f99v & #8 f99r) Plant-Part (Lf) & Jar (Lc)
Labels Directly Into Quire-20 Starred Recipes (f103r-f116r).

Tests the medieval apothecary Materia Medica -> Compound Recipe link:
  1. Collects all Pharma plant-part labels (Lf) and Pharma jar labels (Lc) across f88r-f102v.
  2. Traces every exact word AND core root (G,V,RF) into Quire-20 recipes (f103r-f116r):
     - What fraction of Lf vs Lc labels appear in Q20 recipes?
     - Where inside Q20 paragraphs (mean normalized paragraph position 0.0=Start .. 1.0=End)
       do Pharma Lf-matched words vs Lc-matched words vs Background Q20 words occur?
     - Mann-Whitney U test comparing Q20 paragraph positions of Lf-traced vs Lc-traced vs
       Background Q20 tokens!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp421_pharma_f99v_f99r_jar_and_plant_label_to_q20_recipe_trace.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp421() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_words, lc_words = [], []
    f99_labels = []
    q20_paras = []
    cur_p = []

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102:
            if "Lf" in lt:
                lf_words.extend(ws)
            elif "Lc" in lt:
                lc_words.extend(ws)
            if ln.folio in ("f99r", "f99v") and "L" in lt:
                f99_labels.extend(ws)
        elif 103 <= fn <= 116 and "P" in lt:
            if ln.is_para_start_line and cur_p:
                q20_paras.append(cur_p)
                cur_p = []
            cur_p.extend(ws)
    if cur_p:
        q20_paras.append(cur_p)

    lf_set, lc_set = set(lf_words), set(lc_words)
    lf_roots = {_extract_5slots(w, sub_map)[1:4] for w in lf_set}
    lc_roots = {_extract_5slots(w, sub_map)[1:4] for w in lc_set}

    q20_word_cnt = Counter(w for p in q20_paras for w in p)
    q20_vocab = set(q20_word_cnt.keys())

    # Exact-word transfer rate into Q20: Lf vs Lc
    lf_in_q20 = lf_set & q20_vocab
    lc_in_q20 = lc_set & q20_vocab
    or_hit, p_hit = fisher_exact([
        [len(lf_in_q20), len(lf_set) - len(lf_in_q20)],
        [len(lc_in_q20), len(lc_set) - len(lc_in_q20)],
    ])

    # Normalized paragraph positions in Q20 for Lf-traced vs Lc-traced vs Background
    pos_lf, pos_lc, pos_bg = [], [], []
    pos_lf_root, pos_lc_root = [], []
    for p in q20_paras:
        L = len(p)
        if L < 5:
            continue
        for idx, w in enumerate(p):
            pos = idx / (L - 1)
            if w in lf_set and w not in lc_set:
                pos_lf.append(pos)
            elif w in lc_set and w not in lf_set:
                pos_lc.append(pos)
            else:
                pos_bg.append(pos)
            rt = _extract_5slots(w, sub_map)[1:4]
            if rt in lf_roots and rt not in lc_roots:
                pos_lf_root.append(pos)
            elif rt in lc_roots and rt not in lf_roots:
                pos_lc_root.append(pos)

    _, p_lf_vs_bg = mannwhitneyu(pos_lf, pos_bg, alternative="two-sided") if pos_lf else (0.0, 1.0)
    _, p_lc_vs_bg = mannwhitneyu(pos_lc, pos_bg, alternative="two-sided") if pos_lc else (0.0, 1.0)
    _, p_lf_vs_lc = mannwhitneyu(pos_lf, pos_lc, alternative="two-sided") if (pos_lf and pos_lc) else (0.0, 1.0)

    # Top f99r/f99v labels appearing in Q20 recipes
    f99_in_q20 = sorted(set(f99_labels) & q20_vocab, key=lambda w: q20_word_cnt[w], reverse=True)

    result = {
        "experiment": "Exp421",
        "pharma_label_inventory": {
            "n_unique_Lf_plant_labels": len(lf_set),
            "n_unique_Lc_jar_labels": len(lc_set),
            "Lf_in_Q20_count": len(lf_in_q20),
            "Lf_in_Q20_pct": round(len(lf_in_q20) / max(len(lf_set), 1) * 100.0, 2),
            "Lc_in_Q20_count": len(lc_in_q20),
            "Lc_in_Q20_pct": round(len(lc_in_q20) / max(len(lc_set), 1) * 100.0, 2),
            "Lf_vs_Lc_Q20_transfer_OR": round(float(or_hit), 3),
            "Lf_vs_Lc_Q20_transfer_fisher_p": float(f"{p_hit:.3e}"),
        },
        "q20_paragraph_position_of_traced_labels": {
            "Lf_only_n_occ": len(pos_lf),
            "Lf_only_mean_para_pos": round(float(np.mean(pos_lf)), 4) if pos_lf else None,
            "Lc_only_n_occ": len(pos_lc),
            "Lc_only_mean_para_pos": round(float(np.mean(pos_lc)), 4) if pos_lc else None,
            "Background_Q20_mean_para_pos": round(float(np.mean(pos_bg)), 4),
            "mw_p_Lf_vs_Bg": float(f"{p_lf_vs_bg:.3e}"),
            "mw_p_Lc_vs_Bg": float(f"{p_lc_vs_bg:.3e}"),
            "mw_p_Lf_vs_Lc": float(f"{p_lf_vs_lc:.3e}"),
        },
        "f99r_f99v_top10_labels_traced_into_Q20": [
            {"label": w, "q20_count": q20_word_cnt[w], "five_dial": "|".join(_extract_5slots(w, sub_map))}
            for w in f99_in_q20[:10]
        ],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp421 (Pharma Lf/Lc Labels -> Q20 Recipes Trace) saved to {OUT_JSON}")
    pi = result["pharma_label_inventory"]
    qp = result["q20_paragraph_position_of_traced_labels"]
    print(f"  Transfer to Q20 : Lf={pi['Lf_in_Q20_pct']:.1f}% ({pi['Lf_in_Q20_count']}/{pi['n_unique_Lf_plant_labels']}) vs Lc={pi['Lc_in_Q20_pct']:.1f}% ({pi['Lc_in_Q20_count']}/{pi['n_unique_Lc_jar_labels']}) | OR={pi['Lf_vs_Lc_Q20_transfer_OR']} (p={pi['Lf_vs_Lc_Q20_transfer_fisher_p']:.3e})")
    print(f"  Q20 Para Pos    : Lf={qp['Lf_only_mean_para_pos']} (n={qp['Lf_only_n_occ']}, p_vs_bg={qp['mw_p_Lf_vs_Bg']:.3e}) | Lc={qp['Lc_only_mean_para_pos']} (n={qp['Lc_only_n_occ']}) | Bg={qp['Background_Q20_mean_para_pos']}")
    print(f"  Top f99->Q20    : {[(x['label'], x['q20_count']) for x in result['f99r_f99v_top10_labels_traced_into_Q20'][:6]]}")
    return result


if __name__ == "__main__":
    run_exp421()
