#!/usr/bin/env python3
"""
Exp315: Quire-20 Starred Recipe (f103r-f116r) Directed Flow Grammar & 1-Paragraph = 1-Recipe
Progression Curve (OPENER -> PLANT_INGR -> AIIN_OPER -> PROCESS_EDY -> BALNEO_FLUID -> CLOSER).

Tests:
  1. Directed 6x6 Functional Bigram Transition Matrix inside Quire-20 Starred Recipes (S):
     Compares observed directed transitions A -> B against 1,000x within-line shuffles
     (preserving exact line lengths and per-line class multisets!) + BH-FDR < 0.05.
  2. Paragraph Progression Curve (Line 1 vs. Middle Lines vs. Final Line of Multi-Line Starred
     Recipes, n >= 3 lines) + Blind Odd-Folio -> Even-Folio Replication (Spearman r).
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp305_all_label_types_5slot_physical_taxonomy import _bh_fdr, _classify_label_class

OUT_JSON = ROOT / "results" / "exp315_quire20_starred_recipe_4element_flow_grammar.json"

CLASSES_6 = ["OPENER_PF", "PLANT_INGR", "AIIN_OPER", "PROCESS_EDY", "BALNEO_FLUID", "CLOSER_M_AR"]


def run_exp315() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect physical label sets (Lf_top, Ln, Lt)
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
        n = len(ws)
        if n >= 3:
            for i, w in enumerate(ws):
                if i / max(1, n - 1) < 0.5:
                    lf_top_vocab.add(w)

    def _tag_token(w: str) -> str:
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
        return "OTHER"

    # Extract Quire-20 Starred Recipe lines grouped into paragraphs
    s_lines_tags = []  # list of [tags]
    paragraphs = []    # list of (folio, list of [tags])
    curr_para = None
    curr_folio = None

    for ln in lines_obj:
        if ln.section != "S" or "P" not in str(ln.locus_type or ""):
            continue
        tags = [_tag_token(t.word) for t in ln.tokens]
        if not tags:
            continue
        s_lines_tags.append(tags)
        if ln.is_para_start_line or curr_para is None or ln.folio != curr_folio:
            if curr_para:
                paragraphs.append((curr_folio, curr_para))
            curr_para = [tags]
            curr_folio = ln.folio
        else:
            curr_para.append(tags)
    if curr_para:
        paragraphs.append((curr_folio, curr_para))

    # 1. Directed 6x6 Bigram Transition Matrix vs 1,000x Within-Line Shuffles
    def _count_bigrams(line_list: list[list[str]]) -> Counter:
        c = Counter()
        for seq in line_list:
            for a, b in zip(seq, seq[1:]):
                if a in CLASSES_6 and b in CLASSES_6:
                    c[(a, b)] += 1
        return c

    obs_bg = _count_bigrams(s_lines_tags)
    rng = random.Random(315)
    n_perm = 1000
    null_bgs = defaultdict(list)
    for _ in range(n_perm):
        shuf_lines = []
        for seq in s_lines_tags:
            s2 = list(seq)
            rng.shuffle(s2)
            shuf_lines.append(s2)
        c_sh = _count_bigrams(shuf_lines)
        for a in CLASSES_6:
            for b in CLASSES_6:
                null_bgs[(a, b)].append(c_sh[(a, b)])

    trans_rows = []
    for a in CLASSES_6:
        for b in CLASSES_6:
            obs = obs_bg[(a, b)]
            arr = null_bgs[(a, b)]
            mu = float(np.mean(arr))
            sd = float(np.std(arr)) + 1e-12
            z = (obs - mu) / sd
            p_hi = (sum(1 for v in arr if v >= obs) + 1) / (n_perm + 1)
            p_lo = (sum(1 for v in arr if v <= obs) + 1) / (n_perm + 1)
            p_two = min(1.0, 2.0 * min(p_hi, p_lo))
            trans_rows.append({
                "from": a,
                "to": b,
                "obs": int(obs),
                "null_mean": round(mu, 1),
                "fold": round(obs / max(mu, 1e-9), 2),
                "z": round(float(z), 2),
                "p_two_sided": float(p_two),
            })
    qs = _bh_fdr([r["p_two_sided"] for r in trans_rows])
    for r, q in zip(trans_rows, qs):
        r["q_bh"] = float(q)
    sig_trans = [r for r in trans_rows if r["q_bh"] < 0.05]
    top_enriched = sorted([r for r in sig_trans if r["z"] > 0], key=lambda x: -x["z"])
    top_forbidden = sorted([r for r in sig_trans if r["z"] < 0], key=lambda x: x["z"])

    # 2. Paragraph Progression Curve (Line 1 vs Middle Lines vs Final Line) + Odd->Even Folio Replication
    multi_paras = [(f, p) for f, p in paragraphs if len(p) >= 3]
    folios_s = sorted(set(f for f, _ in multi_paras))
    odd_f = set(folios_s[0::2])
    even_f = set(folios_s[1::2])

    def _zone_rates(para_subset):
        z_cnt = {"LINE1": Counter(), "MIDDLE": Counter(), "FINAL": Counter()}
        z_tot = Counter()
        for _, p in para_subset:
            for idx, seq in enumerate(p):
                z = "LINE1" if idx == 0 else ("FINAL" if idx == len(p) - 1 else "MIDDLE")
                for tg in seq:
                    z_cnt[z][tg] += 1
                    z_tot[z] += 1
        out_m = {}
        for z in ("LINE1", "MIDDLE", "FINAL"):
            out_m[z] = {c: round(z_cnt[z][c] / max(1, z_tot[z]), 4) for c in CLASSES_6}
        return out_m

    prog_all = _zone_rates(multi_paras)
    prog_odd = _zone_rates([(f, p) for f, p in multi_paras if f in odd_f])
    prog_even = _zone_rates([(f, p) for f, p in multi_paras if f in even_f])

    # 18-cell (3 zones x 6 classes) Odd->Even Spearman replication (normalized as log-ratio vs mean)
    v_odd, v_even = [], []
    for c in CLASSES_6:
        m_o = np.mean([prog_odd[z][c] for z in ("LINE1", "MIDDLE", "FINAL")]) + 1e-6
        m_e = np.mean([prog_even[z][c] for z in ("LINE1", "MIDDLE", "FINAL")]) + 1e-6
        for z in ("LINE1", "MIDDLE", "FINAL"):
            v_odd.append(math.log((prog_odd[z][c] + 1e-5) / m_o))
            v_even.append(math.log((prog_even[z][c] + 1e-5) / m_e))
    r_oe, p_oe = spearmanr(v_odd, v_even)

    out = {
        "experiment": "Exp315_Quire20_Starred_Recipe_4Element_Flow_Grammar",
        "n_s_lines": len(s_lines_tags),
        "n_multiline_starred_recipes": len(multi_paras),
        "n_sig_transitions_bh_fdr_005": len(sig_trans),
        "n_total_transitions": len(trans_rows),
        "top_enriched_transitions": top_enriched[:8],
        "top_forbidden_transitions": top_forbidden[:8],
        "paragraph_progression_all": prog_all,
        "odd_to_even_18cell_progression_replication": {
            "spearman_r": round(float(r_oe), 4),
            "p": float(p_oe),
        },
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp315 DONE -> {OUT_JSON.name}")
    print(f"  Quire-20 Starred Recipes: {len(s_lines_tags)} lines, {len(multi_paras)} multi-line recipes (>=3 lines)")
    print(f"  Directed 6x6 Flow Grammar: {len(sig_trans)}/{len(trans_rows)} transitions survive BH-FDR < 0.05")
    print("  Top Enriched Arrows:")
    for r in top_enriched[:5]:
        print(f"    {r['from']:12s} -> {r['to']:12s}: {r['obs']:4d} vs {r['null_mean']:5.1f} ({r['fold']:.2f}x, z={r['z']:+.2f}, q={r['q_bh']:.4f})")
    print("  Top Forbidden Arrows:")
    for r in top_forbidden[:4]:
        print(f"    {r['from']:12s} -> {r['to']:12s}: {r['obs']:4d} vs {r['null_mean']:5.1f} ({r['fold']:.2f}x, z={r['z']:+.2f}, q={r['q_bh']:.4f})")
    print(f"  18-Cell Paragraph Progression Odd->Even Replication: r={r_oe:+.4f}, p={p_oe:.2e}")
    return out


if __name__ == "__main__":
    run_exp315()
