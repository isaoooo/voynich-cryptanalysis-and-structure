#!/usr/bin/env python3
"""
Exp312: Syntactic & Positional Role of Top-Shelf Pharma Core Ingredients (Lf_top) Inside
Quire-20 Starred Recipes (S, f103r-f116r).

Exp309 discovered that Pharma folios place shorter, high-reuse core materia medica on the
TOP shelves (rel_y < 0.5) and longer, rarer items on the BOTTOM shelves (3/18 BH-FDR).

This experiment tracks Lf_top core plant ingredients directly into Quire-20 Starred Recipes (S):
  1. Confirms Lf_top vs. Lf_bot recurrence in Quire-20 Recipes (S) & Herbal (H).
  2. Measures the EXACT syntactic slot of Lf_top tokens inside Quire-20 Recipes (S) compared to:
     (a) All Quire-20 Recipe tokens (baseline), AND
     (b) Balneo Nymph (Ln) / Process (-edy) tokens inside Quire-20 Recipes (S):
     - Mean relative line position (0=start, 1=end; Mann-Whitney U)
     - Line-initial, Line-final, and Paragraph-start-line rates (Fisher's exact)
     - Collocational adjacency to 'aiin' (pre-process operator) and '-edy' (process verb).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp305_all_label_types_5slot_physical_taxonomy import _classify_label_class

OUT_JSON = ROOT / "results" / "exp312_pharma_top_shelf_ingredients_in_quire20_recipes.json"


def run_exp312() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Partition Pharma @Lf into Top-Shelf (rel_y < 0.5) vs Bottom-Shelf (rel_y >= 0.5)
    pharma_lf_seq = defaultdict(list)
    ln_vocab = set()
    s_lines = []  # (is_para_start, [words])
    h_vocab, s_vocab = set(), set()

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        cls = _classify_label_class(ln.section, lt)
        if cls == "Lf":
            for t in ln.tokens:
                pharma_lf_seq[ln.folio].append(t.word)
        elif cls == "Ln":
            for t in ln.tokens:
                ln_vocab.add(t.word)
        elif "P" in lt:
            ws = [t.word for t in ln.tokens]
            if ln.section == "H":
                h_vocab.update(ws)
            elif ln.section == "S" and ws:
                s_vocab.update(ws)
                s_lines.append((bool(ln.is_para_start_line), ws))

    lf_top_vocab, lf_bot_vocab = set(), set()
    for f, ws in pharma_lf_seq.items():
        n = len(ws)
        if n < 3:
            continue
        for i, w in enumerate(ws):
            rel_y = i / max(1, n - 1)
            if rel_y < 0.5:
                lf_top_vocab.add(w)
            else:
                lf_bot_vocab.add(w)

    # Disjoint top-only vs bottom-only for clean recurrence comparison
    top_only = lf_top_vocab - lf_bot_vocab
    bot_only = lf_bot_vocab - lf_top_vocab
    t_in_s = len(top_only & s_vocab)
    b_in_s = len(bot_only & s_vocab)
    or_tb_s, p_tb_s = fisher_exact([[t_in_s, len(top_only) - t_in_s], [b_in_s, len(bot_only) - b_in_s]])

    # 2. Track exact positional & collocational slots inside Quire-20 Recipes (S)
    groups = {
        "ALL_S_BASELINE": lambda w: True,
        "Lf_top_Ingredients": lambda w: w in lf_top_vocab,
        "Lf_bot_RarePlants": lambda w: w in lf_bot_vocab,
        "Ln_Balneo_Terms": lambda w: w in ln_vocab,
        "Process_edy_Words": lambda w: w.endswith("edy"),
    }
    stats = {g: {"rel_pos": [], "n": 0, "li": 0, "lf": 0, "ps": 0, "after_aiin": 0, "before_edy": 0, "after_edy": 0} for g in groups}

    for is_ps, ws in s_lines:
        L = len(ws)
        for i, w in enumerate(ws):
            rp = i / max(1, L - 1) if L > 1 else 0.5
            li = int(i == 0)
            lf = int(i == L - 1)
            ps = int(is_ps)
            a_aiin = int(i > 0 and ws[i - 1].endswith("aiin"))
            b_edy = int(i + 1 < L and ws[i + 1].endswith("edy"))
            a_edy = int(i > 0 and ws[i - 1].endswith("edy"))
            for g, pred in groups.items():
                if pred(w):
                    st = stats[g]
                    st["rel_pos"].append(rp)
                    st["n"] += 1
                    st["li"] += li
                    st["lf"] += lf
                    st["ps"] += ps
                    st["after_aiin"] += a_aiin
                    st["before_edy"] += b_edy
                    st["after_edy"] += a_edy

    summary = {}
    for g, st in stats.items():
        n = max(1, st["n"])
        summary[g] = {
            "n_tokens_in_S": st["n"],
            "mean_rel_pos": round(float(np.mean(st["rel_pos"])), 4) if st["rel_pos"] else 0.5,
            "line_init_rate": round(st["li"] / n, 4),
            "line_fin_rate": round(st["lf"] / n, 4),
            "para_start_line_rate": round(st["ps"] / n, 4),
            "after_aiin_rate": round(st["after_aiin"] / n, 4),
            "before_edy_rate": round(st["before_edy"] / n, 4),
            "after_edy_rate": round(st["after_edy"] / n, 4),
        }

    # Statistical contrasts: Lf_top vs ALL_S_BASELINE & Lf_top vs Process_edy_Words
    def _contrast(g1: str, g2: str) -> dict:
        s1, s2 = stats[g1], stats[g2]
        _, p_pos = mannwhitneyu(s1["rel_pos"], s2["rel_pos"], alternative="two-sided")
        _, p_li = fisher_exact([[s1["li"], s1["n"] - s1["li"]], [s2["li"], s2["n"] - s2["li"]]])
        _, p_lf = fisher_exact([[s1["lf"], s1["n"] - s1["lf"]], [s2["lf"], s2["n"] - s2["lf"]]])
        _, p_aiin = fisher_exact([[s1["after_aiin"], s1["n"] - s1["after_aiin"]], [s2["after_aiin"], s2["n"] - s2["after_aiin"]]])
        _, p_bedy = fisher_exact([[s1["before_edy"], s1["n"] - s1["before_edy"]], [s2["before_edy"], s2["n"] - s2["before_edy"]]])
        _, p_aedy = fisher_exact([[s1["after_edy"], s1["n"] - s1["after_edy"]], [s2["after_edy"], s2["n"] - s2["after_edy"]]])
        return {
            "rel_pos_diff": round(summary[g1]["mean_rel_pos"] - summary[g2]["mean_rel_pos"], 4),
            "rel_pos_mwu_p": float(p_pos),
            "line_init_p": float(p_li),
            "line_fin_p": float(p_lf),
            "after_aiin_p": float(p_aiin),
            "before_edy_p": float(p_bedy),
            "after_edy_p": float(p_aedy),
        }

    out = {
        "experiment": "Exp312_Pharma_Top_Shelf_Ingredients_In_Quire20_Recipes",
        "top_vs_bottom_shelf_recurrence_in_S": {
            "top_only_in_S": t_in_s, "top_only_total": len(top_only), "top_rate": round(t_in_s / max(1, len(top_only)), 4),
            "bot_only_in_S": b_in_s, "bot_only_total": len(bot_only), "bot_rate": round(b_in_s / max(1, len(bot_only)), 4),
            "odds_ratio": round(float(or_tb_s), 2),
            "fisher_p": float(p_tb_s),
        },
        "quire20_slot_profiles": summary,
        "contrasts": {
            "Lf_top_vs_ALL_S_BASELINE": _contrast("Lf_top_Ingredients", "ALL_S_BASELINE"),
            "Lf_top_vs_Process_edy": _contrast("Lf_top_Ingredients", "Process_edy_Words"),
            "Lf_top_vs_Ln_Balneo": _contrast("Lf_top_Ingredients", "Ln_Balneo_Terms"),
        },
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp312 DONE -> {OUT_JSON.name}")
    print(f"  Top-Shelf vs Bottom-Shelf in Quire-20 S: {out['top_vs_bottom_shelf_recurrence_in_S']['top_rate']*100:.1f}% vs {out['top_vs_bottom_shelf_recurrence_in_S']['bot_rate']*100:.1f}% (OR={or_tb_s:.2f}, p={p_tb_s:.4f})")
    for g in ("ALL_S_BASELINE", "Lf_top_Ingredients", "Ln_Balneo_Terms", "Process_edy_Words"):
        s = summary[g]
        print(f"  {g:20s} (n={s['n_tokens_in_S']:4d}): pos={s['mean_rel_pos']:.4f} | init={s['line_init_rate']*100:4.1f}% | fin={s['line_fin_rate']*100:4.1f}% | after_aiin={s['after_aiin_rate']*100:4.1f}% | bef_edy={s['before_edy_rate']*100:4.1f}% | aft_edy={s['after_edy_rate']*100:4.1f}%")
    c1 = out["contrasts"]["Lf_top_vs_ALL_S_BASELINE"]
    c2 = out["contrasts"]["Lf_top_vs_Process_edy"]
    print(f"  Lf_top vs ALL_S: pos_diff={c1['rel_pos_diff']:+.4f} (p={c1['rel_pos_mwu_p']:.2e}), fin_p={c1['line_fin_p']:.2e}, aft_edy_p={c1['after_edy_p']:.2e}, bef_edy_p={c1['before_edy_p']:.2e}")
    print(f"  Lf_top vs -edy:  pos_diff={c2['rel_pos_diff']:+.4f} (p={c2['rel_pos_mwu_p']:.2e}), fin_p={c2['line_fin_p']:.2e}, aft_edy_p={c2['after_edy_p']:.2e}")
    return out


if __name__ == "__main__":
    run_exp312()
