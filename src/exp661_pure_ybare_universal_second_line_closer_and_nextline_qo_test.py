#!/usr/bin/env python3
"""
Exp661 (勝負手・W4): Is Pure `-y_bare` a Universal Second Line-Closing Suffix Across ALL Prefixes,
and Does It Suppress Next-Line `W_0 P:qo` Like `-m`?
==================================================================================================
Exp657 proved that removing 100% of `-m` tokens, pure `-y_bare` surges 3.82x on `ok-` and 3.55x on `ot-`
at Line-Final `W_last`. Here we test its full-manuscript universality across ALL 7 prefix families:
  1. Prefix-by-Prefix `W_last` enrichment of pure `-y_bare` vs all other non-`-m` endings (excluding `-m/-g`):
     `o-`, `ch-`, `sh-`, `d-`, `s-`, `qo-`, `OTHER` — both All Prose and blind Odd / Even splits!
  2. Continuing-Line vs Paragraph-Final-Line Test (length-matched, just like Exp542 for `-m`):
     Does pure `-y_bare` prefer continuing lines (like `-m`, 1.78x) or paragraph-final lines?
  3. Cross-Line Next-Line `W_0 P:qo` Coupling (strictly within Currier-B continuing lines, just like Exp548/551):
     Comparing next-line `W_0 P:qo` rate after 6 mutually exclusive `W_last` endings:
     `-m`, `pure -y_bare`, `-dy/-ey`, `-in_n`, `-l (-al/-ol)`, `-r (-ar/-or)`!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def pref7(w: str) -> str:
    if w.startswith("qo"):
        return "qo"
    if w.startswith("ch"):
        return "ch"
    if w.startswith("sh"):
        return "sh"
    if w.startswith("o"):
        return "o"
    if w.startswith("d"):
        return "d"
    if w.startswith("s"):
        return "s"
    return "OTHER"


def is_ybare(w: str) -> bool:
    if not w.endswith("y"):
        return False
    if w.endswith(("edy", "eedy", "ey", "eey", "dy")):
        return False
    return True


def wlast_6class(w: str) -> str:
    if w.endswith(("m", "g")):
        return "m_g"
    if is_ybare(w):
        return "y_bare"
    if w.endswith(("edy", "eedy", "ey", "eey", "dy")):
        return "dy_ey"
    if w.endswith(("in", "n")):
        return "in_n"
    if w.endswith(("al", "ol")):
        return "liq_L"
    if w.endswith(("ar", "or")):
        return "liq_R"
    return "OTHER"


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def run_exp661() -> dict:
    print("=" * 72)
    print("EXP 661 (勝負手): PURE -y_bare UNIVERSAL LINE-CLOSER & NEXT-LINE qo- AUDIT")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Prefix-by-prefix W_last test (strictly excluding -m/-g tokens so -m cannot confound!)
    p_stats = defaultdict(lambda: {"yb_wl": 0, "yb_int": 0, "oth_wl": 0, "oth_int": 0,
                                   "odd_yb_wl": 0, "odd_yb_tot": 0, "even_yb_wl": 0, "even_yb_tot": 0})
    # 2. Continuing-line vs Paragraph-final-line W_last for pure -y_bare vs -m
    cont_wl = Counter()
    pfin_wl = Counter()
    cont_n, pfin_n = 0, 0

    # 3. Cross-line next-line W_0 P:qo in Currier-B continuing lines
    next_qo_by_end = defaultdict(lambda: [0, 0])  # [qo_hits, total]

    # Group prose lines by folio
    prose_by_fol = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "P" and len(ln.tokens) >= 2:
            prose_by_fol[ln.folio].append(ln)

    for fol, flines in sorted(prose_by_fol.items()):
        dial = fmeta.get(fol, {}).get("L", "")
        is_odd = (folio_num(fol) % 2 == 1)
        for i, ln in enumerate(flines):
            ws = [t.word for t in ln.tokens]
            L = len(ws)
            for j, w in enumerate(ws):
                if w.endswith(("m", "g")):
                    continue
                pf = pref7(w)
                is_wl = (j == L - 1)
                yb = is_ybare(w)
                if yb:
                    if is_wl:
                        p_stats[pf]["yb_wl"] += 1
                    else:
                        p_stats[pf]["yb_int"] += 1
                    if is_odd:
                        p_stats[pf]["odd_yb_tot"] += 1
                        p_stats[pf]["odd_yb_wl"] += int(is_wl)
                    else:
                        p_stats[pf]["even_yb_tot"] += 1
                        p_stats[pf]["even_yb_wl"] += int(is_wl)
                else:
                    if is_wl:
                        p_stats[pf]["oth_wl"] += 1
                    else:
                        p_stats[pf]["oth_int"] += 1

            # Determine if continuing line (next line exists and is NOT para_start)
            is_cont = (i + 1 < len(flines)) and (not flines[i + 1].is_para_start_line)
            w_end = ws[-1]
            c_end = wlast_6class(w_end)
            if is_cont:
                cont_wl[c_end] += 1
                cont_n += 1
                if dial == "B":
                    next_w0 = flines[i + 1].tokens[0].word
                    next_qo_by_end[c_end][1] += 1
                    if next_w0.startswith("qo"):
                        next_qo_by_end[c_end][0] += 1
            else:
                pfin_wl[c_end] += 1
                pfin_n += 1

    pref_out = {}
    tot_yb_wl = tot_yb_int = tot_oth_wl = tot_oth_int = 0
    n_sig_pos = 0
    print("  [1] Prefix-by-Prefix Pure -y_bare W_last Enrichment (100% -m/-g excluded):")
    for pf in ("o", "ch", "sh", "d", "s", "qo", "OTHER"):
        d = p_stats[pf]
        tot_yb_wl += d["yb_wl"]; tot_yb_int += d["yb_int"]
        tot_oth_wl += d["oth_wl"]; tot_oth_int += d["oth_int"]
        yb_tot = d["yb_wl"] + d["yb_int"]
        oth_tot = d["oth_wl"] + d["oth_int"]
        ov, pv = fisher_exact([[d["yb_wl"], d["yb_int"]], [d["oth_wl"], d["oth_int"]]])
        if ov > 1.0 and pv < 0.05:
            n_sig_pos += 1
        pref_out[pf] = {
            "n_ybare": yb_tot,
            "ybare_wlast_pct": round(100.0 * d["yb_wl"] / yb_tot, 2) if yb_tot else 0.0,
            "other_wlast_pct": round(100.0 * d["oth_wl"] / oth_tot, 2) if oth_tot else 0.0,
            "odd_ybare_wlast_pct": round(100.0 * d["odd_yb_wl"] / max(1, d["odd_yb_tot"]), 1),
            "even_ybare_wlast_pct": round(100.0 * d["even_yb_wl"] / max(1, d["even_yb_tot"]), 1),
            "fisher_or": round(float(ov), 3),
            "fisher_p": float(f"{pv:.4g}"),
        }
        r = pref_out[pf]
        print(f"    {pf:5s} (n={yb_tot:4d}): y_bare W_last={r['ybare_wlast_pct']:5.1f}% vs other={r['other_wlast_pct']:5.1f}% (OR={r['fisher_or']:5.2f}, p={r['fisher_p']:.3e} | O:{r['odd_ybare_wlast_pct']:4.1f}/E:{r['even_ybare_wlast_pct']:4.1f})")

    or_pool, p_pool = fisher_exact([[tot_yb_wl, tot_yb_int], [tot_oth_wl, tot_oth_int]])
    print(f"    POOLED ({n_sig_pos}/7 sig): y_bare W_last={100*tot_yb_wl/(tot_yb_wl+tot_yb_int):.2f}% vs other={100*tot_oth_wl/(tot_oth_wl+tot_oth_int):.2f}% (OR={or_pool:.3f}, p={p_pool:.3e})")

    # Continuing vs Para-Final comparison for y_bare vs m_g
    or_cont_yb, p_cont_yb = fisher_exact([[cont_wl["y_bare"], cont_n - cont_wl["y_bare"]], [pfin_wl["y_bare"], pfin_n - pfin_wl["y_bare"]]])
    or_cont_mg, p_cont_mg = fisher_exact([[cont_wl["m_g"], cont_n - cont_wl["m_g"]], [pfin_wl["m_g"], pfin_n - pfin_wl["m_g"]]])
    print(f"\n  [2] Continuing-Line vs Para-Final-Line W_last:")
    print(f"    y_bare: Cont={100*cont_wl['y_bare']/cont_n:.2f}% vs ParaFinal={100*pfin_wl['y_bare']/pfin_n:.2f}% (OR={or_cont_yb:.3f}, p={p_cont_yb:.4g})")
    print(f"    m_g   : Cont={100*cont_wl['m_g']/cont_n:.2f}% vs ParaFinal={100*pfin_wl['m_g']/pfin_n:.2f}% (OR={or_cont_mg:.3f}, p={p_cont_mg:.4g})")

    # Next-line W_0 P:qo ladder across all 6 endings in Currier-B
    ladder = {}
    print(f"\n  [3] Cross-Line Next-Line W_0 P:qo Ladder (Currier-B Continuing Lines):")
    for cls in ("m_g", "in_n", "y_bare", "dy_ey", "liq_L", "liq_R"):
        h, tot = next_qo_by_end[cls]
        pct = round(100.0 * h / tot, 2) if tot else 0.0
        ladder[cls] = {"qo_hits": h, "n_lines": tot, "next_qo_pct": pct}
        print(f"    After {cls:6s} (n={tot:3d}): next W_0 P:qo = {pct:5.2f}%")

    # Test y_bare vs m_g and y_bare vs liq_R on next-line P:qo
    or_yb_vs_mg, p_yb_vs_mg = fisher_exact([
        [next_qo_by_end["y_bare"][0], next_qo_by_end["y_bare"][1] - next_qo_by_end["y_bare"][0]],
        [next_qo_by_end["m_g"][0], next_qo_by_end["m_g"][1] - next_qo_by_end["m_g"][0]],
    ])
    or_yb_vs_r, p_yb_vs_r = fisher_exact([
        [next_qo_by_end["y_bare"][0], next_qo_by_end["y_bare"][1] - next_qo_by_end["y_bare"][0]],
        [next_qo_by_end["liq_R"][0], next_qo_by_end["liq_R"][1] - next_qo_by_end["liq_R"][0]],
    ])
    print(f"    y_bare vs m_g next qo-: OR={or_yb_vs_mg:.3f} (p={p_yb_vs_mg:.4g}) | y_bare vs liq_R: OR={or_yb_vs_r:.3f} (p={p_yb_vs_r:.4g})")

    out = {
        "experiment": "Exp661 (勝負手): Pure -y_bare Universal Line-Closing Audit Across All 7 Prefixes & Next-Line qo- Ladder",
        "prefix_by_prefix_wlast": {
            "by_prefix": pref_out,
            "n_prefixes_sig_enriched": n_sig_pos,
            "pooled_ybare_wlast_pct": round(100.0 * tot_yb_wl / (tot_yb_wl + tot_yb_int), 2),
            "pooled_other_wlast_pct": round(100.0 * tot_oth_wl / (tot_oth_wl + tot_oth_int), 2),
            "pooled_or": round(float(or_pool), 3),
            "pooled_p": float(f"{p_pool:.4g}"),
        },
        "continuing_vs_parafinal_line": {
            "y_bare_cont_pct": round(100.0 * cont_wl["y_bare"] / cont_n, 2),
            "y_bare_pfin_pct": round(100.0 * pfin_wl["y_bare"] / pfin_n, 2),
            "y_bare_or": round(float(or_cont_yb), 3),
            "y_bare_p": float(f"{p_cont_yb:.4g}"),
            "m_g_cont_pct": round(100.0 * cont_wl["m_g"] / cont_n, 2),
            "m_g_pfin_pct": round(100.0 * pfin_wl["m_g"] / pfin_n, 2),
            "m_g_or": round(float(or_cont_mg), 3),
            "m_g_p": float(f"{p_cont_mg:.4g}"),
        },
        "next_line_w0_qo_ladder_curB": {
            "by_ending": ladder,
            "ybare_vs_mg_or": round(float(or_yb_vs_mg), 3),
            "ybare_vs_mg_p": float(f"{p_yb_vs_mg:.4g}"),
            "ybare_vs_liqR_or": round(float(or_yb_vs_r), 3),
            "ybare_vs_liqR_p": float(f"{p_yb_vs_r:.4g}"),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp661_pure_ybare_universal_second_line_closer_and_nextline_qo_test.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp661()
