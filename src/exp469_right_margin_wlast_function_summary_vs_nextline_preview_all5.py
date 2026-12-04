#!/usr/bin/env python3
"""
Exp469: Anatomy of the Opposite Margin (Right-Margin wLast) Across All 3 Major Sections —
Backward Line Summary vs. Next-Line Preview vs. Line-Closing Unit/Tag!

Tests on Herbal-A (S1), Balneo (S2), and Q20 Recipes (S3):
  1. Vocabulary Profile of w0 vs wMid vs wLast:
     - Type-Token Ratio (TTR), Global Hapax %, Mean Folio-IDF (page specificity),
       and Mean Word Length.
  2. Backward Summary vs Next-Line Preview (strictly within-folio 1000x line shuffle!):
     - Does wLast(k) suffix match its OWN line's interior w1..wLast-2(k) above chance?
     - Does wLast(k) suffix match the NEXT line's interior w1..wLast-1(k+1) above chance?
     - Does wLast(k) suffix repeat vertically on wLast(k+1)?
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp469_right_margin_wlast_function_summary_vs_nextline_preview_all5.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _eval_section(folio_lines: dict[str, list[list[tuple[str, str]]]], global_wc: Counter, seed: int) -> dict:
    # folio_lines: folio -> list of lines; each line is list of (word, suffix)
    folios = sorted(f for f in folio_lines if len(folio_lines[f]) >= 4)

    # Compute folio-IDF per word in this section
    df = Counter()
    for f in folios:
        seen = {w for ln in folio_lines[f] for w, _ in ln}
        for w in seen:
            df[w] += 1
    N_f = len(folios)
    idf = {w: math.log2(N_f / df[w]) for w in df}

    # 1. Zone profiles: w0, wMid, wLast
    z_words = {"w0": [], "wMid": [], "wLast": []}
    for f in folios:
        for ln in folio_lines[f]:
            z_words["w0"].append(ln[0][0])
            z_words["wMid"].append(ln[len(ln) // 2][0])
            z_words["wLast"].append(ln[-1][0])

    profiles = {}
    for z, ws in z_words.items():
        n = max(len(ws), 1)
        profiles[z] = {
            "n_tokens": len(ws),
            "ttr": round(len(set(ws)) / n, 4),
            "global_hapax_pct": round(100.0 * sum(1 for w in ws if global_wc[w] == 1) / n, 2),
            "mean_idf_bits": round(float(np.mean([idf.get(w, 0.0) for w in ws])), 3),
            "mean_word_len": round(float(np.mean([len(w) for w in ws])), 2),
        }

    # 2. Within-folio line-shuffle tests for wLast(k) suffix:
    #    (a) own-line interior w1..wLast-2(k) match
    #    (b) next-line interior w1..wLast-1(k+1) match
    #    (c) vertical wLast(k) == wLast(k+1) repeat
    def _metrics(f_dict):
        own_h = own_t = 0
        nxt_h = nxt_t = 0
        vert_h = vert_t = 0
        for f in folios:
            lns = f_dict[f]
            for i, ln in enumerate(lns):
                s_last = ln[-1][1]
                for _, s_in in ln[1:-1]:
                    own_t += 1
                    if s_last == s_in:
                        own_h += 1
                if i + 1 < len(lns):
                    vert_t += 1
                    if s_last == lns[i + 1][-1][1]:
                        vert_h += 1
                    for _, s_nx in lns[i + 1][1:-1]:
                        nxt_t += 1
                        if s_last == s_nx:
                            nxt_h += 1
        return own_h / max(own_t, 1), nxt_h / max(nxt_t, 1), vert_h / max(vert_t, 1)

    obs_own, obs_nxt, obs_vert = _metrics(folio_lines)

    # Shuffle wLast across lines within each folio (for own-line & vertical) and shuffle line order (for next-line)
    rng = random.Random(seed)
    n_own, n_nxt, n_vert = [], [], []
    for _ in range(1000):
        f_sh_wlast = {}
        f_sh_order = {}
        for f in folios:
            lns = folio_lines[f]
            lasts = [ln[-1] for ln in lns]
            rng.shuffle(lasts)
            f_sh_wlast[f] = [ln[:-1] + [lasts[i]] for i, ln in enumerate(lns)]
            lns2 = list(lns)
            rng.shuffle(lns2)
            f_sh_order[f] = lns2
        mo, _, mv = _metrics(f_sh_wlast)
        _, mn, _ = _metrics(f_sh_order)
        n_own.append(mo)
        n_nxt.append(mn)
        n_vert.append(mv)

    def _pack(obs_v, arr):
        a = np.array(arr)
        nm = float(np.mean(a))
        p_gt = (1 + sum(x >= obs_v - 1e-12 for x in a)) / 1001.0
        p_lt = (1 + sum(x <= obs_v + 1e-12 for x in a)) / 1001.0
        return {
            "obs_pct": round(obs_v * 100.0, 2),
            "null_pct": round(nm * 100.0, 2),
            "ratio": round(obs_v / max(nm, 1e-9), 3),
            "perm_p_gt": round(float(p_gt), 4),
            "perm_p_lt": round(float(p_lt), 4),
        }

    return {
        "n_folios": len(folios),
        "zone_profiles": profiles,
        "wLast_own_line_summary_suffix_match": _pack(obs_own, n_own),
        "wLast_next_line_preview_suffix_match": _pack(obs_nxt, n_nxt),
        "wLast_vertical_suffix_repeat": _pack(obs_vert, n_vert),
    }


def run_exp469() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    global_wc = Counter(t.word for ln in lines_obj for t in ln.tokens)
    sec_lines = {
        "Herbal_A_S1": defaultdict(list),
        "Balneo_S2": defaultdict(list),
        "Q20_Recipes_S3": defaultdict(list),
    }

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        sec = None
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            sec = "Herbal_A_S1"
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            sec = "Balneo_S2"
        elif 103 <= fn <= 116 and str(ln.hand) == "3":
            sec = "Q20_Recipes_S3"
        if sec:
            sec_lines[sec][ln.folio].append([(w, _extract_5slots(w, sub_map)[4]) for w in ws])

    result = {
        "experiment": "Exp469",
        "Herbal_A_S1": _eval_section(sec_lines["Herbal_A_S1"], global_wc, seed=4691),
        "Balneo_S2": _eval_section(sec_lines["Balneo_S2"], global_wc, seed=4692),
        "Q20_Recipes_S3": _eval_section(sec_lines["Q20_Recipes_S3"], global_wc, seed=4693),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp469 (Right-Margin wLast Anatomy: Summary vs Preview vs Openness) saved to {OUT_JSON}")
    for sec in ("Herbal_A_S1", "Balneo_S2", "Q20_Recipes_S3"):
        d = result[sec]
        zp = d["zone_profiles"]
        print(f"  {sec}:")
        print(f"    Hapax%: w0={zp['w0']['global_hapax_pct']}% | wMid={zp['wMid']['global_hapax_pct']}% | wLast={zp['wLast']['global_hapax_pct']}%  |  IDF: w0={zp['w0']['mean_idf_bits']}b | wMid={zp['wMid']['mean_idf_bits']}b | wLast={zp['wLast']['mean_idf_bits']}b")
        ow = d["wLast_own_line_summary_suffix_match"]
        nx = d["wLast_next_line_preview_suffix_match"]
        vt = d["wLast_vertical_suffix_repeat"]
        print(f"    Own-line summary:  {ow['obs_pct']}% vs {ow['null_pct']}% ({ow['ratio']}x, p_gt={ow['perm_p_gt']}, p_lt={ow['perm_p_lt']})")
        print(f"    Next-line preview: {nx['obs_pct']}% vs {nx['null_pct']}% ({nx['ratio']}x, p_gt={nx['perm_p_gt']})")
        print(f"    Vert wLast repeat: {vt['obs_pct']}% vs {vt['null_pct']}% ({vt['ratio']}x, p_gt={vt['perm_p_gt']}, p_lt={vt['perm_p_lt']})")
    return result


if __name__ == "__main__":
    run_exp469()
