#!/usr/bin/env python3
"""
Exp907 ([Hole L4-2]): Split Clear-Space `s . aiin / or . aiin` vs Fused Single Words
`saiin / oraiin / daiin` — Are They Word-Spacing Variants or Distinct Grammar Frames?
=====================================================================================
Exp903 showed that even across clear '.' word spaces, `s` (Top-1 R = aiin 16.8%) and
`or` (Top-1 R = aiin 11.4%) behave completely unlike Latin prepositions (`in/et/ad`).

Direct equivalence test:
  Compare the exact distributional profile of:
    - Split clear-'.' pairs: `s . aiin`, `or . aiin`, `ol . aiin`, `ar . aiin`
    - Single fused words   : `saiin`, `oraiin`, `olaiin`, `araiin`, `daiin`
  on:
    1. Mean normalized line position (Mann-Whitney U test: Split vs Fused)
    2. Line-initial rate W_0% and line-final rate W_last%
    3. Currier B dialect share (Fisher exact test: Split vs Fused)
    4. Left-neighbor and right-neighbor overlap / cosine similarity

If Split `s . aiin` == Fused `saiin` in position, dialect, and neighbors, then the
clear '.' space is an optional internal word break (spacing variance). If they diverge
sharply (e.g., in position or dialect), they occupy distinct structural roles.

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def cosine_cnt(a: Counter, b: Counter) -> float:
    keys = set(a) | set(b)
    num = sum(a[k] * b[k] for k in keys)
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da > 0 and db > 0 else 0.0


def run_exp907() -> dict:
    print("=== Exp907 ([Hole L4-2]): Split Clear-Dot `s.aiin / or.aiin` vs Fused `saiin / oraiin` ===")
    lines_parsed, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lang = {r.folio: r.language for r in lines_parsed if r.locus_class == "P" and r.tokens}

    # Parse comma-fused clear-'.' lines with folio & language tags
    prose_lines = []
    for ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if fol not in fol_lang or (",@P" not in loc and ",+P" not in loc):
            continue
        body = re.sub(r"<[^>]*>", " ", body)
        body = re.sub(r"\{[^}]*\}", "", body)
        body = re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", body)
        body = body.replace("!", "").replace("%", "").replace("$", "")
        fused = body.replace(",", "")
        toks = [
            t.strip()
            for t in re.split(r"[\.\s]+", fused)
            if t.strip() and "?" not in t and re.match(r"^[a-z]+$", t.strip())
        ]
        if len(toks) >= 3:
            prose_lines.append((fol_lang[fol], toks))

    def collect_unit(w1: str, w2: str | None) -> dict:
        pos, left_c, right_c = [], Counter(), Counter()
        w0 = wlast = cur_a = cur_b = 0
        for lang, ws in prose_lines:
            L = len(ws)
            if w2 is None:
                for i, w in enumerate(ws):
                    if w == w1:
                        pos.append(i / max(L - 1, 1))
                        if i == 0:
                            w0 += 1
                        else:
                            left_c[ws[i - 1]] += 1
                        if i == L - 1:
                            wlast += 1
                        else:
                            right_c[ws[i + 1]] += 1
                        if lang == "A":
                            cur_a += 1
                        elif lang == "B":
                            cur_b += 1
            else:
                for i in range(L - 1):
                    if ws[i] == w1 and ws[i + 1] == w2:
                        pos.append((i + 0.5) / max(L - 1, 1))
                        if i == 0:
                            w0 += 1
                        else:
                            left_c[ws[i - 1]] += 1
                        if i + 1 == L - 1:
                            wlast += 1
                        else:
                            right_c[ws[i + 2]] += 1
                        if lang == "A":
                            cur_a += 1
                        elif lang == "B":
                            cur_b += 1
        n = len(pos)
        return {
            "n": n,
            "pos_list": pos,
            "mean_pos": round(float(np.mean(pos)), 3) if n else 0.0,
            "w0_pct": round(w0 / max(n, 1) * 100.0, 2),
            "wlast_pct": round(wlast / max(n, 1) * 100.0, 2),
            "curA": cur_a,
            "curB": cur_b,
            "curB_pct": round(cur_b / max(cur_a + cur_b, 1) * 100.0, 1),
            "left_c": left_c,
            "right_c": right_c,
        }

    pairs = [("s", "aiin", "saiin"), ("or", "aiin", "oraiin"), ("ar", "aiin", "araiin"), ("ol", "aiin", "olaiin")]
    comparisons = {}
    for w1, w2, fused_w in pairs:
        sp = collect_unit(w1, w2)
        fu = collect_unit(fused_w, None)
        p_pos = (
            float(mannwhitneyu(sp["pos_list"], fu["pos_list"], alternative="two-sided").pvalue)
            if (sp["n"] >= 3 and fu["n"] >= 3)
            else 1.0
        )
        _, p_cur = fisher_exact([[sp["curB"], sp["curA"]], [fu["curB"], fu["curA"]]])
        l_cos = round(cosine_cnt(sp["left_c"], fu["left_c"]), 3)
        r_cos = round(cosine_cnt(sp["right_c"], fu["right_c"]), 3)
        comparisons[f"{w1}.{w2}_vs_{fused_w}"] = {
            "split": {k: v for k, v in sp.items() if k not in ("pos_list", "left_c", "right_c")},
            "fused": {k: v for k, v in fu.items() if k not in ("pos_list", "left_c", "right_c")},
            "pos_diff": round(sp["mean_pos"] - fu["mean_pos"], 3),
            "pos_mw_p": p_pos,
            "curB_fisher_p": float(p_cur),
            "left_neighbor_cos": l_cos,
            "right_neighbor_cos": r_cos,
        }
        print(
            f"  [{w1}.{w2:4s} (n={sp['n']:2d}) vs {fused_w:6s} (n={fu['n']:3d})] "
            f"pos={sp['mean_pos']:.3f} vs {fu['mean_pos']:.3f} (p={p_pos:.3e}) | "
            f"W0={sp['w0_pct']:.1f}% vs {fu['w0_pct']:.1f}% | "
            f"Wlast={sp['wlast_pct']:.1f}% vs {fu['wlast_pct']:.1f}% | "
            f"CurB={sp['curB_pct']:.1f}% vs {fu['curB_pct']:.1f}% (p={p_cur:.3e})"
        )

    # Pooled Split (s/or/ar/ol . aiin) vs Pooled Fused (saiin/oraiin/araiin/olaiin)
    sp_pos_all, fu_pos_all = [], []
    sp_a = sp_b = fu_a = fu_b = 0
    for w1, w2, fused_w in pairs:
        sp = collect_unit(w1, w2)
        fu = collect_unit(fused_w, None)
        sp_pos_all.extend(sp["pos_list"])
        fu_pos_all.extend(fu["pos_list"])
        sp_a += sp["curA"]
        sp_b += sp["curB"]
        fu_a += fu["curA"]
        fu_b += fu["curB"]

    p_pool_pos = float(mannwhitneyu(sp_pos_all, fu_pos_all, alternative="two-sided").pvalue)
    _, p_pool_cur = fisher_exact([[sp_b, sp_a], [fu_b, fu_a]])
    print(
        f"  [POOLED Split (n={len(sp_pos_all)}) vs Fused (n={len(fu_pos_all)})] "
        f"pos={np.mean(sp_pos_all):.3f} vs {np.mean(fu_pos_all):.3f} (p={p_pool_pos:.3e}) | "
        f"CurB={sp_b/(sp_a+sp_b)*100:.1f}% vs {fu_b/(fu_a+fu_b)*100:.1f}% (p={p_pool_cur:.3e})"
    )

    res = {
        "experiment": "Exp907_ClearSpace_s_aiin_or_aiin_vs_Fused_saiin_oraiin_Equivalence",
        "pair_comparisons": comparisons,
        "pooled": {
            "split_n": len(sp_pos_all),
            "fused_n": len(fu_pos_all),
            "split_mean_pos": round(float(np.mean(sp_pos_all)), 3),
            "fused_mean_pos": round(float(np.mean(fu_pos_all)), 3),
            "pos_mw_p": p_pool_pos,
            "split_curB_pct": round(sp_b / max(sp_a + sp_b, 1) * 100.0, 1),
            "fused_curB_pct": round(fu_b / max(fu_a + fu_b, 1) * 100.0, 1),
            "curB_fisher_p": float(p_pool_cur),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp907_clear_space_s_aiin_or_aiin_vs_fused_saiin_oraiin_context_equivalence.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp907()
