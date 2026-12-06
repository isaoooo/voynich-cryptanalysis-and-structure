#!/usr/bin/env python3
"""
Exp662 (堅実1・W4): Peeling Line-Final Pure `-y_bare` — Stem-Collapse vs Independent Lexical Class
==================================================================================================
Exp661 proved that pure `-y_bare` (excluding `-dy/-edy/-ey/-eey` and `-m/-g`) is a universal second
line-closing suffix across 7/7 prefix families (18.52% at W_last vs 8.76% interior, OR=2.366, p=4.0e-74).
In Exp470, stripping `-m` from W_last words collapsed 66.0% back into attested interior stems.
Does stripping `-y` from W_last pure `-y_bare` words do the same — or are they an independent class?

Tests:
  1. Direct Peel-Collapse Rate (`w[:-1]` attested in interior prose vocabulary):
     - Target: `W_last` pure `-y_bare` (len >= 3)
     - Control A: Interior pure `-y_bare` (len >= 3)
     - Control B: `W_last` `-m` words (`w[:-1]` or `w[:-1]+'n'` in interior prose, replicating Exp470)
     - Control C: `W_last` `-dy/-ey` words (`w[:-1]` in interior prose)
     Computed both token-weighted and type-weighted, plus blind Odd/Even folio splits!
  2. Pre-`-y` Character (`w[-2]`) Breakdown at `W_last` vs Interior:
     Separating COMPLETE-WORD stems (`-l, -r, -n`: `oly, aly, ory, ary, daiiny, sory`) vs
     GALLO-STEMS (`-k, -t`: `oky, oty, choky`) vs OTHER (`-o, -a, -h, -s`).
  3. Exact Paired Complete-Stem Test (`X+y` vs bare `X` at `W_last` vs Interior):
     For all interior words `X` (freq >= 10) where `X+y` is pure `-y_bare` (freq >= 5), test whether
     `X+y` is enriched at `W_last` over bare `X` (paired Wilcoxon + pooled Fisher exact + Odd->Even).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def is_ybare(w: str) -> bool:
    if not w.endswith("y"):
        return False
    if w.endswith(("edy", "eedy", "ey", "eey", "dy")):
        return False
    return True


def is_dy_ey(w: str) -> bool:
    return w.endswith(("edy", "eedy", "ey", "eey", "dy"))


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def pre_y_group(ch: str) -> str:
    if ch in ("l", "r", "n"):
        return "complete_lrn"
    if ch in ("k", "t"):
        return "gallows_kt"
    if ch in ("o", "a"):
        return "vowel_oa"
    return "other_char"


def run_exp662() -> dict:
    print("=" * 72)
    print("EXP 662: PEELING LINE-FINAL PURE -y_bare — STEM COLLAPSE VS LEXICAL CLASS")
    print("=" * 72)

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Build interior prose vocabulary (all words NOT at W_last) + odd/even split vocabs
    int_vocab = Counter()
    int_vocab_odd = Counter()
    int_vocab_even = Counter()
    wl_vocab = Counter()
    wl_vocab_odd = Counter()
    wl_vocab_even = Counter()

    wl_yb, int_yb = [], []
    wl_m, wl_dyey = [], []

    for ln in lines:
        if ln.locus_class != "P" or len(ln.tokens) < 2:
            continue
        is_odd = (folio_num(ln.folio) % 2 == 1)
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            is_wl = (j == L - 1)
            if is_wl:
                wl_vocab[w] += 1
                (wl_vocab_odd if is_odd else wl_vocab_even)[w] += 1
                if len(w) >= 3:
                    if is_ybare(w):
                        wl_yb.append((w, is_odd))
                    elif w.endswith("m"):
                        wl_m.append((w, is_odd))
                    elif is_dy_ey(w):
                        wl_dyey.append((w, is_odd))
            else:
                int_vocab[w] += 1
                (int_vocab_odd if is_odd else int_vocab_even)[w] += 1
                if len(w) >= 3 and is_ybare(w):
                    int_yb.append((w, is_odd))

    def peel_stats(items: list[tuple[str, bool]], allow_plus_n: bool = False) -> dict:
        tot = len(items)
        hits = 0
        hits_f5 = 0
        odd_h, odd_n, ev_h, ev_n = 0, 0, 0, 0
        types = set(w for w, _ in items)
        t_hits = 0
        for w, is_o in items:
            stem = w[:-1]
            ok = (stem in int_vocab) or (allow_plus_n and (stem + "n") in int_vocab)
            ok5 = (int_vocab[stem] >= 5) or (allow_plus_n and int_vocab[stem + "n"] >= 5)
            hits += int(ok)
            hits_f5 += int(ok5)
            # Cross-split vocabulary check (Odd tested against Even vocab, Even against Odd!)
            cv = int_vocab_even if is_o else int_vocab_odd
            ok_cv = (stem in cv) or (allow_plus_n and (stem + "n") in cv)
            if is_o:
                odd_n += 1
                odd_h += int(ok_cv)
            else:
                ev_n += 1
                ev_h += int(ok_cv)
        for w in types:
            stem = w[:-1]
            if (stem in int_vocab) or (allow_plus_n and (stem + "n") in int_vocab):
                t_hits += 1
        return {
            "n_tokens": tot,
            "collapse_hits": hits,
            "collapse_pct": round(100.0 * hits / max(1, tot), 2),
            "collapse_freq5_pct": round(100.0 * hits_f5 / max(1, tot), 2),
            "n_types": len(types),
            "type_collapse_pct": round(100.0 * t_hits / max(1, len(types)), 2),
            "odd_cross_pct": round(100.0 * odd_h / max(1, odd_n), 2),
            "even_cross_pct": round(100.0 * ev_h / max(1, ev_n), 2),
        }

    st_wl_yb = peel_stats(wl_yb, allow_plus_n=False)
    st_int_yb = peel_stats(int_yb, allow_plus_n=False)
    st_wl_m = peel_stats(wl_m, allow_plus_n=True)
    st_wl_dy = peel_stats(wl_dyey, allow_plus_n=False)

    or_wl_vs_int, p_wl_vs_int = fisher_exact([
        [st_wl_yb["collapse_hits"], st_wl_yb["n_tokens"] - st_wl_yb["collapse_hits"]],
        [st_int_yb["collapse_hits"], st_int_yb["n_tokens"] - st_int_yb["collapse_hits"]],
    ])
    or_wl_vs_dy, p_wl_vs_dy = fisher_exact([
        [st_wl_yb["collapse_hits"], st_wl_yb["n_tokens"] - st_wl_yb["collapse_hits"]],
        [st_wl_dy["collapse_hits"], st_wl_dy["n_tokens"] - st_wl_dy["collapse_hits"]],
    ])

    print(f"  W_last pure -y_bare : {st_wl_yb['collapse_pct']:5.2f}% ({st_wl_yb['collapse_hits']}/{st_wl_yb['n_tokens']}) | types={st_wl_yb['type_collapse_pct']:.1f}% | O/E cross={st_wl_yb['odd_cross_pct']:.1f}%/{st_wl_yb['even_cross_pct']:.1f}%")
    print(f"  Interior pure -y_b  : {st_int_yb['collapse_pct']:5.2f}% ({st_int_yb['collapse_hits']}/{st_int_yb['n_tokens']}) | vs W_last OR={or_wl_vs_int:.3f}, p={p_wl_vs_int:.3e}")
    print(f"  W_last -m (Exp470)  : {st_wl_m['collapse_pct']:5.2f}% ({st_wl_m['collapse_hits']}/{st_wl_m['n_tokens']})")
    print(f"  W_last -dy/-ey ctrl : {st_wl_dy['collapse_pct']:5.2f}% ({st_wl_dy['collapse_hits']}/{st_wl_dy['n_tokens']}) | vs W_last y_bare OR={or_wl_vs_dy:.3f}, p={p_wl_vs_dy:.3e}")

    # 2. Pre-`-y` character breakdown (`w[-2]`) at W_last vs Interior
    pre_wl = Counter(w[-2] for w, _ in wl_yb)
    pre_int = Counter(w[-2] for w, _ in int_yb)
    grp_wl = Counter(pre_y_group(w[-2]) for w, _ in wl_yb)
    grp_int = Counter(pre_y_group(w[-2]) for w, _ in int_yb)
    n_wl, n_int = len(wl_yb), len(int_yb)

    pre_group_out = {}
    print("\n  Pre-`-y` Character Groups (W_last vs Interior pure -y_bare):")
    for g in ["complete_lrn", "gallows_kt", "vowel_oa", "other_char"]:
        a, b = grp_wl[g], n_wl - grp_wl[g]
        c, d = grp_int[g], n_int - grp_int[g]
        or_g, p_g = fisher_exact([[a, b], [c, d]])
        # Also compute peel collapse rate inside this group at W_last
        sub_wl = [(w, o) for w, o in wl_yb if pre_y_group(w[-2]) == g]
        sub_hit = sum(1 for w, _ in sub_wl if w[:-1] in int_vocab)
        pre_group_out[g] = {
            "wlast_n": a, "wlast_pct": round(100.0 * a / max(1, n_wl), 2),
            "int_n": c, "int_pct": round(100.0 * c / max(1, n_int), 2),
            "or": round(float(or_g), 3), "p": float(f"{p_g:.4g}"),
            "wlast_collapse_pct": round(100.0 * sub_hit / max(1, len(sub_wl)), 2),
        }
        print(f"    {g:14s}: W_last={pre_group_out[g]['wlast_pct']:5.2f}% vs Int={pre_group_out[g]['int_pct']:5.2f}% | OR={or_g:.3f} (p={p_g:.2e}) | collapse={pre_group_out[g]['wlast_collapse_pct']:.1f}%")

    # Top individual pre-y chars
    top_chars = {}
    for ch in ["l", "r", "n", "k", "t", "o", "a", "h", "s"]:
        a, c = pre_wl[ch], pre_int[ch]
        or_c, p_c = fisher_exact([[a, n_wl - a], [c, n_int - c]])
        top_chars[ch] = {
            "wlast_n": a, "wlast_pct": round(100.0 * a / max(1, n_wl), 2),
            "int_n": c, "int_pct": round(100.0 * c / max(1, n_int), 2),
            "or": round(float(or_c), 3), "p": float(f"{p_c:.4g}"),
        }

    # 3. Exact Paired Complete-Stem Test (`X+y` vs bare `X` at W_last vs Interior)
    pairs = []
    p_xy_wl = p_xy_int = p_x_wl = p_x_int = 0
    odd_diffs, even_diffs = [], []
    for x, cnt_int in sorted(int_vocab.items(), key=lambda kv: -kv[1]):
        if cnt_int < 10 or len(x) < 2:
            continue
        xy = x + "y"
        if not is_ybare(xy):
            continue
        xy_tot = wl_vocab[xy] + int_vocab[xy]
        if xy_tot < 5:
            continue
        x_wl, x_in = wl_vocab[x], int_vocab[x]
        xy_wl, xy_in = wl_vocab[xy], int_vocab[xy]
        r_x = x_wl / (x_wl + x_in)
        r_xy = xy_wl / (xy_wl + xy_in)
        or_p, p_p = fisher_exact([[xy_wl, xy_in], [x_wl, x_in]])
        p_xy_wl += xy_wl
        p_xy_int += xy_in
        p_x_wl += x_wl
        p_x_int += x_in
        # Odd/Even check
        xo_tot = wl_vocab_odd[x] + int_vocab_odd[x]
        xyo_tot = wl_vocab_odd[xy] + int_vocab_odd[xy]
        xe_tot = wl_vocab_even[x] + int_vocab_even[x]
        xye_tot = wl_vocab_even[xy] + int_vocab_even[xy]
        if xo_tot >= 3 and xyo_tot >= 2 and xe_tot >= 3 and xye_tot >= 2:
            odd_diffs.append((wl_vocab_odd[xy] / xyo_tot) - (wl_vocab_odd[x] / xo_tot))
            even_diffs.append((wl_vocab_even[xy] / xye_tot) - (wl_vocab_even[x] / xe_tot))
        pairs.append({
            "stem": x, "xy": xy, "pre_ch": x[-1],
            "x_wlast_pct": round(100.0 * r_x, 2), "xy_wlast_pct": round(100.0 * r_xy, 2),
            "delta_pp": round(100.0 * (r_xy - r_x), 2),
            "x_n": x_wl + x_in, "xy_n": xy_tot,
            "or": round(float(or_p), 3), "p": float(f"{p_p:.4g}"),
        })

    diffs = [p["xy_wlast_pct"] - p["x_wlast_pct"] for p in pairs]
    n_pos = sum(1 for d in diffs if d > 0)
    w_stat, p_wilc = wilcoxon(diffs) if len(diffs) >= 6 else (0.0, 1.0)
    or_pool, p_pool = fisher_exact([[p_xy_wl, p_xy_int], [p_x_wl, p_x_int]])
    r_oe, p_oe = spearmanr(odd_diffs, even_diffs) if len(odd_diffs) >= 5 else (0.0, 1.0)

    print(f"\n  Paired Complete-Stem Test (N={len(pairs)} stems, X freq>=10, X+y freq>=5):")
    print(f"    X+y > X at W_last : {n_pos}/{len(pairs)} stems ({100.0*n_pos/max(1,len(pairs)):.1f}%) | Wilcoxon p={p_wilc:.3e}")
    print(f"    Pooled X+y vs X   : {100.0*p_xy_wl/(p_xy_wl+p_xy_int):.2f}% vs {100.0*p_x_wl/(p_x_wl+p_x_int):.2f}% | OR={or_pool:.3f}, p={p_pool:.3e}")
    print(f"    Odd->Even stem r  : r={r_oe:+.3f} (p={p_oe:.3e}, n={len(odd_diffs)} stems)")
    for p in sorted(pairs, key=lambda d: -d["xy_n"])[:10]:
        print(f"      {p['stem']:8s} -> {p['xy']:9s}: {p['x_wlast_pct']:5.1f}% -> {p['xy_wlast_pct']:5.1f}% ({p['delta_pp']:+5.1f} pp, n={p['xy_n']}, OR={p['or']:.2f})")

    out = {
        "experiment": "Exp662: Peeling Line-Final Pure -y_bare — Stem-Collapse vs Independent Lexical Class",
        "peel_collapse_rates": {
            "wlast_ybare": st_wl_yb,
            "interior_ybare": st_int_yb,
            "wlast_m_ref": st_wl_m,
            "wlast_dyey_ctrl": st_wl_dy,
            "wlast_vs_interior_ybare": {"or": round(float(or_wl_vs_int), 3), "p": float(f"{p_wl_vs_int:.4g}")},
            "wlast_ybare_vs_dyey": {"or": round(float(or_wl_vs_dy), 3), "p": float(f"{p_wl_vs_dy:.4g}")},
        },
        "pre_y_groups": pre_group_out,
        "pre_y_chars": top_chars,
        "paired_complete_stems": {
            "n_stems": len(pairs),
            "n_enriched_at_wlast": n_pos,
            "pct_enriched": round(100.0 * n_pos / max(1, len(pairs)), 2),
            "wilcoxon_p": float(f"{p_wilc:.4g}"),
            "pooled_xy_wlast_pct": round(100.0 * p_xy_wl / max(1, p_xy_wl + p_xy_int), 2),
            "pooled_x_wlast_pct": round(100.0 * p_x_wl / max(1, p_x_wl + p_x_int), 2),
            "pooled_or": round(float(or_pool), 3),
            "pooled_p": float(f"{p_pool:.4g}"),
            "odd_even_r": round(float(r_oe), 4),
            "odd_even_p": float(f"{p_oe:.4g}"),
            "odd_even_n": len(odd_diffs),
            "top_pairs": sorted(pairs, key=lambda d: -d["xy_n"])[:20],
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp662_peeling_line_final_pure_ybare_stem_collapse.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp662()
