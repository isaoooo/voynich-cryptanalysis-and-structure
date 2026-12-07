#!/usr/bin/env python3
"""
Exp882 ([Hole L3-2]): Physical Layout Collision Test — Illustration Wrap (<->)
& Short-Line Compression Audit (Vorlage Copying vs On-the-Fly Line Synthesis)
=============================================================================
Across 627 prose lines in MS 408, the text collides mid-line with a pre-drawn
illustration (<-> in ZL3b-n.txt), stops, skips over the drawing, and resumes
on the right side.

This is a clean natural experiment separating:
  - H_Vorlage (Faithful copying of an existing continuous text): hitting a
    drawing mid-line (<->) is NOT a record boundary, so:
      (1) the word immediately BEFORE <-> should match normal interior words
          (NO -m / -y_bare line-closer surge, NO word-length compression),
      (2) the word immediately AFTER <-> should match normal interior words
          (NO W_0 opener surge),
      (3) R3(pre-gap) -> R1(post-gap) seam MI should remain INTACT (like
          within-line pairs, NOT reset to ~0 like right-margin line wraps!).
  - H_Dynamic (On-the-fly generation/adaptation to physical ink segments):
    hitting a drawing (<->) resets the seam or triggers edge morphology!

We also test Short Lines (3..5 words) vs Long Lines (9+ words) for word-length
and suffix-closer compression.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    mutual_info,
    strip_with_rings,
)


def clean_toks(s: str) -> list[str]:
    txt = re.sub(r"<[^>]*>", "", s)
    txt = re.sub(r"\{[^}]*\}", "", txt)
    txt = re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", txt)
    out = []
    for tok in re.split(r"[.,=\s]+", txt):
        tok = re.sub(r"[!?*%$-]", "", tok).strip()
        if tok:
            out.append(tok)
    return out


def run_exp882() -> dict:
    print("=== Exp882 ([Hole L3-2]): Illustration Collision (<->) & Short-Line Physical Constraint Audit ===")
    raw_lines = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines()

    parsed_prose = []  # (fol, is_cont, left_ws, right_ws_or_None)
    all_ws = []
    for ln in raw_lines:
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if ",@P" not in loc and ",+P" not in loc and ",P" not in loc:
            continue
        is_cont = "+P" in loc
        if "<->" in body:
            parts = body.split("<->", 1)
            l_ws = clean_toks(parts[0])
            r_ws = clean_toks(parts[1])
            if l_ws and r_ws:
                parsed_prose.append((fol, is_cont, l_ws, r_ws))
                all_ws.extend(l_ws + r_ws)
        else:
            ws = clean_toks(body)
            if ws:
                parsed_prose.append((fol, is_cont, ws, None))
                all_ws.extend(ws)

    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    pre_gap, post_gap = [], []
    interior, w0_list, wlast_list = [], [], []
    inline_pairs, gap_pairs, wrap_pairs = [], [], []
    short_line_ws, long_line_ws = [], []

    for i, (fol, ic, l_ws, r_ws) in enumerate(parsed_prose):
        full_ws = l_ws + (r_ws if r_ws is not None else [])
        n = len(full_ws)
        if 3 <= n <= 5:
            short_line_ws.extend(full_ws)
        elif n >= 9:
            long_line_ws.extend(full_ws)

        if n >= 2:
            w0_list.append(full_ws[0])
            wlast_list.append(full_ws[-1])

        if r_ws is not None:
            pre_gap.append(l_ws[-1])
            post_gap.append(r_ws[0])
            tr_l = [strip_with_rings(w, r1_s, r3_s) for w in l_ws]
            tr_r = [strip_with_rings(w, r1_s, r3_s) for w in r_ws]
            gap_pairs.append((tr_l[-1][2], tr_r[0][0]))
            for j in range(len(tr_l) - 1):
                inline_pairs.append((tr_l[j][2], tr_l[j + 1][0]))
            for j in range(len(tr_r) - 1):
                inline_pairs.append((tr_r[j][2], tr_r[j + 1][0]))
            # Interior excluding pre_gap, post_gap, w0, wlast
            interior.extend(l_ws[1:-1] + r_ws[1:-1])
        else:
            tr = [strip_with_rings(w, r1_s, r3_s) for w in l_ws]
            for j in range(len(tr) - 1):
                inline_pairs.append((tr[j][2], tr[j + 1][0]))
            if n >= 3:
                interior.extend(l_ws[1:-1])

        # Line wrap pair
        if i + 1 < len(parsed_prose):
            nf, nic, nl_ws, _ = parsed_prose[i + 1]
            if nf == fol and nic and full_ws and nl_ws:
                t_end = strip_with_rings(full_ws[-1], r1_s, r3_s)
                t_beg = strip_with_rings(nl_ws[0], r1_s, r3_s)
                wrap_pairs.append((t_end[2], t_beg[0]))

    def rate_m(ws):
        return sum(1 for w in ws if w.endswith("m")), len(ws)

    def rate_y(ws):
        return sum(1 for w in ws if w.endswith("y") and not w.endswith(("dy", "ey"))), len(ws)

    def rate_w0_opener(ws):
        # Line-initial markers: starts with p, f, s (non-sh), or o-
        return sum(1 for w in ws if w.startswith(("p", "f")) or (w.startswith("s") and not w.startswith("sh"))), len(ws)

    # 1. Pre-gap vs Interior vs W_last
    m_pre, n_pre = rate_m(pre_gap)
    m_int, n_int = rate_m(interior)
    m_wl, n_wl = rate_m(wlast_list)
    or_m_pre_int, p_m_pre_int = fisher_exact([[m_pre, n_pre - m_pre], [m_int, n_int - m_int]])
    or_m_pre_wl, p_m_pre_wl = fisher_exact([[m_pre, n_pre - m_pre], [m_wl, n_wl - m_wl]])

    y_pre, _ = rate_y(pre_gap)
    y_int, _ = rate_y(interior)
    y_wl, _ = rate_y(wlast_list)
    or_y_pre_int, p_y_pre_int = fisher_exact([[y_pre, n_pre - y_pre], [y_int, n_int - y_int]])

    # 2. Post-gap vs Interior vs W_0
    o_post, n_post = rate_w0_opener(post_gap)
    o_int, _ = rate_w0_opener(interior)
    o_w0, n_w0 = rate_w0_opener(w0_list)
    or_o_post_int, p_o_post_int = fisher_exact([[o_post, n_post - o_post], [o_int, n_int - o_int]])
    or_o_post_w0, p_o_post_w0 = fisher_exact([[o_post, n_post - o_post], [o_w0, n_w0 - o_w0]])

    # 3. Word lengths: Pre-gap vs Interior, Short-lines vs Long-lines
    len_pre = [len(w) for w in pre_gap]
    len_int = [len(w) for w in interior]
    len_wl = [len(w) for w in wlast_list]
    _, p_len_pre = mannwhitneyu(len_pre, len_int, alternative="two-sided")
    len_sh = [len(w) for w in short_line_ws]
    len_lg = [len(w) for w in long_line_ws]
    _, p_len_sl = mannwhitneyu(len_sh, len_lg, alternative="two-sided")

    # 4. R3->R1 Seam MI across <-> gap vs Within-Line vs Right-Margin Line Wrap
    rng = np.random.default_rng(882)

    def seam_stats(pairs, n_perm=500):
        obs = mutual_info(pairs)
        xs = [x for x, _ in pairs]
        ys = np.array([y for _, y in pairs])
        nulls = [mutual_info(list(zip(xs, rng.permutation(ys).tolist()))) for _ in range(n_perm)]
        mu = float(np.mean(nulls))
        sd = max(float(np.std(nulls)), 1e-6)
        exc = obs - mu
        z = exc / sd
        p = (sum(1 for v in nulls if v >= obs) + 1) / (n_perm + 1)
        return round(exc, 5), round(z, 2), round(p, 4)

    in_exc, in_z, in_p = seam_stats(inline_pairs, n_perm=200)
    gp_exc, gp_z, gp_p = seam_stats(gap_pairs, n_perm=500)
    wr_exc, wr_z, wr_p = seam_stats(wrap_pairs, n_perm=200)
    gap_ret_pct = round(100.0 * gp_exc / max(in_exc, 1e-6), 1)
    wrap_ret_pct = round(100.0 * wr_exc / max(in_exc, 1e-6), 1)

    print(f"  Gap lines analyzed: n={n_pre}")
    print(f"  -m Closer Rate:  Pre-Gap={100*m_pre/n_pre:.2f}% | Interior={100*m_int/n_int:.2f}% (OR={or_m_pre_int:.2f}, p={p_m_pre_int:.2e}) | W_last={100*m_wl/n_wl:.2f}% (OR={or_m_pre_wl:.2f})")
    print(f"  -y_bare Rate:    Pre-Gap={100*y_pre/n_pre:.2f}% | Interior={100*y_int/n_int:.2f}% (OR={or_y_pre_int:.2f}, p={p_y_pre_int:.2e}) | W_last={100*y_wl/n_wl:.2f}%")
    print(f"  W_0 Opener Rate: Post-Gap={100*o_post/n_post:.2f}% | Interior={100*o_int/n_int:.2f}% (OR={or_o_post_int:.2f}, p={p_o_post_int:.2e}) | W_0={100*o_w0/n_w0:.2f}% (OR={or_o_post_w0:.2f})")
    print(f"  Mean Word Len:   Pre-Gap={np.mean(len_pre):.3f} vs Interior={np.mean(len_int):.3f} (MW p={p_len_pre:.2e}) | W_last={np.mean(len_wl):.3f}")
    print(f"  Short vs Long:   Short(3-5w)={np.mean(len_sh):.3f} vs Long(9+w)={np.mean(len_lg):.3f} (MW p={p_len_sl:.2e})")
    print(f"  R3->R1 Seam MI:  InLine=+{in_exc:.4f}b (z={in_z:+.1f}) | Across-<->=+{gp_exc:.4f}b (z={gp_z:+.2f}, p={gp_p:.4f}, ret={gap_ret_pct}%) | LineWrap=+{wr_exc:.4f}b (ret={wrap_ret_pct}%)")

    out = {
        "experiment": "Exp882_Illustration_Collision_Gap_and_ShortLine_Physical_Constraint_Audit",
        "n_gap_lines": n_pre,
        "pre_gap_m_closer": {
            "pre_gap_pct": round(100.0 * m_pre / n_pre, 2),
            "interior_pct": round(100.0 * m_int / n_int, 2),
            "wlast_pct": round(100.0 * m_wl / n_wl, 2),
            "or_vs_interior": round(float(or_m_pre_int), 3),
            "p_vs_interior": float(p_m_pre_int),
            "or_vs_wlast": round(float(or_m_pre_wl), 3),
            "p_vs_wlast": float(p_m_pre_wl),
        },
        "pre_gap_y_bare": {
            "pre_gap_pct": round(100.0 * y_pre / n_pre, 2),
            "interior_pct": round(100.0 * y_int / n_int, 2),
            "wlast_pct": round(100.0 * y_wl / n_wl, 2),
            "or_vs_interior": round(float(or_y_pre_int), 3),
            "p_vs_interior": float(p_y_pre_int),
        },
        "post_gap_w0_opener": {
            "post_gap_pct": round(100.0 * o_post / n_post, 2),
            "interior_pct": round(100.0 * o_int / n_int, 2),
            "w0_pct": round(100.0 * o_w0 / n_w0, 2),
            "or_vs_interior": round(float(or_o_post_int), 3),
            "p_vs_interior": float(p_o_post_int),
            "or_vs_w0": round(float(or_o_post_w0), 3),
        },
        "word_length": {
            "pre_gap_mean": round(float(np.mean(len_pre)), 3),
            "interior_mean": round(float(np.mean(len_int)), 3),
            "wlast_mean": round(float(np.mean(len_wl)), 3),
            "pre_vs_int_p": float(p_len_pre),
            "short_line_mean": round(float(np.mean(len_sh)), 3),
            "long_line_mean": round(float(np.mean(len_lg)), 3),
            "short_vs_long_p": float(p_len_sl),
        },
        "seam_mi_across_gap": {
            "inline_excess_bits": in_exc,
            "inline_z": in_z,
            "across_gap_excess_bits": gp_exc,
            "across_gap_z": gp_z,
            "across_gap_p": gp_p,
            "across_gap_retention_pct": gap_ret_pct,
            "line_wrap_excess_bits": wr_exc,
            "line_wrap_retention_pct": wrap_ret_pct,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp882_illustration_collision_gap_and_shortline_physical_constraint_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp882()
