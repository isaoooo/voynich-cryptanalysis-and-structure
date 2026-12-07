#!/usr/bin/env python3
"""
Exp969 ([Hole L4-2]): Direct Audit of Marginalia Folios (`f17r`, `f66r`, `f116v`)
and `f66r` Key-Column Words vs the 33 Priority Physical Anchors
=================================================================================
MS 408 contains exactly 3 extraneous Voynichese marginalia lines (`@Lx`) in
`ZL3b-n.txt` adjacent to Latin/German-like marginalia:
  - `f17r @Lx` (2 words: `oteeeon, oiil`)
  - `f66r @Lx` (5 words: `otcheo, daiin, chty, ykees, cheg`)
  - `f116v @Lx` (2 words: `oror, sheey`)
Plus `f66r`'s 15-word vertical left-margin `@L0/+L0` column adjacent to the
marginalia `der musz` (`rary, rals, qor, dary, ykeol, saly, ...`).

Direct Layer-4 crib audit:
  Do these marginalia-adjacent Voynich words match (exact stripped core stem or
  Lev<=1) our 33 priority physical anchors (`Exp961`, especially the 5 dual-
  channel anchors `ees, eod, eol, eos, kee`) at a rate above the manuscript-wide
  label baseline (all other `@L*` multi-char tokens)?

Honest reporting whether enriched or NULL. Zero historical plaintext words claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        ndp = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            ndp[j] = min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + (ca != cb))
        dp = ndp
    return dp[-1]


def run_exp969() -> dict:
    print("=== Exp969 ([Hole L4-2]): Marginalia (`@Lx` + `f66r` Key-Column) Audit vs 33 Anchors ===")
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    anchor33 = {a["stem"]: a["channel"] for a in r961["anchors"]}
    dual5 = set(r961["counts"]["overlap_stems"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    prose_word_cnt = Counter(all_p_ws)
    prose_stem_cnt = Counter(strip_core(w) for w in all_p_ws)

    def inspect_token(folio: str, ltype: str, w: str) -> dict:
        st = strip_core(w)
        exact = st in anchor33
        is_dual = st in dual5
        lev1_hits = sorted(a for a in anchor33 if lev(st, a) == 1)
        return {
            "folio": folio,
            "locus_type": ltype,
            "word": w,
            "core_stem": st,
            "exact_anchor33": exact,
            "anchor_channel": anchor33.get(st, None),
            "exact_dual5": is_dual,
            "lev1_anchor33": lev1_hits[:5],
            "has_lev_le_1": exact or bool(lev1_hits),
            "prose_word_freq": prose_word_cnt[w],
            "prose_stem_freq": prose_stem_cnt[st],
        }

    lx_items = []
    f66r_col_items = []
    bg_label_items = []

    for r in lines:
        if r.locus_class != "L":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if "Lx" in r.locus_type:
            for w in ws:
                lx_items.append(inspect_token(r.folio, r.locus_type, w))
        elif r.folio == "f66r" and r.locus_type in ("@L0", "+L0"):
            for w in ws:
                if len(w) >= 2:  # exclude single-char vertical key letters
                    f66r_col_items.append(inspect_token(r.folio, r.locus_type, w))
        else:
            for w in ws:
                if len(w) >= 2:
                    bg_label_items.append(inspect_token(r.folio, r.locus_type, w))

    def summarize(group: list[dict], bg: list[dict], name: str) -> dict:
        n = len(group)
        ex = sum(1 for x in group if x["exact_anchor33"])
        du = sum(1 for x in group if x["exact_dual5"])
        l1 = sum(1 for x in group if x["has_lev_le_1"])

        bn = len(bg)
        b_ex = sum(1 for x in bg if x["exact_anchor33"])
        b_du = sum(1 for x in bg if x["exact_dual5"])
        b_l1 = sum(1 for x in bg if x["has_lev_le_1"])

        or_ex, p_ex = fisher_exact([[ex, n - ex], [b_ex, bn - b_ex]])
        or_du, p_du = fisher_exact([[du, n - du], [b_du, bn - b_du]])
        or_l1, p_l1 = fisher_exact([[l1, n - l1], [b_l1, bn - b_l1]])
        print(
            f"  {name:18s} (n={n:2d}): Exact33={ex:2d}/{n:2d} ({ex/n*100:5.1f}% vs bg {b_ex/bn*100:4.1f}%, OR={or_ex:.2f}, p={p_ex:.4f}) | "
            f"Dual5={du}/{n} ({du/n*100:4.1f}% vs {b_du/bn*100:4.1f}%, p={p_du:.4f}) | "
            f"Lev<=1={l1}/{n} ({l1/n*100:5.1f}% vs {b_l1/bn*100:4.1f}%, p={p_l1:.4f})"
        )
        return {
            "n_tokens": n,
            "exact_anchor33_hits": ex,
            "exact_anchor33_pct": round(ex / n * 100.0, 2),
            "bg_exact_anchor33_pct": round(b_ex / bn * 100.0, 2),
            "exact_or": round(float(or_ex), 3),
            "exact_p": round(float(p_ex), 4),
            "exact_dual5_hits": du,
            "exact_dual5_pct": round(du / n * 100.0, 2),
            "bg_dual5_pct": round(b_du / bn * 100.0, 2),
            "dual5_p": round(float(p_du), 4),
            "lev_le_1_hits": l1,
            "lev_le_1_pct": round(l1 / n * 100.0, 2),
            "bg_lev_le_1_pct": round(b_l1 / bn * 100.0, 2),
            "lev_le_1_p": round(float(p_l1), 4),
        }

    s_lx = summarize(lx_items, bg_label_items, "All_@Lx (3 fols)")
    s_f66 = summarize(f66r_col_items, bg_label_items, "f66r_KeyCol_@L0")
    s_comb = summarize(lx_items + f66r_col_items, bg_label_items, "Combined_Marg24")

    print("  --- Exact Anchor33 Hits in Marginalia / f66r Key-Column ---")
    for x in lx_items + f66r_col_items:
        if x["exact_anchor33"]:
            print(f"    {x['folio']} {x['locus_type']} '{x['word']}' -> stem '{x['core_stem']}' ({x['anchor_channel']}, Dual5={x['exact_dual5']}, prose_stem_freq={x['prose_stem_freq']})")

    out = {
        "experiment": "Exp969_Marginalia_Folios_Lx_and_f66r_KeyColumn_Audit_vs_33_Anchors",
        "background_label_tokens": len(bg_label_items),
        "summaries": {
            "all_lx_marginalia": s_lx,
            "f66r_key_column": s_f66,
            "combined_marginalia_24": s_comb,
        },
        "lx_tokens": lx_items,
        "f66r_key_column_tokens": f66r_col_items,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp969_marginalia_folios_lx_and_f66r_keycolumn_audit_vs_33_anchors.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp969()
