#!/usr/bin/env python3
"""
Exp680 (680-Experiment Milestone・堅実1・W4): Anatomy of the `Line-1` `o-` Surge (`Exp677`) —
Currier-A Replication, `W_0`-Only vs Interior (`W_1..end`) Scope & Exact `o-` Sub-Classes
==============================================================================================
Exp677 discovered that strictly removing 100% of preceding `-m/-g` lines, Currier-B `Line 1`
(the very first body line after `Line 0`) exhibits a dedicated post-header onset grammar
(chi2=99.2, p=3.7e-19): `W_0 o-` explodes 3.68x (24.9% vs 8.3%, p=1.7e-14) while `W_0 qo-`
collapses 0.28x (6.4% vs 19.8%, p=4.1e-10).

Here we test THREE critical follow-up questions:
  1. Currier-A Replication (`H_A`, `P`, Pooled Currier-A, strictly non-`-m` preceded):
     Does `Line 1` ALSO surge in `W_0 o-` in Currier A (with blind Odd / Even replication)?
  2. Spatial Scope (`W_0` vs `W_1..end` on `Line 1` vs `Lines 2+`):
     Is `Line 1`'s `o-` surge strictly a LEFT-MARGIN (`W_0`) rule, OR does `o-` surge across
     the entire interior (`W_1..end`) of `Line 1`?
  3. Exact `o-` Sub-Class Breakdown on `Line 1 W_0` vs `Lines 2+ W_0`:
     `ok-`, `ot-`, `ol/or`, `och/osh`, `op/of`, `o_other`!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def o_sub(w: str) -> str:
    if w.startswith("ok"):
        return "ok"
    if w.startswith("ot"):
        return "ot"
    if w.startswith(("ol", "or")):
        return "ol_or"
    if w.startswith(("och", "osh")):
        return "och_osh"
    if w.startswith(("op", "of")):
        return "op_of"
    return "o_other"


def run_exp680() -> dict:
    print("=" * 72)
    print("EXP 680 (680-EXP MILESTONE): LINE-1 o- SURGE — CURRIER-A, SCOPE & LEXICON")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    prose_by_fol = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "P" and len(ln.tokens) >= 2:
            prose_by_fol[ln.folio].append(ln)

    # Track per dialect (A, B) and section (H_A, P, H_B, B, S):
    # w0_stats[key] = [l1_o, l1_n, l2p_o, l2p_n] (strictly non-`-m` preceded!)
    w0_st = defaultdict(lambda: [0, 0, 0, 0])
    w1e_st = defaultdict(lambda: [0, 0, 0, 0])  # interior W_1..end
    osub_l1 = defaultdict(Counter)
    osub_l2 = defaultdict(Counter)

    for fol, flines in sorted(prose_by_fol.items()):
        fm = fmeta.get(fol, {})
        dial = fm.get("L", "")
        sec = fm.get("I", "")
        if dial not in ("A", "B"):
            continue
        sec_key = "B" if fol == "f76r" else (f"H_{dial}" if sec == "H" else sec)
        is_odd = (folio_num(fol) % 2 == 1)

        blocks, cur = [], []
        for ln in flines:
            if ln.is_para_start_line and cur:
                blocks.append(cur)
                cur = []
            cur.append(ln)
        if cur:
            blocks.append(cur)

        for blk in blocks:
            if len(blk) < 2:
                continue
            for d in range(len(blk) - 1):
                if blk[d].tokens[-1].word.endswith(("m", "g")):
                    continue  # 100% non-`-m` preceded!
                nxt_ws = [t.word for t in blk[d + 1].tokens]
                w0 = nxt_ws[0]
                is_l1 = (d == 0)
                is_o = w0.startswith("o")
                keys = [f"Dial_{dial}", f"Dial_{dial}_{'Odd' if is_odd else 'Even'}"]
                if sec_key in ("H_A", "P", "H_B", "B", "S"):
                    keys.append(sec_key)
                for k in keys:
                    if is_l1:
                        w0_st[k][0] += int(is_o)
                        w0_st[k][1] += 1
                    else:
                        w0_st[k][2] += int(is_o)
                        w0_st[k][3] += 1
                # Interior W_1..end
                o_int = sum(1 for w in nxt_ws[1:] if w.startswith("o"))
                n_int = len(nxt_ws) - 1
                for k in (f"Dial_{dial}",):
                    if is_l1:
                        w1e_st[k][0] += o_int
                        w1e_st[k][1] += n_int
                    else:
                        w1e_st[k][2] += o_int
                        w1e_st[k][3] += n_int
                if is_o:
                    (osub_l1 if is_l1 else osub_l2)[dial][o_sub(w0)] += 1

    # 1. Print Currier A & Currier B W_0 o- Surge
    w0_out = {}
    print("  [1] Line-1 vs Line-2+ W_0 o-% (100% Non-`-m` Preceded):")
    for k in ["Dial_A", "Dial_A_Odd", "Dial_A_Even", "H_A", "P", "Dial_B", "Dial_B_Odd", "Dial_B_Even", "H_B", "B", "S"]:
        h1, n1, h2, n2 = w0_st[k]
        or_v, p_v = fisher_exact([[h1, n1 - h1], [h2, n2 - h2]]) if (n1 > 0 and n2 > 0) else (1.0, 1.0)
        w0_out[k] = {
            "l1_o_pct": round(100.0 * h1 / max(1, n1), 2), "l1_n": n1,
            "l2p_o_pct": round(100.0 * h2 / max(1, n2), 2), "l2p_n": n2,
            "or": round(float(or_v), 3), "p": float(f"{p_v:.4g}"),
        }
        print(f"      {k:12s}: L1={w0_out[k]['l1_o_pct']:5.2f}% (n={n1:3d}) vs L2+={w0_out[k]['l2p_o_pct']:5.2f}% (n={n2:4d}) | OR={or_v:.3f}, p={p_v:.3e}")

    # 2. Spatial Scope: W_1..end interior of Line 1 vs Lines 2+
    w1e_out = {}
    print("\n  [2] Spatial Scope Control — Interior W_1..end o-% (Line 1 vs Lines 2+):")
    for k in ("Dial_A", "Dial_B"):
        h1, n1, h2, n2 = w1e_st[k]
        or_v, p_v = fisher_exact([[h1, n1 - h1], [h2, n2 - h2]])
        w1e_out[k] = {
            "l1_int_o_pct": round(100.0 * h1 / max(1, n1), 2), "l1_n": n1,
            "l2p_int_o_pct": round(100.0 * h2 / max(1, n2), 2), "l2p_n": n2,
            "or": round(float(or_v), 3), "p": float(f"{p_v:.4g}"),
        }
        print(f"      {k:12s} W_1..end: L1={w1e_out[k]['l1_int_o_pct']:5.2f}% vs L2+={w1e_out[k]['l2p_int_o_pct']:5.2f}% | OR={or_v:.3f}, p={p_v:.3e}")

    # 3. Exact o- Sub-Classes at W_0 on Line 1 vs Lines 2+
    sub_out = {}
    print("\n  [3] Sub-Class Composition of Line-1 W_0 o- Words (Dial B & Dial A):")
    for dial in ("B", "A"):
        n1, n2 = sum(osub_l1[dial].values()), sum(osub_l2[dial].values())
        sub_out[dial] = {}
        print(f"      Currier {dial} (L1 o- n={n1} vs L2+ o- n={n2}):")
        for sc in ["ok", "ot", "ol_or", "och_osh", "op_of", "o_other"]:
            c1, c2 = osub_l1[dial][sc], osub_l2[dial][sc]
            or_s, p_s = fisher_exact([[c1, n1 - c1], [c2, n2 - c2]]) if (n1 > 0 and n2 > 0) else (1.0, 1.0)
            sub_out[dial][sc] = {
                "l1_n": c1, "l1_pct": round(100.0 * c1 / max(1, n1), 2),
                "l2p_n": c2, "l2p_pct": round(100.0 * c2 / max(1, n2), 2),
                "or": round(float(or_s), 3), "p": float(f"{p_s:.4g}"),
            }
            print(f"        {sc:8s}: L1={sub_out[dial][sc]['l1_pct']:5.1f}% ({c1:2d}) vs L2+={sub_out[dial][sc]['l2p_pct']:5.1f}% ({c2:2d}) | OR={or_s:.2f} (p={p_s:.2e})")

    out = {
        "experiment": "Exp680 (680-Exp Milestone): Line-1 Post-Header o- Surge — Currier-A Replication, W_0-Only Scope & Sub-Classes",
        "w0_o_surge": w0_out,
        "interior_w1end_control": w1e_out,
        "o_subclasses": sub_out,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp680_680exp_milestone_line1_o_surge_curA_scope_and_lexicon.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp680()
