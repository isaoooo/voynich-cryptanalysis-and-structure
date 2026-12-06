#!/usr/bin/env python3
"""
Exp677 (堅実1・W4): Why Does `Line 1` Suppress `W_0 P:qo` Across Currier-B (`Exp674`)?
`Line-0 -m` Confound vs Dedicated Post-Header Rule
======================================================================================
Exp674 revealed a universal `L1 -> L2+` step-jump in `W_0 P:qo` across ALL 3 Currier-B sections
(Stars 2.4% -> 10.2%, OR=4.61, p=1.7e-5; Balneo 18.2% -> 37.6%; Herbal-B 6.1% -> 14.3%).
Since a preceding `-m` line-closer suppresses next-line `W_0 P:qo` (Exp548/551), we test:
  1. Does `Line 0` end in `-m/-g` more often than body lines `Lines 1..end`?
  2. Strict Non-`-m` Confound Control: Removing 100% of pairs where the preceding line ends in
     `-m/-g`, does `Line 1` STILL suppress `W_0 P:qo` relative to `Lines 2+` across `S`, `B`,
     `H_B`, Pooled Currier-B, and blind Odd / Even splits?
  3. What replaces `W_0 P:qo` on `Line 1`? 7-class `W_0` onset comparison (`Line 1` vs `Lines 2+`,
     strictly non-`-m` preceded)!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def onset7(w: str) -> str:
    if w.startswith("qo"):
        return "qo"
    if w.startswith("ch"):
        return "ch"
    if w.startswith("sh"):
        return "sh"
    if w.startswith("d"):
        return "d"
    if w.startswith("o"):
        return "o"
    if w.startswith("s"):
        return "s"
    return "OTHER"


def run_exp677() -> dict:
    print("=" * 72)
    print("EXP 677: LINE-1 W_0 qo- SUPPRESSION — LINE-0 -m CONFOUND VS POST-HEADER RULE")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    prose_by_fol = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "P" and len(ln.tokens) >= 1:
            prose_by_fol[ln.folio].append(ln)

    # Collect (sec, is_odd, is_L1, prev_is_m, w0_is_qo, w0_cls)
    recs = []
    l0_m_cnt = defaultdict(lambda: [0, 0])  # sec -> [m_hits, tot]
    body_m_cnt = defaultdict(lambda: [0, 0])

    for fol, flines in sorted(prose_by_fol.items()):
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        if dial != "B":
            continue
        sec_key = "B" if fol == "f76r" else ("H_B" if sec == "H" else sec)
        if sec_key not in ("S", "B", "H_B"):
            continue
        is_odd = (folio_num(fol) % 2 == 1)

        cur = []
        blocks = []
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
                prev_m = blk[d].tokens[-1].word.endswith(("m", "g"))
                if d == 0:
                    l0_m_cnt[sec_key][0] += int(prev_m)
                    l0_m_cnt[sec_key][1] += 1
                else:
                    body_m_cnt[sec_key][0] += int(prev_m)
                    body_m_cnt[sec_key][1] += 1
                nxt_w0 = blk[d + 1].tokens[0].word
                recs.append((sec_key, is_odd, d == 0, prev_m, nxt_w0.startswith("qo"), onset7(nxt_w0)))

    # 1. Does Line 0 end in -m more often than body continuing lines?
    m_rate_out = {}
    print("  [1] Preceding-Line `-m/-g` Rate (Line 0 vs Body Continuing Lines):")
    for s in ("S", "B", "H_B", "POOLED"):
        if s == "POOLED":
            l0_h = sum(l0_m_cnt[x][0] for x in ("S", "B", "H_B"))
            l0_n = sum(l0_m_cnt[x][1] for x in ("S", "B", "H_B"))
            bd_h = sum(body_m_cnt[x][0] for x in ("S", "B", "H_B"))
            bd_n = sum(body_m_cnt[x][1] for x in ("S", "B", "H_B"))
        else:
            l0_h, l0_n = l0_m_cnt[s]
            bd_h, bd_n = body_m_cnt[s]
        or_m, p_m = fisher_exact([[l0_h, l0_n - l0_h], [bd_h, bd_n - bd_h]])
        m_rate_out[s] = {
            "l0_m_pct": round(100.0 * l0_h / max(1, l0_n), 2),
            "body_m_pct": round(100.0 * bd_h / max(1, bd_n), 2),
            "or": round(float(or_m), 3), "p": float(f"{p_m:.4g}"),
        }
        print(f"      {s:6s}: Line-0 -m={m_rate_out[s]['l0_m_pct']:5.2f}% vs Body -m={m_rate_out[s]['body_m_pct']:5.2f}% | OR={or_m:.3f}, p={p_m:.3e}")

    # 2. Strict Non-`-m` Confound Control: L2+ vs L1 when preceding line is NOT `-m/-g`
    nonm_out = {}
    print("\n  [2] Strict Non-`-m` Preceded Control (L2+ vs L1 W_0 P:qo%, 100% of prev -m/-g REMOVED!):")
    for s in ("S", "B", "H_B", "POOLED", "POOLED_ODD", "POOLED_EVEN"):
        if s == "POOLED":
            sub = [r for r in recs if not r[3]]
        elif s == "POOLED_ODD":
            sub = [r for r in recs if not r[3] and r[1]]
        elif s == "POOLED_EVEN":
            sub = [r for r in recs if not r[3] and not r[1]]
        else:
            sub = [r for r in recs if r[0] == s and not r[3]]
        l1 = [r for r in sub if r[2]]
        l2p = [r for r in sub if not r[2]]
        h1, n1 = sum(int(r[4]) for r in l1), len(l1)
        h2, n2 = sum(int(r[4]) for r in l2p), len(l2p)
        or_q, p_q = fisher_exact([[h2, n2 - h2], [h1, n1 - h1]])
        nonm_out[s] = {
            "l1_qo_pct": round(100.0 * h1 / max(1, n1), 2), "l1_n": n1,
            "l2p_qo_pct": round(100.0 * h2 / max(1, n2), 2), "l2p_n": n2,
            "or": round(float(or_q), 3), "p": float(f"{p_q:.4g}"),
        }
        print(f"      {s:11s}: L1={nonm_out[s]['l1_qo_pct']:5.2f}% (n={n1:3d}) -> L2+={nonm_out[s]['l2p_qo_pct']:5.2f}% (n={n2:4d}) | OR={or_q:.3f}, p={p_q:.3e}")

    # 3. What replaces W_0 P:qo on Line 1 (strictly non-`-m` preceded, Pooled Currier-B)?
    c_l1 = Counter(r[5] for r in recs if not r[3] and r[2])
    c_l2 = Counter(r[5] for r in recs if not r[3] and not r[2])
    onsets = ["qo", "ch", "sh", "d", "o", "s", "OTHER"]
    mat = [[c_l1[k] for k in onsets], [c_l2[k] for k in onsets]]
    chi2_o, p_o, _, _ = chi2_contingency(mat)
    n1_tot, n2_tot = sum(c_l1.values()), sum(c_l2.values())
    onset_out = {}
    print(f"\n  [3] What Replaces W_0 P:qo on Line 1? (7-Class Non-m Onsets, chi2={chi2_o:.2f}, p={p_o:.3e}):")
    for k in onsets:
        or_k, p_k = fisher_exact([[c_l1[k], n1_tot - c_l1[k]], [c_l2[k], n2_tot - c_l2[k]]])
        onset_out[k] = {
            "l1_pct": round(100.0 * c_l1[k] / max(1, n1_tot), 2),
            "l2p_pct": round(100.0 * c_l2[k] / max(1, n2_tot), 2),
            "l1_vs_l2p_or": round(float(or_k), 3), "p": float(f"{p_k:.4g}"),
        }
        print(f"      {k:6s}: L1={onset_out[k]['l1_pct']:5.2f}% vs L2+={onset_out[k]['l2p_pct']:5.2f}% | L1 OR={or_k:.3f} (p={p_k:.2e})")

    out = {
        "experiment": "Exp677: Line-1 W_0 P:qo Suppression — Line-0 -m Confound Control & Replacement Onset",
        "prev_line_m_rates": m_rate_out,
        "strict_non_m_preceded_L2plus_vs_L1": nonm_out,
        "line1_replacement_onsets": {
            "chi2": round(float(chi2_o), 2), "p": float(f"{p_o:.4g}"),
            "by_onset": onset_out,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp677_line1_qo_suppression_non_m_control_and_replacement.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp677()
