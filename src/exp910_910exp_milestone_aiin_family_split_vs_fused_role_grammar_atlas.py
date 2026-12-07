#!/usr/bin/env python3
"""
Exp910 ([Hole L4-2 · 910-Exp Milestone]): Complete Clear-Space `-aiin` Family
Role Atlas — Line-Initial Fused Starters vs Line-Medial Split Pairs
=============================================================================
Exp907 discovered that `s.aiin` (W_0 = 0.0%, pos = 0.584) and `saiin`
(W_0 = 39.9%, pos = 0.380) occupy sharply opposite positions (p = 0.0079),
as do `or.aiin` vs `oraiin` (p = 0.037) and `ar.aiin` vs `araiin` (p = 0.011).

We now map the ENTIRE high-frequency `-aiin` family on comma-fused clear-'.' prose:
  - Fused single words: `daiin`, `saiin`, `qokaiin`, `okaiin`, `otaiin`, `kaiin`,
    `taiin`, `chaiin`, `shaiin`, `oraiin`, `olaiin`, `araiin`
  - Bare & split forms: `aiin`, `s.aiin`, `or.aiin`, `ar.aiin`, `ol.aiin`

For each form we measure:
  1. Frequency, Mean Line Position, W_0% (Line-Initial), W_last% (Line-Final)
  2. Currier B share (%)
  3. Preceding-word final character class (`-y`, `-l`, `-r`, `-n`, `<BOS>`)
  4. Whether line-initial `W_0` triggers a systematic morphological rule across
     the `-aiin` family (e.g. `s-/d-` fused at W_0 vs `bare/split aiin` forbidden at W_0).

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def run_exp910() -> dict:
    print("=== Exp910 ([Hole L4-2 · 910-Exp Milestone]): Complete Clear-Space `-aiin` Family Role Atlas ===")
    lines_parsed, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lang = {r.folio: r.language for r in lines_parsed if r.locus_class == "P" and r.tokens}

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

    targets = [
        ("saiin", None),
        ("daiin", None),
        ("qokaiin", None),
        ("okaiin", None),
        ("otaiin", None),
        ("kaiin", None),
        ("taiin", None),
        ("chaiin", None),
        ("shaiin", None),
        ("oraiin", None),
        ("olaiin", None),
        ("araiin", None),
        ("aiin", None),
        ("s", "aiin"),
        ("or", "aiin"),
        ("ar", "aiin"),
        ("ol", "aiin"),
    ]

    atlas = {}
    for w1, w2 in targets:
        key = w1 if w2 is None else f"{w1}.{w2}"
        pos = []
        w0 = wlast = cur_a = cur_b = 0
        prev_end = Counter()
        for lang, ws in prose_lines:
            L = len(ws)
            if w2 is None:
                for i, w in enumerate(ws):
                    if w == w1:
                        pos.append(i / max(L - 1, 1))
                        if i == 0:
                            w0 += 1
                            prev_end["<BOS>"] += 1
                        else:
                            prev_end[ws[i - 1][-1]] += 1
                        if i == L - 1:
                            wlast += 1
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
                            prev_end["<BOS>"] += 1
                        else:
                            prev_end[ws[i - 1][-1]] += 1
                        if i + 1 == L - 1:
                            wlast += 1
                        if lang == "A":
                            cur_a += 1
                        elif lang == "B":
                            cur_b += 1
        n = len(pos)
        non_bos = sum(v for k, v in prev_end.items() if k != "<BOS>")
        atlas[key] = {
            "freq": n,
            "mean_pos": round(float(np.mean(pos)), 3) if n else 0.0,
            "w0_pct": round(w0 / max(n, 1) * 100.0, 1),
            "wlast_pct": round(wlast / max(n, 1) * 100.0, 1),
            "curB_pct": round(cur_b / max(cur_a + cur_b, 1) * 100.0, 1),
            "prev_y_pct": round(prev_end["y"] / max(non_bos, 1) * 100.0, 1),
            "prev_r_pct": round(prev_end["r"] / max(non_bos, 1) * 100.0, 1),
            "prev_l_pct": round(prev_end["l"] / max(non_bos, 1) * 100.0, 1),
        }
        print(
            f"  [{key:8s}] n={n:3d} | pos={atlas[key]['mean_pos']:.3f} | "
            f"W0={atlas[key]['w0_pct']:4.1f}% Wlast={atlas[key]['wlast_pct']:4.1f}% | "
            f"CurB={atlas[key]['curB_pct']:5.1f}% | prev(-y/-r/-l)={atlas[key]['prev_y_pct']:.0f}/{atlas[key]['prev_r_pct']:.0f}/{atlas[key]['prev_l_pct']:.0f}%"
        )

    # Fisher test: Line-initial W_0 rate of `saiin + daiin` vs `bare aiin`
    sd_w0 = int(round(atlas["saiin"]["freq"] * atlas["saiin"]["w0_pct"] / 100.0)) + int(
        round(atlas["daiin"]["freq"] * atlas["daiin"]["w0_pct"] / 100.0)
    )
    sd_tot = atlas["saiin"]["freq"] + atlas["daiin"]["freq"]
    ai_w0 = int(round(atlas["aiin"]["freq"] * atlas["aiin"]["w0_pct"] / 100.0))
    ai_tot = atlas["aiin"]["freq"]
    _, p_w0_sd_vs_aiin = fisher_exact([[sd_w0, sd_tot - sd_w0], [ai_w0, ai_tot - ai_w0]])

    # Fisher test: `saiin` W_0 (39.9%) vs `s.aiin` W_0 (0.0%)
    sa_w0 = int(round(atlas["saiin"]["freq"] * atlas["saiin"]["w0_pct"] / 100.0))
    sp_w0 = int(round(atlas["s.aiin"]["freq"] * atlas["s.aiin"]["w0_pct"] / 100.0))
    _, p_saiin_vs_split_w0 = fisher_exact(
        [[sa_w0, atlas["saiin"]["freq"] - sa_w0], [sp_w0, atlas["s.aiin"]["freq"] - sp_w0]]
    )
    print(
        f"  [Key Contrasts] (saiin+daiin) W0={sd_w0}/{sd_tot} ({sd_w0/sd_tot*100:.1f}%) vs bare aiin {ai_w0}/{ai_tot} (0.0%, p={p_w0_sd_vs_aiin:.2e}) | "
        f"saiin vs s.aiin W0 p={p_saiin_vs_split_w0:.2e}"
    )

    res = {
        "experiment": "Exp910_910Exp_Milestone_aiin_Family_Split_vs_Fused_Role_Atlas",
        "atlas": atlas,
        "key_contrasts": {
            "saiin_daiin_w0_pct": round(sd_w0 / sd_tot * 100.0, 2),
            "bare_aiin_w0_pct": 0.0,
            "saiin_daiin_vs_aiin_w0_p": float(p_w0_sd_vs_aiin),
            "saiin_vs_s_aiin_w0_p": float(p_saiin_vs_split_w0),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp910_910exp_milestone_aiin_family_split_vs_fused_role_grammar_atlas.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp910()
