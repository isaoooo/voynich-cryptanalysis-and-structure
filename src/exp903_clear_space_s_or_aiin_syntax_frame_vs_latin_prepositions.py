#!/usr/bin/env python3
"""
Exp903 ([Hole L4-2]): Clear-Space Syntax Frame of `s / or -> aiin`
vs Medieval Latin Prepositions (`in / de / ad / et`)
==================================================================
Exp900 proved that even after fusing ALL narrow uncertain ',' commas,
MS 408 retains strong clear-'.' Left-vs-Right entropy asymmetry:
  - `s`    (+1.24b), `or` (+0.71b), `ol` (+0.20b) constrain their RIGHT neighbor
  - `aiin` (-0.69b, W_0 = 0.0% across 279 clear-space tokens) is constrained from the LEFT

Key Layer-4 question:
  Are `s` and `or` functioning like open-class Latin prepositions (`in / de / ad`,
  which precede many diverse nouns), OR are they hyper-concentrated onto a tiny
  closed target (`aiin` / `-aiin`) like a split morphological particle?
  And does clear-'.' `s aiin` / `or aiin` occupy the EXACT same line-position and
  surrounding context as single fused words (`saiin`, `oraiin`, `daiin`)?

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
)


def entropy(cnt: Counter) -> float:
    tot = sum(cnt.values())
    if tot == 0:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0)


def parse_comma_fused_lines() -> list[list[str]]:
    lines_out = []
    for ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = re.match(r"^<f\d+[rv]\d*\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        loc, body = m.group(1), m.group(2)
        if ",@P" not in loc and ",+P" not in loc:
            continue
        body = re.sub(r"<[^>]*>", " ", body)
        body = re.sub(r"\{[^}]*\}", "", body)
        body = re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", body)
        body = body.replace("!", "").replace("%", "").replace("$", "")
        # Fuse narrow commas ',' into single words; split strictly on clear '.' or whitespace
        fused = body.replace(",", "")
        toks = [
            t.strip()
            for t in re.split(r"[\.\s]+", fused)
            if t.strip() and "?" not in t and re.match(r"^[a-z]+$", t.strip())
        ]
        if len(toks) >= 3:
            lines_out.append(toks)
    return lines_out


def profile_word_in_lines(lines: list[list[str]], target: str) -> dict:
    left_c, right_c = Counter(), Counter()
    positions = []
    n = 0
    w0 = 0
    wlast = 0
    for ws in lines:
        L = len(ws)
        for i, w in enumerate(ws):
            if w == target:
                n += 1
                positions.append(i / max(L - 1, 1))
                if i == 0:
                    w0 += 1
                    left_c["<BOS>"] += 1
                else:
                    left_c[ws[i - 1]] += 1
                if i == L - 1:
                    wlast += 1
                    right_c["<EOS>"] += 1
                else:
                    right_c[ws[i + 1]] += 1
    hl = entropy(left_c)
    hr = entropy(right_c)
    r_non_eos = Counter({k: v for k, v in right_c.items() if k != "<EOS>"})
    r_tot = sum(r_non_eos.values())
    top1_r = r_non_eos.most_common(1)[0] if r_non_eos else ("", 0)
    top5_r_share = sum(v for _, v in r_non_eos.most_common(5)) / max(r_tot, 1) * 100.0
    aiin_fam_r = sum(v for k, v in r_non_eos.items() if k.endswith(("aiin", "ain", "in"))) / max(r_tot, 1) * 100.0
    l_non_bos = Counter({k: v for k, v in left_c.items() if k != "<BOS>"})
    l_tot = sum(l_non_bos.values())
    top5_l_share = sum(v for _, v in l_non_bos.most_common(5)) / max(l_tot, 1) * 100.0
    return {
        "freq": n,
        "mean_pos": round(float(np.mean(positions)), 3) if positions else 0.0,
        "w0_pct": round(w0 / max(n, 1) * 100.0, 2),
        "wlast_pct": round(wlast / max(n, 1) * 100.0, 2),
        "H_L": round(hl, 3),
        "H_R": round(hr, 3),
        "LR_diff": round(hl - hr, 3),
        "top1_right_word": top1_r[0],
        "top1_right_pct": round(top1_r[1] / max(r_tot, 1) * 100.0, 2),
        "top5_right_pct": round(top5_r_share, 2),
        "right_ends_in_pct": round(aiin_fam_r, 2),
        "top5_left_pct": round(top5_l_share, 2),
        "top5_right": [[k, v] for k, v in r_non_eos.most_common(5)],
        "top5_left": [[k, v] for k, v in l_non_bos.most_common(5)],
    }


def run_exp903() -> dict:
    print("=== Exp903 ([Hole L4-2]): Clear-Space s/or -> aiin Syntax Frame vs Medieval Latin Prepositions ===")
    ms_lines = parse_comma_fused_lines()

    ms_targets = ["s", "or", "ol", "ar", "aiin", "daiin", "saiin", "oraiin"]
    ms_profiles = {w: profile_word_in_lines(ms_lines, w) for w in ms_targets}

    # Check bigram positional profile of clear-'.' `s aiin` and `or aiin` vs single words `saiin`, `oraiin`, `daiin`
    bigram_pos = {}
    for w1, w2 in [("s", "aiin"), ("or", "aiin"), ("ol", "aiin"), ("ar", "aiin")]:
        pos_list = []
        w0_cnt = 0
        for ws in ms_lines:
            L = len(ws)
            for i in range(L - 1):
                if ws[i] == w1 and ws[i + 1] == w2:
                    pos_list.append(i / max(L - 1, 1))
                    if i == 0:
                        w0_cnt += 1
        bigram_pos[f"{w1}.{w2}"] = {
            "count": len(pos_list),
            "mean_pos": round(float(np.mean(pos_list)), 3) if pos_list else 0.0,
            "w0_pct": round(w0_cnt / max(len(pos_list), 1) * 100.0, 2),
        }

    # Celsus Latin prepositions / conjunctions (split into 9-word pseudo-lines matching MS 408)
    _, lat_ws = load_latin_benchmark(max_tokens=35000)
    lat_lines = [lat_ws[i : i + 9] for i in range(0, len(lat_ws) - 9, 9)]
    lat_targets = ["in", "et", "ad", "de", "ex", "cum"]
    lat_profiles = {w: profile_word_in_lines(lat_lines, w) for w in lat_targets}

    for w in ["s", "or", "ol", "ar", "aiin"]:
        p = ms_profiles[w]
        print(
            f"  [MS408 '{w:4s}'] n={p['freq']:4d} | H_L={p['H_L']:.2f} H_R={p['H_R']:.2f} d={p['LR_diff']:+.2f} | "
            f"Top1R={p['top1_right_word']}({p['top1_right_pct']:.1f}%) Top5R={p['top5_right_pct']:.1f}% | "
            f"R_-in={p['right_ends_in_pct']:.1f}% | W0={p['w0_pct']:.1f}%"
        )
    for w in ["in", "et", "ad", "de"]:
        p = lat_profiles[w]
        print(
            f"  [Latin '{w:4s}'] n={p['freq']:4d} | H_L={p['H_L']:.2f} H_R={p['H_R']:.2f} d={p['LR_diff']:+.2f} | "
            f"Top1R={p['top1_right_word']}({p['top1_right_pct']:.1f}%) Top5R={p['top5_right_pct']:.1f}%"
        )

    res = {
        "experiment": "Exp903_ClearSpace_s_or_aiin_Syntax_Frame_vs_Latin_Prepositions",
        "ms408_clear_dot_profiles": ms_profiles,
        "ms408_clear_dot_bigrams": bigram_pos,
        "celsus_latin_prepositions": lat_profiles,
        "ms_s_or_mean_top5_right_pct": round(
            0.5 * (ms_profiles["s"]["top5_right_pct"] + ms_profiles["or"]["top5_right_pct"]), 2
        ),
        "latin_prep_mean_top5_right_pct": round(
            float(np.mean([lat_profiles[w]["top5_right_pct"] for w in ["in", "ad", "de", "ex"]])), 2
        ),
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp903_clear_space_s_or_aiin_syntax_frame_vs_latin_prepositions.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp903()
