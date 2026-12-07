#!/usr/bin/env python3
"""
Exp914 ([Hole L4-2]): Complete Classification of All 15 Onset Prefixes
(s-, d-, y-, l-, r-, o-, k-, t-, p-, f-, ch-, sh-, qo-, ok-, ot-)
into Context-Conditioned Buffer Onsets vs Independent Prefixes
======================================================================
Exp913 proved that `s-` (7/7 pairs) and `d-` (13/14 pairs) obey a unanimous
codex-wide onset alternation (strip after `-r`, attach at `W_0` / after `-y`),
while `o-` (42 pairs) flips strictly opposite!

Here we apply the EXACT same minimal-pair `(bare_X, P+X)` audit (both members
freq >= 10 on comma-fused clear-'.' prose) across ALL 15 onset prefixes:
  - Single-char: `s-`, `d-`, `y-`, `l-`, `r-`, `o-`, `k-`, `t-`, `p-`, `f-`
  - Digraph:     `ch-`, `sh-`, `qo-`, `ok-`, `ot-`

For each prefix P we measure:
  1. `W_0` shift (P+X minus bare_X)
  2. `prev -y` shift (P+X minus bare_X)
  3. `prev -r` shift (bare_X minus P+X)
  4. `Currier B` dialect shift (|CurB(P+X) - CurB(bare_X)|) to separate pure
     within-dialect sandhi buffers from dialect-specific prefixes!

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def load_fused_lines_with_lang() -> list[tuple[str, list[str]]]:
    lines_parsed, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lang = {r.folio: r.language for r in lines_parsed if r.locus_class == "P" and r.tokens}
    out = []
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
            out.append((fol_lang[fol], toks))
    return out


def run_exp914() -> dict:
    print("=== Exp914 ([Hole L4-2]): Complete 15-Prefix Context-Sandhi Classification Matrix ===")
    lines = load_fused_lines_with_lang()
    word_freq = Counter(w for _, ws in lines for w in ws)
    w_stats = {
        w: {"n": 0, "w0": 0, "nb": 0, "pr": 0, "py": 0, "pl": 0, "ca": 0, "cb": 0}
        for w, fq in word_freq.items()
        if fq >= 10
    }
    for lang, ws in lines:
        for i, w in enumerate(ws):
            if w not in w_stats:
                continue
            st = w_stats[w]
            st["n"] += 1
            if lang == "A":
                st["ca"] += 1
            elif lang == "B":
                st["cb"] += 1
            if i == 0:
                st["w0"] += 1
            else:
                st["nb"] += 1
                pe = ws[i - 1][-1]
                if pe == "r":
                    st["pr"] += 1
                elif pe == "y":
                    st["py"] += 1
                elif pe == "l":
                    st["pl"] += 1

    prefixes = ["s", "d", "y", "l", "r", "o", "k", "t", "p", "f", "ch", "sh", "qo", "ok", "ot"]
    matrix = {}
    for pref in prefixes:
        pairs = []
        for bare_w, bst in sorted(w_stats.items()):
            if len(bare_w) < 2:
                continue
            pw = pref + bare_w
            if pw not in w_stats:
                continue
            pst = w_stats[pw]
            if bst["n"] >= 10 and pst["n"] >= 10:
                pairs.append((bare_w, pw))
        n_p = len(pairs)
        if n_p < 3:
            matrix[pref] = {"n_pairs": n_p, "status": "INSUFFICIENT_PAIRS"}
            continue
        tb_w0 = sum(w_stats[b]["w0"] for b, _ in pairs)
        tb_n = sum(w_stats[b]["n"] for b, _ in pairs)
        tp_w0 = sum(w_stats[p]["w0"] for _, p in pairs)
        tp_n = sum(w_stats[p]["n"] for _, p in pairs)
        _, fp_w0 = fisher_exact([[tp_w0, tp_n - tp_w0], [tb_w0, tb_n - tb_w0]])

        tb_r = sum(w_stats[b]["pr"] for b, _ in pairs)
        tb_nb = sum(w_stats[b]["nb"] for b, _ in pairs)
        tp_r = sum(w_stats[p]["pr"] for _, p in pairs)
        tp_nb = sum(w_stats[p]["nb"] for _, p in pairs)
        _, fp_r = fisher_exact([[tb_r, tb_nb - tb_r], [tp_r, tp_nb - tp_r]])

        tb_y = sum(w_stats[b]["py"] for b, _ in pairs)
        tp_y = sum(w_stats[p]["py"] for _, p in pairs)
        _, fp_y = fisher_exact([[tp_y, tp_nb - tp_y], [tb_y, tb_nb - tb_y]])

        tb_cb = sum(w_stats[b]["cb"] for b, _ in pairs) / max(sum(w_stats[b]["ca"] + w_stats[b]["cb"] for b, _ in pairs), 1) * 100.0
        tp_cb = sum(w_stats[p]["cb"] for _, p in pairs) / max(sum(w_stats[p]["ca"] + w_stats[p]["cb"] for _, p in pairs), 1) * 100.0

        dw0 = tp_w0 / tp_n * 100.0 - tb_w0 / tb_n * 100.0
        dpy = tp_y / max(tp_nb, 1) * 100.0 - tb_y / max(tb_nb, 1) * 100.0
        dpr = tb_r / max(tb_nb, 1) * 100.0 - tp_r / max(tp_nb, 1) * 100.0

        # Classify role
        if dw0 >= 10.0 and dpy >= 10.0 and dpr >= 5.0 and fp_w0 < 1e-4:
            role = "SANDHI_BUFFER_W0_Y"
        elif dw0 <= -5.0 and dpr <= -5.0 and fp_w0 < 1e-4:
            role = "POST_R_MEDIAL_ONSET"
        elif abs(tp_cb - tb_cb) >= 20.0:
            role = "DIALECT_SHIFTED"
        else:
            role = "MIXED_OR_LEXICAL"

        matrix[pref] = {
            "n_pairs": n_p,
            "pref_w0_pct": round(tp_w0 / tp_n * 100.0, 1),
            "bare_w0_pct": round(tb_w0 / tb_n * 100.0, 1),
            "w0_diff_pp": round(dw0, 1),
            "w0_fisher_p": float(fp_w0),
            "prev_y_diff_pp": round(dpy, 1),
            "prev_y_fisher_p": float(fp_y),
            "prev_r_bare_minus_pref_pp": round(dpr, 1),
            "prev_r_fisher_p": float(fp_r),
            "curB_diff_pp": round(tp_cb - tb_cb, 1),
            "role": role,
        }
        print(
            f"  [{pref:3s}- n={n_p:2d}] W0={dw0:+5.1f}pp (p={fp_w0:.1e}) | "
            f"prev_-y={dpy:+5.1f}pp | bare_prev_-r={dpr:+5.1f}pp | "
            f"CurB_d={tp_cb-tb_cb:+5.1f}pp -> {role}"
        )

    sandhi_list = [k for k, v in matrix.items() if v.get("role") == "SANDHI_BUFFER_W0_Y"]
    post_r_list = [k for k, v in matrix.items() if v.get("role") == "POST_R_MEDIAL_ONSET"]

    res = {
        "experiment": "Exp914_All_15_Onset_Prefixes_Context_Sandhi_Classification_Matrix",
        "matrix": matrix,
        "sandhi_buffer_prefixes": sandhi_list,
        "post_r_medial_prefixes": post_r_list,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp914_all_12_onset_prefixes_context_sandhi_classification_matrix.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp914()
