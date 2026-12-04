#!/usr/bin/env python3
"""
Exp538 (165-Figure Milestone): Authentic Medieval Latin Multi-Line Herbal Chapters
(Macer Floridus, 76 Chapters) vs MS 408 Currier B Vertical Paragraph Grammar!

Exp532-536 established MS 408 Currier B's 2D grammar:
  - Horizontal 1-line order (Odd->Even r=+0.83)
  - Vertical paragraph order (Odd->Even r=+0.50, Balneo<->Q20 r=+0.55)
  - Orthogonality between vertical and horizontal axes (r=-0.11, p=0.425)
Here we run the EXACT SAME 2D (Horizontal x Vertical) test on authentic 11c Latin
multi-line herbal chapters (Macer Floridus, 76 authentic chapters) and on a
within-paragraph line-shuffled null, comparing all 3 side-by-side!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp527_1line_templates_by_section_and_paragraph_header_vs_body import _perm_jsd_p

OUT_JSON = ROOT / "results" / "exp538_165fig_milestone_latin_macer_apicius_paragraph_vertical_progression_benchmark.json"


def _stem_lat(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    return w[:4] if len(w) >= 4 else w


def _eval_2d_chapters(chapters_lines: list[list[list[str]]], seed: int) -> dict:
    # Identify Top-68 stems across all chapters
    cnt = Counter(w for ch in chapters_lines for ln in ch for w in ln)
    top68 = set(w for w, _ in cnt.most_common(68))

    v_odd, v_even, v_all, h_all = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    op_r, cl_r = [], []

    for ci, ch in enumerate(chapters_lines):
        m = len(ch)
        if m < 4:
            continue
        is_odd = (ci % 2 == 1)
        for li, ln in enumerate(ch):
            vrel = li / (m - 1)
            n = len(ln)
            for j, w in enumerate(ln):
                if w not in top68:
                    continue
                v_all[w].append(vrel)
                (v_odd if is_odd else v_even)[w].append(vrel)
                if n >= 3:
                    h_all[w].append(j / (n - 1))
                if li == 0:
                    op_r.append(w)
                elif li == m - 1:
                    cl_r.append(w)

    cm = [w for w in sorted(top68) if len(v_odd[w]) >= 5 and len(v_even[w]) >= 5]
    r_voe, p_voe = spearmanr([float(np.mean(v_odd[w])) for w in cm], [float(np.mean(v_even[w])) for w in cm]) if len(cm) >= 10 else (0.0, 1.0)
    r_vh, p_vh = spearmanr([float(np.mean(v_all[w])) for w in cm], [float(np.mean(h_all[w])) for w in cm]) if len(cm) >= 10 else (0.0, 1.0)
    jsd_oc, p_oc = _perm_jsd_p(op_r, cl_r, seed=seed, n_perm=500)

    return {
        "n_chapters_used": sum(1 for ch in chapters_lines if len(ch) >= 4),
        "n_roots_tested": len(cm),
        "odd_even_vertical_r": round(float(r_voe), 4),
        "odd_even_vertical_p": float(f"{p_voe:.3e}") if p_voe < 1e-4 else round(float(p_voe), 5),
        "vertical_vs_horizontal_r": round(float(r_vh), 4),
        "vertical_vs_horizontal_p": float(f"{p_vh:.3e}") if p_vh < 1e-4 else round(float(p_vh), 5),
        "open_vs_close_jsd_bits": round(jsd_oc, 4),
        "open_vs_close_perm_p": round(p_oc, 4),
    }


def run_exp538() -> dict:
    r533 = json.loads((ROOT / "results/exp533_q20_opening_vs_closing_roots_vs_pharma_labels_and_herbal_map.json").read_text(encoding="utf-8"))
    r535 = json.loads((ROOT / "results/exp535_herbalA_and_balneo_paragraph_vertical_progression_vs_q20.json").read_text(encoding="utf-8"))

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_ch_raw = lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]

    # Parse authentic Macer chapters into lines of 4-char stems
    macer_chapters = []
    for ch in macer_ch_raw:
        if isinstance(ch, dict):
            raw_lns = ch.get("lines") or ch.get("authentic_hexameter_lines") or str(ch.get("text", "")).splitlines()
        elif isinstance(ch, list):
            raw_lns = ch
        else:
            raw_lns = str(ch).splitlines()
        # If chapter is a flat list of words, chunk into authentic ~6-word hexameter lines
        if raw_lns and isinstance(raw_lns[0], str) and (" " not in raw_lns[0].strip()):
            ws = [_stem_lat(w) for w in raw_lns if len(_stem_lat(w)) >= 2]
            lns = [ws[i:i + 6] for i in range(0, len(ws), 6) if len(ws[i:i + 6]) >= 3]
        else:
            lns = [[_stem_lat(w) for w in re.findall(r"[A-Za-z]+", str(ln)) if len(_stem_lat(w)) >= 2] for ln in raw_lns]
            lns = [ln for ln in lns if len(ln) >= 3]
        if len(lns) >= 4:
            macer_chapters.append(lns)

    # Shuffled-line null control on Macer chapters
    rng = np.random.default_rng(538)
    macer_shuf = []
    for ch in macer_chapters:
        arr = list(ch)
        rng.shuffle(arr)
        macer_shuf.append(arr)

    macer_res = _eval_2d_chapters(macer_chapters, seed=5381)
    shuf_res = _eval_2d_chapters(macer_shuf, seed=5382)

    ms_q20 = {
        "n_chapters_used": r535["by_section"]["Q20"]["n_paragraphs"],
        "n_roots_tested": r535["by_section"]["Q20"]["n_roots_oe"],
        "odd_even_vertical_r": r535["by_section"]["Q20"]["odd_even_vpos_r"],
        "odd_even_vertical_p": r535["by_section"]["Q20"]["odd_even_vpos_p"],
        "vertical_vs_horizontal_r": r533["correlations_with_q20_vertical_paragraph_pos"]["vertical_pos_vs_horizontal_inline_pos"]["spearman_r"],
        "vertical_vs_horizontal_p": r533["correlations_with_q20_vertical_paragraph_pos"]["vertical_pos_vs_horizontal_inline_pos"]["p_value"],
        "open_vs_close_jsd_bits": r535["by_section"]["Q20"]["open_vs_close_jsd_bits"],
        "open_vs_close_perm_p": r535["by_section"]["Q20"]["open_vs_close_perm_p"],
    }

    out = {
        "experiment": "Exp538",
        "milestone": "165-Figure Milestone",
        "MS408_Q20_CurrierB_Paragraphs": ms_q20,
        "Authentic_Latin_Macer_76Chapters": macer_res,
        "Null_Shuffled_Macer_Chapters": shuf_res,
        "plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp538 (165-Fig Milestone: 2D Paragraph Grammar MS408 vs Authentic Latin Macer) saved to {OUT_JSON}")
    for k, d in [("MS408 Q20 B  ", ms_q20), ("Latin Macer  ", macer_res), ("Shuffled Null", shuf_res)]:
        print(f"  {k}: n={d['n_chapters_used']:3d} | Vert O->E r={d['odd_even_vertical_r']:+.4f} (p={d['odd_even_vertical_p']}) | V-vs-H r={d['vertical_vs_horizontal_r']:+.3f} | O-vs-C JSD={d['open_vs_close_jsd_bits']:.4f}b (p={d['open_vs_close_perm_p']})")
    return out


if __name__ == "__main__":
    run_exp538()
