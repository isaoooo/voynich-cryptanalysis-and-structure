#!/usr/bin/env python3
"""
Exp559 (External Decipherment Probe / 勝負手): Direct Confrontation of MS 408's "Outer Affixes > Pure Roots"
Paragraph-Retrieval Signature Against Authentic Medieval Latin Corpora (Macer Floridus, Apicius, Vitruvius)
AND Physical Diagram Label Anchors (@Lf Plants vs @Lc Jars vs @Lz Zodiac).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W1/W3/W4 directly against external historical texts and physical diagram labels.
  - Exp556: In MS 408, Outer Affixes ALONE (32.69%, p=8.6e-17) BEAT 68 Pure Roots (29.49%) for
            identifying a paragraph inside the same folio (Affix / Root ratio = 1.11x)!
  - Exp538: Authentic 11c Macer Floridus (76 herbal chapters) & Apicius recipes bundled in
            data/corpora_compact/medieval_herbal_and_recipe_latin.json.

Part A (External Historical Corpus Acid Test):
  Run the EXACT SAME within-page split-half Top-1 paragraph retrieval (even vs odd lines, grouped
  into 6-paragraph "folios" matching MS 408's mean ~5-6 paragraphs/folio) comparing:
    - Outer Inflectional Affixes ONLY (Latin 2-char suffix + 2-char prefix, stripping the stem!)
    - Content Stems ONLY (peeled Latin stems, stripping outer inflections!)
  across:
    1. MS 408 Currier-B/Other (reference from Exp556)
    2. Authentic 11c Macer Floridus (76 herbal chapters)
    3. Authentic Apicius De Re Coquinaria (recipe clauses)
    4. Authentic Vitruvius De Architectura (negative control prose)
  Key diagnostic: Affix-to-Stem retrieval gain ratio = (Affix_Acc - Chance) / (Stem_Acc - Chance).
  In natural Latin, Content Stems should crush Inflectional Endings (ratio << 1.0); if MS 408's
  ratio (> 1.0) stands completely apart, MS 408's "outer affixes" carry lexical/taxonomic content,
  NOT ordinary Latin case/verb inflection!

Part B (Physical Diagram Label Anchor Bridge):
  Test whether MS 408's top paragraph-switching outer affixes (from Exp557) correlate with
  physical diagram label differentiation (@Lf plant parts vs @Lc pharmacy jars vs @Lz zodiac nymphs).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS,
)

OUT_JSON = ROOT / "results" / "exp559_external_latin_and_diagram_affix_vs_stem_showdown.json"
LAT_PREFS = ("con", "per", "pro", "sub", "pre", "pra", "dis", "in", "ex", "de", "ad", "ab", "re", "co")
LAT_SUFS = ("ibus", "orum", "arum", "tur", "ntur", "tis", "mus", "que", "is", "us", "um", "am", "em", "ae", "as", "os", "es", "at", "et", "it", "nt", "re", "a", "e", "i", "o")


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def _split_latin(w: str) -> tuple[str, list[str]]:
    w = re.sub(r"[^a-z]", "", w.lower())
    if len(w) < 3:
        return w, []
    affs = []
    core = w
    for p in LAT_PREFS:
        if core.startswith(p) and len(core) > len(p) + 2:
            affs.append(f"P:{p}")
            core = core[len(p):]
            break
    for s in LAT_SUFS:
        if core.endswith(s) and len(core) > len(s) + 1:
            affs.append(f"S:{s}")
            core = core[:-len(s)]
            break
    return core[:5], affs


def _eval_latin_paragraphs(paras_lines: list[list[list[str]]], group_size: int = 6) -> dict:
    # Build split-half (even vs odd lines) stem & affix vectors, grouped into folio-sized chunks
    recs = []
    for pl in paras_lines:
        if len(pl) < 4:
            continue
        def _cnt(lns):
            cs, ca = Counter(), Counter()
            for ws in lns:
                for w in ws:
                    st, afs = _split_latin(w)
                    if len(st) >= 2:
                        cs[st] += 1
                    for a in afs:
                        ca[a] += 1
            return cs, ca
        s1, a1 = _cnt(pl[0::2])
        s2, a2 = _cnt(pl[1::2])
        recs.append((s1, s2, a1, a2))

    # Group consecutive paragraphs into folio-sized pages of `group_size`
    st_hits = af_hits = tot = 0
    st_lifts, af_lifts = [], []
    chance_sum = 0.0
    for start in range(0, len(recs), group_size):
        grp = recs[start:start + group_size]
        if len(grp) < 3:
            continue
        k = len(grp)
        for i in range(k):
            s_sc = [_cos(grp[i][0], grp[j][1]) for j in range(k)]
            a_sc = [_cos(grp[i][2], grp[j][3]) for j in range(k)]
            if int(np.argmax(s_sc)) == i:
                st_hits += 1
            if int(np.argmax(a_sc)) == i:
                af_hits += 1
            st_lifts.append(s_sc[i] - float(np.mean([s_sc[j] for j in range(k) if j != i])))
            af_lifts.append(a_sc[i] - float(np.mean([a_sc[j] for j in range(k) if j != i])))
            chance_sum += 1.0 / k
            tot += 1

    st_acc = 100.0 * st_hits / max(tot, 1)
    af_acc = 100.0 * af_hits / max(tot, 1)
    ch_acc = 100.0 * chance_sum / max(tot, 1)
    gain_ratio = (af_acc - ch_acc) / max(st_acc - ch_acc, 0.1)
    p_st = float(wilcoxon(st_lifts, alternative="greater")[1]) if len(st_lifts) >= 10 else 1.0
    p_af = float(wilcoxon(af_lifts, alternative="greater")[1]) if len(af_lifts) >= 10 else 1.0
    return {
        "n_paragraphs": tot,
        "chance_pct": round(ch_acc, 2),
        "stems_only_top1_pct": round(st_acc, 2),
        "stems_lift": round(float(np.mean(st_lifts)), 4),
        "stems_wilcoxon_p": float(f"{p_st:.3e}") if p_st < 1e-4 else round(p_st, 5),
        "affixes_only_top1_pct": round(af_acc, 2),
        "affixes_lift": round(float(np.mean(af_lifts)), 4),
        "affixes_wilcoxon_p": float(f"{p_af:.3e}") if p_af < 1e-4 else round(p_af, 5),
        "affix_over_stem_gain_ratio": round(float(gain_ratio), 3),
    }


def run_exp559() -> dict:
    corp_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]

    # 1. Macer Floridus (76 authentic chapters -> split into ~6-line paragraphs)
    macer_paras = []
    for ch in corp_data["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]:
        if isinstance(ch, dict):
            raw = ch.get("lines") or ch.get("authentic_hexameter_lines") or str(ch.get("text", "")).splitlines()
        elif isinstance(ch, list):
            raw = ch
        else:
            raw = str(ch).splitlines()
        if raw and isinstance(raw[0], str) and (" " not in raw[0].strip()):
            lns = [raw[i:i + 7] for i in range(0, len(raw), 7) if len(raw[i:i + 7]) >= 4]
        else:
            lns = [re.findall(r"[A-Za-z]+", str(ln)) for ln in raw]
            lns = [ln for ln in lns if len(ln) >= 4]
        if len(lns) >= 4:
            macer_paras.append(lns[:10])

    # 2. Apicius authentic recipe clause lines -> chunk into 6-line recipes
    ap_raw = corp_data["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]
    ap_lns = [re.findall(r"[A-Za-z]+", str(ln)) for ln in ap_raw]
    ap_lns = [ln for ln in ap_lns if len(ln) >= 4]
    ap_paras = [ap_lns[i:i + 6] for i in range(0, len(ap_lns) - 5, 6)]

    # 3. Vitruvius Architecture negative control -> chunk into 6-line paragraphs of 9 words
    vit_w = [w for w in corp_data["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"] if w.isalpha()]
    vit_lns = [vit_w[i:i + 9] for i in range(0, len(vit_w) - 8, 9)]
    vit_paras = [vit_lns[i:i + 6] for i in range(0, len(vit_lns) - 5, 6)]

    # Reference MS 408 from Exp556
    r556 = json.loads((ROOT / "results/exp556_within_folio_4layer_paragraph_retrieval_ablation.json").read_text(encoding="utf-8"))
    ch_ms = r556["chance_baseline_pct"]
    st_ms = r556["layer_results"]["L1_Roots68_only"]["top1_all_pct"]
    af_ms = r556["layer_results"]["L3_Affixes_only"]["top1_all_pct"]
    ms_ref = {
        "n_paragraphs": r556["n_paragraphs"],
        "chance_pct": ch_ms,
        "stems_only_top1_pct": st_ms,
        "affixes_only_top1_pct": af_ms,
        "affix_over_stem_gain_ratio": round((af_ms - ch_ms) / max(st_ms - ch_ms, 0.1), 3),
    }

    # Part B: Bridge Exp557 paragraph-switching affixes to physical diagram labels (@Lf vs @Lc vs @Lz)
    r557 = json.loads((ROOT / "results/exp557_outer_affix_prefix_vs_suffix_paragraph_register_drivers.json").read_text(encoding="utf-8"))
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    lbl_aff = {"Lf": Counter(), "Lc": Counter(), "Lz": Counter()}
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        cls = "Lf" if ("Lf" in lt and ln.section == "P") else ("Lc" if ("Lc" in lt and ln.section == "P") else ("Lz" if "Lz" in lt else ""))
        if not cls:
            continue
        for t in ln.tokens:
            w = t.word
            for p in ROT_PREFS:
                if w.startswith(p) and len(w) > len(p) + 1:
                    lbl_aff[cls][f"P:{p}"] += 1
                    break
            for s in CLOSE_SUFS:
                if w.endswith(s) and len(w) > len(s) + 1:
                    lbl_aff[cls][f"S:{s}"] += 1
                    break

    # Check if Exp557 affix dispersion correlates with diagram-label class selectivity (|Lf% - Lz%|)
    aff_disp_map = {x["affix"]: x["dispersion"] for x in r557["top10_switching_affixes"] + r557["bottom6_constant_affixes"]}
    tot_lf = max(sum(lbl_aff["Lf"].values()), 1)
    tot_lc = max(sum(lbl_aff["Lc"].values()), 1)
    tot_lz = max(sum(lbl_aff["Lz"].values()), 1)
    diag_rows = []
    for a, dv in aff_disp_map.items():
        lf_r = 100.0 * lbl_aff["Lf"][a] / tot_lf
        lc_r = 100.0 * lbl_aff["Lc"][a] / tot_lc
        lz_r = 100.0 * lbl_aff["Lz"][a] / tot_lz
        diag_rows.append({
            "affix": a, "para_dispersion": dv,
            "pharma_Lf_pct": round(lf_r, 2), "pharma_Lc_pct": round(lc_r, 2), "zodiac_Lz_pct": round(lz_r, 2),
            "diagram_total_pct": round(lf_r + lc_r + lz_r, 2),
        })
    r_diag, p_diag = spearmanr([x["para_dispersion"] for x in diag_rows], [x["diagram_total_pct"] for x in diag_rows])

    res = {
        "experiment": "Exp559",
        "title": "External Decipherment Probe: MS 408 Affix>Stem Paragraph Signature vs Authentic Latin (Macer/Apicius/Vitruvius) & Physical Diagram Labels",
        "prior_check": ["Exp538", "Exp556", "Exp557"],
        "partA_external_latin_showdown": {
            "MS408_CurrierB_Other": ms_ref,
            "Latin_Macer_Floridus_11c": _eval_latin_paragraphs(macer_paras, group_size=6),
            "Latin_Apicius_Recipes": _eval_latin_paragraphs(ap_paras, group_size=6),
            "Latin_Vitruvius_NegCtrl": _eval_latin_paragraphs(vit_paras, group_size=6),
        },
        "partB_physical_diagram_label_bridge": {
            "n_affixes_bridged": len(diag_rows),
            "para_dispersion_vs_diagram_rate_r": round(float(r_diag), 4),
            "para_dispersion_vs_diagram_rate_p": round(float(p_diag), 5),
            "top_affixes_on_diagrams": sorted(diag_rows, key=lambda x: -x["para_dispersion"])[:8],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp559()
