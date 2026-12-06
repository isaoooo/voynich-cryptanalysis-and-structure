#!/usr/bin/env python3
"""
Exp682 (勝負手・W3/W4): External Cross-Linguistic Benchmark of MS 408's 3-Stage Paragraph Opening
(`Line 0` != `Line 1` != `Lines 2+` at `W_0`) vs Medieval Latin (*Apicius*, *Macer*, *Celsus*) &
*Old Italian*
================================================================================================
Exp677/680 proved MS 408 paragraphs have a crisp 3-stage opening at `W_0`:
  - Stage 1 (`Line 0` vs `Lines 2+`): `p/f` header surge
  - Stage 2 (`Line 1` vs `Lines 2+`): `o-` post-header surge & `qo-` suppression

Here we benchmark MS 408 (Currier B, Currier A, and Within-Paragraph Shuffled-Line Control) against
authentic Medieval Latin (*Macer Floridus* chapters, *Apicius* recipes, *Celsus* prose) and
*Old Italian* wrapped into matching 8-word lines:
  - Measure BOTH `JSD(Line 0, Lines 2+)` and `JSD(Line 1, Lines 2+)` (plus chi2 & Cramer's V)
    across the corpus's top-7 word-initial onset classes (`W_0`)!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(1e-12, p.sum())
    q = q / max(1e-12, q.sum())
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def eval_paragraphs(name: str, paras_w0: list[list[str]]) -> dict:
    # Build top-6 initial characters + OTHER from all W_0 words (100% blind & language-agnostic!)
    all_ch = Counter(w[0] for p in paras_w0 for w in p if w)
    top6 = [c for c, _ in all_ch.most_common(6)]
    cats = top6 + ["OTHER"]

    def cls(w: str) -> str:
        return w[0] if (w and w[0] in top6) else "OTHER"

    c0, c1, c2 = Counter(), Counter(), Counter()
    for p in paras_w0:
        if len(p) < 3:
            continue
        c0[cls(p[0])] += 1
        c1[cls(p[1])] += 1
        for w in p[2:]:
            c2[cls(w)] += 1

    v0 = np.array([c0[k] for k in cats], dtype=np.float64)
    v1 = np.array([c1[k] for k in cats], dtype=np.float64)
    v2 = np.array([c2[k] for k in cats], dtype=np.float64)

    def pair_stats(va, vb):
        mat = np.vstack([va, vb])
        keep = mat.sum(axis=0) > 0
        mat = mat[:, keep]
        chi2, p, _, _ = chi2_contingency(mat)
        n = float(mat.sum())
        return round(jsd(va, vb), 5), round(float(np.sqrt(chi2 / max(1.0, n))), 4), float(f"{p:.4g}")

    jsd0, v_0, p0 = pair_stats(v0, v2)
    jsd1, v_1, p1 = pair_stats(v1, v2)
    return {
        "corpus": name,
        "n_paras_ge3L": sum(1 for p in paras_w0 if len(p) >= 3),
        "n_l2p_lines": int(v2.sum()),
        "L0_vs_L2p_jsd": jsd0, "L0_vs_L2p_v": v_0, "L0_vs_L2p_p": p0,
        "L1_vs_L2p_jsd": jsd1, "L1_vs_L2p_v": v_1, "L1_vs_L2p_p": p1,
    }


def extract_texts(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj] if len(obj.split()) >= 24 else []
    if isinstance(obj, list):
        out = []
        for x in obj:
            out.extend(extract_texts(x))
        return out
    if isinstance(obj, dict):
        out = []
        for v in obj.values():
            out.extend(extract_texts(v))
        return out
    return []


def texts_to_paras_w0(texts: list[str], line_w: int = 8) -> list[list[str]]:
    paras = []
    for t in texts:
        ws = re.findall(r"[a-z]{2,}", t.lower())
        lns = [ws[i] for i in range(0, len(ws) - line_w + 1, line_w)]
        if len(lns) >= 3:
            paras.append(lns)
    return paras


def run_exp682() -> dict:
    print("=" * 72)
    print("EXP 682 (勝負手): 3-STAGE PARAGRAPH OPENING — MS 408 VS EXTERNAL CORPORA")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    prose_by_fol = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "P" and len(ln.tokens) >= 1:
            prose_by_fol[ln.folio].append(ln)

    ms_paras = {"B": [], "A": []}
    for fol, flines in sorted(prose_by_fol.items()):
        dial = fmeta.get(fol, {}).get("L", "")
        if dial not in ("A", "B"):
            continue
        cur = []
        for ln in flines:
            if ln.is_para_start_line and cur:
                if len(cur) >= 3:
                    ms_paras[dial].append([x.tokens[0].word for x in cur])
                cur = []
            cur.append(ln)
        if len(cur) >= 3:
            ms_paras[dial].append([x.tokens[0].word for x in cur])

    # Within-paragraph shuffled-line control for MS 408 Currier B
    rng = np.random.default_rng(42)
    ms_b_shuf = [list(rng.permutation(p)) for p in ms_paras["B"]]

    # External corpora
    lat_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    # Split Macer and Apicius by their natural chapter/recipe entries in JSON (or paragraphs)
    macer_raw = extract_texts(lat_json.get("macer_floridus", lat_json.get("macer", [])))
    apicius_raw = extract_texts(lat_json.get("apicius", []))
    pliny_raw = extract_texts(lat_json.get("pliny", []))

    # If a corpus is stored as 1 big string, split by double newline or fixed 40-word chapters
    def split_chunks(raw_list: list[str], w_per_para: int = 40) -> list[list[str]]:
        if len(raw_list) >= 20:
            return texts_to_paras_w0(raw_list, line_w=8)
        all_ws = re.findall(r"[a-z]{2,}", " ".join(raw_list).lower())
        out = []
        for i in range(0, len(all_ws) - w_per_para, w_per_para):
            chunk = all_ws[i:i + w_per_para]
            out.append([chunk[j] for j in range(0, len(chunk), 8)])
        return out

    celsus_ws = re.findall(r"[a-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").lower())
    ital_ws = re.findall(r"[a-z]{2,}", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())

    def fixed_paras(ws: list[str], n_p: int = 350, n_l: int = 5, lw: int = 8) -> list[list[str]]:
        out = []
        step = n_l * lw
        for i in range(0, min(len(ws) - step, n_p * step), step):
            out.append([ws[i + k * lw] for k in range(n_l)])
        return out

    corpora = [
        ("Voynich_CurrierB", ms_paras["B"]),
        ("Voynich_CurrierA", ms_paras["A"]),
        ("Voynich_CurB_ShufLines", ms_b_shuf),
        ("Latin_Macer_Chapters", split_chunks(macer_raw)),
        ("Latin_Apicius_Recipes", split_chunks(apicius_raw)),
        ("Latin_Pliny_Naturalis", split_chunks(pliny_raw)),
        ("Latin_Celsus_Wrapped", fixed_paras(celsus_ws)),
        ("Old_Italian_Wrapped", fixed_paras(ital_ws)),
    ]

    results = []
    print(f"  {'Corpus':24s} | {'N_para':6s} | {'L0 vs L2+ JSD (V, p)':26s} | {'L1 vs L2+ JSD (V, p)':26s}")
    print("  " + "-" * 90)
    for nm, ps in corpora:
        if len(ps) < 20:
            continue
        r = eval_paragraphs(nm, ps)
        results.append(r)
        print(
            f"  {r['corpus']:24s} | {r['n_paras_ge3L']:6d} | "
            f"{r['L0_vs_L2p_jsd']:.5f} (V={r['L0_vs_L2p_v']:.3f}, p={r['L0_vs_L2p_p']:.1e}) | "
            f"{r['L1_vs_L2p_jsd']:.5f} (V={r['L1_vs_L2p_v']:.3f}, p={r['L1_vs_L2p_p']:.1e})"
        )

    vb = results[0]
    ext_only = [r for r in results if not r["corpus"].startswith("Voynich")]
    max_ext_l0 = max(r["L0_vs_L2p_jsd"] for r in ext_only)
    max_ext_l1 = max(r["L1_vs_L2p_jsd"] for r in ext_only)
    print(f"\n  Summary:")
    print(f"    Stage 1 (L0 vs L2+ JSD): MS408_CurB={vb['L0_vs_L2p_jsd']:.5f} vs Max Ext={max_ext_l0:.5f} ({vb['L0_vs_L2p_jsd']/max(1e-6,max_ext_l0):.1f}x!)")
    print(f"    Stage 2 (L1 vs L2+ JSD): MS408_CurB={vb['L1_vs_L2p_jsd']:.5f} vs Max Ext={max_ext_l1:.5f} ({vb['L1_vs_L2p_jsd']/max(1e-6,max_ext_l1):.1f}x!)")

    out = {
        "experiment": "Exp682 (勝負手): External Cross-Linguistic Benchmark of MS 408's 3-Stage Paragraph Opening (L0 != L1 != L2+)",
        "corpora": results,
        "summary": {
            "ms408_curB_L0_jsd": vb["L0_vs_L2p_jsd"],
            "max_ext_L0_jsd": max_ext_l0,
            "L0_ratio_vs_max_ext": round(vb["L0_vs_L2p_jsd"] / max(1e-6, max_ext_l0), 2),
            "ms408_curB_L1_jsd": vb["L1_vs_L2p_jsd"],
            "max_ext_L1_jsd": max_ext_l1,
            "L1_ratio_vs_max_ext": round(vb["L1_vs_L2p_jsd"] / max(1e-6, max_ext_l1), 2),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp682_external_benchmark_3stage_paragraph_opening.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp682()
