#!/usr/bin/env python3
"""
Exp704 (Solid 1): Is MS 408's Ultra-Low Peeled-Stem Word-Order Antisymmetry (5.0%)
Uniform Across All 5 Sections Under Equal-N Subsampling?
==================================================================================
Exp703 found that MS 408's peeled stems have only 5.0% top-50 co-occurrence antisymmetry
vs 32%-42% in authentic Latin and Italian. Because smaller sections can inflate apparent
antisymmetry by finite-sample noise, this experiment compares all 5 MS 408 sections
(Herbal_A, Herbal_B, Balneo, Pharma, Stars) and 3 Latin baselines at strictly MATCHED
token counts (N = 2,000 tokens per draw, 50 bootstrap draws) plus within-line shuffle nulls.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse


def calc_antisym(lines: list[list[str]], top_k: int = 40) -> float:
    cnt = Counter(w for ln in lines for w in ln if w)
    top = [w for w, _ in cnt.most_common(top_k)]
    t2i = {w: i for i, w in enumerate(top)}
    M = np.zeros((len(top), len(top)), dtype=float)
    for ln in lines:
        for j in range(len(ln) - 1):
            a, b = ln[j], ln[j + 1]
            if a in t2i and b in t2i:
                M[t2i[a], t2i[b]] += 1.0
    L = np.log1p(M)
    S = 0.5 * (L + L.T)
    A = 0.5 * (L - L.T)
    denom = float(np.sum(S * S) + np.sum(A * A))
    return 100.0 * float(np.sum(A * A)) / denom if denom > 1e-9 else 0.0


def eval_matched_n(lines: list[list[str]], target_n: int = 2000, n_boot: int = 40, seed: int = 704) -> dict:
    rng = np.random.default_rng(seed)
    lines = [ln for ln in lines if len(ln) >= 3]
    tot_tok = sum(len(ln) for ln in lines)
    full_anti = calc_antisym(lines, top_k=40)

    if tot_tok < 600:
        return {"n_tokens": tot_tok, "full_antisym_pct": round(full_anti, 2), "matched_mean_pct": None, "shuf_mean_pct": None, "excess_pct": None}

    obs_vals, shuf_vals = [], []
    for _ in range(n_boot):
        idx = rng.permutation(len(lines))
        sub = []
        n = 0
        for i in idx:
            sub.append(lines[i])
            n += len(lines[i])
            if n >= target_n:
                break
        obs_vals.append(calc_antisym(sub, top_k=40))
        sh_sub = []
        for ln in sub:
            c = ln.copy()
            rng.shuffle(c)
            sh_sub.append(c)
        shuf_vals.append(calc_antisym(sh_sub, top_k=40))

    om, osd = float(np.mean(obs_vals)), float(np.std(obs_vals))
    sm = float(np.mean(shuf_vals))
    return {
        "n_tokens": tot_tok,
        "full_antisym_pct": round(full_anti, 2),
        "matched_target_n": min(target_n, tot_tok),
        "matched_mean_pct": round(om, 2),
        "matched_sd_pct": round(osd, 2),
        "shuf_mean_pct": round(sm, 2),
        "excess_above_shuffle_pct": round(om - sm, 2),
    }


def run_exp704() -> dict:
    print("=== Exp704: Section-Stratified Peeled-Stem Antisymmetry (Matched-N Control) ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}

    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = set()
    for _, toks, seps in zl_raw:
        for idx, w in enumerate(toks):
            if not (idx > 0 and seps[idx - 1] == ",") and not (idx < len(seps) and seps[idx] == ","):
                clear_zl.add(w)

    sec_stems = defaultdict(list)
    sec_raw = defaultdict(list)
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) < 3:
            continue
        s = fol_sec.get(fol, "Other")
        sec_raw[s].append(ws)
        sec_stems[s].append([split_morph(w)[1] or w for w in ws])

    # Load Latin baselines
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_raw = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lines = [[w.lower() for w in ln if w.isalpha()] if isinstance(ln, list) else [w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in macer_raw]
    apic_ws = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    apic_lines = [apic_ws[i:i + 8] for i in range(0, len(apic_ws) - 7, 8)]
    cels_ws = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))]
    cels_lines = [cels_ws[i:i + 8] for i in range(0, len(cels_ws) - 7, 8)]

    res_stems = {}
    res_raw = {}
    for idx, s in enumerate(["Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"]):
        res_stems[s] = eval_matched_n(sec_stems[s], target_n=2000, n_boot=40, seed=7040 + idx)
        res_raw[s] = eval_matched_n(sec_raw[s], target_n=2000, n_boot=40, seed=7050 + idx)
        st = res_stems[s]
        rw = res_raw[s]
        print(f"  {s:10s}: Stem matched={st['matched_mean_pct']:5.2f}% (shuf {st['shuf_mean_pct']:5.2f}%, exc {st['excess_above_shuffle_pct']:+5.2f}%) | Raw exc {rw['excess_above_shuffle_pct']:+5.2f}%")

    ext_res = {}
    for idx, (nm, lns) in enumerate([("Latin_Macer", macer_lines), ("Latin_Apicius", apic_lines), ("Latin_Celsus", cels_lines)]):
        ext_res[nm] = eval_matched_n(lns, target_n=2000, n_boot=40, seed=7060 + idx)
        e = ext_res[nm]
        print(f"  {nm:13s}: matched={e['matched_mean_pct']:5.2f}% (shuf {e['shuf_mean_pct']:5.2f}%, exc {e['excess_above_shuffle_pct']:+5.2f}%)")

    ms_stem_excs = [v["excess_above_shuffle_pct"] for v in res_stems.values()]
    ext_excs = [v["excess_above_shuffle_pct"] for v in ext_res.values()]

    out = {
        "experiment": "Exp704_Section_Stratified_Peeled_Stem_Antisymmetry",
        "ms408_peeled_stems_by_section": res_stems,
        "ms408_raw_words_by_section": res_raw,
        "latin_baselines_matched_n": ext_res,
        "summary": {
            "ms408_5sec_mean_stem_excess_pct": round(float(np.mean(ms_stem_excs)), 2),
            "ms408_5sec_max_stem_excess_pct": round(float(np.max(ms_stem_excs)), 2),
            "ms408_5sec_min_stem_excess_pct": round(float(np.min(ms_stem_excs)), 2),
            "latin_3corp_mean_excess_pct": round(float(np.mean(ext_excs)), 2),
            "ratio_latin_over_ms408_stem_excess": round(float(np.mean(ext_excs)) / max(0.1, float(np.mean(ms_stem_excs))), 2),
        },
        "historical_plaintext_words_claimed": 0,
    }

    out_path = ROOT / "results/exp704_section_stratified_peeled_stem_antisymmetry.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp704()
