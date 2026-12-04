#!/usr/bin/env python3
"""
Exp444: Herbal-A Paragraph-Opening Word (P0_w0) vs. Subsequent Line-Openers (Body_w0) —
Are Page/Paragraph-Opening Words Unique Plant Titles, and Do Their Stems Echo Inside the Page?

Compares inside Herbal-A (f1r-f57r):
  - P0_w0   : First word of a paragraph (is_para_start_line, w0)
  - Body_w0 : First word of subsequent lines inside a paragraph
  - Medial  : Interior words (w1..w_{L-2})

Tests:
  1. Global hapax rate (appears only once in the entire codex!), Folio IDF, and Word Length.
  2. Gallows (G:p / G:f / G:t / G:k) surge at P0_w0 vs Body_w0.
  3. Same-Folio Stem Echo Test (1,000x cross-folio permutation): Does the 3-char peeled core
     (or Levenshtein <= 1 match) of P0_w0 reappear later on the SAME plant page MORE often than
     on OTHER plant pages?
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp444_herbalA_para_first_word_p0_vs_subsequent_w0_headers.json"


def _lev1(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1:
        return False
    if a == b:
        return True
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    i = j = diff = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        else:
            diff += 1
            if diff > 1:
                return False
            j += 1
    return True


def run_exp444() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    global_cnt = Counter()
    folio_docs = defaultdict(set)
    ha_folios = set()
    p0_w0, body_w0, med_w = [], [], []
    folio_p0 = defaultdict(list)
    folio_body = defaultdict(list)

    for ln in lines_obj:
        ws = [t.word for t in ln.tokens]
        for w in ws:
            global_cnt[w] += 1
        lt = str(ln.locus_type or "")
        if ln.section == "H" and "P" in lt and str(ln.language) == "A" and len(ws) >= 4:
            ha_folios.add(ln.folio)
            for w in ws:
                folio_docs[w].add(ln.folio)
            if ln.is_para_start_line:
                p0_w0.append(ws[0])
                folio_p0[ln.folio].append(ws[0])
            else:
                body_w0.append(ws[0])
            med_w.extend(ws[1:-1])
            folio_body[ln.folio].extend(ws[1:])

    n_f = max(len(ha_folios), 1)

    def _profile(wlist: list[str]) -> dict:
        hap = sum(1 for w in wlist if global_cnt[w] == 1)
        idfs = [math.log2(n_f / max(len(folio_docs[w]), 1)) for w in wlist]
        lens = [len(w) for w in wlist]
        g_pf = sum(1 for w in wlist if _extract_5slots(w, sub_map)[1] in ("G:p", "G:f"))
        g_tk = sum(1 for w in wlist if _extract_5slots(w, sub_map)[1] in ("G:t", "G:k"))
        return {
            "n_tokens": len(wlist),
            "global_hapax_pct": round(hap / max(len(wlist), 1) * 100.0, 2),
            "mean_idf_bits": round(float(np.mean(idfs)), 3),
            "mean_word_len": round(float(np.mean(lens)), 2),
            "gallows_pf_pct": round(g_pf / max(len(wlist), 1) * 100.0, 2),
            "gallows_tk_pct": round(g_tk / max(len(wlist), 1) * 100.0, 2),
            "_hap": hap,
            "_gpf": g_pf,
            "_lens": lens,
            "_idfs": idfs,
        }

    pr_p0 = _profile(p0_w0)
    pr_bw = _profile(body_w0)
    pr_md = _profile(med_w)

    or_hap, p_hap = fisher_exact([[pr_p0["_hap"], len(p0_w0) - pr_p0["_hap"]], [pr_bw["_hap"], len(body_w0) - pr_bw["_hap"]]])
    or_gpf, p_gpf = fisher_exact([[pr_p0["_gpf"], len(p0_w0) - pr_p0["_gpf"]], [pr_bw["_gpf"], len(body_w0) - pr_bw["_gpf"]]])
    _, p_len = mannwhitneyu(pr_p0["_lens"], pr_bw["_lens"], alternative="two-sided")

    # 3. Same-Folio Echo of P0_w0 (Levenshtein <= 1 match in the rest of the SAME folio vs 1,000x cross-folio permutation)
    f_list = sorted(f for f in folio_p0 if len(folio_body[f]) >= 10)
    body_sets = {f: set(folio_body[f]) for f in f_list}

    def _echo_rate(f_order: list[str]) -> float:
        hits, tot = 0, 0
        for f_src, f_tgt in zip(f_list, f_order):
            tgt_ws = body_sets[f_tgt]
            for w0 in folio_p0[f_src]:
                tot += 1
                if any(_lev1(w0, bw) for bw in tgt_ws):
                    hits += 1
        return hits / max(tot, 1)

    obs_echo = _echo_rate(f_list)
    rng = random.Random(444)
    null_echo = []
    for _ in range(1000):
        f_shuf = list(f_list)
        rng.shuffle(f_shuf)
        null_echo.append(_echo_rate(f_shuf))
    p_echo = (1 + sum(x >= obs_echo - 1e-12 for x in null_echo)) / 1001.0

    result = {
        "experiment": "Exp444",
        "P0_w0_para_start": {k: v for k, v in pr_p0.items() if not k.startswith("_")},
        "Body_w0_line_start": {k: v for k, v in pr_bw.items() if not k.startswith("_")},
        "Medial_words": {k: v for k, v in pr_md.items() if not k.startswith("_")},
        "P0_vs_Body_w0_tests": {
            "hapax_OR": round(float(or_hap), 3),
            "hapax_fisher_p": float(f"{p_hap:.3e}"),
            "gallows_pf_OR": round(float(or_gpf), 3),
            "gallows_pf_fisher_p": float(f"{p_gpf:.3e}"),
            "word_len_mw_p": float(f"{p_len:.3e}"),
        },
        "P0_w0_same_folio_lev1_echo_test": {
            "n_folios": len(f_list),
            "obs_same_folio_echo_pct": round(obs_echo * 100.0, 2),
            "null_cross_folio_echo_pct": round(float(np.mean(null_echo)) * 100.0, 2),
            "lift_ratio": round(obs_echo / max(float(np.mean(null_echo)), 1e-9), 3),
            "perm_p_gt": round(float(p_echo), 4),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp444 (Herbal-A P0_w0 Paragraph-Openers vs Body_w0) saved to {OUT_JSON}")
    print(f"  P0_w0  : hapax={pr_p0['global_hapax_pct']}% | len={pr_p0['mean_word_len']} | IDF={pr_p0['mean_idf_bits']}b | G:pf={pr_p0['gallows_pf_pct']}%")
    print(f"  Body_w0: hapax={pr_bw['global_hapax_pct']}% | len={pr_bw['mean_word_len']} | IDF={pr_bw['mean_idf_bits']}b | G:pf={pr_bw['gallows_pf_pct']}%")
    print(f"  Tests  : hapax OR={or_hap:.2f} (p={p_hap:.2e}) | len p={p_len:.2e} | G:pf OR={or_gpf:.2f} (p={p_gpf:.2e})")
    ec = result["P0_w0_same_folio_lev1_echo_test"]
    print(f"  P0->SameFolio Lev<=1 Echo: {ec['obs_same_folio_echo_pct']}% vs null {ec['null_cross_folio_echo_pct']}% ({ec['lift_ratio']}x, perm p={ec['perm_p_gt']:.4f})")
    return result


if __name__ == "__main__":
    run_exp444()
