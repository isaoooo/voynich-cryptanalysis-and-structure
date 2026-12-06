#!/usr/bin/env python3
"""
Exp740 (Solid 1): Does Same-Line Exact Stem Repetition Survive Removing Top-10 / Top-20 Stems?
==============================================================================================
Exp738 showed MS 408 has strong positive same-line exact stem repetition (Lag-1/Lag-2+
z=+3.8..+5.8), led by ultra-frequent stem 'e' (1,971 repeats). Here we strip the Top-10
(and Top-20) most frequent stems from MS 408 (Currier B & A) and from Latin (Apicius & Macer)
to test whether pure content stems STILL repeat on the same line above within-paragraph shuffle!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps
from exp724_24_bridge_hubs_vs_medieval_latin_materia_medica_structure import lat_stem


def filtered_rep_test(name: str, para_lines: dict[str, list[list[str]]], ban_set: set[str], n_shuf: int = 80, seed: int = 740) -> dict:
    rng = np.random.default_rng(seed)

    def rates(pl: dict[str, list[list[str]]]) -> tuple[float, float, float]:
        l1_h = l1_t = l2_h = l2_t = all_h = all_t = 0
        for lns in pl.values():
            for ln in lns:
                L = len(ln)
                for i in range(L):
                    si = ln[i]
                    if si in ban_set:
                        continue
                    for j in range(i + 1, L):
                        sj = ln[j]
                        if sj in ban_set:
                            continue
                        eq = 1 if si == sj else 0
                        all_h += eq
                        all_t += 1
                        if j - i == 1:
                            l1_h += eq
                            l1_t += 1
                        else:
                            l2_h += eq
                            l2_t += 1
        return (
            100.0 * all_h / max(all_t, 1),
            100.0 * l1_h / max(l1_t, 1),
            100.0 * l2_h / max(l2_t, 1),
        )

    oa, o1, o2 = rates(para_lines)
    na, n1, n2 = [], [], []
    for _ in range(n_shuf):
        sh = {}
        for pid, lns in para_lines.items():
            lens = [len(ln) for ln in lns]
            pool = [w for ln in lns for w in ln]
            rng.shuffle(pool)
            out_lns, idx = [], 0
            for L in lens:
                out_lns.append(pool[idx : idx + L])
                idx += L
            sh[pid] = out_lns
        ra, r1, r2 = rates(sh)
        na.append(ra)
        n1.append(r1)
        n2.append(r2)

    def zstat(o: float, ns: list[float]) -> dict:
        mu, sd = float(np.mean(ns)), float(np.std(ns))
        z = (o - mu) / sd if sd > 1e-12 else 0.0
        p = (sum(1 for x in ns if x >= o) + 1) / (n_shuf + 1)
        return {"obs_pct": round(o, 3), "null_pct": round(mu, 3), "exc_pp": round(o - mu, 3), "z": round(float(z), 2), "p": round(float(p), 4)}

    sa, s1, s2 = zstat(oa, na), zstat(o1, n1), zstat(o2, n2)
    print(
        f"  {name:22s}: All {sa['exc_pp']:+.3f}pp (z={sa['z']:+.2f}, p={sa['p']:.4f}) | "
        f"Lag1 z={s1['z']:+.2f} | Lag2+ z={s2['z']:+.2f}"
    )
    return {"name": name, "all_sameline": sa, "lag1": s1, "lag2plus": s2}


def run_exp740() -> dict:
    print("=== Exp740: Pure Content-Stem Same-Line Exact Repetition (No Top-10 / No Top-20) ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    para_B, para_A = defaultdict(list), defaultdict(list)
    cnt_B, cnt_A = Counter(), Counter()
    for pid, fol, toks, seps in recs:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) < 5:
            continue
        sts = [ms_split(w)[0] for w in ws[1:-1]]
        d = fol_dial.get(fol)
        if d == "B":
            para_B[pid].append(sts)
            cnt_B.update(sts)
        elif d == "A":
            para_A[pid].append(sts)
            cnt_A.update(sts)
    para_B = {k: v for k, v in para_B.items() if len(v) >= 2}
    para_A = {k: v for k, v in para_A.items() if len(v) >= 2}

    top10_B = {w for w, _ in cnt_B.most_common(10)}
    top20_B = {w for w, _ in cnt_B.most_common(20)}
    top10_A = {w for w, _ in cnt_A.most_common(10)}
    top20_A = {w for w, _ in cnt_A.most_common(20)}

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    ap_lns = [[lat_stem(w) for w in ln[1:-1] if len(lat_stem(w)) >= 2] for ln in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"] if len(ln) >= 5]
    ma_lns = [[lat_stem(w) for w in ln[1:-1] if len(lat_stem(w)) >= 2] for ln in lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"] if len(ln) >= 5]
    para_ap = {f"ap_{i // 8}": ap_lns[i : i + 8] for i in range(0, len(ap_lns) - 8, 8)}
    para_ma = {f"ma_{i // 8}": ma_lns[i : i + 8] for i in range(0, len(ma_lns) - 8, 8)}
    top10_ap = {w for w, _ in Counter(w for ln in ap_lns for w in ln).most_common(10)}
    top10_ma = {w for w, _ in Counter(w for ln in ma_lns for w in ln).most_common(10)}

    res = {
        "CurB_NoTop10": filtered_rep_test("CurB_NoTop10", para_B, top10_B, n_shuf=80, seed=7401),
        "CurB_NoTop20": filtered_rep_test("CurB_NoTop20", para_B, top20_B, n_shuf=80, seed=7402),
        "CurA_NoTop10": filtered_rep_test("CurA_NoTop10", para_A, top10_A, n_shuf=80, seed=7403),
        "CurA_NoTop20": filtered_rep_test("CurA_NoTop20", para_A, top20_A, n_shuf=80, seed=7404),
        "Latin_Apicius_NoTop10": filtered_rep_test("Latin_Apicius_NoTop10", para_ap, top10_ap, n_shuf=80, seed=7405),
        "Latin_Macer_NoTop10": filtered_rep_test("Latin_Macer_NoTop10", para_ma, top10_ma, n_shuf=80, seed=7406),
    }

    out = {
        "experiment": "Exp740_NonTop10_ContentStem_SameLine_Exact_Repetition_Test",
        "results": res,
        "summary": {
            "curB_notop10_z": res["CurB_NoTop10"]["all_sameline"]["z"],
            "curB_notop10_p": res["CurB_NoTop10"]["all_sameline"]["p"],
            "curB_notop20_z": res["CurB_NoTop20"]["all_sameline"]["z"],
            "curB_notop20_p": res["CurB_NoTop20"]["all_sameline"]["p"],
            "curA_notop10_z": res["CurA_NoTop10"]["all_sameline"]["z"],
            "curA_notop10_p": res["CurA_NoTop10"]["all_sameline"]["p"],
            "macer_notop10_z": res["Latin_Macer_NoTop10"]["all_sameline"]["z"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp740_nontop10_content_stem_sameline_exact_repetition_test.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp740()
