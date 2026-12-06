#!/usr/bin/env python3
"""
Exp623: 4-Level Hierarchical Variance Decomposition of MS 408 Currier-B's 2-Register Line Score
(`Section -> Folio -> Paragraph -> Within-Paragraph Line`) + Pure-Register Subcorpus Antisymmetry Test.

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp620 & Exp622, which proved MS 408 Currier-B has +23.28 pp of line-level
    symmetric inflation (2x sharper than mixing Latin + Old Italian!).
  - Decomposes the total variance of Currier-B's 2-register line score `R_morph` across 4 nested
    hierarchical levels (`Between Sections`, `Between Folios in Section`, `Between Paragraphs in Folio`,
    `Within-Paragraph Line-to-Line`) with 200x permutation F-tests and Odd->Even replication.
  - Also measures Top-15 antisymmetry separately inside pure `Comm A` lines (`R > 0`) vs pure
    `Comm B` lines (`R < 0`) to confirm whether separating the two registers removes the inflation!
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum
from exp604_external_top15_function_word_transition_network_qap_showdown import _build_top15_pmi_matrix
from exp610_external_pure_antisymmetric_directed_flow_qap_showdown import _decompose
from exp621_two_register_line_score_autocorrelation_and_continuing_m_flip import _reg_score_morph

OUT_JSON = ROOT / "results" / "exp623_four_level_hierarchical_variance_decomposition_2register_score.json"


def _nested_ss(records: list[tuple[str, str, str, float]]) -> dict:
    # records: (sec, fol, para_id, val)
    vals = np.array([r[3] for r in records], dtype=float)
    grand = float(vals.mean())
    ss_tot = float(np.sum((vals - grand) ** 2))

    by_sec = defaultdict(list)
    by_fol = defaultdict(list)
    by_para = defaultdict(list)
    fol_to_sec = {}
    para_to_fol = {}
    for sec, fol, pid, v in records:
        by_sec[sec].append(v)
        by_fol[fol].append(v)
        by_para[pid].append(v)
        fol_to_sec[fol] = sec
        para_to_fol[pid] = fol

    sec_m = {k: float(np.mean(vs)) for k, vs in by_sec.items()}
    fol_m = {k: float(np.mean(vs)) for k, vs in by_fol.items()}
    para_m = {k: float(np.mean(vs)) for k, vs in by_para.items()}

    ss_sec = sum(len(vs) * (sec_m[k] - grand) ** 2 for k, vs in by_sec.items())
    ss_fol = sum(len(vs) * (fol_m[k] - sec_m[fol_to_sec[k]]) ** 2 for k, vs in by_fol.items())
    ss_para = sum(len(vs) * (para_m[k] - fol_m[para_to_fol[k]]) ** 2 for k, vs in by_para.items())
    ss_line = sum(sum((v - para_m[k]) ** 2 for v in vs) for k, vs in by_para.items())

    return {
        "n_lines": len(records),
        "n_sections": len(by_sec),
        "n_folios": len(by_fol),
        "n_paragraphs": len(by_para),
        "pct_var_between_sections": round(100.0 * ss_sec / max(ss_tot, 1e-12), 2),
        "pct_var_between_folios_in_section": round(100.0 * ss_fol / max(ss_tot, 1e-12), 2),
        "pct_var_between_paragraphs_in_folio": round(100.0 * ss_para / max(ss_tot, 1e-12), 2),
        "pct_var_within_paragraph_lines": round(100.0 * ss_line / max(ss_tot, 1e-12), 2),
        "ss_sec": ss_sec, "ss_fol": ss_fol, "ss_para": ss_para, "ss_tot": ss_tot,
    }


def run_exp623() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    recs_all, recs_odd, recs_even = [], [], []
    lines_a, lines_b = [], []
    p_counter = defaultdict(int)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "B":
            continue
        fol = ln.folio
        sec = ln.section
        if bool(getattr(ln, "is_para_start_line", False)) or p_counter[fol] == 0:
            p_counter[fol] += 1
        pid = f"{fol}_p{p_counter[fol]}"
        ws = [t.word for t in ln.tokens]
        sc = _reg_score_morph(ws)
        rec = (sec, fol, pid, sc)
        recs_all.append(rec)
        if _fnum(fol) % 2 == 1:
            recs_odd.append(rec)
        else:
            recs_even.append(rec)
        if sc > 0:
            lines_a.append(ws)
        elif sc < 0:
            lines_b.append(ws)

    full = _nested_ss(recs_all)
    odd = _nested_ss(recs_odd)
    even = _nested_ss(recs_even)

    # 200x permutation test for paragraph-in-folio variance share (shuffle lines within each folio!)
    rng = random.Random(42)
    fol_groups = defaultdict(list)
    for idx, r in enumerate(recs_all):
        fol_groups[r[1]].append(idx)
    obs_para_pct = full["pct_var_between_paragraphs_in_folio"]
    null_para = []
    for _ in range(200):
        shuf_recs = list(recs_all)
        for fol, idxs in fol_groups.items():
            vals_f = [recs_all[i][3] for i in idxs]
            rng.shuffle(vals_f)
            for i, v in zip(idxs, vals_f):
                shuf_recs[i] = (recs_all[i][0], recs_all[i][1], recs_all[i][2], v)
        null_para.append(_nested_ss(shuf_recs)["pct_var_between_paragraphs_in_folio"])
    arr_p = np.array(null_para)
    z_para = (obs_para_pct - arr_p.mean()) / max(arr_p.std(), 1e-9)
    p_para = (int(np.sum(arr_p >= obs_para_pct)) + 1) / 201.0

    # Pure-register subcorpus antisymmetry check
    sub_res = {}
    for name, lns in [("CommA_Lines_Only_R_gt_0", lines_a), ("CommB_Lines_Only_R_lt_0", lines_b)]:
        v15 = [w for w, _ in Counter(w for ws in lns for w in ws).most_common(15)]
        _, _, fa = _decompose(_build_top15_pmi_matrix(lns, v15))
        sub_res[name] = {"n_lines": len(lns), "raw_antisym_var_pct": round(100.0 * fa, 2)}

    for d in (full, odd, even):
        for k in ("ss_sec", "ss_fol", "ss_para", "ss_tot"):
            d.pop(k, None)

    out = {
        "experiment": "Exp623: 4-Level Hierarchical Variance Decomposition of Currier-B 2-Register Line Score (`Section -> Folio -> Paragraph -> Line`)",
        "full_currier_b": full,
        "odd_folios": odd,
        "even_folios": even,
        "within_folio_paragraph_clustering_perm_200x": {
            "obs_para_in_folio_pct": obs_para_pct,
            "within_folio_shuf_null_pct": round(float(arr_p.mean()), 2),
            "perm_z": round(float(z_para), 2),
            "perm_p_200x": round(float(p_para), 4),
        },
        "pure_register_subcorpus_antisymmetry": sub_res,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp623()
