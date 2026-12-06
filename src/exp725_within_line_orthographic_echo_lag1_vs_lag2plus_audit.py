#!/usr/bin/env python3
"""
Exp725 (Solid 1): Within-Line Orthographic Stem Echo — Adjacent Lag-1 vs Non-Adjacent Lag-2+
============================================================================================
Exp723 proved 100% of Currier B's within-paragraph same-line stem pairing (Exp716 z=+4.81)
collapsed to NULL (z=-0.41, p=0.65) once orthographically close pairs (Lev<=2 or shared
2-char prefix) were excluded. Here we dissect that orthographic echo (excluding identical
stems a==b) into strictly adjacent (Lag-1: |i-j|==1) vs non-adjacent same-line (Lag-2+:
|i-j|>=2) across Currier B, Currier A, and Latin Apicius/Macer controls!
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps
from exp723_currierB_sameline_pairs_orthographic_echo_vs_lexical_audit import is_ortho_close
from exp724_24_bridge_hubs_vs_medieval_latin_materia_medica_structure import lat_stem


def ortho_echo_lag_test(name: str, para_lines: dict[str, list[list[str]]], n_shuf: int = 80, seed: int = 725) -> dict:
    rng = np.random.default_rng(seed)

    def rates(pl: dict[str, list[list[str]]]) -> tuple[float, float, float]:
        l1_hit = l1_tot = 0
        l2_hit = l2_tot = 0
        id_hit = id_tot = 0
        for lns in pl.values():
            for ln in lns:
                L = len(ln)
                for i in range(L):
                    for j in range(i + 1, L):
                        a, b = ln[i], ln[j]
                        if a == b:
                            id_hit += 1
                            id_tot += 1
                            continue
                        id_tot += 1
                        close = 1 if is_ortho_close(a, b) else 0
                        if j - i == 1:
                            l1_hit += close
                            l1_tot += 1
                        else:
                            l2_hit += close
                            l2_tot += 1
        return (
            l1_hit / max(l1_tot, 1),
            l2_hit / max(l2_tot, 1),
            id_hit / max(id_tot, 1),
        )

    obs_l1, obs_l2, obs_id = rates(para_lines)
    n_l1, n_l2, n_id = [], [], []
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
        r1, r2, rid = rates(sh)
        n_l1.append(r1)
        n_l2.append(r2)
        n_id.append(rid)

    def stat(obs: float, nulls: list[float]) -> dict:
        mu, sd = float(np.mean(nulls)), float(np.std(nulls))
        z = (obs - mu) / sd if sd > 1e-12 else 0.0
        p = (sum(1 for x in nulls if x >= obs) + 1) / (n_shuf + 1)
        return {"obs_pct": round(100.0 * obs, 3), "null_pct": round(100.0 * mu, 3), "excess_pp": round(100.0 * (obs - mu), 3), "perm_z": round(float(z), 2), "perm_p": round(float(p), 4)}

    res = {
        "name": name,
        "n_paras": len(para_lines),
        "lag1_adjacent_nonident": stat(obs_l1, n_l1),
        "lag2plus_nonadj_nonident": stat(obs_l2, n_l2),
        "same_line_exact_repeat": stat(obs_id, n_id),
    }
    print(
        f"  {name:18s}: Lag1 {res['lag1_adjacent_nonident']['excess_pp']:+.3f}pp (z={res['lag1_adjacent_nonident']['perm_z']:+.2f}, p={res['lag1_adjacent_nonident']['perm_p']:.4f}) | "
        f"Lag2+ {res['lag2plus_nonadj_nonident']['excess_pp']:+.3f}pp (z={res['lag2plus_nonadj_nonident']['perm_z']:+.2f}, p={res['lag2plus_nonadj_nonident']['perm_p']:.4f}) | "
        f"ExactRep z={res['same_line_exact_repeat']['perm_z']:+.2f}"
    )
    return res


def run_exp725() -> dict:
    print("=== Exp725: Within-Line Orthographic Stem Echo — Lag-1 vs Lag-2+ ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    para_A, para_B = defaultdict(list), defaultdict(list)
    for pid, fol, toks, seps in recs:
        d = fol_dial.get(fol)
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            st = [ms_split(w)[0] for w in ws[1:-1]]
            if d == "B":
                para_B[pid].append(st)
            elif d == "A":
                para_A[pid].append(st)
    para_A = {k: v for k, v in para_A.items() if len(v) >= 2}
    para_B = {k: v for k, v in para_B.items() if len(v) >= 2}

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    ap_lns = [[lat_stem(w) for w in ln[1:-1] if len(lat_stem(w)) >= 2] for ln in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"] if len(ln) >= 5]
    ma_lns = [[lat_stem(w) for w in ln[1:-1] if len(lat_stem(w)) >= 2] for ln in lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"] if len(ln) >= 5]
    para_ap = {f"ap_{i // 8}": ap_lns[i : i + 8] for i in range(0, len(ap_lns) - 8, 8)}
    para_ma = {f"ma_{i // 8}": ma_lns[i : i + 8] for i in range(0, len(ma_lns) - 8, 8)}

    rB = ortho_echo_lag_test("MS408_Currier_B", para_B, n_shuf=80, seed=7251)
    rA = ortho_echo_lag_test("MS408_Currier_A", para_A, n_shuf=80, seed=7252)
    rAp = ortho_echo_lag_test("Latin_Apicius", para_ap, n_shuf=80, seed=7253)
    rMa = ortho_echo_lag_test("Latin_Macer", para_ma, n_shuf=80, seed=7254)

    out = {
        "experiment": "Exp725_Within_Line_Orthographic_Echo_Lag1_vs_Lag2Plus",
        "results": {"Currier_B": rB, "Currier_A": rA, "Latin_Apicius": rAp, "Latin_Macer": rMa},
        "summary": {
            "curB_lag1_z": rB["lag1_adjacent_nonident"]["perm_z"],
            "curB_lag1_p": rB["lag1_adjacent_nonident"]["perm_p"],
            "curB_lag2plus_z": rB["lag2plus_nonadj_nonident"]["perm_z"],
            "curB_lag2plus_p": rB["lag2plus_nonadj_nonident"]["perm_p"],
            "curA_lag1_z": rA["lag1_adjacent_nonident"]["perm_z"],
            "curA_lag2plus_z": rA["lag2plus_nonadj_nonident"]["perm_z"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp725_within_line_orthographic_echo_lag1_vs_lag2plus_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp725()
