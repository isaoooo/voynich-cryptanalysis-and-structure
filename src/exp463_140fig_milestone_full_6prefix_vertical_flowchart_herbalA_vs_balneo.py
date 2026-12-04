#!/usr/bin/env python3
"""
Exp463 (140-Figure Milestone): Complete 6-State Vertical Left-Margin Flowchart
(P0 Entry -> P:o, P:qo, P:ch, P:sh, P:d) — Direct Herbal-A (S1) vs. Balneo (S2) Alignment!

Constructs the complete vertical left-margin transition graph for BOTH Scribe 1 (Herbal-A)
and Scribe 2 (Balneo):
  1. Paragraph Entry (P0 -> Line-1 body w0): Does a paragraph opener enter the vertical
     prefix graph at a preferred node vs body-line baseline?
  2. Cross-Scribe Direct Alignment (Herbal-A S1 vs Balneo S2):
     - Spearman r on the 20 off-diagonal transition probabilities P(B|A)
     - Spearman r & sign agreement on the 10 normalized directed net-flux edges
       F(A->B) = (C(A->B) - C(B->A)) / (C(A->B) + C(B->A))
  3. Pooled Canonical Cross-Scribe Directed Graph (S1 + S2): Ranked list of all 10
     directed edges showing the universal MS 408 vertical left-margin flowchart!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp463_140fig_milestone_full_6prefix_vertical_flowchart_herbalA_vs_balneo.json"
CORE5 = ["P:o", "P:ch", "P:sh", "P:d", "P:qo"]
CORE5_SET = set(CORE5)


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _bin_p(p: str) -> str:
    return p if p in CORE5_SET else "OTHER"


def _extract_graph(folio_lines: dict[str, list[tuple[bool, str]]]) -> dict:
    p0_next = Counter()
    body_base = Counter()
    trans = Counter()
    row_tot = Counter()

    for f, rows in sorted(folio_lines.items()):
        body_seq = []
        for idx, (is_p0, p) in enumerate(rows):
            if is_p0:
                if idx + 1 < len(rows) and not rows[idx + 1][0] and rows[idx + 1][1] in CORE5_SET:
                    p0_next[rows[idx + 1][1]] += 1
            else:
                body_seq.append(p)
                if p in CORE5_SET:
                    body_base[p] += 1
        for i in range(len(body_seq) - 1):
            a, b = body_seq[i], body_seq[i + 1]
            if a in CORE5_SET and b in CORE5_SET and a != b:
                trans[(a, b)] += 1
                row_tot[a] += 1

    # P0 entry lift over body baseline
    n_p0 = max(sum(p0_next.values()), 1)
    n_bb = max(sum(body_base.values()), 1)
    p0_entry = {}
    for c in CORE5:
        p_obs = p0_next[c] / n_p0
        p_exp = body_base[c] / n_bb
        p0_entry[c] = {
            "count": int(p0_next[c]),
            "entry_pct": round(p_obs * 100.0, 2),
            "body_baseline_pct": round(p_exp * 100.0, 2),
            "lift": round(p_obs / max(p_exp, 1e-9), 3),
        }

    # Off-diagonal conditional probs P(B|A, B!=A)
    cond_p = {}
    for a in CORE5:
        for b in CORE5:
            if a != b:
                cond_p[(a, b)] = trans[(a, b)] / max(row_tot[a], 1)

    # Normalized directed flux F(A->B)
    nflux = {}
    for i in range(len(CORE5)):
        for j in range(i + 1, len(CORE5)):
            a, b = CORE5[i], CORE5[j]
            ab, ba = trans[(a, b)], trans[(b, a)]
            nflux[(a, b)] = (ab - ba) / max(ab + ba, 1)

    return {
        "n_p0_entries": int(sum(p0_next.values())),
        "p0_entry_distribution": p0_entry,
        "_trans": trans,
        "_cond_p": cond_p,
        "_nflux": nflux,
    }


def run_exp463() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ha_f, bal_f = defaultdict(list), defaultdict(list)
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        p0 = _bin_p(_extract_5slots(ws[0], sub_map)[0])
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            ha_f[ln.folio].append((bool(ln.is_para_start_line), p0))
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            bal_f[ln.folio].append((bool(ln.is_para_start_line), p0))

    g_ha = _extract_graph(ha_f)
    g_bal = _extract_graph(bal_f)

    off20 = [(a, b) for a in CORE5 for b in CORE5 if a != b]
    keys10 = [(CORE5[i], CORE5[j]) for i in range(len(CORE5)) for j in range(i + 1, len(CORE5))]

    r20, p20 = spearmanr([g_ha["_cond_p"][k] for k in off20], [g_bal["_cond_p"][k] for k in off20])
    v_ha_f = [g_ha["_nflux"][k] for k in keys10]
    v_bal_f = [g_bal["_nflux"][k] for k in keys10]
    r10, p10 = spearmanr(v_ha_f, v_bal_f)
    sign_agree = sum(1 for a, b in zip(v_ha_f, v_bal_f) if (a > 0 and b > 0) or (a < 0 and b < 0))
    sign_nz = sum(1 for a, b in zip(v_ha_f, v_bal_f) if a != 0 and b != 0)

    # Canonical pooled 10-edge directed flowchart
    edges_summary = []
    for a, b in keys10:
        ha_ab, ha_ba = g_ha["_trans"][(a, b)], g_ha["_trans"][(b, a)]
        bl_ab, bl_ba = g_bal["_trans"][(a, b)], g_bal["_trans"][(b, a)]
        tot_ab, tot_ba = ha_ab + bl_ab, ha_ba + bl_ba
        mean_nf = 0.5 * (g_ha["_nflux"][(a, b)] + g_bal["_nflux"][(a, b)])
        same_dir = (ha_ab - ha_ba) * (bl_ab - bl_ba) > 0
        if tot_ab >= tot_ba:
            dom = f"{a}->{b}"
            hi, lo = tot_ab, tot_ba
            ha_s, bl_s = f"{ha_ab}-{ha_ba}", f"{bl_ab}-{bl_ba}"
        else:
            dom = f"{b}->{a}"
            hi, lo = tot_ba, tot_ab
            ha_s, bl_s = f"{ha_ba}-{ha_ab}", f"{bl_ba}-{bl_ab}"
        edges_summary.append({
            "dominant_edge": dom,
            "pooled_fwd_vs_rev": f"{hi}-{lo}",
            "herbalA_S1": ha_s,
            "balneo_S2": bl_s,
            "both_scribes_same_direction": bool(same_dir),
            "abs_mean_norm_flux": round(abs(mean_nf), 3),
        })
    edges_summary.sort(key=lambda d: (-int(d["both_scribes_same_direction"]), -d["abs_mean_norm_flux"]))

    for g in (g_ha, g_bal):
        del g["_trans"]
        del g["_cond_p"]
        del g["_nflux"]

    result = {
        "experiment": "Exp463",
        "Herbal_A_S1": g_ha,
        "Balneo_S2": g_bal,
        "cross_scribe_S1_vs_S2_vertical_alignment": {
            "offdiag_20cell_cond_prob_spearman_r": round(float(r20), 4),
            "offdiag_20cell_p": float(p20),
            "directed_10flux_spearman_r": round(float(r10), 4),
            "directed_10flux_p": round(float(p10), 4),
            "directed_sign_agreement": f"{sign_agree}/{sign_nz}",
        },
        "canonical_pooled_directed_flowchart_10edges": edges_summary,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp463 (140-Fig Milestone: Full 6-State Vertical Flowchart S1 vs S2) saved to {OUT_JSON}")
    print(f"  S1 vs S2 20-cell cond prob: r={r20:+.4f} (p={p20:.3e})")
    print(f"  S1 vs S2 10-pair dir flux:  r={r10:+.4f} (p={p10:.4f}) | sign_agree={sign_agree}/{sign_nz}")
    print("  P0 Entry Lift (Herbal-A S1 | Balneo S2):")
    for c in CORE5:
        print(f"    {c:4s}: S1={g_ha['p0_entry_distribution'][c]['lift']:.2f}x ({g_ha['p0_entry_distribution'][c]['entry_pct']}%) | S2={g_bal['p0_entry_distribution'][c]['lift']:.2f}x ({g_bal['p0_entry_distribution'][c]['entry_pct']}%)")
    print("  Top-6 Canonical Cross-Scribe Directed Edges:")
    for e in edges_summary[:6]:
        print(f"    {e['dominant_edge']:11s}: pooled={e['pooled_fwd_vs_rev']:6s} | S1={e['herbalA_S1']:6s} | S2={e['balneo_S2']:6s} | agree={e['both_scribes_same_direction']}")
    return result


if __name__ == "__main__":
    run_exp463()
