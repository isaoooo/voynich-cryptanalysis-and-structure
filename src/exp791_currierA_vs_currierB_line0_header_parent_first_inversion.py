#!/usr/bin/env python3
"""
Exp791 (Solid 1): Why Is Currier A (Herbal_A) Symmetric (-1.54pp) While
Currier B (Stars+Balneo) Is Parent-First (+5.78pp)? — Line-0 Header &
Within-Paragraph Order Dissection
=======================================================================
Exp789 proved that even at identical ~83-token chunks, Currier B (Stars+Balneo)
maintains Parent-First temporal order (+5.78pp) while Currier A (Herbal_A)
shows ZERO Parent-First order (-1.54pp / -1.09pp) despite strong same-folio
co-occurrence (+8.00pp, z=+5.34).

Here we test WHY:
  1. Line-0 Header Inversion Test: Do Herbal_A's S2 (Lev==1) children appear
     disproportionately on Paragraph Line 0 (header line) BEFORE their Top-100
     parent appears in the body?
  2. Body-Only (Line 1+) Control: Removing all Line-0 tokens completely, does
     Herbal_A turn Parent-First or remain symmetric?
  3. Strictly Within-Paragraph Parent-First Order in Currier A vs Currier B.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev


def pf_order_stats(seqs: list[list[str]], all_cnt: Counter, r31_100: set, p1_r31: dict) -> dict:
    obs = tot = 0
    exp = 0.0
    for ws in seqs:
        if len(ws) < 10:
            continue
        first_pos = {}
        cnt_f = Counter(ws)
        for idx, w in enumerate(ws):
            if w not in first_pos:
                first_pos[w] = idx
        active_p = {w for w in ws if w in r31_100}
        seen_s = set()
        for w in ws:
            if w in p1_r31 and w not in seen_s:
                ps = [p for p in p1_r31[w] if p in active_p]
                if ps:
                    seen_s.add(w)
                    best_p = max(ps, key=lambda x: all_cnt[x])
                    tot += 1
                    if first_pos[best_p] < first_pos[w]:
                        obs += 1
                    cp, cs = cnt_f[best_p], cnt_f[w]
                    exp += cp / (cp + cs)
    obs_pct = 100.0 * obs / max(tot, 1)
    exp_pct = 100.0 * exp / max(tot, 1)
    p0 = exp / max(tot, 1)
    se = np.sqrt(max(p0 * (1.0 - p0) / max(tot, 1), 1e-9))
    z = ((obs / max(tot, 1)) - p0) / se if tot > 0 else 0.0
    return {
        "n_pairs": tot,
        "obs_pct": round(obs_pct, 2),
        "exp_pct": round(exp_pct, 2),
        "delta_pp": round(obs_pct - exp_pct, 2),
        "z_score": round(float(z), 2),
    }


def run_exp791() -> dict:
    print("=== Exp791 (Solid 1): Currier A vs Currier B Line-0 Header & Within-Para Parent-First Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    fol_all = defaultdict(list)       # folio -> list of (is_line0, stem)
    fol_sec = {}
    paras_by_grp = {"CurA_HerbalA": [], "CurB_StarsBal": []}

    cur_para = []
    cur_grp = None
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        if sec not in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
            continue
        fol_sec[r.folio] = sec
        stems = [ms_split(t.word)[0] for t in r.tokens]
        for st in stems:
            fol_all[r.folio].append((r.is_para_start_line, st))

        grp = "CurA_HerbalA" if sec == "Herbal_A" else ("CurB_StarsBal" if sec in ("Stars", "Balneo") else None)
        if r.is_para_start_line:
            if cur_para and cur_grp:
                paras_by_grp[cur_grp].append(cur_para)
            cur_para = list(stems)
            cur_grp = grp
        else:
            if grp == cur_grp and cur_grp is not None:
                cur_para.extend(stems)
    if cur_para and cur_grp:
        paras_by_grp[cur_grp].append(cur_para)

    valid_fols = [f for f in sorted(fol_all.keys()) if len(fol_all[f]) >= 40]
    all_cnt = Counter(w for f in valid_fols for _, w in fol_all[f] if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = top100 - top30
    p1_r31 = {s: [t for t in r31_100 if lev(s, t) == 1] for s in all_cnt if s not in top100 and len(s) >= 3}
    p1_r31 = {k: v for k, v in p1_r31.items() if v}

    out = {}
    for grp, target_secs in [("CurA_HerbalA", {"Herbal_A"}), ("CurB_StarsBal", {"Stars", "Balneo"})]:
        g_fols = [f for f in valid_fols if fol_sec[f] in target_secs]
        full_seqs = [[w for _, w in fol_all[f]] for f in g_fols]
        body_seqs = [[w for is_l0, w in fol_all[f] if not is_l0] for f in g_fols]

        # Line-0 enrichment of S2 (Lev==1) children vs R31..100 parents
        l0_s2 = b_s2 = l0_p = b_p = 0
        for f in g_fols:
            for is_l0, w in fol_all[f]:
                if w in p1_r31:
                    if is_l0:
                        l0_s2 += 1
                    else:
                        b_s2 += 1
                elif w in r31_100:
                    if is_l0:
                        l0_p += 1
                    else:
                        b_p += 1
        or_l0, p_l0 = fisher_exact([[l0_s2, b_s2], [l0_p, b_p]])
        s2_l0_pct = 100.0 * l0_s2 / max(l0_s2 + b_s2, 1)
        p_l0_pct = 100.0 * l0_p / max(l0_p + b_p, 1)

        pf_full = pf_order_stats(full_seqs, all_cnt, r31_100, p1_r31)
        pf_body = pf_order_stats(body_seqs, all_cnt, r31_100, p1_r31)
        pf_para = pf_order_stats(paras_by_grp[grp], all_cnt, r31_100, p1_r31)

        out[grp] = {
            "s2_in_line0_pct": round(s2_l0_pct, 1),
            "parent_in_line0_pct": round(p_l0_pct, 1),
            "s2_vs_parent_line0_or": round(float(or_l0), 2),
            "s2_vs_parent_line0_p": float(p_l0),
            "pf_full_folio": pf_full,
            "pf_body_no_line0": pf_body,
            "pf_within_paragraph": pf_para,
        }
        print(f"  [{grp}]")
        print(f"    Line-0 Share : S2={s2_l0_pct:.1f}% vs Parent={p_l0_pct:.1f}% (OR={or_l0:.2f}, Fisher p={p_l0:.2e})")
        print(f"    PF Full Folio: {pf_full['delta_pp']:+5.2f}pp (z={pf_full['z_score']:+5.2f}, n={pf_full['n_pairs']})")
        print(f"    PF Body Only : {pf_body['delta_pp']:+5.2f}pp (z={pf_body['z_score']:+5.2f}, n={pf_body['n_pairs']})")
        print(f"    PF WithinPara: {pf_para['delta_pp']:+5.2f}pp (z={pf_para['z_score']:+5.2f}, n={pf_para['n_pairs']})")

    res = {
        "experiment": "Exp791_CurrierA_vs_CurrierB_Line0_Header_ParentFirst_Inversion",
        **out,
    }
    out_p = ROOT / "results/exp791_currierA_vs_currierB_line0_header_parent_first_inversion.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp791()
