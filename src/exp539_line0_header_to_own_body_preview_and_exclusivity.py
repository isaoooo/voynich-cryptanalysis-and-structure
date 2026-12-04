#!/usr/bin/env python3
"""
Exp539: Does Line 0 Preview/Index Its Own Paragraph Body, Or Is It Generic Boilerplate?
(Same-Folio & Same-Section Confound-Controlled Header->Body Link Audit)

Exp536-Exp537 proved that Currier-B/Other-Prose paragraphs follow a sharp 2-stage
[Line-0 Header] -> [Homogeneous Body Lines 1..N] architecture.
Here we test the next critical functional question:
  Does Line 0 specifically preview/index the vocabulary (pure 68 roots & raw words)
  of its OWN paragraph body (Lines 1..N) MORE than it overlaps with:
    (a) OTHER paragraph bodies on the EXACT SAME FOLIO (controls for folio topic!),
    (b) OTHER paragraph bodies in the SAME SECTION (controls for section style!),
  AND does this differ between:
    - Top-6 Opening Roots (fch, pch, pa, tsh, ted, to) vs Remaining 62 Pure Roots,
    - Adjacent Body Line 1 vs Distant Body Lines (2..N)?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp539_line0_header_to_own_body_preview_and_exclusivity.json"
TOP6_OPEN = {"fch", "pch", "pa", "tsh", "ted", "to"}


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    if not common:
        return 0.0
    dot = sum(c1[k] * c2[k] for k in common)
    n1 = float(np.sqrt(sum(v * v for v in c1.values())))
    n2 = float(np.sqrt(sum(v * v for v in c2.values())))
    return dot / max(n1 * n2, 1e-12)


def _jaccard(s1: set, s2: set) -> float:
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / max(len(s1 | s2), 1)


def run_exp539() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    all_prose = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        tb = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset) for t in ln.tokens]
        for blks in tb:
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        all_prose.append((ln, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))

    def _sec(ln):
        fn = _fnum(ln.folio)
        if 75 <= fn <= 84:
            return "Balneo"
        if 103 <= fn <= 116:
            return "Q20"
        if ln.section == "H" and str(ln.language) == "B":
            return "Herbal_B"
        if ln.section == "H" and str(ln.language) == "A":
            return "Herbal_A"
        return "Other_Prose"

    # Build paragraphs with folio, section, line-by-line pure roots & raw words
    paras = []
    cur_r, cur_w, cur_fol, cur_sec = [], [], None, None
    for ln, tb in all_prose:
        sec = _sec(ln)
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur_r) >= 3:
                paras.append({
                    "folio": cur_fol,
                    "fnum": _fnum(cur_fol),
                    "section": cur_sec,
                    "lines_roots": cur_r,
                    "lines_words": cur_w,
                })
            cur_r, cur_w, cur_fol, cur_sec = [], [], ln.folio, sec
        rseq = [cands[-1] for blks in tb if (cands := [b for b in blks if b in roots68])]
        wseq = [t.word for t in ln.tokens]
        cur_r.append(rseq)
        cur_w.append(wseq)
    if len(cur_r) >= 3:
        paras.append({
            "folio": cur_fol,
            "fnum": _fnum(cur_fol),
            "section": cur_sec,
            "lines_roots": cur_r,
            "lines_words": cur_w,
        })

    # Precompute Line-0 and Body counters/sets
    for p in paras:
        p["l0_r"] = Counter(p["lines_roots"][0])
        p["body_r"] = Counter(r for seq in p["lines_roots"][1:] for r in seq)
        p["l1_r"] = Counter(p["lines_roots"][1])
        p["dist_r"] = Counter(r for seq in p["lines_roots"][2:] for r in seq)
        p["l0_w"] = Counter(p["lines_words"][0])
        p["body_w"] = Counter(w for seq in p["lines_words"][1:] for w in seq)

    by_folio = defaultdict(list)
    by_sec = defaultdict(list)
    for idx, p in enumerate(paras):
        by_folio[p["folio"]].append(idx)
        by_sec[p["section"]].append(idx)

    # Evaluate per section: Own Body vs Same-Folio Other Body vs Same-Section Other Body
    sec_stats = {}
    for sec_name in ("Balneo", "Q20", "Herbal_B", "Other_Prose", "Herbal_A", "ALL_CURRIER_B_PROSE"):
        if sec_name == "ALL_CURRIER_B_PROSE":
            idxs = [i for i, p in enumerate(paras) if p["section"] in ("Balneo", "Q20", "Herbal_B", "Other_Prose")]
        else:
            idxs = by_sec[sec_name]

        own_r, fol_r, sec_r = [], [], []
        own_w, fol_w = [], []
        own_l1, own_dist, fol_l1 = [], [], []
        # Odd vs Even split for blind replication
        odd_diff, even_diff = [], []

        for i in idxs:
            p = paras[i]
            if not p["l0_r"] or not p["body_r"]:
                continue
            same_fol_others = [j for j in by_folio[p["folio"]] if j != i and paras[j]["body_r"]]
            same_sec_others = [j for j in by_sec[p["section"]] if j != i and paras[j]["folio"] != p["folio"] and paras[j]["body_r"]]
            if not same_fol_others:
                continue

            o_r = _cos(p["l0_r"], p["body_r"])
            f_r = float(np.mean([_cos(p["l0_r"], paras[j]["body_r"]) for j in same_fol_others]))
            s_r = float(np.mean([_cos(p["l0_r"], paras[j]["body_r"]) for j in same_sec_others])) if same_sec_others else f_r

            o_w = _cos(p["l0_w"], p["body_w"])
            f_w = float(np.mean([_cos(p["l0_w"], paras[j]["body_w"]) for j in same_fol_others]))

            o_l1 = _cos(p["l0_r"], p["l1_r"])
            o_di = _cos(p["l0_r"], p["dist_r"])
            f_l1 = float(np.mean([_cos(p["l0_r"], paras[j]["l1_r"]) for j in same_fol_others]))

            own_r.append(o_r)
            fol_r.append(f_r)
            sec_r.append(s_r)
            own_w.append(o_w)
            fol_w.append(f_w)
            own_l1.append(o_l1)
            own_dist.append(o_di)
            fol_l1.append(f_l1)
            if p["fnum"] % 2 == 1:
                odd_diff.append(o_r - f_r)
            else:
                even_diff.append(o_r - f_r)

        def _wtest(a, b):
            diffs = [x - y for x, y in zip(a, b)]
            nz = [d for d in diffs if abs(d) > 1e-12]
            if len(nz) < 6:
                return 0.0, 1.0
            st, pv = wilcoxon(nz, alternative="greater")
            return float(np.mean(diffs)), float(pv)

        dr_fol, pr_fol = _wtest(own_r, fol_r)
        dr_sec, pr_sec = _wtest(own_r, sec_r)
        dw_fol, pw_fol = _wtest(own_w, fol_w)
        dl1_dist, pl1_dist = _wtest(own_l1, own_dist)

        sec_stats[sec_name] = {
            "n_paras_with_same_folio_peer": len(own_r),
            "pure_roots_own_body_cos": round(float(np.mean(own_r)), 4) if own_r else 0.0,
            "pure_roots_same_folio_other_cos": round(float(np.mean(fol_r)), 4) if fol_r else 0.0,
            "pure_roots_other_folio_same_sec_cos": round(float(np.mean(sec_r)), 4) if sec_r else 0.0,
            "pure_roots_delta_vs_same_folio": round(dr_fol, 4),
            "pure_roots_p_vs_same_folio": float(f"{pr_fol:.3e}") if pr_fol < 1e-4 else round(pr_fol, 5),
            "pure_roots_p_vs_other_folio": float(f"{pr_sec:.3e}") if pr_sec < 1e-4 else round(pr_sec, 5),
            "raw_words_own_body_cos": round(float(np.mean(own_w)), 4) if own_w else 0.0,
            "raw_words_same_folio_other_cos": round(float(np.mean(fol_w)), 4) if fol_w else 0.0,
            "raw_words_delta_vs_same_folio": round(dw_fol, 4),
            "raw_words_p_vs_same_folio": float(f"{pw_fol:.3e}") if pw_fol < 1e-4 else round(pw_fol, 5),
            "line0_to_line1_cos": round(float(np.mean(own_l1)), 4) if own_l1 else 0.0,
            "line0_to_distant_body_cos": round(float(np.mean(own_dist)), 4) if own_dist else 0.0,
            "line0_to_same_folio_other_line1_cos": round(float(np.mean(fol_l1)), 4) if fol_l1 else 0.0,
            "line1_vs_distant_p": float(f"{pl1_dist:.3e}") if pl1_dist < 1e-4 else round(pl1_dist, 5),
            "odd_folios_delta_vs_same_folio": round(float(np.mean(odd_diff)), 4) if odd_diff else 0.0,
            "even_folios_delta_vs_same_folio": round(float(np.mean(even_diff)), 4) if even_diff else 0.0,
        }

    # Test Top-6 Opening Roots exclusivity: when a Top-6 Opening Root appears on Line 0,
    # what fraction of those paragraphs ALSO repeat that exact root in their own body
    # vs other-62 roots appearing on Line 0?
    b_paras = [p for p in paras if p["section"] in ("Balneo", "Q20", "Herbal_B", "Other_Prose")]
    top6_l0_occ, top6_in_own_body, top6_in_same_fol = 0, 0, 0
    oth_l0_occ, oth_in_own_body, oth_in_same_fol = 0, 0, 0

    for idx, p in enumerate(paras):
        if p["section"] not in ("Balneo", "Q20", "Herbal_B", "Other_Prose"):
            continue
        peers = [paras[j]["body_r"] for j in by_folio[p["folio"]] if j != idx and paras[j]["body_r"]]
        if not peers:
            continue
        for r in p["l0_r"].keys():
            in_own = 1 if p["body_r"][r] > 0 else 0
            in_peer = float(np.mean([1.0 if pb[r] > 0 else 0.0 for pb in peers]))
            if r in TOP6_OPEN:
                top6_l0_occ += 1
                top6_in_own_body += in_own
                top6_in_same_fol += in_peer
            else:
                oth_l0_occ += 1
                oth_in_own_body += in_own
                oth_in_same_fol += in_peer

    root_repeat = {
        "top6_opening_roots_l0_types": top6_l0_occ,
        "top6_repeat_in_own_body_pct": round(100.0 * top6_in_own_body / max(top6_l0_occ, 1), 1),
        "top6_present_in_same_folio_other_body_pct": round(100.0 * top6_in_same_fol / max(top6_l0_occ, 1), 1),
        "other62_roots_l0_types": oth_l0_occ,
        "other62_repeat_in_own_body_pct": round(100.0 * oth_in_own_body / max(oth_l0_occ, 1), 1),
        "other62_present_in_same_folio_other_body_pct": round(100.0 * oth_in_same_fol / max(oth_l0_occ, 1), 1),
    }

    res = {
        "experiment": "Exp539",
        "title": "Line-0 Header -> Own Paragraph Body Preview vs Same-Folio Peer Control",
        "n_total_paras_ge3lines": len(paras),
        "section_preview_tests": sec_stats,
        "top6_vs_other62_body_repeat_rates": root_repeat,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp539()
