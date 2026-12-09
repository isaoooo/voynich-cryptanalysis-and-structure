#!/usr/bin/env python3
"""Exp1163 (v15.254.0): Directional Asymmetry of Within-Line Lag=1 Lev=1 Edits
& Forensic Anatomy of the Comma (',') Boundary R2 Initial Substitution 72.0% Spike.

Exp1160 found that within-line lag=1 Lev=1 adjacent pairs (1,129 obs vs 865.03 null)
are led by single-ring steps (delta_ring=1 = 69.89% of excess, z=+8.779), with top
specific edits (-d:58, +e:52, -e:52, r->l:51, +q:47, -q:46, l->r:41, +d:37, k->t:37,
t->k:33) and a sharp spike at uncertain comma boundaries (n=125: delta_ring=1=72.80%,
R2=55.20%, INITIAL=72.00%, SUB=66.40%).

This experiment resolves two open mechanistic questions:
  1. Directional Asymmetry: Across all within-line Lev=1 pairs (DOT+COMMA, n=1,060)
     and strictly within the homogeneous line interior (rel_pos in [0.2, 0.8]), are
     the top 5 edit pairs (-d/+d, +e/-e, r->l/l->r, +q/-q, k->t/t->k) and overall
     INS vs DEL directionally symmetric or do they exhibit left-to-right drift?
     Tested via exact two-sided Binomial tests (with BH-FDR) AND 500x within-paragraph
     word-order shuffle nulls (controlling marginal line-position gradients).
  2. Comma (',') R2 Initial Substitution 72.0% Spike: Dissects all 125 COMMA Lev=1
     pairs vs 935 DOT Lev=1 pairs across:
       (a) Top specific character edits and exact word pairs at COMMA vs DOT;
       (b) Cross-transcriber IT2a-n fusion audit (do ZL comma-Lev1 pairs fuse into
           a single word in IT2a-n, or remain split?);
       (c) Scribal pen-drag / final-to-initial carryover (does w1[-1] predict w2[0]?);
       (d) Davis 5-scribe (H1-H5) breakdown.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import (
    is_lev1,
    parse_prose_paragraphs_with_separators,
)
from exp1160_lag1_lev1_edit_operations_and_single_ring_volvelle_step import (
    classify_lev1_edit,
    classify_ring_delta,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy.json"


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        rank = rank_idx + 1
        q = min(prev, pvals[i] * m / rank)
        qvals[i] = q
        prev = q
    return [round(float(x), 6) for x in qvals]


def parse_it_prose_lines(it_path: Path) -> dict[tuple[str, str], list[str]]:
    """Parse IT2a-n IVTFF 2.0 prose lines keyed by (folio, locus_id) -> list of cleaned tokens."""
    out: dict[tuple[str, str], list[str]] = {}
    if not it_path.exists():
        return out
    loc_re = re.compile(r"^<([^.>]+)\.([^,>]+),([^>]+)>\s*(.*)$")
    for raw in it_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        m = loc_re.match(raw)
        if not m:
            continue
        fol, lid, tag, body = m.group(1), m.group(2), m.group(3), m.group(4)
        if "P" not in tag:
            continue
        body = re.sub(r"<[^>]*>", " ", body)
        body = re.sub(r"\{[^}]*\}", "", body)
        body = re.sub(r"@\d+;", "", body)
        body = body.replace("=", "").replace("-", "")
        toks = [t for t in re.split(r"[.,\s]+", body) if t and re.fullmatch(r"[a-z]+", t)]
        if toks:
            out[(fol, lid)] = toks
    return out


def parse_zl_prose_loci_with_ids(zl_path: Path) -> list[dict]:
    """Parse ZL3b-n IVTFF 2.0 @P/+P lines retaining (folio, lid) and exact '.' vs ',' separators."""
    lines_out = []
    loc_re = re.compile(r"^<([^.>]+)\.([^,>]+),([^>]+)>\s*(.*)$")
    for raw in zl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        m = loc_re.match(raw)
        if not m:
            continue
        fol, lid, tag, body = m.group(1), m.group(2), m.group(3), m.group(4)
        if "P" not in tag:
            continue
        body = re.sub(r"<[^>]*>", ".", body)
        body = re.sub(r"\{[^}]*\}", "", body)
        body = re.sub(r"@\d+;", "", body)
        body = body.replace("=", "").replace("-", "")
        parts = re.split(r"([.,])", body)
        toks = []
        seps = []
        cur_tok = None
        for part in parts:
            if part in (".", ","):
                if cur_tok is not None:
                    seps.append("COMMA" if part == "," else "DOT")
                    cur_tok = None
            else:
                w = part.strip()
                if w and re.fullmatch(r"[a-z]+", w):
                    toks.append(w)
                    cur_tok = w
        if len(toks) >= 2:
            while len(seps) < len(toks) - 1:
                seps.append("DOT")
            lines_out.append({"folio": fol, "lid": lid, "tokens": toks, "seps": seps[: len(toks) - 1]})
    return lines_out


def run_exp1163() -> dict:
    print("=== Exp1163 (v15.254.0): Lev=1 Directional Asymmetry & Comma R2 Initial Substitution 72.0% Spike ===")

    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    _, _, fmeta = parse_ivtff(str(ZL_PATH))
    all_prose_tokens = [t["word"] for p in paragraphs for t in p["tokens"]]
    prose_freq = Counter(all_prose_tokens)
    prose_types = set(prose_freq.keys())

    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_prose_tokens, 18, 72, 18)
    r1_list = sorted([x for x in r1_set if x], key=len, reverse=True)
    r3_list = sorted([x for x in r3_set if x], key=len, reverse=True)
    ring_cache = {w: strip_with_rings(w, r1_list, r3_list) for w in prose_types}

    # Build line lengths per paragraph to compute exact within-line relative position
    within_line_records = []
    for p in paragraphs:
        fol = p["folio"]
        scribe = fmeta.get(fol, {}).get("H", "?")
        by_line: dict[int, list[dict]] = defaultdict(list)
        for t in p["tokens"]:
            by_line[t["line_idx"]].append(t)
        for lidx, ltoks in by_line.items():
            L = len(ltoks)
            if L < 2:
                continue
            for i in range(L - 1):
                w1, w2 = ltoks[i]["word"], ltoks[i + 1]["word"]
                if w1 == w2 or not is_lev1(w1, w2):
                    continue
                op, zone, elbl = classify_lev1_edit(w1, w2)
                rdelta = classify_ring_delta(w1, w2, ring_cache)
                sep = ltoks[i]["sep_after"]
                if sep not in ("DOT", "COMMA"):
                    sep = "DOT"
                rel_pos = i / max(L - 1, 1)
                within_line_records.append(
                    {
                        "folio": fol,
                        "scribe": scribe,
                        "w1": w1,
                        "w2": w2,
                        "op": op,
                        "zone": zone,
                        "edit": elbl,
                        "ring": rdelta,
                        "sep": sep,
                        "rel_pos": rel_pos,
                        "line_pos_idx": i,
                        "line_len": L,
                    }
                )

    # Part 1: Directional Asymmetry of top 5 symmetric edit pairs + overall INS vs DEL
    target_pairs = [
        ("d_indel", "-d", "+d"),
        ("e_indel", "+e", "-e"),
        ("r_l_sub", "r->l", "l->r"),
        ("q_indel", "+q", "-q"),
        ("k_t_sub", "k->t", "t->k"),
    ]

    all_edit_counts = Counter(r["edit"] for r in within_line_records)
    interior_records = [r for r in within_line_records if 0.20 <= r["rel_pos"] <= 0.80]
    int_edit_counts = Counter(r["edit"] for r in interior_records)
    dot_records = [r for r in within_line_records if r["sep"] == "DOT"]
    comma_records = [r for r in within_line_records if r["sep"] == "COMMA"]

    # 500x within-paragraph word-order shuffle null for directional asymmetry (fwd - rev)
    para_words = [[t["word"] for t in p["tokens"]] for p in paragraphs if len(p["tokens"]) >= 2]
    pair_cache: dict[tuple[str, str], tuple[str, str, str] | None] = {}

    def fast_edit(a: str, b: str):
        k = (a, b)
        if k in pair_cache:
            return pair_cache[k]
        if a == b or not is_lev1(a, b):
            pair_cache[k] = None
            return None
        res = classify_lev1_edit(a, b)
        pair_cache[k] = res
        return res

    n_perm = 500
    rng = np.random.default_rng(1163)
    null_diffs = {name: np.zeros(n_perm, dtype=float) for name, _, _ in target_pairs}
    null_ins_del_diff = np.zeros(n_perm, dtype=float)

    for r_idx in range(n_perm):
        ec = Counter()
        oc = Counter()
        for ws in para_words:
            shuf = ws.copy()
            rng.shuffle(shuf)
            for i in range(len(shuf) - 1):
                res = fast_edit(shuf[i], shuf[i + 1])
                if res is not None:
                    oc[res[0]] += 1
                    ec[res[2]] += 1
        for name, ef, er in target_pairs:
            null_diffs[name][r_idx] = ec[ef] - ec[er]
        null_ins_del_diff[r_idx] = oc["INS"] - oc["DEL"]

    asym_rows = {}
    raw_pvals = []
    pair_names = []
    for name, ef, er in target_pairs:
        nf = all_edit_counts[ef]
        nr = all_edit_counts[er]
        ntot = nf + nr
        p_bin = float(binomtest(nf, ntot, 0.5).pvalue) if ntot > 0 else 1.0
        obs_diff = nf - nr
        mu = float(np.mean(null_diffs[name]))
        sd = float(np.std(null_diffs[name], ddof=1))
        z_null = (obs_diff - mu) / max(sd, 1e-9)

        # Interior only
        inf = int_edit_counts[ef]
        inr = int_edit_counts[er]
        p_int = float(binomtest(inf, inf + inr, 0.5).pvalue) if (inf + inr) > 0 else 1.0

        # Early / Mid / Late line terciles
        terc = {}
        for tname, lo, hi in (("early_0_33", 0.0, 0.333), ("mid_33_67", 0.333, 0.667), ("late_67_100", 0.667, 1.01)):
            tf = sum(1 for r in within_line_records if r["edit"] == ef and lo <= r["rel_pos"] < hi)
            tr = sum(1 for r in within_line_records if r["edit"] == er and lo <= r["rel_pos"] < hi)
            terc[tname] = {"fwd": tf, "rev": tr, "net_fwd_minus_rev": tf - tr}

        raw_pvals.append(p_bin)
        pair_names.append(name)
        asym_rows[name] = {
            "fwd_edit": ef,
            "rev_edit": er,
            "within_line_fwd_n": nf,
            "within_line_rev_n": nr,
            "fwd_pct": round(100.0 * nf / max(ntot, 1), 2),
            "net_diff": obs_diff,
            "binom_p_two_sided": round(p_bin, 6),
            "shuffle_null_diff_z": round(float(z_null), 3),
            "interior_fwd_n": inf,
            "interior_rev_n": inr,
            "interior_binom_p": round(p_int, 6),
            "by_line_tercile": terc,
        }

    qvals = bh_fdr(raw_pvals)
    for name, qv in zip(pair_names, qvals):
        asym_rows[name]["bh_fdr_q"] = qv

    # Overall INS vs DEL within line
    n_ins = sum(1 for r in within_line_records if r["op"] == "INS")
    n_del = sum(1 for r in within_line_records if r["op"] == "DEL")
    p_ins_del = float(binomtest(n_ins, n_ins + n_del, 0.5).pvalue)
    z_ins_del = ((n_ins - n_del) - float(np.mean(null_ins_del_diff))) / max(float(np.std(null_ins_del_diff, ddof=1)), 1e-9)

    int_ins = sum(1 for r in interior_records if r["op"] == "INS")
    int_del = sum(1 for r in interior_records if r["op"] == "DEL")
    p_int_ins_del = float(binomtest(int_ins, int_ins + int_del, 0.5).pvalue)

    # Scan ALL symmetric pairs (n_tot >= 15) for any strong hidden asymmetry
    all_sym_scan = []
    seen_sym = set()
    for elbl, cnt in all_edit_counts.items():
        if "->" in elbl:
            a, b = elbl.split("->")
            rev = f"{b}->{a}"
            key = tuple(sorted([elbl, rev]))
        elif elbl.startswith("+"):
            rev = "-" + elbl[1:]
            key = (elbl, rev)
        elif elbl.startswith("-"):
            rev = "+" + elbl[1:]
            key = (rev, elbl)
        else:
            continue
        if key in seen_sym:
            continue
        seen_sym.add(key)
        c1, c2 = all_edit_counts[key[0]], all_edit_counts[key[1]]
        if c1 + c2 >= 15:
            p = float(binomtest(c1, c1 + c2, 0.5).pvalue)
            all_sym_scan.append(
                {"fwd": key[0], "rev": key[1], "n_fwd": c1, "n_rev": c2, "n_tot": c1 + c2, "binom_p": round(p, 6)}
            )
    all_sym_scan.sort(key=lambda x: x["binom_p"])
    scan_q = bh_fdr([x["binom_p"] for x in all_sym_scan])
    for x, q in zip(all_sym_scan, scan_q):
        x["bh_fdr_q"] = q

    # Part 2: Comma (',') R2 Initial Substitution 72.0% Spike Anatomy
    comma_edits = Counter(r["edit"] for r in comma_records)
    comma_init_sub_edits = Counter(r["edit"] for r in comma_records if r["zone"] == "INITIAL" and r["op"] == "SUB")
    dot_init_sub_edits = Counter(r["edit"] for r in dot_records if r["zone"] == "INITIAL" and r["op"] == "SUB")
    comma_word_pairs = Counter(f"{r['w1']},{r['w2']}" for r in comma_records)
    comma_init_sub_pairs = Counter(
        f"{r['w1']},{r['w2']}" for r in comma_records if r["zone"] == "INITIAL" and r["op"] == "SUB"
    )
    comma_r2_pairs = Counter(f"{r['w1']},{r['w2']}" for r in comma_records if r["ring"] == "R2_STEM_ONLY")

    # Word length & fusion-to-attested-prose check at COMMA vs DOT
    comma_mean_len = float(np.mean([0.5 * (len(r["w1"]) + len(r["w2"])) for r in comma_records])) if comma_records else 0.0
    dot_mean_len = float(np.mean([0.5 * (len(r["w1"]) + len(r["w2"])) for r in dot_records])) if dot_records else 0.0
    comma_short_le3 = sum(1 for r in comma_records if len(r["w1"]) <= 3 and len(r["w2"]) <= 3)
    dot_short_le3 = sum(1 for r in dot_records if len(r["w1"]) <= 3 and len(r["w2"]) <= 3)
    _, p_short = fisher_exact(
        [
            [comma_short_le3, len(comma_records) - comma_short_le3],
            [dot_short_le3, len(dot_records) - dot_short_le3],
        ]
    )

    comma_fuses_prose = sum(1 for r in comma_records if (r["w1"] + r["w2"]) in prose_types)
    dot_fuses_prose = sum(1 for r in dot_records if (r["w1"] + r["w2"]) in prose_types)
    _, p_fuse_prose = fisher_exact(
        [
            [comma_fuses_prose, len(comma_records) - comma_fuses_prose],
            [dot_fuses_prose, len(dot_records) - dot_fuses_prose],
        ]
    )

    # Carryover / pen-drag check: does w2[0] == w1[-1] more often at COMMA than DOT?
    comma_carry = sum(1 for r in comma_records if r["w2"][0] == r["w1"][-1])
    dot_carry = sum(1 for r in dot_records if r["w2"][0] == r["w1"][-1])
    _, p_carry = fisher_exact(
        [
            [comma_carry, len(comma_records) - comma_carry],
            [dot_carry, len(dot_records) - dot_carry],
        ]
    )

    # Specific short-stem / function-word pairs (len <= 3) share of COMMA R2 INIT SUB
    comma_r2_init_sub = [
        r for r in comma_records if r["ring"] == "R2_STEM_ONLY" and r["zone"] == "INITIAL" and r["op"] == "SUB"
    ]
    comma_r2_is_short_le3 = sum(1 for r in comma_r2_init_sub if len(r["w1"]) <= 3 and len(r["w2"]) <= 3)
    comma_r2_is_daiin_class = sum(
        1 for r in comma_r2_init_sub if r["w1"].endswith("aiin") or r["w1"].endswith("al") or r["w1"].endswith("ar") or r["w1"].endswith("or") or r["w1"].endswith("ol") or r["w1"].endswith("y")
    )

    # Cross-transcriber IT2a-n check on ZL COMMA Lev=1 pairs
    it_lines = parse_it_prose_lines(IT_PATH)
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_comma_checked = 0
    it_comma_fused = 0
    it_comma_both_present_split = 0
    it_comma_diff_reading = 0
    it_dot_checked = 0
    it_dot_fused = 0

    for ln in zl_loci:
        it_toks = it_lines.get((ln["folio"], ln["lid"]))
        if not it_toks:
            continue
        it_set = set(it_toks)
        toks = ln["tokens"]
        seps = ln["seps"]
        for i in range(len(toks) - 1):
            w1, w2 = toks[i], toks[i + 1]
            if w1 == w2 or not is_lev1(w1, w2):
                continue
            sep = seps[i]
            fused = w1 + w2
            if sep == "COMMA":
                it_comma_checked += 1
                if fused in it_set:
                    it_comma_fused += 1
                elif w1 in it_set and w2 in it_set:
                    it_comma_both_present_split += 1
                else:
                    it_comma_diff_reading += 1
            else:
                it_dot_checked += 1
                if fused in it_set:
                    it_dot_fused += 1

    _, p_it_fuse = fisher_exact(
        [
            [it_comma_fused, max(it_comma_checked - it_comma_fused, 0)],
            [it_dot_fused, max(it_dot_checked - it_dot_fused, 0)],
        ]
    )

    # Davis 5-scribe breakdown of COMMA Lev=1 and R2 INIT SUB
    by_scribe = {}
    for sc in ("1", "2", "3", "4", "5"):
        sc_c = [r for r in comma_records if r["scribe"] == sc]
        sc_d = [r for r in dot_records if r["scribe"] == sc]
        n_c = len(sc_c)
        n_c_init = sum(1 for r in sc_c if r["zone"] == "INITIAL")
        n_c_r2 = sum(1 for r in sc_c if r["ring"] == "R2_STEM_ONLY")
        n_c_sub = sum(1 for r in sc_c if r["op"] == "SUB")
        by_scribe[f"H{sc}"] = {
            "n_comma_lev1": n_c,
            "n_dot_lev1": len(sc_d),
            "comma_share_of_lev1_pct": round(100.0 * n_c / max(n_c + len(sc_d), 1), 2),
            "comma_INITIAL_pct": round(100.0 * n_c_init / max(n_c, 1), 2),
            "comma_R2_pct": round(100.0 * n_c_r2 / max(n_c, 1), 2),
            "comma_SUB_pct": round(100.0 * n_c_sub / max(n_c, 1), 2),
        }

    # Chi-square across scribes on COMMA share of Lev=1
    sc_table = [[by_scribe[f"H{s}"]["n_comma_lev1"], by_scribe[f"H{s}"]["n_dot_lev1"]] for s in ("1", "2", "3", "4", "5")]
    chi2_sc, p_chi2_sc, _, _ = chi2_contingency(sc_table)

    n_sig_top5 = sum(1 for v in asym_rows.values() if v["bh_fdr_q"] < 0.05)
    n_sig_all = sum(1 for x in all_sym_scan if x["bh_fdr_q"] < 0.05)

    verdict = (
        "DIRECTIONALLY_SYMMETRIC_LEV1_WITH_SHARP_COMMA_SHORT_STEM_INITIAL_SUB_SPIKE"
        if n_sig_top5 == 0
        else "DIRECTIONAL_ASYMMETRY_DETECTED_WITH_COMMA_INITIAL_SUB_SPIKE"
    )

    result = {
        "experiment": "Exp1163",
        "title": "Directional Asymmetry of Within-Line Lag=1 Lev=1 Edits & Comma Boundary R2 Initial Substitution 72.0% Spike Anatomy",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt", "[REPO-LOCAL] data/transcriptions/IT2a-n.txt"],
            "n_within_line_lev1": len(within_line_records),
            "n_dot_lev1": len(dot_records),
            "n_comma_lev1": len(comma_records),
            "n_interior_lev1": len(interior_records),
            "n_permutations": n_perm,
        },
        "part1_directional_asymmetry": {
            "top5_edit_pairs": asym_rows,
            "overall_ins_vs_del": {
                "within_line_INS_n": n_ins,
                "within_line_DEL_n": n_del,
                "INS_pct": round(100.0 * n_ins / max(n_ins + n_del, 1), 2),
                "binom_p_two_sided": round(p_ins_del, 6),
                "shuffle_null_diff_z": round(float(z_ins_del), 3),
                "interior_INS_n": int_ins,
                "interior_DEL_n": int_del,
                "interior_binom_p": round(p_int_ins_del, 6),
            },
            "all_symmetric_pairs_ge15_top10_by_p": all_sym_scan[:10],
            "n_top5_surviving_bh_fdr_005": n_sig_top5,
            "n_all_ge15_surviving_bh_fdr_005": n_sig_all,
        },
        "part2_comma_r2_initial_sub_spike": {
            "comma_vs_dot_word_length": {
                "comma_mean_word_len": round(comma_mean_len, 3),
                "dot_mean_word_len": round(dot_mean_len, 3),
                "comma_both_len_le3_n": comma_short_le3,
                "comma_both_len_le3_pct": round(100.0 * comma_short_le3 / max(len(comma_records), 1), 2),
                "dot_both_len_le3_pct": round(100.0 * dot_short_le3 / max(len(dot_records), 1), 2),
                "short_le3_fisher_p": round(float(p_short), 8),
            },
            "prose_fusion_check": {
                "comma_w1w2_in_prose_n": comma_fuses_prose,
                "comma_w1w2_in_prose_pct": round(100.0 * comma_fuses_prose / max(len(comma_records), 1), 2),
                "dot_w1w2_in_prose_pct": round(100.0 * dot_fuses_prose / max(len(dot_records), 1), 2),
                "fisher_p": round(float(p_fuse_prose), 8),
            },
            "pen_drag_carryover_w1last_eq_w2first": {
                "comma_carry_pct": round(100.0 * comma_carry / max(len(comma_records), 1), 2),
                "dot_carry_pct": round(100.0 * dot_carry / max(len(dot_records), 1), 2),
                "fisher_p": round(float(p_carry), 6),
            },
            "it2a_cross_transcriber_fusion_audit": {
                "it_comma_checked_n": it_comma_checked,
                "it_comma_fused_n": it_comma_fused,
                "it_comma_fused_pct": round(100.0 * it_comma_fused / max(it_comma_checked, 1), 2),
                "it_comma_both_split_pct": round(100.0 * it_comma_both_present_split / max(it_comma_checked, 1), 2),
                "it_comma_diff_reading_pct": round(100.0 * it_comma_diff_reading / max(it_comma_checked, 1), 2),
                "it_dot_checked_n": it_dot_checked,
                "it_dot_fused_pct": round(100.0 * it_dot_fused / max(it_dot_checked, 1), 2),
                "it_fusion_fisher_p": round(float(p_it_fuse), 8),
            },
            "comma_r2_init_sub_profile": {
                "n_comma_r2_init_sub": len(comma_r2_init_sub),
                "pct_of_all_comma_lev1": round(100.0 * len(comma_r2_init_sub) / max(len(comma_records), 1), 2),
                "both_len_le3_pct": round(100.0 * comma_r2_is_short_le3 / max(len(comma_r2_init_sub), 1), 2),
                "common_ending_share_pct": round(100.0 * comma_r2_is_daiin_class / max(len(comma_r2_init_sub), 1), 2),
            },
            "top15_comma_edits": comma_edits.most_common(15),
            "top15_comma_init_sub_edits": comma_init_sub_edits.most_common(15),
            "top10_dot_init_sub_edits": dot_init_sub_edits.most_common(10),
            "top15_comma_word_pairs": comma_word_pairs.most_common(15),
            "top15_comma_init_sub_word_pairs": comma_init_sub_pairs.most_common(15),
            "top15_comma_r2_word_pairs": comma_r2_pairs.most_common(15),
            "by_davis_scribe": by_scribe,
            "scribe_comma_share_chi2_p": round(float(p_chi2_sc), 6),
        },
        "summary": {
            "top5_sig_bh_fdr_n": n_sig_top5,
            "all_ge15_sig_bh_fdr_n": n_sig_all,
            "overall_ins_vs_del_pct_and_p": [
                round(100.0 * n_ins / max(n_ins + n_del, 1), 2),
                round(p_ins_del, 6),
                round(float(z_ins_del), 3),
            ],
            "d_indel_fwd_rev_p": [all_edit_counts["-d"], all_edit_counts["+d"], asym_rows["d_indel"]["binom_p_two_sided"]],
            "comma_vs_dot_len_and_short_le3_pct": [
                round(comma_mean_len, 3),
                round(dot_mean_len, 3),
                round(100.0 * comma_short_le3 / max(len(comma_records), 1), 2),
                round(100.0 * dot_short_le3 / max(len(dot_records), 1), 2),
            ],
            "comma_it_fused_vs_dot_it_fused_pct": [
                round(100.0 * it_comma_fused / max(it_comma_checked, 1), 2),
                round(100.0 * it_dot_fused / max(it_dot_checked, 1), 2),
                round(float(p_it_fuse), 8),
            ],
            "comma_carry_vs_dot_carry_pct_p": [
                round(100.0 * comma_carry / max(len(comma_records), 1), 2),
                round(100.0 * dot_carry / max(len(dot_records), 1), 2),
                round(float(p_carry), 6),
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1163()
