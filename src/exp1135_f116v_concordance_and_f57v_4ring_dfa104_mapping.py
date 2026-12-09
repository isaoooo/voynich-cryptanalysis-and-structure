#!/usr/bin/env python3
"""
Exp1135 (v15.244.0 — Physical Anchor Direct Anatomy: f116v Prescription-Closing Concordance &
f57v 4-Concentric-Ring vs Exp1129 DFA-104 Decompiled Blueprint Direct Mapping):

Part 1 (f116v oror.sheey & f112v.10 sheey okchedy oror Syntactic Concordance Audit):
  - Exhaustively extracts ALL occurrences of exact `oror` (prose + labels + f116v) and all `*oror*`
    derivatives (including uncertain readings in ZL3b-n.txt) with full +-2 word context.
  - Exhaustively extracts ALL 144 prose occurrences of `sheey` with +-2 word context & top collocates.
  - Runs 5,000-iteration within-folio permutation tests checking whether the `sheey` family
    ({sheey, chedy, shedy, shey, cheey, chey}) and `oror` family ({oror, am, ary, okam, oly, dam})
    co-occur in the same line, same paragraph-final line, or ordered [sheey-fam ... oror-fam]
    prescription-closing frame significantly above chance.
  - Explicitly records the 2024 Lazarus Project multispectral imaging caveat on the f116v marginalia
    (ZL3b-n.txt transcription dependency).

Part 2 (f57v 4 Concentric Rings vs Exp1129 DFA-104 Decompiled Blueprint Direct Mapping):
  - Extracts exact tokens and Paleo 1-Glyph inventories of f57v Rings 2, 3 (4x13 periodic key
    `o l d r v x k m f t r y c`), 4, and 5 from data/ZL3b-n.txt.
  - Projects all 4 rings directly onto Exp1129's decompiled DFA-104 structural layers:
      L0: Depth-0 prefix outgoing glyphs (13 glyphs)
      L1: Depth-1..2 bottleneck hub outgoing glyphs (Top-5 bottlenecks)
      L2: Depth-3..5 accepting / closing suffix glyphs
      L3: Allowed vs Forbidden glyph bigrams (78.93% forbidden in Q20 DFA-104)
  - Runs exact Jaccard, cosine, optimal 4!=24 bijection search, and 5,000-iteration permutation
    tests to determine black-and-white whether f57v's 4 rings map to DFA-104's 4 structural layers
    or constitute an unrelated diagram system.
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph

ZL_PATH = ROOT / "data/ZL3b-n.txt"
BP_PATH = ROOT / "results/exp1129_dfa104_decompiled_blueprint.json"
OUT_JSON = ROOT / "results/exp1135_f116v_concordance_and_f57v_4ring_dfa104_mapping.json"

SHEEY_FAMILY = {"sheey", "chedy", "shedy", "shey", "cheey", "chey"}
OROR_FAMILY = {"oror", "am", "ary", "okam", "oly", "dam"}


def run_part1_f116v_concordance() -> dict:
    lines_all, _, _ = parse_ivtff(str(ZL_PATH), exclude_uncertain=False)
    lines_clean, _, _ = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)

    # 1. Exhaustive *oror* concordance (all loci, including uncertain)
    oror_exact_all = []
    oror_deriv_all = []
    for ln in lines_all:
        ws = [t.word for t in ln.tokens]
        for i, w in enumerate(ws):
            if "oror" in w:
                rec = {
                    "folio": ln.folio,
                    "line_id": ln.line_id,
                    "section": ln.section,
                    "locus_class": ln.locus_class,
                    "pos_idx": i,
                    "line_len": len(ws),
                    "is_line_final": (i == len(ws) - 1),
                    "word": w,
                    "ctx_pm2": " ".join(ws[max(0, i - 2):min(len(ws), i + 3)]),
                }
                if w == "oror":
                    oror_exact_all.append(rec)
                else:
                    oror_deriv_all.append(rec)

    # 2. Exhaustive sheey (144 clean prose) +-2 context & top collocates
    sheey_left1, sheey_right1, sheey_left2, sheey_right2 = Counter(), Counter(), Counter(), Counter()
    sheey_exact_count = 0
    prose_lines = []  # (folio, section, is_para_final, words)
    # Build paragraph-final flag on clean prose lines
    p_lines_raw = [ln for ln in lines_clean if ln.locus_class == "P"]
    for idx, ln in enumerate(p_lines_raw):
        ws = [t.word for t in ln.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        is_p_end = (idx + 1 == len(p_lines_raw)) or p_lines_raw[idx + 1].is_para_start_line or (p_lines_raw[idx + 1].folio != ln.folio)
        prose_lines.append((ln.folio, ln.section, is_p_end, ws))
        for i, w in enumerate(ws):
            if w == "sheey":
                sheey_exact_count += 1
                if i - 1 >= 0:
                    sheey_left1[ws[i - 1]] += 1
                if i + 1 < len(ws):
                    sheey_right1[ws[i + 1]] += 1
                if i - 2 >= 0:
                    sheey_left2[ws[i - 2]] += 1
                if i + 2 < len(ws):
                    sheey_right2[ws[i + 2]] += 1

    # 3. Within-folio 5,000-iteration permutation test for sheey-family x oror-family co-occurrence
    # Metrics:
    #   (a) same_line_cooc: # prose lines containing >=1 sheey-fam AND >=1 oror-fam
    #   (b) ordered_frame_cooc: # prose lines where a sheey-fam precedes a line-final oror-fam
    #   (c) para_final_cooc: # paragraph-final lines containing >=1 sheey-fam AND >=1 oror-fam
    #   (d) exact_sheey_plus_oror_fam: # prose lines containing exact `sheey` AND >=1 oror-fam
    def compute_cooc_stats(lines_list):
        same_ln = 0
        ord_fin = 0
        p_fin = 0
        exact_sh = 0
        for _, _, is_pe, ws in lines_list:
            has_sh = any(w in SHEEY_FAMILY for w in ws)
            has_or = any(w in OROR_FAMILY for w in ws)
            if has_sh and has_or:
                same_ln += 1
                if is_pe:
                    p_fin += 1
                if ws[-1] in OROR_FAMILY and any(w in SHEEY_FAMILY for w in ws[:-1]):
                    ord_fin += 1
            if ("sheey" in ws) and has_or:
                exact_sh += 1
        return same_ln, ord_fin, p_fin, exact_sh

    obs_same, obs_ord, obs_pfin, obs_ex = compute_cooc_stats(prose_lines)

    # Folio-stratified permutation: shuffle line membership of words WITHIN each folio preserving line lengths!
    rng = np.random.default_rng(113501)
    by_folio = defaultdict(list)
    for rec in prose_lines:
        by_folio[rec[0]].append(rec)

    folio_pools = []
    for fol, recs in by_folio.items():
        lens = [len(r[3]) for r in recs]
        p_ends = [r[2] for r in recs]
        pool = [w for r in recs for w in r[3]]
        # Encode tokens as compact ints: 0=other, 1=sheey_exact, 2=sheey_other, 3=oror_fam
        enc = np.array([
            1 if w == "sheey" else (2 if w in SHEEY_FAMILY else (3 if w in OROR_FAMILY else 0))
            for w in pool
        ], dtype=np.int8)
        if np.any((enc == 1) | (enc == 2)) and np.any(enc == 3):
            folio_pools.append((enc, lens, p_ends))

    n_perm = 5000
    null_same = np.zeros(n_perm)
    null_ord = np.zeros(n_perm)
    null_pfin = np.zeros(n_perm)
    null_ex = np.zeros(n_perm)

    for pi in range(n_perm):
        s_cnt = o_cnt = pf_cnt = ex_cnt = 0
        for enc, lens, p_ends in folio_pools:
            shuf = rng.permutation(enc)
            pos = 0
            for ln_len, is_pe in zip(lens, p_ends):
                seg = shuf[pos:pos + ln_len]
                pos += ln_len
                has_or = bool(np.any(seg == 3))
                if not has_or:
                    continue
                has_sh = bool(np.any((seg == 1) | (seg == 2)))
                if has_sh:
                    s_cnt += 1
                    if is_pe:
                        pf_cnt += 1
                    if seg[-1] == 3 and bool(np.any((seg[:-1] == 1) | (seg[:-1] == 2))):
                        o_cnt += 1
                if bool(np.any(seg == 1)):
                    ex_cnt += 1
        null_same[pi] = s_cnt
        null_ord[pi] = o_cnt
        null_pfin[pi] = pf_cnt
        null_ex[pi] = ex_cnt

    def pack_stat(obs, arr):
        mu = float(arr.mean())
        sd = float(arr.std() + 1e-12)
        z = (obs - mu) / sd
        p_gt = float((np.sum(arr >= obs) + 1) / (len(arr) + 1))
        return {
            "observed": int(obs),
            "null_mean": round(mu, 2),
            "ratio": round(obs / max(mu, 1e-9), 3),
            "z_score": round(float(z), 2),
            "perm_p_one_sided": round(p_gt, 4),
        }

    # Exact co-occurring lines where exact `sheey` + `oror` family appear together
    exact_sheey_oror_lines = [
        {"folio": fol, "section": sec, "is_para_final": is_pe, "line": " ".join(ws)}
        for fol, sec, is_pe, ws in prose_lines
        if ("sheey" in ws) and any(w in OROR_FAMILY for w in ws)
    ]

    return {
        "f116v_transcription_caveat": (
            "ZL3b-n.txt transcribes <f116v.1,@Lx> as `oror.sheey<!valsch vbren so nim gaf mich o>`. "
            "Multispectral imaging published by the Lazarus Project (2024) has reopened reading debates "
            "on several characters of the German-Latin marginalia; all findings here are strictly "
            "conditional on the Voynich-script tokens `oror` and `sheey` in ZL3b-n.txt."
        ),
        "oror_exact_concordance_all_loci": oror_exact_all,
        "oror_derivative_concordance_count": len(oror_deriv_all),
        "oror_derivative_sample": oror_deriv_all[:12],
        "sheey_prose_count": sheey_exact_count,
        "sheey_top10_left1": sheey_left1.most_common(10),
        "sheey_top10_right1": sheey_right1.most_common(10),
        "sheey_family": sorted(SHEEY_FAMILY),
        "oror_family": sorted(OROR_FAMILY),
        "cooccurrence_permutation_5000x": {
            "same_line_sheey_fam_and_oror_fam": pack_stat(obs_same, null_same),
            "ordered_frame_sheey_fam_before_linefinal_oror_fam": pack_stat(obs_ord, null_ord),
            "para_final_line_sheey_fam_and_oror_fam": pack_stat(obs_pfin, null_pfin),
            "exact_sheey_and_oror_fam_same_line": pack_stat(obs_ex, null_ex),
        },
        "exact_sheey_plus_oror_fam_lines_count": len(exact_sheey_oror_lines),
        "exact_sheey_plus_oror_fam_sample": exact_sheey_oror_lines[:10],
    }


def run_part2_f57v_vs_dfa104() -> dict:
    lines_all, _, _ = parse_ivtff(str(ZL_PATH), exclude_uncertain=False)
    bp = json.loads(BP_PATH.read_text(encoding="utf-8"))
    q20_bp = bp["q20_blueprint"]

    # Extract f57v 4 concentric rings (line_id 2, 3, 4, 5 are locus_class='C')
    f57v_rings = {}
    ring_names = {"2": "Ring2_OuterText", "3": "Ring3_4x13_Key", "4": "Ring4_InnerText", "5": "Ring5_CoreKey"}
    for ln in lines_all:
        lid = str(ln.line_id)
        if ln.folio == "f57v" and ln.locus_class == "C" and lid in ring_names:
            clean_ws = [re.sub(r"[^a-z]", "", t.word) for t in ln.tokens]
            clean_ws = [w for w in clean_ws if w]
            paleo_ws = [to_paleo_1glyph(w) for w in clean_ws]
            glyphs = [ch for w in paleo_ws for ch in w]
            bigrams = {(w[i], w[i + 1]) for w in paleo_ws for i in range(len(w) - 1)}
            f57v_rings[ring_names[lid]] = {
                "line_id": lid,
                "n_tokens": len(clean_ws),
                "n_glyphs": len(glyphs),
                "unique_glyphs": sorted(set(glyphs)),
                "glyph_counts": dict(Counter(glyphs).most_common()),
                "n_unique_glyphs": len(set(glyphs)),
                "paleo_bigrams": sorted(f"{a}{b}" for a, b in bigrams),
            }

    # Extract DFA-104's 4 structural glyph sets from Exp1129 blueprint + Q20 core allowed bigrams
    dfa_alpha = set(q20_bp["alphabet"])  # 22 Paleo glyphs
    lp = {x["depth"]: set(x["outgoing_glyphs"]) for x in q20_bp["layer_profile"]}
    bn_in = set()
    bn_out = set()
    for b in q20_bp["top5_bottlenecks"]:
        for g, _ in b["top_incoming_glyphs_by_traffic"]:
            bn_in.add(g)
        for g in b["all_outgoing_glyphs"]:
            bn_out.add(g)

    dfa_layers = {
        "L0_Depth0_Prefix13": lp[0],
        "L1_Depth1_2_MedialHub": bn_out,
        "L2_Top5_Bottleneck_In": bn_in,
        "L3_Depth3_5_Closing": lp[3] | lp[4] | lp[5],
    }

    # Reconstruct exact Q20 core allowed Paleo bigrams (102/484 allowed -> 78.93% forbidden)
    lines_clean, _, _ = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    q20_paleo = [
        to_paleo_1glyph(t.word)
        for ln in lines_clean
        if ln.locus_class == "P" and ln.section == "S" and ln.quire == "T"
        for t in ln.tokens
        if re.match(r"^[a-z]+$", t.word)
    ]
    q20_core = [w for w, c in Counter(q20_paleo).items() if c >= 5]
    q20_allowed_bg = {(w[i], w[i + 1]) for w in q20_core for i in range(len(w) - 1)}

    # Check non-DFA glyphs in each f57v ring (e.g., v, x, g, c!)
    ring_keys = ["Ring2_OuterText", "Ring3_4x13_Key", "Ring4_InnerText", "Ring5_CoreKey"]
    layer_keys = ["L0_Depth0_Prefix13", "L1_Depth1_2_MedialHub", "L2_Top5_Bottleneck_In", "L3_Depth3_5_Closing"]

    ring_diagnostics = {}
    for rk in ring_keys:
        gset = set(f57v_rings[rk]["unique_glyphs"])
        outside_dfa = sorted(gset - dfa_alpha)
        inside_dfa = sorted(gset & dfa_alpha)
        # Check bigram compliance of multi-char tokens in this ring against Q20 DFA-104 allowed bigrams
        bgs = [(bg[0], bg[1]) for bg in f57v_rings[rk]["paleo_bigrams"]]
        if bgs:
            n_ok = sum(1 for bg in bgs if bg in q20_allowed_bg)
            bg_comp_pct = round(100.0 * n_ok / len(bgs), 2)
        else:
            n_ok = 0
            bg_comp_pct = None
        ring_diagnostics[rk] = {
            "n_unique_glyphs": len(gset),
            "inside_dfa104_22glyphs": len(inside_dfa),
            "outside_dfa104_alien_glyphs": outside_dfa,
            "dfa104_coverage_pct": round(100.0 * len(inside_dfa) / max(len(gset), 1), 2),
            "n_ring_bigrams": len(bgs),
            "dfa104_allowed_bigram_compliance_pct": bg_comp_pct,
        }

    # 4x4 Jaccard matrix: f57v rings vs DFA-104 layers (restricting to DFA-104 22-glyph universe OR full union)
    jacc_full = {}
    for rk in ring_keys:
        gset = set(f57v_rings[rk]["unique_glyphs"])
        jacc_full[rk] = {}
        for lk in layer_keys:
            lset = dfa_layers[lk]
            j = len(gset & lset) / max(len(gset | lset), 1)
            jacc_full[rk][lk] = round(j, 4)

    # Optimal 4!=24 bijection between 4 f57v rings and 4 DFA-104 layers + 5,000-iteration random-subset null
    rng = np.random.default_rng(113502)
    full_universe = sorted(dfa_alpha | {g for rk in ring_keys for g in f57v_rings[rk]["unique_glyphs"]})

    best_bij = None
    best_mean_j = -1.0
    for perm in itertools.permutations(layer_keys):
        mj = float(np.mean([jacc_full[rk][lk] for rk, lk in zip(ring_keys, perm)]))
        if mj > best_mean_j:
            best_mean_j = mj
            best_bij = list(zip(ring_keys, perm))

    # Permutation test: draw 4 random subsets of the SAME sizes as f57v rings from full_universe, compute max bijection mean Jaccard
    ring_sizes = [len(f57v_rings[rk]["unique_glyphs"]) for rk in ring_keys]
    layer_sets = [dfa_layers[lk] for lk in layer_keys]
    n_perm = 5000
    null_max_j = np.zeros(n_perm)
    for pi in range(n_perm):
        r_sets = [set(rng.choice(full_universe, size=sz, replace=False)) for sz in ring_sizes]
        mat = [[len(rs & ls) / max(len(rs | ls), 1) for ls in layer_sets] for rs in r_sets]
        mx = 0.0
        for perm in itertools.permutations(range(4)):
            v = 0.25 * (mat[0][perm[0]] + mat[1][perm[1]] + mat[2][perm[2]] + mat[3][perm[3]])
            if v > mx:
                mx = v
        null_max_j[pi] = mx

    bij_z = float((best_mean_j - null_max_j.mean()) / (null_max_j.std() + 1e-12))
    bij_p = float((np.sum(null_max_j >= best_mean_j - 1e-12) + 1) / (n_perm + 1))

    # Specific test: Ring 3's 13-glyph periodic key (`o l d r v x k m f t r y c` -> 12 unique chars + i)
    # vs DFA-104 Depth-0 13-glyph prefix alphabet!
    r3_set = set(f57v_rings["Ring3_4x13_Key"]["unique_glyphs"])
    l0_set = dfa_layers["L0_Depth0_Prefix13"]
    r3_l0_overlap = sorted(r3_set & l0_set)
    r3_l0_jacc = len(r3_set & l0_set) / max(len(r3_set | l0_set), 1)
    null_r3 = np.array([
        len(set(rng.choice(full_universe, size=len(r3_set), replace=False)) & l0_set)
        for _ in range(5000)
    ])
    r3_p = float((np.sum(null_r3 >= len(r3_l0_overlap)) + 1) / 5001.0)

    return {
        "f57v_rings_inventory": f57v_rings,
        "dfa104_4layers": {k: sorted(v) for k, v in dfa_layers.items()},
        "ring_dfa104_diagnostics": ring_diagnostics,
        "jaccard_4x4_matrix": jacc_full,
        "optimal_4x4_bijection": {
            "mapping": best_bij,
            "mean_jaccard": round(best_mean_j, 4),
            "null_mean_max_jaccard": round(float(null_max_j.mean()), 4),
            "z_score": round(bij_z, 2),
            "perm_p_5000x": round(bij_p, 4),
        },
        "ring3_key_vs_dfa104_depth0_13glyph": {
            "ring3_unique_glyphs": sorted(r3_set),
            "dfa104_depth0_13glyphs": sorted(l0_set),
            "shared_glyphs": r3_l0_overlap,
            "n_shared": len(r3_l0_overlap),
            "jaccard": round(r3_l0_jacc, 4),
            "null_mean_shared": round(float(null_r3.mean()), 2),
            "perm_p_5000x": round(r3_p, 4),
        },
    }


def run_exp1135() -> dict:
    p1 = run_part1_f116v_concordance()
    p2 = run_part2_f57v_vs_dfa104()
    result = {
        "experiment": "Exp1135",
        "version": "v15.244.0",
        "title": "Physical Anchor Direct Anatomy: f116v Prescription-Closing Concordance (oror/sheey) & f57v 4-Ring vs Exp1129 DFA-104 Blueprint Mapping",
        "part1_f116v_concordance": p1,
        "part2_f57v_vs_dfa104": p2,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_exp1135()
    p1 = res["part1_f116v_concordance"]
    print("=== Exp1135 Part 1: f116v oror/sheey Concordance & Co-Occurrence ===")
    print(f"Exact `oror` all loci: {len(p1['oror_exact_concordance_all_loci'])}, `*oror*` derivatives: {p1['oror_derivative_concordance_count']}")
    for r in p1["oror_exact_concordance_all_loci"]:
        print(f"  {r['folio']}.{r['line_id']} ({r['section']}/{r['locus_class']} {r['pos_idx']+1}/{r['line_len']} fin={r['is_line_final']}): {r['ctx_pm2']}")
    print("sheey prose count:", p1["sheey_prose_count"], "| top5 right1:", p1["sheey_top10_right1"][:5])
    for k, v in p1["cooccurrence_permutation_5000x"].items():
        print(f"  {k:<52} obs={v['observed']:>3} null={v['null_mean']:>5.1f} ratio={v['ratio']:.3f}x z={v['z_score']:+.2f} p={v['perm_p_one_sided']:.4f}")

    p2 = res["part2_f57v_vs_dfa104"]
    print("\n=== Exp1135 Part 2: f57v 4-Ring vs DFA-104 Blueprint ===")
    for rk, d in p2["ring_dfa104_diagnostics"].items():
        print(f"  {rk:<18} uniq={d['n_unique_glyphs']:>2} inDFA={d['inside_dfa104_22glyphs']:>2} ({d['dfa104_coverage_pct']:>5.1f}%) alien={d['outside_dfa104_alien_glyphs']} bg_comp={d['dfa104_allowed_bigram_compliance_pct']}%")
    ob = p2["optimal_4x4_bijection"]
    print(f"  Optimal 4x4 Bijection: meanJ={ob['mean_jaccard']:.4f} vs null={ob['null_mean_max_jaccard']:.4f} (z={ob['z_score']:+.2f}, p={ob['perm_p_5000x']:.4f})")
    r3 = p2["ring3_key_vs_dfa104_depth0_13glyph"]
    print(f"  Ring3 vs DFA-Depth0: shared={r3['n_shared']}/{len(r3['ring3_unique_glyphs'])} {r3['shared_glyphs']} J={r3['jaccard']:.4f} vs null={r3['null_mean_shared']:.2f} (p={r3['perm_p_5000x']:.4f})")
