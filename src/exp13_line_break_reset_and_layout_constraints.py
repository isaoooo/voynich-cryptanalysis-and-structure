#!/usr/bin/env python3
"""
Experiment 13: Line-Break Boundary Reset Test, Physical Line-Width Cutout Adaptation,
and Paragraph-Initial Gallows Decay Curve (Axis 2 — Physical Layout vs. Linguistic Syntax).

  13A. Mid-Paragraph Line-Break Reset Test (`Within-Line` vs. `Cross-Line Wrap`):
       Tests whether MS 408's cross-word domino coupling (`Ending -> Onset` excess MI and
       exhaustive `342`-pair `-r vs -l -> a-/d-` contrast) persists across physical line wraps
       (`last word of line k -> first word of line k+1` strictly INSIDE continuous `@P` paragraphs)
       or resets at line boundaries. Includes sample-size-matched Within-Line subsampling (`N_wrap`)
       and positive controls on Celsus Latin and Dante Old Italian wrapped to Voynich line lengths.
  13B. Illustration Cutout / Physical Line-Width Correlation:
       Within-folio paired comparison (folio-clustered Wilcoxon) between short illustration-intruded
       `@P` lines (`2–5` words) and full-width `@P` lines (`9–13` words) on the exact same folio,
       testing whether scribes shortened words or shifted suffixes (`-y`, `-dy`, `-edy`, `-m`) near
       physical margin constraints.
  13C. Paragraph-Initial Gallows (`p/f` vs. `k/t`) Multi-Line Decay Curve:
       Measures `p/f` and `k/t` rates across Lines `1, 2, 3, 4, 5+` of multi-line paragraphs to
       distinguish a discrete Line-1 header effect from a gradual multi-line decay.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import folio_block_bootstrap_ci, word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import END_CLASSES, ONS_CLASSES, mi_from_2d_counts


def raw_char_edge_excess_mi(lines_of_words, seed=42, n_shuf=500):
    """
    Computes Within-Line (subsampled to N_wrap) vs. Cross-Line-Wrap raw 2-char edge Excess MI
    for any tokenized corpus formatted as a list of paragraphs (each paragraph = list of lines).
    """
    rng = np.random.default_rng(seed)
    within_pairs = []
    wrap_pairs = []
    for para in lines_of_words:
        for li, ws in enumerate(para):
            for i in range(len(ws) - 1):
                within_pairs.append((ws[i][-2:], ws[i + 1][:2]))
            if li + 1 < len(para) and len(ws) >= 1 and len(para[li + 1]) >= 1:
                wrap_pairs.append((ws[-1][-2:], para[li + 1][0][:2]))

    N_wrap = len(wrap_pairs)
    if N_wrap < 50:
        return None

    # Map top 15 endings and top 15 onsets to integer bins + 'other' so alphabet cardinality is uniform
    top_e = {k for k, _ in Counter(a for a, _ in within_pairs).most_common(15)}
    top_o = {k for k, _ in Counter(b for _, b in within_pairs).most_common(15)}
    e_list = sorted(top_e) + ["OTHER"]
    o_list = sorted(top_o) + ["OTHER"]
    e2i = {c: i for i, c in enumerate(e_list)}
    o2i = {c: i for i, c in enumerate(o_list)}
    Ke, Ko = len(e_list), len(o_list)

    def pair_excess_mi(pairs):
        ea = np.array([e2i.get(a, Ke - 1) for a, _ in pairs], dtype=np.int32)
        oa = np.array([o2i.get(b, Ko - 1) for _, b in pairs], dtype=np.int32)
        obs = mi_from_2d_counts(np.bincount(ea * Ko + oa, minlength=Ke * Ko).reshape(Ke, Ko))
        nulls = np.empty(n_shuf, dtype=np.float64)
        op = oa.copy()
        for r in range(n_shuf):
            rng.shuffle(op)
            nulls[r] = mi_from_2d_counts(np.bincount(ea * Ko + op, minlength=Ke * Ko).reshape(Ke, Ko))
        ex = obs - float(nulls.mean())
        sd = float(nulls.std()) + 1e-12
        p = float((1 + int(np.sum(nulls >= obs - 1e-12))) / (n_shuf + 1))
        return round(ex, 5), round(ex / sd, 2), round(p, 5)

    # Subsample within_pairs to exact N_wrap across 20 draws for exact sample-size-matched comparison!
    sub_exs = []
    for _ in range(20):
        idx = rng.choice(len(within_pairs), size=N_wrap, replace=False)
        ex_sub, _, _ = pair_excess_mi([within_pairs[i] for i in idx])
        sub_exs.append(ex_sub)
    within_matched_ex = float(np.mean(sub_exs))
    wrap_ex, wrap_z, wrap_p = pair_excess_mi(wrap_pairs)

    return {
        "n_wrap_pairs": N_wrap,
        "within_line_matched_N_excess_mi_bits": round(within_matched_ex, 5),
        "cross_line_wrap_excess_mi_bits": wrap_ex,
        "cross_line_wrap_z": wrap_z,
        "cross_line_wrap_perm_p": wrap_p,
        "wrap_retention_pct": round(100.0 * wrap_ex / max(within_matched_ex, 1e-6), 1),
    }


def run_exp13():
    print("\n=== EXP 13: LINE-BREAK BOUNDARY RESET, CUTOUT LINE WIDTH & GALLOWS DECAY ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]

    # Reconstruct continuous `@P` paragraphs strictly within each folio
    paragraphs = []
    cur_para = []
    prev_fol = None
    for ln in p_lines:
        if ln.folio != prev_fol or ln.is_para_start_line:
            if len(cur_para) >= 2:
                paragraphs.append((prev_fol, cur_para))
            cur_para = [ln]
            prev_fol = ln.folio
        else:
            cur_para.append(ln)
        if ln.is_para_end_line:
            if len(cur_para) >= 2:
                paragraphs.append((ln.folio, cur_para))
            cur_para = []
    if len(cur_para) >= 2:
        paragraphs.append((prev_fol, cur_para))

    # ---------- 13A: Mid-Paragraph Line-Break Reset Test ----------
    e_all = END_CLASSES + ["other"]
    o_all = ONS_CLASSES + ["other"]
    e2i = {c: i for i, c in enumerate(e_all)}
    o2i = {c: i for i, c in enumerate(o_all)}
    Ke, Ko = len(e_all), len(o_all)

    # Collect Within-Line pairs vs. Mid-Paragraph Cross-Line-Wrap pairs per folio
    fol_within = defaultdict(list)
    fol_wrap = defaultdict(list)
    for fol, plns in paragraphs:
        for li, ln in enumerate(plns):
            ws = [t.word for t in ln.tokens]
            for i in range(len(ws) - 1):
                fol_within[fol].append((ws[i], ws[i + 1]))
            if li + 1 < len(plns):
                ws_next = [t.word for t in plns[li + 1].tokens]
                if ws and ws_next:
                    fol_wrap[fol].append((ws[-1], ws_next[0]))

    def within_folio_pair_mi(fol_pair_dict, n_perm=2000, seed=13):
        rng = np.random.default_rng(seed)
        fols = sorted(fol_pair_dict.keys())
        e_arr, o_arr, slices = [], [], []
        pos = 0
        for f in fols:
            prs = fol_pair_dict[f]
            if len(prs) < 2:
                continue
            for u, v in prs:
                e_arr.append(e2i.get(word_ending_class(u), Ke - 1))
                o_arr.append(o2i.get(word_onset_class(v), Ko - 1))
            slices.append((pos, pos + len(prs)))
            pos += len(prs)
        ea = np.array(e_arr, dtype=np.int32)
        oa = np.array(o_arr, dtype=np.int32)
        obs = mi_from_2d_counts(np.bincount(ea * Ko + oa, minlength=Ke * Ko).reshape(Ke, Ko))
        nulls = np.empty(n_perm, dtype=np.float64)
        op = oa.copy()
        for r in range(n_perm):
            for s0, s1 in slices:
                seg = oa[s0:s1].copy()
                rng.shuffle(seg)
                op[s0:s1] = seg
            nulls[r] = mi_from_2d_counts(np.bincount(ea * Ko + op, minlength=Ke * Ko).reshape(Ke, Ko))
        ex = obs - float(nulls.mean())
        sd = float(nulls.std()) + 1e-12
        p = float((1 + int(np.sum(nulls >= obs - 1e-12))) / (n_perm + 1))
        return {
            "n_pairs": int(len(ea)),
            "obs_mi_bits": round(obs, 5),
            "within_folio_null_mi_bits": round(float(nulls.mean()), 5),
            "excess_mi_bits": round(ex, 5),
            "z_score": round(ex / sd, 2),
            "empirical_perm_p": round(p, 5),
        }

    mi_within_full = within_folio_pair_mi(fol_within, n_perm=2000, seed=13)
    mi_wrap = within_folio_pair_mi(fol_wrap, n_perm=2000, seed=14)

    # Sample-size matched within-line subsampling: draw exact same number of pairs per folio as `fol_wrap[fol]`!
    rng_sub = np.random.default_rng(15)
    matched_within_excess = []
    for rep in range(30):
        sub_dict = {}
        for f, wprs in fol_wrap.items():
            in_prs = fol_within[f]
            if len(in_prs) >= len(wprs) and len(wprs) >= 2:
                idx = rng_sub.choice(len(in_prs), size=len(wprs), replace=False)
                sub_dict[f] = [in_prs[i] for i in idx]
        r_sub = within_folio_pair_mi(sub_dict, n_perm=200, seed=100 + rep)
        matched_within_excess.append(r_sub["excess_mi_bits"])
    matched_within_mean = float(np.mean(matched_within_excess))

    # Exhaustive 342-pair (-r vs -l) -> a- and -> d- at Within-Line vs. Mid-Paragraph Line-Wrap!
    vocab = Counter(t.word for ln in p_lines for t in ln.tokens)
    stems_rl = {w[:-1] for w in vocab if len(w) >= 2 and w.endswith("r") and (w[:-1] + "l") in vocab}
    r_set, l_set = {s + "r" for s in stems_rl}, {s + "l" for s in stems_rl}

    def eval_rl_pairs(pair_dict):
        ra, rd, nr, la, ld, nl = 0, 0, 0, 0, 0, 0
        for prs in pair_dict.values():
            for u, v in prs:
                ia = 1 if v.startswith("a") else 0
                id_ = 1 if v.startswith("d") else 0
                if u in r_set: ra += ia; rd += id_; nr += 1
                elif u in l_set: la += ia; ld += id_; nl += 1
        or_a, p_a = fisher_exact([[ra, nr - ra], [la, nl - la]]) if nr > 0 and nl > 0 else (1.0, 1.0)
        or_d, p_d = fisher_exact([[rd, nr - rd], [ld, nl - ld]]) if nr > 0 and nl > 0 else (1.0, 1.0)
        return {
            "n_r": nr, "n_l": nl,
            "r_to_a_pct": round(100.0 * ra / max(nr, 1), 2),
            "l_to_a_pct": round(100.0 * la / max(nl, 1), 2),
            "diff_a_pct": round(100.0 * (ra / max(nr, 1) - la / max(nl, 1)), 2),
            "fisher_or_a": round(float(or_a), 2) if not math.isinf(or_a) else 999.0,
            "fisher_p_a": float(p_a),
            "r_to_d_pct": round(100.0 * rd / max(nr, 1), 2),
            "l_to_d_pct": round(100.0 * ld / max(nl, 1), 2),
            "diff_d_pct": round(100.0 * (rd / max(nr, 1) - ld / max(nl, 1)), 2),
            "fisher_p_d": float(p_d),
        }

    rl_within = eval_rl_pairs(fol_within)
    rl_wrap = eval_rl_pairs(fol_wrap)

    # Positive Controls: Wrap Celsus Latin & Dante Old Italian into Voynich-matched 9-word lines / 6-line paragraphs!
    def chunk_into_voynich_geometry(words, line_len=9, lines_per_para=6):
        paras = []
        lines_buf = [words[i:i + line_len] for i in range(0, len(words) - line_len, line_len)]
        for j in range(0, len(lines_buf) - lines_per_para, lines_per_para):
            paras.append(lines_buf[j:j + lines_per_para])
        return paras

    lat_words = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if len(w) >= 2][:28000]
    ita_words = [w for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if len(w) >= 2][:28000]
    voy_paras_raw = [[[t.word for t in ln.tokens] for ln in plns] for _, plns in paragraphs]

    wrap_controls = {
        "Voynich_MS408_Real": raw_char_edge_excess_mi(voy_paras_raw, seed=42),
        "PosCtrl_Celsus_Latin_Wrapped": raw_char_edge_excess_mi(chunk_into_voynich_geometry(lat_words), seed=43),
        "PosCtrl_Dante_Italian_Wrapped": raw_char_edge_excess_mi(chunk_into_voynich_geometry(ita_words), seed=44),
    }

    print(
        f"  [13A] Voynich Ending->Onset Excess MI: Within-Line={mi_within_full['excess_mi_bits']:.4f}b (matched-N={matched_within_mean:.4f}b) -> "
        f"Cross-Line Wrap={mi_wrap['excess_mi_bits']:.4f}b (z={mi_wrap['z_score']:+.2f}, p={mi_wrap['empirical_perm_p']:.4f}; "
        f"retention={100.0*mi_wrap['excess_mi_bits']/max(matched_within_mean,1e-6):.1f}%)"
    )
    print(
        f"  [13A] Exhaustive (-r vs -l)->a-: Within-Line={rl_within['r_to_a_pct']}% vs {rl_within['l_to_a_pct']}% (diff={rl_within['diff_a_pct']:+.2f}%, p={rl_within['fisher_p_a']:.2e}) -> "
        f"Cross-Line Wrap={rl_wrap['r_to_a_pct']}% vs {rl_wrap['l_to_a_pct']}% (diff={rl_wrap['diff_a_pct']:+.2f}%, n={rl_wrap['n_r']}/{rl_wrap['n_l']}, p={rl_wrap['fisher_p_a']:.4f})"
    )
    print(
        f"  [13A] Raw 2-Char Wrap Retention vs Natural Languages: "
        f"Voynich={wrap_controls['Voynich_MS408_Real']['wrap_retention_pct']}% vs "
        f"Latin={wrap_controls['PosCtrl_Celsus_Latin_Wrapped']['wrap_retention_pct']}%, "
        f"Italian={wrap_controls['PosCtrl_Dante_Italian_Wrapped']['wrap_retention_pct']}%"
    )

    # ---------- 13B: Illustration Cutout / Physical Line-Width Correlation ----------
    # Compare short illustration-intruded non-final lines (2-5 words, excluding paragraph-final short lines!)
    # vs. full-width lines (9-13 words) on the EXACT SAME FOLIO!
    fol_short, fol_full = defaultdict(list), defaultdict(list)
    for ln in p_lines:
        if ln.is_para_end_line or ln.is_para_start_line:
            continue  # Exclude paragraph-start and paragraph-final lines to avoid boundary confounds!
        nt = len(ln.tokens)
        ws = [t.word for t in ln.tokens]
        if 2 <= nt <= 5:
            fol_short[ln.folio].append(ws)
        elif 9 <= nt <= 13:
            fol_full[ln.folio].append(ws)

    paired_fols = [f for f in sorted(fol_short) if len(fol_short[f]) >= 2 and len(fol_full[f]) >= 2]
    d_wlen, d_end_m, d_end_y = [], [], []
    for f in paired_fols:
        sw = [w for lws in fol_short[f] for w in lws]
        fw = [w for lws in fol_full[f] for w in lws]
        d_wlen.append(float(np.mean([len(w) for w in sw]) - np.mean([len(w) for w in fw])))
        d_end_m.append(float(np.mean([lws[-1].endswith("m") for lws in fol_short[f]]) - np.mean([lws[-1].endswith("m") for lws in fol_full[f]])))
        d_end_y.append(float(np.mean([w.endswith("y") for w in sw]) - np.mean([w.endswith("y") for w in fw])))

    res_13b = {
        "n_paired_folios_short2_5_vs_full9_13": len(paired_fols),
        "mean_word_len_diff_short_minus_full_chars": round(float(np.mean(d_wlen)), 4),
        "word_len_diff_95ci": folio_block_bootstrap_ci(d_wlen),
        "word_len_wilcoxon_p": round(float(wilcoxon(d_wlen)[1]), 5),
        "line_end_m_diff_pct": round(100.0 * float(np.mean(d_end_m)), 2),
        "line_end_m_wilcoxon_p": round(float(wilcoxon(d_end_m)[1]), 5),
        "overall_y_ending_diff_pct": round(100.0 * float(np.mean(d_end_y)), 2),
        "overall_y_ending_wilcoxon_p": round(float(wilcoxon(d_end_y)[1]), 5),
    }
    print(
        f"  [13B] Cutout Short Lines (2-5w) vs Full Lines (9-13w) on Same Folio (n={len(paired_fols)} fols, excl. para-start/end): "
        f"dWordLen={res_13b['mean_word_len_diff_short_minus_full_chars']:+.3f} chars (p={res_13b['word_len_wilcoxon_p']:.4f}) | "
        f"dLineEnd_m={res_13b['line_end_m_diff_pct']:+.2f}% (p={res_13b['line_end_m_wilcoxon_p']:.4f})"
    )

    # ---------- 13C: Paragraph-Initial Gallows (`p/f` and `k/t`) Line-by-Line Decay Curve ----------
    line_idx_pf = defaultdict(list)
    line_idx_kt = defaultdict(list)
    for _, plns in paragraphs:
        if len(plns) < 5:
            continue
        for li, ln in enumerate(plns):
            bucket = f"Line_{li + 1}" if li < 4 else "Line_5_plus"
            for t in ln.tokens:
                w = t.word
                line_idx_pf[bucket].append(1.0 if ("p" in w or "f" in w) else 0.0)
                line_idx_kt[bucket].append(1.0 if ("k" in w or "t" in w) else 0.0)

    decay_curve = {}
    for bk in ("Line_1", "Line_2", "Line_3", "Line_4", "Line_5_plus"):
        decay_curve[bk] = {
            "n_tokens": len(line_idx_pf[bk]),
            "pf_gallows_pct": round(100.0 * float(np.mean(line_idx_pf[bk])), 2),
            "kt_gallows_pct": round(100.0 * float(np.mean(line_idx_kt[bk])), 2),
        }
    print(
        "  [13C] Paragraph Gallows Decay (p/f %): "
        + " -> ".join(f"{bk}={decay_curve[bk]['pf_gallows_pct']}%" for bk in ("Line_1", "Line_2", "Line_3", "Line_4", "Line_5_plus"))
    )

    # Also extract Mid-Line Illustration-Gap (`<->`) pairs directly from raw ZL3b-n.txt `@P` lines!
    import re
    fol_plant_gap = defaultdict(list)
    line_re_raw = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    for raw in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if "<->" not in raw or raw.startswith("#"):
            continue
        m = line_re_raw.match(raw)
        if not m:
            continue
        fol, _, ltag, body = m.groups()
        if not re.sub(r"^[@+*=~&]+", "", ltag).startswith("P"):
            continue
        s = re.sub(r"<!.*?>", "", body)
        s = re.sub(r"\[([^\]]+)\]", lambda x: x.group(1).split(":")[0], s)
        s = s.replace("{", "").replace("}", "").replace("'", "")
        segs = s.split("<->")
        for si in range(len(segs) - 1):
            left_toks = [re.sub(r"[^a-zA-Z?]", "", p).lower() for p in re.split(r"[.,\s]+", re.sub(r"<[^>]*>", " ", segs[si]).strip())]
            right_toks = [re.sub(r"[^a-zA-Z?]", "", p).lower() for p in re.split(r"[.,\s]+", re.sub(r"<[^>]*>", " ", segs[si + 1]).strip())]
            left_toks = [w for w in left_toks if w and "?" not in w]
            right_toks = [w for w in right_toks if w and "?" not in w]
            if left_toks and right_toks:
                fol_plant_gap[fol].append((left_toks[-1], right_toks[0]))

    mi_plant_gap = within_folio_pair_mi(fol_plant_gap, n_perm=2000, seed=19)
    rl_plant_gap = eval_rl_pairs(fol_plant_gap)

    out = {
        "13A_line_break_reset_test": {
            "voynich_within_line_mi": mi_within_full,
            "voynich_within_line_sample_matched_excess_mi_bits": round(matched_within_mean, 5),
            "voynich_mid_line_illustration_gap_mi": mi_plant_gap,
            "voynich_mid_paragraph_line_wrap_mi": mi_wrap,
            "voynich_wrap_retention_pct": round(100.0 * mi_wrap["excess_mi_bits"] / max(matched_within_mean, 1e-6), 2),
            "exhaustive_342_r_vs_l_within_line": rl_within,
            "exhaustive_342_r_vs_l_across_mid_line_plant_gap": rl_plant_gap,
            "exhaustive_342_r_vs_l_across_line_wrap": rl_wrap,
            "natural_language_wrap_controls": wrap_controls,
        },
        "13B_physical_line_width_cutout_test": res_13b,
        "13C_paragraph_gallows_line_decay_curve": decay_curve,
    }
    (ROOT / "results/exp13_line_break_and_layout.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp13()
