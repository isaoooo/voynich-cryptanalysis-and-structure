#!/usr/bin/env python3
"""
Experiment 19: Anatomy & Generative Origin of Hapax Legomena (`freq == 1` Words — Theme 4).

In MS 408 `@P` prose (`34,826` tokens, `7,015` unique types), `4,773` word types (`68.0%` of types,
`13.7%` of all tokens) occur only ONCE in the manuscript. This script tests three competing hypotheses
for what produces MS 408's hapax legomena:

  19A. Physical & Structural Boundary Enrichment (Within-Folio Paired Wilcoxon):
       Are hapaxes concentrated at Paragraph-Start (`Line 1, pos 0`), Line-Start (`Line 2+, pos 0`),
       Line-End (`pos = L-1`), or Pre/Post-Illustration Gaps (`<->`), relative to unsplit interior
       words on the SAME folio? (Also reports mean character length per slot.)

  19B. Cross-Word Domino Grammar Compliance of Hapax Words:
       Do hapax words (`freq == 1`) obey the exact same cross-word domino coupling (`Ending -> Onset`
       excess MI and `(-r vs -l) -> a-` minimal-pair rule) as core frequent words (`freq >= 10`),
       both when acting as the LEFT trigger (`hapax_i -> w_{i+1}`) and RIGHT target (`w_{i-1} -> hapax_i`),
       matched for sample size?

  19C. Single-Edit Neighborhood (`d = 1` to Core Vocabulary `freq >= 5`) & Comparative Type-Token Baseline:
       Compares MS 408's hapax share and `d = 1` neighbor fraction against length-matched `34,826`-token
       slices of inflected Celsus Latin, Dante Old Italian, and an open-vocabulary character 3-gram +
       positional domino generative baseline trained on MS 408.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import clean_ivtff_text, classify_locus, parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import END_CLASSES, ONS_CLASSES, mi_from_2d_counts


def parse_raw_p_lines_with_gaps(path: Path):
    """Extracts `@P` lines while tracking exact `<->` mid-line illustration gap positions."""
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    out = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = line_re.match(raw_line)
        if not m:
            continue
        fol, lid, ltag, body = m.groups()
        lclass, lstart = classify_locus(ltag)
        if lclass != "P":
            continue
        is_pstart = ("<%>" in body) or lstart
        chunks = body.split("<->")
        seg_words = []
        for ch in chunks:
            ws, _, _ = clean_ivtff_text(ch)
            clean_w = [w for w, u in ws if not u]
            if clean_w:
                seg_words.append(clean_w)
        if seg_words:
            out.append((fol, is_pstart, seg_words))
    return out


def compute_hapax_neighborhood_stats(words_slice: list[str]):
    """
    For any token stream of length N:
      - `hapax_type_pct`: % of unique types with `freq == 1`
      - `hapax_token_pct`: % of all tokens with `freq == 1`
      - `pct_hapax_within_lev1_of_core_ge5`: % of `len >= 4` hapaxes at exact Levenshtein distance `1`
        from at least one core word (`freq >= 5`).
    """
    fc = Counter(words_slice)
    hapaxes = [w for w, c in fc.items() if c == 1]
    core = {w for w, c in fc.items() if c >= 5}

    # Build O(V * L) lookup for `d == 1` from `core`
    core_sub_masks = set()
    core_deletions = set()
    for w in core:
        L = len(w)
        for i in range(L):
            core_sub_masks.add((L, i, w[:i], w[i + 1:]))
            core_deletions.add(w[:i] + w[i + 1:])

    hap_len4 = [w for w in hapaxes if len(w) >= 4]
    d1_hits = 0
    for h in hap_len4:
        L = len(h)
        found = False
        # 1. Substitution (`|h| == |c|`, differs at 1 pos; since `h` has freq 1 and `c` has freq >= 5, `h != c` always!)
        for i in range(L):
            if (L, i, h[:i], h[i + 1:]) in core_sub_masks:
                found = True
                break
        if not found:
            # 2. Deleting 1 char from `h` gives a core word (`|h| == |c| + 1`)
            for i in range(L):
                if (h[:i] + h[i + 1:]) in core:
                    found = True
                    break
        if not found:
            # 3. `h` equals deleting 1 char from a core word (`|h| + 1 == |c|`)
            if h in core_deletions:
                found = True
        if found:
            d1_hits += 1

    return {
        "n_tokens": len(words_slice),
        "n_types": len(fc),
        "n_hapax_types": len(hapaxes),
        "hapax_pct_of_types": round(100.0 * len(hapaxes) / max(len(fc), 1), 2),
        "hapax_pct_of_tokens": round(100.0 * len(hapaxes) / max(len(words_slice), 1), 2),
        "pct_len4_hapax_within_lev1_of_core_ge5": round(100.0 * d1_hits / max(len(hap_len4), 1), 2),
        "mean_hapax_char_len": round(float(np.mean([len(w) for w in hapaxes])), 3),
        "mean_core_ge5_char_len": round(float(np.mean([len(w) for w in core])), 3),
    }


def run_exp19():
    print("\n=== EXP 19: ANATOMY & GENERATIVE ORIGIN OF HAPAX LEGOMENA (FREQ == 1 WORDS) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]
    p_words = [t.word for ln in p_lines for t in ln.tokens]
    fc = Counter(p_words)
    hapax_set = {w for w, c in fc.items() if c == 1}
    core10_set = {w for w, c in fc.items() if c >= 10}

    # ---------- 19A: Positional & `<->` Boundary Enrichment (Within-Folio Paired Wilcoxon) ----------
    raw_gap_lines = parse_raw_p_lines_with_gaps(ROOT / "data/ZL3b-n.txt")
    fol_slot_hap = defaultdict(lambda: defaultdict(list))
    global_slot_counts = defaultdict(lambda: [0, 0, []])  # [hap_hits, total, lengths]
    slot_len_hap = defaultdict(lambda: [0, 0])  # (slot, exact_len) -> [hap_hits, total]

    for fol, is_pstart, segs in raw_gap_lines:
        flat = [w for s in segs for w in s]
        if len(flat) < 4:
            continue
        # Track pre-gap and post-gap indices if line has `<->`
        pre_gap_pos, post_gap_pos = set(), set()
        if len(segs) >= 2:
            acc = 0
            for si, s in enumerate(segs):
                if si > 0:
                    post_gap_pos.add(acc)
                acc += len(s)
                if si < len(segs) - 1:
                    pre_gap_pos.add(acc - 1)

        L = len(flat)
        for i, w in enumerate(flat):
            is_h = 1 if w in hapax_set else 0
            if is_pstart and i == 0:
                slot = "para_initial_line1_w0"
            elif i == 0:
                slot = "line_initial_cont_w0"
            elif i == L - 1:
                slot = "line_final_w_last"
            elif i in pre_gap_pos:
                slot = "pre_drawing_gap"
            elif i in post_gap_pos:
                slot = "post_drawing_gap"
            else:
                slot = "line_interior_unsplit"

            fol_slot_hap[fol][slot].append(is_h)
            global_slot_counts[slot][0] += is_h
            global_slot_counts[slot][1] += 1
            global_slot_counts[slot][2].append(len(w))
            slot_len_hap[(slot, len(w))][0] += is_h
            slot_len_hap[(slot, len(w))][1] += 1

    def paired_vs_interior(target_slot):
        diffs = []
        for fol, sdict in fol_slot_hap.items():
            if len(sdict[target_slot]) >= 2 and len(sdict["line_interior_unsplit"]) >= 5:
                diffs.append(100.0 * (float(np.mean(sdict[target_slot])) - float(np.mean(sdict["line_interior_unsplit"]))))
        arr = np.array(diffs, dtype=np.float64)
        _, p_w = wilcoxon(arr) if len(arr) >= 10 else (0.0, 1.0)
        h_cnt, tot_cnt, lens = global_slot_counts[target_slot]
        return {
            "n_tokens": int(tot_cnt),
            "global_hapax_pct": round(100.0 * h_cnt / max(tot_cnt, 1), 2),
            "mean_char_len": round(float(np.mean(lens)), 3),
            "exact_len5_hapax_pct": round(100.0 * slot_len_hap[(target_slot, 5)][0] / max(slot_len_hap[(target_slot, 5)][1], 1), 2),
            "exact_len6_hapax_pct": round(100.0 * slot_len_hap[(target_slot, 6)][0] / max(slot_len_hap[(target_slot, 6)][1], 1), 2),
            "n_paired_folios": len(arr),
            "within_folio_diff_vs_interior_pct": round(float(arr.mean()), 2) if len(arr) else 0.0,
            "wilcoxon_p_vs_interior": float(p_w),
        }

    h_int, t_int, l_int = global_slot_counts["line_interior_unsplit"]
    slot_summary = {
        "line_interior_unsplit_baseline": {
            "n_tokens": int(t_int),
            "global_hapax_pct": round(100.0 * h_int / max(t_int, 1), 2),
            "mean_char_len": round(float(np.mean(l_int)), 3),
            "exact_len5_hapax_pct": round(100.0 * slot_len_hap[("line_interior_unsplit", 5)][0] / max(slot_len_hap[("line_interior_unsplit", 5)][1], 1), 2),
            "exact_len6_hapax_pct": round(100.0 * slot_len_hap[("line_interior_unsplit", 6)][0] / max(slot_len_hap[("line_interior_unsplit", 6)][1], 1), 2),
        },
        "para_initial_line1_w0": paired_vs_interior("para_initial_line1_w0"),
        "line_initial_cont_w0": paired_vs_interior("line_initial_cont_w0"),
        "line_final_w_last": paired_vs_interior("line_final_w_last"),
        "pre_drawing_gap": paired_vs_interior("pre_drawing_gap"),
        "post_drawing_gap": paired_vs_interior("post_drawing_gap"),
    }

    # ---------- 19B: Cross-Word Domino Grammar Compliance of Hapax Words ----------
    e_all = END_CLASSES + ["other"]
    o_all = ONS_CLASSES + ["other"]
    e2i = {c: i for i, c in enumerate(e_all)}
    o2i = {c: i for i, c in enumerate(o_all)}
    Ke, Ko = len(e_all), len(o_all)

    hap_left_pairs, hap_right_pairs, core_pairs = [], [], []
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        for i in range(len(ws) - 1):
            u, v = ws[i], ws[i + 1]
            if u in hapax_set:
                hap_left_pairs.append((u, v))
            if v in hapax_set:
                hap_right_pairs.append((u, v))
            if u in core10_set and v in core10_set:
                core_pairs.append((u, v))

    def domino_compliance_stats(pairs, n_match=None, seed=19):
        rng = np.random.default_rng(seed)
        if n_match is not None and len(pairs) > n_match:
            idx = rng.choice(len(pairs), size=n_match, replace=False)
            prs = [pairs[i] for i in idx]
        else:
            prs = pairs
        ea = np.array([e2i.get(word_ending_class(u), Ke - 1) for u, _ in prs], dtype=np.int32)
        oa = np.array([o2i.get(word_onset_class(v), Ko - 1) for _, v in prs], dtype=np.int32)
        obs = mi_from_2d_counts(np.bincount(ea * Ko + oa, minlength=Ke * Ko).reshape(Ke, Ko))
        nulls = np.empty(1000, dtype=np.float64)
        op = oa.copy()
        for r in range(1000):
            rng.shuffle(op)
            nulls[r] = mi_from_2d_counts(np.bincount(ea * Ko + op, minlength=Ke * Ko).reshape(Ke, Ko))
        ex = obs - float(nulls.mean())
        sd = float(nulls.std()) + 1e-12
        p_mi = float((1 + int(np.sum(nulls >= obs - 1e-12))) / 1001.0)

        # Coda `-r` vs `-l` -> `a-` onset test
        r_a = r_tot = l_a = l_tot = 0
        for u, v in prs:
            if u.endswith("r"):
                r_tot += 1
                if v.startswith("a"):
                    r_a += 1
            elif u.endswith("l"):
                l_tot += 1
                if v.startswith("a"):
                    l_a += 1
        _, p_rl = fisher_exact([[r_a, r_tot - r_a], [l_a, l_tot - l_a]]) if (r_tot > 0 and l_tot > 0) else (1.0, 1.0)
        r_pct = 100.0 * r_a / max(r_tot, 1)
        l_pct = 100.0 * l_a / max(l_tot, 1)
        return {
            "n_pairs": len(prs),
            "excess_mi_bits": round(ex, 5),
            "z_score": round(ex / sd, 2),
            "perm_p": round(p_mi, 5),
            "r_to_a_pct": round(r_pct, 2),
            "l_to_a_pct": round(l_pct, 2),
            "r_minus_l_to_a_diff_pct": round(r_pct - l_pct, 2),
            "fisher_p_r_vs_l_to_a": float(p_rl),
        }

    n_target = min(len(hap_left_pairs), len(hap_right_pairs))
    dom_hap_left = domino_compliance_stats(hap_left_pairs, n_match=n_target, seed=191)
    dom_hap_right = domino_compliance_stats(hap_right_pairs, n_match=n_target, seed=192)
    dom_core_matched = domino_compliance_stats(core_pairs, n_match=n_target, seed=193)

    # ---------- 19C: Single-Edit Neighborhood (`d = 1`) & Matched-Length Corpus Baselines ----------
    N_tok = len(p_words)
    lat_raw = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if len(w) >= 1][:N_tok]
    ita_raw = [w for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if len(w) >= 1][:N_tok]

    # Also synthesize an exact `N_tok` open-vocabulary Character 3-Gram corpus trained on MS 408 `@P`!
    rng = np.random.default_rng(1904)
    tr_c3 = defaultdict(Counter)
    for w in p_words:
        seq = "^^" + w + "$"
        for k in range(2, len(seq)):
            tr_c3[seq[k - 2:k]][seq[k]] += 1
    c3_tables = {}
    for ctx, cnts in tr_c3.items():
        chars = sorted(cnts.keys())
        probs = np.array([cnts[c] for c in chars], dtype=np.float64)
        probs /= probs.sum()
        c3_tables[ctx] = (chars, probs)

    syn_c3_words = []
    while len(syn_c3_words) < N_tok:
        ctx = "^^"
        out_ch = []
        for _ in range(18):
            chars, probs = c3_tables[ctx]
            nxt = chars[int(rng.choice(len(chars), p=probs))]
            if nxt == "$":
                break
            out_ch.append(nxt)
            ctx = ctx[1] + nxt
        if out_ch:
            syn_c3_words.append("".join(out_ch))

    comp_baselines = {
        "Voynich_MS408_Real_P": compute_hapax_neighborhood_stats(p_words),
        "Synthetic_MS408_Char3Gram_Null": compute_hapax_neighborhood_stats(syn_c3_words),
        "Natural_Latin_Celsus_MatchedN": compute_hapax_neighborhood_stats(lat_raw),
        "Natural_OldItalian_Dante_MatchedN": compute_hapax_neighborhood_stats(ita_raw),
    }

    print(
        f"  [19A] Hapax Slot Enrichment vs Interior ({slot_summary['line_interior_unsplit_baseline']['global_hapax_pct']:.2f}%):\n"
        f"        Para-Start w0={slot_summary['para_initial_line1_w0']['global_hapax_pct']:.2f}% (diff={slot_summary['para_initial_line1_w0']['within_folio_diff_vs_interior_pct']:+.2f}%, p={slot_summary['para_initial_line1_w0']['wilcoxon_p_vs_interior']:.2e}) | "
        f"Line-Final={slot_summary['line_final_w_last']['global_hapax_pct']:.2f}% (diff={slot_summary['line_final_w_last']['within_folio_diff_vs_interior_pct']:+.2f}%, p={slot_summary['line_final_w_last']['wilcoxon_p_vs_interior']:.2e}) | "
        f"Pre-<->={slot_summary['pre_drawing_gap']['global_hapax_pct']:.2f}% (p={slot_summary['pre_drawing_gap']['wilcoxon_p_vs_interior']:.3f})"
    )
    print(
        f"  [19B] Hapax Domino Compliance (matched n={n_target:,} pairs): "
        f"Hapax->Next MI=+{dom_hap_left['excess_mi_bits']:.4f}b (-r/-l->a: {dom_hap_left['r_minus_l_to_a_diff_pct']:+.2f}%, p={dom_hap_left['fisher_p_r_vs_l_to_a']:.2e}) | "
        f"Prev->Hapax MI=+{dom_hap_right['excess_mi_bits']:.4f}b | Core->Core MI=+{dom_core_matched['excess_mi_bits']:.4f}b"
    )
    for k, v in comp_baselines.items():
        print(
            f"  [19C] {k:34s} | Types={v['n_types']:5d}, HapaxTypes={v['hapax_pct_of_types']:5.1f}%, "
            f"HapaxToks={v['hapax_pct_of_tokens']:5.2f}%, Lev1_to_Core(>=5)={v['pct_len4_hapax_within_lev1_of_core_ge5']:5.1f}%"
        )

    out = {
        "19A_positional_and_gap_hapax_enrichment": slot_summary,
        "19B_hapax_domino_grammar_compliance": {
            "Hapax_as_Left_Trigger_u_to_v": dom_hap_left,
            "Hapax_as_Right_Target_u_to_v": dom_hap_right,
            "Core_FreqGe10_Matched_N_Control": dom_core_matched,
        },
        "19C_comparative_hapax_and_lev1_neighborhood": comp_baselines,
    }
    (ROOT / "results/exp19_hapax_anatomy.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp19()
