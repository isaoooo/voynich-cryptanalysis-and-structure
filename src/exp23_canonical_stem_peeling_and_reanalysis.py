#!/usr/bin/env python3
"""
Experiment 23 (Phase 2 — Idea 1): Unsupervised Surface Allomorph Peeling ("Canonicalized MS 408")
and Re-Evaluation of Type-Token Scaling, Zipf Exponent, Hapax Fraction, and Quire-20 Paragraph Coherence.

Implements a strictly progressive, non-destructive 2-level normalization pipeline:
  - Stage L1+L2 (Boundary Allomorph Normalization Only):
      1. At Paragraph-Initial `(Line 1, pos == 0)`: strip leading `p/f` gallows allomorph (`po-/fo-/pc-/fc-/p-/f-`)
         ONLY when the stripped/normalized stem is independently attested (`>= 2x`) in non-initial body positions.
      2. At Line-Final `(pos == L - 1)` and Pre-Drawing `<->`: strip terminal `-m` ONLY when the `-m`-less
         form (or `-am -> -aiin` / `-a`) is independently attested (`>= 2x`) in interior positions.
  - Stage L1+L2+L3 (Agnostic Commutation Prefix-Peeled Core Stems):
      Without any hardcoded Voynich prefix list, automatically identifies productive word-initial
      commutation prefixes `q` (`len 1..2`) that attach to `>= 40` distinct attested stems (`len >= 3`,
      `freq >= 2`), peeling `q` on words of `len >= 5` when the remaining stem is independently attested
      (`>= 3x`) across `>= 3` distinct prefixes (Greenberg/Harris commutation criterion).

Evaluates on Raw MS 408, Boundary-Normalized MS 408 (`L1+L2`), Commutation-Peeled MS 408 (`L1+L2+L3`),
and identically processed Celsus Latin, Dante Old Italian, and `Gen_LineReset_Domino_FST`:
  23A. Vocabulary Compression, Hapax Share (`% of types` & `% of tokens`), Heaps/Type-Token Ratio, & Zipf Slope.
  23B. Re-Audit of `exp18A` Intra-Folio Paragraph Coherence (especially Quire 20 Starred Recipes rare/medium
       stems `2 <= F <= 40`, where raw surface words were non-significant `p = 0.342`!).
  23C. Preservation of Supra-Line Burstiness (`Fano`) & Cross-Line Priming on Canonical Core Stems.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import classify_locus, clean_ivtff_text, parse_ivtff
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams
from exp18_paragraph_coherence_and_burstiness import (
    evaluate_fixed_block_burstiness,
    evaluate_within_folio_paragraph_coherence,
)


def learn_unsupervised_commutation_peeler(lines_with_meta):
    """
    Learns two purely data-driven, unsupervised allomorph strippers from `lines_with_meta`
    (list of `(folio, is_para_start_line, pre_gap_indices_set, words_list)`):
      1. `normalize_boundary_only(w, is_p0, is_end_or_pregap)`:
         Strips empirically enriched `(Line 1, w0)` prefixes (`>= 3.5x` enrichment at `p0`) and
         line-end/pre-gap 1-char suffixes (`>= 2.0x` enrichment at `end`) when the resulting stem
         is attested `>= 2x` in interior positions.
      2. `peel_commutation_stem(w, is_p0, is_end_or_pregap)`:
         Applies boundary normalization first, then peels the longest 2-char (or 1-char) high-productivity
         commutation prefix (`attaching to >= 35 distinct stems of len >= 3`) when `len(w) >= 5` and the
         remaining stem appears `>= 3x` in the corpus and combines with `>= 3` distinct prefixes!
    """
    p0_c = Counter()
    end_c = Counter()
    int_words = Counter()
    all_words = Counter()
    n_p0 = n_end = n_int = 0

    for _, is_pstart, pre_gaps, ws in lines_with_meta:
        L = len(ws)
        for idx, w in enumerate(ws):
            all_words[w] += 1
            if is_pstart and idx == 0:
                n_p0 += 1
                if len(w) >= 4:
                    p0_c[w[:1]] += 1
                    p0_c[w[:2]] += 1
            elif idx == L - 1 or idx in pre_gaps:
                n_end += 1
                if len(w) >= 3:
                    end_c[w[-1:]] += 1
            else:
                n_int += 1
                int_words[w] += 1

    int_p_c = Counter()
    int_s_c = Counter()
    for w, c in int_words.items():
        if len(w) >= 4:
            int_p_c[w[:1]] += c
            int_p_c[w[:2]] += c
        if len(w) >= 3:
            int_s_c[w[-1:]] += c

    # Discover enriched paragraph-initial prefixes (`len 1..2`, enrichment >= 3.5x, count >= 15)
    p0_leads = sorted(
        [
            p for p, c in p0_c.items()
            if c >= 15 and (c / max(n_p0, 1)) / max(int_p_c[p] / max(n_int, 1), 1e-6) >= 3.5
        ],
        key=lambda x: (-len(x), x),
    )
    # Discover enriched line-end 1-char terminals (`enrichment >= 2.0x`, count >= 40)
    end_tails = sorted(
        [
            s for s, c in end_c.items()
            if c >= 40 and (c / max(n_end, 1)) / max(int_s_c[s] / max(n_int, 1), 1e-6) >= 2.0
        ]
    )

    attested_int = {w for w, c in int_words.items() if c >= 2}
    # Common onset initials in interior words (top 6 1-char and top 6 2-char, deterministic alphabetical tie-break)
    c1_int = Counter(w[0] for w in int_words.elements() if len(w) >= 3)
    c2_int = Counter(w[:2] for w in int_words.elements() if len(w) >= 4)
    top_int_1 = [k for k, _ in sorted(c1_int.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
    top_int_2 = [k for k, _ in sorted(c2_int.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]

    def normalize_boundary_only(w: str, is_p0: bool, is_end: bool) -> str:
        cur = w
        if is_p0 and len(cur) >= 4:
            for lp in p0_leads:
                if cur.startswith(lp):
                    rem = cur[len(lp):]
                    if len(rem) >= 3 and rem in attested_int:
                        cur = rem
                        break
                    # Check standard interior initial substitution (e.g. `pchedy -> chedy` or `fokeedy -> qokeedy`)
                    repls = top_int_2 if len(lp) == 2 else top_int_1
                    best_r = None
                    best_rc = 0
                    for r in repls:
                        cand = r + rem
                        if len(cand) >= 3 and int_words[cand] >= 2 and int_words[cand] > best_rc:
                            best_rc = int_words[cand]
                            best_r = cand
                    if best_r is not None:
                        cur = best_r
                        break
        if is_end and len(cur) >= 4:
            for ts in end_tails:
                if cur.endswith(ts):
                    rem = cur[:-len(ts)]
                    if len(rem) >= 3 and rem in attested_int:
                        cur = rem
                        break
        return cur

    # Pass 1: apply boundary normalization to build clean word inventory for commutation discovery
    b_counts = Counter()
    for _, is_pstart, pre_gaps, ws in lines_with_meta:
        L = len(ws)
        for idx, w in enumerate(ws):
            bw = normalize_boundary_only(w, is_pstart and idx == 0, (idx == L - 1) or (idx in pre_gaps))
            b_counts[bw] += 1

    vocab_ge2 = {w for w, c in b_counts.items() if c >= 2}
    pref_to_stems = defaultdict(set)
    stem_to_prefs = defaultdict(set)
    for w in b_counts:
        if len(w) >= 5:
            for plen in (2, 1):
                pr, st = w[:plen], w[plen:]
                if len(st) >= 3 and st in vocab_ge2:
                    pref_to_stems[pr].add(st)
                    stem_to_prefs[st].add(pr)

    productive_prefs = sorted(
        [pr for pr, sts in pref_to_stems.items() if len(sts) >= 35],
        key=lambda x: (-len(x), -len(pref_to_stems[x]), x),
    )

    def peel_commutation_stem(w: str, is_p0: bool, is_end: bool) -> str:
        bw = normalize_boundary_only(w, is_p0, is_end)
        if len(bw) >= 5:
            for pr in productive_prefs:
                if bw.startswith(pr):
                    st = bw[len(pr):]
                    if len(st) >= 3 and b_counts[st] >= 3 and len(stem_to_prefs[st]) >= 3:
                        return st
        return bw

    meta_info = {
        "discovered_para_start_prefixes": p0_leads,
        "discovered_line_end_terminals": end_tails,
        "discovered_commutation_prefixes": productive_prefs[:15],
    }
    return normalize_boundary_only, peel_commutation_stem, meta_info


def lexical_zipf_and_hapax_summary(words: list[str]) -> dict:
    fc = Counter(words)
    n_tok = len(words)
    n_typ = len(fc)
    n_hap = sum(1 for c in fc.values() if c == 1)
    freqs = np.array(sorted(fc.values(), reverse=True), dtype=np.float64)
    # Fit log-log Zipf slope across ranks 1..min(500, V)
    rmax = min(500, len(freqs))
    lx = np.log(np.arange(1, rmax + 1, dtype=np.float64))
    ly = np.log(freqs[:rmax])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return {
        "n_tokens": n_tok,
        "n_unique_types": n_typ,
        "type_token_ratio_pct": round(100.0 * n_typ / max(n_tok, 1), 2),
        "n_hapax_types": n_hap,
        "hapax_pct_of_types": round(100.0 * n_hap / max(n_typ, 1), 2),
        "hapax_pct_of_tokens": round(100.0 * n_hap / max(n_tok, 1), 2),
        "zipf_exponent_alpha": round(float(-slope), 3),
        "zipf_r2_top500": round(r2, 4),
        "mean_char_len": round(float(np.mean([len(w) for w in words])), 3),
    }


def extract_ms408_lines_with_gaps():
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    out = []
    for raw in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        m = line_re.match(raw)
        if not m:
            continue
        fol, lid, ltag, body = m.groups()
        lclass, lstart = classify_locus(ltag)
        if lclass != "P":
            continue
        is_pstart = ("<%>" in body) or lstart
        is_pend = "<$>" in body
        chunks = body.split("<->")
        segs = []
        for ch in chunks:
            ws, _, _ = clean_ivtff_text(ch)
            cw = [w for w, u in ws if not u]
            if cw:
                segs.append(cw)
        if not segs:
            continue
        flat = [w for s in segs for w in s]
        pre_gaps = set()
        if len(segs) >= 2:
            acc = 0
            for si, s in enumerate(segs):
                acc += len(s)
                if si < len(segs) - 1:
                    pre_gaps.add(acc - 1)
        out.append((fol, is_pstart, is_pend, pre_gaps, flat))
    return out


def run_exp23():
    print("\n=== EXP 23: UNSUPERVISED ALLOMORPH PEELING ('CANONICALIZED MS 408') & QUIRE-20 RE-AUDIT ===")
    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = extract_ms408_lines_with_gaps()

    train_tuples = [(fol, isp, pg, ws) for fol, isp, _, pg, ws in ms_lines]
    norm_bound, peel_stem, discovered = learn_unsupervised_commutation_peeler(train_tuples)

    raw_words, bound_words, peeled_words = [], [], []
    for fol, isp, _, pg, ws in ms_lines:
        L = len(ws)
        for idx, w in enumerate(ws):
            p0 = isp and idx == 0
            end = (idx == L - 1) or (idx in pg)
            raw_words.append(w)
            bound_words.append(norm_bound(w, p0, end))
            peeled_words.append(peel_stem(w, p0, end))

    # Apply the exact same unsupervised learner to length-matched Celsus Latin, Dante Italian, & FST!
    streams = synthesize_benchmark_streams()

    def eval_stream_peeling(lines_ws):
        packed = []
        for li, ws in enumerate(lines_ws):
            packed.append((f"f{li // 18:03d}", (li % 6 == 0), set(), ws))
        _, peel_fn, _ = learn_unsupervised_commutation_peeler(packed)
        rw, pw = [], []
        for _, isp, pg, ws in packed:
            L = len(ws)
            for idx, w in enumerate(ws):
                rw.append(w)
                pw.append(peel_fn(w, isp and idx == 0, idx == L - 1))
        return {"raw": lexical_zipf_and_hapax_summary(rw), "commutation_peeled": lexical_zipf_and_hapax_summary(pw)}

    ctrl_lat = eval_stream_peeling(streams["Natural_Latin_Celsus"])
    ctrl_ita = eval_stream_peeling(streams["Natural_OldItalian_Dante"])
    ctrl_fst = eval_stream_peeling(streams["Gen_LineReset_Domino_FST"])

    # ---------- 23B: Re-Audit Intra-Folio Paragraph Coherence (All & Quire 20 Starred Recipes) ----------
    def build_para_dict(transform_fn):
        fol_paras = defaultdict(list)
        cur_p = []
        prev_f = None
        line_in_p = 0
        all_t = []
        for fol, isp, ispend, pg, ws in ms_lines:
            if fol != prev_f or isp:
                if cur_p:
                    fol_paras[prev_f].append(cur_p)
                cur_p = []
                prev_f = fol
                line_in_p = 0
            else:
                line_in_p += 1
            L = len(ws)
            for idx, w in enumerate(ws):
                tw = transform_fn(w, (line_in_p == 0 and idx == 0), (idx == L - 1) or (idx in pg))
                z = "START" if idx == 0 else ("END" if idx == L - 1 else "MID")
                cur_p.append((tw, (line_in_p == 0, z)))
                all_t.append(tw)
            if ispend:
                if cur_p:
                    fol_paras[fol].append(cur_p)
                cur_p = []
                line_in_p = 0
        if cur_p:
            fol_paras[prev_f].append(cur_p)
        return fol_paras, Counter(all_t)

    fp_raw, fc_raw = build_para_dict(lambda w, p0, e: w)
    fp_peel, fc_peel = build_para_dict(peel_stem)

    q20_raw = evaluate_within_folio_paragraph_coherence(
        {f: ps for f, ps in fp_raw.items() if fmeta.get(f, {}).get("Q") == "T"}, fc_raw, n_perm=2000, seed=231
    )
    q20_peel = evaluate_within_folio_paragraph_coherence(
        {f: ps for f, ps in fp_peel.items() if fmeta.get(f, {}).get("Q") == "T"}, fc_peel, n_perm=2000, seed=232
    )
    all_peel_coh = evaluate_within_folio_paragraph_coherence(fp_peel, fc_peel, n_perm=2000, seed=233)

    # ---------- 23C: Burstiness on Peeled Core Stems (Single-Scribe Quire 20 & Full @P) ----------
    q20_peeled_words = [
        peel_stem(w, isp and idx == 0, (idx == len(ws) - 1) or (idx in pg))
        for fol, isp, _, pg, ws in ms_lines
        if fmeta.get(fol, {}).get("Q") == "T"
        for idx, w in enumerate(ws)
    ]
    burst_peeled_all = evaluate_fixed_block_burstiness(peeled_words, seed=234)
    burst_peeled_q20 = evaluate_fixed_block_burstiness(q20_peeled_words, seed=235)

    s_raw = lexical_zipf_and_hapax_summary(raw_words)
    s_bnd = lexical_zipf_and_hapax_summary(bound_words)
    s_pel = lexical_zipf_and_hapax_summary(peeled_words)

    print(
        f"  [23A] MS 408 Vocabulary Peeling:\n"
        f"        Raw Surface       : Types={s_raw['n_unique_types']:5d}, HapaxTypes={s_raw['hapax_pct_of_types']:5.1f}%, HapaxToks={s_raw['hapax_pct_of_tokens']:5.2f}%, Zipf alpha={s_raw['zipf_exponent_alpha']:.3f} (R2={s_raw['zipf_r2_top500']:.4f})\n"
        f"        Boundary Norm(L12): Types={s_bnd['n_unique_types']:5d}, HapaxTypes={s_bnd['hapax_pct_of_types']:5.1f}%, HapaxToks={s_bnd['hapax_pct_of_tokens']:5.2f}%, Zipf alpha={s_bnd['zipf_exponent_alpha']:.3f}\n"
        f"        Core Peeled (L123): Types={s_pel['n_unique_types']:5d}, HapaxTypes={s_pel['hapax_pct_of_types']:5.1f}%, HapaxToks={s_pel['hapax_pct_of_tokens']:5.2f}%, Zipf alpha={s_pel['zipf_exponent_alpha']:.3f} (R2={s_pel['zipf_r2_top500']:.4f})\n"
        f"        (vs Latin Raw->Peeled Types={ctrl_lat['raw']['n_unique_types']}->{ctrl_lat['commutation_peeled']['n_unique_types']}, HapaxToks={ctrl_lat['raw']['hapax_pct_of_tokens']:.2f}%->{ctrl_lat['commutation_peeled']['hapax_pct_of_tokens']:.2f}%)"
    )
    print(
        f"  [23B] Quire 20 Starred Recipes Paragraph Coherence (Rare/Medium 2..40):\n"
        f"        Raw Surface: Ratio={q20_raw['rare_medium_words_2_to_40_cooccurrence']['ratio_same_over_diff_para']:.2f}x (z={q20_raw['rare_medium_words_2_to_40_cooccurrence']['z_score']:+.2f}, p={q20_raw['rare_medium_words_2_to_40_cooccurrence']['perm_p']:.4f}) -> "
        f"Peeled Core: Ratio={q20_peel['rare_medium_words_2_to_40_cooccurrence']['ratio_same_over_diff_para']:.2f}x (z={q20_peel['rare_medium_words_2_to_40_cooccurrence']['z_score']:+.2f}, p={q20_peel['rare_medium_words_2_to_40_cooccurrence']['perm_p']:.4f}; "
        f"All-Stems z={q20_peel['all_words_cooccurrence']['z_score']:+.2f}, p={q20_peel['all_words_cooccurrence']['perm_p']:.4f})"
    )
    print(
        f"  [23C] Peeled Core Burstiness: All @P Fano={burst_peeled_all['obs_mean_fano_dispersion']:.3f} (z={burst_peeled_all['fano_z_score']:+.2f}) | "
        f"Quire 20 Single-Scribe Fano={burst_peeled_q20['obs_mean_fano_dispersion']:.3f} (z={burst_peeled_q20['fano_z_score']:+.2f})"
    )

    out = {
        "discovered_unsupervised_allomorphs": discovered,
        "23A_vocabulary_and_zipf_under_peeling": {
            "Voynich_MS408_Raw_Surface": s_raw,
            "Voynich_MS408_Boundary_Normalized_L1_L2": s_bnd,
            "Voynich_MS408_Commutation_Peeled_Core_L1_L2_L3": s_pel,
            "Control_Celsus_Latin": ctrl_lat,
            "Control_Dante_Italian": ctrl_ita,
            "Control_Gen_LineReset_Domino_FST": ctrl_fst,
        },
        "23B_paragraph_coherence_raw_vs_peeled": {
            "Quire20_Recipes_Raw_Surface": q20_raw,
            "Quire20_Recipes_Peeled_Core": q20_peel,
            "All_MultiPara_Folios_Peeled_Core": all_peel_coh,
        },
        "23C_peeled_core_burstiness": {
            "All_P_Peeled_Core": burst_peeled_all,
            "Quire20_SingleScribe_Peeled_Core": burst_peeled_q20,
        },
    }
    (ROOT / "results/exp23_canonical_peeling.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp23()
