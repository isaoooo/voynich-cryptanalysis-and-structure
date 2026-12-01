#!/usr/bin/env python3
"""
Experiment 97: Unsupervised Intra-Line Sub-Clause Viterbi Parsing (`M3`) and Semantic
Word-Order / Omission / Repetition Comparison Against *Macer Floridus*, *Celsus*, and *Apicius*.

Moves beyond scalar perplexity (`Exp90`) to **parse the internal clause architecture of MS 408 lines**:
  [97A] Blind Odd -> Even Viterbi Role Decoding & Intra-Line Sub-Clause Cycles:
    - Trains the exact-normalized `M3` procedural 5-role model (`Exp90`) strictly on MS 408 Odd Quires
      and decodes all Held-Out Even-Quire `@P` lines (`L >= 4`) via exact Viterbi inference.
    - Quantifies:
        1. **Sub-Clause Cycles per Line**: defines a mid-line procedural reset whenever a late/closer
           role (`R3/R4`) steps back to an opener/early role (`R0/R1`), measuring cycle count across
           short (`4..6w`), standard (`7..10w`), and long (`>=11w`) lines.
        2. **Lexical/Orthographic Reset Triggers**: tests whether narrow `,` spaces or connector
           stems (`aiin`, `ol`, `or`, `ar`, `al`) are enriched at mid-line `R3/R4 -> R0/R1` sub-clause
           boundaries (`Fisher exact p`).
        3. **Role Omission & Self-Loop Repetition Rules**: identifies which of `R0..R4` are optional
           on short lines vs. obligatory core slots, and which roles permit consecutive repetition.

  [97B] Direct Procedural Motif & Word-Order Comparison Against Medieval Herbal & Recipe Corpora:
    - Maps authentic *Macer Floridus* hexameter lines, *Apicius* recipe clauses, and *Celsus Book VI*
      through the frozen `[2, 0, 1, 3, 4]` role bijection and compares forward monotony, self-loop
      rates, sub-clause resets per 9 tokens, and top 3-role procedural motifs.
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp82_preregistered_relational_and_one_root_challenge import _classify_celsus_pharma_token
from exp87_blind_folio_structural_content_prediction import _fit_training_roles_and_k9


def _parse_line_separators_map(path: Path) -> dict[tuple[str, int], list[str]]:
    """Maps `(folio, p_line_idx_on_folio)` -> list of inter-word separators (`'.'` or `','`)."""
    out = {}
    fol_cnt = Counter()
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ml = re.match(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$", ln)
        if not ml:
            continue
        fol, _, ltag, body = ml.groups()
        if not re.sub(r"^[@+*=~&]+", "", ltag).startswith("P"):
            continue
        s = re.sub(r"<!.*?>|<[^>]*>", " ", body)
        if "?" in s:
            continue
        clean_sep = re.sub(r"\s+", ".", s.strip(". ,"))
        segs = re.split(r"([.,])", clean_sep)
        rws = [w for w in segs[::2] if w]
        seps = segs[1::2]
        if len(rws) >= 2 and len(seps) == len(rws) - 1:
            out[(fol, fol_cnt[fol])] = seps
            fol_cnt[fol] += 1
    return out


def _analyze_role_sequences(seqs: list[list[int]]) -> dict:
    tot_steps = 0
    fwd_or_stay = 0
    strict_fwd = 0
    self_loops = 0
    resets = 0
    tot_toks = 0
    trigrams = Counter()
    omission_short = Counter()
    n_short = 0

    for rs in seqs:
        L = len(rs)
        if L < 3:
            continue
        tot_toks += L
        if 4 <= L <= 6:
            n_short += 1
            present = set(rs)
            for r in range(5):
                if r not in present:
                    omission_short[r] += 1
        for i in range(L - 1):
            a, b = rs[i], rs[i + 1]
            tot_steps += 1
            if b >= a:
                fwd_or_stay += 1
            if b > a:
                strict_fwd += 1
            if b == a:
                self_loops += 1
            if a in (3, 4) and b in (0, 1):
                resets += 1
        for i in range(L - 2):
            trigrams[f"R{rs[i]}->R{rs[i+1]}->R{rs[i+2]}"] += 1

    return {
        "n_sequences": len(seqs),
        "n_tokens": tot_toks,
        "monotone_non_decreasing_pct": round(100.0 * fwd_or_stay / max(tot_steps, 1), 2),
        "strict_forward_step_pct": round(100.0 * strict_fwd / max(tot_steps, 1), 2),
        "same_role_self_loop_pct": round(100.0 * self_loops / max(tot_steps, 1), 2),
        "subclause_resets_per_9_tokens": round(9.0 * resets / max(tot_toks, 1), 3),
        "mean_subclauses_per_line": round(1.0 + resets / max(len(seqs), 1), 3),
        "short_line_4_6w_omission_pct": {
            f"R{r}": round(100.0 * omission_short[r] / max(n_short, 1), 1) for r in range(5)
        },
        "top5_role_trigrams": trigrams.most_common(5),
    }


def run_exp97() -> dict:
    print("=" * 72)
    print("EXP 97: VITERBI SUB-CLAUSE PARSING & PROCEDURAL WORD-ORDER GRAMMAR")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    sep_map = _parse_line_separators_map(ROOT / "data/ZL3b-n.txt")
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    odd_lines = []
    even_lines = []
    fol_p_idx = Counter()
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 2:
            continue
        idx_on_f = fol_p_idx[l.folio]
        fol_p_idx[l.folio] += 1
        q = fmeta.get(l.folio, {}).get("Q", "?")
        ws = [t.word for t in l.tokens]
        if len(ws) >= 3:
            if q in odd_q:
                odd_lines.append((l.folio, bool(l.is_para_start_line), ws))
            elif q in even_q:
                even_lines.append((l.folio, idx_on_f, bool(l.is_para_start_line), ws))

    # Fit unsupervised peeler + 5-role HMM strictly on Odd Quires
    odd_recs = [(f, ps, set(), ws) for f, ps, ws in odd_lines]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)
    role_base, _, _ = _fit_training_roles_and_k9(odd_lines, peel_odd)

    odd_st_pos = defaultdict(list)
    for _, ps, ws in odd_lines:
        L = len(ws)
        for j, w in enumerate(ws):
            odd_st_pos[peel_odd(w, bool(ps and j == 0), j == L - 1)].append(j / (L - 1))
    qs_cut = np.quantile([float(np.mean(v)) for v in odd_st_pos.values() if len(v) >= 5], [0.2, 0.4, 0.6, 0.8])
    full_role = dict(role_base)
    for st, ps in odd_st_pos.items():
        if st not in full_role:
            full_role[st] = int(np.searchsorted(qs_cut, float(np.mean(ps))))

    slot_cnt = np.ones((5, 5), dtype=np.float64)
    trans_cnt = np.ones((5, 5), dtype=np.float64)
    stem_r_cnt = [Counter() for _ in range(5)]
    coda_r_cnt = defaultdict(lambda: np.ones(5, dtype=np.float64))

    for _, ps, ws in odd_lines:
        L = len(ws)
        prev_r = None
        for j, w in enumerate(ws):
            st = peel_odd(w, bool(ps and j == 0), j == L - 1)
            r = full_role[st]
            sbin = min(int(5 * j / L), 4)
            slot_cnt[sbin, r] += 1.0
            stem_r_cnt[r][st] += 1.0
            coda_r_cnt[st[-1:]][r] += 1.0
            if prev_r is not None:
                trans_cnt[prev_r, r] += 1.0
            prev_r = r

    log_slot = np.log2(slot_cnt / slot_cnt.sum(axis=1, keepdims=True))
    P_tr = trans_cnt / trans_cnt.sum(axis=1, keepdims=True)
    P_marg = slot_cnt.sum(axis=0) / slot_cnt.sum()
    log_tr_resid = 0.55 * np.log2(P_tr / P_marg[None, :])
    tot_r = [sum(stem_r_cnt[r].values()) + 200.0 for r in range(5)]

    def _viterbi_decode_line(ps: bool, ws: list[str]) -> tuple[list[int], list[str]]:
        L = len(ws)
        sts = [peel_odd(w, bool(ps and j == 0), j == L - 1) for j, w in enumerate(ws)]
        dp = np.zeros((L, 5), dtype=np.float64)
        ptr = np.zeros((L, 5), dtype=int)
        for j, st in enumerate(sts):
            sbin = min(int(5 * j / L), 4)
            em_lp = np.zeros(5, dtype=np.float64)
            c_dist = coda_r_cnt[st[-1:]]
            c_prior = c_dist / c_dist.sum()
            for r in range(5):
                c_st = stem_r_cnt[r].get(st, 0)
                p_st = (c_st + 0.4 * c_prior[r]) / tot_r[r]
                em_lp[r] = log_slot[sbin, r] + float(np.log2(p_st))
            if j == 0:
                dp[0] = em_lp
            else:
                scores = dp[j - 1][:, None] + log_tr_resid + em_lp[None, :]
                ptr[j] = np.argmax(scores, axis=0)
                dp[j] = np.max(scores, axis=0)
        path = [0] * L
        path[-1] = int(np.argmax(dp[-1]))
        for j in range(L - 1, 0, -1):
            path[j - 1] = int(ptr[j, path[j]])
        return path, sts

    even_role_seqs = []
    clauses_by_len = {"short_4_6w": [], "standard_7_10w": [], "long_ge11w": []}
    reset_comma = reset_dot = nonreset_comma = nonreset_dot = 0
    reset_particle = reset_nonpart = nonreset_particle = nonreset_nonpart = 0
    particles = {"aiin", "ol", "or", "ar", "al"}

    for fol, idx_f, ps, ws in even_lines:
        L = len(ws)
        if L < 4:
            continue
        rseq, sts = _viterbi_decode_line(ps, ws)
        even_role_seqs.append(rseq)
        n_res = sum(1 for i in range(L - 1) if rseq[i] in (3, 4) and rseq[i + 1] in (0, 1))
        n_cl = 1 + n_res
        if L <= 6:
            clauses_by_len["short_4_6w"].append(n_cl)
        elif L <= 10:
            clauses_by_len["standard_7_10w"].append(n_cl)
        else:
            clauses_by_len["long_ge11w"].append(n_cl)

        seps = sep_map.get((fol, idx_f))
        for i in range(L - 1):
            is_res = (rseq[i] in (3, 4) and rseq[i + 1] in (0, 1))
            is_part = (sts[i] in particles or sts[i + 1] in particles)
            if is_res:
                if is_part:
                    reset_particle += 1
                else:
                    reset_nonpart += 1
            else:
                if is_part:
                    nonreset_particle += 1
                else:
                    nonreset_nonpart += 1
            if seps and len(seps) == L - 1:
                sp = seps[i]
                if is_res:
                    if sp == ",":
                        reset_comma += 1
                    else:
                        reset_dot += 1
                else:
                    if sp == ",":
                        nonreset_comma += 1
                    else:
                        nonreset_dot += 1

    _, p_part_reset = fisher_exact([[reset_particle, reset_nonpart], [nonreset_particle, nonreset_nonpart]])
    _, p_comma_reset = fisher_exact([[reset_comma, reset_dot], [nonreset_comma, nonreset_dot]])

    ms_even_summary = _analyze_role_sequences(even_role_seqs)

    # [97B] Compare directly against Macer Floridus, Apicius, and Celsus Book VI mapped via frozen [2,0,1,3,4]
    # Inverse of Voynich r -> Latin bij[r] = [2,0,1,3,4]: Latin cat c -> Voynich role inv_bij[c]
    bij = [2, 0, 1, 3, 4]
    inv_bij = {lat_c: voy_r for voy_r, lat_c in enumerate(bij)}

    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]

    def _map_latin_lines(lines_ws: list[list[str]]) -> list[list[int]]:
        out_s = []
        for ws in lines_ws:
            rs = [inv_bij[c] for c in (_classify_celsus_pharma_token(w) for w in ws) if c is not None]
            if len(rs) >= 3:
                out_s.append(rs)
        return out_s

    mac_seqs = _map_latin_lines(med_db["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"])
    api_seqs = _map_latin_lines(med_db["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"])
    cel_ws = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split()[67500:90000]
    cel_seqs = _map_latin_lines([cel_ws[i : i + 9] for i in range(0, len(cel_ws) - 9, 9)])

    comp_corpora = {
        "Voynich_MS408_BlindEvenQuires_Viterbi": ms_even_summary,
        "Macer_Floridus_11c_Hexameters_Mapped": _analyze_role_sequences(mac_seqs),
        "Apicius_Recipe_Clauses_Mapped": _analyze_role_sequences(api_seqs),
        "Celsus_BookVI_Remedies_Mapped": _analyze_role_sequences(cel_seqs),
    }

    print("\n[97A] Blind Even-Quire Viterbi Intra-Line Sub-Clause Parsing:")
    print(
        f"  Mean Sub-Clauses/Line by Length: Short(4-6w)={np.mean(clauses_by_len['short_4_6w']):.2f}, "
        f"Standard(7-10w)={np.mean(clauses_by_len['standard_7_10w']):.2f}, Long(>=11w)={np.mean(clauses_by_len['long_ge11w']):.2f}"
    )
    print(f"  Short-Line Omission Hierarchy: {ms_even_summary['short_line_4_6w_omission_pct']}")
    print(
        f"  Mid-Line Sub-Clause Reset Triggers: Particle(aiin/ol/or/ar/al)={100*reset_particle/max(reset_particle+reset_nonpart,1):.1f}% vs {100*nonreset_particle/max(nonreset_particle+nonreset_nonpart,1):.1f}% (Fisher p={p_part_reset:.3e}) | "
        f"Comma={100*reset_comma/max(reset_comma+reset_dot,1):.1f}% vs {100*nonreset_comma/max(nonreset_comma+nonreset_dot,1):.1f}% (p={p_comma_reset:.3f})"
    )

    print("\n[97B] Procedural Role Sequence Comparison (MS 408 Blind Even vs. Medieval Corpora):")
    for k, d in comp_corpora.items():
        print(
            f"  {k:40s} | Monotone>={d['monotone_non_decreasing_pct']:5.1f}% | SelfLoop={d['same_role_self_loop_pct']:4.1f}% | "
            f"Resets/9tok={d['subclause_resets_per_9_tokens']:.3f} | TopMotif={d['top5_role_trigrams'][0][0] if d['top5_role_trigrams'] else 'NA'}"
        )

    out = {
        "97A_blind_even_viterbi_subclause_architecture": {
            "mean_subclauses_by_line_length": {k: round(float(np.mean(v)), 3) for k, v in clauses_by_len.items()},
            "midline_reset_particle_pct": round(100.0 * reset_particle / max(reset_particle + reset_nonpart, 1), 2),
            "nonreset_particle_pct": round(100.0 * nonreset_particle / max(nonreset_particle + nonreset_nonpart, 1), 2),
            "fisher_p_particle_at_reset": float(p_part_reset),
            "midline_reset_comma_pct": round(100.0 * reset_comma / max(reset_comma + reset_dot, 1), 2),
            "nonreset_comma_pct": round(100.0 * nonreset_comma / max(nonreset_comma + nonreset_dot, 1), 2),
            "fisher_p_comma_at_reset": float(p_comma_reset),
        },
        "97B_cross_corpus_procedural_sequence_comparison": comp_corpora,
    }
    out_path = ROOT / "results/exp97_subclause_viterbi_and_word_order.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp97()
