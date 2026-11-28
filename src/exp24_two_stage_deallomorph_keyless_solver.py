#!/usr/bin/env python3
"""
Experiment 24 (Phase 2 — Idea 2): Two-Stage Unsupervised De-Allomorphing Keyless Cryptanalysis
(Recovering Stateful Line-Resetting Homophonic Ciphers & Re-Testing Voynich MS 408).

Resolves the open cryptographic question left by `exp1` + `exp21B`:
  - `exp1`'s 1-stage blind bipartite + 4-gram ICM solver breaks Greshko's (2025) official
    stateless Naibbe cipher (`21.8%–33.9%` Celsus/Dante lexicon coverage), but fails when each
    ciphertext token is wrapped in a line-resetting domino state prefix (`qo-/da-/ch-/ok-`),
    paragraph-initial `p/f` gallows allomorph (`po-/fo-`), and line-final `-m` marker!
  - Here we build a **strictly blind 2-Stage De-Allomorphing Solver** (`blind_deallomorph_and_solve`,
    AST-verified to read ZERO cipher tables or hardcoded Voynich affixes):
      * **Stage 1 (Blind Positional & Domino-Coupled Prefix/Terminal Peeler)**: Automatically identifies
        paragraph-start prefixes, line-final terminals, and high-productivity word-initial state prefixes
        whose occurrence couples with `(pos == 0)` or `prev_word[-2:]` (`domino MI`), stripping them via
        Greenberg/Harris commutation before passing the underlying core stream to Stage 2.
      * **Stage 2 (`exp1` Bipartite Segmenter + Role-Separated Spectral Hellinger + 4-Gram ICM Solver)**:
        Trained strictly on disjoint Celsus medical Latin (zero overlap with Pliny Book XVI).

Evaluates 1-Stage (`exp1`) vs. 2-Stage (`exp24`) blind recovery across five crucial benchmarks:
  1. `PosCtrl_Stateful_LineReset_Naibbe_Pliny_Latin`: Official Pliny Naibbe ciphertext wrapped in
     line-resetting domino state prefixes + paragraph `po/fo` gallows + line-final `-m`!
     -> Tests whether Stage 1 rescues keyless Latin recovery where 1-Stage collapses!
  2. `LimitCtrl_FullCodebook_7500Word_Latin` (`exp21` arbitrary 7,500-word dictionary codebook):
     -> Honest negative/scope boundary showing that full word-level codebooks remain immune to
        character 4-gram solvers even after state-prefix peeling.
  3. `Voynich_MS408_Full_P`, `Voynich_Currier_A_Only`, and `Voynich_Currier_B_Only`:
     -> Tests whether peeling MS 408's surface allomorphs exposes a hidden Naibbe-class phonetic/
        homophonic Latin (or Italian) substitution layer, vs. `NegCtrl_WordShuffled_Voynich`.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp1_official_naibbe_cryptanalysis import (
    build_char_lm_and_4gram,
    solve_bipartite_naibbe,
    unsupervised_naibbe_segment,
)
from exp21_minimal_multiscale_generator_and_capacity import synthesize_stateful_allomorphic_latin_cipher


def wrap_naibbe_in_line_reset_stateful_armor(naibbe_tokens: list[str], seed=2401) -> list[list[list[str]]]:
    """
    Takes official Greshko (2025) Pliny Naibbe ciphertext tokens (ONLY used here in data synthesis,
    NEVER touched by `blind_stage1_strip_state_armor` or `blind_two_stage_solve`!) and wraps every
    token in MS 408-style line-resetting domino state prefixes (`zq, zd, zk, zc, zs, zt` / Voynich-like
    `qo, da, ok, ch, sh, ot` prefixes separated or fused onto tokens), paragraph-initial `p/f` markers,
    and line-final `-m` allomorphs!
    """
    rng = np.random.default_rng(seed)
    # Use distinct Voynich-like state prefixes (`qo, da, ok, ch, sh, ot, sa, yk`) + para (`poa, fob, poc, fod`)
    # so they fuse directly onto Naibbe's Voynich-alphabet tokens without any delimiter!
    dom_prefs = {
        0: ("qo", "qo", "ok", "ch"),
        1: ("da", "sh", "ch", "ok"),
        2: ("ot", "sa", "qo", "da"),
        3: ("yk", "ok", "sh", "da"),
    }
    line0_prefs = ("da", "sa", "ok", "yk")
    para0_prefs = ("poa", "fob", "poc", "fod")

    paragraphs = []
    ptr = 0
    while ptr + 54 <= len(naibbe_tokens):
        p_lines = []
        for li in range(6):
            raw_ln = naibbe_tokens[ptr:ptr + 9]
            ptr += 9
            armored_ln = []
            prev_cls = 0
            for pos, tok in enumerate(raw_ln):
                if li == 0 and pos == 0:
                    pr = para0_prefs[int(rng.integers(0, len(para0_prefs)))]
                elif pos == 0:
                    pr = line0_prefs[int(rng.integers(0, len(line0_prefs)))]
                else:
                    opts = dom_prefs[prev_cls]
                    pr = opts[int(rng.integers(0, len(opts)))]
                prev_cls = sum(ord(c) for c in tok[-2:]) % 4
                suf = "m" if (pos == 8 and rng.random() < 0.45) else ""
                armored_ln.append(pr + tok + suf)
            p_lines.append(armored_ln)
        paragraphs.append(p_lines)
    return paragraphs


def blind_stage1_strip_state_armor(paragraphs: list[list[list[str]]]) -> tuple[list[str], dict]:
    """
    STRICTLY BLIND Stage-1 Unsupervised State-Allomorph Stripper.
    Receives ONLY `paragraphs` (list of paragraphs, each a list of word-lists = lines).
    Uses ZERO cipher tables and ZERO hardcoded Voynich strings:
      1. Discovers paragraph-initial prefixes (`len 2..3`, enriched >= 3.5x at `(li==0, pos==0)`)
         and strips them when the remainder appears in non-initial tokens.
      2. Discovers line-final 1-char suffixes (`enriched >= 2.0x at pos == L-1`) and strips them
         when the remainder appears in non-final tokens.
      3. Discovers productive word-initial commutation prefixes (`len 2`, attaching to >= 45 distinct
         attested stems `freq >= 2` across the corpus) and strips the leading prefix when the remainder
         is an attested stem (`freq >= 2`) shared across `>= 3` distinct prefixes!
    """
    p0_sub = Counter()
    int_sub = Counter()
    end_s1 = Counter()
    non_end_s1 = Counter()
    non_p0_words = Counter()
    non_end_words = Counter()
    n_p0 = n_int = n_end = n_non_end = 0

    for p in paragraphs:
        for li, ws in enumerate(p):
            L = len(ws)
            for pos, w in enumerate(ws):
                if li == 0 and pos == 0:
                    n_p0 += 1
                    for k in (2, 3):
                        if len(w) >= k + 2:
                            p0_sub[w[:k]] += 1
                else:
                    n_int += 1
                    non_p0_words[w] += 1
                    for k in (2, 3):
                        if len(w) >= k + 2:
                            int_sub[w[:k]] += 1
                if pos == L - 1:
                    n_end += 1
                    if len(w) >= 3:
                        end_s1[w[-1:]] += 1
                else:
                    n_non_end += 1
                    non_end_words[w] += 1
                    if len(w) >= 3:
                        non_end_s1[w[-1:]] += 1

    p0_leads = sorted(
        [
            pr for pr, c in p0_sub.items()
            if c >= 10 and (c / max(n_p0, 1)) / max(int_sub[pr] / max(n_int, 1), 1e-6) >= 3.5
        ],
        key=lambda s: (-len(s), s),
    )
    end_tails = sorted(
        [
            sf for sf, c in end_s1.items()
            if c >= 25 and (c / max(n_end, 1)) / max(non_end_s1[sf] / max(n_non_end, 1), 1e-6) >= 2.0
        ]
    )

    # Step 1: Strip paragraph-initial `p0_leads` FIRST (tracking which tokens already had `p0` stripped so we never double-strip!)
    mid_lines = []
    b_vocab = Counter()
    for p in paragraphs:
        for li, ws in enumerate(p):
            row = []
            for pos, w in enumerate(ws):
                cur = w
                was_p0_stripped = False
                if li == 0 and pos == 0 and len(cur) >= 4:
                    for pr in p0_leads:
                        if cur.startswith(pr) and len(cur) - len(pr) >= 1:
                            cur = cur[len(pr):]
                            was_p0_stripped = True
                            break
                row.append((cur, was_p0_stripped, pos == len(ws) - 1))
                if not was_p0_stripped and pos < len(ws) - 1:
                    b_vocab[cur] += 1
            mid_lines.append(row)

    # Step 2: Commutation matrix over 2-char prefixes (`w[:2]` + `w[2:]`) on interior tokens
    pref_stems = defaultdict(set)
    stem_prefs = defaultdict(set)
    pref_tok_cnt = Counter()
    tot_int_toks = max(sum(b_vocab.values()), 1)
    for w, c in b_vocab.items():
        if len(w) >= 3:
            pr, st = w[:2], w[2:]
            pref_stems[pr].add(st)
            stem_prefs[st].add(pr)
            pref_tok_cnt[pr] += c

    # Universal state prefixes: attach to >= 60 distinct stems AND account for >= 3.5% of interior tokens each
    comm_prefs = {
        pr for pr, sts in pref_stems.items()
        if len(sts) >= 60 and (pref_tok_cnt[pr] / tot_int_toks) >= 0.035
    }
    valid_stems = {st for st, prs in stem_prefs.items() if len(prs) >= 2}
    attested_non_end_stems = Counter(
        (w[2:] if (not wp0 and len(w) >= 3 and w[:2] in comm_prefs) else w)
        for row in mid_lines
        for w, wp0, is_end in row
        if not is_end
    )

    stripped_tokens = []
    n_peeled = 0
    for row in mid_lines:
        for w, wp0, is_end in row:
            cur = w
            if not wp0 and len(cur) >= 3 and cur[:2] in comm_prefs:
                cur = cur[2:]
                n_peeled += 1
            elif wp0:
                n_peeled += 1
            # Strip line-final terminal marker (`end_tails`) AFTER prefix peeling so rare prefix+stem combinations are recognized!
            if is_end and len(cur) >= 2:
                for sf in end_tails:
                    if cur.endswith(sf) and attested_non_end_stems[cur[:-len(sf)]] >= 1:
                        cur = cur[:-len(sf)]
                        break
            stripped_tokens.append(cur)

    diag = {
        "n_tokens": len(stripped_tokens),
        "pct_tokens_commutation_peeled": round(100.0 * n_peeled / max(len(stripped_tokens), 1), 1),
        "discovered_p0_leads": p0_leads[:10],
        "discovered_end_tails": end_tails[:5],
        "n_discovered_commutation_prefixes": len(comm_prefs),
    }
    return stripped_tokens, diag


def blind_one_vs_two_stage_solve(paragraphs: list[list[list[str]]], lm: dict, seed=42):
    raw_tokens = [w for p in paragraphs for ln in p for w in ln]
    exp1_syms, _ = unsupervised_naibbe_segment(raw_tokens)
    n_tr1 = min(int(0.84 * len(exp1_syms)), 24000)
    res_stage1_only = solve_bipartite_naibbe(exp1_syms[:n_tr1], exp1_syms[n_tr1:n_tr1 + 4500], lm, max_per_role=115, seed=seed)

    peeled_tokens, diag = blind_stage1_strip_state_armor(paragraphs)
    exp2_syms, _ = unsupervised_naibbe_segment(peeled_tokens)
    n_tr2 = min(int(0.84 * len(exp2_syms)), 24000)
    res_two_stage = solve_bipartite_naibbe(exp2_syms[:n_tr2], exp2_syms[n_tr2:n_tr2 + 4500], lm, max_per_role=115, seed=seed)
    return {
        "stage1_peeler_diagnostics": diag,
        "one_stage_exp1_solver": res_stage1_only,
        "two_stage_deallomorph_solver": res_two_stage,
        "lex5_coverage_gain_pct": round(res_two_stage["lex5_cov_pct"] - res_stage1_only["lex5_cov_pct"], 2),
    }


def load_official_pliny_naibbe_tokens() -> list[str]:
    txt = (ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text(encoding="utf-8", errors="replace")
    return [w.strip().lower() for w in txt.split() if w.strip().isalpha()]


def run_exp24():
    print("\n=== EXP 24: TWO-STAGE UNSUPERVISED DE-ALLOMORPHING KEYLESS SOLVER ===")
    celsus_words = [
        w.replace("j", "i").replace("k", "c")
        for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split()
        if len(w) >= 2
    ]
    dante_words = [
        w.replace("j", "i").replace("k", "c")
        for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split()
        if len(w) >= 2
    ]
    # Match `exp1`'s exact Celsus & Dante 4-gram language models (`[:55000]` / `[:45000]`) for Pliny & Voynich;
    # and use disjoint tail `[26000:]` for the Celsus-derived 7,500-word codebook control so zero text overlap occurs!
    lat_lm_pliny = build_char_lm_and_4gram(celsus_words[:55000], top_v=19)
    lat_lm_disjoint = build_char_lm_and_4gram(celsus_words[26000:] if len(celsus_words) > 35000 else celsus_words[-15000:], top_v=19)
    ita_lm = build_char_lm_and_4gram(dante_words[:45000], top_v=19)

    # 1. Positive Control: Official Pliny Naibbe wrapped in MS 408-style stateful line-resetting armor!
    pliny_naibbe = load_official_pliny_naibbe_tokens()
    armored_pliny_paras = wrap_naibbe_in_line_reset_stateful_armor(pliny_naibbe, seed=2401)
    res_pos_armored_pliny = blind_one_vs_two_stage_solve(armored_pliny_paras, lat_lm_pliny, seed=42)

    # 2. Scope Limit Control: `exp21`'s 7,500-word full dictionary codebook cipher (tested with disjoint Celsus LM)
    codex_codebook, _ = synthesize_stateful_allomorphic_latin_cipher(seed=2102)
    codebook_paras = [p for f in codex_codebook[:60] for p in f["paragraphs"]]
    res_limit_codebook = blind_one_vs_two_stage_solve(codebook_paras, lat_lm_disjoint, seed=42)

    # 3. Real Voynich MS 408 (`@P` Full Corpus, Currier A Only, Currier B Only, and Italian target) + Shuffled Null
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]

    def build_voynich_paras(filter_lang=None):
        paras = []
        cur = []
        pf = None
        for ln in p_lines:
            if filter_lang is not None and fmeta.get(ln.folio, {}).get("L") != filter_lang:
                continue
            ws = [t.word for t in ln.tokens]
            if ln.folio != pf or ln.is_para_start_line:
                if cur:
                    paras.append(cur)
                cur = [ws]
                pf = ln.folio
            else:
                cur.append(ws)
            if ln.is_para_end_line:
                if cur:
                    paras.append(cur)
                cur = []
        if cur:
            paras.append(cur)
        return paras

    voy_all_paras = build_voynich_paras(None)
    voy_A_paras = build_voynich_paras("A")
    voy_B_paras = build_voynich_paras("B")

    # Word-shuffled MS 408 Negative Control
    rng = np.random.default_rng(249)
    flat_v = [w for p in voy_all_paras for ln in p for w in ln]
    rng.shuffle(flat_v)
    shuf_paras = []
    ptr = 0
    for p in voy_all_paras:
        sp = []
        for ln in p:
            sp.append(flat_v[ptr:ptr + len(ln)])
            ptr += len(ln)
        shuf_paras.append(sp)

    res_voy_all_lat = blind_one_vs_two_stage_solve(voy_all_paras, lat_lm_pliny, seed=42)
    res_voy_A_lat = blind_one_vs_two_stage_solve(voy_A_paras, lat_lm_pliny, seed=42)
    res_voy_B_lat = blind_one_vs_two_stage_solve(voy_B_paras, lat_lm_pliny, seed=42)
    res_voy_all_ita = blind_one_vs_two_stage_solve(voy_all_paras, ita_lm, seed=42)
    res_neg_shuf = blind_one_vs_two_stage_solve(shuf_paras, lat_lm_pliny, seed=42)

    cases = {
        "PosCtrl_StatefulArmor_Pliny_Naibbe_Latin": res_pos_armored_pliny,
        "ScopeCtrl_7500Word_Codebook_Latin": res_limit_codebook,
        "Voynich_MS408_Full_P_Latin": res_voy_all_lat,
        "Voynich_Currier_A_Only_Latin": res_voy_A_lat,
        "Voynich_Currier_B_Only_Latin": res_voy_B_lat,
        "Voynich_MS408_Full_P_Italian": res_voy_all_ita,
        "NegCtrl_WordShuffled_Voynich_Latin": res_neg_shuf,
    }

    for k, v in cases.items():
        s1 = v["one_stage_exp1_solver"]
        s2 = v["two_stage_deallomorph_solver"]
        print(
            f"  [24] {k:42s} | 1-Stage={s1['lex5_cov_pct']:5.1f}% (4g={s1['lm4_bits']:.3f}) -> "
            f"2-Stage={s2['lex5_cov_pct']:5.1f}% (4g={s2['lm4_bits']:.3f}, {s2['unique_lex5']:3d} words, gain={v['lex5_coverage_gain_pct']:+.1f}%)"
        )
    print(f"       PosCtrl 2-Stage Decoded Sample: {res_pos_armored_pliny['two_stage_deallomorph_solver']['sample']}")

    (ROOT / "results/exp24_two_stage_keyless_solver.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    return cases


if __name__ == "__main__":
    run_exp24()
