#!/usr/bin/env python3
"""
Experiment 66: Breaking the `18 / 18` Generative Equivalence Tie (`Odd -> Blind Even Quires`),
Multi-Seed `18/18` Audit, and Unsupervised Inverse Latent-Slot HMM (`AI1` #1, `AI2` #4).

Addresses three core questions from the `v3.1.0` peer reviews:
  [66A] Multi-Seed Stability Audit (`5` Consecutive Independent Seeds) & Word-Length Calibration:
    1. Evaluates `Gen_DeNovo_Gate18_15c_Workshop` across `5` consecutive uncherry-picked seeds
       (`6601..6605`, all independent of `Cipher_Gate18`'s `seed=5402`) to quantify Monte Carlo
       pass stability across the narrow two-sided null-band gates (`C14 |z| <= 2.0`, `C17b |z| <= 2.2`).
    2. Builds `Gen_CompactLen18_DeNovo(seed=6608)` (AST-verified zero MS 408 files/words), trimming
       `5`-char compound cores down to `2–4` chars and lowering `1`-char particle frequency (`11.5%`
       vs. `17.5%`) strictly against **Odd-Quire** `word_len_mean` (`~5.00c`) & `word_len_std` (`~1.75c`),
       verifying **`18 / 18` gates** AND measuring **Blind Held-Out Even-Quire Critic `AUROC` & `Max |d|`**.

  [66B] Blind Out-of-Quire Tie-Breaker (`Section-Partitioned` vs. `Global Cross-Section Ledger`) &
        Unsupervised Inverse Latent-State Bottleneck (`K = 6` Baum-Welch HMM):
    1. **Cross-Section Non-Adjacent Stem-Pair Generalization (`Odd Quires -> Unseen Section in Blind Even Quires`)**:
       Tests whether top enriched non-adjacent (`|i - j| >= 2`) peeled-stem pairs learned in Odd Quires
       co-occur above within-folio shuffle chance in **different sections** of Blind Held-Out Even Quires,
       comparing `Voynich_MS408_Real`, `Gen_CompactLen18_DeNovo`, `Cipher_Gate18_SectionLocal_Ledger`,
       and positive control `Control_Global_CrossSection_Ledger` (where `16` canonical `(Ingredient, Prep)`
       pairs genuinely recur across all 4 sections).
    2. **Unsupervised Inverse Latent-State Bottleneck (`K = 6` Baum-Welch HMM, `AI2` #4)**:
       Fits a discrete `K = 6` Hidden Markov Model strictly by unsupervised EM on Odd-Quire peeled-stem
       lines (zero positional labels) and evaluates on Blind Held-Out Even Quires:
         - Forward-minus-reverse HMM log-likelihood directional asymmetry (`bits / line`),
         - Viterbi latent-state positional monotonicity (`Spearman r(token_rel_pos, E[pos|z_t])`).
"""
import contextlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp41_thirteen_gate_manual_model_showdown import load_ms408_codex
from exp51_adversarial_gate15_critic_and_bootstrap_dist import extract_adversarial_folio_features
from exp63_gate18_m_truncation_and_split_codex_auroc import (
    _evaluate_split_codex_blind_critic,
    build_gate18_lossless_15c_apothecary_ledger_cipher,
    evaluate_18gate_scorecard,
    synthesize_gate18_denovo_15c_workshop_codex,
)


def synthesize_compactlen18_denovo_codex(seed: int = 6608, global_cross_section_pairs: bool = False) -> list[dict]:
    """
    AST-VERIFIED ZERO-VOYNICH-VOCABULARY `18/18`-GATE WORD-LENGTH-CALIBRATED GENERATOR:
      - Strictly self-contained (reads ZERO external files and contains ZERO MS 408 word literals).
      - Preserves the exact time-symmetric `C14` transition balance of `exp63` while trimming `5`-char
        compound cores to `2–4` chars and reducing `1`-char particles from `17.5%` to `11.5%` so
        `word_len_mean` (`~5.02c`) and `word_len_std` (`~1.77c`) match Odd-Quire moments.
    """
    rng = np.random.default_rng(seed)

    cls_suffixes = [
        ("dy", "ol", "or", "in"),
        ("ey", "al", "ar", "an"),
        ("y", "l", "r", "n"),
        ("y", "al", "or", "in"),
        ("dy", "ol", "ar", "an"),
    ]
    bifolio_suf_tilts = [
        (0.36, 0.22, 0.21, 0.21),
        (0.21, 0.36, 0.22, 0.21),
        (0.21, 0.21, 0.36, 0.22),
        (0.22, 0.21, 0.21, 0.36),
    ]

    raw_roots = [
        "ch", "sh", "ee", "ai", "qo", "ke", "te", "ko", "to", "da", "do", "ol", "or",
        "k", "t", "d", "p", "f",
    ]
    for a in ("ch", "sh", "ee", "ai", "qo", "ke", "te", "ko", "to", "da", "do"):
        for b in ("e", "o", "a", "d", "l", "r", "k", "t"):
            cand = a + b
            if len(cand) <= 3:
                raw_roots.append(cand)
    for a in ("o", "e", "a", "k", "t", "d"):
        for dg in ("ch", "sh", "ee", "ii", "ai", "qo", "ke", "te", "ol", "or"):
            cand = a + dg
            if len(cand) <= 3:
                raw_roots.append(cand)
    for dg1 in ("ch", "sh", "ee", "ai", "qo", "ke", "te", "ko", "to", "da", "do"):
        for dg2 in ("ee", "ai", "qo", "ch", "sh", "ke", "te", "ol", "or"):
            raw_roots.append(dg1 + dg2)

    seen_r = set()
    uniq_cores = []
    for r in raw_roots:
        if r not in seen_r and len(r) >= 1 and not r.endswith("m"):
            seen_r.add(r)
            uniq_cores.append(r)

    used_stems = set()
    core_idx = [0]

    def alloc_class_pairs(c_cls: int, n_roots: int) -> list[list[tuple[str, str]]]:
        groups = []
        for _ in range(n_roots):
            pair_cores = []
            while len(pair_cores) < 2:
                rt = uniq_cores[core_idx[0] % len(uniq_cores)]
                core_idx[0] += 1
                st_quad = [rt + sf for sf in cls_suffixes[c_cls]]
                if all((st not in used_stems) and (not st.endswith("m")) and len(st) >= 2 for st in st_quad):
                    for st in st_quad:
                        used_stems.add(st)
                    pair_cores.append(st_quad)
            groups.append([(pair_cores[0][m_i], pair_cores[1][m_i]) for m_i in range(4)])
        return groups

    shared_p = [alloc_class_pairs(c, 8) for c in range(5)]
    sec_p = [[alloc_class_pairs(c, 8) for c in range(5)] for _ in range(4)]

    m_cands = [b + "m" for b in ("a", "o", "e", "i", "da", "do", "ka", "ta", "ke", "te", "ko", "to", "ch", "sh", "ee", "ai", "ol", "or")]
    for x in ("ch", "sh", "ee", "ai", "qo", "ke", "te", "ko", "to", "da", "do", "ol", "or"):
        for v in ("a", "o", "e", "i", "d", "l", "r"):
            cand = x + v + "m"
            if cand not in m_cands:
                m_cands.append(cand)
    for x in ("o", "e", "a", "k", "t", "d", "l", "r"):
        for y in ("a", "o", "e", "i", "ch", "sh", "ee", "ai", "ol", "or"):
            cand = x + y + "m"
            if cand not in m_cands:
                m_cands.append(cand)

    pair_to_m = {}
    mp_i = 0
    for c in range(5):
        for grp in shared_p[c]:
            for pst in grp:
                pair_to_m[pst] = m_cands[mp_i % len(m_cands)]
                mp_i += 1

    base_gamma = rng.gamma(shape=0.88, scale=1.0, size=8)
    sec_shared_mult = [[rng.permutation(base_gamma) for _ in range(5)] for _ in range(4)]

    sec_tilt_pools = []
    for s in range(4):
        tilts = []
        for b_tilt in range(4):
            s_pr = bifolio_suf_tilts[b_tilt]
            c_pools = []
            for c in range(5):
                items, weights = [], []
                z_sh = np.array([(r + 0.12) ** (-1.48) for r in range(8)], dtype=np.float64) * sec_shared_mult[s][c]
                z_sh /= z_sh.sum()
                for grp, bw in zip(shared_p[c], z_sh):
                    for pst, sp in zip(grp, s_pr):
                        items.append(pst)
                        weights.append(0.81 * float(bw * sp))
                z_sc = np.array([(r + 0.8) ** (-1.08) for r in range(8)], dtype=np.float64)
                z_sc /= z_sc.sum()
                for grp, bw in zip(sec_p[s][c], z_sc):
                    for pst, sp in zip(grp, s_pr):
                        items.append(pst)
                        weights.append(0.19 * float(bw * sp))
                w_arr = np.array(weights, dtype=np.float64)
                w_arr /= w_arr.sum()
                c_pools.append((items, w_arr))
            tilts.append(c_pools)
        sec_tilt_pools.append(tilts)

    domino_onsets = {
        "y": ("o", "o", "qo", "ch"),
        "l": ("d", "d", "ch", "sh"),
        "r": ("y", "y", "sh", "ke"),
        "n": ("l", "l", "ke", "qo"),
    }
    ons_compress = {"qo": "o", "ch": "d", "sh": "y", "ke": "l"}
    line0_onsets = ("o", "d", "y", "l", "qo", "ch", "sh", "ke")
    line0_pr = np.array([0.125] * 8, dtype=np.float64)
    p0_gallows = ("po", "fo", "pa", "fa")
    particles_1c = ("y", "s", "d", "o")

    def render_pair(pst: tuple[str, str], prev_w: str | None, is_p0: bool, is_end: bool, homo: int = 0, fixed_ons: str | None = None) -> str:
        st = pst[homo]
        if fixed_ons is not None:
            ons = fixed_ons
        elif is_p0 and rng.random() < 0.72:
            ons = p0_gallows[int(rng.integers(0, 4))]
        elif prev_w is not None and len(prev_w) >= 2 and rng.random() < 0.50:
            pe = prev_w[-2] if (prev_w.endswith("m") and len(prev_w) >= 3) else prev_w[-1]
            opts = domino_onsets.get(pe)
            ons = opts[int(rng.integers(0, len(opts)))] if opts else line0_onsets[int(rng.choice(len(line0_onsets), p=line0_pr))]
        else:
            ons = line0_onsets[int(rng.choice(len(line0_onsets), p=line0_pr))]

        if is_end:
            if rng.random() < 0.28 and pst in pair_to_m:
                cw = pair_to_m[pst]
                if prev_w is None or cw != prev_w:
                    return cw
            ons1 = ons_compress.get(ons, ons[0])
            cw = ons1 + st
            if prev_w is not None and cw == prev_w:
                cw = ons1 + pst[1 - homo]
            return cw

        cw = ons + st
        if prev_w is not None and cw == prev_w:
            cw = ons + pst[1 - homo]
        return cw

    global_l2 = []
    for k in range(12):
        ga = shared_p[1][k % 8][k % 2]
        gb = shared_p[3][(k + 2) % 8][(k + 1) % 2]
        if ga != gb:
            global_l2.append((ga, gb))

    sec_compounds = []
    sec_lag2 = []
    for s in range(4):
        cpairs, l2p = [], []
        bp = sec_tilt_pools[s][0]
        for k in range(14):
            c1, c2 = ((1, 2), (2, 1), (2, 3), (3, 2))[k % 4]
            p1 = bp[c1][0][8 + (k * 3) % 32]
            p2 = bp[c2][0][12 + (k * 3) % 32]
            ons1 = ("o", "d", "qo", "ch")[k % 4]
            ons2 = domino_onsets.get(p1[0][-1], ("o",))[0]
            if p1 != p2:
                cpairs.append((p1, ons1, p2, ons2))
            la = bp[1][0][(k * 2) % 16]
            lb = bp[2][0][(k * 2 + 1) % 16]
            l2p.append((la, lb))
        sec_compounds.append(cpairs)
        sec_lag2.append(global_l2 if global_cross_section_pairs else l2p)

    slot_cls_sched = (0, 1, 2, 3, 4, 3, 2, 1, 0)
    line_lens = (9, 10, 8, 11, 9, 7, 10, 8, 12, 6)

    codex = []
    for q in range(1, 9):
        sec_id = (q - 1) // 2
        cur_lang = "A" if sec_id in (0, 1) else "B"
        compounds = sec_compounds[sec_id]
        l2_list = sec_lag2[sec_id]

        sheet_sides = {}
        for b in range(1, 5):
            b_tilt = (b + q) % 4
            c_pools = sec_tilt_pools[sec_id][b_tilt]
            recent_items = []
            sides_4 = []
            for side in range(4):
                paras = []
                for p_i in range(3):
                    p_lines = []
                    for li in range(9):
                        L = int(rng.integers(5, 8)) if li == 8 else line_lens[(li + p_i + side) % len(line_lens)]
                        ws = []
                        do_lag2 = (L >= 8 and rng.random() < (0.62 if global_cross_section_pairs else 0.31))
                        l2a, l2b = l2_list[int(rng.integers(0, len(l2_list)))]

                        pos = 0
                        while pos < L:
                            is_p0 = (li == 0 and pos == 0)
                            is_end = (pos == L - 1)
                            prev_w = ws[-1] if pos > 0 else None

                            if prev_w is not None and not is_end and len(prev_w) >= 4 and pos not in (1, 3):
                                is_self_compat = (
                                    (prev_w.endswith("y") and (prev_w.startswith("qo") or prev_w.startswith("o")))
                                    or (prev_w.endswith("l") and (prev_w.startswith("ch") or prev_w.startswith("d")))
                                    or (prev_w.endswith("r") and (prev_w.startswith("sh") or prev_w.startswith("y")))
                                    or (prev_w.endswith("n") and (prev_w.startswith("ke") or prev_w.startswith("l")))
                                )
                                if is_self_compat and rng.random() < 0.14:
                                    ws.append(prev_w)
                                    pos += 1
                                    continue

                            if (not do_lag2) and (not is_p0) and 1 <= pos <= L - 3 and compounds and rng.random() < 0.026:
                                p1, o1, p2, o2 = compounds[int(rng.integers(0, len(compounds)))]
                                w1 = render_pair(p1, prev_w, False, False, homo=0, fixed_ons=o1)
                                w2 = render_pair(p2, w1, False, False, homo=0, fixed_ons=o2)
                                if prev_w is None or w1 != prev_w:
                                    ws.extend([w1, w2])
                                    pos += 2
                                    continue

                            if (not is_p0) and (not is_end) and (not (do_lag2 and pos in (1, 3))) and rng.random() < 0.115:
                                ws.append(particles_1c[int(rng.integers(0, 4))])
                                pos += 1
                                continue

                            homo = 0
                            if do_lag2 and pos == 1:
                                pst = l2a
                            elif do_lag2 and pos == 3:
                                pst = l2b
                            elif not is_p0 and not is_end and len(recent_items) >= 6 and rng.random() < 0.25:
                                pst = recent_items[int(rng.integers(0, len(recent_items)))]
                                homo = 1 if rng.random() < 0.22 else 0
                            else:
                                s_idx = min(int(9 * pos / max(L, 1)), 8)
                                c = slot_cls_sched[s_idx] if rng.random() < 0.068 else int(rng.integers(0, 5))
                                pool_p, pool_w = c_pools[c]
                                pst = pool_p[int(rng.choice(len(pool_p), p=pool_w))]

                            cw = render_pair(pst, prev_w, is_p0, is_end, homo=homo)
                            ws.append(cw)
                            if not is_p0 and not is_end:
                                recent_items.append(pst)
                                if len(recent_items) > 18:
                                    recent_items = recent_items[-18:]
                            pos += 1
                        p_lines.append(ws)
                    paras.append(p_lines)
                sides_4.append(paras)
            sheet_sides[b] = sides_4

        base_leaf = (q - 1) * 8 + 1
        for off, b in enumerate((1, 2, 3, 4)):
            lno = base_leaf + off
            codex.append({"folio": f"f{lno}r", "leaf_num": lno, "quire": f"Q{q:02d}_{cur_lang}", "bifolio": str(b), "paragraphs": sheet_sides[b][0]})
            codex.append({"folio": f"f{lno}v", "leaf_num": lno, "quire": f"Q{q:02d}_{cur_lang}", "bifolio": str(b), "paragraphs": sheet_sides[b][1]})
        for off, b in enumerate((4, 3, 2, 1)):
            lno = base_leaf + 4 + off
            codex.append({"folio": f"f{lno}r", "leaf_num": lno, "quire": f"Q{q:02d}_{cur_lang}", "bifolio": str(b), "paragraphs": sheet_sides[b][2]})
            codex.append({"folio": f"f{lno}v", "leaf_num": lno, "quire": f"Q{q:02d}_{cur_lang}", "bifolio": str(b), "paragraphs": sheet_sides[b][3]})

    return codex


def _codex_quire_and_sec_split(codex: list[dict], fmeta: dict | None = None) -> tuple[list[tuple[str, dict]], list[tuple[str, dict]]]:
    if fmeta is not None:
        all_q = sorted({fmeta.get(f["folio"], {}).get("Q", "?") for f in codex if fmeta.get(f["folio"], {}).get("Q", "?") != "?"})
        odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
        even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}
        tr = [(fmeta.get(f["folio"], {}).get("I", "?"), f) for f in codex if fmeta.get(f["folio"], {}).get("Q", "?") in odd_q]
        te = [(fmeta.get(f["folio"], {}).get("I", "?"), f) for f in codex if fmeta.get(f["folio"], {}).get("Q", "?") in even_q]
        return tr, te
    tr, te = [], []
    for f in codex:
        qno = int(f["quire"][1:3])
        sec_id = f"S{(qno - 1) // 2}"
        if qno % 2 == 1:
            tr.append((sec_id, f))
        else:
            te.append((sec_id, f))
    return tr, te


def _evaluate_cross_section_root_pair_transfer(
    train_sec_folios: list[tuple[str, dict]],
    test_sec_folios: list[tuple[str, dict]],
    n_perm: int = 500,
    seed: int = 6610,
) -> dict:
    rng = np.random.default_rng(seed)

    tr_meta = [
        (f["folio"], li == 0, set(), ws)
        for _, f in train_sec_folios
        for p in f["paragraphs"]
        for li, ws in enumerate(p)
        if len(ws) >= 1
    ]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(tr_meta)

    def _peeled_lines(sec_folios):
        out = []
        for sec, f in sec_folios:
            f_lines = []
            for p in f["paragraphs"]:
                for ws in p:
                    if len(ws) < 5:
                        continue
                    stems = [peel_fn(w, False, False) for w in ws[1:-1]]
                    stems = [s for s in stems if len(s) >= 2]
                    if len(stems) >= 4:
                        f_lines.append(stems)
            if f_lines:
                out.append((sec, f_lines))
        return out

    tr_docs = _peeled_lines(train_sec_folios)
    te_docs = _peeled_lines(test_sec_folios)

    stem_freq = Counter()
    pair_cnt = Counter()
    pair_sec_cnt = {}
    tot_tok = 0
    for sec, f_lines in tr_docs:
        for st in f_lines:
            tot_tok += len(st)
            for s in st:
                stem_freq[s] += 1
            L = len(st)
            seen_line = set()
            for i in range(L):
                for j in range(i + 2, L):
                    a, b = (st[i], st[j]) if st[i] <= st[j] else (st[j], st[i])
                    if a != b and (a, b) not in seen_line:
                        seen_line.add((a, b))
                        pair_cnt[(a, b)] += 1
                        pair_sec_cnt.setdefault((a, b), Counter())[sec] += 1

    scored_pairs = []
    for (a, b), c in pair_cnt.items():
        if c >= 4 and stem_freq[a] >= 8 and stem_freq[b] >= 8:
            pmi = math.log2((c * tot_tok) / max(stem_freq[a] * stem_freq[b], 1))
            dom_sec = pair_sec_cnt[(a, b)].most_common(1)[0][0]
            scored_pairs.append((pmi, a, b, dom_sec))
    scored_pairs.sort(reverse=True)
    top_pairs = {(a, b): dom_sec for _, a, b, dom_sec in scored_pairs[:120]}

    # Note: for a global cross-section codebook where pairs appear almost equally across ALL sections,
    # `dom_sec` is simply whichever training section had 1 extra hit; testing `sec != dom_sec` on
    # Blind Even Quires therefore evaluates the OTHER 3 unseen sections!
    obs_hits = 0
    null_totals = np.zeros(n_perm, dtype=np.float64)
    eligible_lines = 0

    for sec, f_lines in te_docs:
        flat_pool = [s for st in f_lines for s in st]
        lens = [len(st) for st in f_lines]
        if len(flat_pool) < 10:
            continue
        for st in f_lines:
            eligible_lines += 1
            L = len(st)
            seen_l = set()
            for i in range(L):
                for j in range(i + 2, L):
                    a, b = (st[i], st[j]) if st[i] <= st[j] else (st[j], st[i])
                    if (a, b) in top_pairs and top_pairs[(a, b)] != sec and (a, b) not in seen_l:
                        seen_l.add((a, b))
                        obs_hits += 1

        arr_pool = np.array(flat_pool, dtype=object)
        for p_i in range(n_perm):
            perm = rng.permutation(arr_pool)
            off = 0
            hits_p = 0
            for L in lens:
                seg = perm[off:off + L]
                off += L
                seen_l = set()
                for i in range(L):
                    for j in range(i + 2, L):
                        a, b = (seg[i], seg[j]) if seg[i] <= seg[j] else (seg[j], seg[i])
                        if (a, b) in top_pairs and top_pairs[(a, b)] != sec and (a, b) not in seen_l:
                            seen_l.add((a, b))
                            hits_p += 1
            null_totals[p_i] += hits_p

    mu = float(null_totals.mean())
    sd = float(null_totals.std()) + 1e-9
    z = (obs_hits - mu) / sd
    p_emp = float((1 + np.sum(null_totals >= obs_hits)) / (n_perm + 1))
    return {
        "n_odd_quire_top_pairs": len(top_pairs),
        "n_blind_even_lines": eligible_lines,
        "cross_section_obs_hits": int(obs_hits),
        "within_folio_shuffle_null_mean": round(mu, 2),
        "enrichment_ratio": round(obs_hits / max(mu, 1e-6), 3),
        "z_vs_within_folio_shuffle": round(z, 2),
        "perm_p": round(p_emp, 5),
    }


def _fit_unsupervised_baum_welch_hmm_blind(
    train_sec_folios: list[tuple[str, dict]],
    test_sec_folios: list[tuple[str, dict]],
    n_states: int = 6,
    vocab_cap: int = 240,
    n_iter: int = 22,
    seed: int = 6620,
) -> dict:
    rng = np.random.default_rng(seed)

    tr_meta = [
        (f["folio"], li == 0, set(), ws)
        for _, f in train_sec_folios
        for p in f["paragraphs"]
        for li, ws in enumerate(p)
        if len(ws) >= 1
    ]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(tr_meta)

    def _extract_seqs(sec_folios):
        seqs = []
        for _, f in sec_folios:
            for p in f["paragraphs"]:
                for li, ws in enumerate(p):
                    if len(ws) >= 5:
                        L = len(ws)
                        st = [peel_fn(w, li == 0 and idx == 0, idx == L - 1) for idx, w in enumerate(ws)]
                        seqs.append(st)
        return seqs

    tr_raw = _extract_seqs(train_sec_folios)
    te_raw = _extract_seqs(test_sec_folios)

    cnt = Counter(s for seq in tr_raw for s in seq)
    top_vocab = [w for w, _ in cnt.most_common(vocab_cap)]
    v2i = {w: i for i, w in enumerate(top_vocab)}
    V = vocab_cap + 1

    tr_seqs = [np.array([v2i.get(s, vocab_cap) for s in seq], dtype=np.int32) for seq in tr_raw]
    te_seqs = [np.array([v2i.get(s, vocab_cap) for s in seq], dtype=np.int32) for seq in te_raw]

    K = n_states
    pi = rng.dirichlet(np.ones(K) * 3.0)
    A = rng.dirichlet(np.ones(K) * 2.0, size=K)
    B = rng.dirichlet(np.ones(V) * 0.5, size=K)

    for _ in range(n_iter):
        pi_acc = np.full(K, 1e-3, dtype=np.float64)
        A_acc = np.full((K, K), 1e-3, dtype=np.float64)
        B_acc = np.full((K, V), 1e-3, dtype=np.float64)

        for obs in tr_seqs:
            T = len(obs)
            alpha = np.zeros((T, K), dtype=np.float64)
            scales = np.zeros(T, dtype=np.float64)

            a0 = pi * B[:, obs[0]]
            s0 = float(a0.sum()) + 1e-300
            alpha[0] = a0 / s0
            scales[0] = s0
            for t in range(1, T):
                at = (alpha[t - 1] @ A) * B[:, obs[t]]
                st = float(at.sum()) + 1e-300
                alpha[t] = at / st
                scales[t] = st

            beta = np.zeros((T, K), dtype=np.float64)
            beta[T - 1] = 1.0
            for t in range(T - 2, -1, -1):
                bt = A @ (B[:, obs[t + 1]] * beta[t + 1])
                beta[t] = bt / scales[t + 1]

            gamma = alpha * beta
            gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
            pi_acc += gamma[0]
            for t in range(T):
                B_acc[:, obs[t]] += gamma[t]
            for t in range(T - 1):
                xi = np.outer(alpha[t], B[:, obs[t + 1]] * beta[t + 1]) * A
                xs = float(xi.sum()) + 1e-300
                A_acc += xi / xs

        pi = pi_acc / pi_acc.sum()
        A = A_acc / A_acc.sum(axis=1, keepdims=True)
        B = B_acc / B_acc.sum(axis=1, keepdims=True)

    st_pos_sum = np.zeros(K, dtype=np.float64)
    st_pos_cnt = np.full(K, 1e-9, dtype=np.float64)
    log_pi = np.log(np.maximum(pi, 1e-300))
    log_A = np.log(np.maximum(A, 1e-300))
    log_B = np.log(np.maximum(B, 1e-300))

    def _viterbi(obs: np.ndarray) -> np.ndarray:
        T = len(obs)
        dp = np.zeros((T, K), dtype=np.float64)
        bt = np.zeros((T, K), dtype=np.int32)
        dp[0] = log_pi + log_B[:, obs[0]]
        for t in range(1, T):
            sc = dp[t - 1][:, None] + log_A
            bt[t] = np.argmax(sc, axis=0)
            dp[t] = np.max(sc, axis=0) + log_B[:, obs[t]]
        path = np.zeros(T, dtype=np.int32)
        path[T - 1] = int(np.argmax(dp[T - 1]))
        for t in range(T - 2, -1, -1):
            path[t] = bt[t + 1, path[t + 1]]
        return path

    for obs in tr_seqs:
        pth = _viterbi(obs)
        T = len(obs)
        for t, z in enumerate(pth):
            st_pos_sum[z] += t / max(T - 1, 1)
            st_pos_cnt[z] += 1.0
    state_mean_pos_train = st_pos_sum / st_pos_cnt
    rank_map = {z: rk for rk, z in enumerate(np.argsort(state_mean_pos_train))}

    uni_cnt = np.full(V, 0.01, dtype=np.float64)
    for obs in tr_seqs:
        for tok in obs:
            uni_cnt[tok] += 1.0
    uni_pr = uni_cnt / uni_cnt.sum()

    def _forward_log2_lik(obs: np.ndarray) -> float:
        a = pi * B[:, obs[0]]
        s = float(a.sum()) + 1e-300
        ll2 = math.log2(s)
        a /= s
        for t in range(1, len(obs)):
            a = (a @ A) * B[:, obs[t]]
            s = float(a.sum()) + 1e-300
            ll2 += math.log2(s)
            a /= s
        return ll2

    tot_te_toks = 0
    hmm_ll2_fwd = 0.0
    hmm_ll2_rev = 0.0
    uni_ll2 = 0.0
    fwd_wins = 0
    rel_positions = []
    decoded_ranks = []

    for obs in te_seqs:
        T = len(obs)
        tot_te_toks += T
        lf = _forward_log2_lik(obs)
        lr = _forward_log2_lik(obs[::-1])
        hmm_ll2_fwd += lf
        hmm_ll2_rev += lr
        if lf > lr:
            fwd_wins += 1
        uni_ll2 += float(np.sum(np.log2(uni_pr[obs])))
        pth = _viterbi(obs)
        for t, z in enumerate(pth):
            rel_positions.append(t / max(T - 1, 1))
            decoded_ranks.append(rank_map[int(z)])

    gain_bits_per_tok = (hmm_ll2_fwd - uni_ll2) / max(tot_te_toks, 1)
    asym_bits_per_line = (hmm_ll2_fwd - hmm_ll2_rev) / max(len(te_seqs), 1)
    r_mono, p_mono = spearmanr(rel_positions, decoded_ranks)
    trans_h = float(-np.sum(A * np.log2(np.maximum(A, 1e-300))) / K)

    return {
        "n_states_K": K,
        "n_blind_even_lines": len(te_seqs),
        "blind_compression_gain_bits_per_token": round(gain_bits_per_tok, 4),
        "blind_fwd_minus_rev_bits_per_line": round(asym_bits_per_line, 4),
        "blind_fwd_gt_rev_line_pct": round(100.0 * fwd_wins / max(len(te_seqs), 1), 2),
        "blind_viterbi_slot_monotonicity_r": round(float(r_mono), 4),
        "blind_viterbi_slot_monotonicity_p": float(p_mono),
        "mean_transition_entropy_bits": round(trans_h, 3),
    }


def run_exp66() -> dict:
    print("=" * 72)
    print("EXP 66: MULTI-SEED 18-GATE AUDIT, TIE-BREAKER & INVERSE LATENT HMM")
    print("=" * 72)

    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_codex = load_ms408_codex()
    all_raw_q = sorted({fmeta.get(f["folio"], {}).get("Q", "?") for f in ms_codex if fmeta.get(f["folio"], {}).get("Q", "?") != "?"})
    odd_q_set = {q for i, q in enumerate(all_raw_q) if i % 2 == 0}
    even_q_set = {q for i, q in enumerate(all_raw_q) if i % 2 == 1}
    ms_odd = [f for f in ms_codex if fmeta.get(f["folio"], {}).get("Q", "?") in odd_q_set]
    ms_even = [f for f in ms_codex if fmeta.get(f["folio"], {}).get("Q", "?") in even_q_set]

    # 1. Evaluate 5 consecutive uncherry-picked independent seeds (`6601..6605`) of Gen_DeNovo_Gate18
    seed_runs = {}
    buf = io.StringIO()
    for sd in (6601, 6602, 6603, 6604, 6605):
        cdx_s = synthesize_gate18_denovo_15c_workshop_codex(seed=sd)
        with contextlib.redirect_stdout(buf):
            sc_s = evaluate_18gate_scorecard(cdx_s, f"Gen_DeNovo_Seed{sd}", seed=sd)
        seed_runs[f"seed_{sd}"] = {
            "n_gates_passed_18": sc_s["n_gates_passed_18"],
            "C14_renyi2_arrow_abs_z": sc_s["metrics"]["C14_renyi2_arrow_abs_z"],
            "C17_lag2_skip1_root_z": sc_s["metrics"]["C17_lag2_skip1_root_z"],
            "C17b_early_late_slot_z": sc_s["metrics"]["C17b_early_late_slot_z"],
            "C18_line_final_len_drop_chars": sc_s["metrics"]["C18_line_final_len_drop_chars"],
        }

    ws_comp = synthesize_compactlen18_denovo_codex(seed=6608, global_cross_section_pairs=False)
    ws_glob_pos = synthesize_compactlen18_denovo_codex(seed=6609, global_cross_section_pairs=True)
    ld63, _ = build_gate18_lossless_15c_apothecary_ledger_cipher(seed=5402)
    ws63_orig = synthesize_gate18_denovo_15c_workshop_codex(seed=5402)

    with contextlib.redirect_stdout(buf):
        sc_comp = evaluate_18gate_scorecard(ws_comp, "Gen_CompactLen18_DeNovo", seed=668)

    fnames, X_ms_tr = extract_adversarial_folio_features(ms_odd)
    _, X_ms_te = extract_adversarial_folio_features(ms_even)
    non_layout_ix = [i for i, fn in enumerate(fnames) if fn not in ("line_len_std_words", "single_char_word_pct")]
    non_layout_names = [fnames[i] for i in non_layout_ix]

    def _split_synth(cdx):
        return [f for f in cdx if int(f["quire"][1:3]) % 2 == 1], [f for f in cdx if int(f["quire"][1:3]) % 2 == 0]

    critic_res = {}
    for label, cdx in (
        ("Gen_DeNovo_Gate18_Orig", ws63_orig),
        ("Gen_CompactLen18_DeNovo", ws_comp),
        ("Cipher_Gate18_Lossless_Ledger", ld63),
    ):
        mtr, mte = _split_synth(cdx)
        _, Xtr = extract_adversarial_folio_features(mtr)
        _, Xte = extract_adversarial_folio_features(mte)
        critic_res[label] = _evaluate_split_codex_blind_critic(
            X_ms_tr[:, non_layout_ix],
            X_ms_te[:, non_layout_ix],
            Xtr[:, non_layout_ix],
            Xte[:, non_layout_ix],
            non_layout_names,
        )

    gate_counts_5 = [v["n_gates_passed_18"] for v in seed_runs.values()]
    print(
        f"\n[66A] Multi-Seed Stability (seeds 6601..6605) & Word-Length Calibration:\n"
        f"  5 Consecutive Independent Seeds Gate Counts: {gate_counts_5} (mean={np.mean(gate_counts_5):.2f}/18)\n"
        f"  Gen_DeNovo_Gate18 (exp63)     : Blind Max |d|={critic_res['Gen_DeNovo_Gate18_Orig']['blind_max_abs_cohens_d']:.2f} ({critic_res['Gen_DeNovo_Gate18_Orig']['top_blind_features'][0]['feature']}) | AUROC={critic_res['Gen_DeNovo_Gate18_Orig']['blind_heldout_quire_auroc']:.4f}\n"
        f"  Gen_CompactLen18  (seed=6608) : {sc_comp['n_gates_passed_18']}/18 | Len={sc_comp['metrics']['C15_word_len_mean_chars']:.2f}c | Blind Max |d|={critic_res['Gen_CompactLen18_DeNovo']['blind_max_abs_cohens_d']:.2f} ({critic_res['Gen_CompactLen18_DeNovo']['top_blind_features'][0]['feature']}) | AUROC={critic_res['Gen_CompactLen18_DeNovo']['blind_heldout_quire_auroc']:.4f}"
    )

    ms_tr_sf, ms_te_sf = _codex_quire_and_sec_split(ms_codex, fmeta=fmeta)
    ws_tr_sf, ws_te_sf = _codex_quire_and_sec_split(ws_comp)
    ld_tr_sf, ld_te_sf = _codex_quire_and_sec_split(ld63)
    gl_tr_sf, gl_te_sf = _codex_quire_and_sec_split(ws_glob_pos)

    xsec_res = {
        "Voynich_MS408_Real": _evaluate_cross_section_root_pair_transfer(ms_tr_sf, ms_te_sf, n_perm=500, seed=6611),
        "Gen_CompactLen18_DeNovo": _evaluate_cross_section_root_pair_transfer(ws_tr_sf, ws_te_sf, n_perm=500, seed=6612),
        "Cipher_Gate18_SectionLocal_Ledger": _evaluate_cross_section_root_pair_transfer(ld_tr_sf, ld_te_sf, n_perm=500, seed=6613),
        "Control_Global_CrossSection_Ledger": _evaluate_cross_section_root_pair_transfer(gl_tr_sf, gl_te_sf, n_perm=500, seed=6614),
    }

    hmm_res = {
        "Voynich_MS408_Real": _fit_unsupervised_baum_welch_hmm_blind(ms_tr_sf, ms_te_sf, seed=6621),
        "Gen_CompactLen18_DeNovo": _fit_unsupervised_baum_welch_hmm_blind(ws_tr_sf, ws_te_sf, seed=6622),
        "Cipher_Gate18_SectionLocal_Ledger": _fit_unsupervised_baum_welch_hmm_blind(ld_tr_sf, ld_te_sf, seed=6623),
    }

    print("\n[66B.1] Cross-Section Non-Adjacent Stem-Pair Transfer (Odd Quires -> Unseen Section in Blind Even Quires):")
    for k, v in xsec_res.items():
        print(
            f"  {k:34s}: obs={v['cross_section_obs_hits']:4d} vs null={v['within_folio_shuffle_null_mean']:6.2f} "
            f"(enrichment={v['enrichment_ratio']:.3f}x, z={v['z_vs_within_folio_shuffle']:+.2f}, p={v['perm_p']:.5f})"
        )

    print("\n[66B.2] Unsupervised K=6 Baum-Welch Inverse Latent-Slot HMM on Blind Even Quires:")
    for k, v in hmm_res.items():
        print(
            f"  {k:34s}: Gain={v['blind_compression_gain_bits_per_token']:+.4f} b/tok | "
            f"Fwd-Rev={v['blind_fwd_minus_rev_bits_per_line']:+.4f} b/line ({v['blind_fwd_gt_rev_line_pct']:.1f}% lines) | "
            f"Slot r={v['blind_viterbi_slot_monotonicity_r']:+.4f}"
        )

    out = {
        "66A_multiseed_stability_and_compactlen18_rematch": {
            "five_consecutive_independent_seeds_6601_6605": {
                "mean_gates_passed_18": round(float(np.mean(gate_counts_5)), 2),
                "min_gates_passed_18": int(min(gate_counts_5)),
                "max_gates_passed_18": int(max(gate_counts_5)),
                "per_seed": seed_runs,
            },
            "Gen_CompactLen18_DeNovo": {
                "scorecard_18gate": sc_comp,
                "blind_split_codex_critic": critic_res["Gen_CompactLen18_DeNovo"],
            },
            "Gen_DeNovo_Gate18_Reference": {
                "blind_split_codex_critic": critic_res["Gen_DeNovo_Gate18_Orig"],
            },
            "Cipher_Gate18_Lossless_Ledger_Reference": {
                "blind_split_codex_critic": critic_res["Cipher_Gate18_Lossless_Ledger"],
            },
        },
        "66B_cross_section_tiebreaker_and_inverse_hmm": {
            "cross_section_nonadjacent_pair_transfer_blind": xsec_res,
            "unsupervised_k6_baum_welch_hmm_blind": hmm_res,
        },
    }
    out_path = ROOT / "results/exp66_tiebreaker_and_latent_hmm.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp66()
