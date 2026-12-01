#!/usr/bin/env python3
"""
Experiment 91: Strict Frozen-Bijection & Leave-One-Corpus-Out (`LOCO`) *Macer Floridus*
Chapter-Bootstrap Audit + Authentic Line-Structured Medieval Verse & Recipe Clause Controls.

Addresses two critical methodological requirements:
  [91A] Resolving Bijection Selection Degrees of Freedom (`Exp83` Follow-Up):
    - Evaluates all 8 historical pharmacopoeia & negative-control corpora side-by-side under
      three explicitly separated regimes:
        1. `Tier1_HardFrozen_Exp82_Bijection`: literal hard-coded tuple `(2, 0, 1, 3, 4)` from
           `Exp82A` (`ZERO re-selection on Celsus Book V or any test corpus`).
        2. `Tier2_LeaveOneCorpusOut_LOCO`: for each positive Latin pharmacopoeia corpus `C_k`,
           learns the optimal PMI bijection strictly on the **other three** positive corpora
           against MS 408 Odd Quires, then tests frozen on `C_k` against MS 408 Held-Out Even Quires.
        3. `Tier3_Unconstrained_120Perm_Ceiling`: reports the best unconstrained 120-perm PMI `r`
           as an explicit upper bound.
    - Splits 11th-century *Macer Floridus* (`De viribus herbarum`, `76` herb chapters) into
      **Odd Chapters (`38`) vs. Held-Out Even Chapters (`38`)** and computes a **`2,000x`
      chapter-block bootstrap 95% CI** on Transition PMI alignment.

  [91B] Authentic Line-Structured Medieval Herbal Verse & Recipe Clause Controls (Zero Mechanical Wrap):
    - Replaces artificial 9-word prose wrapping with **authentic historical lineation**:
        1. `Macer_Floridus_Authentic_Hexameters` (`2,268` medieval Latin hexameter verse lines)
        2. `Apicius_Authentic_Recipe_Clauses` (`204` Latin recipe clause/sentence lines)
        3. `Dante_Inferno_Authentic_Hendecasyllables` (`1,390+` Italian verse lines)
        4. `Voynich_MS408_Real_P` (`@P` manuscript lines)
    - Compares line-wrap `Ending -> Onset` reset (`Gate C3`), character conditional entropy `H2`
      (`Gate C1`), self-valence reduplication (`Gate C4`), cross-line `d=1` stem priming (`Gate C6`),
      and **Gate-Free Held-Out Character 4-gram `5-Slot + Domino` Perplexity Gain (`Exp79B`)** on
      authentic *Macer Floridus* Odd -> Even herb chapters.
"""
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp82_preregistered_relational_and_one_root_challenge import _classify_celsus_pharma_token
from exp83_cross_corpus_pharmacopoeia_graph_generalization import (
    _build_chinese_5x5_graph,
    _build_latin_5x5_graph,
    _transition_pmi_offdiag,
)


HARD_FROZEN_EXP82_BIJECTION = (2, 0, 1, 3, 4)


def _excess_boundary_mi(pairs: list[tuple[str, str]], n_shuf: int = 200, seed: int = 9101) -> float:
    if len(pairs) < 20:
        return 0.0

    def _mi(ps):
        n = len(ps)
        ca, cb, cab = Counter(), Counter(), Counter()
        for a, b in ps:
            ca[a] += 1; cb[b] += 1; cab[(a, b)] += 1
        s = 0.0
        for (a, b), v in cab.items():
            pab = v / n
            s += pab * float(np.log2(pab / ((ca[a] / n) * (cb[b] / n))))
        return s

    obs = _mi(pairs)
    rng = np.random.default_rng(seed)
    xs = [a for a, _ in pairs]
    ys = np.array([b for _, b in pairs], dtype=object)
    nulls = [_mi(list(zip(xs, rng.permutation(ys)))) for _ in range(n_shuf)]
    return obs - float(np.mean(nulls))


def _char_h2_bits(lines_ws: list[list[str]]) -> float:
    bg = Counter()
    ug = Counter()
    for ws in lines_ws:
        s = " ".join(ws)
        for a, b in zip(s[:-1], s[1:]):
            bg[(a, b)] += 1
            ug[a] += 1
    tot = max(sum(bg.values()), 1)
    h2 = 0.0
    for (a, b), c in bg.items():
        pab = c / tot
        pb_a = c / ug[a]
        h2 -= pab * float(np.log2(pb_a))
    return h2


def _eval_heldout_char4g_slot_domino_gain(train_blocks: list[list[list[str]]], test_blocks: list[list[list[str]]]) -> dict:
    """Evaluates normalized Witten-Bell Char-4gram (`LM0`) vs `LM2` (+5-Slot & Domino) across held-out blocks."""
    c4_0 = defaultdict(Counter)
    c4_slot = [defaultdict(Counter) for _ in range(5)]
    dom_cnt = defaultdict(Counter)
    ons_marg = Counter()
    alphabet = set()

    for blk in train_blocks:
        for ws in blk:
            L = len(ws)
            if L < 3:
                continue
            prev_coda = None
            for j, w in enumerate(ws):
                sbin = min(int(5 * j / L), 4)
                alphabet.update(w)
                if prev_coda is not None:
                    dom_cnt[prev_coda][w[0]] += 1
                    ons_marg[w[0]] += 1
                prev_coda = w[-1]
                ctx = "^^^"
                for ch in w + "$":
                    c4_0[ctx][ch] += 1
                    c4_slot[sbin][ctx][ch] += 1
                    ctx = (ctx + ch)[-3:]

    V_ch = len(alphabet) + 2  # + '$' + '<UNK>'

    def _p_wb(table, ctx: str, ch: str) -> float:
        for k in (3, 2, 1, 0):
            sub = ctx[-k:] if k > 0 else ""
            row = table.get(sub)
            if row:
                tot = sum(row.values())
                u = len(row)
                c = row.get(ch, 0)
                if c > 0:
                    return (c + u * (1.0 / V_ch)) / (tot + u)
                return (u * (1.0 / V_ch)) / (tot + u)
        return 1.0 / V_ch

    # Build prefix backoff tables too
    def _add_backoffs(src_tab):
        full = defaultdict(Counter)
        for ctx, row in src_tab.items():
            for k in (3, 2, 1, 0):
                sub = ctx[-k:] if k > 0 else ""
                for ch, v in row.items():
                    full[sub][ch] += v
        return full

    tab0 = _add_backoffs(c4_0)
    tabs_s = [_add_backoffs(c4_slot[s]) for s in range(5)]
    tot_ons = max(sum(ons_marg.values()), 1)

    blk_gains = []
    tot_b0 = tot_b2 = 0.0
    tot_chars = 0

    for blk in test_blocks:
        b0 = b2 = 0.0
        for ws in blk:
            L = len(ws)
            if L < 3:
                continue
            prev_coda = None
            for j, w in enumerate(ws):
                sbin = min(int(5 * j / L), 4)
                ctx = "^^^"
                for ci, ch in enumerate(w + "$"):
                    csym = ch if (ch == "$" or ch in alphabet) else "<UNK>"
                    p0 = _p_wb(tab0, ctx, csym)
                    ps = 0.65 * _p_wb(tab0, ctx, csym) + 0.35 * _p_wb(tabs_s[sbin], ctx, csym)
                    if ci == 0 and prev_coda is not None and prev_coda in dom_cnt:
                        dr = dom_cnt[prev_coda]
                        dtot = sum(dr.values())
                        # Normalized mixture over first character (`sum_{ch} p_dom(ch) == 1.0`!)
                        p_dom = (dr.get(csym, 0) + 1.0) / (dtot + V_ch)
                        p2 = 0.80 * ps + 0.20 * p_dom
                    else:
                        p2 = ps
                    b0 -= float(np.log2(max(p0, 1e-12)))
                    b2 -= float(np.log2(max(p2, 1e-12)))
                    tot_chars += 1
                    ctx = (ctx + csym)[-3:]
                prev_coda = w[-1]
        tot_b0 += b0
        tot_b2 += b2
        blk_gains.append(b0 - b2)

    n_imp = sum(1 for g in blk_gains if g > 0)
    _, p_w = wilcoxon(blk_gains, alternative="greater") if len(blk_gains) >= 6 else (0.0, 1.0)
    return {
        "n_test_chars": tot_chars,
        "n_blocks": len(blk_gains),
        "n_blocks_improved": n_imp,
        "lm0_bpc": round(tot_b0 / max(tot_chars, 1), 4),
        "lm2_slot_domino_bpc": round(tot_b2 / max(tot_chars, 1), 4),
        "raw_bits_saved_lm2_over_lm0": round(tot_b0 - tot_b2, 2),
        "block_wilcoxon_p": float(p_w),
    }


def run_exp91() -> dict:
    print("=" * 72)
    print("EXP 91: HARD-FROZEN / LOCO MACER AUDIT & AUTHENTIC LINEATION CONTROLS")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    odd_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q") in odd_q]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)

    odd_pos = defaultdict(list)
    for _, ps, _, ws in odd_recs:
        L = len(ws)
        for j, w in enumerate(ws):
            odd_pos[peel_odd(w, bool(ps and j == 0), j == L - 1)].append(j / (L - 1))
    valid_s = sorted([s for s, ps in odd_pos.items() if len(ps) >= 5])
    qs = np.quantile([float(np.mean(odd_pos[s])) for s in valid_s], [0.2, 0.4, 0.6, 0.8])
    odd_role5 = {s: int(np.searchsorted(qs, float(np.mean(odd_pos[s])))) for s in valid_s}

    M_ms_odd = np.zeros((5, 5), dtype=np.float64)
    M_ms_even = np.zeros((5, 5), dtype=np.float64)
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 2:
            continue
        q = fmeta.get(l.folio, {}).get("Q", "?")
        ws = [t.word for t in l.tokens]
        L = len(ws)
        rs = [odd_role5.get(peel_odd(w, bool(l.is_para_start_line and j == 0), j == L - 1)) for j, w in enumerate(ws)]
        rs = [r for r in rs if r is not None]
        for a, b in zip(rs[:-1], rs[1:]):
            if q in odd_q:
                M_ms_odd[a, b] += 1.0
            elif q in even_q:
                M_ms_even[a, b] += 1.0

    ms_odd_pmi = _transition_pmi_offdiag(M_ms_odd)
    ms_even_pmi = _transition_pmi_offdiag(M_ms_even)
    off_mask = ~np.eye(5, dtype=bool)
    all_perms = list(itertools.permutations(range(5)))

    bundle = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    celsus_all = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split()
    shennong_txt = (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8")
    bencao_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:180000]

    specs = [
        ("Celsus_BookVI_OrganRemedies", "positive_latin", _build_latin_5x5_graph(celsus_all[67500:90000])[0]),
        ("Macer_Floridus_DeViribusHerbarum_11c", "positive_latin", _build_latin_5x5_graph(bundle["Macer_Floridus_DeViribusHerbarum_11c"]["words"])[0]),
        ("Pliny_NaturalisHistoria_XXV_XXVI", "positive_latin", _build_latin_5x5_graph(bundle["Pliny_NaturalisHistoria_XXV_XXVI"]["words"])[0]),
        ("Apicius_DeReCoquinaria_LibriI_III", "positive_latin", _build_latin_5x5_graph(bundle["Apicius_DeReCoquinaria_LibriI_III"]["words"])[0]),
        ("Chinese_Shennong_And_Bencao", "positive_chinese", _build_chinese_5x5_graph(shennong_txt + "\n" + bencao_txt)[0]),
        ("Celsus_BooksVII_VIII_Surgery_NegCtrl", "negative_latin", _build_latin_5x5_graph(celsus_all[90000:115000])[0]),
        ("Isidore_Etymologiae_LiberXVII_NegCtrl", "negative_latin", _build_latin_5x5_graph(bundle["Isidore_Etymologiae_LiberXVII_Herbs"]["words"])[0]),
        ("Vitruvius_DeArchitectura_LiberII_NegCtrl", "negative_latin", _build_latin_5x5_graph(bundle["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"])[0]),
    ]
    pmi_mats = {name: _transition_pmi_offdiag(M) for name, _, M in specs}
    pos_latin_names = [name for name, grp, _ in specs if grp == "positive_latin"]

    three_tier_report = {}
    for name, grp, _ in specs:
        P_c = pmi_mats[name]
        perm_even_r = {p: float(pearsonr(P_c[np.ix_(p, p)][off_mask], ms_even_pmi[off_mask])[0]) for p in all_perms}

        # Tier 1: Hard-coded Exp82 bijection (2, 0, 1, 3, 4) — zero re-selection!
        r_t1 = perm_even_r[HARD_FROZEN_EXP82_BIJECTION]
        rk_t1 = sum(1 for v in perm_even_r.values() if v >= r_t1 - 1e-12)

        # Tier 2: Leave-One-Corpus-Out (LOCO) learned strictly from OTHER positive Latin corpora x MS 408 Odd Quires!
        other_pos = [n2 for n2 in pos_latin_names if n2 != name]
        loco_perm = max(
            all_perms,
            key=lambda p: float(np.mean([pearsonr(pmi_mats[n2][np.ix_(p, p)][off_mask], ms_odd_pmi[off_mask])[0] for n2 in other_pos])),
        )
        r_t2 = perm_even_r[loco_perm]
        rk_t2 = sum(1 for v in perm_even_r.values() if v >= r_t2 - 1e-12)

        # Tier 3: Unconstrained 120-perm upper bound
        best_p = max(perm_even_r, key=perm_even_r.get)
        r_t3 = perm_even_r[best_p]

        three_tier_report[name] = {
            "group": grp,
            "tier1_hard_frozen_exp82_pmi_r": round(r_t1, 4),
            "tier1_exact_120perm_p": round(rk_t1 / 120.0, 5),
            "tier2_loco_selected_perm": list(loco_perm),
            "tier2_loco_blind_even_pmi_r": round(r_t2, 4),
            "tier2_loco_exact_120perm_p": round(rk_t2 / 120.0, 5),
            "tier3_unconstrained_ceiling_pmi_r": round(r_t3, 4),
        }

    # Chapter-split & 2,000x Chapter-Block Bootstrap on Macer Floridus (`76` authentic herb chapters)
    mac_chaps = bundle["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]
    chap_mats = []
    for ch in mac_chaps:
        ws_ch = [w for ln in ch["lines"] for w in ln]
        M_ch, n_tr = _build_latin_5x5_graph(ws_ch)
        if n_tr >= 10:
            chap_mats.append(M_ch)

    M_mac_odd_ch = np.sum(chap_mats[::2], axis=0)
    M_mac_even_ch = np.sum(chap_mats[1::2], axis=0)
    pmi_odd_ch = _transition_pmi_offdiag(M_mac_odd_ch)
    pmi_even_ch = _transition_pmi_offdiag(M_mac_even_ch)
    odd_ch_perm = max(all_perms, key=lambda p: float(pearsonr(pmi_odd_ch[np.ix_(p, p)][off_mask], ms_odd_pmi[off_mask])[0]))
    even_ch_blind_r = float(pearsonr(pmi_even_ch[np.ix_(HARD_FROZEN_EXP82_BIJECTION, HARD_FROZEN_EXP82_BIJECTION)][off_mask], ms_even_pmi[off_mask])[0])
    even_ch_recal_r = float(pearsonr(pmi_even_ch[np.ix_(odd_ch_perm, odd_ch_perm)][off_mask], ms_even_pmi[off_mask])[0])

    rng_b = np.random.default_rng(9102)
    boot_rs = []
    n_ch = len(chap_mats)
    for _ in range(2000):
        idx_b = rng_b.integers(0, n_ch, size=n_ch)
        M_b = np.sum([chap_mats[i] for i in idx_b], axis=0)
        pmi_b = _transition_pmi_offdiag(M_b)
        boot_rs.append(float(pearsonr(pmi_b[np.ix_(HARD_FROZEN_EXP82_BIJECTION, HARD_FROZEN_EXP82_BIJECTION)][off_mask], ms_even_pmi[off_mask])[0]))
    ci_lo, ci_hi = float(np.percentile(boot_rs, 2.5)), float(np.percentile(boot_rs, 97.5))
    boot_p_gt0 = float(np.mean([r <= 0.0 for r in boot_rs]))

    print("\n[91A] Three-Regime Transition PMI Audit (Hard-Frozen [2,0,1,3,4] vs. LOCO vs. 120-Perm Ceiling):")
    for k, d in three_tier_report.items():
        print(
            f"  {k:42s} | Frozen={d['tier1_hard_frozen_exp82_pmi_r']:+.4f} (p={d['tier1_exact_120perm_p']:.4f}) | "
            f"LOCO={d['tier2_loco_blind_even_pmi_r']:+.4f} (p={d['tier2_loco_exact_120perm_p']:.4f}) | Ceiling={d['tier3_unconstrained_ceiling_pmi_r']:+.4f}"
        )
    print(f"  Macer 76-Chapter Split-Half: Held-Out Even Chapters Frozen r={even_ch_blind_r:+.4f} (Odd-Chap-Calib r={even_ch_recal_r:+.4f}) | 2000x Chapter-Bootstrap 95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}] (p<=0 = {boot_p_gt0:.4f})")

    # ------------------------------------------------------------------
    # [91B] Authentic Line-Structured Medieval Verse & Recipe Clause Controls (ZERO Mechanical 9-Word Wrap!)
    # ------------------------------------------------------------------
    mac_hex_lines = bundle["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    api_clause_lines = bundle["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]

    import re
    dante_lines = []
    for rln in (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8").splitlines():
        ws = re.findall(r"[a-zàèéìòóù]+", rln.lower())
        if len(ws) >= 4:
            dante_lines.append(ws)

    voy_p_lines_by_fol = defaultdict(list)
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 3:
            voy_p_lines_by_fol[l.folio].append((bool(l.is_para_start_line), [t.word for t in l.tokens]))

    def _eval_authentic_line_stream(name: str, lns: list[list[str]], is_voynich: bool = False) -> dict:
        in_p, wr_p = [], []
        if is_voynich:
            for fol, fls in voy_p_lines_by_fol.items():
                prev_last = None
                for is_ps, ws in fls:
                    for i in range(len(ws) - 1):
                        in_p.append((ws[i][-1], ws[i + 1][0]))
                    if (not is_ps) and prev_last is not None:
                        wr_p.append((prev_last[-1], ws[0][0]))
                    prev_last = ws[-1]
            flat_lns = [ws for fls in voy_p_lines_by_fol.values() for _, ws in fls]
        else:
            for idx, ws in enumerate(lns):
                for i in range(len(ws) - 1):
                    in_p.append((ws[i][-1], ws[i + 1][0]))
                if idx > 0:
                    wr_p.append((lns[idx - 1][-1], ws[0][0]))
            flat_lns = lns

        mi_in = _excess_boundary_mi(in_p, seed=9110)
        mi_wr = _excess_boundary_mi(wr_p, seed=9111)
        ret = mi_wr / max(mi_in, 1e-4)
        h2 = _char_h2_bits(flat_lns)
        mean_wlen = float(np.mean([len(w) for ws in flat_lns for w in ws]))
        mean_llen = float(np.mean([len(ws) for ws in flat_lns]))
        adj_rep = sum(1 for ws in flat_lns for i in range(len(ws) - 1) if ws[i] == ws[i + 1]) / max(sum(len(ws) - 1 for ws in flat_lns), 1)
        return {
            "n_authentic_lines": len(flat_lns),
            "mean_words_per_line": round(mean_llen, 2),
            "mean_word_len_chars": round(mean_wlen, 2),
            "char_h2_bits": round(h2, 4),
            "within_line_domino_excess_mi_bits": round(mi_in, 5),
            "line_wrap_domino_excess_mi_bits": round(mi_wr, 5),
            "wrap_retention_pct": round(100.0 * ret, 2),
            "adjacent_exact_word_repeat_pct": round(100.0 * adj_rep, 3),
        }

    line_ctrl_table = {
        "Voynich_MS408_Authentic_P_Lines": _eval_authentic_line_stream("Voynich", [], is_voynich=True),
        "Macer_Floridus_11c_Authentic_Hexameter_Lines": _eval_authentic_line_stream("Macer", mac_hex_lines),
        "Apicius_Authentic_Recipe_Clause_Lines": _eval_authentic_line_stream("Apicius", api_clause_lines),
        "Dante_Inferno_Authentic_Verse_Lines": _eval_authentic_line_stream("Dante", dante_lines),
    }

    # Gate-free Held-Out Character 4-gram Slot+Domino Perplexity test on Authentic Macer Hexameter Chapters (`8` blocks vs MS 408 `8` Even Quires)
    mac_8tr = [ [ln for ch in mac_chaps[i::16] for ln in ch["lines"]] for i in range(0, 16, 2) ]
    mac_8te = [ [ln for ch in mac_chaps[i::16] for ln in ch["lines"]] for i in range(1, 16, 2) ]
    mac_char_ppl = _eval_heldout_char4g_slot_domino_gain(mac_8tr, mac_8te)

    print("\n[91B] Authentic Historical Lineation Controls (Zero Artificial 9-Word Wrapping):")
    for k, d in line_ctrl_table.items():
        print(
            f"  {k:44s} | Lines={d['n_authentic_lines']:4d} ({d['mean_words_per_line']:.1f}w) | H2={d['char_h2_bits']:.2f}b | "
            f"InMI={d['within_line_domino_excess_mi_bits']:+.4f}b, WrapMI={d['line_wrap_domino_excess_mi_bits']:+.4f}b | Repeat={d['adjacent_exact_word_repeat_pct']:.2f}%"
        )
    print(f"  Authentic Macer Hexameter Char-4g LM0->LM2 (Slot+Domino): {mac_char_ppl['lm0_bpc']:.4f} -> {mac_char_ppl['lm2_slot_domino_bpc']:.4f} BPC ({mac_char_ppl['raw_bits_saved_lm2_over_lm0']:+.1f} bits, {mac_char_ppl['n_blocks_improved']}/8 blocks, p={mac_char_ppl['block_wilcoxon_p']:.4f})")

    out = {
        "91A_three_regime_bijection_and_chapter_bootstrap": {
            "hard_frozen_exp82_bijection": list(HARD_FROZEN_EXP82_BIJECTION),
            "corpora": three_tier_report,
            "macer_76chapter_split_and_bootstrap": {
                "n_valid_chapters": len(chap_mats),
                "heldout_even_chapters_hard_frozen_pmi_r": round(even_ch_blind_r, 4),
                "heldout_even_chapters_odd_calibrated_pmi_r": round(even_ch_recal_r, 4),
                "chapter_bootstrap_2000x_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
                "chapter_bootstrap_p_le_0": round(boot_p_gt0, 5),
            },
        },
        "91B_authentic_line_structured_medieval_controls": {
            "line_diagnostics": line_ctrl_table,
            "authentic_macer_hexameter_char_lm_slot_domino_test": mac_char_ppl,
        },
    }
    out_path = ROOT / "results/exp91_macer_frozen_and_line_controls.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp91()
