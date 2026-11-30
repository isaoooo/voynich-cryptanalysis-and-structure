#!/usr/bin/env python3
"""
Experiment 62: Medieval Formulaic 1-Line Pharmacopoeia, Medical Abjad & Cappelli Heavy-Abbreviation
Controls on the 17-Gate Benchmark + Strict Leave-One-Quire-Out (`LOQO`) Group CV (`AI4` #1–#2, `AI1` Exp63).

Directly addresses two core academic referee critiques (`AI4` & `AI1`):
  62A. **Realistic Unencrypted Medieval Genre & Orthographic Controls on All `17` Gates**:
       Sequential literary prose (`Celsus De Medicina`, `2 / 14` gates) lacks line-by-line
       recipe formatting, consonant-skeleton (`abjad`) compression, and medieval scribal
       contractions. Using the real medical vocabulary of `data/corpora_compact/celsus_latin_words.txt`,
       we construct three `128`-folio (`8`-quire, `4`-register) control codices and evaluate each on
       the complete `17`-Gate + `Maha_14D` benchmark:
         1. `Control_Medieval_1Line_Latin_Pharmacopoeia`: 4-register medical Latin reorganized into
            1-line-per-entry formulaic herbal/recipe clauses (`[Header] [Herb/Part] [Prep] [Measure] [Vehicle]`).
         2. `Control_Consonant_Abjad_Medical_Text`: Semitic-style consonant-skeleton (`abjad`)
            rendering of 4-register medical text with proclitic `b-/l-/k-/w-` prefixes (`~4.8c` words).
         3. `Control_Cappelli_Abbreviated_Pharmacopoeia`: Combines 1-line-per-entry 4-register
            recipe slots WITH Cappelli-style medieval Latin suspension and contraction rules
            (`-us/-um/-ur/-is` truncations, `p/q/c` compendia, abbreviated `dr/unc` measures -> `~4.8c`).

  62B. **Strict Leave-One-Quire-Out (`LOQO`) Group Cross-Validation of `exp57`'s Predictive Stack**:
       Eliminates all same-quire and conjoint-sheet proximity from training by holding out each of
       MS 408's `16` `@P` quires (`100%` of the quire's folios and bifolios) one at a time, fitting
       both the stem peeler and factored generative stack (`M0 -> M1 -> M2 -> M3 -> M4`) strictly
       on the remaining `15` quires, and testing significance via **quire-level paired Wilcoxon**
       (`n = 16` independent quires).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)
from exp41_thirteen_gate_manual_model_showdown import load_ms408_codex
from exp54_compact_17gate_adversarial_rematch import evaluate_17gate_scorecard
from exp57_heldout_folio_joint_prediction import _fit_char3g_lm


def _load_celsus_medical_vocab() -> list[str]:
    raw = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="replace")
    ws = [re.sub(r"[^a-z]", "", w.lower()) for w in raw.split()]
    return [w for w in ws if len(w) >= 2]


def _abbreviate_cappelli(w: str) -> str:
    """Applies standard medieval Latin suspension/contraction rules (Cappelli 1899) into ~4.6c forms."""
    if len(w) <= 3:
        return w
    s = w
    for pre, rep in (("prae", "p"), ("pro", "p"), ("per", "p"), ("quod", "qd"), ("quam", "qm"), ("contra", "ct"), ("super", "sp"), ("inter", "it")):
        if s.startswith(pre) and len(s) > len(pre) + 1:
            s = rep + s[len(pre):]
            break
    for suf, rep in (("orum", "or"), ("arum", "ar"), ("ibus", "ib"), ("tionem", "tm"), ("tione", "tn"), ("untur", "nt"), ("atur", "tr"), ("us", "s"), ("um", "m"), ("is", "s"), ("es", "s"), ("em", "m"), ("er", "r")):
        if s.endswith(suf) and len(s) > len(suf) + 2:
            s = s[:-len(suf)] + rep
            break
    # Drop medial unstressed vowels in words still > 6 chars (standard scribal contraction)
    if len(s) > 6:
        mid = re.sub(r"[aeiou]", "", s[2:-2])
        s = s[:2] + mid[:3] + s[-2:]
    return s


def _to_abjad_proclitic(w: str, rng: np.random.Generator) -> str:
    """Semitic-style consonant skeleton (`initial carrier + consonants + proclitic b/l/w/k/m`)."""
    cons = re.sub(r"[aeiouy]", "", w[1:])
    head = "a" if w[0] in "aeiouy" else w[0]
    skel = (head + cons)[:4]
    if len(skel) < 2:
        skel = w[:2]
    if rng.random() < 0.42:
        proc = ("b", "l", "w", "k", "m")[int(rng.integers(0, 5))]
        skel = proc + skel
    return skel


def _build_historical_control_codices(seed: int = 6201) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    celsus = _load_celsus_medical_vocab()
    # Partition Celsus sequential books into 4 topical medical/botanical/surgical registers
    chunk = len(celsus) // 4
    reg_chunks = [celsus[i * chunk:(i + 1) * chunk] for i in range(4)]

    headers_p0 = ["recipe", "item", "contra", "herba", "decoctio", "emplastrum", "unguentum", "potio", "ad", "postea", "tunc", "simul"]
    preps_s2 = ["coque", "tere", "misce", "adde", "pone", "bibat", "dato", "inunge", "lava", "contunde", "solve", "cola"]
    preps_part = ["in", "ex", "ad", "cum", "per", "vel", "et", "aut"]
    meas_s3 = ["drachmas", "uncias", "sextarios", "cyathos", "manipulos", "obolos", "partes", "pondus", "tantundem", "modicum"]
    veh_s4 = ["aquam", "melle", "vino", "oleo", "aceto", "lacte", "decocto", "succo", "pulvere", "radicem", "folia", "semen"]

    reg_nouns = []
    reg_adjs = []
    for rc in reg_chunks:
        cnt = Counter(w for w in rc if len(w) >= 4)
        top_w = [w for w, _ in cnt.most_common(260)]
        nouns = [w for w in top_w if w.endswith(("a", "ae", "is", "i", "o", "um", "us", "em", "en"))][:120]
        adjs = [w for w in top_w if w not in nouns][:120]
        if len(nouns) < 40:
            nouns = top_w[:90]
        if len(adjs) < 40:
            adjs = top_w[90:180]
        reg_nouns.append(nouns)
        reg_adjs.append(adjs)

    def _package_quire_codex(mode: str) -> list[dict]:
        codex = []
        for q in range(1, 9):
            sec_id = (q - 1) // 2
            cur_lang = "A" if sec_id in (0, 1) else "B"
            nouns = reg_nouns[sec_id]
            adjs = reg_adjs[sec_id]
            raw_stream = reg_chunks[sec_id]
            stream_ptr = 0

            n_w = np.array([1.0 / ((i + 2.0) ** 0.85) for i in range(len(nouns))])
            n_w /= n_w.sum()
            a_w = np.array([1.0 / ((i + 2.0) ** 0.85) for i in range(len(adjs))])
            a_w /= a_w.sum()

            sheet_sides = {}
            for b in range(1, 5):
                # Slight sheet-topic subset within the register (realistic exemplar subsection)
                sub_nouns = nouns[(b - 1) * 8: (b - 1) * 8 + 75]
                sn_w = n_w[:len(sub_nouns)] / n_w[:len(sub_nouns)].sum()
                sides_4 = []
                for _ in range(4):
                    paras = []
                    for _ in range(3):
                        p_lines = []
                        for li in range(8):
                            if mode == "abjad_continuous":
                                L = 9
                                ws_raw = raw_stream[stream_ptr: stream_ptr + L]
                                stream_ptr = (stream_ptr + L) % max(len(raw_stream) - L - 1, 1)
                                ws = [_to_abjad_proclitic(w, rng) for w in ws_raw]
                            else:
                                # Authentic 1-line-per-clause formulaic medieval recipe line (`8–10` words)
                                h_w = headers_p0[int(rng.integers(0, len(headers_p0)))] if li == 0 else preps_part[int(rng.integers(0, len(preps_part)))]
                                ing1 = sub_nouns[int(rng.choice(len(sub_nouns), p=sn_w))]
                                qual1 = adjs[int(rng.choice(len(adjs), p=a_w))]
                                prep = preps_s2[int(rng.integers(0, len(preps_s2)))]
                                conn = preps_part[int(rng.integers(0, len(preps_part)))]
                                ing2 = sub_nouns[int(rng.choice(len(sub_nouns), p=sn_w))]
                                meas = meas_s3[int(rng.integers(0, len(meas_s3)))]
                                prep2 = preps_part[int(rng.integers(0, len(preps_part)))]
                                veh = veh_s4[int(rng.integers(0, len(veh_s4)))]
                                ws = [h_w, ing1, qual1, prep, conn, ing2, meas, prep2, veh]
                                if mode == "cappelli_abbrev":
                                    ws = [_abbreviate_cappelli(w) for w in ws]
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

    return {
        "Control_Medieval_1Line_Latin_Pharmacopoeia": _package_quire_codex("latin_1line_recipe"),
        "Control_Consonant_Abjad_Medical_Text": _package_quire_codex("abjad_continuous"),
        "Control_Cappelli_Abbreviated_Pharmacopoeia": _package_quire_codex("cappelli_abbrev"),
    }


def _run_strict_loqo_group_cv() -> dict:
    """Strict Leave-One-Quire-Out (`LOQO`) evaluation of `exp57`'s peeled-stem & full-word stack."""
    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    codex = load_ms408_codex()
    for f in codex:
        m = fmeta.get(f["folio"], {})
        f["lang"] = m.get("L", "?")
        f["section"] = m.get("I", "?")
        f["scribe"] = m.get("H", "?")
        f["raw_quire"] = m.get("Q", f["quire"].split("_")[0])

    raw_lns = [(fol, isp, pg, ws) for fol, isp, _, pg, ws in extract_ms408_lines_with_gaps()]
    raw_by_fol = defaultdict(list)
    for item in raw_lns:
        raw_by_fol[item[0]].append(item)

    quires = sorted({f["raw_quire"] for f in codex if f["raw_quire"] != "?"})
    fol_word_rows = []   # `(quire, m0, m1, m2, m3, m4, n_tok)`
    fol_stem_rows = []   # `(quire, p0, p1, p2, p3, n_tok)`

    for held_q in quires:
        tr_codex = [f for f in codex if f["raw_quire"] != held_q]
        te_codex = [f for f in codex if f["raw_quire"] == held_q]
        if not te_codex:
            continue

        # Zero-leakage peeler trained exclusively on `17` non-held-out quires
        tr_peel_in = [it for f in tr_codex for it in raw_by_fol[f["folio"]]]
        _, peel_fn, _ = learn_unsupervised_commutation_peeler(tr_peel_in)

        c_glob = Counter()
        c_lang = defaultdict(Counter)
        c_sec = defaultdict(Counter)
        c_scr = defaultdict(Counter)
        vocab_st = set()

        by_oc_words = defaultdict(list)
        by_sec_oc_words = defaultdict(lambda: defaultdict(list))
        oc_glob = Counter()
        oc_p0 = Counter()
        oc_end = Counter()
        oc_dom = defaultdict(Counter)
        oc_slot = [Counter() for _ in range(5)]

        for f in tr_codex:
            lg, sc, hb = f["lang"], f["section"], f["scribe"]
            for p in f["paragraphs"]:
                for l_idx, ws in enumerate(p):
                    L = len(ws)
                    for j, w in enumerate(ws):
                        is_p0 = (l_idx == 0 and j == 0)
                        is_end = (j == L - 1)
                        st = peel_fn(w, is_p0, is_end)
                        c_glob[st] += 1
                        c_lang[lg][st] += 1
                        c_sec[sc][st] += 1
                        c_scr[hb][st] += 1
                        vocab_st.add(st)

                        oc = word_onset_class(w)
                        by_oc_words[oc].append(w)
                        by_sec_oc_words[sc][oc].append(w)
                        oc_glob[oc] += 1
                        if is_p0:
                            oc_p0[oc] += 1
                        elif is_end:
                            oc_end[oc] += 1
                        elif L >= 5:
                            oc_slot[min(int(5 * j / L), 4)][oc] += 1
                        if j > 0:
                            oc_dom[word_ending_class(ws[j - 1])][oc] += 1

        V_st = len(vocab_st) + 1
        tot_g = float(sum(c_glob.values()))
        tot_lang = {k: float(sum(v.values())) for k, v in c_lang.items()}
        tot_sec = {k: float(sum(v.values())) for k, v in c_sec.items()}
        tot_scr = {k: float(sum(v.values())) for k, v in c_scr.items()}

        def dist_prob(cnt: Counter, tot: float, st: str, sm: float = 0.25) -> float:
            return (cnt.get(st, 0) + sm) / (tot + sm * V_st)

        K_oc = len(oc_glob)
        lm_given_oc = {oc: _fit_char3g_lm(ws) for oc, ws in by_oc_words.items()}
        cnt_given_oc = {oc: Counter(ws) for oc, ws in by_oc_words.items()}
        tot_given_oc = {oc: float(len(ws)) for oc, ws in by_oc_words.items()}
        cnt_sec_oc = {sc: {oc: Counter(ws) for oc, ws in d.items()} for sc, d in by_sec_oc_words.items()}
        tot_sec_oc = {sc: {oc: float(len(ws)) for oc, ws in d.items()} for sc, d in by_sec_oc_words.items()}

        def p_oc_dist(cnt: Counter, oc: str, sm: float = 0.5) -> float:
            return (cnt.get(oc, 0) + sm) / (float(sum(cnt.values())) + sm * K_oc)

        for f in te_codex:
            lg, sc, hb = f["lang"], f["section"], f["scribe"]
            ce0 = ce1 = ce2 = ce3 = 0.0
            s0 = s1 = s2 = s3 = s4 = 0.0
            nt = 0
            prev2 = []
            for p in f["paragraphs"]:
                for l_idx, ws in enumerate(p):
                    L = len(ws)
                    rec_set = list(dict.fromkeys(u for ln in prev2[-2:] for u in ln))
                    for j, w in enumerate(ws):
                        is_p0 = (l_idx == 0 and j == 0)
                        is_end = (j == L - 1)
                        st = peel_fn(w, is_p0, is_end)
                        p0 = dist_prob(c_glob, tot_g, st)
                        p1 = 0.35 * p0 + 0.65 * (dist_prob(c_lang[lg], tot_lang[lg], st) if tot_lang.get(lg, 0) >= 50 else p0)
                        p2 = 0.45 * p1 + 0.55 * (dist_prob(c_sec[sc], tot_sec[sc], st) if tot_sec.get(sc, 0) >= 50 else p1)
                        p3 = 0.80 * p2 + 0.20 * (dist_prob(c_scr[hb], tot_scr[hb], st) if tot_scr.get(hb, 0) >= 50 else p2)
                        ce0 += -math.log2(p0)
                        ce1 += -math.log2(p1)
                        ce2 += -math.log2(p2)
                        ce3 += -math.log2(p3)

                        oc = word_onset_class(w)
                        pw_g = 0.50 * (2.0 ** (-lm_given_oc[oc](w))) + 0.50 * (cnt_given_oc[oc].get(w, 0) / max(tot_given_oc[oc], 1.0))
                        if sc in cnt_sec_oc and tot_sec_oc[sc].get(oc, 0.0) >= 20.0:
                            pw_s = 0.40 * pw_g + 0.60 * (
                                0.45 * (2.0 ** (-lm_given_oc[oc](w)))
                                + 0.55 * (cnt_sec_oc[sc][oc].get(w, 0) / tot_sec_oc[sc][oc])
                            )
                        else:
                            pw_s = pw_g

                        poc0 = p_oc_dist(oc_glob, oc)
                        if is_p0:
                            poc2 = p_oc_dist(oc_p0, oc)
                        elif is_end:
                            poc2 = p_oc_dist(oc_end, oc)
                        elif L >= 5:
                            poc2 = p_oc_dist(oc_slot[min(int(5 * j / L), 4)], oc)
                        else:
                            poc2 = poc0

                        if j > 0:
                            poc3 = 0.35 * poc2 + 0.65 * p_oc_dist(oc_dom[word_ending_class(ws[j - 1])], oc)
                        else:
                            poc3 = poc2

                        m0_p = poc0 * pw_g
                        m1_p = poc0 * pw_s
                        m2_p = poc2 * pw_s
                        m3_p = poc3 * pw_s
                        if rec_set:
                            p_cache = (1.0 / len(rec_set)) if (w in rec_set) else 0.0
                            m4_p = 0.965 * m3_p + 0.035 * p_cache
                        else:
                            m4_p = m3_p

                        s0 += -math.log2(max(m0_p, 1e-15))
                        s1 += -math.log2(max(m1_p, 1e-15))
                        s2 += -math.log2(max(m2_p, 1e-15))
                        s3 += -math.log2(max(m3_p, 1e-15))
                        s4 += -math.log2(max(m4_p, 1e-15))
                        nt += 1
                    prev2.append(ws)
            if nt >= 20:
                fol_stem_rows.append((held_q, ce0 / nt, ce1 / nt, ce2 / nt, ce3 / nt, nt))
                fol_word_rows.append((held_q, s0 / nt, s1 / nt, s2 / nt, s3 / nt, s4 / nt, nt))

    # Aggregate strictly at the independent Quire level (`n = 18` quires)
    q_word_agg = defaultdict(list)
    q_stem_agg = defaultdict(list)
    for r in fol_word_rows:
        q_word_agg[r[0]].append(r[1:6])
    for r in fol_stem_rows:
        q_stem_agg[r[0]].append(r[1:5])

    q_list = sorted(q_word_agg.keys())
    Q_w = np.array([np.mean(q_word_agg[q], axis=0) for q in q_list], dtype=np.float64)
    Q_s = np.array([np.mean(q_stem_agg[q], axis=0) for q in q_list], dtype=np.float64)
    F_w = np.array([r[1:6] for r in fol_word_rows], dtype=np.float64)

    _, p_q_total = wilcoxon(Q_w[:, 0] - Q_w[:, 4], alternative="greater")
    _, p_q_slot = wilcoxon(Q_w[:, 1] - Q_w[:, 2], alternative="greater")
    _, p_q_dom = wilcoxon(Q_w[:, 2] - Q_w[:, 3], alternative="greater")
    _, p_q_cache = wilcoxon(Q_w[:, 3] - Q_w[:, 4], alternative="greater")
    _, p_q_stem = wilcoxon(Q_s[:, 0] - Q_s[:, 3], alternative="greater")
    _, p_fol_total = wilcoxon(F_w[:, 0] - F_w[:, 4], alternative="greater")

    return {
        "n_quires_held_out": len(q_list),
        "n_folios_evaluated": len(fol_word_rows),
        "quire_level_stem_ce_bits": {
            "P0_Global": round(float(Q_s[:, 0].mean()), 4),
            "P1_Plus_Dialect": round(float(Q_s[:, 1].mean()), 4),
            "P2_Plus_Section_Vorlage": round(float(Q_s[:, 2].mean()), 4),
            "P3_Plus_Scribe": round(float(Q_s[:, 3].mean()), 4),
            "quire_wilcoxon_p_P3_over_P0": float(p_q_stem),
        },
        "quire_level_word_stack_ce_bits": {
            "M0_Global_OpenVocab": round(float(Q_w[:, 0].mean()), 4),
            "M1_Plus_Section_Vorlage": round(float(Q_w[:, 1].mean()), 4),
            "M2_Plus_Slot_And_Boundaries": round(float(Q_w[:, 2].mean()), 4),
            "M3_Plus_Inline_Domino_Reset": round(float(Q_w[:, 3].mean()), 4),
            "M4_Plus_2Line_Cache": round(float(Q_w[:, 4].mean()), 4),
        },
        "mean_quire_gain_M4_over_M0_bits_per_word": round(float(np.mean(Q_w[:, 0] - Q_w[:, 4])), 4),
        "n_quires_improved_out_of_total": int(np.sum((Q_w[:, 0] - Q_w[:, 4]) > 0)),
        "quire_level_wilcoxon_p_M4_over_M0": float(p_q_total),
        "quire_level_wilcoxon_p_slot_step": float(p_q_slot),
        "quire_level_wilcoxon_p_domino_step": float(p_q_dom),
        "quire_level_wilcoxon_p_cache_step": float(p_q_cache),
        "folio_level_wilcoxon_p_M4_over_M0": float(p_fol_total),
    }


def run_exp62() -> dict:
    print("\n=== EXP 62: MEDIEVAL FORMULAIC/ABJAD/CAPPELLI 17-GATE CONTROLS & STRICT LOQO CV ===")
    import contextlib
    import io

    controls = _build_historical_control_codices(seed=6201)
    ctrl_reports = {}
    buf = io.StringIO()
    for idx, (cname, ccodex) in enumerate(controls.items()):
        with contextlib.redirect_stdout(buf):
            sc17 = evaluate_17gate_scorecard(ccodex, cname, seed=620 + idx * 10)
        ctrl_reports[cname] = sc17
        m = sc17["metrics"]
        passed_names = [k.split("_")[0] for k, ok in sc17["gate_pass_flags"].items() if ok]
        print(
            f"  [62A] {cname:43s}: {sc17['n_gates_passed_17']:2d}/17 ({sc17['n_gates_passed_14']:2d}/14) | "
            f"H2={m['C1_char_h2_bits']:.2f}b | Dom={m['C2_within_line_domino_mi_bits']:.3f}b | "
            f"Redup={m['C4_self_valence_redup_r']:+.2f} | SlotZ={m['C12_interior_pos_slot_syntax_z']:+.1f} | "
            f"Len={m['C15_word_len_mean_chars']:.2f}c | dH={m['C16_pre2_minus_suf2_h1_bits']:+.2f}b | Passed={passed_names}"
        )

    loqo = _run_strict_loqo_group_cv()
    qw = loqo["quire_level_word_stack_ce_bits"]
    print(
        f"  [62B] Strict Leave-One-Quire-Out (LOQO) Group CV ({loqo['n_quires_held_out']} held-out quires, {loqo['n_folios_evaluated']} folios):\n"
        f"        Quire Word CE: M0={qw['M0_Global_OpenVocab']:.3f} -> M1={qw['M1_Plus_Section_Vorlage']:.3f} -> "
        f"M2={qw['M2_Plus_Slot_And_Boundaries']:.3f} -> M3={qw['M3_Plus_Inline_Domino_Reset']:.3f} -> M4={qw['M4_Plus_2Line_Cache']:.3f}\n"
        f"        LOQO Quire Gain (M0->M4) = +{loqo['mean_quire_gain_M4_over_M0_bits_per_word']:.3f} b/word "
        f"({loqo['n_quires_improved_out_of_total']}/{loqo['n_quires_held_out']} quires improved; "
        f"Quire Wilcoxon p={loqo['quire_level_wilcoxon_p_M4_over_M0']:.4e}, Domino p={loqo['quire_level_wilcoxon_p_domino_step']:.4e})"
    )

    out = {
        "62A_historical_medieval_genre_and_abjad_controls_17gate": ctrl_reports,
        "62B_strict_leave_one_quire_out_group_cv": loqo,
    }
    (ROOT / "results/exp62_formulaic_controls_and_quire_cv.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp62()
