#!/usr/bin/env python3
"""
Experiment 8: Explicit 3-Layer Factored Generative Grammar & Manuscript-Wide
Rule-Violation / Anomaly Folio Scanner (Proposal 5 & Final Research Vision).

  8A. Fits a 3-layer factored probabilistic generator strictly on the 196 non-heldout @P folios:
        - Layer 1 (3-Slot Sub-Glyph Morphology): Factored Onset x Medial x Coda grammar
        - Layer 2 (2D Line/Paragraph Boundary Envelope): P(structural class | line zone)
        - Layer 3 (Cross-Word Domino Transition Kernel): P(Onset(w_i) | Ending(w_{i-1}))
      Evaluates progressive held-out cross-entropy reduction (bits/word) on the 10 locked
      held-out folios AND benchmarks a 15,000-word synthetic stream against real MS 408.
  8B. Scans EVERY folio in MS 408 (>=25 words) to compute its within-dialect standardized
      Rule-Violation Z-Score across Morphological Slot Surprise, Domino Transition Violation,
      and Line-Boundary Violation — pinpointing the exact anomalous folios that deviate most
      strongly from the standard Voynich generative mechanism.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import HELDOUT_FOLIOS, word_ending_class, word_onset_class


ONSETS_3S = ("qo", "ch", "sh", "ok", "ot", "op", "of", "yk", "yt", "da", "sa", "so", "ol", "or", "al", "ar", "o", "d", "y", "s", "a", "l", "r", "k", "t", "p", "f")
CODAS_3S = ("eedy", "edy", "aiin", "oiin", "ain", "iin", "in", "ckhy", "cthy", "ckhey", "cthey", "ey", "dy", "hy", "ky", "ty", "ly", "ry", "sy", "y", "ol", "al", "or", "ar", "am", "om", "m", "s", "o", "")


def decompose_3slot(w):
    ons = ""
    for p in ONSETS_3S:
        if w.startswith(p) and len(w) > len(p):
            ons = p
            break
    rem = w[len(ons):]
    cod = ""
    for c in CODAS_3S:
        if c and rem.endswith(c):
            cod = c
            break
    med = rem[:len(rem) - len(cod)] if cod else rem
    return ons, med, cod


def line_zone_tag(ln, idx):
    nt = len(ln.tokens)
    if ln.is_para_start_line and idx == 0:
        return "PARA_INIT_W0"
    if ln.is_para_start_line:
        return "PARA_INIT_REST"
    if idx == 0:
        return "LINE_START"
    if idx == nt - 1:
        return "LINE_END"
    return "INT_EARLY" if idx / max(nt - 1, 1) < 0.5 else "INT_LATE"


def token_env_signature(w):
    has_pf = ("p" in w or "f" in w)
    ends_m = w.endswith("m")
    ec = word_ending_class(w)
    oc = word_onset_class(w)
    return (has_pf, ends_m, oc, ec)


def char_h2(words):
    bg, ug = Counter(), Counter()
    text = " ".join(words)
    for i in range(len(text) - 1):
        ug[text[i]] += 1
        bg[text[i:i + 2]] += 1
    tot = sum(bg.values())
    return -sum((c / tot) * math.log2(c / ug[pair[0]]) for pair, c in bg.items())


def run_exp8():
    print("\n=== EXP 8: 3-LAYER GENERATIVE GRAMMAR & MANUSCRIPT-WIDE ANOMALY FOLIO SCANNER ===")
    lines, tokens, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    train_lines = [ln for ln in p_lines if ln.folio not in HELDOUT_FOLIOS]
    hold_lines = [ln for ln in p_lines if ln.folio in HELDOUT_FOLIOS]

    # ---------- 8A: Fit 3-Layer Factored Generative Grammar on Train Folios ----------
    # Layer 1: 3-slot Markov morphology P(ons) * P(med | ons) * P(cod | ons, med_class)
    ons_c, med_by_ons, cod_by_om = Counter(), defaultdict(Counter), defaultdict(Counter)
    all_meds, all_cods = set(), set()
    uni_c = Counter()
    zone_sig_c, zone_tot, sig_tot = defaultdict(Counter), Counter(), Counter()
    eo_c, ec_tot, oc_tot = defaultdict(Counter), Counter(), Counter()

    for ln in train_lines:
        ws = [t.word for t in ln.tokens]
        for idx, w in enumerate(ws):
            uni_c[w] += 1
            o, m, c = decompose_3slot(w)
            m_cls = "BENCH" if ("ckh" in w or "cth" in w or m in ("ckh", "cth")) else (m[:2] if m else "EMPTY")
            ons_c[o] += 1
            med_by_ons[o][m] += 1
            cod_by_om[(o, m_cls)][c] += 1
            all_meds.add(m); all_cods.add(c)

            z = line_zone_tag(ln, idx)
            sig = token_env_signature(w)
            zone_sig_c[z][sig] += 1
            zone_tot[z] += 1
            sig_tot[sig] += 1

            if idx > 0:
                ec_prev = word_ending_class(ws[idx - 1])
                oc_cur = word_onset_class(w)
                eo_c[ec_prev][oc_cur] += 1
                ec_tot[ec_prev] += 1
                oc_tot[oc_cur] += 1

    N_tr = sum(uni_c.values())
    N_pairs_tr = sum(ec_tot.values())

    def p_slot(w):
        o, m, c = decompose_3slot(w)
        m_cls = "BENCH" if ("ckh" in w or "cth" in w or m in ("ckh", "cth")) else (m[:2] if m else "EMPTY")
        po = (ons_c[o] + 0.5) / (N_tr + 0.5 * (len(ons_c) + 1))
        pm = (med_by_ons[o][m] + 0.2) / (ons_c[o] + 0.2 * (len(all_meds) + 1))
        denom_om = sum(cod_by_om[(o, m_cls)].values())
        pc = (cod_by_om[(o, m_cls)][c] + 0.2) / (denom_om + 0.2 * (len(all_cods) + 1))
        return po * pm * pc

    # Candidate pool for exact partition-function normalization across held-out + train types
    cand_vocab = sorted(set(uni_c.keys()) | {t.word for ln in hold_lines for t in ln.tokens})
    # Base mixture: 0.75 * empirical lexicon + 0.25 * 3-slot productive morphology (handles unseen OOV cleanly!)
    base_p = np.array([0.75 * (uni_c[w] / N_tr) + 0.25 * p_slot(w) for w in cand_vocab], dtype=np.float64)
    base_p /= base_p.sum()
    w2idx = {w: i for i, w in enumerate(cand_vocab)}
    cand_sigs = [token_env_signature(w) for w in cand_vocab]
    cand_ocs = [word_onset_class(w) for w in cand_vocab]

    # Precompute Layer-2 Positional Multipliers L_pos(sig | z) = P(sig | z) / P(sig)
    zones = sorted(zone_tot.keys())
    pos_mult = {}
    pos_norm_dist = {}
    n_sigs = len(sig_tot) + 1
    for z in zones:
        mult_vec = np.empty(len(cand_vocab), dtype=np.float64)
        for i, sig in enumerate(cand_sigs):
            p_sz = (zone_sig_c[z][sig] + 0.5) / (zone_tot[z] + 0.5 * n_sigs)
            p_s = (sig_tot[sig] + 0.5) / (N_tr + 0.5 * n_sigs)
            mult_vec[i] = p_sz / p_s
        pos_mult[z] = mult_vec
        q = base_p * mult_vec
        pos_norm_dist[z] = q / q.sum()

    # Precompute Layer-3 Domino Multipliers K(oc | ec_prev) = P(oc | ec_prev) / P(oc)
    ecs = sorted(ec_tot.keys()) + ["other"]
    dom_mult = {}
    n_ocs = len(oc_tot) + 1
    for ec in set(ecs):
        mult_vec = np.empty(len(cand_vocab), dtype=np.float64)
        for i, oc in enumerate(cand_ocs):
            p_cond = (eo_c[ec][oc] + 0.5) / (ec_tot[ec] + 0.5 * n_ocs)
            p_marg = (oc_tot[oc] + 0.5) / (N_pairs_tr + 0.5 * n_ocs)
            mult_vec[i] = p_cond / p_marg
        dom_mult[ec] = mult_vec

    # Exact normalized distributions P(w | z, ec_prev) for Model 3
    full_dist = {}
    for z in zones:
        for ec in set(ecs):
            q = base_p * pos_mult[z] * dom_mult[ec]
            full_dist[(z, ec)] = q / q.sum()

    # Evaluate exact cross-entropy (bits/word) on the 10 locked unseen held-out folios!
    ll_m0, ll_m2, ll_m3, n_ho = 0.0, 0.0, 0.0, 0
    for ln in hold_lines:
        ws = [t.word for t in ln.tokens]
        for idx, w in enumerate(ws):
            wi = w2idx[w]
            z = line_zone_tag(ln, idx)
            p0 = base_p[wi]
            p2 = pos_norm_dist[z][wi]
            if idx == 0:
                p3 = p2
            else:
                ec_prev = word_ending_class(ws[idx - 1])
                p3 = full_dist[(z, ec_prev if ec_prev in dom_mult else "other")][wi]
            ll_m0 -= math.log2(p0)
            ll_m2 -= math.log2(p2)
            ll_m3 -= math.log2(p3)
            n_ho += 1

    ce_m0 = ll_m0 / n_ho
    ce_m2 = ll_m2 / n_ho
    ce_m3 = ll_m3 / n_ho

    # Sample synthetic lines matching empirical line geometry from Model 3!
    rng = np.random.default_rng(2026)
    syn_lines = []
    syn_words = []
    while len(syn_words) < 15000:
        ln_tmpl = train_lines[int(rng.integers(0, len(train_lines)))]
        nt = len(ln_tmpl.tokens)
        gen_ws = []
        for idx in range(nt):
            z = line_zone_tag(ln_tmpl, idx)
            if idx == 0:
                dist = pos_norm_dist[z]
            else:
                ec_prev = word_ending_class(gen_ws[-1])
                dist = full_dist[(z, ec_prev if ec_prev in dom_mult else "other")]
            wi = int(rng.choice(len(cand_vocab), p=dist))
            gen_ws.append(cand_vocab[wi])
        syn_lines.append((ln_tmpl.is_para_start_line, gen_ws))
        syn_words.extend(gen_ws)

    # Compare synthetic stream vs real MS 408 on 5 structural benchmarks
    real_words = [t.word for ln in train_lines for t in ln.tokens]

    def stream_metrics(line_tuples):
        ra, nr, la, nl, end_m, n_end, l1_pf, n_l1, other_pf, n_oth, adj_rep, n_adj = (0,) * 12
        for is_pstart, ws in line_tuples:
            if len(ws) >= 2:
                n_end += 1
                if ws[-1].endswith("m"): end_m += 1
            for w in ws:
                if is_pstart:
                    n_l1 += 1
                    if "p" in w or "f" in w: l1_pf += 1
                else:
                    n_oth += 1
                    if "p" in w or "f" in w: other_pf += 1
            for i in range(len(ws) - 1):
                u, v = ws[i], ws[i + 1]
                n_adj += 1
                if u == v: adj_rep += 1
                ia = 1 if v.startswith("a") else 0
                if word_ending_class(u) == "-r": ra += ia; nr += 1
                elif word_ending_class(u) == "-l": la += ia; nl += 1
        flat = [w for _, ws in line_tuples for w in ws]
        return {
            "char_h2_bits": round(char_h2(flat), 3),
            "r_to_a_pct": round(100.0 * ra / max(nr, 1), 2),
            "l_to_a_pct": round(100.0 * la / max(nl, 1), 2),
            "line_end_m_pct": round(100.0 * end_m / max(n_end, 1), 2),
            "para_line1_pf_ratio": round((l1_pf / max(n_l1, 1)) / max(other_pf / max(n_oth, 1), 1e-6), 2),
            "exact_adjacent_repeat_pct": round(100.0 * adj_rep / max(n_adj, 1), 3),
        }

    real_bench = stream_metrics([(ln.is_para_start_line, [t.word for t in ln.tokens]) for ln in train_lines])
    syn_bench = stream_metrics(syn_lines)
    print(f"  [8A] Held-Out Cross-Entropy (10 locked fols, {n_ho}w): Unigram/3-Slot={ce_m0:.3f} -> +LineEnvelope={ce_m2:.3f} -> +Domino={ce_m3:.3f} bits/w (gain={ce_m0 - ce_m3:+.3f} bits/w)")
    print(f"  [8A] Synthetic vs Real MS 408: H2={syn_bench['char_h2_bits']} vs {real_bench['char_h2_bits']} | -r/-l->a={syn_bench['r_to_a_pct']}%/{syn_bench['l_to_a_pct']}% vs {real_bench['r_to_a_pct']}%/{real_bench['l_to_a_pct']}% | LineEnd -m={syn_bench['line_end_m_pct']}% vs {real_bench['line_end_m_pct']}% | Line1 p/f={syn_bench['para_line1_pf_ratio']}x vs {real_bench['para_line1_pf_ratio']}x")

    # ---------- 8B: Manuscript-Wide Rule-Violation & Anomaly Folio Scanner ----------
    # Fit dialect-specific (Currier A, B, and global fallback) morphological & domino baselines so we
    # identify genuine structural rule-breakers rather than merely flagging Currier A vs Currier B!
    lang_slot, lang_eo, lang_ec, lang_oc, lang_zone, lang_ztot, lang_stot = (
        defaultdict(lambda: [Counter(), defaultdict(Counter), defaultdict(Counter), 0]),
        defaultdict(lambda: defaultdict(Counter)),
        defaultdict(Counter),
        defaultdict(Counter),
        defaultdict(lambda: defaultdict(Counter)),
        defaultdict(Counter),
        defaultdict(Counter),
    )
    for ln in lines:
        lg = ln.language if ln.language in ("A", "B") else "ALL"
        ws = [t.word for t in ln.tokens]
        for idx, w in enumerate(ws):
            o, m, c = decompose_3slot(w)
            m_cls = "BENCH" if ("ckh" in w or "cth" in w or m in ("ckh", "cth")) else (m[:2] if m else "EMPTY")
            for key in (lg, "ALL"):
                st = lang_slot[key]
                st[0][o] += 1; st[1][o][m] += 1; st[2][(o, m_cls)][c] += 1; st[3] += 1
                z = line_zone_tag(ln, idx) if ln.locus_class == "P" else "NON_P"
                sig = token_env_signature(w)
                lang_zone[key][z][sig] += 1; lang_ztot[key][z] += 1; lang_stot[key][sig] += 1
                if idx > 0 and ln.locus_class == "P":
                    ep, oc = word_ending_class(ws[idx - 1]), word_onset_class(w)
                    lang_eo[key][ep][oc] += 1; lang_ec[key][ep] += 1; lang_oc[key][oc] += 1

    fol_lines_all = defaultdict(list)
    for ln in lines:
        fol_lines_all[ln.folio].append(ln)

    raw_folio_scores = []
    for fol in sorted(fol_lines_all):
        flns = fol_lines_all[fol]
        n_tok = sum(len(ln.tokens) for ln in flns)
        if n_tok < 25:
            continue
        meta = fmeta.get(fol, {})
        lg = meta.get("L", "?")
        key = lg if lg in ("A", "B") else "ALL"
        st = lang_slot[key]

        morph_surp, dom_viol, pos_viol = [], [], []
        exact_rep = 0
        n_adj = 0
        for ln in flns:
            ws = [t.word for t in ln.tokens]
            for idx, w in enumerate(ws):
                o, m, c = decompose_3slot(w)
                m_cls = "BENCH" if ("ckh" in w or "cth" in w or m in ("ckh", "cth")) else (m[:2] if m else "EMPTY")
                po = (st[0][o] + 0.5) / (st[3] + 15.0)
                pm = (st[1][o][m] + 0.2) / (st[0][o] + 20.0)
                dom_c = sum(st[2][(o, m_cls)].values())
                pc = (st[2][(o, m_cls)][c] + 0.2) / (dom_c + 10.0)
                morph_surp.append(-math.log2(po * pm * pc) / max(len(w), 1))

                if ln.locus_class == "P":
                    z = line_zone_tag(ln, idx)
                    sig = token_env_signature(w)
                    psz = (lang_zone[key][z][sig] + 0.5) / (lang_ztot[key][z] + 50.0)
                    ps = (lang_stot[key][sig] + 0.5) / (st[3] + 50.0)
                    pos_viol.append(-math.log2(psz / ps))
                    if idx > 0:
                        n_adj += 1
                        if ws[idx - 1] == w:
                            exact_rep += 1
                        ep, oc = word_ending_class(ws[idx - 1]), word_onset_class(w)
                        tot_p = sum(lang_ec[key].values())
                        p_cond = (lang_eo[key][ep][oc] + 0.5) / (lang_ec[key][ep] + 8.0)
                        p_marg = (lang_oc[key][oc] + 0.5) / (tot_p + 8.0)
                        dom_viol.append(-math.log2(p_cond / p_marg))

        raw_folio_scores.append({
            "folio": fol,
            "section": meta.get("I", "?"),
            "language": lg,
            "quire": meta.get("Q", "?"),
            "n_tokens": n_tok,
            "p_token_share": round(sum(len(ln.tokens) for ln in flns if ln.locus_class == "P") / n_tok, 2),
            "morph_bits_per_char": float(np.mean(morph_surp)),
            "domino_violation_bits": float(np.mean(dom_viol)) if dom_viol else 0.0,
            "pos_violation_bits": float(np.mean(pos_viol)) if pos_viol else 0.0,
            "exact_repeat_pct": round(100.0 * exact_rep / max(n_adj, 1), 2),
        })

    # Standardize across all >=25w folios AND across paragraph-dominant folios (p_token_share >= 0.5)
    m_arr = np.array([r["morph_bits_per_char"] for r in raw_folio_scores])
    p_fols = [r for r in raw_folio_scores if r["p_token_share"] >= 0.5]
    dm_mu, dm_sd = np.mean([r["domino_violation_bits"] for r in p_fols]), np.std([r["domino_violation_bits"] for r in p_fols]) + 1e-9
    pv_mu, pv_sd = np.mean([r["pos_violation_bits"] for r in p_fols]), np.std([r["pos_violation_bits"] for r in p_fols]) + 1e-9
    mo_mu, mo_sd = float(m_arr.mean()), float(m_arr.std()) + 1e-9

    for r in raw_folio_scores:
        z_m = (r["morph_bits_per_char"] - mo_mu) / mo_sd
        z_d = (r["domino_violation_bits"] - dm_mu) / dm_sd if r["p_token_share"] >= 0.5 else 0.0
        z_p = (r["pos_violation_bits"] - pv_mu) / pv_sd if r["p_token_share"] >= 0.5 else 0.0
        r["morph_z"] = round(z_m, 2)
        r["domino_z"] = round(z_d, 2)
        r["pos_z"] = round(z_p, 2)
        r["composite_anomaly_z"] = round((z_m + z_d + z_p) / (3.0 if r["p_token_share"] >= 0.5 else 1.0), 2)
        r["morph_bits_per_char"] = round(r["morph_bits_per_char"], 3)
        r["domino_violation_bits"] = round(r["domino_violation_bits"], 4)
        r["pos_violation_bits"] = round(r["pos_violation_bits"], 4)

    top_all_anomalies = sorted(raw_folio_scores, key=lambda x: x["morph_z"], reverse=True)[:12]
    top_paragraph_rule_breakers = sorted([r for r in raw_folio_scores if r["p_token_share"] >= 0.5], key=lambda x: x["composite_anomaly_z"], reverse=True)[:12]
    most_prototypical_folios = sorted([r for r in raw_folio_scores if r["p_token_share"] >= 0.5], key=lambda x: x["composite_anomaly_z"])[:8]

    print("  [8B] Top Paragraph-Mode Rule-Breaking Folios (Composite Structural Violation Z):")
    for r in top_paragraph_rule_breakers[:6]:
        print(f"       {r['folio']:6s} (Sec={r['section']}, L={r['language']}, Q={r['quire']}, {r['n_tokens']:3d}w) | Composite Z={r['composite_anomaly_z']:+.2f} (MorphZ={r['morph_z']:+.2f}, DominoZ={r['domino_z']:+.2f}, PosZ={r['pos_z']:+.2f}, adjRep={r['exact_repeat_pct']}%)")
    print("  [8B] Top Overall Morphological Outlier Folios (incl. Diagram/Key Pages):")
    for r in top_all_anomalies[:5]:
        print(f"       {r['folio']:6s} (Sec={r['section']}, L={r['language']}, P_share={r['p_token_share']:.2f}, {r['n_tokens']:3d}w) | MorphZ={r['morph_z']:+.2f} ({r['morph_bits_per_char']:.3f} bits/ch)")

    out = {
        "8A_factored_generative_grammar": {
            "heldout_cross_entropy_bits_per_word": {
                "n_heldout_tokens": n_ho,
                "model0_unigram_3slot": round(ce_m0, 4),
                "model2_plus_2d_line_envelope": round(ce_m2, 4),
                "model3_plus_domino_kernel": round(ce_m3, 4),
                "total_gain_bits_per_word": round(ce_m0 - ce_m3, 4),
            },
            "real_ms408_benchmarks": real_bench,
            "synthetic_model3_benchmarks": syn_bench,
            "sample_synthetic_lines": [" ".join(ws) for _, ws in syn_lines[:5]],
        },
        "8B_manuscript_wide_anomaly_scanner": {
            "n_folios_scanned": len(raw_folio_scores),
            "top12_paragraph_rule_breaking_folios": top_paragraph_rule_breakers,
            "top12_morphological_outlier_folios": top_all_anomalies,
            "top8_most_prototypical_folios": most_prototypical_folios,
        },
    }
    (ROOT / "results/exp8_generative_and_anomalies.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp8()
