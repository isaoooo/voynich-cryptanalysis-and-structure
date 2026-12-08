#!/usr/bin/env python3
"""
Exp1100 (Layer-4 Direct Decision — Post-Refutation Showdown of the 3 Remaining Hypotheses for
Pre-<-> Shortening + Normal Line-End Wlast -> NextW0 Word-Wrap Audit):
Now that Exp1099 refuted simple greedy verbatim word-wrap at `<->` illustration barriers,
this experiment tests the 3 remaining hypotheses head-to-head:
  - Hypothesis A (Mid-Word Split / 2-Word Splitting across `<->`):
      (A1) Does `Post-<->` show abnormal word starts, prefix deficit (`Left-18`), or reduced
           regular attestation (`RegAtt>=1`) compared to normal interior words / normal `W0`?
      (A2) Does the raw concatenation `Pre + Post` match an attested manuscript word (all prose
           or long `>=7` chars) significantly more often than adjacent control pairs `(w_i, w_{i+1})`
           or length-matched random pairs?
  - Hypothesis B (Local Word-Order Swap / Deferring Long Word to Post-<->):
      (B1) Correlation between `len(Pre)` and `len(Post)` vs adjacent interior pairs `(w_i, w_{i+1})`.
      (B2) Line-level comparison of `<->` lines vs non-gap lines (mean word length, word count,
           lexical diversity / TTR) across Full IVTFF and Herbal-A (including within-folio paired).
  - Hypothesis C (On-the-Fly Short-Word Selection / Line-Autonomous Generation & Editing):
      Tests normal line boundaries (`Wlast -> NextW0`, excluding paragraph starts and `<->` lines)
      in real MS 408 (Full IVTFF, Stars Q20, Herbal-A) against greedy word-wrap simulations
      (Shuffled MS 408, Latin Celsus, Old Italian) to check whether normal line breaks also lack
      the word-wrap overflow push into `NextW0`.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, pearsonr, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def run_exp1100() -> dict:
    print("=== Exp1100 (Layer-4 Decision): Hyp A (Split) vs Hyp B (Swap) vs Hyp C (On-the-Fly & Normal Wlast->NextW0) ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    raw_txt = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore")
    cur_lang = {f: (m.get("L", "?") if isinstance(m, dict) else getattr(m, "language", "?")) for f, m in fmeta.items()}

    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def has_left18(w: str) -> bool:
        pr, _, _ = strip_with_rings(w, r1_s, r3_s)
        return bool(pr)

    def clean_words(seg: str) -> list[str]:
        c = re.sub(r"<[^>]*>|\{[^}]*\}|[!,?*%]", " ", seg)
        c = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", c)
        return [w for w in re.split(r"[.\s]+", c.strip()) if re.match(r"^[a-z]+$", w)]

    by_fol = defaultdict(list)
    for ln in raw_txt.splitlines():
        m = re.match(r"^<(f\d+[rv]\d*)\.\d+,([^>]+)>\s*(.*)$", ln)
        if not m or "P" not in m.group(2):
            continue
        by_fol[m.group(1)].append((m.group(2), m.group(3)))

    prose_vocab = Counter(all_p_ws)
    prose_long_vocab = {w for w, c in prose_vocab.items() if len(w) >= 7}
    # Standard word-initial characters (covering >98% of interior words)
    init_c = Counter(w[0] for w in all_p_ws if w)
    tot_init = sum(init_c.values())
    std_inits = {ch for ch, cnt in init_c.items() if cnt / tot_init >= 0.01}

    rng = np.random.default_rng(1100)

    def analyze_subset(subset_name: str, filter_fn) -> dict:
        pre_post_pairs = []  # (pre, post, folio)
        adj_int_pairs = []   # (w_i, w_{i+1}) on non-gap lines
        gap_lines_ws = []    # list of (folio, ws)
        norm_lines_ws = []   # list of (folio, ws)
        norm_w0, para_start_w0, norm_int, norm_wlast, norm_next_w0 = [], [], [], [], []
        line_char_caps = []

        for fol, llist in by_fol.items():
            if not filter_fn(fol):
                continue
            for i, (loc, body) in enumerate(llist):
                all_ws = clean_words(body)
                if not all_ws:
                    continue
                is_para_start = ("@P" in loc or "*P" in loc)
                if "<->" in body:
                    gap_lines_ws.append((fol, all_ws))
                    parts = body.split("<->")
                    lws = clean_words(parts[0])
                    rws = clean_words(parts[1]) if len(parts) > 1 else []
                    if lws and rws:
                        pre_post_pairs.append((lws[-1], rws[0], fol))
                else:
                    norm_lines_ws.append((fol, all_ws))
                    if is_para_start:
                        para_start_w0.append(all_ws[0])
                    else:
                        norm_w0.append(all_ws[0])
                    if len(all_ws) >= 3:
                        norm_int.extend(all_ws[1:-1])
                        for k in range(1, len(all_ws) - 2):
                            adj_int_pairs.append((all_ws[k], all_ws[k + 1]))
                    # Normal line-break transition Wlast -> NextW0 (both non-gap, next is NOT para start)
                    if i + 1 < len(llist):
                        nloc, nbody = llist[i + 1]
                        if "<->" not in nbody and not ("@P" in nloc or "*P" in nloc):
                            nws = clean_words(nbody)
                            if nws and len(all_ws) >= 2:
                                norm_wlast.append(all_ws[-1])
                                norm_next_w0.append(nws[0])
                                line_char_caps.append(sum(len(w) for w in all_ws) + len(all_ws) - 1)

        pre_ws = [p[0] for p in pre_post_pairs]
        post_ws = [p[1] for p in pre_post_pairs]
        n_pp = len(pre_post_pairs)

        # --- HYPOTHESIS A: Mid-Word Split across `<->` ---
        # A1: Post-<-> word-start normality, Left-18 prefix rate, RegAtt>=1 vs Interior & NormW0
        post_std_init = sum(1 for w in post_ws if w[0] in std_inits)
        int_std_init = sum(1 for w in norm_int if w[0] in std_inits)
        w0_std_init = sum(1 for w in norm_w0 if w[0] in std_inits)
        _, p_std_int = fisher_exact([[post_std_init, n_pp - post_std_init], [int_std_init, len(norm_int) - int_std_init]])

        post_l18 = sum(1 for w in post_ws if has_left18(w))
        int_l18 = sum(1 for w in norm_int if has_left18(w))
        w0_l18 = sum(1 for w in norm_w0 if has_left18(w))
        _, p_l18_int = fisher_exact([[post_l18, n_pp - post_l18], [int_l18, len(norm_int) - int_l18]])
        _, p_l18_w0 = fisher_exact([[post_l18, n_pp - post_l18], [w0_l18, len(norm_w0) - w0_l18]])

        # RegAtt>=1 (using all_p_ws frequency >= 2 for LOO)
        post_att = sum(1 for w in post_ws if prose_vocab[w] >= 2)
        int_att = sum(1 for w in norm_int if prose_vocab[w] >= 2)
        w0_att = sum(1 for w in norm_w0 if prose_vocab[w] >= 2)
        _, p_att_int = fisher_exact([[post_att, n_pp - post_att], [int_att, len(norm_int) - int_att]])

        # A2: Concatenation `Pre + Post` in attested manuscript vocabulary vs adjacent interior pairs & length-matched random pairs
        cat_gap_all = sum(1 for a, b, _ in pre_post_pairs if (a + b) in prose_vocab)
        cat_gap_long = sum(1 for a, b, _ in pre_post_pairs if (a + b) in prose_long_vocab)
        cat_adj_all = sum(1 for a, b in adj_int_pairs if (a + b) in prose_vocab)
        cat_adj_long = sum(1 for a, b in adj_int_pairs if (a + b) in prose_long_vocab)
        _, p_cat_adj_all = fisher_exact([[cat_gap_all, n_pp - cat_gap_all], [cat_adj_all, len(adj_int_pairs) - cat_adj_all]])
        _, p_cat_adj_long = fisher_exact([[cat_gap_long, n_pp - cat_gap_long], [cat_adj_long, len(adj_int_pairs) - cat_adj_long]])

        # Length-matched random pairs from norm_int
        by_len = defaultdict(list)
        for w in norm_int:
            by_len[len(w)].append(w)
        lm_hits_all, lm_hits_long, lm_tot = 0, 0, 0
        for _ in range(10):
            for a, b, _ in pre_post_pairs:
                pa = by_len.get(len(a)) or norm_int
                pb = by_len.get(len(b)) or norm_int
                wa = pa[int(rng.integers(len(pa)))]
                wb = pb[int(rng.integers(len(pb)))]
                if (wa + wb) in prose_vocab:
                    lm_hits_all += 1
                if (wa + wb) in prose_long_vocab:
                    lm_hits_long += 1
                lm_tot += 1
        _, p_cat_lm_all = fisher_exact([[cat_gap_all, n_pp - cat_gap_all], [lm_hits_all, lm_tot - lm_hits_all]])

        hyp_a = {
            "n_pairs": n_pp,
            "post_std_init_pct": round(100.0 * post_std_init / max(n_pp, 1), 2),
            "int_std_init_pct": round(100.0 * int_std_init / max(len(norm_int), 1), 2),
            "w0_std_init_pct": round(100.0 * w0_std_init / max(len(norm_w0), 1), 2),
            "p_std_init_vs_int": float(f"{p_std_int:.4e}"),
            "post_left18_pct": round(100.0 * post_l18 / max(n_pp, 1), 2),
            "int_left18_pct": round(100.0 * int_l18 / max(len(norm_int), 1), 2),
            "w0_left18_pct": round(100.0 * w0_l18 / max(len(norm_w0), 1), 2),
            "p_left18_vs_int": float(f"{p_l18_int:.4e}"),
            "p_left18_vs_w0": float(f"{p_l18_w0:.4e}"),
            "post_reg_att_pct": round(100.0 * post_att / max(n_pp, 1), 2),
            "int_reg_att_pct": round(100.0 * int_att / max(len(norm_int), 1), 2),
            "p_reg_att_vs_int": float(f"{p_att_int:.4e}"),
            "concat_gap_in_vocab": {"hits": cat_gap_all, "total": n_pp, "pct": round(100.0 * cat_gap_all / max(n_pp, 1), 2)},
            "concat_adj_in_vocab": {"hits": cat_adj_all, "total": len(adj_int_pairs), "pct": round(100.0 * cat_adj_all / max(len(adj_int_pairs), 1), 2)},
            "concat_lm_rand_in_vocab": {"hits": lm_hits_all, "total": lm_tot, "pct": round(100.0 * lm_hits_all / max(lm_tot, 1), 2)},
            "p_concat_vs_adj_all": float(f"{p_cat_adj_all:.4e}"),
            "p_concat_vs_lm_all": float(f"{p_cat_lm_all:.4e}"),
            "concat_gap_long_ge7": {"hits": cat_gap_long, "total": n_pp, "pct": round(100.0 * cat_gap_long / max(n_pp, 1), 2)},
            "concat_adj_long_ge7": {"hits": cat_adj_long, "total": len(adj_int_pairs), "pct": round(100.0 * cat_adj_long / max(len(adj_int_pairs), 1), 2)},
            "p_concat_vs_adj_long": float(f"{p_cat_adj_long:.4e}"),
        }

        # --- HYPOTHESIS B: Local Word-Order Swap ---
        pre_lens = np.array([len(w) for w in pre_ws], dtype=float)
        post_lens = np.array([len(w) for w in post_ws], dtype=float)
        rho_pp, p_rho_pp = spearmanr(pre_lens, post_lens) if n_pp >= 5 else (0.0, 1.0)
        r_pp, p_r_pp = pearsonr(pre_lens, post_lens) if n_pp >= 5 else (0.0, 1.0)
        adj_l1 = np.array([len(a) for a, _ in adj_int_pairs], dtype=float)
        adj_l2 = np.array([len(b) for _, b in adj_int_pairs], dtype=float)
        rho_adj, p_rho_adj = spearmanr(adj_l1, adj_l2) if len(adj_l1) >= 5 else (0.0, 1.0)

        # Line-level stats: gap lines vs normal lines (and within-folio paired!)
        gap_wlen_line = [float(np.mean([len(w) for w in ws])) for _, ws in gap_lines_ws]
        norm_wlen_line = [float(np.mean([len(w) for w in ws])) for _, ws in norm_lines_ws]
        gap_nwords = [len(ws) for _, ws in gap_lines_ws]
        norm_nwords = [len(ws) for _, ws in norm_lines_ws]
        gap_ttr = [len(set(ws)) / len(ws) for _, ws in gap_lines_ws]
        norm_ttr = [len(set(ws)) / len(ws) for _, ws in norm_lines_ws]
        _, p_mw_wlen = mannwhitneyu(gap_wlen_line, norm_wlen_line, alternative="two-sided") if gap_wlen_line and norm_wlen_line else (0, 1.0)
        _, p_mw_nw = mannwhitneyu(gap_nwords, norm_nwords, alternative="two-sided") if gap_nwords and norm_nwords else (0, 1.0)
        _, p_mw_ttr = mannwhitneyu(gap_ttr, norm_ttr, alternative="two-sided") if gap_ttr and norm_ttr else (0, 1.0)

        # Within-folio paired comparison (gap lines vs normal lines on the SAME folio!)
        f_gap = defaultdict(list)
        f_norm = defaultdict(list)
        for fol, ws in gap_lines_ws:
            f_gap[fol].append(float(np.mean([len(w) for w in ws])))
        for fol, ws in norm_lines_ws:
            f_norm[fol].append(float(np.mean([len(w) for w in ws])))
        shared_fols = sorted(set(f_gap) & set(f_norm))
        diffs_wlen = [float(np.mean(f_gap[f]) - np.mean(f_norm[f])) for f in shared_fols]
        p_wilc = float(wilcoxon(diffs_wlen).pvalue) if len(diffs_wlen) >= 10 else 1.0

        hyp_b = {
            "pre_post_len_spearman_rho": round(float(rho_pp), 4),
            "pre_post_len_spearman_p": float(f"{p_rho_pp:.4e}"),
            "pre_post_len_pearson_r": round(float(r_pp), 4),
            "adj_int_len_spearman_rho": round(float(rho_adj), 4),
            "adj_int_len_spearman_p": float(f"{p_rho_adj:.4e}"),
            "n_gap_lines": len(gap_lines_ws),
            "n_norm_lines": len(norm_lines_ws),
            "gap_line_mean_wlen": round(float(np.mean(gap_wlen_line)), 3),
            "norm_line_mean_wlen": round(float(np.mean(norm_wlen_line)), 3),
            "p_mw_line_wlen": float(f"{p_mw_wlen:.4e}"),
            "within_folio_n": len(shared_fols),
            "within_folio_mean_wlen_diff": round(float(np.mean(diffs_wlen)), 3) if diffs_wlen else 0.0,
            "p_wilcoxon_within_folio_wlen": float(f"{p_wilc:.4e}"),
            "gap_line_mean_nwords": round(float(np.mean(gap_nwords)), 2),
            "norm_line_mean_nwords": round(float(np.mean(norm_nwords)), 2),
            "p_mw_line_nwords": float(f"{p_mw_nw:.4e}"),
            "gap_line_mean_ttr": round(float(np.mean(gap_ttr)), 4),
            "norm_line_mean_ttr": round(float(np.mean(norm_ttr)), 4),
            "p_mw_line_ttr": float(f"{p_mw_ttr:.4e}"),
        }

        # --- HYPOTHESIS C: Normal Line-End Wlast -> NextW0 vs ParaStart_W0 (no preceding line!) ---
        m_wl = float(np.mean([len(w) for w in norm_wlast]))
        m_nw0 = float(np.mean([len(w) for w in norm_next_w0]))
        m_pw0 = float(np.mean([len(w) for w in para_start_w0])) if para_start_w0 else 0.0
        m_int = float(np.mean([len(w) for w in norm_int]))
        _, p_wl_int = mannwhitneyu([len(w) for w in norm_wlast], [len(w) for w in norm_int], alternative="two-sided")
        _, p_nw0_int = mannwhitneyu([len(w) for w in norm_next_w0], [len(w) for w in norm_int], alternative="two-sided")
        _, p_pw0_int = mannwhitneyu([len(w) for w in para_start_w0], [len(w) for w in norm_int], alternative="two-sided") if para_start_w0 else (0, 1.0)
        _, p_pw0_nw0 = mannwhitneyu([len(w) for w in para_start_w0], [len(w) for w in norm_next_w0], alternative="two-sided") if para_start_w0 else (0, 1.0)
        wl_ge7 = round(100.0 * sum(1 for w in norm_wlast if len(w) >= 7) / max(len(norm_wlast), 1), 2)
        nw0_ge7 = round(100.0 * sum(1 for w in norm_next_w0 if len(w) >= 7) / max(len(norm_next_w0), 1), 2)
        pw0_ge7 = round(100.0 * sum(1 for w in para_start_w0 if len(w) >= 7) / max(len(para_start_w0), 1), 2)
        int_ge7 = round(100.0 * sum(1 for w in norm_int if len(w) >= 7) / max(len(norm_int), 1), 2)
        rho_wn, p_rho_wn = spearmanr([len(w) for w in norm_wlast], [len(w) for w in norm_next_w0])

        hyp_c = {
            "n_transitions": len(norm_wlast),
            "n_para_start_w0": len(para_start_w0),
            "mean_wlast": round(m_wl, 3),
            "mean_next_w0": round(m_nw0, 3),
            "mean_para_start_w0": round(m_pw0, 3),
            "mean_int": round(m_int, 3),
            "delta_wlast_minus_int": round(m_wl - m_int, 3),
            "delta_next_w0_minus_int": round(m_nw0 - m_int, 3),
            "delta_para_start_w0_minus_int": round(m_pw0 - m_int, 3),
            "p_mw_wlast_vs_int": float(f"{p_wl_int:.4e}"),
            "p_mw_next_w0_vs_int": float(f"{p_nw0_int:.4e}"),
            "p_mw_para_start_w0_vs_int": float(f"{p_pw0_int:.4e}"),
            "p_mw_para_start_w0_vs_next_w0": float(f"{p_pw0_nw0:.4e}"),
            "wlast_ge7_pct": wl_ge7,
            "next_w0_ge7_pct": nw0_ge7,
            "para_start_w0_ge7_pct": pw0_ge7,
            "int_ge7_pct": int_ge7,
            "wlast_nextw0_spearman_rho": round(float(rho_wn), 4),
            "wlast_nextw0_spearman_p": float(f"{p_rho_wn:.4e}"),
        }

        print(f"\n  [{subset_name}] (gap pairs={n_pp}, norm transitions={len(norm_wlast)}, para_w0={len(para_start_w0)})")
        print(f"    HypA (Split): Post StdInit={hyp_a['post_std_init_pct']}% vs Int {hyp_a['int_std_init_pct']}% (p={hyp_a['p_std_init_vs_int']:.2e}) | "
              f"Post L18={hyp_a['post_left18_pct']}% vs Int {hyp_a['int_left18_pct']}% (p={hyp_a['p_left18_vs_int']:.2e}) | "
              f"Concat Pre+Post in vocab={cat_gap_all}/{n_pp} ({hyp_a['concat_gap_in_vocab']['pct']}%) vs Adj {hyp_a['concat_adj_in_vocab']['pct']}% (p={p_cat_adj_all:.2e}) & LM-Rand {hyp_a['concat_lm_rand_in_vocab']['pct']}% (p={p_cat_lm_all:.2e})")
        print(f"    HypB (Swap):  rho(Pre,Post)={rho_pp:+.4f} (p={p_rho_pp:.2e}) vs Adj rho={rho_adj:+.4f} | "
              f"Line wlen Gap={hyp_b['gap_line_mean_wlen']} vs Norm={hyp_b['norm_line_mean_wlen']} (within-folio diff={hyp_b['within_folio_mean_wlen_diff']:+.3f}, p={p_wilc:.2e}) | "
              f"Words/line Gap={hyp_b['gap_line_mean_nwords']} vs Norm={hyp_b['norm_line_mean_nwords']}")
        print(f"    HypC (LineEnd): Wlast={m_wl:.3f} ({m_wl-m_int:+.3f}, p={p_wl_int:.2e}) -> NextW0={m_nw0:.3f} ({m_nw0-m_int:+.3f}, p={p_nw0_int:.2e}; >=7c: {nw0_ge7}%) | "
              f"ParaStartW0={m_pw0:.3f} ({m_pw0-m_int:+.3f}, p={p_pw0_int:.2e}; >=7c: {pw0_ge7}%) | Int={m_int:.3f} | rho(Wlast,NextW0)={rho_wn:+.4f}")

        return {"hyp_a_split": hyp_a, "hyp_b_swap": hyp_b, "hyp_c_normal_line_end": hyp_c, "line_char_caps": line_char_caps}

    res_full = analyze_subset("Full_IVTFF", lambda f: True)
    res_ha = analyze_subset("HerbalA_Scr1", lambda f: cur_lang.get(f) == "A" and int(re.search(r"\d+", f).group()) <= 57)
    res_q20 = analyze_subset("Stars_Q20", lambda f: int(re.search(r"\d+", f).group()) >= 103)

    # --- PART 2: Normal Line-End Greedy Word-Wrap Simulation (Wlast -> NextW0) ---
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    ital_ws = [w for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    ms_stream = list(all_p_ws)
    rng.shuffle(ms_stream)
    caps_norm = res_full["line_char_caps"]

    def sim_normal_linewrap(stream: list[str], caps: list[int], label: str) -> dict:
        wl_s, nw0_s, int_s = [], [], []
        idx = 0
        ns = len(stream)
        for base_c in caps:
            box_c = max(15, base_c + int(rng.integers(0, 5)))
            cur_len = 0
            placed = []
            while True:
                w = stream[idx % ns]
                need = len(w) if not placed else (len(w) + 1)
                if cur_len + need <= box_c or not placed:
                    placed.append(w); cur_len += need; idx += 1
                else:
                    wl_s.append(placed[-1])
                    nw0_s.append(w)
                    if len(placed) >= 3:
                        int_s.extend(placed[1:-1])
                    # Next line starts with overflow word w!
                    idx += 1
                    break
        m_wl = float(np.mean([len(w) for w in wl_s]))
        m_nw0 = float(np.mean([len(w) for w in nw0_s]))
        m_int = float(np.mean([len(w) for w in int_s]))
        _, p_wl = mannwhitneyu([len(w) for w in wl_s], [len(w) for w in int_s], alternative="two-sided")
        _, p_nw0 = mannwhitneyu([len(w) for w in nw0_s], [len(w) for w in int_s], alternative="two-sided")
        nw0_ge7 = round(100.0 * sum(1 for w in nw0_s if len(w) >= 7) / max(len(nw0_s), 1), 2)
        int_ge7 = round(100.0 * sum(1 for w in int_s if len(w) >= 7) / max(len(int_s), 1), 2)
        rho_wn, _ = spearmanr([len(w) for w in wl_s], [len(w) for w in nw0_s])
        print(
            f"  [SimLineWrap {label:15s} n={len(wl_s):4d}] Wlast={m_wl:.3f} ({m_wl-m_int:+.3f}, p={p_wl:.2e}) -> "
            f"NextW0={m_nw0:.3f} ({m_nw0-m_int:+.3f}, p={p_nw0:.2e}; >=7c: {nw0_ge7}% vs Int {int_ge7}%) | Int={m_int:.3f} | rho={rho_wn:+.4f}"
        )
        return {
            "n_transitions": len(wl_s),
            "mean_wlast": round(m_wl, 3),
            "mean_next_w0": round(m_nw0, 3),
            "mean_int": round(m_int, 3),
            "delta_wlast_minus_int": round(m_wl - m_int, 3),
            "delta_next_w0_minus_int": round(m_nw0 - m_int, 3),
            "p_mw_wlast_vs_int": float(f"{p_wl:.4e}"),
            "p_mw_next_w0_vs_int": float(f"{p_nw0:.4e}"),
            "next_w0_ge7_pct": nw0_ge7,
            "int_ge7_pct": int_ge7,
            "wlast_nextw0_spearman_rho": round(float(rho_wn), 4),
        }

    print("\n  --- Normal Line-Break Greedy Word-Wrap Simulations ---")
    sim_ms = sim_normal_linewrap(ms_stream, caps_norm, "MS408_Shuffled")
    sim_lat = sim_normal_linewrap(celsus_ws, caps_norm, "Latin_Celsus")
    sim_it = sim_normal_linewrap(ital_ws, caps_norm, "Old_Italian")

    # Strip raw cap lists before saving
    for d in (res_full, res_ha, res_q20):
        d.pop("line_char_caps", None)

    out = {
        "experiment": "Exp1100",
        "title": "Post-WordWrap Showdown: Hyp A (Split) vs Hyp B (Swap) vs Hyp C (On-the-Fly & Normal Wlast->NextW0 Audit)",
        "real_ms408": {
            "Full_IVTFF": res_full,
            "HerbalA_Scr1": res_ha,
            "Stars_Q20": res_q20,
        },
        "normal_linewrap_simulations": {
            "Sim_MS408_Shuffled": sim_ms,
            "Sim_Latin_Celsus": sim_lat,
            "Sim_Old_Italian": sim_it,
        },
    }
    out_path = ROOT / "results/exp1100_post_gap_split_vs_reorder_vs_on_the_fly_and_line_end_wordwrap.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1100()
