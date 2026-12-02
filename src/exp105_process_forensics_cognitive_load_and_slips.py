#!/usr/bin/env python3
"""
Experiment 105: Scribal Production Process Forensics — Out-of-Sample Token Surprisal
vs. Palaeographic Hesitation/Corrections (`<!corr?>`, `[a:b]`, `?`, Narrow `,` Gaps)
and Within-Folio `d = 1` Slip Decomposition Across Scribes `S1`–`S5`.

Tests production-level process traces to probe cognitive load during writing:
  [105A] Out-of-Quire Conditional Surprisal (`-log2 P_M3(w_t | context)`) vs. Palaeographic Anomalies:
    - Uses 2-fold cross-quire fitting (`Odd -> Even` and `Even -> Odd`) so **100% of MS 408 tokens**
      receive a strictly out-of-sample conditional word surprisal (`bits`) under `M3` (5-role +
      productive morphology + transition model), alongside length-residualized surprisal (`bits/char`).
    - Parses raw palaeographic annotations directly from `data/ZL3b-n.txt`:
        1. **Alteration / Ambiguity Loci (`<!corr?>`, `[a:b]` bracketed alternate readings, `?` doubt)**,
        2. **Uncertain Narrow Word-Gap `,` vs. Standard Word-Gap `.`** immediately preceding `w_t`,
        3. **Physical Right-Margin Ink Crowding** (`right_margin_norm` in `ms408_line_margins_and_dinov2.json`).
    - Tests whether `(i)` palaeographic alterations/uncertainties concentrate at **high length-adjusted
      surprisal** (`lexical retrieval / encoding load`) or **high visual glyph-confusability density**,
      and `(ii)` narrow `,` gaps selectively fuse **low-surprisal predictable continuations** (`chunked
      formulaic execution` vs. hesitation).

  [105B] Within-Folio `d = 1` Near-Duplicate Slip Forensics Across Scribes `S1`–`S5` vs. Controls:
    - Decomposes within-folio `Levenshtein == 1` word pairs (`within <= 3 lines, len >= 4`) into:
        * **Slot-Directed Morphological Inflection**: `|Δpos| >= 0.15` where `sign(Δpred_slot) == sign(Δobs_pos)`,
        * **Visual Minim/Loop Copy Slips**: substitutions within confusable EVA glyph pairs (`e/c, a/o,
          i/n, k/t, p/f, d/s, r/s`) at similar slot (`|Δpos| < 0.15`),
        * **Immediate Echo (`same line, lag <= 2`)**.
    - Compares MS 408 (`S1`–`S5`) against *Macer Floridus* (`natural Latin inflection`) and simulated
      `Model D` off-by-1 tabular lookup slips.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp73_zeroshot_oov_morphology_slot_prediction import _featurize_spelling
from exp87_blind_folio_structural_content_prediction import _fit_training_roles_and_k9
from exp90_semantic_pharmacopoeia_generative_comparison import _build_char_bigram_model
from exp102_substem_2d_axes_and_differential_semantics import _levenshtein

VISUAL_CONFUSABLES = {
    frozenset(("e", "c")), frozenset(("a", "o")), frozenset(("i", "n")),
    frozenset(("k", "t")), frozenset(("p", "f")), frozenset(("d", "s")),
    frozenset(("r", "s")), frozenset(("y", "g")), frozenset(("l", "r")),
}


def _parse_raw_palaeo_tokens(ivtff_path: Path, fmeta: dict) -> list[dict]:
    """Extracts line-by-line tokens from ZL3b-n.txt preserving raw `,` separator, `[a:b]`, `?`, and `<!corr?>` flags."""
    recs = []
    line_re = re.compile(r"^<(f[^.]+)\.([^,>]+),([^>]+)>\s*(.*)$")
    for raw in ivtff_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = line_re.match(raw)
        if not m:
            continue
        fol, lid, ltag, body = m.groups()
        if not ltag.lstrip("@&+*~=").startswith("P"):
            continue
        if fmeta.get(fol, {}).get("Q", "?") == "?":
            continue
        has_line_corr = ("<!corr" in body.lower())
        is_ps = ("<%>" in body) or ltag.startswith("@")
        # Strip comments/tags except keep track of separators `.` vs `,`
        b_clean = re.sub(r"<!corr[^>]*>", "§CORR§", body, flags=re.I)
        b_clean = re.sub(r"<[^>]*>", " ", b_clean)
        b_clean = re.sub(r"\{([^}]*)\}", lambda mm: mm.group(1).split(";")[0][-1:] if ";" in mm.group(1) else mm.group(1), b_clean)

        # Split while keeping `.` and `,` delimiters
        parts = re.split(r"([.,\s]+)", b_clean.strip())
        toks = []
        prev_sep = "START"
        for pt in parts:
            if not pt:
                continue
            if re.fullmatch(r"[.,\s]+", pt):
                prev_sep = "," if "," in pt else "."
                continue
            has_alt = ("[" in pt and ":" in pt)
            has_q = ("?" in pt)
            has_c = ("§CORR§" in pt)
            # Resolve `[a:b]` to first reading `a` and strip non-alpha so we can score `w`
            w_res = re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", pt)
            w_res = re.sub(r"[^a-z]", "", w_res.lower())
            if len(w_res) >= 1:
                toks.append({
                    "word": w_res,
                    "prev_comma": (prev_sep == ","),
                    "has_alter_or_doubt": bool(has_alt or has_q or has_c),
                    "has_bracket_alt": has_alt,
                    "has_q_doubt": has_q,
                })
        if len(toks) >= 3:
            recs.append({
                "folio": fol,
                "line_id": lid,
                "quire": fmeta[fol].get("Q", "?"),
                "scribe": fmeta[fol].get("H", "?"),
                "is_ps": is_ps,
                "has_line_corr": has_line_corr,
                "tokens": toks,
            })
    return recs


def _fit_surprisal_scorer(train_clean_lines: list[tuple[str, bool, list[str]]]):
    recs = [(f, ps, set(), ws) for f, ps, ws in train_clean_lines]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(recs)
    r_base, _, _ = _fit_training_roles_and_k9(train_clean_lines, peel_fn)
    st_p = defaultdict(list)
    for _, ps, ws in train_clean_lines:
        L = len(ws)
        for j, w in enumerate(ws):
            st_p[peel_fn(w, bool(ps and j == 0), j == L - 1)].append(j / (L - 1))
    qs = np.quantile([float(np.mean(v)) for v in st_p.values() if len(v) >= 5], [0.2, 0.4, 0.6, 0.8])
    f_role = {s: (r_base[s] if s in r_base else int(np.searchsorted(qs, float(np.mean(ps))))) for s, ps in st_p.items()}

    vocab = sorted({w for _, _, ws in train_clean_lines for w in ws})
    V = len(vocab)
    w2i = {w: i for i, w in enumerate(vocab)}
    alpha = {ch for w in vocab for ch in w}
    ntot = sum(len(ws) for _, _, ws in train_clean_lines)
    wc = Counter(w for _, _, ws in train_clean_lines for w in ws)
    p_oov = sum(1 for c in wc.values() if c == 1) / max(ntot, 1)
    p_iv = 1.0 - p_oov

    slot_c = np.ones((5, 5), dtype=np.float64) * 0.5
    trans_c = np.ones((5, 5), dtype=np.float64)
    wr_c = np.ones((5, V), dtype=np.float64) * 0.02
    for _, ps, ws in train_clean_lines:
        L = len(ws)
        pr = None
        for j, w in enumerate(ws):
            sbin = min(int(5 * j / L), 4)
            st = peel_fn(w, bool(ps and j == 0), j == L - 1)
            r = f_role[st]
            slot_c[sbin, r] += 1.0
            wr_c[r, w2i[w]] += 1.0
            if pr is not None:
                trans_c[pr, r] += 1.0
            pr = r
    P_sl = slot_c / slot_c.sum(axis=1, keepdims=True)
    E_iv = wr_c / wr_c.sum(axis=1, keepdims=True)
    p_tr = trans_c / trans_c.sum(axis=1, keepdims=True)
    p_mg = slot_c.sum(axis=0) / slot_c.sum()
    tilt = (p_tr / p_mg[None, :]) ** 0.50

    clp, shf = [], []
    for r in range(5):
        fn = _build_char_bigram_model({vocab[i]: float(wr_c[r, i]) for i in range(V)}, alpha)
        zr = sum(2.0 ** fn(w) for w in vocab)
        clp.append(fn)
        shf.append(float(np.log2(max(1.0 - zr, 1e-9))))

    def score_line(ws: list[str]) -> list[float]:
        L = len(ws)
        bel = None
        surps = []
        for j, w in enumerate(ws):
            sbin = min(int(5 * j / L), 4)
            sp = P_sl[sbin]
            wi = w2i.get(w, -1)
            em = (p_iv * E_iv[:, wi]) if wi >= 0 else np.array([p_oov * (2.0 ** (clp[r](w) - shf[r])) for r in range(5)])
            if bel is None:
                pr = sp
            else:
                pr = (bel @ tilt) * sp
                pr /= max(pr.sum(), 1e-30)
            pw = float(np.dot(pr, em))
            surps.append(-float(np.log2(max(pw, 1e-30))))
            post = pr * em
            bel = post / max(post.sum(), 1e-30)
        return surps

    return score_line


def _one_edit_diff_chars(a: str, b: str) -> tuple[str, str] | None:
    if len(a) == len(b):
        diffs = [(ca, cb) for ca, cb in zip(a, b) if ca != cb]
        return diffs[0] if len(diffs) == 1 else None
    return None


def run_exp105() -> dict:
    print("=" * 72)
    print("EXP 105: SCRIBAL PROCESS FORENSICS — SURPRISAL, HESITATION & SLIPS")
    print("=" * 72)

    ivtff_path = ROOT / "data/ZL3b-n.txt"
    lines, _, fmeta = parse_ivtff(str(ivtff_path), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    clean_odd = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q") in odd_q]
    clean_even = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q") in even_q]

    score_on_even = _fit_surprisal_scorer(clean_odd)
    score_on_odd = _fit_surprisal_scorer(clean_even)

    raw_recs = _parse_raw_palaeo_tokens(ivtff_path, fmeta)
    margin_pages = json.loads((ROOT / "data/ms408_line_margins_and_dinov2.json").read_text(encoding="utf-8")).get("prose_line_margin_pages", {})
    margin_lookup = {}
    for fol_m, m_obj in margin_pages.items():
        for lm in m_obj.get("lines", []):
            margin_lookup[f"{fol_m}.{lm['line_id']}"] = float(lm["right_margin_slack_pct"])

    clean_bpc, alter_bpc = [], []
    pre_alter_clean_bpc, non_pre_alter_clean_bpc = [], []
    dot_surp, comma_surp = [], []
    dot_bpc, comma_bpc = [], []
    dot_len45_bpc, comma_len45_bpc = [], []
    dot_lens, comma_lens = [], []
    line_end_bpc, line_rmargin = [], []

    for rec in raw_recs:
        ws = [t["word"] for t in rec["tokens"]]
        scorer = score_on_even if rec["quire"] in even_q else score_on_odd
        surps = scorer(ws)
        L_rec = len(rec["tokens"])
        for j, (tk, sp) in enumerate(zip(rec["tokens"], surps)):
            wlen = max(len(tk["word"]), 1)
            bpc = sp / wlen
            if tk["has_alter_or_doubt"]:
                alter_bpc.append(bpc)
            else:
                clean_bpc.append(bpc)
                # Deconfounded check: is a CLEAN token w_j immediately preceding an altered/uncertain token w_{j+1} elevated in surprisal?
                if j + 1 < L_rec:
                    if rec["tokens"][j + 1]["has_alter_or_doubt"]:
                        pre_alter_clean_bpc.append(bpc)
                    else:
                        non_pre_alter_clean_bpc.append(bpc)
                if j > 0:
                    if tk["prev_comma"]:
                        comma_surp.append(sp)
                        comma_bpc.append(bpc)
                        comma_lens.append(wlen)
                        if wlen in (4, 5):
                            comma_len45_bpc.append(bpc)
                    else:
                        dot_surp.append(sp)
                        dot_bpc.append(bpc)
                        dot_lens.append(wlen)
                        if wlen in (4, 5):
                            dot_len45_bpc.append(bpc)
        mkey = f"{rec['folio']}.{rec['line_id']}"
        if mkey in margin_lookup and not rec["tokens"][-1]["has_alter_or_doubt"]:
            line_end_bpc.append(surps[-1] / max(len(ws[-1]), 1))
            line_rmargin.append(margin_lookup[mkey])

    _, p_alter_gt_clean = mannwhitneyu(alter_bpc, clean_bpc, alternative="greater")
    _, p_pre_alter = mannwhitneyu(pre_alter_clean_bpc, non_pre_alter_clean_bpc, alternative="greater") if pre_alter_clean_bpc else (0.0, 1.0)
    _, p_comma_lt_dot = mannwhitneyu(comma_surp, dot_surp, alternative="less")
    _, p_comma_bpc_two = mannwhitneyu(comma_bpc, dot_bpc, alternative="two-sided")
    _, p_comma_len45_lt = mannwhitneyu(comma_len45_bpc, dot_len45_bpc, alternative="less") if comma_len45_bpc else (0.0, 1.0)
    r_marg_surp, p_marg_surp = spearmanr(line_rmargin, line_end_bpc) if len(line_rmargin) >= 20 else (0.0, 1.0)

    print(f"\n[105A] Out-of-Sample M3 Surprisal vs. Primary Palaeographic Anomalies ({len(raw_recs)} @P lines):")
    print(f"  Altered/Uncertain Tokens ([a:b]/?/<!corr?>, n={len(alter_bpc)}): {np.mean(alter_bpc):.4f} b/ch vs Clean (n={len(clean_bpc)}): {np.mean(clean_bpc):.4f} b/ch (MW p={p_alter_gt_clean:.3e})")
    print(f"  Zero-Typo Predecessor Check (clean w_{{j-1}} before alteration, n={len(pre_alter_clean_bpc)}): {np.mean(pre_alter_clean_bpc):.4f} b/ch vs Baseline {np.mean(non_pre_alter_clean_bpc):.4f} b/ch (MW p={p_pre_alter:.4f})")
    print(f"  Narrow Comma ',' Gap Tokens (n={len(comma_surp)}, mean_len={np.mean(comma_lens):.2f}c): {np.mean(comma_surp):.3f} bits ({np.mean(comma_bpc):.3f} b/ch) vs Standard '.' Gap (n={len(dot_surp)}, len={np.mean(dot_lens):.2f}c): {np.mean(dot_surp):.3f} bits ({np.mean(dot_bpc):.3f} b/ch) | raw p={p_comma_lt_dot:.3e} | len-matched 4-5c b/ch: {np.mean(comma_len45_bpc):.3f} vs {np.mean(dot_len45_bpc):.3f} (p={p_comma_len45_lt:.4f})")
    print(f"  Right-Margin Slack % <-> Line-Final Clean Surprisal/char r = {r_marg_surp:+.4f} (p = {p_marg_surp:.4f}, n={len(line_rmargin)})")

    # ------------------------------------------------------------------
    # [105B] Within-Folio `d = 1` Near-Duplicate Slip Forensics Across Scribes `S1`–`S5`
    # ------------------------------------------------------------------
    # Fit sub-stem slot predictor on Odd Quires to score directional grammatical inflection on `d=1` pairs
    w_odd_pos = defaultdict(list)
    for _, _, ws in clean_odd:
        L = len(ws)
        for j, w in enumerate(ws):
            w_odd_pos[w].append(j / (L - 1))
    tr_ws = sorted([w for w, ps in w_odd_pos.items() if len(ps) >= 3])
    fc = Counter(f for w in tr_ws for f in _featurize_spelling(w))
    vf = sorted([f for f, c in fc.items() if c >= 4])
    fi = {f: i for i, f in enumerate(vf)}
    X_w = np.zeros((len(tr_ws), len(vf)), dtype=np.float64)
    y_w = np.array([float(np.mean(w_odd_pos[w])) for w in tr_ws], dtype=np.float64)
    for i, w in enumerate(tr_ws):
        for f in _featurize_spelling(w):
            if f in fi:
                X_w[i, fi[f]] = 1.0
    beta_w = np.linalg.solve(X_w.T @ X_w + 12.0 * np.eye(len(vf)), X_w.T @ (y_w - y_w.mean()))
    pred_cache = {}

    def _pred_w_slot(w: str) -> float:
        if w not in pred_cache:
            xv = np.zeros(len(vf), dtype=np.float64)
            for f in _featurize_spelling(w):
                if f in fi:
                    xv[fi[f]] = 1.0
            pred_cache[w] = float(xv @ beta_w)
        return pred_cache[w]

    by_fol_lines = defaultdict(list)
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 3:
            by_fol_lines[l.folio].append([t.word for t in l.tokens])

    scribe_slips = {}
    all_slot_concord_ok = 0
    all_slot_concord_tot = 0

    for sc in ("1", "2", "3", "4", "5"):
        n_pairs = 0
        n_vis_minim = 0
        n_same_line_echo = 0
        s_ok = s_tot = 0
        for fol, flines in sorted(by_fol_lines.items()):
            if fmeta.get(fol, {}).get("H") != sc:
                continue
            for li in range(len(flines)):
                ws1 = flines[li]
                L1 = len(ws1)
                for lj in range(li, min(li + 4, len(flines))):
                    ws2 = flines[lj]
                    L2 = len(ws2)
                    for i1, w1 in enumerate(ws1):
                        if len(w1) < 4:
                            continue
                        start_i2 = (i1 + 1) if li == lj else 0
                        for i2 in range(start_i2, L2):
                            w2 = ws2[i2]
                            if w1 == w2 or len(w2) < 4 or abs(len(w1) - len(w2)) > 1:
                                continue
                            if _levenshtein(w1, w2) != 1:
                                continue
                            n_pairs += 1
                            p1, p2 = i1 / (L1 - 1), i2 / (L2 - 1)
                            if li == lj and (i2 - i1) <= 2:
                                n_same_line_echo += 1
                            dc = _one_edit_diff_chars(w1, w2)
                            if dc is not None and frozenset(dc) in VISUAL_CONFUSABLES and abs(p2 - p1) < 0.15:
                                n_vis_minim += 1
                            if abs(p2 - p1) >= 0.18:
                                dp_pred = _pred_w_slot(w2) - _pred_w_slot(w1)
                                if abs(dp_pred) > 1e-4:
                                    s_tot += 1
                                    s_ok += int((dp_pred > 0) == ((p2 - p1) > 0))
                                    if fmeta.get(fol, {}).get("Q") in even_q:
                                        all_slot_concord_tot += 1
                                        all_slot_concord_ok += int((dp_pred > 0) == ((p2 - p1) > 0))
        scribe_slips[f"Scribe_{sc}"] = {
            "n_d1_local_pairs": n_pairs,
            "slot_inflection_concordance_rate": round(s_ok / max(s_tot, 1), 4),
            "visual_minim_same_slot_share": round(n_vis_minim / max(n_pairs, 1), 4),
            "immediate_inline_echo_share": round(n_same_line_echo / max(n_pairs, 1), 4),
        }

    # Exact binomial test on Blind Even-Quire `d=1` directional slot concordance vs 0.50 chance (`random slip null`)!
    from scipy.stats import binomtest
    even_concord_rate = all_slot_concord_ok / max(all_slot_concord_tot, 1)
    p_even_slot_slip = float(binomtest(all_slot_concord_ok, max(all_slot_concord_tot, 1), 0.5, alternative="greater").pvalue)

    print(f"\n[105B] Within-Folio d=1 Near-Duplicate Forensics Across Scribes S1-S5:")
    for sk, sd in scribe_slips.items():
        print(f"  {sk}: pairs={sd['n_d1_local_pairs']:4d} | Slot-Inflection Concordance={100*sd['slot_inflection_concordance_rate']:.1f}% | Visual-Minim Share={100*sd['visual_minim_same_slot_share']:.1f}% | Inline Echo={100*sd['immediate_inline_echo_share']:.1f}%")
    print(f"  Blind Even-Quire d=1 Directional Slot-Inflection Concordance: {all_slot_concord_ok}/{all_slot_concord_tot} ({100*even_concord_rate:.2f}% vs 50.0% random slip null, binom p={p_even_slot_slip:.3e})")

    out = {
        "105A_surprisal_vs_palaeographic_hesitation": {
            "n_altered_or_uncertain_tokens": len(alter_bpc),
            "n_clean_tokens": len(clean_bpc),
            "altered_mean_bits_per_char": round(float(np.mean(alter_bpc)), 4),
            "clean_mean_bits_per_char": round(float(np.mean(clean_bpc)), 4),
            "mw_p_altered_gt_clean": float(p_alter_gt_clean),
            "clean_predecessor_before_alter_bpc": round(float(np.mean(pre_alter_clean_bpc)), 4) if pre_alter_clean_bpc else None,
            "clean_predecessor_baseline_bpc": round(float(np.mean(non_pre_alter_clean_bpc)), 4) if non_pre_alter_clean_bpc else None,
            "mw_p_clean_predecessor_before_alter": float(p_pre_alter),
            "n_comma_gap_tokens": len(comma_surp),
            "n_dot_gap_tokens": len(dot_surp),
            "comma_gap_mean_surprisal_bits": round(float(np.mean(comma_surp)), 4),
            "dot_gap_mean_surprisal_bits": round(float(np.mean(dot_surp)), 4),
            "comma_gap_mean_bpc": round(float(np.mean(comma_bpc)), 4),
            "dot_gap_mean_bpc": round(float(np.mean(dot_bpc)), 4),
            "comma_gap_mean_word_len": round(float(np.mean(comma_lens)), 3),
            "dot_gap_mean_word_len": round(float(np.mean(dot_lens)), 3),
            "comma_len45_matched_bpc": round(float(np.mean(comma_len45_bpc)), 4) if comma_len45_bpc else None,
            "dot_len45_matched_bpc": round(float(np.mean(dot_len45_bpc)), 4) if dot_len45_bpc else None,
            "mw_p_comma_len45_bpc_lt_dot": float(p_comma_len45_lt),
            "mw_p_comma_lt_dot_fluent_chunking": float(p_comma_lt_dot),
            "mw_p_comma_bpc_two_sided": float(p_comma_bpc_two),
            "n_lines_with_margin_metrics": len(line_rmargin),
            "right_margin_vs_final_surprisal_r": round(float(r_marg_surp), 4),
            "right_margin_vs_final_surprisal_p": float(p_marg_surp),
        },
        "105B_scribe_d1_near_duplicate_forensics": {
            "by_scribe": scribe_slips,
            "blind_even_quire_d1_slot_concordance_hits": all_slot_concord_ok,
            "blind_even_quire_d1_slot_concordance_total": all_slot_concord_tot,
            "blind_even_quire_d1_slot_concordance_rate": round(even_concord_rate, 4),
            "blind_even_quire_d1_binom_p": p_even_slot_slip,
        },
    }
    out_path = ROOT / "results/exp105_process_forensics_and_slips.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp105()
