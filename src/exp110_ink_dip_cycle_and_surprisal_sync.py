#!/usr/bin/env python3
"""
Experiment 110: Physical Ink-Refill ("Quill Dip") Cycle Extraction vs. Out-of-Sample
`M3` Token Surprisal and Viterbi Sub-Clause Boundaries (`Model C` vs. `Model D` Physical Layer).

Uses parchment-normalized per-token ink stroke darkness extracted from `26` unobstructed
Yale Beinecke MS 408 prose scans (`data/ms408_colab_ink_dip_and_vision_objects.json`):
  [110A] Quill Ink-Dip Detection & Viterbi Sub-Clause Boundary Synchronization:
    - Restricts primary inference to line-sync-validated pages (`sync_spearman_r >= 0.35`,
      zero horizontal width leakage during line selection; all-page sensitivity reported too).
    - Detects **Quill Dip Events** (`sharp ink darkening jump Δdark_j >= +1.5σ_folio` at
      interior token `j >= 1`) and tests whether Dips align with **out-of-quire Viterbi
      sub-clause boundaries (`starts_new_subclause`, `Model C` semantic chunking)** vs.
      random interior positions (`Fisher exact p`), AND measures **inter-Dip character-span CV**
      (`narrow CV < 0.50` = mechanical ink-exhaustion clock vs. `CV >= 0.70` = variable/clause).

  [110B] Ink Darkness & Dip Probability vs. Out-of-Sample `M3` Token Surprisal:
    - Aligns each synchronized token with its strictly out-of-quire `M3` conditional surprisal
      (`bits/char`, trained on opposite quires) and tests whether Quill Dips or dark-ink
      strokes correlate with elevated lexical surprisal (`cognitive load` vs. pure mechanics).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp87_blind_folio_structural_content_prediction import _fit_training_roles_and_k9
from exp100_exemplar_folio_structural_reading_and_6state_ledger import _forward_backward_line_parse
from exp105_process_forensics_cognitive_load_and_slips import _fit_surprisal_scorer


def run_exp110() -> dict:
    print("=" * 72)
    print("EXP 110: QUILL INK-DIP CYCLE VS. VITERBI SUB-CLAUSES & M3 SURPRISAL")
    print("=" * 72)

    colab_db = json.loads((ROOT / "data/ms408_colab_ink_dip_and_vision_objects.json").read_text(encoding="utf-8"))
    ink_pages = colab_db["prose_ink_dip_pages"]

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    clean_odd = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q") in odd_q]
    clean_even = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q") in even_q]

    score_on_even = _fit_surprisal_scorer(clean_odd)
    score_on_odd = _fit_surprisal_scorer(clean_even)

    # Fit out-of-quire Viterbi sub-clause parser on non-Q20 quires (since 23/26 prose pages are Quire 20 `T`!)
    non_t_lines = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q") != "T"]
    _, peel_nt, _ = learn_unsupervised_commutation_peeler([(f, ps, set(), ws) for f, ps, ws in non_t_lines])
    role_b, _, _ = _fit_training_roles_and_k9(non_t_lines, peel_nt)
    st_pos = defaultdict(list)
    for _, ps, ws in non_t_lines:
        L = len(ws)
        for j, w in enumerate(ws):
            st_pos[peel_nt(w, bool(ps and j == 0), j == L - 1)].append(j / (L - 1))
    qs = np.quantile([float(np.mean(v)) for v in st_pos.values() if len(v) >= 5], [0.2, 0.4, 0.6, 0.8])
    r_map = {s: (role_b[s] if s in role_b else int(np.searchsorted(qs, float(np.mean(ps))))) for s, ps in st_pos.items()}

    slot_c = np.ones((5, 5), dtype=np.float64)
    trans_c = np.ones((5, 5), dtype=np.float64)
    stem_r = [Counter() for _ in range(5)]
    coda_r = defaultdict(lambda: np.ones(5, dtype=np.float64))
    for _, ps, ws in non_t_lines:
        L = len(ws)
        pr = None
        for j, w in enumerate(ws):
            st = peel_nt(w, bool(ps and j == 0), j == L - 1)
            r = r_map[st]
            slot_c[min(int(5 * j / L), 4), r] += 1.0
            stem_r[r][st] += 1.0
            coda_r[st[-1:]][r] += 1.0
            if pr is not None:
                trans_c[pr, r] += 1.0
            pr = r
    slot_p = slot_c / slot_c.sum(axis=1, keepdims=True)
    p_tr = trans_c / trans_c.sum(axis=1, keepdims=True)
    p_mg = slot_c.sum(axis=0) / slot_c.sum()
    trans_ratio = (p_tr / p_mg[None, :]) ** 0.55

    # Build lookup of ZL lines by `(folio, line_id)`
    zl_by_key = {(l.folio, l.line_id): l for l in lines if l.locus_class == "P" and len(l.tokens) >= 3}

    def _analyze_subset(min_sync_r: float) -> dict:
        dip_at_reset = dip_non_reset = nodip_at_reset = nodip_non_reset = 0
        dip_surp, nodip_surp = [], []
        all_darks, all_surps = [], []
        inter_dip_chars = []
        page_clusters = []  # list of (is_dip_arr, is_reset_arr, bpc_arr) per page for page-clustered permutation
        n_pages_used = 0

        for fol, pdata in sorted(ink_pages.items()):
            if pdata["sync_spearman_r"] < min_sync_r:
                continue
            n_pages_used += 1
            # Gather all token darkness jumps on this folio to set folio-specific +1.5 SD dip threshold
            fol_deltas = []
            for ld in pdata["lines"]:
                dk = ld["token_darkness"]
                for j in range(1, len(dk)):
                    if dk[j] > 0.05 and dk[j - 1] > 0.05:
                        fol_deltas.append(dk[j] - dk[j - 1])
            if len(fol_deltas) < 20:
                continue
            thr_dip = float(np.mean(fol_deltas) + 1.5 * np.std(fol_deltas))
            chars_since_dip = 0
            q_fol = fmeta.get(fol, {}).get("Q", "?")
            scorer = score_on_even if q_fol in even_q else score_on_odd
            pg_dips, pg_resets, pg_bpcs = [], [], []

            for ld in pdata["lines"]:
                l_obj = zl_by_key.get((fol, ld["line_id"]))
                if l_obj is None:
                    continue
                ws = [t.word for t in l_obj.tokens]
                dk = ld["token_darkness"]
                if len(ws) != len(dk) or len(ws) < 3:
                    continue
                surps = scorer(ws)
                parsed = _forward_backward_line_parse(ws, bool(l_obj.is_para_start_line), peel_nt, slot_p, trans_ratio, stem_r, coda_r)
                for j in range(1, len(ws)):
                    chars_since_dip += len(ws[j]) + 1
                    if dk[j] <= 0.05 or dk[j - 1] <= 0.05:
                        continue
                    is_dip = (dk[j] - dk[j - 1]) >= thr_dip
                    is_reset = bool(parsed[j]["starts_new_subclause"])
                    bpc = surps[j] / max(len(ws[j]), 1)
                    pg_dips.append(1 if is_dip else 0)
                    pg_resets.append(1 if is_reset else 0)
                    pg_bpcs.append(bpc)
                    all_darks.append(dk[j])
                    all_surps.append(bpc)
                    if is_dip:
                        dip_surp.append(bpc)
                        if chars_since_dip >= 5:
                            inter_dip_chars.append(chars_since_dip)
                        chars_since_dip = 0
                        if is_reset:
                            dip_at_reset += 1
                        else:
                            dip_non_reset += 1
                    else:
                        nodip_surp.append(bpc)
                        if is_reset:
                            nodip_at_reset += 1
                        else:
                            nodip_non_reset += 1
            if pg_dips:
                page_clusters.append((np.array(pg_dips, dtype=np.int8), np.array(pg_resets, dtype=np.int8), np.array(pg_bpcs, dtype=np.float64)))

        n_dips = dip_at_reset + dip_non_reset
        n_nodips = nodip_at_reset + nodip_non_reset
        _, p_dip_reset = fisher_exact([[dip_at_reset, dip_non_reset], [nodip_at_reset, nodip_non_reset]], alternative="greater") if (n_dips and n_nodips) else (1.0, 1.0)
        _, p_dip_surp = mannwhitneyu(dip_surp, nodip_surp, alternative="greater") if (dip_surp and nodip_surp) else (0.0, 1.0)

        # Page-clustered block permutation (2,000x): permute dip indicators strictly WITHIN each page
        obs_surp_diff = (float(np.mean(dip_surp)) - float(np.mean(nodip_surp))) if (dip_surp and nodip_surp) else 0.0
        obs_reset_diff = (dip_at_reset / max(n_dips, 1)) - (nodip_at_reset / max(n_nodips, 1))
        rng_p = np.random.default_rng(11023 if min_sync_r > 0 else 11029)
        ge_surp = ge_reset = 0
        for _ in range(2000):
            ds = ns = dr = nr = d_n = nd_n = 0.0
            for pdip, pres, pbpc in page_clusters:
                sh = rng_p.permutation(pdip)
                m1 = sh == 1
                m0 = ~m1
                ds += float(pbpc[m1].sum()); d_n += float(m1.sum())
                ns += float(pbpc[m0].sum()); nd_n += float(m0.sum())
                dr += float(pres[m1].sum()); nr += float(pres[m0].sum())
            if (ds / max(d_n, 1.0) - ns / max(nd_n, 1.0)) >= obs_surp_diff - 1e-12:
                ge_surp += 1
            if (dr / max(d_n, 1.0) - nr / max(nd_n, 1.0)) >= obs_reset_diff - 1e-12:
                ge_reset += 1
        p_clust_surp = (1 + ge_surp) / 2001.0
        p_clust_reset = (1 + ge_reset) / 2001.0

        r_dk_sp, p_dk_sp = spearmanr(all_darks, all_surps) if len(all_darks) >= 20 else (0.0, 1.0)
        cv_chars = float(np.std(inter_dip_chars) / max(float(np.mean(inter_dip_chars)), 1e-6)) if len(inter_dip_chars) >= 10 else 0.0
        return {
            "n_pages_used": n_pages_used,
            "n_interior_tokens": n_dips + n_nodips,
            "n_quill_dip_events": n_dips,
            "dip_rate_at_subclause_boundary": round(dip_at_reset / max(n_dips, 1), 4),
            "baseline_subclause_boundary_rate": round(nodip_at_reset / max(n_nodips, 1), 4),
            "fisher_p_dip_at_subclause_reset": float(p_dip_reset),
            "page_clustered_perm_p_dip_at_reset": round(p_clust_reset, 4),
            "dip_mean_surprisal_bpc": round(float(np.mean(dip_surp)), 4) if dip_surp else 0.0,
            "nodip_mean_surprisal_bpc": round(float(np.mean(nodip_surp)), 4) if nodip_surp else 0.0,
            "mw_p_dip_surprisal_gt_nodip": float(p_dip_surp),
            "page_clustered_perm_p_dip_surprisal": round(p_clust_surp, 4),
            "darkness_vs_surprisal_spearman_r": round(float(r_dk_sp), 4),
            "darkness_vs_surprisal_p": float(p_dk_sp),
            "mean_chars_between_dips": round(float(np.mean(inter_dip_chars)), 1) if inter_dip_chars else 0.0,
            "inter_dip_char_cv": round(cv_chars, 3),
        }

    val_res = _analyze_subset(min_sync_r=0.35)
    all_res = _analyze_subset(min_sync_r=-1.0)

    print(f"\n[110A] Validated-Sync Prose Pages (sync_r >= 0.35: {val_res['n_pages_used']} pages, {val_res['n_interior_tokens']} tokens, {val_res['n_quill_dip_events']} Dips):")
    print(f"  Quill Dip at Viterbi Sub-Clause Reset: {100*val_res['dip_rate_at_subclause_boundary']:.2f}% vs Baseline {100*val_res['baseline_subclause_boundary_rate']:.2f}% (Fisher p={val_res['fisher_p_dip_at_subclause_reset']:.4f})")
    print(f"  Quill Dip M3 Surprisal: {val_res['dip_mean_surprisal_bpc']:.4f} vs Non-Dip {val_res['nodip_mean_surprisal_bpc']:.4f} b/ch (MW p={val_res['mw_p_dip_surprisal_gt_nodip']:.4f}) | Inter-Dip Mean={val_res['mean_chars_between_dips']:.1f} chars (CV={val_res['inter_dip_char_cv']:.2f})")
    print(f"\n[110B] All-Page Sensitivity ({all_res['n_pages_used']} pages, {all_res['n_interior_tokens']} tokens, {all_res['n_quill_dip_events']} Dips):")
    print(f"  Dip at Reset: {100*all_res['dip_rate_at_subclause_boundary']:.2f}% vs {100*all_res['baseline_subclause_boundary_rate']:.2f}% (p={all_res['fisher_p_dip_at_subclause_reset']:.4f}) | Darkness↔Surprisal r={all_res['darkness_vs_surprisal_spearman_r']:+.4f} (p={all_res['darkness_vs_surprisal_p']:.4f})")

    out = {
        "110A_validated_sync_pages_ink_dip_audit": val_res,
        "110B_all_26_prose_pages_sensitivity": all_res,
    }
    out_path = ROOT / "results/exp110_ink_dip_and_surprisal_sync.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp110()
