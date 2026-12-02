#!/usr/bin/env python3
"""
Experiment 121: Sub-Clause Syntactic Archetypes vs. Authentic Medieval Recipe Clauses
(*Macer Floridus* & *Apicius* `De Re Coquinaria`).

Extends `Exp116`'s within-subclause arrow discovery by extracting the **internal role-sequence
archetypes (`R0..R4`)** of MS 408's Blind Even-Quire sub-clauses (`exp97`) and comparing them
directly against authentic medieval Latin recipe clauses (*Apicius* `204` clauses & *Macer* `2,268` lines):
  - [121A] **Clause Length & Obligatory-Core Role Profile**: Compares mean clause length,
           `R1/R2` obligatory-core presence, and top syntactic role templates (e.g., `R1->R2`,
           `R0->R1->R2`, `R1->R2->R3->R4`) across MS 408, *Macer*, and *Apicius*.
  - [121B] **Clause-Final Terminator Enrichment (`-ary` / `-m` / `-am`)**: Tests whether
           MS 408's clause-final positions (strictly interior to a line, excluding line-final `L-1`!)
           still enrich closing morphology vs. clause-medial positions (`Fisher exact p`).
"""
import json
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
from exp90_semantic_pharmacopoeia_generative_comparison import _fit_training_roles_and_k9
from exp100_exemplar_folio_structural_reading_and_6state_ledger import _forward_backward_line_parse


def run_exp121() -> dict:
    print("=" * 72)
    print("EXP 121: SUB-CLAUSE SYNTACTIC ARCHETYPES VS. MACER & APICIUS CLAUSES")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_lines = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q", "") in odd_q]
    even_lines = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q", "") in even_q]

    odd_recs = [(f, ps, set(), ws) for f, ps, ws in odd_lines]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)
    role_b, _, _ = _fit_training_roles_and_k9(odd_lines, peel_odd)
    st_pos = defaultdict(list)
    for _, ps, ws in odd_lines:
        L = len(ws)
        for j, w in enumerate(ws):
            st_pos[peel_odd(w, bool(ps and j == 0), j == L - 1)].append(j / (L - 1))
    qs = np.quantile([float(np.mean(v)) for v in st_pos.values() if len(v) >= 5], [0.2, 0.4, 0.6, 0.8])
    r_map = {s: (role_b[s] if s in role_b else int(np.searchsorted(qs, float(np.mean(ps))))) for s, ps in st_pos.items()}

    slot_c = np.ones((5, 5), dtype=np.float64)
    trans_c = np.ones((5, 5), dtype=np.float64)
    stem_r = [Counter() for _ in range(5)]
    coda_r = defaultdict(lambda: np.ones(5, dtype=np.float64))
    for _, ps, ws in odd_lines:
        L = len(ws)
        pr = None
        for j, w in enumerate(ws):
            st = peel_odd(w, bool(ps and j == 0), j == L - 1)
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

    # Extract Blind Even-Quire sub-clause role templates & strictly interior clause-final tokens!
    ms_templates = Counter()
    ms_cl_lens = []
    ms_role_pos_in_clause = [[] for _ in range(5)]
    cf_m = cf_nonm = cm_m = cm_nonm = 0
    cf_ary = cf_nonary = cm_ary = cm_nonary = 0

    for _, ps, ws in even_lines:
        L = len(ws)
        parsed = _forward_backward_line_parse(ws, ps, peel_odd, slot_p, trans_ratio, stem_r, coda_r)
        cur_w, cur_r, cur_j = [ws[0]], [parsed[0]["role_idx"]], [0]
        clauses = []
        for j in range(1, L):
            if parsed[j]["starts_new_subclause"]:
                clauses.append((cur_w, cur_r, cur_j))
                cur_w, cur_r, cur_j = [ws[j]], [parsed[j]["role_idx"]], [j]
            else:
                cur_w.append(ws[j]); cur_r.append(parsed[j]["role_idx"]); cur_j.append(j)
        clauses.append((cur_w, cur_r, cur_j))
        for cw, cr, cj in clauses:
            if len(cw) < 2:
                continue
            ms_cl_lens.append(len(cw))
            # Deduplicate consecutive identical roles to get abstract syntactic archetype (e.g. R1->R2->R4)
            arch = [cr[0]]
            for r in cr[1:]:
                if r != arch[-1]:
                    arch.append(r)
            ms_templates["->".join(f"R{r}" for r in arch)] += 1
            for idx_c, (w, r, orig_j) in enumerate(zip(cw, cr, cj)):
                ms_role_pos_in_clause[r].append(idx_c / max(len(cw) - 1, 1))
                # Strictly line-interior tokens (`0 < orig_j < L - 1`) to test clause-finality WITHOUT line-final confound!
                if 0 < orig_j < L - 1:
                    is_cf = (idx_c == len(cw) - 1)
                    is_m = w.endswith(("m", "g"))
                    is_ary = w.endswith("ary")
                    if is_cf:
                        if is_m: cf_m += 1
                        else: cf_nonm += 1
                        if is_ary: cf_ary += 1
                        else: cf_nonary += 1
                    else:
                        if is_m: cm_m += 1
                        else: cm_nonm += 1
                        if is_ary: cm_ary += 1
                        else: cm_nonary += 1

    _, p_cf_m = fisher_exact([[cf_m, cf_nonm], [cm_m, cm_nonm]], alternative="greater")
    _, p_cf_ary = fisher_exact([[cf_ary, cf_nonary], [cm_ary, cm_nonary]], alternative="greater")

    # Non-circular post-`-m/-g` slot-reset test (ZERO Viterbi boundaries used!):
    # Does the word `w_{j+1}` immediately following a strictly line-interior `-m/-g` token (`0 < j < L-2`)
    # reset to an EARLIER Odd-learned stem slot than `w_{j+1}` after a position-matched non-`-m/-g` token?
    from scipy.stats import mannwhitneyu
    odd_mean_pos = {s: float(np.mean(ps)) for s, ps in st_pos.items() if len(ps) >= 3}
    post_m_slots, post_nonm_slots = [], []
    post_m_by_bin, post_nonm_by_bin = defaultdict(list), defaultdict(list)
    for _, ps, ws in even_lines:
        L = len(ws)
        if L < 5:
            continue
        for j in range(1, L - 2):
            nxt_st = peel_odd(ws[j + 1], False, (j + 1) == L - 1)
            if nxt_st not in odd_mean_pos:
                continue
            nxt_p = odd_mean_pos[nxt_st]
            qbin = min(int(5 * j / L), 4)
            if ws[j].endswith(("m", "g")):
                post_m_slots.append(nxt_p)
                post_m_by_bin[qbin].append(nxt_p)
            else:
                post_nonm_slots.append(nxt_p)
                post_nonm_by_bin[qbin].append(nxt_p)
    _, p_noncirc_m = mannwhitneyu(post_m_slots, post_nonm_slots, alternative="less") if (post_m_slots and post_nonm_slots) else (0.0, 1.0)
    # Position-bin-matched difference (controlling for where in the line `-m/-g` occurs!)
    bin_diffs = []
    for b in range(5):
        if len(post_m_by_bin[b]) >= 5 and len(post_nonm_by_bin[b]) >= 20:
            bin_diffs.append(float(np.mean(post_m_by_bin[b]) - np.mean(post_nonm_by_bin[b])))
    pos_matched_delta = float(np.mean(bin_diffs)) if bin_diffs else 0.0

    # Compare internal role ordering against Macer & Apicius using Exp82/91 hard-frozen bijection `[2, 0, 1, 3, 4]`
    # Latin classes: 0=PREP/CONN, 1=PLANT/INGRED, 2=ACTION/VERB, 3=DISEASE/BODY, 4=DOSE/EFFECT -> mapped via `[2,0,1,3,4]`
    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    lat_map = {0: 2, 1: 0, 2: 1, 3: 3, 4: 4}  # Hard-frozen Exp82 mapping!

    def _latin_clause_profile(seqs):
        lens = []
        r_pos = [[] for _ in range(5)]
        tmps = Counter()
        for ws in seqs:
            rs = [lat_map[c] for w in ws for c in [_classify_celsus_pharma_token(w)] if c is not None]
            if len(rs) < 3:
                continue
            lens.append(len(ws))
            arch = [rs[0]]
            for r in rs[1:]:
                if r != arch[-1]:
                    arch.append(r)
            if len(arch) <= 5:
                tmps["->".join(f"R{r}" for r in arch)] += 1
            for i, r in enumerate(rs):
                r_pos[r].append(i / max(len(rs) - 1, 1))
        return float(np.mean(lens)), [round(float(np.mean(v)), 4) if v else 0.5 for v in r_pos], tmps.most_common(6)

    mac_seqs = [[w.lower() for w in (ln.split() if isinstance(ln, str) else ln) if w.isalpha()] for ch in med_db["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"] for ln in ch["lines"]]
    api_seqs = [[w.lower() for w in (ln.split() if isinstance(ln, str) else ln) if w.isalpha()] for ln in med_db["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]]
    ms_rpos = [round(float(np.mean(v)), 4) for v in ms_role_pos_in_clause]
    mac_len, mac_rpos, mac_top = _latin_clause_profile(mac_seqs)
    api_len, api_rpos, api_top = _latin_clause_profile(api_seqs)
    r_ms_mac = float(spearmanr(ms_rpos, mac_rpos)[0])
    r_ms_api = float(spearmanr(ms_rpos, api_rpos)[0])

    print(f"\n[121A] Sub-Clause Role Progression (Hard-Frozen Mapping, R0..R4 Mean In-Clause Position):")
    print(f"  MS 408 ({len(ms_cl_lens)} clauses, mean={np.mean(ms_cl_lens):.2f}w): {ms_rpos}")
    print(f"  Macer  (mean={mac_len:.2f}w)           : {mac_rpos} (r={r_ms_mac:+.3f})")
    print(f"  Apicius (mean={api_len:.2f}w)          : {api_rpos} (r={r_ms_api:+.3f})")
    print(f"  MS 408 Top-5 Templates: {ms_templates.most_common(5)}")
    print(f"\n[121B] Strictly Line-Interior Clause-Final Closing Morphology (Zero Line-Final Confound):")
    print(f"  Interior Clause-Final -m/-g: {100*cf_m/max(cf_m+cf_nonm,1):.2f}% vs Medial {100*cm_m/max(cm_m+cm_nonm,1):.2f}% (Fisher p={p_cf_m:.4e})")
    print(f"  Non-Circular Post-Interior-`-m/-g` Next-Word Slot (ZERO Viterbi): {np.mean(post_m_slots):.4f} vs Non-m {np.mean(post_nonm_slots):.4f} (pos-matched Δ={pos_matched_delta:+.4f}, MW p={p_noncirc_m:.4f}, n={len(post_m_slots)})")
    print(f"  Interior Clause-Final -ary : {100*cf_ary/max(cf_ary+cf_nonary,1):.2f}% vs Medial {100*cm_ary/max(cm_ary+cm_nonary,1):.2f}% (Fisher p={p_cf_ary:.4e})")

    out = {
        "121A_clause_archetypes_and_role_progression": {
            "ms408_n_clauses": len(ms_cl_lens),
            "ms408_mean_clause_len": round(float(np.mean(ms_cl_lens)), 2),
            "ms408_in_clause_role_positions": ms_rpos,
            "ms408_top6_templates": ms_templates.most_common(6),
            "macer_mean_clause_len": round(mac_len, 2),
            "macer_in_clause_role_positions": mac_rpos,
            "apicius_mean_clause_len": round(api_len, 2),
            "apicius_in_clause_role_positions": api_rpos,
            "role_order_spearman_ms408_vs_macer": round(r_ms_mac, 4),
            "role_order_spearman_ms408_vs_apicius": round(r_ms_api, 4),
        },
        "121B_line_interior_clause_final_terminators": {
            "interior_clause_final_m_rate": round(cf_m / max(cf_m + cf_nonm, 1), 4),
            "interior_clause_medial_m_rate": round(cm_m / max(cm_m + cm_nonm, 1), 4),
            "fisher_p_interior_clause_final_m": float(p_cf_m),
            "non_circular_post_m_n_tokens": len(post_m_slots),
            "non_circular_post_m_next_slot_mean": round(float(np.mean(post_m_slots)), 4) if post_m_slots else 0.0,
            "non_circular_post_nonm_next_slot_mean": round(float(np.mean(post_nonm_slots)), 4) if post_nonm_slots else 0.0,
            "non_circular_pos_matched_delta": round(pos_matched_delta, 4),
            "non_circular_post_m_reset_mw_p": float(p_noncirc_m),
            "interior_clause_final_ary_rate": round(cf_ary / max(cf_ary + cf_nonary, 1), 4),
            "interior_clause_medial_ary_rate": round(cm_ary / max(cm_ary + cm_nonary, 1), 4),
            "fisher_p_interior_clause_final_ary": float(p_cf_ary),
        },
    }
    (ROOT / "results/exp121_subclause_syntactic_archetypes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp121_subclause_syntactic_archetypes.json")
    return out


if __name__ == "__main__":
    run_exp121()
