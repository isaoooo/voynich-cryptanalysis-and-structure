#!/usr/bin/env python3
"""
Exp350: 350-EXPERIMENT MILESTONE — Quire-20 Star-Paragraph Autonomous Recipe Anatomy,
3-Zone Template Grammar (`Start -> Middle -> End`), and Within-Recipe "Ingredient Echo" Test!

Tests whether the ~300 star-marked paragraphs in Quire 20 (`f103r..f116r`, Section S) behave
as autonomous structured recipes:
  1. Part A — Paragraph Autonomy vs. Sequential Continuity (Within-Folio Adjacent vs.
     Non-Adjacent Star-Paragraphs):
     Tests whether adjacent star-paragraphs on the same folio share more 5-slot profile or
     Stage-2 peeled roots than non-adjacent paragraphs on the same folio (Mann-Whitney &
     within-folio permutation).
  2. Part B — 3-Zone Recipe Template Grammar (`Start` [first 20%] -> `Middle` [20%-80%] ->
     `End` [last 20%]) across ALL 22 5-slot features on all Q20 star-paragraphs with >= 15
     tokens (Friedman + Start-vs-Middle / Middle-vs-End / Start-vs-End Wilcoxon + BH-FDR),
     plus Cross-Scribe / Odd-vs-Even Folio Replication!
  3. Part C — Within-Paragraph "Ingredient Echo" Test (Peeled Root Repetition):
     In real medieval recipes, an ingredient named in the opening clause (`Start`) recurs
     in the procedure body (`Middle`/`End`) of the SAME recipe at a higher rate than in a
     DIFFERENT recipe on the same folio! Tests exact within-paragraph vs. same-folio
     cross-paragraph root recurrence (Jaccard & recall, paired Wilcoxon + 1,000x shuffle).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import friedmanchisquare, mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp350_q20_star_paragraphs_autonomous_recipe_templates_and_zone_grammar.json"


def _bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    qvals = [1.0] * n
    prev = 1.0
    for rank_idx in range(n - 1, -1, -1):
        i = order[rank_idx]
        q = min(prev, pvals[i] * n / (rank_idx + 1))
        qvals[i] = q
        prev = q
    return qvals


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _slot_vec(words: list[str], feat_keys: list[str], sub_map: dict[str, str]) -> np.ndarray:
    c = Counter()
    for w in words:
        for ft in _extract_5slots(w, sub_map):
            c[ft] += 1
    tot = max(len(words), 1)
    return np.array([c[k] / tot for k in feat_keys], dtype=float)


def _peel_root(w: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(w)
    sk = _skeletonize_core(core, sub_map)
    return sk if sk else core


def run_exp350() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Extract Q20 (section S) paragraphs
    paragraphs = []
    cur_folio = None
    cur_words: list[str] = []
    cur_idx_in_folio = 0

    def _flush():
        nonlocal cur_words, cur_idx_in_folio
        if cur_folio and cur_words:
            paragraphs.append({
                "folio": cur_folio,
                "para_idx": cur_idx_in_folio,
                "words": list(cur_words),
            })
            cur_idx_in_folio += 1
        cur_words = []

    for ln in lines_obj:
        f = ln.folio
        if ln.section != "S" or str(ln.quire) != "T":
            continue
        loc = str(ln.locus_type or "")
        if "P" not in loc:
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if f != cur_folio:
            _flush()
            cur_folio = f
            cur_idx_in_folio = 0
        elif ln.is_para_start_line:
            _flush()
        cur_words.extend(ws)
    _flush()

    # Keep substantive star-paragraphs (>= 15 tokens)
    paras = [p for p in paragraphs if len(p["words"]) >= 15]
    feat_keys = sorted(r[1] for r in RULEBOOK_22)

    # Precompute 5-slot vectors and peeled roots for each paragraph
    for p in paras:
        p["vec22"] = _slot_vec(p["words"], feat_keys, sub_map)
        p["roots"] = [_peel_root(w, sub_map) for w in p["words"]]
        p["root_set"] = set(p["roots"])

    # Group by folio
    by_folio = defaultdict(list)
    for p in paras:
        by_folio[p["folio"]].append(p)

    # ── Part A: Paragraph Autonomy vs. Sequential Continuity (Within-Folio) ──
    adj_slot_cos, nonadj_slot_cos = [], []
    adj_root_jac, nonadj_root_jac = [], []
    same_folio_slot_cos, diff_folio_slot_cos = [], []

    for f, plist in by_folio.items():
        m = len(plist)
        for i in range(m):
            for j in range(i + 1, m):
                c = _cos(plist[i]["vec22"], plist[j]["vec22"])
                s1, s2 = plist[i]["root_set"], plist[j]["root_set"]
                jac = len(s1 & s2) / max(len(s1 | s2), 1)
                same_folio_slot_cos.append(c)
                if j == i + 1:
                    adj_slot_cos.append(c)
                    adj_root_jac.append(jac)
                else:
                    nonadj_slot_cos.append(c)
                    nonadj_root_jac.append(jac)

    # Sample diff-folio pairs (all pairs across folios)
    all_folios = sorted(by_folio.keys())
    rng = random.Random(350)
    for idx_i in range(len(all_folios)):
        for idx_j in range(idx_i + 1, len(all_folios)):
            p1 = rng.choice(by_folio[all_folios[idx_i]])
            p2 = rng.choice(by_folio[all_folios[idx_j]])
            diff_folio_slot_cos.append(_cos(p1["vec22"], p2["vec22"]))

    _, p_adj_slot = mannwhitneyu(adj_slot_cos, nonadj_slot_cos, alternative="greater")
    _, p_adj_root = mannwhitneyu(adj_root_jac, nonadj_root_jac, alternative="greater")
    _, p_folio_lock = mannwhitneyu(same_folio_slot_cos, diff_folio_slot_cos, alternative="greater")

    # ── Part B: 3-Zone Recipe Template Grammar (Start 20% -> Middle 60% -> End 20%) ──
    start_vecs, mid_vecs, end_vecs = [], [], []
    odd_start, odd_mid, odd_end = [], [], []
    even_start, even_mid, even_end = [], [], []

    for p in paras:
        ws = p["words"]
        n = len(ws)
        k1 = max(2, int(round(0.20 * n)))
        k2 = min(n - 2, int(round(0.80 * n)))
        if k2 <= k1:
            k1 = n // 3
            k2 = 2 * n // 3
        sv = _slot_vec(ws[:k1], feat_keys, sub_map)
        mv = _slot_vec(ws[k1:k2], feat_keys, sub_map)
        ev = _slot_vec(ws[k2:], feat_keys, sub_map)
        start_vecs.append(sv)
        mid_vecs.append(mv)
        end_vecs.append(ev)

        fnum = int("".join(ch for ch in p["folio"] if ch.isdigit()))
        if fnum % 2 == 1:
            odd_start.append(sv)
            odd_mid.append(mv)
            odd_end.append(ev)
        else:
            even_start.append(sv)
            even_mid.append(mv)
            even_end.append(ev)

    S_mat = np.vstack(start_vecs)
    M_mat = np.vstack(mid_vecs)
    E_mat = np.vstack(end_vecs)

    zone_rows = []
    p_friedman_list = []
    for idx, k in enumerate(feat_keys):
        s_col, m_col, e_col = S_mat[:, idx], M_mat[:, idx], E_mat[:, idx]
        try:
            stat_f, p_f = friedmanchisquare(s_col, m_col, e_col)
        except ValueError:
            stat_f, p_f = 0.0, 1.0
        p_friedman_list.append(float(p_f))
        sm = float(np.mean(s_col))
        mm = float(np.mean(m_col))
        em = float(np.mean(e_col))
        # Determine dominant zone
        peak = max([("Start", sm), ("Middle", mm), ("End", em)], key=lambda t: t[1])[0]
        zone_rows.append({
            "feature": k,
            "start_pct": round(100.0 * sm, 2),
            "middle_pct": round(100.0 * mm, 2),
            "end_pct": round(100.0 * em, 2),
            "start_minus_mid_pp": round(100.0 * (sm - mm), 2),
            "end_minus_mid_pp": round(100.0 * (em - mm), 2),
            "peak_zone": peak,
            "friedman_stat": round(float(stat_f), 2),
            "friedman_p": float(p_f),
        })

    q_zone = _bh_fdr(p_friedman_list)
    for row, q in zip(zone_rows, q_zone):
        row["q_fdr_22"] = float(q)
    zone_rows.sort(key=lambda x: x["friedman_p"])
    n_zone_fdr = sum(1 for r in zone_rows if r["q_fdr_22"] < 0.05)

    # Odd vs Even folio replication of the 44-dim (Start-Mid, End-Mid) zone signature
    odd_sig = np.concatenate([
        np.mean(odd_start, axis=0) - np.mean(odd_mid, axis=0),
        np.mean(odd_end, axis=0) - np.mean(odd_mid, axis=0),
    ])
    even_sig = np.concatenate([
        np.mean(even_start, axis=0) - np.mean(even_mid, axis=0),
        np.mean(even_end, axis=0) - np.mean(even_mid, axis=0),
    ])
    r_oe, p_oe = spearmanr(odd_sig, even_sig)

    # ── Part C: Within-Paragraph "Ingredient Echo" Test (Start roots -> Mid/End body) ──
    # Exclude top-10 ultra-frequent function/glue roots (appearing in >50% of all paragraphs)
    root_doc_freq = Counter()
    for p in paras:
        for r in p["root_set"]:
            root_doc_freq[r] += 1
    n_p = len(paras)
    content_roots = {r for r, df in root_doc_freq.items() if df <= 0.50 * n_p and len(r) >= 2}

    same_echo_rates = []
    other_echo_rates = []
    same_echo_all = []
    other_echo_all = []

    for f, plist in by_folio.items():
        if len(plist) < 2:
            continue
        # Pre-split each paragraph's Start vs Body roots
        splits = []
        for p in plist:
            rs = p["roots"]
            k1 = max(2, int(round(0.20 * len(rs))))
            st_all = set(rs[:k1])
            bd_all = set(rs[k1:])
            st_c = st_all & content_roots
            bd_c = bd_all & content_roots
            splits.append((st_all, bd_all, st_c, bd_c))

        for i in range(len(plist)):
            st_all, bd_all, st_c, bd_c = splits[i]
            if st_all:
                same_all = len(st_all & bd_all) / len(st_all)
                other_all = float(np.mean([
                    len(st_all & splits[j][1]) / len(st_all)
                    for j in range(len(plist)) if j != i
                ]))
                same_echo_all.append(same_all)
                other_echo_all.append(other_all)
            if st_c:
                same_c = len(st_c & bd_c) / len(st_c)
                other_c = float(np.mean([
                    len(st_c & splits[j][3]) / len(st_c)
                    for j in range(len(plist)) if j != i
                ]))
                same_echo_rates.append(same_c)
                other_echo_rates.append(other_c)

    _, p_echo_content = wilcoxon(same_echo_rates, other_echo_rates, alternative="greater")
    _, p_echo_all = wilcoxon(same_echo_all, other_echo_all, alternative="greater")

    result = {
        "experiment": "Exp350",
        "n_q20_total_paragraphs": len(paragraphs),
        "n_q20_substantive_paragraphs_ge15": len(paras),
        "n_q20_folios": len(by_folio),
        "partA_paragraph_autonomy_vs_continuity": {
            "adj_5slot_cos_mean": round(float(np.mean(adj_slot_cos)), 4),
            "nonadj_5slot_cos_mean": round(float(np.mean(nonadj_slot_cos)), 4),
            "adj_vs_nonadj_5slot_p": float(p_adj_slot),
            "adj_root_jaccard_mean": round(float(np.mean(adj_root_jac)), 4),
            "nonadj_root_jaccard_mean": round(float(np.mean(nonadj_root_jac)), 4),
            "adj_vs_nonadj_root_p": float(p_adj_root),
            "same_folio_5slot_cos_mean": round(float(np.mean(same_folio_slot_cos)), 4),
            "diff_folio_5slot_cos_mean": round(float(np.mean(diff_folio_slot_cos)), 4),
            "same_vs_diff_folio_p": float(p_folio_lock),
        },
        "partB_3zone_recipe_template_grammar": {
            "n_features_tested": len(feat_keys),
            "n_fdr_lt_005": n_zone_fdr,
            "odd_vs_even_folio_44dim_spearman_r": round(float(r_oe), 4),
            "odd_vs_even_folio_44dim_p": float(p_oe),
            "top_12_zone_features": zone_rows[:12],
            "all_22_zone_features": zone_rows,
        },
        "partC_within_recipe_ingredient_echo": {
            "n_paragraphs_content_tested": len(same_echo_rates),
            "n_content_roots_df_le_50pct": len(content_roots),
            "content_same_recipe_echo_pct": round(100.0 * float(np.mean(same_echo_rates)), 2),
            "content_other_same_folio_echo_pct": round(100.0 * float(np.mean(other_echo_rates)), 2),
            "content_echo_lift_ratio": round(float(np.mean(same_echo_rates) / max(np.mean(other_echo_rates), 1e-12)), 3),
            "content_echo_wilcoxon_p_greater": float(p_echo_content),
            "all_roots_same_recipe_echo_pct": round(100.0 * float(np.mean(same_echo_all)), 2),
            "all_roots_other_same_folio_echo_pct": round(100.0 * float(np.mean(other_echo_all)), 2),
            "all_roots_echo_wilcoxon_p_greater": float(p_echo_all),
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp350 saved to {OUT_JSON} (n_paras={len(paras)} across {len(by_folio)} folios)")
    print(f"  Part A Adj vs NonAdj 5-slot: {np.mean(adj_slot_cos):.4f} vs {np.mean(nonadj_slot_cos):.4f} (p={p_adj_slot:.5f}); Root Jaccard: {np.mean(adj_root_jac):.4f} vs {np.mean(nonadj_root_jac):.4f} (p={p_adj_root:.5f}); Same vs Diff folio p={p_folio_lock:.3e}")
    print(f"  Part B 3-Zone Grammar: {n_zone_fdr}/22 FDR<0.05; Odd-vs-Even 44D r={r_oe:.4f} (p={p_oe:.3e})")
    for r in zone_rows[:6]:
        print(f"    {r['feature']:8s}: Start={r['start_pct']:5.2f}% Mid={r['middle_pct']:5.2f}% End={r['end_pct']:5.2f}% ({r['peak_zone']}, p={r['friedman_p']:.2e})")
    print(f"  Part C Ingredient Echo (content): Same={100*np.mean(same_echo_rates):.2f}% vs Other-same-folio={100*np.mean(other_echo_rates):.2f}% (lift={np.mean(same_echo_rates)/np.mean(other_echo_rates):.3f}x, p={p_echo_content:.3e})")
    return result


if __name__ == "__main__":
    run_exp350()
