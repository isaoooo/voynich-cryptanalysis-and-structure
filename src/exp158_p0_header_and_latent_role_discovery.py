#!/usr/bin/env python3
"""
Experiment 158 (Phase 8): @P0 Paragraph-Header Functional Hypothesis Test,
@P0-Conditioned Logit kNN-LM & Unsupervised Latent Role Discovery (K = 2..32)
Across Currier A and B.

158A (Colab GPU): Tests whether conditioning the logit-space kNN-LM on `<dialect, is_para_start>`
      drops the 5-fold 1D-CNN critic AUROC from Exp149's 0.9851 and identifies remaining saliency.
158B (Local CPU): Directly tests the "Paragraph-Initial Word = Functional Header" hypothesis:
      Do paragraph-initial words (`@P0, w_0`) predict the paragraph's Currier dialect & section
      MORE strongly than matched interior words of the exact same paragraph on Blind Even Quires?
158C (Local CPU): Unsupervised Latent Role Discovery across K in {2, 4, 6, 8, 12, 16, 24, 32}
      testing cross-dialect (Currier A -> Currier B) role-slot preservation on blind Even Quires.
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


def run_exp158() -> dict:
    print("=" * 72)
    print("EXP 158 (PHASE 8): @P0 HEADER TEST, @P0 kNN-LM & LATENT ROLES K=2..32")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v710_phase8_suite.json").read_text(encoding="utf-8"))
    g158 = gpu["GPU_158_p0_conditioned_knn_lm"]
    print(f"  [158A @P0-Conditioned kNN-LM] 1D-CNN AUROC={g158['p0_conditioned_knn_cnn_auroc']:.4f} | Top Saliency={[x['ngram'] for x in g158['top_remaining_saliency_4grams'][:6]]}")

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}

    # [158B] Paragraph-Initial (@P0 w_0) vs Matched Interior Word (w_mid) Section & Dialect Predictability!
    # Use 2-char prefix + 2-char suffix features learned strictly on Odd Quires so OOV @P0 words are handled fairly!
    odd_pref_d = defaultdict(Counter)
    odd_suf_d = defaultdict(Counter)
    odd_pref_s = defaultdict(Counter)
    odd_suf_s = defaultdict(Counter)
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 3 or fmeta.get(l.folio, {}).get("Q", "") not in odd_q:
            continue
        d = fmeta.get(l.folio, {}).get("L", "B")
        s = fmeta.get(l.folio, {}).get("I", "U")
        for t in l.tokens:
            w = t.word
            if len(w) >= 3:
                odd_pref_d[w[:2]][d] += 1; odd_suf_d[w[-2:]][d] += 1
                odd_pref_s[w[:2]][s] += 1; odd_suf_s[w[-2:]][s] += 1

    def _pred_label(w, p_map, s_map):
        sc = Counter()
        for k, v in p_map.get(w[:2], {}).items(): sc[k] += v
        for k, v in s_map.get(w[-2:], {}).items(): sc[k] += v
        return sc.most_common(1)[0][0] if sc else None

    p0_d_ok, p0_s_ok, mid_d_ok, mid_s_ok, n_para = 0, 0, 0, 0, 0
    for l in lines:
        if l.locus_class != "P" or not l.is_para_start_line or len(l.tokens) < 4:
            continue
        if fmeta.get(l.folio, {}).get("Q", "") not in even_q:
            continue
        d = fmeta.get(l.folio, {}).get("L", "B")
        s = fmeta.get(l.folio, {}).get("I", "U")
        w0 = l.tokens[0].word
        wmid = l.tokens[len(l.tokens) // 2].word
        if len(w0) < 3 or len(wmid) < 3:
            continue
        n_para += 1
        if _pred_label(w0, odd_pref_d, odd_suf_d) == d: p0_d_ok += 1
        if _pred_label(wmid, odd_pref_d, odd_suf_d) == d: mid_d_ok += 1
        if _pred_label(w0, odd_pref_s, odd_suf_s) == s: p0_s_ok += 1
        if _pred_label(wmid, odd_pref_s, odd_suf_s) == s: mid_s_ok += 1

    _, p_sec_header = fisher_exact([[p0_s_ok, n_para - p0_s_ok], [mid_s_ok, n_para - mid_s_ok]])
    _, p_dial_header = fisher_exact([[p0_d_ok, n_para - p0_d_ok], [mid_d_ok, n_para - mid_d_ok]])
    res_158b = {
        "n_blind_even_paragraphs": n_para,
        "p0_word_section_acc_pct": round(100.0 * p0_s_ok / max(n_para, 1), 2),
        "interior_word_section_acc_pct": round(100.0 * mid_s_ok / max(n_para, 1), 2),
        "section_header_vs_interior_fisher_p": float(p_sec_header),
        "p0_word_dialect_acc_pct": round(100.0 * p0_d_ok / max(n_para, 1), 2),
        "interior_word_dialect_acc_pct": round(100.0 * mid_d_ok / max(n_para, 1), 2),
        "dialect_header_vs_interior_fisher_p": float(p_dial_header),
    }
    print(f"  [158B @P0 Header Test (n={n_para} Even paras)] Section Acc: @P0={res_158b['p0_word_section_acc_pct']}% vs Interior={res_158b['interior_word_section_acc_pct']}% (p={p_sec_header:.3f}) | Dialect: @P0={res_158b['p0_word_dialect_acc_pct']}% vs Interior={res_158b['interior_word_dialect_acc_pct']}% (p={p_dial_header:.3f})")

    # [158C] Unsupervised Latent Role Discovery K in {2, 4, 6, 8, 12, 16, 24, 32} (Currier A -> B transfer!)
    # Cluster top-200 shared Odd words by their 5-slot + neighbor distribution, check mean cluster slot correlation A vs B on Even!
    pos_a, pos_b = defaultdict(list), defaultdict(list)
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 2: continue
        L = len(l.tokens)
        d = fmeta.get(l.folio, {}).get("L", "B")
        q = fmeta.get(l.folio, {}).get("Q", "")
        for j, t in enumerate(l.tokens):
            if q in odd_q:
                (pos_a if d == "A" else pos_b)[t.word].append(j / (L - 1))
    shared_w = sorted([w for w in pos_a if len(pos_a[w]) >= 5 and len(pos_b[w]) >= 5])
    # Quantile-based K-role assignment strictly from Currier-A Odd positions -> evaluate on Currier-B Blind Even!
    even_pos_b = defaultdict(list)
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 2: continue
        if fmeta.get(l.folio, {}).get("Q", "") in even_q and fmeta.get(l.folio, {}).get("L", "") == "B":
            L = len(l.tokens)
            for j, t in enumerate(l.tokens):
                even_pos_b[t.word].append(j / (L - 1))
    eval_w = [w for w in shared_w if len(even_pos_b[w]) >= 3]
    a_means = np.array([float(np.mean(pos_a[w])) for w in eval_w])
    b_even_means = np.array([float(np.mean(even_pos_b[w])) for w in eval_w])
    role_sweep = {}
    for K in (2, 4, 6, 8, 12, 16, 24, 32):
        qs = np.quantile(a_means, np.linspace(0, 1, K + 1))
        cls_id = np.clip(np.searchsorted(qs[1:-1], a_means), 0, K - 1)
        r_k, p_k = spearmanr(cls_id, b_even_means)
        role_sweep[f"K={K}"] = {"currierA_to_blind_even_B_spearman_r": round(float(r_k), 4), "p_value": float(p_k)}
    print(f"  [158C Latent Roles K=2..32 (n={len(eval_w)} shared A->BlindEven B)] K=4 r={role_sweep['K=4']['currierA_to_blind_even_B_spearman_r']:+.4f} | K=8 r={role_sweep['K=8']['currierA_to_blind_even_B_spearman_r']:+.4f} | K=16 r={role_sweep['K=16']['currierA_to_blind_even_B_spearman_r']:+.4f}")

    out = {
        "gpu_device": gpu["gpu_device"],
        "158A_p0_conditioned_knn_lm": g158,
        "158B_p0_paragraph_header_functional_test": res_158b,
        "158C_unsupervised_latent_roles_A_to_B_sweep": role_sweep,
    }
    (ROOT / "results/exp158_p0_header_and_latent_role_discovery.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp158_p0_header_and_latent_role_discovery.json")
    return out


if __name__ == "__main__":
    run_exp158()
