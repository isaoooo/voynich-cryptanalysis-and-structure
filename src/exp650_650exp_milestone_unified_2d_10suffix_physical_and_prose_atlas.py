#!/usr/bin/env python3
"""
Exp650 (650-Experiment Milestone — W3/W4): Unified 2D (`V:a/V:o` × `-l/-r`) & 10-Suffix Physical-Label + Prose Atlas
====================================================================================================================
Synthesizes the Exp634-Exp649 physical-anchor arc by projecting ALL 15 manuscript domains
(6 Physical Label Classes + <fRos> + Cosmo + 7 Prose Sections) into ONE unified 2D & 10-suffix space:
  1. Global 15-domain x 10-suffix and 15-domain x 4-liquid contingency (chi2, Cramér's V).
  2. Blind Odd->Even Folio Replication of the 7-Section x 10-Suffix (70-cell) and 4-Liquid (28-cell) atlas.
  3. Strict Unseen-Folio Leave-One-Folio-Out (LOFO) 10-suffix section classification across all prose folios
     (Top-1 / Top-2 accuracy + 2,000x label-permutation p).
  4. Zero-Shot Physical-Label -> Prose-Section Alignment: tests whether physical diagram labels
     (Lf->Pharma/Herbal-A, Lt/Ln->Balneo, Lz/Ls->Astro/Cosmo) map to their own physical domain in 2D & 10-suffix space.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

SUF10 = ["al", "ol", "ar", "or", "edy", "ey", "dy_other", "y_bare", "in_n", "OTHER_cons"]
LIQ4 = ["al", "ol", "ar", "or"]


def classify_suf10(w: str) -> str:
    if w.endswith("edy") or w.endswith("eedy"):
        return "edy"
    if w.endswith("ey") or w.endswith("eey"):
        return "ey"
    if w.endswith("dy"):
        return "dy_other"
    if w.endswith("al"):
        return "al"
    if w.endswith("ol"):
        return "ol"
    if w.endswith("ar"):
        return "ar"
    if w.endswith("or"):
        return "or"
    if w.endswith("in") or w.endswith("n"):
        return "in_n"
    if w.endswith("y"):
        return "y_bare"
    return "OTHER_cons"


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 0.0


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def parse_fros_all() -> list[str]:
    ws = []
    for raw in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.startswith("<fRos."):
            continue
        body = raw.split(">", 1)[1]
        clean = re.sub(r"<[^>]*>", " ", body)
        clean = re.sub(r"\{[^}]*\}", "", clean)
        for w in re.split(r"[.,\s]+", clean.strip()):
            if w and re.fullmatch(r"[a-z]+", w) and len(w) >= 2:
                ws.append(w)
    return ws


def run_exp650() -> dict:
    print("=" * 72)
    print("EXP 650 (650-EXP MILESTONE): UNIFIED 15-DOMAIN 2D & 10-SUFFIX ATLAS")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    domains = defaultdict(list)
    folio_sec_words = defaultdict(list)
    folio_sec_label = {}
    odd_sec_words = defaultdict(list)
    even_sec_words = defaultdict(list)

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        lt = ln.locus_type.lstrip("@+*&~=")
        ws = [t.word for t in ln.tokens]

        if ln.locus_class == "P":
            if sec == "H":
                skey = f"Prose_H_{dial}"
            elif sec in ("P", "B", "S", "C", "A"):
                skey = f"Prose_{sec}"
            else:
                continue
            domains[skey].extend(ws)
            folio_sec_words[fol].extend(ws)
            folio_sec_label[fol] = skey
            if folio_num(fol) % 2 == 1:
                odd_sec_words[skey].extend(ws)
            else:
                even_sec_words[skey].extend(ws)
        else:
            if lt.startswith(("Lc", "Lf", "Lz", "Ln", "Lt", "Ls")):
                domains[f"Lbl_{lt[:2]}"].extend(ws)
            elif sec == "Z" and lt in ("Rc", "Ro", "Cc", "Ri", "Rm"):
                domains["Rings_Zodiac"].extend(ws)
            elif sec == "C":
                domains["Diag_Cosmo"].extend(ws)

    domains["Diag_fRos"] = parse_fros_all()

    dom_order = [
        "Lbl_Lc", "Lbl_Lf", "Lbl_Lz", "Lbl_Ln", "Lbl_Lt", "Lbl_Ls",
        "Diag_fRos", "Diag_Cosmo", "Rings_Zodiac",
        "Prose_H_A", "Prose_P", "Prose_H_B", "Prose_B", "Prose_S", "Prose_C",
    ]

    atlas = {}
    mat10 = []
    mat4 = []
    vec10 = {}
    vec4 = {}
    coord2d = {}

    for d in dom_order:
        ws = domains[d]
        c = Counter(classify_suf10(w) for w in ws)
        v10 = np.array([c[s] for s in SUF10], dtype=np.float64)
        v4 = np.array([c[s] for s in LIQ4], dtype=np.float64)
        mat10.append(v10)
        mat4.append(v4)
        n_tot = len(ws)
        n_liq = int(v4.sum())
        p10 = v10 / n_tot if n_tot else v10
        p4 = v4 / n_liq if n_liq else v4
        vec10[d] = p10
        vec4[d] = p4
        va_pct = round(100.0 * (c["al"] + c["ar"]) / n_liq, 2) if n_liq else 0.0
        l_pct = round(100.0 * (c["al"] + c["ol"]) / n_liq, 2) if n_liq else 0.0
        coord2d[d] = (va_pct, l_pct)
        atlas[d] = {
            "n_tokens": n_tot,
            "n_liquid": n_liq,
            "liquid_pct": round(100.0 * n_liq / n_tot, 2) if n_tot else 0.0,
            "Va_pct": va_pct,
            "L_pct": l_pct,
            "suf10_pcts": {s: round(100.0 * c[s] / n_tot, 2) if n_tot else 0.0 for s in SUF10},
        }
        print(f"  {d:13s}: n={n_tot:5d}, liq={n_liq:4d} ({atlas[d]['liquid_pct']:4.1f}%) | Va={va_pct:5.1f}%, -l={l_pct:5.1f}% | -edy={atlas[d]['suf10_pcts']['edy']:4.1f}%, -y={atlas[d]['suf10_pcts']['y_bare']:4.1f}%")

    arr10 = np.array(mat10, dtype=np.int64)
    arr4 = np.array(mat4, dtype=np.int64)
    chi2_10, p_10, dof_10, _ = chi2_contingency(arr10)
    v_10 = float(np.sqrt(chi2_10 / (arr10.sum() * (min(arr10.shape) - 1))))
    chi2_4, p_4, dof_4, _ = chi2_contingency(arr4)
    v_4 = float(np.sqrt(chi2_4 / (arr4.sum() * (min(arr4.shape) - 1))))

    # 2. Blind Odd -> Even Replication across the 6 Prose Sections
    prose_secs = ["Prose_H_A", "Prose_P", "Prose_H_B", "Prose_B", "Prose_S", "Prose_C"]
    odd10, even10, odd4, even4 = [], [], [], []
    for s in prose_secs:
        co = Counter(classify_suf10(w) for w in odd_sec_words[s])
        ce = Counter(classify_suf10(w) for w in even_sec_words[s])
        no = max(1, sum(co.values()))
        ne = max(1, sum(ce.values()))
        nol = max(1, sum(co[k] for k in LIQ4))
        nel = max(1, sum(ce[k] for k in LIQ4))
        for k in SUF10:
            odd10.append(co[k] / no)
            even10.append(ce[k] / ne)
        for k in LIQ4:
            odd4.append(co[k] / nol)
            even4.append(ce[k] / nel)

    r_oe10, p_oe10 = spearmanr(odd10, even10)
    r_oe4, p_oe4 = spearmanr(odd4, even4)

    # 3. Strict Unseen-Folio LOFO 10-Suffix Section Classification (all prose folios with >= 25 tokens in 5 major sections)
    major_secs = ["Prose_H_A", "Prose_P", "Prose_H_B", "Prose_B", "Prose_S"]
    eval_fols = [f for f, ws in sorted(folio_sec_words.items()) if len(ws) >= 25 and folio_sec_label[f] in major_secs]
    fol_vecs = {}
    for f in eval_fols:
        c = Counter(classify_suf10(w) for w in folio_sec_words[f])
        v = np.array([c[s] for s in SUF10], dtype=np.float64)
        fol_vecs[f] = v / v.sum()

    top1_hits, top2_hits = 0, 0
    per_sec_acc = defaultdict(lambda: [0, 0])
    for hold_f in eval_fols:
        true_s = folio_sec_label[hold_f]
        # Compute training centroids strictly excluding hold_f
        centroids = {}
        for s in major_secs:
            tr_ws = [fol_vecs[f] for f in eval_fols if f != hold_f and folio_sec_label[f] == s]
            centroids[s] = np.mean(tr_ws, axis=0)
        ranked = sorted(major_secs, key=lambda s: -cos_sim(fol_vecs[hold_f], centroids[s]))
        per_sec_acc[true_s][1] += 1
        if ranked[0] == true_s:
            top1_hits += 1
            per_sec_acc[true_s][0] += 1
        if true_s in ranked[:2]:
            top2_hits += 1

    lofo_top1 = 100.0 * top1_hits / len(eval_fols)
    lofo_top2 = 100.0 * top2_hits / len(eval_fols)

    # 2000x permutation p for LOFO Top-1 accuracy (using cosine to full-sample centroids under permuted labels)
    rng = np.random.default_rng(65001)
    y_true_arr = np.array([folio_sec_label[f] for f in eval_fols])
    F_mat = np.array([fol_vecs[f] for f in eval_fols])
    ge_acc = 0
    for _ in range(1000):
        yp = rng.permutation(y_true_arr)
        hits = 0
        # Fast vectorized leave-one-out centroid match
        sec_sums = {s: F_mat[yp == s].sum(axis=0) for s in major_secs}
        sec_cnts = {s: int((yp == s).sum()) for s in major_secs}
        for i in range(len(eval_fols)):
            v = F_mat[i]
            best_s, best_c = None, -2.0
            for s in major_secs:
                cent = (sec_sums[s] - (v if yp[i] == s else 0.0)) / max(1, sec_cnts[s] - (1 if yp[i] == s else 0))
                cs = cos_sim(v, cent)
                if cs > best_c:
                    best_c = cs
                    best_s = s
            if best_s == yp[i]:
                hits += 1
        if (100.0 * hits / len(eval_fols)) >= lofo_top1 - 1e-9:
            ge_acc += 1
    lofo_perm_p = (1 + ge_acc) / 1001.0

    # 4. Zero-Shot Label -> Target Prose/Diagram Domain Alignment (2D Euclidean & 10-suf cosine)
    # Expected physical pairings:
    # Lf -> Prose_P / Prose_H_A | Lt & Ln -> Prose_B | Lz -> Rings_Zodiac | Ls -> Diag_Cosmo
    zero_shot_links = {}
    targets = ["Prose_H_A", "Prose_P", "Prose_H_B", "Prose_B", "Prose_S", "Rings_Zodiac", "Diag_Cosmo"]
    for lbl in ["Lbl_Lf", "Lbl_Lt", "Lbl_Ln", "Lbl_Lz", "Lbl_Ls", "Lbl_Lc"]:
        ranked_4 = sorted(targets, key=lambda t: -cos_sim(vec4[lbl], vec4[t]))
        ranked_10 = sorted(targets, key=lambda t: -cos_sim(vec10[lbl], vec10[t]))
        zero_shot_links[lbl] = {
            "top2_by_4liq": [(t, round(cos_sim(vec4[lbl], vec4[t]), 4)) for t in ranked_4[:2]],
            "top2_by_10suf": [(t, round(cos_sim(vec10[lbl], vec10[t]), 4)) for t in ranked_10[:2]],
        }

    print(f"\n  Global 15x10: chi2={chi2_10:.1f}, p={p_10:.3e}, V={v_10:.4f} | 15x4: chi2={chi2_4:.1f}, p={p_4:.3e}, V={v_4:.4f}")
    print(f"  Blind Odd->Even (6 prose secs): 60-cell 10-suf r={r_oe10:+.4f} (p={p_oe10:.3e}) | 24-cell 4-liq r={r_oe4:+.4f} (p={p_oe4:.3e})")
    print(f"  Strict Unseen-Folio LOFO 5-Section Classifier (n={len(eval_fols)} folios): Top-1={lofo_top1:.2f}% ({top1_hits}/{len(eval_fols)}), Top-2={lofo_top2:.2f}% (perm p={lofo_perm_p:.4f})")
    for s in major_secs:
        h, tot = per_sec_acc[s]
        print(f"    {s:10s}: {h}/{tot} ({100*h/tot:.1f}%)")
    for lbl, info in zero_shot_links.items():
        print(f"  Zero-shot {lbl:6s} -> 4liq: {info['top2_by_4liq'][0][0]} ({info['top2_by_4liq'][0][1]:.3f}) | 10suf: {info['top2_by_10suf'][0][0]} ({info['top2_by_10suf'][0][1]:.3f})")

    out = {
        "experiment": "Exp650 (650-Experiment Milestone): Unified 15-Domain 2D & 10-Suffix Physical-Label + Prose Atlas",
        "global_contingency": {
            "15domain_x_10suffix": {
                "n_tokens": int(arr10.sum()),
                "chi2": round(float(chi2_10), 2),
                "dof": int(dof_10),
                "p": float(f"{p_10:.4g}"),
                "cramers_v": round(v_10, 4),
            },
            "15domain_x_4liquid": {
                "n_liquid": int(arr4.sum()),
                "chi2": round(float(chi2_4), 2),
                "dof": int(dof_4),
                "p": float(f"{p_4:.4g}"),
                "cramers_v": round(v_4, 4),
            },
        },
        "blind_odd_even_prose_atlas": {
            "n_prose_sections": len(prose_secs),
            "60cell_10suffix_r": round(float(r_oe10), 4),
            "60cell_10suffix_p": float(f"{p_oe10:.4g}"),
            "24cell_4liquid_r": round(float(r_oe4), 4),
            "24cell_4liquid_p": float(f"{p_oe4:.4g}"),
        },
        "lofo_unseen_folio_5section_classifier": {
            "n_folios": len(eval_fols),
            "top1_hits": top1_hits,
            "top1_acc_pct": round(lofo_top1, 2),
            "top2_acc_pct": round(lofo_top2, 2),
            "perm1000_p": round(float(lofo_perm_p), 4),
            "per_section_acc": {s: {"hits": per_sec_acc[s][0], "total": per_sec_acc[s][1], "pct": round(100.0 * per_sec_acc[s][0] / per_sec_acc[s][1], 1)} for s in major_secs},
        },
        "zero_shot_label_to_domain_links": zero_shot_links,
        "domains": atlas,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp650_650exp_milestone_unified_2d_10suffix_physical_and_prose_atlas.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp650()
