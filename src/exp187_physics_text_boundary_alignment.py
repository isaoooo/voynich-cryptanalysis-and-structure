#!/usr/bin/env python3
"""
Exp187: Unified Physics-vs-Text Production Boundary Alignment (GHOST CODEX x Workshop Text).

Aligns physical-material transition jumps (Exp181/183 pure-parchment cosine jump &
Exp186 mirror-offset contact strength) against text-generation transition jumps
(lexical cosine jump, character bigram jump, Scribe/Currier/Quire boundaries) across
all consecutive cross-leaf transitions in MS 408.
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PARCH_JSON = ROOT / "data" / "ms408_colab_gpu_v770_suite.json"
GHOST_JSON = ROOT / "data" / "ms408_ghost_codex_network_v790.json"
OUT_JSON = ROOT / "results" / "exp187_physics_text_boundary_alignment.json"


def _folio_sort_key(fol: str):
    m = re.match(r"^f(\d+)([rv])$", fol)
    return (int(m.group(1)), 0 if m.group(2) == "r" else 1) if m else (9999, 0)


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)
    return ranks


def _spearman_perm(x: np.ndarray, y: np.ndarray, n_perm: int = 5000, seed: int = 42):
    rx, ry = _rankdata(x), _rankdata(y)
    obs = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        ry_p = rng.permutation(ry)
        if float(np.corrcoef(rx, ry_p)[0, 1]) >= obs:
            ge += 1
    return round(obs, 4), round((ge + 1) / (n_perm + 1), 5)


def run_exp187() -> dict:
    p_raw = json.loads(PARCH_JSON.read_text(encoding="utf-8"))["exp181_parchment_dinov2"]
    fmeta = p_raw["folios_meta"]
    embs = p_raw["dinov2_embeddings_384d"]
    g_raw = json.loads(GHOST_JSON.read_text(encoding="utf-8"))

    # Build lookup for facing mirror-offset contact
    v_idx = {v["folio"]: i for i, v in enumerate(g_raw["versos"])}
    r_idx = {r["folio"]: j for j, r in enumerate(g_raw["rectos"])}
    C_sym = np.array(g_raw["C_sym"], dtype=np.float64)

    folios = sorted(embs.keys(), key=_folio_sort_key)
    N = len(folios)
    D_mat = np.array([embs[f] for f in folios], dtype=np.float64)
    D_mat /= np.maximum(np.linalg.norm(D_mat, axis=1, keepdims=True), 1e-9)
    P_raw = np.array([fmeta[f]["phys_16d"] for f in folios], dtype=np.float64)
    P_z = (P_raw - P_raw.mean(axis=0, keepdims=True)) / np.maximum(P_raw.std(axis=0, keepdims=True), 1e-6)
    P_mat = P_z / np.maximum(np.linalg.norm(P_z, axis=1, keepdims=True), 1e-9)
    C70 = np.concatenate([math.sqrt(0.7) * D_mat, math.sqrt(0.3) * P_mat], axis=1)
    C70 /= np.maximum(np.linalg.norm(C70, axis=1, keepdims=True), 1e-9)

    # Parse folio word & char-bigram vectors from ZL3b-n.txt
    w_by_f = defaultdict(Counter)
    bg_by_f = defaultdict(Counter)
    fset = set(folios)
    for raw in (ROOT / "data" / "ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        m_l = re.match(r"^<(f\d+[rv]\d*)\.(\d+),[^>]+>\s+(.*)$", raw.strip())
        if not m_l or m_l.group(1) not in fset:
            continue
        fol = m_l.group(1)
        txt = re.sub(r"<[^>]*>", "", m_l.group(3)).replace(",", ".").replace("=", ".")
        for t in re.split(r"[.\s]+", txt):
            if not t or any(c in t for c in "?*![]"):
                continue
            tc = re.sub(r"[^a-z]", "", t)
            if len(tc) >= 2:
                w_by_f[fol][tc] += 1
                s = "^" + tc + "$"
                for k in range(len(s) - 1):
                    bg_by_f[fol][s[k:k + 2]] += 1

    def cos_counter(c1: Counter, c2: Counter) -> float:
        if not c1 or not c2:
            return 0.0
        keys = set(c1) & set(c2)
        dot = sum(math.log1p(c1[k]) * math.log1p(c2[k]) for k in keys)
        n1 = math.sqrt(sum(math.log1p(v) ** 2 for v in c1.values()))
        n2 = math.sqrt(sum(math.log1p(v) ** 2 for v in c2.values()))
        return dot / max(n1 * n2, 1e-12)

    transitions = []
    for i in range(N - 1):
        fa, fb = folios[i], folios[i + 1]
        # Cross-leaf transitions only (verso -> next recto)
        if not (fa.endswith("v") and fb.endswith("r")):
            continue
        ma, mb = fmeta[fa], fmeta[fb]
        parch_jump = float(1.0 - np.dot(C70[i], C70[i + 1]))
        lex_jump = float(1.0 - cos_counter(w_by_f[fa], w_by_f[fb]))
        bg_jump = float(1.0 - cos_counter(bg_by_f[fa], bg_by_f[fb]))
        mirror_c = float(C_sym[v_idx[fa], r_idx[fb]]) if (fa in v_idx and fb in r_idx) else 0.0
        is_q_bd = (ma["quire"] != mb["quire"])
        is_s_bd = (ma["scribe_hand"] != mb["scribe_hand"] and ma["scribe_hand"] != "?" and mb["scribe_hand"] != "?")
        is_c_bd = (ma["currier_lang"] != mb["currier_lang"] and ma["currier_lang"] in ("A", "B") and mb["currier_lang"] in ("A", "B"))
        transitions.append({
            "from": fa, "to": fb,
            "quire_from": ma["quire"], "quire_to": mb["quire"],
            "parch_jump": round(parch_jump, 5),
            "lex_jump": round(lex_jump, 5),
            "bg_jump": round(bg_jump, 5),
            "mirror_contact": round(mirror_c, 4),
            "is_quire_boundary": is_q_bd,
            "is_scribe_boundary": is_s_bd,
            "is_currier_boundary": is_c_bd,
        })

    pj = np.array([t["parch_jump"] for t in transitions])
    lj = np.array([t["lex_jump"] for t in transitions])
    bj = np.array([t["bg_jump"] for t in transitions])
    mc = np.array([t["mirror_contact"] for t in transitions])
    q_bd = np.array([t["is_quire_boundary"] for t in transitions])

    r_pj_lj, p_pj_lj = _spearman_perm(pj, lj, n_perm=5000, seed=42)
    r_pj_bj, p_pj_bj = _spearman_perm(pj, bj, n_perm=5000, seed=43)
    # Strictly within-quire transitions only
    wq = ~q_bd
    r_wq_pj_lj, p_wq_pj_lj = _spearman_perm(pj[wq], lj[wq], n_perm=5000, seed=44)
    r_wq_pj_bj, p_wq_pj_bj = _spearman_perm(pj[wq], bj[wq], n_perm=5000, seed=45)

    # Quire boundary vs within-quire jump contrast
    rng = np.random.default_rng(42)
    def diff_perm(vals, mask):
        a, b = vals[mask], vals[~mask]
        obs = float(a.mean() - b.mean())
        ge = 0
        for _ in range(3000):
            mp = rng.permutation(mask)
            if float(vals[mp].mean() - vals[~mp].mean()) >= obs:
                ge += 1
        return {
            "mean_quire_boundary": round(float(a.mean()), 4),
            "mean_within_quire": round(float(b.mean()), 4),
            "delta": round(obs, 4),
            "perm_p": round((ge + 1) / 3001, 5),
        }

    q_contrast = {
        "n_quire_boundaries": int(q_bd.sum()),
        "n_within_quire": int(wq.sum()),
        "parchment_jump": diff_perm(pj, q_bd),
        "lexical_jump": diff_perm(lj, q_bd),
        "char_bigram_jump": diff_perm(bj, q_bd),
        "mirror_contact_drop": diff_perm(-mc, q_bd),
    }

    # Joint top-anomaly transitions (simultaneous physical + lexical discontinuity)
    pj_z = (pj - pj.mean()) / max(pj.std(), 1e-6)
    lj_z = (lj - lj.mean()) / max(lj.std(), 1e-6)
    joint_idx = np.argsort(-(pj_z + lj_z))[:8]
    top_joint_breaks = [
        {**transitions[int(k)], "joint_z": round(float(pj_z[k] + lj_z[k]), 3)}
        for k in joint_idx
    ]

    out = {
        "experiment": "Exp187_Physics_vs_Text_Production_Boundary_Alignment",
        "n_cross_leaf_transitions": len(transitions),
        "all_transitions_correlations": {
            "parchment_jump_vs_lexical_jump": {"spearman_r": r_pj_lj, "perm_p": p_pj_lj},
            "parchment_jump_vs_char_bigram_jump": {"spearman_r": r_pj_bj, "perm_p": p_pj_bj},
        },
        "within_quire_only_correlations": {
            "parchment_jump_vs_lexical_jump": {"spearman_r": r_wq_pj_lj, "perm_p": p_wq_pj_lj},
            "parchment_jump_vs_char_bigram_jump": {"spearman_r": r_wq_pj_bj, "perm_p": p_wq_pj_bj},
        },
        "quire_boundary_simultaneous_jump_contrast": q_contrast,
        "top8_joint_physical_and_textual_seams": top_joint_breaks,
        "headline_metrics": {
            "n_transitions": len(transitions),
            "all_parch_vs_lex_spearman_r": r_pj_lj,
            "all_parch_vs_lex_perm_p": p_pj_lj,
            "all_parch_vs_bg_spearman_r": r_pj_bj,
            "all_parch_vs_bg_perm_p": p_pj_bj,
            "within_quire_parch_vs_lex_r": r_wq_pj_lj,
            "within_quire_parch_vs_lex_p": p_wq_pj_lj,
            "quire_boundary_parch_jump_p": q_contrast["parchment_jump"]["perm_p"],
            "quire_boundary_lex_jump_p": q_contrast["lexical_jump"]["perm_p"],
            "quire_boundary_mirror_drop_p": q_contrast["mirror_contact_drop"]["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp187 saved ->", OUT_JSON.name)
    print(json.dumps(out["headline_metrics"], indent=2))
    print("Top 3 joint seams:", [(x["from"], x["to"], x["is_quire_boundary"], x["joint_z"]) for x in top_joint_breaks[:3]])
    return out


if __name__ == "__main__":
    run_exp187()
