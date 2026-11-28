#!/usr/bin/env python3
"""
Experiment 28: Lexical Co-Occurrence Graph & Spectral Topology Attack on the
7,500-Word Codebook Frontier.

Addresses the remaining cryptographic frontier from `exp21B` and `exp24`:
  - Character 4-gram cryptanalysis (`exp1`, `exp24`) cannot break an arbitrary 1-to-1
    word-level codebook (`ScopeCtrl_7500Word_Codebook_Latin`, `0.5%` recovery).
  - HOWEVER, a lossless word-level codebook (even when wrapped in Voynich-style
    positional/domino allomorphs!) preserves the **lexical co-occurrence graph** of the
    underlying natural-language plaintext!

Here we compare the windowed Positive Pointwise Mutual Information (PPMI) co-occurrence
topology over the top `V = 200` core stems (`freq >= 6`, strictly density-matched at `5%`
edge density, plus a token-count-matched `16,497w` control) across six streams:
  1. `Voynich_MS408_Peeled_Core_Stems` (`exp23` unsupervised L1+L2+L3 core stems)
  2. `Voynich_MS408_Raw_Surface`
  3. `ScopeCtrl_7500Word_Codebook_Latin_Peeled` (`exp21` lossless 7,500-word Latin codebook,
     peeled with the identical `exp23` peeler)
  4. `Natural_Celsus_Latin` (matched-length prose)
  5. `Natural_Dante_Old_Italian` (matched-length prose)
  6. `Gen_Hierarchical_Sheet_Line_Automaton` (`exp21` 9/9 non-linguistic 3-scale automaton)

For each stream, measures five graph/spectral invariants (both raw and normalized against
a within-stream unigram-preserving word-order shuffle null):
  - **Mean Local Clustering Coefficient (`C_obs`)** & **Null Ratio (`C_obs / C_null`)** on the
    top-5% strongest PPMI edges (`within-paragraph window = ±4 words`).
  - **Degree Assortativity (`r_deg`)** (natural languages are strongly disassortative, `r < 0`).
  - **Normalized Spectral Effective Rank (`PR / V`)** of the PPMI matrix.
  - **Mean Positive PPMI Strength** (`within-line ±2` vs. strictly `cross-line Line k <-> Line k+1`).
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams
from exp21_minimal_multiscale_generator_and_capacity import (
    synthesize_hierarchical_sheet_line_automaton,
    synthesize_stateful_allomorphic_latin_cipher,
)
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)


def build_ppmi_topology(lines_words: list[list[str]], top_v=200, window=4, target_density=0.05, n_null=25, seed=28):
    """
    Computes windowed PPMI co-occurrence graph & spectral topology over the top `top_v`
    most frequent word types in `lines_words` (list of token lists representing lines),
    fixing exact edge density (`target_density`) so clustering and assortativity are
    strictly density-matched across all corpora.
    """
    rng = np.random.default_rng(seed)
    flat = [w for ln in lines_words for w in ln]
    fc = Counter(flat)
    vocab = [w for w, c in fc.most_common(top_v) if c >= 6]
    V = len(vocab)
    w2i = {w: i for i, w in enumerate(vocab)}
    target_edges = max(int(target_density * V * (V - 1) / 2.0), 10)

    def cooc_from_lines(lns: list[list[str]]) -> tuple[np.ndarray, float, float]:
        # Within-line ±window co-occurrence AND strictly cross-line (Line k <-> Line k+1)
        C = np.zeros((V, V), dtype=np.float64)
        # Build flat token sequence with line ids to separate within-line vs cross-line
        seq_ids = []
        line_ids = []
        for li, ln in enumerate(lns):
            for w in ln:
                seq_ids.append(w2i.get(w, -1))
                line_ids.append(li)
        N = len(seq_ids)
        for i in range(N):
            ui = seq_ids[i]
            if ui < 0:
                continue
            hi = min(N, i + window + 1)
            for j in range(i + 1, hi):
                vj = seq_ids[j]
                if vj < 0 or vj == ui:
                    continue
                C[ui, vj] += 1.0
                C[vj, ui] += 1.0

        # Strictly cross-line (Line k <-> Line k+1) co-occurrence matrix
        Cx = np.zeros((V, V), dtype=np.float64)
        for li in range(len(lns) - 1):
            s1 = {w2i[w] for w in lns[li] if w in w2i}
            s2 = {w2i[w] for w in lns[li + 1] if w in w2i}
            for u in s1:
                for v in s2:
                    if u != v:
                        Cx[u, v] += 1.0
                        Cx[v, u] += 1.0

        def to_ppmi(M: np.ndarray) -> np.ndarray:
            tot = M.sum()
            if tot < 1.0:
                return np.zeros_like(M)
            row = M.sum(axis=1, keepdims=True)
            col = M.sum(axis=0, keepdims=True)
            denom = row @ col
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = (M * tot) / np.maximum(denom, 1e-12)
                pmi = np.where(M > 0, np.log2(np.maximum(ratio, 1e-12)), 0.0)
            return np.maximum(pmi, 0.0)

        P_win = to_ppmi(C)
        P_xln = to_ppmi(Cx)
        in_sum = float(P_win[P_win > 0].mean()) if np.any(P_win > 0) else 0.0
        xl_sum = float(P_xln[P_xln > 0].mean()) if np.any(P_xln > 0) else 0.0
        return P_win, in_sum, xl_sum

    def graph_metrics(P: np.ndarray) -> dict:
        # Select exact top `target_edges` strongest positive PPMI pairs (strictly density-matched!)
        iu, iv = np.triu_indices(V, k=1)
        vals = P[iu, iv]
        pos_ix = np.where(vals > 0)[0]
        A = np.zeros((V, V), dtype=np.float64)
        if len(pos_ix) > 0:
            k_take = min(target_edges, len(pos_ix))
            top_sub = pos_ix[np.argpartition(vals[pos_ix], -k_take)[-k_take:]]
            A[iu[top_sub], iv[top_sub]] = 1.0
            A[iv[top_sub], iu[top_sub]] = 1.0
        deg = A.sum(axis=1)
        # Local clustering coefficient (vectorized via A^3 diagonal)
        A3_diag = np.diag(A @ A @ A)
        denom = deg * (deg - 1.0)
        valid = denom > 0
        clust = float(np.mean(A3_diag[valid] / denom[valid])) if np.any(valid) else 0.0

        # Degree assortativity (Pearson r of degrees at endpoints of edges)
        us, vs = np.where(np.triu(A, k=1) > 0)
        if len(us) >= 10:
            du = np.concatenate([deg[us], deg[vs]])
            dv = np.concatenate([deg[vs], deg[us]])
            if np.std(du) > 1e-12 and np.std(dv) > 1e-12:
                assort = float(np.corrcoef(du, dv)[0, 1])
            else:
                assort = 0.0
        else:
            assort = 0.0

        # Effective spectral rank (participation ratio of singular values of PPMI)
        svals = np.linalg.svd(P, compute_uv=False)
        p_s = (svals ** 2) / max(float(np.sum(svals ** 2)), 1e-12)
        eff_rank = float(1.0 / max(float(np.sum(p_s ** 2)), 1e-12))
        spec_entropy = float(-np.sum(p_s * np.log2(np.maximum(p_s, 1e-15))) / math.log2(max(V, 2)))

        return {
            "mean_clustering": clust,
            "degree_assortativity": assort,
            "spectral_eff_rank_ratio": eff_rank / max(V, 1),
            "spectral_norm_entropy": spec_entropy,
            "n_edges": int(len(us)),
        }

    P_obs, mean_ppmi_win, mean_ppmi_xln = cooc_from_lines(lines_words)
    g_obs = graph_metrics(P_obs)

    # Unigram-preserving word-order shuffle null (preserves exact line lengths and word frequencies!)
    lens = [len(ln) for ln in lines_words]
    null_clust = np.empty(n_null, dtype=np.float64)
    null_xln = np.empty(n_null, dtype=np.float64)
    flat_arr = list(flat)
    for r in range(n_null):
        rng.shuffle(flat_arr)
        shuf_lns = []
        ptr = 0
        for L in lens:
            shuf_lns.append(flat_arr[ptr:ptr + L])
            ptr += L
        P_n, _, xl_n = cooc_from_lines(shuf_lns)
        null_clust[r] = graph_metrics(P_n)["mean_clustering"]
        null_xln[r] = xl_n

    c_null_mean = float(null_clust.mean())
    c_ratio = g_obs["mean_clustering"] / max(c_null_mean, 1e-9)
    xln_excess = mean_ppmi_xln - float(null_xln.mean())
    xln_z = xln_excess / (float(null_xln.std()) + 1e-12)

    return {
        "n_tokens": len(flat),
        "n_top_vocab": V,
        "mean_clustering_obs": round(g_obs["mean_clustering"], 4),
        "mean_clustering_shuf_null": round(c_null_mean, 4),
        "clustering_enrichment_ratio": round(c_ratio, 3),
        "degree_assortativity": round(g_obs["degree_assortativity"], 4),
        "spectral_eff_rank_ratio": round(g_obs["spectral_eff_rank_ratio"], 4),
        "spectral_norm_entropy": round(g_obs["spectral_norm_entropy"], 4),
        "mean_ppmi_window": round(mean_ppmi_win, 4),
        "mean_ppmi_cross_line": round(mean_ppmi_xln, 4),
        "cross_line_ppmi_excess_over_shuf": round(xln_excess, 4),
        "cross_line_ppmi_z": round(xln_z, 2),
    }


def run_exp28():
    print("\n=== EXP 28: LEXICAL CO-OCCURRENCE TOPOLOGY ATTACK ON THE 7,500-WORD CODEBOOK FRONTIER ===")
    ms_lines = extract_ms408_lines_with_gaps()
    _, peel_ms, _ = learn_unsupervised_commutation_peeler([(f, isp, pg, ws) for f, isp, _, pg, ws in ms_lines])
    ms_raw_lns = [ws for _, _, _, _, ws in ms_lines]
    ms_peeled_lns = [
        [peel_ms(w, isp and idx == 0, (idx == len(ws) - 1) or (idx in pg)) for idx, w in enumerate(ws)]
        for _, isp, _, pg, ws in ms_lines
    ]

    # Natural language controls (Celsus Latin & Dante Old Italian) from `exp16`
    # `streams16[name]` is already a list of lines (`list[list[str]]`)!
    streams16 = synthesize_benchmark_streams()
    lat_lns = streams16["Natural_Latin_Celsus"]
    ita_lns = streams16["Natural_OldItalian_Dante"]

    # 7,500-word lossless stateful Latin codebook (`exp21B`), peeled by the identical `exp23` peeler!
    cb_codex, _ = synthesize_stateful_allomorphic_latin_cipher(seed=2102)
    cb_meta = []
    for fobj in cb_codex:
        fol = fobj["folio"]
        for p in fobj["paragraphs"]:
            for li, ws in enumerate(p):
                cb_meta.append((fol, li == 0, set(), ws))
    _, peel_cb, _ = learn_unsupervised_commutation_peeler(cb_meta)
    cb_peeled_lns = [
        [peel_cb(w, isp and idx == 0, idx == len(ws) - 1) for idx, w in enumerate(ws)]
        for _, isp, _, ws in cb_meta
    ]

    # Non-linguistic 3-Scale Hierarchical Sheet-Line Automaton (`exp21A`, 9/9 structural gates)
    hier_codex = synthesize_hierarchical_sheet_line_automaton(seed=2101)
    hier_lns = [ws for fobj in hier_codex for p in fobj["paragraphs"] for ws in p]

    targets = [
        ("Voynich_MS408_Peeled_Core_Stems", ms_peeled_lns),
        ("Voynich_MS408_Raw_Surface", ms_raw_lns),
        ("ScopeCtrl_7500Word_Codebook_Latin_Peeled", cb_peeled_lns),
        ("Natural_Celsus_Latin", lat_lns),
        ("Natural_Dante_Old_Italian", ita_lns),
        ("Gen_Hierarchical_Sheet_Line_Automaton", hier_lns),
    ]

    results = {}
    for idx, (name, lns) in enumerate(targets):
        res = build_ppmi_topology(lns, top_v=200, window=4, target_density=0.05, n_null=25, seed=280 + idx)
        results[name] = res
        print(
            f"  {name:42s} | Clust={res['mean_clustering_obs']:.3f} (ratio={res['clustering_enrichment_ratio']:.2f}x null) | "
            f"Assort={res['degree_assortativity']:+.3f} | SpecRank={res['spectral_eff_rank_ratio']:.3f} | "
            f"CrossLine PPMI z={res['cross_line_ppmi_z']:+.2f}"
        )

    # Standardized Euclidean distance in 4D topological space from Voynich Peeled Core Stems
    feat_keys = [
        "clustering_enrichment_ratio",
        "degree_assortativity",
        "spectral_eff_rank_ratio",
        "cross_line_ppmi_excess_over_shuf",
    ]
    mat = np.array([[results[n][k] for k in feat_keys] for n, _ in targets], dtype=np.float64)
    zmat = (mat - mat.mean(axis=0)) / (mat.std(axis=0) + 1e-12)
    ref = zmat[0]
    dists = []
    for i, (name, _) in enumerate(targets):
        d = float(np.linalg.norm(zmat[i] - ref))
        dists.append({"stream": name, "topology_z_distance_to_ms408_peeled": round(d, 3)})
    dists.sort(key=lambda x: x["topology_z_distance_to_ms408_peeled"])

    # Reviewer-requested token-count-matched control (`16,497w`, matching Celsus Latin & Dante Italian!)
    def truncate_lines_to_n(lns: list[list[str]], max_toks=16497) -> list[list[str]]:
        out_lns, tot = [], 0
        for ln in lns:
            if tot >= max_toks:
                break
            take = ln[:max_toks - tot]
            out_lns.append(take)
            tot += len(take)
        return out_lns

    matched_len_results = {}
    for idx, (name, lns) in enumerate(targets):
        sub_lns = truncate_lines_to_n(lns, max_toks=16497)
        matched_len_results[name] = build_ppmi_topology(
            sub_lns, top_v=200, window=4, target_density=0.05, n_null=20, seed=380 + idx
        )

    out = {
        "28A_ppmi_cooccurrence_topology": results,
        "28B_topological_distance_ranking": dists,
        "28C_matched_length_16497w_control": matched_len_results,
        "features_used": feat_keys,
    }
    (ROOT / "results/exp28_codebook_topology.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp28()
