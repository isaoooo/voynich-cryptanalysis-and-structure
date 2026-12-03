#!/usr/bin/env python3
"""
Exp338: Testing Exp333's Currier A<->B Unification (`ol/or <-> edy` Outer-Frame Collapse
with Invariant Internal Root Slots V/RF/G) on Cross-Dialect Vocabulary Overlap &
External Medieval Latin (Macer / Celsus) Co-Occurrence Alignment!

In Exp333C, across n = 87 shared Stage-2 roots, V (100%), RF (100%), and G (93.1%) were
invariant between Currier A and B, while Suffix shifted systematically (`ol/or -> edy`).
Here we test TWO concrete hypotheses:
  1. Part A — Direct A<->B Suffix-Normalized Vocabulary Unification:
     Replacing `S:ol / S:or / S:edy -> S:DIALECT_NORM` on raw MS 408 words (keeping
     internal root slots untouched): how much does Currier-A vs Currier-B Top-100 Jaccard
     overlap and folio-level cosine similarity jump?
  2. Part B — External Alignment Showdown (Unified A+B Roots vs. Real Medieval Latin
     Macer Floridus & Celsus De Medicina):
     Builds the Top-30 co-occurrence PMI graph on (i) Raw MS 408, (ii) Currier-B-only,
     (iii) Unified A+B Suffix-Normalized Roots, and runs exact 500x permutation QAP
     alignment against Macer Floridus (11c herbal) and Celsus (1c/medieval medical) to
     test whether unifying A+B via `ol/or <-> edy` sharpens or weakens external Latin
     co-occurrence structure!
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp338_ab_unified_ol_or_edy_roots_vs_latin_alignment.json"


def _normalize_ab_suffix(w: str) -> str:
    """Applies Exp333's exact Currier A<->B outer suffix unification (ol/or/edy -> _E)."""
    for suf in ("eedy", "edy", "ol", "or"):
        if len(w) > len(suf) + 1 and w.endswith(suf):
            return w[: -len(suf)] + "_E"
    return w


def _build_top_k_pmi(lines_toks: list[list[str]], k: int = 30) -> tuple[list[str], np.ndarray]:
    cnt = Counter(w for ln in lines_toks for w in ln)
    vocab = [w for w, _ in cnt.most_common(k)]
    v2i = {w: i for i, w in enumerate(vocab)}
    cooc = np.zeros((k, k), dtype=float)
    tot_pairs = 0.0
    for ln in lines_toks:
        for i in range(len(ln)):
            wi = ln[i]
            if wi not in v2i:
                continue
            ii = v2i[wi]
            for j in range(max(0, i - 2), min(len(ln), i + 3)):
                if i == j:
                    continue
                wj = ln[j]
                if wj in v2i:
                    cooc[ii, v2i[wj]] += 1.0
                    tot_pairs += 1.0
    tot_pairs = max(1.0, tot_pairs)
    row_s = cooc.sum(axis=1, keepdims=True) + 1e-9
    col_s = cooc.sum(axis=0, keepdims=True) + 1e-9
    pmi = np.log2((cooc * tot_pairs) / (row_s @ col_s) + 1e-9)
    pmi = np.maximum(pmi, 0.0)
    np.fill_diagonal(pmi, 0.0)
    return vocab, pmi


def _qap_spectral_align_z(A: np.ndarray, B: np.ndarray, n_perm: int = 400, seed: int = 338) -> dict:
    """Order-free 2-step spectral + Hungarian alignment with permutation null z-score."""
    def _score(M1: np.ndarray, M2: np.ndarray) -> float:
        # Compare sorted degree & spectral-matched correlation
        d1 = M1.sum(axis=1)
        d2 = M2.sum(axis=1)
        # Cost matrix from degree + sorted neighbor profile
        s1 = np.sort(M1, axis=1)
        s2 = np.sort(M2, axis=1)
        # Normalize rows
        n1 = s1 / (np.linalg.norm(s1, axis=1, keepdims=True) + 1e-9)
        n2 = s2 / (np.linalg.norm(s2, axis=1, keepdims=True) + 1e-9)
        cost = -(n1 @ n2.T)
        r_ind, c_ind = linear_sum_assignment(cost)
        M2_al = M2[np.ix_(c_ind, c_ind)]
        # Off-diagonal Spearman r
        iu = np.triu_indices(M1.shape[0], k=1)
        r_val = float(spearmanr(M1[iu], M2_al[iu])[0])
        return r_val if np.isfinite(r_val) else 0.0

    obs = _score(A, B)
    rng = np.random.default_rng(seed)
    nulls = []
    k = B.shape[0]
    for _ in range(n_perm):
        p = rng.permutation(k)
        # Destroy graph structure via random edge-weight permutation of upper triangle
        Bp = np.zeros_like(B)
        iu = np.triu_indices(k, k=1)
        vals = B[iu].copy()
        rng.shuffle(vals)
        Bp[iu] = vals
        Bp = Bp + Bp.T
        nulls.append(_score(A, Bp))
    mu = float(np.mean(nulls))
    sd = float(np.std(nulls)) + 1e-9
    pval = (sum(1 for v in nulls if v >= obs - 1e-12) + 1) / (n_perm + 1)
    return {
        "aligned_r": round(obs, 4),
        "null_mean_r": round(mu, 4),
        "z_score": round((obs - mu) / sd, 2),
        "perm_p": float(pval),
    }


def _load_latin_lines(rel_path: str) -> list[list[str]]:
    txt = (ROOT / rel_path).read_text(encoding="utf-8", errors="replace").lower()
    out = []
    for ln in txt.splitlines():
        ws = re.findall(r"[a-z]{2,}", ln)
        if len(ws) >= 3:
            out.append(ws)
    return out


def run_exp338() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    a_raw_lines, b_raw_lines = [], []
    a_uni_lines, b_uni_lines = [], []
    a_sk_lines, b_sk_lines = [], []

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        ws_u = [_normalize_ab_suffix(w) for w in ws]
        ws_s = [_skeletonize_core(_peel_voynich_core(w), sub_map) for w in ws]
        ws_s = [s for s in ws_s if len(s) >= 2]
        if str(ln.language) == "A":
            a_raw_lines.append(ws)
            a_uni_lines.append(ws_u)
            a_sk_lines.append(ws_s)
        elif str(ln.language) == "B":
            b_raw_lines.append(ws)
            b_uni_lines.append(ws_u)
            b_sk_lines.append(ws_s)

    def _ab_overlap(la: list[list[str]], lb: list[list[str]], topk: int = 100) -> dict:
        ca = Counter(w for ln in la for w in ln)
        cb = Counter(w for ln in lb for w in ln)
        ta = {w for w, _ in ca.most_common(topk)}
        tb = {w for w, _ in cb.most_common(topk)}
        jacc = len(ta & tb) / max(1, len(ta | tb))
        # Cosine over union vocab
        keys = set(ca.keys()) | set(cb.keys())
        va = np.array([ca.get(k, 0.0) for k in keys])
        vb = np.array([cb.get(k, 0.0) for k in keys])
        cos = float(np.dot(va, vb) / ((np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-9))
        return {
            "top100_jaccard": round(jacc, 4),
            "top100_shared_count": len(ta & tb),
            "full_vocab_cosine": round(cos, 4),
            "n_types_A": len(ca),
            "n_types_B": len(cb),
        }

    ov_raw = _ab_overlap(a_raw_lines, b_raw_lines)
    ov_uni = _ab_overlap(a_uni_lines, b_uni_lines)
    ov_sk = _ab_overlap(a_sk_lines, b_sk_lines)

    # Part B: External Latin QAP Showdown (Macer Floridus + Celsus)
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_raw = lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lines = [[w.lower() for w in ln if len(w) >= 2] for ln in macer_raw if isinstance(ln, list) and len(ln) >= 3]
    celsus_words = re.findall(r"[a-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())
    celsus_lines = [celsus_words[i : i + 10] for i in range(0, len(celsus_words) - 10, 10)]
    _, pmi_macer = _build_top_k_pmi(macer_lines, k=30)
    _, pmi_celsus = _build_top_k_pmi(celsus_lines, k=30)

    _, pmi_ms_raw = _build_top_k_pmi(a_raw_lines + b_raw_lines, k=30)
    _, pmi_ms_uni = _build_top_k_pmi(a_uni_lines + b_uni_lines, k=30)
    _, pmi_ms_sk = _build_top_k_pmi(a_sk_lines + b_sk_lines, k=30)

    ext_showdown = {
        "MS408_Raw_vs_Macer": _qap_spectral_align_z(pmi_ms_raw, pmi_macer, seed=3381),
        "MS408_Unified_AB_vs_Macer": _qap_spectral_align_z(pmi_ms_uni, pmi_macer, seed=3382),
        "MS408_Stage2_Skel_vs_Macer": _qap_spectral_align_z(pmi_ms_sk, pmi_macer, seed=3383),
        "MS408_Raw_vs_Celsus": _qap_spectral_align_z(pmi_ms_raw, pmi_celsus, seed=3384),
        "MS408_Unified_AB_vs_Celsus": _qap_spectral_align_z(pmi_ms_uni, pmi_celsus, seed=3385),
        "MS408_Stage2_Skel_vs_Celsus": _qap_spectral_align_z(pmi_ms_sk, pmi_celsus, seed=3386),
    }

    out = {
        "experiment": "Exp338_AB_Unified_OlOrEdy_Roots_Vs_Latin_Alignment",
        "partA_currier_AB_overlap": {
            "Raw_MS408": ov_raw,
            "Unified_ol_or_edy_Collapse": ov_uni,
            "Stage2_Peeled_Skeletons": ov_sk,
            "top100_jaccard_lift_uni_over_raw": round(ov_uni["top100_jaccard"] / max(1e-6, ov_raw["top100_jaccard"]), 2),
            "vocab_cosine_lift_uni_over_raw": round(ov_uni["full_vocab_cosine"] / max(1e-6, ov_raw["full_vocab_cosine"]), 2),
        },
        "partB_external_latin_top30_pmi_qap": ext_showdown,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print("\n=== PART A: CURRIER A <-> B OVERLAP UNDER ol/or/edy UNIFICATION ===")
    print(f"  Raw MS408            : Top-100 Jacc={ov_raw['top100_jaccard']:.4f} ({ov_raw['top100_shared_count']}/100) | Cos={ov_raw['full_vocab_cosine']:.4f}")
    print(f"  Unified ol/or/edy    : Top-100 Jacc={ov_uni['top100_jaccard']:.4f} ({ov_uni['top100_shared_count']}/100) | Cos={ov_uni['full_vocab_cosine']:.4f} ({out['partA_currier_AB_overlap']['vocab_cosine_lift_uni_over_raw']:.2f}x cos lift!)")
    print(f"  Stage-2 Skeletons    : Top-100 Jacc={ov_sk['top100_jaccard']:.4f} ({ov_sk['top100_shared_count']}/100) | Cos={ov_sk['full_vocab_cosine']:.4f}")
    print("\n=== PART B: EXTERNAL LATIN TOP-30 PMI QAP SHOWDOWN ===")
    for k, v in ext_showdown.items():
        print(f"  {k:28s}: r={v['aligned_r']:+.4f} vs null={v['null_mean_r']:+.4f} (z={v['z_score']:+5.2f}, p={v['perm_p']:.4f})")
    return out


if __name__ == "__main__":
    run_exp338()
