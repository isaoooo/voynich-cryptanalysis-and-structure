#!/usr/bin/env python3
"""
Exp1049 (Layer-4 Pivot — External Cipher, Meaningful 40-Class Closed-Code Compression,
Latin Verse & Timm-Schinner Self-Citation Showdown on Exp1046 Discrete Topic-Jump Test):
In Exp1046, ALL 5 MS 408 stem frequency bands (Top12, Top50, MidFreq 16-100, Rare 51-200,
33 Anchors) showed ZERO discrete topic jumps and ZERO time-reversal asymmetry (100% NULL),
whereas authentic Latin Celsus (Rare StepCV z=+4.87, Skew3 +3.30) and Apicius (Mid/Rare
Skew3 z=+6.33..+6.90, ExKurt +3.71..+3.84) exploded.

Here we run the EXACT SAME Stars-length-matched 300x symmetric Gaussian AR(1) surrogate
pipeline on 8 external systems to distinguish:
  (A) Does ENCRYPTION of meaningful Latin destroy or preserve topic jumps?
      1. Naibbe_Official_Pliny      (Greshko 2025 official Pliny ciphertext)
      2. Homophonic_3to1_Celsus     (deterministic 3-to-1 homophonic cipher of Celsus)
  (B) Does MEANINGFUL MANY-TO-ONE CLOSED-CODE COMPRESSION (40 classes) destroy or preserve jumps?
      3. ClosedCode_40_Semantic_Celsus   (40-class SVD/KMeans semantic compression of Celsus)
      4. ClosedCode_40_Semantic_Apicius  (40-class SVD/KMeans semantic compression of Apicius)
      5. ClosedCode_40_RandHash_Celsus   (40-class arbitrary random-hash many-to-one Celsus)
      6. ClosedCode_40_RandHash_Apicius  (40-class arbitrary random-hash many-to-one Apicius)
  (C) Latin Verse & Meaningless / Non-Linguistic Generators:
      7. Latin_Verse_Macer          (Macer Floridus 11c herbal verse, MidFreq & Rare)
      8. Timm_Schinner_Official     (official Timm & Schinner 2020 self-citation output)
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp1046_ms408_stem_frequency_band_update_rule_showdown_vs_latin import eval_band_vs_own_ar1


def build_semantic_40class_map(ws: list[str], k: int = 40, seed: int = 42) -> dict[str, int]:
    """
    Build a deterministic 40-class semantic/co-occurrence compression of content words (len >= 4)
    using chunk co-occurrence SVD + cosine k-means, mapping rare/mid words into 40 topic classes.
    """
    rng = np.random.default_rng(seed)
    content = [w for w in ws if len(w) >= 4]
    cnt = Counter(content)
    # Take top-400 content words for SVD clustering; map tail deterministically by hash
    vocab = [w for w, _ in cnt.most_common(400)]
    v_idx = {w: i for i, w in enumerate(vocab)}
    chunk_sz = 100
    n_chunks = max(1, len(ws) // chunk_sz)
    M = np.zeros((len(vocab), n_chunks), dtype=float)
    for ci in range(n_chunks):
        for w in ws[ci * chunk_sz:(ci + 1) * chunk_sz]:
            if w in v_idx:
                M[v_idx[w], ci] += 1.0
    # Log-TF-IDF + SVD
    df = np.sum(M > 0, axis=1, keepdims=True) + 1.0
    X = np.log1p(M) * np.log((n_chunks + 1.0) / df)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    d = min(16, U.shape[1])
    E = U[:, :d] * S[:d]
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    E = E / np.where(norms > 1e-12, norms, 1.0)

    # Deterministic k-means (25 iters)
    k_eff = min(k, len(vocab))
    centroids = E[rng.choice(len(vocab), size=k_eff, replace=False)].copy()
    labels = np.zeros(len(vocab), dtype=int)
    for _ in range(25):
        sims = E @ centroids.T
        labels = np.argmax(sims, axis=1)
        for j in range(k_eff):
            pts = E[labels == j]
            if len(pts) > 0:
                c = pts.mean(axis=0)
                cn = np.linalg.norm(c)
                centroids[j] = c / cn if cn > 1e-12 else c
    cmap = {w: int(labels[i]) for i, w in enumerate(vocab)}
    # Assign remaining content words deterministically
    for w in cnt:
        if w not in cmap:
            cmap[w] = sum(ord(ch) * (idx + 1) for idx, ch in enumerate(w)) % k_eff
    return cmap


def build_random_hash_40class_map(ws: list[str], k: int = 40, seed: int = 123) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    uniq = sorted({w for w in ws if len(w) >= 4})
    assign = rng.integers(0, k, size=len(uniq))
    return {w: int(c) for w, c in zip(uniq, assign)}


def make_homophonic_3to1(ws: list[str], seed: int = 7) -> list[str]:
    """Deterministic 3-to-1 homophonic substitution: each word randomly emits 1 of 3 cipher tokens."""
    rng = np.random.default_rng(seed)
    out = []
    for w in ws:
        h = int(rng.integers(0, 3))
        out.append(f"{w}_h{h}")
    return out


def run_exp1049() -> dict:
    print("=== Exp1049 (Layer-4 Pivot): External Cipher, Closed-Code Compression, Verse & Self-Citation Jump Showdown ===")
    # Extract Stars leaf/paragraph length templates (identical to Exp1045/1046)
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and cur["n"] >= 8:
                fol_paras[cur["folio"]].append(cur["n"])
            cur = {"folio": r.folio, "n": 0}
        cur["n"] += len(ws)
    if cur is not None and cur["n"] >= 8:
        fol_paras[cur["folio"]].append(cur["n"])

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in fol_paras if int(re.search(r"(\d+)", f).group(1)) >= 103})
    stars_lens_templates = []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr in fol_paras and fv in fol_paras:
            stars_lens_templates.append(fol_paras[fr] + fol_paras[fv])

    # Load corpora
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if re.match(r"^[a-z]+$", w)]
    med_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_ws = [w.lower() for w in med_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-z]+$", w.lower())]
    macer_ws = [w.lower() for w in med_json["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-z]+$", w.lower())]
    naibbe_ws = re.findall(r"[a-z]+", (ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text(encoding="utf-8").lower())
    ts_ws = re.findall(r"[a-z]+", (ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text(encoding="utf-8").lower())
    homoph_celsus_ws = make_homophonic_3to1(celsus_ws, seed=7)

    def build_word_band_blocks(ws: list[str], lo: int, hi: int, min_len: int = 1) -> list[tuple[np.ndarray, list[int]]]:
        ranked = [w for w, _ in Counter(w for w in ws if len(w) >= min_len).most_common(300)]
        vocab = ranked[lo:hi]
        v_idx = {w: i for i, w in enumerate(vocab)}
        blocks, pos = [], 0
        for tlens in stars_lens_templates:
            if pos + sum(tlens) > len(ws):
                break
            V = np.zeros((len(tlens), len(vocab)))
            for i, plen in enumerate(tlens):
                for w in ws[pos:pos + plen]:
                    if w in v_idx:
                        V[i, v_idx[w]] += 1.0 / plen
                pos += plen
            blocks.append((V, tlens))
        return blocks

    def build_closed_code_blocks(ws: list[str], cmap: dict[str, int], k: int = 40) -> list[tuple[np.ndarray, list[int]]]:
        blocks, pos = [], 0
        for tlens in stars_lens_templates:
            if pos + sum(tlens) > len(ws):
                break
            V = np.zeros((len(tlens), k))
            for i, plen in enumerate(tlens):
                for w in ws[pos:pos + plen]:
                    if w in cmap:
                        V[i, cmap[w]] += 1.0 / plen
                pos += plen
            blocks.append((V, tlens))
        return blocks

    sem40_celsus = build_semantic_40class_map(celsus_ws, k=40, seed=42)
    sem40_apicius = build_semantic_40class_map(apicius_ws, k=40, seed=42)
    rnd40_celsus = build_random_hash_40class_map(celsus_ws, k=40, seed=123)
    rnd40_apicius = build_random_hash_40class_map(apicius_ws, k=40, seed=123)

    configs = [
        ("Naibbe_Pliny_MidFreq_16_100", build_word_band_blocks(naibbe_ws, 15, 100, min_len=2), 12),
        ("Naibbe_Pliny_Rare_51_200", build_word_band_blocks(naibbe_ws, 50, 200, min_len=2), 12),
        ("Homoph3to1_Celsus_Mid_16_100", build_word_band_blocks(homoph_celsus_ws, 15, 100, min_len=4), 12),
        ("Homoph3to1_Celsus_Rare_51_200", build_word_band_blocks(homoph_celsus_ws, 50, 200, min_len=4), 12),
        ("Closed40_Semantic_Celsus", build_closed_code_blocks(celsus_ws, sem40_celsus, 40), 12),
        ("Closed40_Semantic_Apicius", build_closed_code_blocks(apicius_ws, sem40_apicius, 40), 12),
        ("Closed40_RandHash_Celsus", build_closed_code_blocks(celsus_ws, rnd40_celsus, 40), 12),
        ("Closed40_RandHash_Apicius", build_closed_code_blocks(apicius_ws, rnd40_apicius, 40), 12),
        ("Latin_Verse_Macer_Mid_16_100", build_word_band_blocks(macer_ws, 15, 100, min_len=4), 12),
        ("Latin_Verse_Macer_Rare_51_200", build_word_band_blocks(macer_ws, 50, 200, min_len=4), 12),
        ("TimmSchinner_Mid_16_100", build_word_band_blocks(ts_ws, 15, 100, min_len=2), 12),
        ("TimmSchinner_Rare_51_200", build_word_band_blocks(ts_ws, 50, 200, min_len=2), 12),
    ]

    results = {}
    for name, blks, topk in configs:
        r = eval_band_vs_own_ar1(blks, select_top_k=topk, n_sur=300, seed=42)
        results[name] = r
        if "error" not in r:
            print(
                f"  {name:30s} (B={r['n_blocks']:2d}, ac1={r['mean_ac1']:+.3f}): "
                f"Skew3 z={r['skew3_vs_ar1']['z']:+.2f} | ExKurt z={r['ex_kurt_vs_ar1']['z']:+.2f} | "
                f"StepCV z={r['step_cv_vs_ar1']['z']:+.2f} | Top10E z={r['top10_jump_vs_ar1']['z']:+.2f} "
                f"(p_sk={r['skew3_vs_ar1']['p_ge']:.2e}, p_cv={r['step_cv_vs_ar1']['p_ge']:.2e})"
            )
        else:
            print(f"  {name:30s}: {r}")

    out = {
        "experiment": "Exp1049",
        "title": "External Cipher, Meaningful 40-Class Closed-Code Compression, Latin Verse & Timm-Schinner Self-Citation Jump Showdown",
        "systems": results,
    }
    out_path = ROOT / "results/exp1049_external_cipher_closed_code_verse_and_self_citation_jump_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1049()
