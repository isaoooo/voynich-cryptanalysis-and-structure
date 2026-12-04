#!/usr/bin/env python3
"""
Exp521: Testing 3 Historical Many-to-One Compression Mechanisms on Authentic Latin
(Macer Floridus + Apicius) Against MS 408's 97-Block Atomic Grammar!

Exp520 showed MS 408 matches authentic Medieval Latin on 3 grammar gates, but
compresses vocabulary 4.3x-10.6x tighter (V95 = 97 atomic blocks vs Macer 1,024
and Apicius 417 stems).
Here we apply 3 distinct lossy compression mechanisms to authentic Latin 1-line
records (Macer Floridus 2,268 hexameters + Apicius 204 recipe clauses):
  C1_2Char_Consonant_Abbrev : strip vowels, keep first 2 consonants (abjad/shorthand)
  C2_Phonetic_7Class_Collapse: collapse consonants to 7 phonetic classes, keep first 2
  C3_Semantic_97Code_Cluster : unsupervised SVD+KMeans(K=97) context-category notation
and benchmark all 3 against MS 408 on 4 matched structural coordinates:
  (1) V95 (units for 95% coverage)
  (2) H1 unigram entropy (bits)
  (3) Top-68 Blind Odd->Even 1-line position replication (Spearman r)
  (4) Top-25x25 Blind Odd->Even adjacent bigram PMI replication (Spearman r)
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp521_latin_3compression_mechanisms_vs_ms408_97blocks_showdown.json"

VOWELS = set("aeiouy")
PHON_MAP = {
    "p": "P", "b": "P", "f": "P", "v": "P", "m": "P",
    "t": "T", "d": "T", "n": "T",
    "c": "K", "k": "K", "g": "K", "q": "K",
    "l": "L", "r": "L",
    "s": "S", "z": "S", "x": "S",
    "h": "H",
}


def _c1_cons2(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    cs = [c for c in w if c not in VOWELS]
    if not cs:
        return "V" + w[:1]
    return "".join(cs[:2])


def _c2_phon2(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    ps = []
    for c in w:
        cl = PHON_MAP.get(c, "V")
        if cl != "V" and (not ps or ps[-1] != cl):
            ps.append(cl)
    if not ps:
        return "VV"
    return "".join(ps[:2])


def _c3_cluster97_lines(lines_raw: list[list[str]], k_clusters: int = 97, seed: int = 521) -> list[list[str]]:
    # Build distributional context vectors over Top-40 neighbor words for all stems, then K-means(K=97)
    stems_lines = [[re.sub(r"[^a-z]", "", w.lower())[:4] for w in ln if len(re.sub(r"[^a-z]", "", w.lower())) >= 2] for ln in lines_raw]
    cnt = Counter(w for ln in stems_lines for w in ln)
    vocab = [w for w, _ in cnt.most_common(600)]
    v_idx = {w: i for i, w in enumerate(vocab)}
    ctx_words = [w for w, _ in cnt.most_common(35)]
    c_idx = {w: i for i, w in enumerate(ctx_words)}

    mat = np.zeros((len(vocab), 2 * len(ctx_words) + 1), dtype=float)
    pos_acc = defaultdict(list)
    for ln in stems_lines:
        n = len(ln)
        if n < 3:
            continue
        for j, w in enumerate(ln):
            if w not in v_idx:
                continue
            vi = v_idx[w]
            pos_acc[vi].append(j / (n - 1))
            if j > 0 and ln[j - 1] in c_idx:
                mat[vi, c_idx[ln[j - 1]]] += 1.0
            if j + 1 < n and ln[j + 1] in c_idx:
                mat[vi, len(ctx_words) + c_idx[ln[j + 1]]] += 1.0

    # Normalize rows + append standardized mean position
    row_s = mat[:, :-1].sum(axis=1, keepdims=True) + 1e-9
    mat[:, :-1] /= row_s
    for vi in range(len(vocab)):
        mat[vi, -1] = float(np.mean(pos_acc[vi])) if pos_acc[vi] else 0.5

    # Lightweight deterministic K-means (25 iters)
    rng = np.random.default_rng(seed)
    k = min(k_clusters, len(vocab))
    centroids = mat[rng.choice(len(vocab), size=k, replace=False)].copy()
    labels = np.zeros(len(vocab), dtype=int)
    for _ in range(25):
        dists = ((mat[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(dists, axis=1)
        for ci in range(k):
            pts = mat[labels == ci]
            if len(pts) > 0:
                centroids[ci] = pts.mean(axis=0)
    w2c = {vocab[i]: f"C{labels[i]:02d}" for i in range(len(vocab))}
    return [[w2c.get(w, "C_OOV") for w in ln] for ln in stems_lines]


def _eval_stream_4d(lines_toks: list[list[str]]) -> dict:
    all_toks = [w for ln in lines_toks for w in ln]
    cnt = Counter(all_toks)
    tot = max(len(all_toks), 1)
    # V95
    acc, v95 = 0, len(cnt)
    for i, (_, c) in enumerate(cnt.most_common(), 1):
        acc += c
        if acc >= 0.95 * tot:
            v95 = i
            break
    h1 = float(-sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0))

    top68 = [w for w, _ in cnt.most_common(68)]
    t68 = set(top68)
    pos_o, pos_e = defaultdict(list), defaultdict(list)
    pairs_o, pairs_e = [], []
    for idx, ln in enumerate(lines_toks):
        if len(ln) < 3:
            continue
        is_odd = (idx % 2 == 1)
        n = len(ln)
        seq = []
        for j, w in enumerate(ln):
            if w in t68:
                seq.append(w)
                (pos_o if is_odd else pos_e)[w].append(j / (n - 1))
        for m in range(len(seq) - 1):
            (pairs_o if is_odd else pairs_e).append((seq[m], seq[m + 1]))

    cm = [w for w in top68 if len(pos_o[w]) >= 3 and len(pos_e[w]) >= 3]
    r_pos, _ = spearmanr([float(np.mean(pos_o[w])) for w in cm], [float(np.mean(pos_e[w])) for w in cm]) if len(cm) >= 10 else (0.0, 1.0)

    top25 = [w for w, _ in cnt.most_common(25)]
    def _pmi_v(pairs):
        nn = max(len(pairs), 1)
        ca = Counter(a for a, _ in pairs)
        cb = Counter(b for _, b in pairs)
        cab = Counter(pairs)
        kk = len(top25)
        return [
            math.log2(((cab[(a, b)] + 0.5) / (nn + 0.5 * kk * kk)) / (((ca[a] + 0.5) / (nn + 0.5 * kk)) * ((cb[b] + 0.5) / (nn + 0.5 * kk))))
            for a in top25 for b in top25
        ]
    r_pmi, _ = spearmanr(_pmi_v(pairs_o), _pmi_v(pairs_e)) if len(top25) == 25 else (0.0, 1.0)

    return {
        "vocab_total": len(cnt),
        "v95_units": v95,
        "h1_bits": round(h1, 3),
        "top68_odd_even_pos_r": round(float(r_pos), 4),
        "top25x25_odd_even_pmi_r": round(float(r_pmi), 4),
    }


def run_exp521() -> dict:
    # 1. MS 408 Atomic Block stream
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    ms_lines = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        row = []
        for t in ln.tokens:
            blks = _split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)
            row.append(blks[-1])
        ms_lines.append(row)

    # 2. Authentic Latin 1-line corpus (Macer + Apicius)
    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    lat_raw_lines = []
    for key, fld in [("Macer_Floridus_DeViribusHerbarum_11c", "authentic_hexameter_lines"), ("Apicius_DeReCoquinaria_LibriI_III", "authentic_recipe_clause_lines")]:
        for ln in lat_data[key][fld]:
            ws = [w for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", str(ln))) if len(re.sub(r"[^a-z]", "", w.lower())) >= 2]
            if len(ws) >= 3:
                lat_raw_lines.append(ws)

    c0_raw_stems = [[re.sub(r"[^a-z]", "", w.lower())[:4] for w in ln] for ln in lat_raw_lines]
    c1_lines = [[_c1_cons2(w) for w in ln] for ln in lat_raw_lines]
    c2_lines = [[_c2_phon2(w) for w in ln] for ln in lat_raw_lines]
    c3_lines = _c3_cluster97_lines(lat_raw_lines, k_clusters=97, seed=521)

    systems = {
        "MS408_Atomic_Blocks": _eval_stream_4d(ms_lines),
        "Latin_Uncompressed_4CharStems": _eval_stream_4d(c0_raw_stems),
        "C1_Latin_2Char_Consonant_Abbrev": _eval_stream_4d(c1_lines),
        "C2_Latin_7Class_Phonetic_Collapse": _eval_stream_4d(c2_lines),
        "C3_Latin_97Code_Context_Notation": _eval_stream_4d(c3_lines),
    }

    # 4D standardized distance to MS 408 (using log2(v95) so scale is balanced)
    def _vec(d):
        return np.array([math.log2(max(d["v95_units"], 1)), d["h1_bits"], d["top68_odd_even_pos_r"], d["top25x25_odd_even_pmi_r"]], dtype=float)

    vecs = {k: _vec(d) for k, d in systems.items()}
    stds = np.std(np.vstack(list(vecs.values())), axis=0) + 1e-9
    ranked = []
    for k in systems:
        if k == "MS408_Atomic_Blocks":
            continue
        dist = float(np.linalg.norm((vecs[k] - vecs["MS408_Atomic_Blocks"]) / stds))
        ranked.append({"mechanism": k, "dist_4d": round(dist, 3)})
    ranked.sort(key=lambda x: x["dist_4d"])

    out = {
        "experiment": "Exp521",
        "systems": systems,
        "ranked_closest_to_ms408": ranked,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp521 (3 Latin Compression Mechanisms vs MS 408 97-Block Grammar) saved to {OUT_JSON}")
    for k, d in systems.items():
        print(f"  {k:34s}: V95={d['v95_units']:4d} | H1={d['h1_bits']:.2f}b | Pos_r={d['top68_odd_even_pos_r']:+.4f} | PMI_r={d['top25x25_odd_even_pmi_r']:+.4f}")
    print(f"  Closest to MS 408: {ranked}")
    return out


if __name__ == "__main__":
    run_exp521()
