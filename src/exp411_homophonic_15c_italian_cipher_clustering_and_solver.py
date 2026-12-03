#!/usr/bin/env python3
"""
Exp411: 15th-Century Homophonic (1-to-Many) Italian/Latin Cipher Test on MS 408
(Entropy Signature + Unsupervised Context-Vector Homophone Clustering + Blind Solver).

In a true 15c homophonic cipher (e.g. Italian diplomatic nomenclator where high-frequency
plaintext letters e,i,a,o,u,s,t,r,n map randomly to 2-3 distinct cipher symbols):
  1. Unigram char entropy H1 INCREASES above plaintext (~4.6+ bits vs Latin ~4.0 bits).
  2. Conditional char entropy H(c_t | c_{t-1}) stays HIGH (~3.9+ bits vs MS 408 ~2.2 bits!).
  3. Homophones of the same plaintext letter have nearly identical left/right context profiles,
     allowing automatic clustering back to 18 symbols and bijective decipherment!

Tests Positive Control (28-symbol Homophonic-encrypted Macer Latin) vs Raw Latin vs MS 408!
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp408_strictly_bijective_mcmc_cipher_solver_3languages import (
    _build_char_lm,
    _solve_bijective_sa,
    _eval_blind,
)

OUT_JSON = ROOT / "results" / "exp411_homophonic_15c_italian_cipher_clustering_and_solver.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _char_h1_h2(words: list[str]) -> tuple[float, float]:
    c1 = Counter()
    c2 = Counter()
    for w in words:
        s = "^" + w + "$"
        for ch in w:
            c1[ch] += 1
        for i in range(len(s) - 1):
            c2[(s[i], s[i + 1])] += 1
    tot1 = sum(c1.values())
    h1 = -sum((v / tot1) * math.log2(v / tot1) for v in c1.values())
    tot2 = sum(c2.values())
    row = Counter()
    for (a, _), v in c2.items():
        row[a] += v
    h2_cond = 0.0
    for (a, b), v in c2.items():
        h2_cond -= (v / tot2) * math.log2(v / row[a])
    return round(h1, 4), round(h2_cond, 4)


def _cluster_homophones(words: list[str], syms: list[str], n_clusters: int = 18) -> dict[str, str]:
    """Cluster ciphertext symbols by left+right character context profiles into n_clusters."""
    idx = {s: i for i, s in enumerate(syms)}
    K = len(syms)
    left_m = np.zeros((K, K + 1))
    right_m = np.zeros((K, K + 1))
    for w in words:
        for i, ch in enumerate(w):
            if ch not in idx:
                continue
            r = idx[ch]
            lc = idx[w[i - 1]] if (i > 0 and w[i - 1] in idx) else K
            rc = idx[w[i + 1]] if (i + 1 < len(w) and w[i + 1] in idx) else K
            left_m[r, lc] += 1
            right_m[r, rc] += 1
    feat = np.hstack([left_m, right_m])
    rs = feat.sum(axis=1, keepdims=True)
    feat = np.divide(feat, np.where(rs > 0, rs, 1.0))
    if K <= n_clusters:
        return {s: chr(65 + i) for i, s in enumerate(syms)}
    Z = linkage(pdist(feat, metric="cosine"), method="average")
    labs = fcluster(Z, t=n_clusters, criterion="maxclust")
    # Map cluster IDs to single-char symbols A..R
    uniq = sorted(set(labs))
    cid_to_ch = {cid: chr(65 + i) for i, cid in enumerate(uniq)}
    return {s: cid_to_ch[labs[i]] for i, s in enumerate(syms)}


def _homophonic_encrypt_macer(words: list[str], alpha18: list[str], seed: int = 411) -> tuple[list[str], list[str]]:
    """Assign 2 homophones to top-10 Latin letters, 1 to next 8 -> 28-symbol homophonic cipher!"""
    rng = random.Random(seed)
    top10 = set(alpha18[:10])
    sym_pool = [chr(33 + i) for i in range(28)]  # 28 distinct printable ASCII symbols
    rng.shuffle(sym_pool)
    hmap = {}
    ptr = 0
    for ch in alpha18:
        if ch in top10:
            hmap[ch] = [sym_pool[ptr], sym_pool[ptr + 1]]
            ptr += 2
        else:
            hmap[ch] = [sym_pool[ptr]]
            ptr += 1
    out = []
    for w in words:
        if all(ch in hmap for ch in w):
            out.append("".join(rng.choice(hmap[ch]) for ch in w))
    return out, sym_pool


def run_exp411() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_ws, even_ws = [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        if _fnum(ln.folio) % 2 == 1:
            odd_ws.extend(t.word for t in ln.tokens)
        else:
            even_ws.extend(t.word for t in ln.tokens)

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    lat_all = macer_w + apic_w + cels_w
    lat_lex = {w for w in lat_all if len(w) >= 4}
    lat_top18 = [ch for ch, _ in Counter("".join(lat_all)).most_common(18)]
    lat_lm = _build_char_lm(cels_w + apic_w, lat_top18)

    # 1. Entropy Signature Comparison: Raw Latin vs 28-Sym Homophonic Cipher vs MS 408
    h1_lat, h2_lat = _char_h1_h2(macer_w[:6000])
    hom_enc_all, hom_syms = _homophonic_encrypt_macer(macer_w[:6000], lat_top18, seed=411)
    h1_hom, h2_hom = _char_h1_h2(hom_enc_all)
    h1_ms, h2_ms = _char_h1_h2(odd_ws[:6000])

    # 2. Unsupervised Context-Vector Homophone Merging (28 -> 18) + Bijective SA on Positive Control
    hom_odd = hom_enc_all[:2500]
    hom_even = hom_enc_all[2500:4500]
    hom_merge = _cluster_homophones(hom_odd, hom_syms, n_clusters=18)
    hom_odd_m = ["".join(hom_merge[ch] for ch in w) for w in hom_odd]
    hom_even_m = ["".join(hom_merge[ch] for ch in w) for w in hom_even]
    merged_syms_pc = sorted(set(hom_merge.values()))
    pc_perm = _solve_bijective_sa(
        Counter(hom_odd_m).most_common(450), merged_syms_pc, lat_top18[:len(merged_syms_pc)],
        lat_lm, lat_lex, seed=4111, restarts=4, steps=3500
    )
    pc_res = _eval_blind(hom_even_m, merged_syms_pc, pc_perm, lat_lm, lat_lex)

    # 3. Exact Same Context-Vector Homophone Merging on MS 408 (22 EVA glyphs -> 18 clusters -> Bijective SA)
    eva22 = [ch for ch, _ in Counter("".join(odd_ws)).most_common(22)]
    e22_set = set(eva22)
    ms_odd_22 = [w for w in odd_ws if all(ch in e22_set for ch in w)]
    ms_even_22 = [w for w in even_ws if all(ch in e22_set for ch in w)]
    ms_merge = _cluster_homophones(ms_odd_22, eva22, n_clusters=18)
    ms_odd_m = ["".join(ms_merge[ch] for ch in w) for w in ms_odd_22]
    ms_even_m = ["".join(ms_merge[ch] for ch in w) for w in ms_even_22]
    merged_syms_ms = sorted(set(ms_merge.values()))
    ms_perm = _solve_bijective_sa(
        Counter(ms_odd_m).most_common(450), merged_syms_ms, lat_top18[:len(merged_syms_ms)],
        lat_lm, lat_lex, seed=4112, restarts=4, steps=3500
    )
    ms_res = _eval_blind(ms_even_m, merged_syms_ms, ms_perm, lat_lm, lat_lex)

    result = {
        "experiment": "Exp411",
        "entropy_signature_bits": {
            "Raw_Macer_Latin": {"H1_unigram": h1_lat, "H2_cond_bigram": h2_lat},
            "PosCtrl_28Sym_Homophonic_Latin": {"H1_unigram": h1_hom, "H2_cond_bigram": h2_hom},
            "MS408_Voynich": {"H1_unigram": h1_ms, "H2_cond_bigram": h2_ms},
        },
        "homophone_merge_plus_bijective_sa": {
            "PosCtrl_28Sym_Homophonic_Latin": pc_res,
            "MS408_Voynich_22to18_Merged": ms_res,
        },
        "verdict": (
            "HOMOPHONIC_CIPHER_FALSIFIED"
            if (h1_ms < h1_lat and h2_ms < h2_lat and pc_res["blind_dict4_hit_pct"] > 50.0 and ms_res["blind_dict4_hit_pct"] < 15.0)
            else "INCONCLUSIVE"
        ),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp411 (15c Homophonic Cipher Test) saved to {OUT_JSON}")
    print(f"  Entropy H1 / H2|1 : RawLatin={h1_lat:.3f}/{h2_lat:.3f}b | Homophonic28={h1_hom:.3f}/{h2_hom:.3f}b | MS408={h1_ms:.3f}/{h2_ms:.3f}b")
    print(f"  Merge+SA Blind Hit: PosCtrl Homophonic28={pc_res['blind_dict4_hit_pct']:.2f}% (uniq={pc_res['unique_dict4_types_hit']}) vs MS408={ms_res['blind_dict4_hit_pct']:.2f}% (uniq={ms_res['unique_dict4_types_hit']})")
    print(f"  Verdict: {result['verdict']}")
    return result


if __name__ == "__main__":
    run_exp411()
