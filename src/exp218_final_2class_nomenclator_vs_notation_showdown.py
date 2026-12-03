#!/usr/bin/env python3
"""
Exp218: Final 2-Class Showdown — [11] Productive-Affix Renaissance Nomenclator vs.
[12] Structured Non-Linguistic Notation on Peeled-Core Macro-Lexical Growth & Burstiness.

Exp217 falsified 10 of 12 major Voynich cipher/language hypotheses, leaving ONLY TWO
formally compatible classes:
  [11] Productive-Affix Renaissance Nomenclator (word-level codebook encoding natural language)
  [12] Structured Non-Linguistic Notation (finite-inventory combinatorial/tabular recording)

Because productive slot affixes are peeled off via `_peel_voynich_core`, any word-level
Nomenclator encoding natural language MUST preserve the open-vocabulary macro-lexical laws
of its source language (Heaps' law beta, Zipf alpha, hapax ratio, and long-range topic
burstiness), whereas finite-inventory structured notations saturate much earlier.

Exp218 measures 4 macro-lexical axes on matched N = 10,000 peeled-core token streams across:
  - Target: MS408_Real_Peeled_Cores (Yale Beinecke @P)
  - Class [11] Nomenclators: Macer Latin, Celsus Latin, Old Italian (peeled after Nomenclator)
  - Class [12] Structured Notations: Alfonsine Ephemeris Table, ABC-Style Bar Motif Notation,
    and Finite-Inventory Productive Slot Notation (Workshop-C style)
"""
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core

OUT_JSON = ROOT / "results" / "exp218_final_2class_nomenclator_vs_notation_showdown.json"


def _macro_lexical_4axes(tokens: list[str], n_max: int = 10000) -> dict:
    toks = tokens[:n_max]
    N = len(toks)
    # 1. Heaps' law exponent beta: V(n) ~ K * n^beta
    checkpoints = [500, 1000, 2000, 4000, 6000, 8000, N]
    xs, ys = [], []
    seen = set()
    cp_set = set(checkpoints)
    for i, w in enumerate(toks, 1):
        seen.add(w)
        if i in cp_set:
            xs.append(math.log(i))
            ys.append(math.log(max(len(seen), 1)))
    beta = float(np.polyfit(xs, ys, 1)[0])

    # 2. Zipf slope alpha on ranks 5..min(400, V)
    cnt = Counter(toks)
    freqs = [c for _, c in cnt.most_common()]
    V = len(freqs)
    r_hi = min(400, V)
    if r_hi > 15:
        rx = np.log(np.arange(5, r_hi + 1, dtype=float))
        ry = np.log(np.array(freqs[4:r_hi], dtype=float))
        zipf_alpha = float(-np.polyfit(rx, ry, 1)[0])
    else:
        zipf_alpha = 0.0

    # 3. Hapax legomena share of vocabulary at N=10,000
    n_hapax = sum(1 for c in freqs if c == 1)
    hapax_pct = 100.0 * n_hapax / max(V, 1)

    # 4. Long-range topic burstiness (mean Fano factor var/mean across 100-token blocks)
    #    on mid-frequency stems (freq 8..80)
    block_size = 100
    n_blocks = N // block_size
    blocks = [Counter(toks[b * block_size:(b + 1) * block_size]) for b in range(n_blocks)]
    mid_vocab = [w for w, c in cnt.items() if 8 <= c <= 80]
    fanos = []
    for w in mid_vocab:
        arr = np.array([blk[w] for blk in blocks], dtype=float)
        mu = arr.mean()
        if mu > 0:
            fanos.append(float(arr.var(ddof=0) / mu))
    mean_fano = float(np.mean(fanos)) if fanos else 1.0

    return {
        "n_tokens": N,
        "vocab_V": V,
        "heaps_beta": round(beta, 4),
        "zipf_alpha": round(zipf_alpha, 4),
        "hapax_pct_of_vocab": round(hapax_pct, 2),
        "midfreq_block100_fano": round(mean_fano, 4),
    }


def _gen_alfonsine_ephemeris_cores(n_toks: int = 10000, seed: int = 42) -> list[str]:
    """Structured astronomical/calendrical table notation (finite cyclic coordinates + modifiers)."""
    rng = random.Random(seed)
    signs = [f"s{i}" for i in range(12)]
    degs = [f"d{i:02d}" for i in range(30)]
    mins = [f"m{i:02d}" for i in range(60)]
    ops = [f"op{i}" for i in range(18)]
    out = []
    s_i, d_i, m_i = 0, 0, 0
    while len(out) < n_toks:
        out.extend([signs[s_i], degs[d_i], mins[m_i], rng.choice(ops)])
        if rng.random() < 0.25:
            out.append(f"p{rng.randint(0, 6)}_{rng.randint(0, 11)}")
        m_i = (m_i + rng.choice([1, 2, 3, 5])) % 60
        if m_i < 5:
            d_i = (d_i + 1) % 30
            if d_i == 0:
                s_i = (s_i + 1) % 12
    return out[:n_toks]


def _gen_abc_bar_motif_cores(n_toks: int = 10000, seed: int = 42) -> list[str]:
    """Structured musical bar notation (finite pitch/chord motifs grouped by tune key)."""
    rng = random.Random(seed)
    keys = [f"k{k}" for k in range(8)]
    motifs_per_key = {k: [f"{k}_m{j}" for j in range(28)] for k in keys}
    shared = [f"cad{i}" for i in range(24)]
    out = []
    while len(out) < n_toks:
        k = rng.choice(keys)
        # 1 tune = ~64 tokens
        tune_motifs = rng.sample(motifs_per_key[k], 14)
        for _ in range(16):
            out.extend([rng.choice(tune_motifs), rng.choice(tune_motifs), rng.choice(tune_motifs), rng.choice(shared)])
    return out[:n_toks]


def _gen_finite_slot_workshop_cores(n_toks: int = 10000, seed: int = 42) -> list[str]:
    """Finite-inventory 186-stem productive slot notation (Workshop-C / Exp79 DeNovo style)."""
    rng = random.Random(seed)
    # 4 sections x 40 section-biased cores + 26 global cores = 186 cores
    global_c = [f"g{i}" for i in range(26)]
    sec_c = {s: [f"sec{s}_c{i}" for i in range(40)] for s in range(4)}
    # Zipf-like weights within each section
    w_sec = np.array([1.0 / (i + 1.5) ** 0.9 for i in range(40)])
    w_sec /= w_sec.sum()
    w_glob = np.array([1.0 / (i + 1.5) ** 0.9 for i in range(26)])
    w_glob /= w_glob.sum()
    np_rng = np.random.default_rng(seed)
    out = []
    for sec in range(4):
        # 2500 tokens per section, with local folio subset of 18 cores
        for _ in range(25):
            fol_sub = list(np_rng.choice(sec_c[sec], size=18, replace=False, p=w_sec))
            for _ in range(100):
                if rng.random() < 0.30:
                    out.append(str(np_rng.choice(global_c, p=w_glob)))
                else:
                    out.append(rng.choice(fol_sub))
    return out[:n_toks]


def run_exp218() -> dict:
    # 1. Load MS 408 Real Peeled Cores
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_raw = [t.word for ln in lines_obj if ln.locus_class == "P" for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
    ms_peeled = [_peel_voynich_core(w) for w in ms_raw]
    ms_peeled = [c for c in ms_peeled if len(c) >= 2]

    # 2. Load Class [11] Natural-Language Nomenclator Peeled Cores (1:1 root codebook preserves exact stem identity)
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_w = [w[:4] for w in re.findall(r"[a-z]+", str(med_lat["Macer_Floridus_DeViribusHerbarum_11c"]).lower()) if len(w) >= 3]
    cel_w = [w[:4] for w in re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").lower()) if len(w) >= 3]
    ita_w = [w[:4] for w in re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower()) if len(w) >= 3]

    # 3. Load Class [12] Structured Non-Linguistic Notations
    alf_w = _gen_alfonsine_ephemeris_cores(10000, seed=42)
    abc_w = _gen_abc_bar_motif_cores(10000, seed=42)
    wks_w = _gen_finite_slot_workshop_cores(10000, seed=42)

    streams = {
        "MS408_Real_Peeled_Cores": ("TARGET", ms_peeled),
        "Nomenclator_Macer_Latin": ("CLASS11_NOMENCLATOR", mac_w),
        "Nomenclator_Celsus_Latin": ("CLASS11_NOMENCLATOR", cel_w),
        "Nomenclator_Old_Italian": ("CLASS11_NOMENCLATOR", ita_w),
        "Notation_Alfonsine_Table": ("CLASS12_NOTATION", alf_w),
        "Notation_ABC_Bar_Motifs": ("CLASS12_NOTATION", abc_w),
        "Notation_Finite_WorkshopC": ("CLASS12_NOTATION", wks_w),
    }

    metrics = {}
    for name, (cls, toks) in streams.items():
        m = _macro_lexical_4axes(toks, n_max=10000)
        m["class"] = cls
        metrics[name] = m

    # Standardized 4D distance from MS 408 to each stream & class centroid
    axes = ["heaps_beta", "zipf_alpha", "hapax_pct_of_vocab", "midfreq_block100_fano"]
    mat = np.array([[metrics[k][a] for a in axes] for k in streams], dtype=float)
    mu = mat.mean(axis=0)
    sd = mat.std(axis=0) + 1e-8
    Z = {k: (np.array([metrics[k][a] for a in axes]) - mu) / sd for k in streams}
    z_ms = Z["MS408_Real_Peeled_Cores"]

    dists = {k: round(float(np.linalg.norm(Z[k] - z_ms)), 3) for k in streams if k != "MS408_Real_Peeled_Cores"}
    c11_centroid = np.mean([Z[k] for k, (c, _) in streams.items() if c == "CLASS11_NOMENCLATOR"], axis=0)
    c12_centroid = np.mean([Z[k] for k, (c, _) in streams.items() if c == "CLASS12_NOTATION"], axis=0)
    d_c11 = round(float(np.linalg.norm(c11_centroid - z_ms)), 3)
    d_c12 = round(float(np.linalg.norm(c12_centroid - z_ms)), 3)
    winner = "CLASS11_NOMENCLATOR" if d_c11 < d_c12 else "CLASS12_NOTATION"

    res = {
        "experiment": "Exp218_Final_2Class_Nomenclator_vs_Notation_Showdown",
        "axes_4d": axes,
        "stream_metrics": metrics,
        "std_4d_distances_to_ms408": dists,
        "class_centroid_distances": {
            "CLASS11_NOMENCLATOR_centroid_4d": d_c11,
            "CLASS12_NOTATION_centroid_4d": d_c12,
            "closest_class": winner,
            "distance_ratio_far_over_near": round(max(d_c11, d_c12) / max(min(d_c11, d_c12), 1e-6), 2),
        },
        "headline_metrics": {
            "ms408_peeled_heaps_beta": metrics["MS408_Real_Peeled_Cores"]["heaps_beta"],
            "ms408_peeled_zipf_alpha": metrics["MS408_Real_Peeled_Cores"]["zipf_alpha"],
            "ms408_peeled_hapax_pct": metrics["MS408_Real_Peeled_Cores"]["hapax_pct_of_vocab"],
            "ms408_peeled_fano": metrics["MS408_Real_Peeled_Cores"]["midfreq_block100_fano"],
            "class11_nomenclator_dist_4d": d_c11,
            "class12_notation_dist_4d": d_c12,
            "closest_class": winner,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp218 saved -> {OUT_JSON.name}")
    for k, m in metrics.items():
        d_str = f"dist={dists[k]:.3f}" if k in dists else "TARGET"
        print(f"  {k:28s} | V={m['vocab_V']:4d} beta={m['heaps_beta']:.3f} zipf={m['zipf_alpha']:.3f} hapax={m['hapax_pct_of_vocab']:5.1f}% fano={m['midfreq_block100_fano']:.3f} | {d_str}")
    print(f"  ==> Centroid 4D Dist: Class[11] Nomenclator = {d_c11:.3f} vs. Class[12] Notation = {d_c12:.3f} -> Closest: {winner}")
    return res


if __name__ == "__main__":
    run_exp218()
