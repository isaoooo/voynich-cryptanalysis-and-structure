#!/usr/bin/env python3
"""
Exp921 ([Hole L4-1 / L4-2]): Stripped Bare-Core MS 408 vs Stem-Stripped Celsus
Latin — Vocabulary Size, Zipf Slope, Concentration & Cross-Paragraph Cohesion
=============================================================================
Once we peel MS 408's context-conditioned onset buffers (7buf) or full 18x18
prefix+suffix wrappers (Pure Core Stems), does the underlying core resemble a
natural-language stem lexicon (Celsus Latin at matched token count N), or does
it remain anomalously compressed / hyper-concentrated?

Metrics compared at exact matched token count N (~31,611 prose tokens):
  1. Effective vocabulary size V, Type-Token Ratio (TTR), Hapax share (V1/V)
  2. Zipf power-law exponent alpha (ranks 10..500, R^2)
  3. Top-20 / Top-50 token concentration (%) and word entropy H(w)
  4. Cross-paragraph rare-token cohesion (Drop Top-50) on Stars (25 folios)
     vs Celsus Latin (25 matched-size pseudo-folios) across Raw, 7buf, and
     Pure Core Stems.

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    strip_with_rings,
)


LATIN_SUFS = sorted(
    [
        "ibus", "orum", "arum", "tur", "ntur", "mus", "tis", "nt",
        "us", "um", "is", "em", "ae", "am", "os", "as", "es", "re",
        "it", "at", "et", "o", "a", "e", "i",
    ],
    key=len,
    reverse=True,
)
LATIN_PRES = sorted(
    ["con", "com", "per", "pro", "sub", "pre", "prae", "dis", "ex", "in", "ad", "re", "de", "ab"],
    key=len,
    reverse=True,
)


def strip_latin_stem(w: str) -> str:
    rem = w
    for s in LATIN_SUFS:
        if rem.endswith(s) and len(rem) - len(s) >= 3:
            rem = rem[: -len(s)]
            break
    for p in LATIN_PRES:
        if rem.startswith(p) and len(rem) - len(p) >= 3:
            rem = rem[len(p) :]
            break
    return rem


def lexicon_stats(tokens: list[str]) -> dict:
    n = len(tokens)
    cnt = Counter(tokens)
    v = len(cnt)
    v1 = sum(1 for c in cnt.values() if c == 1)
    freqs = [c for _, c in cnt.most_common()]
    top20 = sum(freqs[:20]) / n * 100.0
    top50 = sum(freqs[:50]) / n * 100.0
    ent = -sum((c / n) * math.log2(c / n) for c in freqs)

    # Zipf exponent alpha on ranks 10..min(500, V)
    hi = min(500, v)
    ranks = np.arange(10, hi + 1, dtype=float)
    ys = np.array(freqs[9:hi], dtype=float)
    lx = np.log10(ranks)
    ly = np.log10(ys)
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    return {
        "n_tokens": n,
        "vocab_V": v,
        "ttr_pct": round(v / n * 100.0, 2),
        "hapax_share_pct": round(v1 / max(v, 1) * 100.0, 2),
        "top20_cov_pct": round(top20, 2),
        "top50_cov_pct": round(top50, 2),
        "entropy_bits": round(ent, 3),
        "zipf_alpha": round(-float(slope), 3),
        "zipf_r2": round(r2, 4),
    }


def cross_para_cohesion(folio_paras: dict[str, list[list[str]]], drop_top: int = 50, n_perm: int = 300, seed: int = 921) -> dict:
    all_toks = [w for ps in folio_paras.values() for p in ps for w in p]
    top_set = {w for w, _ in Counter(all_toks).most_common(drop_top)}

    # Build filtered sets per paragraph
    f_sets = {}
    for fol, ps in folio_paras.items():
        sets = []
        for p in ps:
            s = {w for w in p if w not in top_set}
            if len(s) >= 3:
                sets.append(s)
        if len(sets) >= 2:
            f_sets[fol] = sets

    def jaccard(a: set[str], b: set[str]) -> float:
        u = len(a | b)
        return len(a & b) / u if u else 0.0

    same_vals = []
    for fol, sets in f_sets.items():
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                same_vals.append(jaccard(sets[i], sets[j]))

    # Cross-folio baseline
    fols = sorted(f_sets.keys())
    rng = np.random.default_rng(seed)
    cross_vals = []
    for _ in range(min(4000, len(same_vals) * 4)):
        f1, f2 = rng.choice(fols, size=2, replace=False)
        s1 = f_sets[f1][int(rng.integers(0, len(f_sets[f1])))]
        s2 = f_sets[f2][int(rng.integers(0, len(f_sets[f2])))]
        cross_vals.append(jaccard(s1, s2))

    obs_same = float(np.mean(same_vals))
    obs_cross = float(np.mean(cross_vals))
    ratio = obs_same / max(obs_cross, 1e-9)

    # Permutation p-value shuffling folio labels of paragraphs
    flat_sets = []
    fol_sizes = []
    for f in fols:
        fol_sizes.append(len(f_sets[f]))
        flat_sets.extend(f_sets[f])
    n_tot = len(flat_sets)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n_tot)
        idx = 0
        psame = []
        for sz in fol_sizes:
            grp = [flat_sets[perm[idx + k]] for k in range(sz)]
            idx += sz
            for i in range(sz):
                for j in range(i + 1, sz):
                    psame.append(jaccard(grp[i], grp[j]))
        if float(np.mean(psame)) >= obs_same:
            ge += 1
    pval = (ge + 1) / (n_perm + 1)

    return {
        "n_folios": len(f_sets),
        "n_same_pairs": len(same_vals),
        "same_jaccard": round(obs_same, 5),
        "cross_jaccard": round(obs_cross, 5),
        "ratio": round(ratio, 3),
        "perm_p": round(pval, 4),
    }


def run_exp921() -> dict:
    print("=== Exp921 ([Hole L4-1/L4-2]): Stripped Bare-Core MS 408 vs Stem-Stripped Celsus Latin ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    prose_ws = []
    stars_paras = defaultdict(list)
    cur_fol = None
    cur_p = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_p and cur_fol:
                stars_paras[cur_fol].append(cur_p)
                cur_p = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        prose_ws.extend(ws)
        if r.section == "S":
            if r.folio != cur_fol or r.is_para_start_line:
                if cur_p and cur_fol:
                    stars_paras[cur_fol].append(cur_p)
                cur_p = list(ws)
                cur_fol = r.folio
            else:
                cur_p.extend(ws)
        else:
            if cur_p and cur_fol:
                stars_paras[cur_fol].append(cur_p)
                cur_p = []
                cur_fol = None
    if cur_p and cur_fol:
        stars_paras[cur_fol].append(cur_p)

    n_match = len(prose_ws)
    cnt = Counter(prose_ws)
    att5 = {w for w, c in cnt.items() if c >= 5 and len(w) >= 2}
    r1_set, _, r3_set, _ = extract_volvelle_108(prose_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_7buf(w: str) -> str:
        for p in ("s", "d", "y", "t", "p", "r", "l"):
            if w.startswith(p) and len(w) > len(p) + 1 and w[len(p) :] in att5:
                return w[len(p) :]
        return w

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    ms_7buf = [strip_7buf(w) for w in prose_ws]
    ms_core = [strip_core(w) for w in prose_ws]

    lat_name, lat_ws = load_latin_benchmark(max_tokens=n_match)
    lat_ws = lat_ws[:n_match]
    lat_stem = [strip_latin_stem(w) for w in lat_ws]

    lex = {
        "MS408_Raw": lexicon_stats(prose_ws),
        "MS408_7buf_Stripped": lexicon_stats(ms_7buf),
        "MS408_Pure_Core_18x18": lexicon_stats(ms_core),
        "Latin_Raw": lexicon_stats(lat_ws),
        "Latin_Stem_Stripped": lexicon_stats(lat_stem),
    }

    print(f"  Matched corpus length N = {n_match} (Latin benchmark: {lat_name})")
    for k, s in lex.items():
        print(
            f"  [{k:22s}] V={s['vocab_V']:5d} (TTR={s['ttr_pct']:5.2f}%, Hapax={s['hapax_share_pct']:4.1f}%) | "
            f"Top20={s['top20_cov_pct']:5.2f}%, Top50={s['top50_cov_pct']:5.2f}% | "
            f"H={s['entropy_bits']:5.3f}b | Zipf alpha={s['zipf_alpha']:.3f} (R2={s['zipf_r2']:.4f})"
        )

    # Stars cross-paragraph rare cohesion across Raw -> 7buf -> Core vs Latin (25 matched pseudo-folios)
    stars_7buf = {f: [[strip_7buf(w) for w in p] for p in ps] for f, ps in stars_paras.items()}
    stars_core = {f: [[strip_core(w) for w in p] for p in ps] for f, ps in stars_paras.items()}

    # Partition Latin into 25 pseudo-folios matching Stars paragraph structure
    lat_paras_raw = {}
    lat_paras_stem = {}
    cursor = 0
    for idx, (fol, ps) in enumerate(sorted(stars_paras.items())):
        lr, ls = [], []
        for p in ps:
            plen = len(p)
            chunk = lat_ws[cursor : cursor + plen]
            cursor += plen
            if len(chunk) >= 3:
                lr.append(chunk)
                ls.append([strip_latin_stem(w) for w in chunk])
        if lr:
            lat_paras_raw[f"L{idx:02d}"] = lr
            lat_paras_stem[f"L{idx:02d}"] = ls

    coh = {
        "Stars_Raw_Drop50": cross_para_cohesion(stars_paras, drop_top=50, seed=921),
        "Stars_7buf_Drop50": cross_para_cohesion(stars_7buf, drop_top=50, seed=922),
        "Stars_Core_Drop50": cross_para_cohesion(stars_core, drop_top=50, seed=923),
        "Latin_Raw_Drop50": cross_para_cohesion(lat_paras_raw, drop_top=50, seed=924),
        "Latin_Stem_Drop50": cross_para_cohesion(lat_paras_stem, drop_top=50, seed=925),
    }
    print("  Cross-Paragraph Rare Cohesion (Drop Top-50, 25 folios / matched Latin blocks):")
    for k, c in coh.items():
        print(
            f"    {k:20s}: same={c['same_jaccard']:.5f} vs cross={c['cross_jaccard']:.5f} "
            f"-> ratio={c['ratio']:.3f}x (perm p={c['perm_p']:.4f})"
        )

    out = {
        "experiment": "Exp921_Stripped_Bare_Core_MS408_vs_Stripped_Latin_Zipf_and_Topic",
        "matched_n_tokens": n_match,
        "latin_source": lat_name,
        "lexicon_comparison": lex,
        "cross_para_cohesion_drop50": coh,
        "vocab_ratio_core_over_latin_stem": round(
            lex["MS408_Pure_Core_18x18"]["vocab_V"] / max(lex["Latin_Stem_Stripped"]["vocab_V"], 1), 3
        ),
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp921()
