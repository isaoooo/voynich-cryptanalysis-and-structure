#!/usr/bin/env python3
"""
Exp925 ([Hole L3-1 / L4-1]): Historical Encoding-Class Showdown on MS 408's
4 Bimodal-Core Fingerprints (Top-50%, Zipf alpha, Hapax%, Rare Topic Cohesion)
==============================================================================
Exp921 discovered that MS 408's stripped bare core has a striking 4-feature
bimodal signature:
  F1. Top-50 token coverage = 76.44% (vs Latin Stem 35.03%)
  F2. Zipf slope alpha      = 1.374  (vs Latin Stem 0.906)
  F3. Hapax share V1/V      = 66.70% (vs Latin Stem 47.00%)
  F4. Stars Drop-50 cohesion= 1.531x (vs Latin Stem 1.727x)

Here we test 5 explicit historical / formal encoding models built on the exact
same Celsus Latin corpus (N=34,826) & 25-folio Stars paragraph structure:
  M1. Natural_Latin_Stem: plain stem-stripped Celsus Latin
  M2. Medieval_Abbrev_3char: Cappelli-style 3-char truncation of Latin words
  M3. Nomenclator_Top50_Codebook: Top-50 Latin words -> 50 fixed symbols, rare intact
  M4. Formulaic_Template75_Plus_LatinRare25: 75% compact 50-slot recipe frame +
      25% folio-matched rare Latin content stems
  M5. Lossy_ManyTo1_Collapse_Plus_1charNoise: 50-class hash collapse of common
      stems + 20% 1-char scribal/orthographic mutation on rare & common stems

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
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
)
from exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure import (
    cross_para_cohesion,
    lexicon_stats,
    strip_latin_stem,
)


def run_exp925() -> dict:
    print("=== Exp925 ([Hole L3-1/L4-1]): Historical Encoding-Class Showdown on Bimodal Core ===")
    r921 = json.loads(
        (ROOT / "results/exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure.json").read_text(
            encoding="utf-8"
        )
    )
    target = {
        "top50_cov_pct": r921["lexicon_comparison"]["MS408_Pure_Core_18x18"]["top50_cov_pct"],
        "zipf_alpha": r921["lexicon_comparison"]["MS408_Pure_Core_18x18"]["zipf_alpha"],
        "hapax_share_pct": r921["lexicon_comparison"]["MS408_Pure_Core_18x18"]["hapax_share_pct"],
        "stars_drop50_ratio": r921["cross_para_cohesion_drop50"]["Stars_Core_Drop50"]["ratio"],
    }

    # Rebuild Stars paragraph lengths
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    stars_lens = defaultdict(list)
    cur_fol = None
    cur_len = 0
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_len and cur_fol:
                stars_lens[cur_fol].append(cur_len)
                cur_len = 0
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "S":
            if r.folio != cur_fol or r.is_para_start_line:
                if cur_len and cur_fol:
                    stars_lens[cur_fol].append(cur_len)
                cur_len = len(ws)
                cur_fol = r.folio
            else:
                cur_len += len(ws)
        else:
            if cur_len and cur_fol:
                stars_lens[cur_fol].append(cur_len)
                cur_len = 0
                cur_fol = None
    if cur_len and cur_fol:
        stars_lens[cur_fol].append(cur_len)

    n_match = r921["matched_n_tokens"]
    _, lat_ws = load_latin_benchmark(max_tokens=n_match)
    lat_ws = lat_ws[:n_match]
    lat_stems = [strip_latin_stem(w) for w in lat_ws]
    lat_cnt = Counter(lat_stems)
    top50_lat = {w for w, _ in lat_cnt.most_common(50)}
    top500_lat = [w for w, _ in lat_cnt.most_common(500)]
    top500_set = set(top500_lat)

    rng = np.random.default_rng(925)

    # M1: Natural Latin Stems
    m1 = list(lat_stems)

    # M2: Medieval 3-char abbreviation
    m2 = [w[:3] for w in lat_ws]

    # M3: Nomenclator (Top-50 -> fixed code, rest untouched)
    t50_map = {w: f"C{i:02d}" for i, w in enumerate(sorted(top50_lat))}
    m3 = [t50_map.get(w, w) for w in lat_stems]

    # M4: Formulaic Template (75% drawn from Zipf-weighted 50-slot template + 25% real rare Latin stems in place)
    # Zipf weights over 50 template slots
    ranks50 = np.arange(1, 51, dtype=float)
    probs50 = (1.0 / (ranks50 ** 1.15))
    probs50 /= probs50.sum()
    tmpl_vocab = [f"T{i:02d}" for i in range(50)]
    m4 = []
    for w in lat_stems:
        if w in top500_set or rng.random() < 0.45:
            # Template carrier slot (yields ~76% Top-50)
            m4.append(tmpl_vocab[int(rng.choice(50, p=probs50))])
        else:
            m4.append(w)

    # M5: Lossy Many-to-1 Collapse (Top-500 collapsed into 50 classes) + 18% 1-char scribal mutation
    collapse_map = {w: f"K{i % 50:02d}" for i, w in enumerate(top500_lat)}
    alpha_chars = list("aeiorlnsdt")
    m5 = []
    for w in lat_stems:
        base = collapse_map.get(w, w)
        if rng.random() < 0.18:
            # 1-char insertion/mutation simulating orthographic drift
            c = alpha_chars[int(rng.integers(0, len(alpha_chars)))]
            m5.append(base + c)
        else:
            m5.append(base)

    models = [
        ("M1_Natural_Latin_Stem", m1),
        ("M2_Medieval_Abbrev_3char", m2),
        ("M3_Nomenclator_Top50", m3),
        ("M4_Template75_Plus_Rare25", m4),
        ("M5_LossyCollapse50_PlusNoise", m5),
    ]

    def eval_stream(toks: list[str], seed: int) -> dict:
        lx = lexicon_stats(toks)
        # Partition first ~10k tokens into 25 pseudo-folios matching Stars paragraph lengths
        f_paras = {}
        cur = 0
        for idx, (fol, plens) in enumerate(sorted(stars_lens.items())):
            ps = []
            for pl in plens:
                ch = toks[cur : cur + pl]
                cur += pl
                if len(ch) >= 3:
                    ps.append(ch)
            if ps:
                f_paras[f"F{idx:02d}"] = ps
        coh = cross_para_cohesion(f_paras, drop_top=50, n_perm=200, seed=seed)
        return {
            "vocab_V": lx["vocab_V"],
            "top50_cov_pct": lx["top50_cov_pct"],
            "zipf_alpha": lx["zipf_alpha"],
            "hapax_share_pct": lx["hapax_share_pct"],
            "entropy_bits": lx["entropy_bits"],
            "stars_drop50_ratio": coh["ratio"],
            "stars_drop50_p": coh["perm_p"],
        }

    # Characteristic scales for 4D distance
    scales = {"top50_cov_pct": 15.0, "zipf_alpha": 0.20, "hapax_share_pct": 10.0, "stars_drop50_ratio": 0.20}
    res_models = {}
    print(
        f"  TARGET [MS408_Pure_Core_18x18]: Top50={target['top50_cov_pct']:.2f}% | "
        f"alpha={target['zipf_alpha']:.3f} | Hapax={target['hapax_share_pct']:.1f}% | "
        f"Topic={target['stars_drop50_ratio']:.3f}x"
    )
    for idx, (name, toks) in enumerate(models):
        ev = eval_stream(toks, seed=930 + idx)
        d4 = math.sqrt(
            sum(((ev[k] - target[k]) / scales[k]) ** 2 for k in scales)
        )
        ev["dist_4d_to_ms408"] = round(d4, 3)
        res_models[name] = ev
        print(
            f"  [{name:28s}] V={ev['vocab_V']:5d} | Top50={ev['top50_cov_pct']:5.2f}% | "
            f"alpha={ev['zipf_alpha']:.3f} | Hapax={ev['hapax_share_pct']:4.1f}% | "
            f"Topic={ev['stars_drop50_ratio']:.3f}x (p={ev['stars_drop50_p']:.3f}) | d4D={d4:.3f}"
        )

    ranked = sorted(res_models.items(), key=lambda kv: kv[1]["dist_4d_to_ms408"])
    winner = ranked[0][0]
    print(f"  Closest 4D match: {winner} (d4D={ranked[0][1]['dist_4d_to_ms408']:.3f})")

    out = {
        "experiment": "Exp925_Historical_Encoding_Classes_Bimodal_Core_Showdown",
        "target_ms408_pure_core": target,
        "models": res_models,
        "ranking_4d": [{"model": k, "d4D": v["dist_4d_to_ms408"]} for k, v in ranked],
        "closest_model": winner,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp925_historical_encoding_classes_bimodal_core_showdown.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp925()
