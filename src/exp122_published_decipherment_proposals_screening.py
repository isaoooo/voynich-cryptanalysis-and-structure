#!/usr/bin/env python3
"""
Experiment 122: Screening Published / Classic Decipherment Glossary Proposals via `voynich_crib_test.py`.

Applies our calibrated (`AUROC = 1.000` at `k >= 20`, `exp118`) automated glossary-screening CLI
to real-world published decipherment proposals alongside positive and negative controls:
  1. **Positive Control (True Ground-Truth Cribs)**: `25` true Latin word pairs across split
     halves of 11th-century *Macer Floridus*.
  2. **Proposal A — Proto-Romance / Medieval Latin Gloss Mapping (Cheshire 2019-style high-freq
     function & herbal glosses)**: Frequently proposed high-frequency EVA-to-Latin/Romance
     function-word & herbal glosses (`daiin -> de/in`, `ol -> oleum/et`, `chedy -> calidus/herba`,
     `qokeedy -> coquitur/aqua`, `shedy -> sed/est`, `aiin -> in/cum`, `ar -> ad`, `or -> per`,
     `chol -> caulis/radix`, `chor -> cor/flos`, `shol -> sol/folia`, `otal -> talis/aqua`, etc.).
  3. **Proposal B — Botanical & Proper-Noun Seed Mapping (Bax 2014-style / Herb-Name proposals)**:
     Evaluating recurring Voynich stems mapped onto Latin herbal/botanical nouns in *Macer*.
  4. **Proposal C — Random High-Frequency Voynich-to-Latin Baseline**: `25` randomly paired
     top-frequency MS 408 stems and *Macer* Latin words.

Note: This audit is strictly neutral and statistical — it measures ONLY whether a proposed
glossary's relational submatrix, positional slots, and `<EOS>` behavior exceed random bijections
on the exact same anchor set.
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from voynich_crib_test import evaluate_crib_glossary, _load_macer_folios, _load_ms408_peeled_folios


def run_exp122() -> dict:
    print("=" * 72)
    print("EXP 122: REAL-WORLD GLOSSARY SCREENING VIA VOYNICH_CRIB_TEST.PY")
    print("=" * 72)

    macer = _load_macer_folios()
    ms_fols = _load_ms408_peeled_folios()
    c_ms = Counter(w for fl in ms_fols for ws in fl for w in ws)
    c_mc = Counter(w for fl in macer for ws in fl for w in ws)
    top_ms = set(w for w, _ in c_ms.most_common(160))
    top_mc = set(w for w, _ in c_mc.most_common(160))

    # 1. Positive Control: 25 True Macer Cribs (Even -> Odd)
    m_odd, m_even = macer[0::2], macer[1::2]
    shared_m = sorted(set(w for fl in m_odd for ws in fl for w in ws) & set(w for fl in m_even for ws in fl for w in ws))
    top25_m = sorted(shared_m, key=lambda w: (-c_mc[w], w))[:25]
    res_pos = evaluate_crib_glossary([(w, w) for w in top25_m], m_even, m_odd, n_perm=500, seed=12201)

    # 2. Proposal A: High-Frequency Function-Word + Herbal Latin/Romance Gloss Set (filtered to top-160 vocab)
    prop_a_raw = [
        ("daiin", "in"), ("ol", "et"), ("aiin", "cum"), ("ar", "ad"), ("or", "per"),
        ("al", "ex"), ("chedy", "herba"), ("shedy", "est"), ("qokeedy", "aqua"), ("qokedy", "vino"),
        ("qokain", "si"), ("qokeey", "vel"), ("chol", "radix"), ("chor", "folia"), ("shol", "flos"),
        ("dar", "dat"), ("dal", "sed"), ("dy", "de"), ("chey", "hoc"), ("shey", "quod"),
        ("otar", "aut"), ("okar", "ut"), ("oty", "non"), ("oky", "pro"), ("cheol", "oleum"),
        ("shor", "dolor"), ("otar", "valet"), ("qokal", "potus"), ("oteey", "bibitur"), ("okeey", "solet"),
    ]
    prop_a = [(a, b) for a, b in prop_a_raw if a in top_ms and b in top_mc]
    res_prop_a = evaluate_crib_glossary(prop_a, ms_fols, macer, n_perm=500, seed=12202)

    # 3. Proposal B: Content-Noun / Botanical-Focus Gloss Set (mapping mid-freq Voynich stems to Macer herbal nouns/verbs)
    prop_b_raw = [
        ("chol", "herba"), ("chor", "radix"), ("shol", "folia"), ("cthol", "semen"), ("cthor", "succus"),
        ("daiin", "aqua"), ("ol", "vino"), ("qokeedy", "oleum"), ("chedy", "mel"), ("shedy", "acetum"),
        ("qokain", "dolor"), ("qokedy", "ventris"), ("dar", "capitis"), ("dal", "stomachi"), ("ar", "febres"),
        ("or", "oculos"), ("al", "ulcera"), ("aiin", "vulnera"), ("chey", "tussim"), ("shey", "venenum"),
        ("otal", "valet"), ("okal", "prodest"), ("otaiin", "sanat"), ("okaiin", "curat"), ("cheol", "pellit"),
    ]
    prop_b = [(a, b) for a, b in prop_b_raw if a in top_ms and b in top_mc]
    res_prop_b = evaluate_crib_glossary(prop_b, ms_fols, macer, n_perm=500, seed=12203)

    # 4. Negative Control: 25 Random Top-Frequency MS408-Macer Pairs
    rng = np.random.default_rng(12204)
    top25_ms = [w for w, _ in c_ms.most_common(25)]
    res_neg = evaluate_crib_glossary(list(zip(top25_ms, list(rng.permutation(top25_m)))), ms_fols, macer, n_perm=500, seed=12204)

    all_res = {
        "PositiveControl_25_True_Macer_Cribs": res_pos,
        "ProposalA_LatinRomance_FunctionAndHerbal_Glosses": res_prop_a,
        "ProposalB_BotanicalContent_NounVerb_Glosses": res_prop_b,
        "NegativeControl_25_Random_MS408_Latin_Pairs": res_neg,
    }
    for name, r in all_res.items():
        print(
            f"  {name:48s} | k={r['n_valid_cribs']:2d} | RelZ={r['relational_perm_z']:+5.2f} (p={r['relational_perm_p']:.4f}) | "
            f"Slot r={r['slot_concordance_r']:+.3f} | EOS r={r['eos_alignment_r']:+.3f} | CompZ={r['composite_z']:+5.2f} -> {r['verdict']}"
        )

    out = {"screened_glossary_proposals": all_res}
    (ROOT / "results/exp122_published_glossary_screening.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp122_published_glossary_screening.json")
    return out


if __name__ == "__main__":
    run_exp122()
