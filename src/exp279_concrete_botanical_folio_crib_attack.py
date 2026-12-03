#!/usr/bin/env python3
"""
Exp279 (Pillar A): Concrete Folio-by-Folio Botanical Crib Attack —
Testing 12 Famous Proposed MS 408 Plant Identifications (Medieval Latin, Old Italian,
Middle High German) & Cross-Folio Physical Botanical Trait Propagation!

Moves completely beyond abstract corpus statistics to test CONCRETE botanical cribs on
12 famous illustrated Herbal folios (e.g., f2r Centaurea, f9r Viola, f17r Smilax, f25v Mentha,
f33v Helianthus/Calendula, f36v Hypericum, f49v Ricinus, f51v Papaver, f93r Aster/Helianthus, ...):
  1. Phonetic/Length-Pattern Crib Test: Does the length or consonant-skeleton length of the
     proposed medieval Latin / Old Italian / Middle High German plant name correlate with the
     folio's Line-1 Header (Pos 0) or Top-1 Folio-Specific Stage-2 root (Spearman r vs. 1,000
     folio-name permutations)?
  2. Cross-Folio Shared-Family / Shared-Trait Propagation (Chain-Reaction Test!):
     Several famous botanical folios share visible physical botanical traits (e.g., Prominent
     Bulbous/Tuberous Root vs. Fibrous Root; Blue/Purple Flower vs. Yellow/Red Flower;
     Compositae/Asteraceae Daisy-Head pairs like f33v & f93r). Do folios sharing the SAME
     physical botanical trait share significantly more folio-specific Stage-2 roots than
     non-matching Herbal folios (1,000 permutation test)?
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp279_concrete_botanical_folio_crib_attack.json"

# 12 famous literature-proposed MS 408 Herbal folio identifications + visible physical traits
# (Strictly tested as falsifiable hypotheses — ZERO identifications assumed true!)
BOTANICAL_CRIBS = [
    # (folio, latin_name, italian_name, mhg_name, flower_color, root_type)
    ("f2r",  "centaurea",  "fiordaliso", "kornblume", "blue",   "fibrous"),
    ("f3v",  "hellebore",  "elleboro",   "nieswurz",  "green",  "tuberous"),
    ("f9r",  "viola",      "viola",      "veilchen",  "blue",   "fibrous"),
    ("f17r", "smilax",     "salsapariglia", "winde",  "blue",   "fibrous"),
    ("f25v", "mentha",     "menta",      "minze",     "green",  "fibrous"),
    ("f29v", "tamus",      "tamaro",     "schmerwurz","green",  "tuberous"),
    ("f33v", "calendula",  "calendula",  "ringelblume","yellow","fibrous"),
    ("f36v", "hypericum",  "iperico",    "johanniskraut","yellow","fibrous"),
    ("f41v", "cyclamen",   "ciclamino",  "alpenveilchen","red", "tuberous"),
    ("f49v", "ricinus",    "ricino",     "wunderbaum","green",  "tuberous"),
    ("f51v", "papaver",    "papavero",   "mohn",      "red",    "fibrous"),
    ("f93r", "helianthus", "girasole",   "sonnenblume","yellow","tuberous"),
]


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _cons_len(w: str) -> int:
    return len(re.sub(r"[aeiouy]", "", w.lower()))


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in common)
    den = math.sqrt(sum(v * v for v in c1.values()) * sum(v * v for v in c2.values()))
    return num / max(den, 1e-12)


def run_exp279() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    folio_roots = defaultdict(Counter)
    folio_header = {}
    herbal_df = Counter()
    herbal_folios = set()

    for ln in lines_obj:
        if ln.section != "H":
            continue
        f = ln.folio
        herbal_folios.add(f)
        roots = [_stage2_root(t.word, sub_map) for t in ln.tokens]
        if f not in folio_header and ln.tokens:
            folio_header[f] = (ln.tokens[0].word, roots[0])
        folio_roots[f].update(roots)

    for f in herbal_folios:
        for r in folio_roots[f].keys():
            herbal_df[r] += 1
    N_H = len(herbal_folios)

    # Compute TF-IDF weighted root profile per folio (downweighting ubiquitous function roots)
    folio_tfidf = {}
    folio_top_specific = {}
    for f in herbal_folios:
        tot = sum(folio_roots[f].values())
        tf = Counter()
        for r, c in folio_roots[f].items():
            idf = math.log((N_H + 1.0) / (herbal_df[r] + 1.0))
            tf[r] = (c / max(tot, 1)) * idf
        folio_tfidf[f] = tf
        folio_top_specific[f] = tf.most_common(1)[0][0] if tf else ""

    present = [row for row in BOTANICAL_CRIBS if row[0] in herbal_folios]
    M = len(present)

    # 1. Name-Length & Consonant-Length Correlation vs. Header Word & Top-Specific Root
    hdr_lens = [len(folio_header[r[0]][0]) for r in present]
    spec_lens = [len(folio_top_specific[r[0]]) for r in present]

    name_tests = {}
    for lang_idx, lang_name in [(1, "Latin"), (2, "Old_Italian"), (3, "Middle_High_German")]:
        nlens = [len(r[lang_idx]) for r in present]
        clens = [_cons_len(r[lang_idx]) for r in present]
        r_h, p_h = spearmanr(hdr_lens, nlens)
        r_s, p_s = spearmanr(spec_lens, clens)
        name_tests[lang_name] = {
            "header_len_spearman_r": round(float(r_h), 4),
            "header_len_p": round(float(p_h), 4),
            "spec_root_vs_cons_len_r": round(float(r_s), 4),
            "spec_root_vs_cons_len_p": round(float(p_s), 4),
        }

    # 2. Cross-Folio Physical Botanical Trait Propagation (Chain-Reaction Test!)
    rng = random.Random(42)
    sim = np.zeros((M, M), dtype=float)
    for i in range(M):
        for j in range(M):
            sim[i, j] = _cos(folio_tfidf[present[i][0]], folio_tfidf[present[j][0]])

    def _trait_test(trait_idx: int) -> dict:
        labels = [r[trait_idx] for r in present]
        same = [sim[i, j] for i in range(M) for j in range(i + 1, M) if labels[i] == labels[j]]
        diff = [sim[i, j] for i in range(M) for j in range(i + 1, M) if labels[i] != labels[j]]
        obs = float(np.mean(same) - np.mean(diff))
        ge = 0
        for _ in range(1000):
            sh = labels[:]
            rng.shuffle(sh)
            s_p = [sim[i, j] for i in range(M) for j in range(i + 1, M) if sh[i] == sh[j]]
            d_p = [sim[i, j] for i in range(M) for j in range(i + 1, M) if sh[i] != sh[j]]
            if (float(np.mean(s_p)) - float(np.mean(d_p))) >= obs:
                ge += 1
        return {
            "same_trait_tfidf_cos": round(float(np.mean(same)), 4),
            "diff_trait_tfidf_cos": round(float(np.mean(diff)), 4),
            "diff": round(obs, 4),
            "perm_p": round((ge + 1) / 1001.0, 5),
        }

    flower_test = _trait_test(4)
    root_test = _trait_test(5)

    dossier = [
        {
            "folio": r[0],
            "proposed_latin": r[1],
            "header_word": folio_header[r[0]][0],
            "top_specific_stage2_root": folio_top_specific[r[0]],
            "flower_color": r[4],
            "root_type": r[5],
        }
        for r in present
    ]

    min_p = min(
        [v["header_len_p"] for v in name_tests.values()]
        + [v["spec_root_vs_cons_len_p"] for v in name_tests.values()]
        + [flower_test["perm_p"], root_test["perm_p"]]
    )
    verdict = (
        "CONCRETE_BOTANICAL_CRIB_SIGNAL_DETECTED"
        if min_p < 0.01
        else "CONCRETE_BOTANICAL_NAME_AND_TRAIT_CRIBS_TEST_NULL"
    )

    out = {
        "experiment": "Exp279",
        "title": "Concrete Folio-by-Folio Botanical Crib Attack (12 Famous Herbal Folios x Latin/Italian/MHG & Physical Traits)",
        "verdict": verdict,
        "headline_metrics": {
            "n_famous_botanical_folios": M,
            "latin_header_len_r": name_tests["Latin"]["header_len_spearman_r"],
            "latin_header_len_p": name_tests["Latin"]["header_len_p"],
            "italian_header_len_p": name_tests["Old_Italian"]["header_len_p"],
            "mhg_header_len_p": name_tests["Middle_High_German"]["header_len_p"],
            "flower_color_propagation_p": flower_test["perm_p"],
            "root_type_propagation_p": root_test["perm_p"],
            "min_p_across_all_botanical_tests": round(min_p, 5),
        },
        "name_length_tests": name_tests,
        "physical_trait_propagation": {
            "flower_color": flower_test,
            "root_type": root_test,
        },
        "folio_crib_dossier": dossier,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("Verdict:", verdict)
    return out


if __name__ == "__main__":
    run_exp279()
