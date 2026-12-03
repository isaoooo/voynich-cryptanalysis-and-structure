#!/usr/bin/env python3
"""
Exp293: Cracking the Stage-2 Root Black Box — Are Internal Characters of Stage-2 Roots
(Root-Initial, Root-Final, Gallows Class, Dominant Vowel) Also Semantic/Taxonomic Classifiers?

Applies the exact Exp283 smoking-gun protocol (Zero Currier dialect confound: strictly within
Currier B alone and strictly within Currier A alone) directly to Stage-2 ROOT types (R1 != R2):
  1. Same Root-Initial char (R[0]) vs. Different Root-Initial char
  2. Same Root-Final char (R[-1]) vs. Different Root-Final char
  3. Same Gallows class ({k, t, p, f, NONE}) vs. Different Gallows class
  4. Same Dominant Vowel ({e, o, a, NONE}) vs. Different Dominant Vowel
  5. Direct comparison against real Medieval Latin (Celsus) 4-char stem Initial/Final/Vowel controls!

Decisive test:
  - If Root-Initial / Vowel hits z >> 3 (far above Latin), then EVEN Stage-2 roots are
    compositional Wilkins-style taxonomic codes!
  - If z ~ 0..2 (matching Latin), then Stage-2 roots are opaque lexical/concept IDs wrapped
    inside MS 408's taxonomic Suffix/Prefix classifiers!
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp293_stage2_root_internal_semantic_classifier_test.json"


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _gallows_cls(r: str) -> str:
    for g in ("k", "t", "p", "f"):
        if g in r:
            return g
    return "NONE"


def _dom_vowel(r: str) -> str:
    for v in ("e", "o", "a"):
        if v in r:
            return v
    return "NONE"


def _coherence_test(
    folio_roots: dict[str, list[str]],
    feature_fn,
    min_freq: int = 8,
    n_perm: int = 1000,
    seed: int = 293,
) -> dict:
    folios = sorted(folio_roots.keys())
    D = len(folios)
    f2i = {f: i for i, f in enumerate(folios)}
    tot = Counter(r for rs in folio_roots.values() for r in rs if len(r) >= 2)
    types = [r for r, c in tot.items() if c >= min_freq]
    T = len(types)
    if T < 25:
        return {"n_types": T, "z": 0.0, "p": 1.0}
    t2i = {r: i for i, r in enumerate(types)}

    tf = np.zeros((T, D), dtype=float)
    df = np.zeros(T, dtype=float)
    for f, rs in folio_roots.items():
        fi = f2i[f]
        c = Counter(r for r in rs if r in t2i)
        denom = max(len(rs), 1)
        for r, cnt in c.items():
            wi = t2i[r]
            tf[wi, fi] = math.log1p(cnt) / math.log1p(denom)
            df[wi] += 1.0
    idf = np.log((D + 1.0) / (df + 1.0)) + 1.0
    X = tf * idf[:, None]
    Xc = X - X.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Xn = Xc / norms
    sim = Xn @ Xn.T

    feats = [feature_fn(r) for r in types]
    iu, ju = np.triu_indices(T, k=1)
    sim_u = sim[iu, ju]

    def _diff(f_arr):
        same = np.array([f_arr[i] == f_arr[j] for i, j in zip(iu, ju)], dtype=bool)
        if same.sum() < 5 or (~same).sum() < 5:
            return 0.0
        return float(sim_u[same].mean() - sim_u[~same].mean())

    obs = _diff(feats)
    rng = random.Random(seed)
    nulls = []
    for _ in range(n_perm):
        sh = feats[:]
        rng.shuffle(sh)
        nulls.append(_diff(sh))
    mu = float(np.mean(nulls))
    sd = float(np.std(nulls)) or 1e-9
    p = (1 + sum(1 for v in nulls if v >= obs)) / (n_perm + 1)
    return {
        "n_types": T,
        "obs_same_minus_diff": round(obs, 5),
        "z": round((obs - mu) / sd, 2),
        "p": round(p, 5),
    }


def run_exp293() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fr_A, fr_B = defaultdict(list), defaultdict(list)
    for ln in lines_obj:
        if ln.section not in ("H", "P", "B", "S"):
            continue
        for t in ln.tokens:
            r = _stage2_root(t.word, sub_map)
            if ln.language == "A":
                fr_A[ln.folio].append(r)
            elif ln.language == "B":
                fr_B[ln.folio].append(r)

    # Latin Celsus 4-char stem control (110 chunks matching Currier B folio count)
    celsus_w = [w[:4] for w in re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower()) if len(w) >= 4]
    step = max(len(celsus_w) // 110, 20)
    fr_Lat = {f"C{i:03d}": celsus_w[i * step:(i + 1) * step] for i in range(110)}

    feats = {
        "root_initial_char": lambda r: r[0],
        "root_final_char": lambda r: r[-1],
        "gallows_class": _gallows_cls,
        "dominant_vowel": _dom_vowel,
    }
    res_B, res_A, res_Lat = {}, {}, {}
    for idx, (fname, fn) in enumerate(feats.items()):
        res_B[fname] = _coherence_test(fr_B, fn, min_freq=8, n_perm=500, seed=10 + idx)
        res_A[fname] = _coherence_test(fr_A, fn, min_freq=6, n_perm=500, seed=20 + idx)
        if fname != "gallows_class":
            res_Lat[fname] = _coherence_test(fr_Lat, fn, min_freq=8, n_perm=500, seed=30 + idx)

    res = {
        "experiment": "Exp293_Stage2_Root_Internal_Semantic_Classifier_Test",
        "currierB_root_internal": res_B,
        "currierA_root_internal": res_A,
        "latin_celsus_stem4_control": res_Lat,
        "headline_metrics": {
            "currierB_root_init_z": res_B["root_initial_char"]["z"],
            "currierB_root_init_p": res_B["root_initial_char"]["p"],
            "currierB_root_final_z": res_B["root_final_char"]["z"],
            "currierB_root_final_p": res_B["root_final_char"]["p"],
            "currierB_gallows_z": res_B["gallows_class"]["z"],
            "currierB_gallows_p": res_B["gallows_class"]["p"],
            "currierB_vowel_z": res_B["dominant_vowel"]["z"],
            "currierB_vowel_p": res_B["dominant_vowel"]["p"],
            "currierA_root_init_z": res_A["root_initial_char"]["z"],
            "currierA_root_init_p": res_A["root_initial_char"]["p"],
            "currierA_root_final_z": res_A["root_final_char"]["z"],
            "currierA_root_final_p": res_A["root_final_char"]["p"],
            "currierA_gallows_z": res_A["gallows_class"]["z"],
            "currierA_vowel_z": res_A["dominant_vowel"]["z"],
            "latin_stem_init_z": res_Lat["root_initial_char"]["z"],
            "latin_stem_final_z": res_Lat["root_final_char"]["z"],
            "claimed_historical_plaintext_words": 0,
        },
        "verdict": (
            f"Stage-2 Root-Internal Semantic Classifier Audit (Zero Dialect Confound): "
            f"Currier B Root-Init z={res_B['root_initial_char']['z']:+.2f}, Root-Final z={res_B['root_final_char']['z']:+.2f}, "
            f"Gallows z={res_B['gallows_class']['z']:+.2f}, Vowel z={res_B['dominant_vowel']['z']:+.2f}; "
            f"Currier A Root-Init z={res_A['root_initial_char']['z']:+.2f}, Root-Final z={res_A['root_final_char']['z']:+.2f}, "
            f"Gallows z={res_A['gallows_class']['z']:+.2f}, Vowel z={res_A['dominant_vowel']['z']:+.2f} "
            f"(vs. Latin Stem-Init z={res_Lat['root_initial_char']['z']:+.2f}, Stem-Final z={res_Lat['root_final_char']['z']:+.2f})."
        ),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.name}")
    print("  Currier B:", {k: (v["z"], v["p"]) for k, v in res_B.items()})
    print("  Currier A:", {k: (v["z"], v["p"]) for k, v in res_A.items()})
    print("  Latin Ctr:", {k: (v["z"], v["p"]) for k, v in res_Lat.items()})
    return res


if __name__ == "__main__":
    run_exp293()
