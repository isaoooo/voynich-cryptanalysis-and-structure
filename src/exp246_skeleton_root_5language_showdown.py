#!/usr/bin/env python3
"""
Exp246: Stage-2 Allomorph Skeleton & Stage-3 Pure-Consonantal Skeleton Roots —
5-Language Multilingual Showdown (N = 10,000 Matched Roots)!

Exp245 discovered that collapsing Odd-validated d=1 allomorphs (ee->e, l/r, etc.) boosts
Currier A<->B Top-80 Jaccard to 0.5686 (+18.1% over Stage-1 peeled cores!), yet Even-Quire
root hapax only drops 64.0% -> 61.3%.

Exp246 tests TWO progressive root-stripping layers on MS 408 against the exact same 5 real
historical languages from Exp244 (N = 10,000 matched roots):
  - Stage2_Allomorph_Skeleton : Exp245 Odd-only sub_map + run collapse
  - Stage3_Consonantal_Skeleton: Stripping Voynich vowel-like glyphs {e, o, a, i, y} + runs
    (exact Voynich analog of Semitic/Latin Abjad consonantal skeletons!)

Measures:
  1. Does Stage-3 Consonantal Skeleton finally land MS 408's Heaps beta (0.659 -> ?) &
     Hapax % (64.2% -> ?) directly inside the natural-language root envelope (34–45%)?
  2. Standardized 4D distance & 40x40 Root Graphlet QAP against all 5 historical languages!
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp219_nomenclator_word_graphlet_attack import _build_word_graphlet, _graphlet_qap_align
from exp244_pure_root_multilingual_network_showdown import _root_macro_stats, _to_lines, _abjad_root
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp246_skeleton_root_5language_showdown.json"
VOY_VOWELS = set("eoaiy")


def _consonantal_skeleton(core: str) -> str:
    s = "".join(ch for ch in core if ch not in VOY_VOWELS)
    s = re.sub(r"(.)\1+", r"\1", s)
    return s if len(s) >= 1 else core[:1]


def run_exp246() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_s1, ms_s2, ms_s3 = [], [], []
    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        for t in ln.tokens:
            if t.word.isalpha() and len(t.word) >= 3:
                c = _peel_voynich_core(t.word)
                if len(c) >= 2:
                    ms_s1.append(c)
                    ms_s2.append(_skeletonize_core(c, sub_map, True))
                    ms_s3.append(_consonantal_skeleton(c))

    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    cel_raw = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha() and len(w) >= 3]
    mac_raw = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and len(w) >= 3]
    ita_raw = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha() and len(w) >= 3]
    bencao_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8", errors="ignore")
    bc_toks = [w for w in bencao_txt.split() if len(w) >= 1]
    if len(bc_toks) < 5000:
        bc_toks = [ch for ch in bencao_txt if not ch.isspace()]

    ext_corpora = {
        "Abjad_Consonantal_Latin": [_abjad_root(w) for w in cel_raw[:10000]],
        "Latin_Celsus_4char": [w[:4] for w in cel_raw[:10000]],
        "Old_Italian_4char": [w[:4] for w in ita_raw[:10000]],
        "Chinese_Bencao_Herbal": bc_toks[:10000],
        "Latin_Macer_4char": [w[:4] for w in mac_raw[:10000]],
    }

    keys4 = ["heaps_beta", "hapax_type_pct", "fano_burstiness", "root_bigram_H2"]

    def _eval_ms_stage(stage_name: str, ms_toks: list[str]) -> dict:
        all_c = {stage_name: ms_toks[:10000], **ext_corpora}
        stats = {k: _root_macro_stats(v) for k, v in all_c.items()}
        names = list(all_c.keys())
        X = np.array([[stats[nm][k] for k in keys4] for nm in names], dtype=float)
        Z = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-9)
        ms_z = Z[0]

        ms_lns = _to_lines(ms_toks[:10000], 8)
        ms_v40 = [w for w, _ in Counter(ms_toks[:10000]).most_common(40)]
        M1, M2, Fm = _build_word_graphlet(ms_lns, ms_v40)

        ext_rows = []
        for i, nm in enumerate(names[1:], 1):
            d4 = float(np.linalg.norm(Z[i] - ms_z))
            lns = _to_lines(all_c[nm], 8)
            v40 = [w for w, _ in Counter(all_c[nm]).most_common(40)]
            A1, A2, Fa = _build_word_graphlet(lns, v40)
            _, _, qst = _graphlet_qap_align(M1, M2, Fm, A1, A2, Fa, n_perm=300, seed=42)
            ext_rows.append({
                "language": nm,
                "dist_4d": round(d4, 3),
                "qap_z": round(qst["rel_z"], 3),
                "qap_p": qst["perm_p"],
            })
        ext_rows.sort(key=lambda x: x["dist_4d"])
        return {
            "ms408_stats": stats[stage_name],
            "closest_language": ext_rows[0]["language"],
            "closest_4d_dist": ext_rows[0]["dist_4d"],
            "best_qap_language": max(ext_rows, key=lambda x: x["qap_z"])["language"],
            "best_qap_z": max(ext_rows, key=lambda x: x["qap_z"])["qap_z"],
            "best_qap_p": max(ext_rows, key=lambda x: x["qap_z"])["qap_p"],
            "all_5_languages": ext_rows,
        }

    ev_s1 = _eval_ms_stage("Stage1_Peeled_Cores", ms_s1)
    ev_s2 = _eval_ms_stage("Stage2_Allomorph_Skeleton", ms_s2)
    ev_s3 = _eval_ms_stage("Stage3_Consonantal_Skeleton", ms_s3)

    res = {
        "experiment": "Exp246_Skeleton_Root_5Language_Showdown",
        "Stage1_Peeled_Cores": ev_s1,
        "Stage2_Allomorph_Skeleton": ev_s2,
        "Stage3_Consonantal_Skeleton": ev_s3,
        "headline_metrics": {
            "s1_hapax_pct": ev_s1["ms408_stats"]["hapax_type_pct"],
            "s2_hapax_pct": ev_s2["ms408_stats"]["hapax_type_pct"],
            "s3_hapax_pct": ev_s3["ms408_stats"]["hapax_type_pct"],
            "s1_closest_4d_dist": ev_s1["closest_4d_dist"],
            "s2_closest_4d_dist": ev_s2["closest_4d_dist"],
            "s3_closest_4d_dist": ev_s3["closest_4d_dist"],
            "s3_closest_language": ev_s3["closest_language"],
            "s3_best_qap_z": ev_s3["best_qap_z"],
            "s3_best_qap_p": ev_s3["best_qap_p"],
            "s3_heaps_beta": ev_s3["ms408_stats"]["heaps_beta"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for nm, ev in [("Stage1 Peeled", ev_s1), ("Stage2 Allomorph", ev_s2), ("Stage3 Consonantal", ev_s3)]:
        st = ev["ms408_stats"]
        print(f"  {nm:18s}: V={st['n_unique_roots']:4d} | beta={st['heaps_beta']:.3f} | hapax={st['hapax_type_pct']:5.1f}% | "
              f"Fano={st['fano_burstiness']:.3f} | H2={st['root_bigram_H2']:.2f}b | "
              f"#1={ev['closest_language']} (d4D={ev['closest_4d_dist']:.3f}) | QAP={ev['best_qap_z']:+.2f} ({ev['best_qap_language']})")
    return res


if __name__ == "__main__":
    run_exp246()
