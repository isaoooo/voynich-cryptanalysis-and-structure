#!/usr/bin/env python3
"""
Exp568 (External Decipherment Probe / 勝負手 — Cross-Language 720-Bijection & Physical Label Anchor):
1. Part A (Language Specificity Torture Test):
   Applies Exp565's EXACT double-centered zero-diagonal blind Odd->Even 6!=720 bijection protocol to:
     - Authentic Latin medical prose: Celsus *De Medicina* (`celsus_latin_words.txt`)
     - Non-Latin Romance medieval prose/verse: Old Italian (`italian_old_words.txt`, 6 morphological classes)
     - Shuffled-order Negative Control (verifying zero false positive when syntax is destroyed)
   Answers whether Exp565's r=+0.545 alignment is Latin-specific or generic Romance Verb/Noun flow.
2. Part B (Direct Physical Diagram-Label Anchor Test — Pharma @Lf Plant Parts vs @Lc Jars vs Zodiac @Lz vs Balneo @Ln):
   Direct falsifiable prediction from Exp565:
   If `-edy` truly encodes a VERB/predicate class while `-or/-ol/-y/-in` encode NOUN/object classes,
   then on MS 408's physical object labels (which name physical plants, jars, and nymphs — NOT procedures!),
   `-edy` MUST collapse toward ~0% while `-or/-ol/-y/-in` dominate, AND we test whether `@Lf` (plants)
   vs `@Lc` (jars) vs `@Lz` (zodiac) vs `@Ln` (balneo) separate cleanly across the 6 suffixes (including Odd->Even).
"""
import itertools
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum
from exp565_torture_tested_6suffix_to_latin_inflection_720bijection import (
    MS_SUFS, LAT_NAMES, _ms_suf, _lat_cls, _double_centered_offdiag_pmi, _eval_720_blind,
)

OUT_JSON = ROOT / "results" / "exp568_cross_language_720bijection_and_physical_label_suffix_anchor.json"

# Clean 6-class Old Italian morphological suffix partition (Verbs vs Nouns/Adjectives)
ITA_CLASSES = [
    ("ITA_V_INF_GER", ("are", "ere", "ire", "ando", "endo")),     # Infinitive / gerund verbs
    ("ITA_V_FIN_PART", ("ato", "ito", "uto", "ava", "eva", "iva", "ono", "ano", "ete", "ate")),  # Finite/participle verbs
    ("ITA_N_MASC_SG", ("o", "io", "ore", "one")),                 # Masculine singular nouns/adj
    ("ITA_N_FEM_SG", ("a", "ia", "ezza", "ura")),                 # Feminine singular nouns/adj
    ("ITA_N_MASC_PL", ("i", "ni", "ri", "ti")),                   # Masculine plural nouns/adj
    ("ITA_N_FEM_PL_E", ("e", "te", "ne", "le")),                  # Feminine plural / -e nouns/adj
]
ITA_NAMES = [c[0] for c in ITA_CLASSES]


def _ita_cls(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    if len(w) < 3:
        return ""
    for nm, sufs in ITA_CLASSES:
        for s in sufs:
            if w.endswith(s) and len(w) > len(s) + (0 if len(s) >= 2 else 2):
                return nm
    return ""


def _chunk_words(words: list[str], chunk_len: int = 10) -> list[list[str]]:
    return [words[i:i + chunk_len] for i in range(0, len(words) - chunk_len + 1, chunk_len)]


def run_exp568() -> dict:
    rng = random.Random(568)
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # MS 408 Currier-B/Other prose Odd & Even matrices (exact Exp565 setup)
    ms_odd, ms_evn = [], []
    prose_suf_cnt = Counter()
    prose_suf_odd, prose_suf_evn = Counter(), Counter()
    balneo_prose_cnt = Counter()
    currierA_prose_cnt = Counter()
    label_cnt = {k: Counter() for k in ["Lf_Plant", "Lc_Jar", "Lz_Zodiac", "Ln_Balneo", "All_Labels"]}
    label_odd = {k: Counter() for k in ["Lf_Plant", "Lc_Jar", "Lz_Zodiac", "Ln_Balneo", "All_Labels"]}
    label_evn = {k: Counter() for k in ["Lf_Plant", "Lc_Jar", "Lz_Zodiac", "Ln_Balneo", "All_Labels"]}

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        is_odd = _fnum(ln.folio) % 2 == 1
        if "P" in lt and len(ln.tokens) >= 3 and not (ln.section == "H" and str(ln.language) == "A"):
            tags = [_ms_suf(t.word) for t in ln.tokens]
            (ms_odd if is_odd else ms_evn).append(tags)
            for s in tags:
                if s:
                    prose_suf_cnt[s] += 1
                    (prose_suf_odd if is_odd else prose_suf_evn)[s] += 1
                    if ln.section == "B":
                        balneo_prose_cnt[s] += 1
        elif "P" in lt and len(ln.tokens) >= 3 and (ln.section == "H" and str(ln.language) == "A"):
            for t in ln.tokens:
                s = _ms_suf(t.word)
                if s:
                    currierA_prose_cnt[s] += 1
        elif "L" in lt:
            # Physical diagram labels
            sec = ln.section
            cat = None
            if sec == "P" and ("Lf" in lt or "Lp" in lt):
                cat = "Lf_Plant"
            elif sec == "P" and "Lc" in lt:
                cat = "Lc_Jar"
            elif sec == "Z":
                cat = "Lz_Zodiac"
            elif sec == "B":
                cat = "Ln_Balneo"
            for t in ln.tokens:
                s = _ms_suf(t.word)
                if not s:
                    continue
                label_cnt["All_Labels"][s] += 1
                (label_odd if is_odd else label_evn)["All_Labels"][s] += 1
                if cat:
                    label_cnt[cat][s] += 1
                    (label_odd if is_odd else label_evn)[cat][s] += 1

    M_odd = _double_centered_offdiag_pmi(ms_odd, MS_SUFS)
    M_evn = _double_centered_offdiag_pmi(ms_evn, MS_SUFS)

    # Part A: External Corpora (Celsus Latin Medicine, Old Italian, Shuffled Italian NegCtrl)
    celsus_words = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split() if len(w) >= 2]
    ita_words = [w for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").split() if len(w) >= 2]
    ita_shuf = list(ita_words)
    rng.shuffle(ita_shuf)

    celsus_tags = [[_lat_cls(w) for w in ch] for ch in _chunk_words(celsus_words, 10)]
    ita_tags = [[_ita_cls(w) for w in ch] for ch in _chunk_words(ita_words, 10)]
    shuf_tags = [[_ita_cls(w) for w in ch] for ch in _chunk_words(ita_shuf, 10)]

    M_cel = _double_centered_offdiag_pmi(celsus_tags, LAT_NAMES)
    M_ita = _double_centered_offdiag_pmi(ita_tags, ITA_NAMES)
    M_shf = _double_centered_offdiag_pmi(shuf_tags, ITA_NAMES)

    res_cel = _eval_720_blind(M_odd, M_evn, M_cel)
    # For Italian, relabel mapping keys using ITA_NAMES
    res_ita_raw = _eval_720_blind(M_odd, M_evn, M_ita)
    lat_to_ita = dict(zip(LAT_NAMES, ITA_NAMES))
    res_ita_raw["frozen_odd_mapping"] = {k: lat_to_ita[v] for k, v in res_ita_raw["frozen_odd_mapping"].items()}
    res_shf_raw = _eval_720_blind(M_odd, M_evn, M_shf)
    res_shf_raw["frozen_odd_mapping"] = {k: lat_to_ita[v] for k, v in res_shf_raw["frozen_odd_mapping"].items()}

    # Part B: Physical Label Suffix Profile vs Currier-B Prose
    def _pcts(cnt: Counter) -> dict:
        tot = max(sum(cnt.values()), 1)
        return {s: round(100.0 * cnt[s] / tot, 2) for s in MS_SUFS}

    # Exact Fisher test: -edy collapse on All_Labels vs Currier-B Prose
    prose_edy = prose_suf_cnt["edy"]
    prose_non = sum(prose_suf_cnt.values()) - prose_edy
    lab_edy = label_cnt["All_Labels"]["edy"]
    lab_non = sum(label_cnt["All_Labels"].values()) - lab_edy
    or_edy, p_edy = fisher_exact([[lab_edy, lab_non], [prose_edy, prose_non]])

    # Odd and Even replication of -edy collapse
    or_edy_odd, p_edy_odd = fisher_exact([
        [label_odd["All_Labels"]["edy"], sum(label_odd["All_Labels"].values()) - label_odd["All_Labels"]["edy"]],
        [prose_suf_odd["edy"], sum(prose_suf_odd.values()) - prose_suf_odd["edy"]],
    ])
    or_edy_evn, p_edy_evn = fisher_exact([
        [label_evn["All_Labels"]["edy"], sum(label_evn["All_Labels"].values()) - label_evn["All_Labels"]["edy"]],
        [prose_suf_evn["edy"], sum(prose_suf_evn.values()) - prose_suf_evn["edy"]],
    ])

    # Chi-square across 4 physical label types (Lf_Plant, Lc_Jar, Lz_Zodiac, Ln_Balneo) x 6 suffixes
    cats4 = ["Lf_Plant", "Lc_Jar", "Lz_Zodiac", "Ln_Balneo"]
    mat4 = np.array([[label_cnt[c][s] for s in MS_SUFS] for c in cats4], dtype=float)
    chi2_4, p_4, _, _ = chi2_contingency(mat4 + 0.5)

    # Specifically compare Pharma Lf_Plant vs Lc_Jar across the 6 suffixes
    mat_ph = np.array([[label_cnt["Lf_Plant"][s] for s in MS_SUFS], [label_cnt["Lc_Jar"][s] for s in MS_SUFS]], dtype=float)
    chi2_ph, p_ph, _, _ = chi2_contingency(mat_ph + 0.5)

    # Dialect-matched controls: Balneo @Ln vs Balneo Prose, and Pharma @Lf vs Currier-A Prose
    or_bal_edy, p_bal_edy = fisher_exact([
        [label_cnt["Ln_Balneo"]["edy"], sum(label_cnt["Ln_Balneo"].values()) - label_cnt["Ln_Balneo"]["edy"]],
        [balneo_prose_cnt["edy"], sum(balneo_prose_cnt.values()) - balneo_prose_cnt["edy"]],
    ])
    or_bal_y, p_bal_y = fisher_exact([
        [label_cnt["Ln_Balneo"]["y"], sum(label_cnt["Ln_Balneo"].values()) - label_cnt["Ln_Balneo"]["y"]],
        [balneo_prose_cnt["y"], sum(balneo_prose_cnt.values()) - balneo_prose_cnt["y"]],
    ])
    or_lf_y, p_lf_y = fisher_exact([
        [label_cnt["Lf_Plant"]["y"], sum(label_cnt["Lf_Plant"].values()) - label_cnt["Lf_Plant"]["y"]],
        [currierA_prose_cnt["y"], sum(currierA_prose_cnt.values()) - currierA_prose_cnt["y"]],
    ])
    or_lf_in, p_lf_in = fisher_exact([
        [label_cnt["Lf_Plant"]["in"], sum(label_cnt["Lf_Plant"].values()) - label_cnt["Lf_Plant"]["in"]],
        [currierA_prose_cnt["in"], sum(currierA_prose_cnt.values()) - currierA_prose_cnt["in"]],
    ])

    out = {
        "experiment": "Exp568: Cross-Language 720-Bijection (Celsus Latin vs Old Italian) & Physical Label Suffix Anchor",
        "part_a_external_720_bijection": {
            "celsus_latin_medicine": res_cel,
            "old_italian_non_latin": res_ita_raw,
            "shuffled_italian_negctrl": res_shf_raw,
        },
        "part_b_physical_label_anchor": {
            "prose_n": sum(prose_suf_cnt.values()),
            "prose_pcts": _pcts(prose_suf_cnt),
            "balneo_prose_pcts": _pcts(balneo_prose_cnt),
            "currierA_prose_pcts": _pcts(currierA_prose_cnt),
            "labels_n": {k: sum(v.values()) for k, v in label_cnt.items()},
            "labels_pcts": {k: _pcts(v) for k, v in label_cnt.items()},
            "edy_collapse_all_labels_vs_prose_or": round(float(or_edy), 4),
            "edy_collapse_all_labels_vs_prose_p": float(f"{p_edy:.3e}"),
            "edy_collapse_odd_or": round(float(or_edy_odd), 4),
            "edy_collapse_odd_p": float(f"{p_edy_odd:.3e}"),
            "edy_collapse_even_or": round(float(or_edy_evn), 4),
            "edy_collapse_even_p": float(f"{p_edy_evn:.3e}"),
            "within_balneo_ln_vs_prose_edy_or": round(float(or_bal_edy), 4),
            "within_balneo_ln_vs_prose_edy_p": float(f"{p_bal_edy:.3e}"),
            "within_balneo_ln_vs_prose_y_or": round(float(or_bal_y), 4),
            "within_balneo_ln_vs_prose_y_p": float(f"{p_bal_y:.3e}"),
            "within_currierA_lf_vs_prose_y_or": round(float(or_lf_y), 4),
            "within_currierA_lf_vs_prose_y_p": float(f"{p_lf_y:.3e}"),
            "within_currierA_lf_vs_prose_in_or": round(float(or_lf_in), 4),
            "within_currierA_lf_vs_prose_in_p": float(f"{p_lf_in:.3e}"),
            "label_4type_x_6suffix_chi2": round(float(chi2_4), 2),
            "label_4type_x_6suffix_p": float(f"{p_4:.3e}"),
            "pharma_lf_vs_lc_6suffix_chi2": round(float(chi2_ph), 2),
            "pharma_lf_vs_lc_6suffix_p": float(f"{p_ph:.3e}"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Exp568 Part A (720-perm blind Even):")
    print(f"  Celsus Latin  : Even r={res_cel['blind_even_frozen_r']:+.4f} (rank {res_cel['blind_even_rank_of_720']}/720, p={res_cel['blind_even_exact_720perm_p']:.5f}) | {res_cel['frozen_odd_mapping']}")
    print(f"  Old Italian   : Even r={res_ita_raw['blind_even_frozen_r']:+.4f} (rank {res_ita_raw['blind_even_rank_of_720']}/720, p={res_ita_raw['blind_even_exact_720perm_p']:.5f}) | {res_ita_raw['frozen_odd_mapping']}")
    print(f"  Shuffled NegCt: Even r={res_shf_raw['blind_even_frozen_r']:+.4f} (rank {res_shf_raw['blind_even_rank_of_720']}/720, p={res_shf_raw['blind_even_exact_720perm_p']:.5f})")
    print("Exp568 Part B (Physical Diagram Labels vs Currier-B Prose):")
    print(f"  Prose (n={sum(prose_suf_cnt.values())}): {_pcts(prose_suf_cnt)}")
    for k in ["All_Labels", "Lf_Plant", "Lc_Jar", "Lz_Zodiac", "Ln_Balneo"]:
        print(f"  {k:10s} (n={sum(label_cnt[k].values()):4d}): {_pcts(label_cnt[k])}")
    print(f"  -edy collapse All_Labels vs Prose: OR={or_edy:.4f} (p={p_edy:.2e}) | Odd OR={or_edy_odd:.4f} / Even OR={or_edy_evn:.4f}")
    print(f"  Within-Balneo @Ln vs Balneo Prose: -edy OR={or_bal_edy:.4f} (p={p_bal_edy:.2e}), -y OR={or_bal_y:.4f} (p={p_bal_y:.2e})")
    print(f"  Within-CurrierA @Lf vs CurrierA Prose: -y OR={or_lf_y:.4f} (p={p_lf_y:.2e}), -in OR={or_lf_in:.4f} (p={p_lf_in:.2e})")
    print(f"  4-Label-Type x 6-Suffix chi2={chi2_4:.2f} (p={p_4:.2e}) | Pharma Lf vs Lc chi2={chi2_ph:.2f} (p={p_ph:.2e})")
    return out


if __name__ == "__main__":
    run_exp568()
