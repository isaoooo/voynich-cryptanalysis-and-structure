#!/usr/bin/env python3
"""
Exp363: Folio-Level Causal Sufficiency Stress-Test — Does a Hidden 6th Sub-Slot Lexical Layer
(e.g., Plant-Specific Proper Names!) Emerge at the FOLIO Level in Herbal-A, Herbal-B, Balneo, or Q20?

Exp362 proved that at the PARAGRAPH level in Q20 and Balneo, swapping surface spellings strictly
inside identical 5-slot tuples `(P|G|V|RF|S)` leaves ZERO statistically significant residual
lexical identity (`Q20 emp_p = 0.157`, `Balneo emp_p = 0.980`).

Now we test the exact same causal swap protocol (`50x` Monte Carlo) at the **FOLIO level**
(`Top-Half 50% -> Bottom-Half 50%` of the SAME folio vs. OTHER folios in the same section!)
across ALL 4 major prose sections:
  - Herbal-A (Scribe 1, ~87 plant folios — the prime candidate for plant-specific names!)
  - Herbal-B (Currier B herbal folios)
  - Balneo (Scribe 2, 19 bath folios)
  - Q20 Recipes (Scribe 3, 23 recipe folios)
Tested at BOTH `df <= 50%` AND rare `df <= 20%` (where folio-specific species names must live!).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp363_folio_level_6th_layer_causal_sufficiency_across_all_sections.json"


def _folio_echo_lift(folio_words: dict[str, list[str]], max_df_frac: float) -> float:
    folios = sorted(f for f, ws in folio_words.items() if len(ws) >= 20)
    n_f = len(folios)
    df = Counter(w for f in folios for w in set(folio_words[f]))
    content = {w for w, c in df.items() if c <= max_df_frac * n_f and len(w) >= 2}
    halves = [
        (set(folio_words[f][:len(folio_words[f]) // 2]) & content,
         set(folio_words[f][len(folio_words[f]) // 2:]) & content)
        for f in folios
    ]
    sr, orr = [], []
    for i, (h1, h2) in enumerate(halves):
        if not h1:
            continue
        sr.append(len(h1 & h2) / len(h1))
        orr.append(float(np.mean([
            len(h1 & halves[j][1]) / len(h1) for j in range(n_f) if j != i
        ])))
    return float(np.mean(sr) / max(np.mean(orr), 1e-12)) if sr else 1.0


def _test_section(folio_words: dict[str, list[str]], sub_map: dict[str, str], n_reps: int = 50, seed: int = 363) -> dict:
    folios = sorted(f for f, ws in folio_words.items() if len(ws) >= 20)
    fw = {f: folio_words[f] for f in folios}
    pools: dict[str, list[str]] = defaultdict(list)
    w2t: dict[str, str] = {}
    for f in folios:
        for w in fw[f]:
            if w not in w2t:
                w2t[w] = "|".join(_extract_5slots(w, sub_map))
            pools[w2t[w]].append(w)

    obs50 = _folio_echo_lift(fw, 0.50)
    obs20 = _folio_echo_lift(fw, 0.20)

    rng = random.Random(seed)
    sw50, sw20 = [], []
    for _ in range(n_reps):
        sfw = {f: [rng.choice(pools[w2t[w]]) for w in fw[f]] for f in folios}
        sw50.append(_folio_echo_lift(sfw, 0.50))
        sw20.append(_folio_echo_lift(sfw, 0.20))

    m50, m20 = float(np.mean(sw50)), float(np.mean(sw20))
    p50 = float((1 + sum(1 for x in sw50 if x >= obs50)) / (n_reps + 1))
    p20 = float((1 + sum(1 for x in sw20 if x >= obs20)) / (n_reps + 1))
    exp50 = round(100.0 * (m50 - 1.0) / max(obs50 - 1.0, 1e-12), 1) if obs50 > 1.0 else 100.0
    exp20 = round(100.0 * (m20 - 1.0) / max(obs20 - 1.0, 1e-12), 1) if obs20 > 1.0 else 100.0

    return {
        "n_folios": len(folios),
        "n_tokens": sum(len(v) for v in fw.values()),
        "df50_obs_lift": round(obs50, 4),
        "df50_swapped_lift_mean": round(m50, 4),
        "df50_excess_6th_layer": round(obs50 - m50, 4),
        "df50_pct_explained_by_5slot": exp50,
        "df50_emp_p_6th_layer": round(p50, 4),
        "df20_rare_obs_lift": round(obs20, 4),
        "df20_rare_swapped_lift_mean": round(m20, 4),
        "df20_rare_excess_6th_layer": round(obs20 - m20, 4),
        "df20_rare_pct_explained_by_5slot": exp20,
        "df20_rare_emp_p_6th_layer": round(p20, 4),
    }


def run_exp363() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    sec_fw: dict[str, dict[str, list[str]]] = {
        "Herbal-A": defaultdict(list),
        "Herbal-B": defaultdict(list),
        "Balneo": defaultdict(list),
        "Q20-Recipes": defaultdict(list),
    }
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        f = ln.folio
        m = fmeta.get(f, {})
        sec, lang = m.get("I", "?"), m.get("L", "?")
        if sec == "H" and lang == "A":
            sec_fw["Herbal-A"][f].extend(ws)
        elif sec == "H" and lang == "B":
            sec_fw["Herbal-B"][f].extend(ws)
        elif sec == "B":
            sec_fw["Balneo"][f].extend(ws)
        elif sec == "S" and str(ln.quire) == "T":
            sec_fw["Q20-Recipes"][f].extend(ws)

    out = {"experiment": "Exp363", "sections": {}}
    for idx, (name, fw) in enumerate(sec_fw.items()):
        out["sections"][name] = _test_section(fw, sub_map, n_reps=50, seed=3630 + idx)

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp363 saved to {OUT_JSON}")
    for name, d in out["sections"].items():
        print(f"  {name:12s} (n={d['n_folios']:2d}f): df50 obs={d['df50_obs_lift']:.3f}x vs swap={d['df50_swapped_lift_mean']:.3f}x ({d['df50_pct_explained_by_5slot']}% exp, p={d['df50_emp_p_6th_layer']:.4f}) | df20 rare obs={d['df20_rare_obs_lift']:.3f}x vs swap={d['df20_rare_swapped_lift_mean']:.3f}x ({d['df20_rare_pct_explained_by_5slot']}% exp, p={d['df20_rare_emp_p_6th_layer']:.4f})")
    return out


if __name__ == "__main__":
    run_exp363()
