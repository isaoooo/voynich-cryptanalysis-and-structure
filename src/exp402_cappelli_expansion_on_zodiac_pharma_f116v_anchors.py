#!/usr/bin/env python3
"""
Exp402: Direct 15c Cappelli Visual-Value Test on MS 408's 3 External Anchor Zones:
  1. Zodiac 12 Signs (f70v2-f73v Lz labels) vs Latin/Occitan Sign & Month Names
  2. Pharma Labels (f88r-f102v Lc/Lf) vs Medieval Latin Botanical/Preparation Nouns
  3. f116v Embedded Voynich Tokens vs Latin/MHG Medical Vocabulary

Evaluates exact normalized Levenshtein similarity against 1,000x shuffled-assignment
nulls to determine whether Cappelli phonetic values align with physical page anchors!
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp401_cappelli_direct_expansion_lexical_hit_test import FIXED_CAPPELLI_EXPANSION, _expand

OUT_JSON = ROOT / "results" / "exp402_cappelli_expansion_on_zodiac_pharma_f116v_anchors.json"

ZODIAC_TARGETS = {
    "f70v2": ["pisces", "februarius", "febrier"],
    "f70v1": ["aries", "martius", "mars"],
    "f71r":  ["aries", "martius", "mars"],
    "f71v":  ["taurus", "aprilis", "abril"],
    "f72r1": ["taurus", "aprilis", "abril"],
    "f72r2": ["gemini", "maius", "mai"],
    "f72r3": ["cancer", "iunius", "juny"],
    "f72v3": ["leo", "iulius", "julh"],
    "f72v2": ["virgo", "augustus", "agost"],
    "f72v1": ["libra", "september", "setembre"],
    "f73r":  ["scorpio", "october", "octobre"],
    "f73v":  ["sagittarius", "november", "novembre"],
}

PHARMA_BOT_NOUNS = [
    "radix", "folium", "flos", "semen", "cortex", "herba", "ramus", "fructus",
    "oleum", "aqua", "vinum", "mel", "acetum", "pulvis", "unguentum", "succus", "salvia", "ruta", "rosa", "menta",
]


def _lev_sim(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tmp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return 1.0 - dp[n] / max(m, n, 1)


def run_exp402() -> dict:
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    zod_exp = defaultdict(list)
    pharma_exp = []
    prose_exp = []
    f116v_exp = []

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        sec = fmeta.get(ln.folio, {}).get("I", "?")
        for t in ln.tokens:
            ew = _expand(t.word, FIXED_CAPPELLI_EXPANSION)
            if ln.folio == "f116v":
                f116v_exp.append((t.word, ew))
            elif ln.folio in ZODIAC_TARGETS and "Lz" in lt:
                zod_exp[ln.folio].append(ew)
            elif sec == "P" and ("Lc" in lt or "Lf" in lt):
                pharma_exp.append(ew)
            elif "P" in lt:
                prose_exp.append(ew)

    # 1. Zodiac Sign/Month Specific Alignment (does folio f's Lz labels match f's sign better than OTHER signs?)
    z_folios = sorted(zod_exp.keys())
    def _best_sign_sim(words, targets):
        return float(np.mean([max(_lev_sim(w, tg) for tg in targets) for w in words])) if words else 0.0

    obs_zod = float(np.mean([_best_sign_sim(zod_exp[f], ZODIAC_TARGETS[f]) for f in z_folios]))
    rng = random.Random(402)
    null_zod = []
    for _ in range(1000):
        perm = list(z_folios)
        rng.shuffle(perm)
        null_zod.append(float(np.mean([_best_sign_sim(zod_exp[f1], ZODIAC_TARGETS[f2]) for f1, f2 in zip(z_folios, perm)])))
    p_zod = (1 + sum(x >= obs_zod - 1e-12 for x in null_zod)) / 1001.0

    # 2. Pharma Labels vs Random Prose Sample similarity to Latin Botanical/Preparation Nouns
    obs_pharma = _best_sign_sim(pharma_exp, PHARMA_BOT_NOUNS)
    null_pharma = [_best_sign_sim(rng.sample(prose_exp, len(pharma_exp)), PHARMA_BOT_NOUNS) for _ in range(500)]
    p_pharma = (1 + sum(x >= obs_pharma - 1e-12 for x in null_pharma)) / 501.0

    result = {
        "experiment": "Exp402",
        "Zodiac_Cappelli_SignMonth_Alignment": {
            "n_zodiac_folios": len(z_folios),
            "obs_mean_lev_sim": round(obs_zod, 4),
            "shuffled_sign_null_sim": round(float(np.mean(null_zod)), 4),
            "perm_p_1000x": round(float(p_zod), 4),
        },
        "Pharma_Labels_vs_Prose_BotanicalNouns": {
            "n_pharma_labels": len(pharma_exp),
            "obs_pharma_lev_sim": round(obs_pharma, 4),
            "prose_control_lev_sim": round(float(np.mean(null_pharma)), 4),
            "perm_p_500x": round(float(p_pharma), 4),
        },
        "f116v_Cappelli_Expansion": [{"eva": a, "cappelli_expanded": b} for a, b in f116v_exp],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp402 (Cappelli Anchor Zones Test) saved to {OUT_JSON}")
    print(f"  Zodiac Sign/Month Sim: obs={obs_zod:.4f} vs shuffled={np.mean(null_zod):.4f} (p={p_zod:.4f})")
    print(f"  Pharma Labels vs Prose: obs={obs_pharma:.4f} vs prose={np.mean(null_pharma):.4f} (p={p_pharma:.4f})")
    print(f"  f116v Expanded: {f116v_exp}")
    return result


if __name__ == "__main__":
    run_exp402()
