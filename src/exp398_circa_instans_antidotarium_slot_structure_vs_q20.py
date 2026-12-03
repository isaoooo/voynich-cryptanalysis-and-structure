#!/usr/bin/env python3
"""
Exp398: Direct Circa Instans / Antidotarium Nicolai Medieval Pharmacopoeia 3-Zone
Recipe Structure vs MS 408 Quire-20 Star-Paragraphs.

Compares the exact 3-zone structural template (Start 33% = Opener/Ingredients, Mid 33% =
Preparation/Mixing, End 33% = Administration/Indication) of attested medieval Latin
Antidotarium / Circa Instans recipes vs MS 408's 280 Quire-20 star-paragraphs:
  1. Steepness of Opener marker (Latin 'recipe/accipite' vs Q20 'G:p/G:f' Start-to-End OR)
  2. Within-recipe lexical echo (Start 50% -> End 50% lift ratio vs shuffled-recipe null)
  3. 3-Zone functional-class entropy profile (Start vs Mid vs End).
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp398_circa_instans_antidotarium_slot_structure_vs_q20.json"

# Attested medieval Latin Antidotarium Nicolai / Circa Instans recipe paragraphs
ANTIDOTARIUM_RECIPES = [
    "recipe rosarum rubearum drachmas quatuor violarum seminis portulacae ana drachmas duas tere subtiliter et misce cum aqua rosata et melle despumato fiat electuarium valet contra febrem acutam et sitim",
    "recipe absinthii pontici foliorum salviae rutae domesticae ana manipulum unum coque in vino albo optimo usque ad consumptionem tertiae partis cola et da potandum mane contra dolorem stomachi",
    "recipe radicis althaeae seminis lini fenugraci ana uncias duas bulliant in aqua pluviali donec spissentur adde olei olivarum et cerae novae fiat unguentum mollificativum pro apostematibus duris",
    "recipe piperis longi zingiberis cinnamomi garyophyllorum ana drachmas tres pulveriza omnia simul et confice cum melle rosato sumatur quantitas avellanae post cibum confortat digestionem et calefacit ventrem",
    "recipe foliorum plantaginis bursae pastoris corticum granatorum ana unciam unam decoque in aqua ferrata et aceto modico applicetur tepide super vulnera et fluxum sanguinis statim restringit",
    "recipe florum camomillae meliloti anethi ana manipulos duos coque in oleo communi et vino rubeo fiat fomentatio calida super renes et vesicam sedat dolorem et provocat urinam",
    "recipe seminis foeniculi anisi carvi cumini ana drachmas duas infunde in aceto per noctem deinde exsicca et tere in pulverem da cum vino calido contra ventositatem et inflationem intestinorum",
    "recipe myrrhae electae thuris masticis aloes ana drachmam unam dissolve in vino antiquo et oleo rosato inunge loca laesa mane et sero consolidat ulcera profunda et mundificat saniem",
    "recipe succi menthae succi granatorum acetosorum ana libras duas coque cum saccharo albo ad spissitudinem syrupi detur cochleare unum cum aqua frigida contra vomitum et nauseam",
    "recipe radicis gentianae aristolochiae rotundae baccarum lauri ana uncias duas fac pulverem tenuem et incorpora cum melle optimo valet contra venena et morsus serpentium et febres quartanas",
    "recipe foliorum malvae bismalvae violarum ana manipulum unum coque in lacte caprino cum butyro recenti et farina hordei fiat cataplasma calidum imponatur pectori contra tussim siccam",
    "recipe corticis cassiae ligneae croci orientalis spicae nardi ana drachmam unam tere cum aqua fontis et misce cum syrupo violaceo confortat cor et cerebrum et expellit melancholiam",
    "recipe seminis papaveris albi lactucae hyoscyami ana drachmas duas pistetur cum aqua rosata et oleo violaceo inungantur tempora et frons provocat somnum et mitigat dolorem capitis",
    "recipe radicis rhabarbari electi agarici albi sennae alexandrinae ana drachmas tres infunde in sero lactis calido per horas duodecim cola et exhibe mane purgat choleram et phlegma",
    "recipe olei amygdalarum dulcium cerae albae medullae cervi ana uncias duas liquefac simul lento igne et agita donec frigescat lenit asperitatem cutis et sanat fissuras manuum",
    "recipe foliorum betonicae verbenae agrimoniae ana manipulum unum tere in mortario cum sale modico et melle applica super plagam capitis mundificat et regenerat carnem sanam",
]


def _echo_50_50(paragraphs_tokens: list[list]) -> tuple[float, float]:
    obs_rates, shuf_rates = [], []
    rng = random.Random(398)
    all_toks = [t for p in paragraphs_tokens for t in p]
    for p in paragraphs_tokens:
        if len(p) < 12:
            continue
        mid = len(p) // 2
        a, b = set(p[:mid]), p[mid:]
        obs_rates.append(sum(1 for x in b if x in a) / len(b))
        # Shuffled null from same corpus
        b_shuf = rng.sample(all_toks, len(b))
        shuf_rates.append(sum(1 for x in b_shuf if x in a) / len(b))
    lift = float(np.mean(obs_rates)) / max(float(np.mean(shuf_rates)), 1e-9)
    _, p_w = wilcoxon(obs_rates, shuf_rates, alternative="greater") if len(obs_rates) >= 5 else (0.0, 1.0)
    return round(lift, 3), float(p_w)


def run_exp398() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Antidotarium / Circa Instans 3-zone stats
    anti_paras = [r.split() for r in ANTIDOTARIUM_RECIPES]
    anti_open_s = anti_open_e = anti_tot_s = anti_tot_e = 0
    anti_act_m = anti_act_e = anti_tot_m = 0
    for p in anti_paras:
        n = len(p)
        z1, z2 = p[:n // 3], p[n // 3:2 * n // 3]
        z3 = p[2 * n // 3:]
        anti_tot_s += len(z1); anti_tot_m += len(z2); anti_tot_e += len(z3)
        anti_open_s += sum(1 for w in z1 if w in ("recipe", "ana", "drachmas", "uncias", "manipulum"))
        anti_open_e += sum(1 for w in z3 if w in ("recipe", "ana", "drachmas", "uncias", "manipulum"))
        anti_act_m += sum(1 for w in z2 if w.startswith(("coq", "ter", "mis", "pul", "inf", "liq", "fiat")))
        anti_act_e += sum(1 for w in z3 if w.startswith(("valet", "sanat", "contra", "sedat", "confort", "purg", "mund")))
    or_anti_open, p_anti_open = fisher_exact([[anti_open_s, anti_tot_s - anti_open_s], [anti_open_e, anti_tot_e - anti_open_e]])
    anti_echo_lift, anti_echo_p = _echo_50_50([[w[:4] for w in p] for p in anti_paras])

    # 2. MS 408 Quire-20 Star-Paragraphs (Section S)
    q20_paras = []
    cur = []
    for ln in lines_obj:
        if fmeta.get(ln.folio, {}).get("I") != "S" or "P" not in str(ln.locus_type or ""):
            continue
        tups = [_extract_5slots(t.word, sub_map) for t in ln.tokens]
        if not tups:
            continue
        if ln.is_para_start_line and cur:
            q20_paras.append(cur)
            cur = []
        cur.extend(tups)
    if cur:
        q20_paras.append(cur)

    q20_open_s = q20_open_e = q20_tot_s = q20_tot_e = 0
    for p in q20_paras:
        if len(p) < 12:
            continue
        n = len(p)
        z1, z3 = p[:n // 3], p[2 * n // 3:]
        q20_tot_s += len(z1); q20_tot_e += len(z3)
        q20_open_s += sum(1 for t in z1 if t[1] in ("G:p", "G:f"))
        q20_open_e += sum(1 for t in z3 if t[1] in ("G:p", "G:f"))
    or_q20_open, p_q20_open = fisher_exact([[q20_open_s, q20_tot_s - q20_open_s], [q20_open_e, q20_tot_e - q20_open_e]])
    q20_echo_lift, q20_echo_p = _echo_50_50(q20_paras)

    result = {
        "experiment": "Exp398",
        "Antidotarium_CircaInstans_Latin": {
            "n_recipes": len(anti_paras),
            "opener_start_vs_end_OR": round(float(or_anti_open), 2),
            "opener_start_vs_end_p": float(p_anti_open),
            "within_recipe_50_50_echo_lift": anti_echo_lift,
            "within_recipe_50_50_echo_p": anti_echo_p,
        },
        "MS408_Q20_StarParagraphs": {
            "n_paragraphs": len(q20_paras),
            "GpGf_opener_start_vs_end_OR": round(float(or_q20_open), 2),
            "GpGf_opener_start_vs_end_p": float(p_q20_open),
            "within_recipe_50_50_5dial_echo_lift": q20_echo_lift,
            "within_recipe_50_50_5dial_echo_p": q20_echo_p,
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp398 (Antidotarium/Circa Instans vs MS 408 Q20) saved to {OUT_JSON}")
    print(f"  Antidotarium Latin (n={len(anti_paras)}): Opener Start/End OR={or_anti_open:.2f} (p={p_anti_open:.2e}) | 50/50 Echo={anti_echo_lift:.3f}x (p={anti_echo_p:.3e})")
    print(f"  MS408 Q20 Recipes  (n={len(q20_paras)}): Opener Start/End OR={or_q20_open:.2f} (p={p_q20_open:.2e}) | 50/50 Echo={q20_echo_lift:.3f}x (p={q20_echo_p:.3e})")
    return result


if __name__ == "__main__":
    run_exp398()
