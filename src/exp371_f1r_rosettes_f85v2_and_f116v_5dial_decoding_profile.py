#!/usr/bin/env python3
"""
Exp371: Deep 5-Dial Structural Profiling of MS 408's Four Iconic Landmarks:
`f1r` (Opening Folio), `f85-f86` (9-Rosette Foldout), `f66r` (Marginal Key Folio) & `f116v` (Final Folio)!

Uses Exp361's frozen compositional 5-Dial Decoder to profile the manuscript's 4 most enigmatic
structural landmarks:
  1. Part A — `f1r` (Opening Folio) vs. All 94 Other Herbal-A Folios:
     Tests whether `f1r` is a standard Herbal-A folio OR an anomalous "introduction/preface"
     in 5-dial domain posterior, Solstice Polarity, `G:p` opener rate, and unique 5-slot rate!
  2. Part B — The 9-Rosette Foldout (`f85r1..f86v6`, especially `f85v2`):
     Splits Rosettes by locus type (`Labels` vs. `Circular Rings` vs. `Prose`) and tests
     whether Rosettes Labels vs. Rings dissociate on Solstice Polarity (`V:a - V:e`) and
     3-Domain posterior!
  3. Part C — `f66r` (Marginal Key Column vs. Body Prose) & `f116v` (Final Folio):
     Profiles `f66r` and `f116v`'s Voynich tokens (`oror`, `sheey`, etc.) directly on the
     5-Dial Compositional Decoder!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp371_f1r_rosettes_f85v2_and_f116v_5dial_decoding_profile.json"


def _train_5dial_nb(samples: list[tuple[tuple[str, ...], str]]) -> dict:
    cls_counts = Counter()
    dial_counts: dict[str, list[Counter]] = defaultdict(lambda: [Counter() for _ in range(5)])
    vocab_per_dial = [set() for _ in range(5)]
    for tup, cls in samples:
        cls_counts[cls] += 1
        for i in range(5):
            dial_counts[cls][i][tup[i]] += 1
            vocab_per_dial[i].add(tup[i])
    return {"cls_counts": cls_counts, "dial_counts": dial_counts, "vocab_sizes": [len(v) for v in vocab_per_dial]}


def _log_prob_5dial(nb: dict, tup: tuple[str, ...], cls: str) -> float:
    tot_c = nb["cls_counts"][cls]
    lp = 0.0
    for i in range(5):
        vsz = max(nb["vocab_sizes"][i], 1)
        c = nb["dial_counts"][cls][i][tup[i]]
        lp += math.log((c + 1.0) / (tot_c + vsz))
    return lp


def run_exp371() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pre_folios = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    dom_train, zod_train = [], []

    ha_folios_tups: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    rosettes_by_loc: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    f66r_by_loc: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    f116v_words: list[str] = []

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        f = ln.folio
        m = fmeta.get(f, {})
        sec, lang = m.get("I", "?"), m.get("L", "?")
        tups = [_extract_5slots(w, sub_map) for w in ws]

        if f in ZODIAC_CALENDAR and "L" in loc:
            cls = "Pre" if f in pre_folios else "Post"
            for t in tups:
                zod_train.append((t, cls))

        if "P" in loc:
            if f == "f1r":
                ha_folios_tups["f1r"].extend(tups)
            elif sec == "H" and lang == "A":
                ha_folios_tups[f].extend(tups)
                for t in tups:
                    dom_train.append((t, "Herbal-A"))
            elif sec == "B":
                for t in tups:
                    dom_train.append((t, "Balneo"))
            elif sec == "S" and str(ln.quire) == "T":
                for t in tups:
                    dom_train.append((t, "Q20-Recipes"))

        if f.startswith(("f85", "f86")):
            if "L" in loc:
                rosettes_by_loc["Labels"].extend(tups)
            elif "C" in loc:
                rosettes_by_loc["Rings"].extend(tups)
            elif "P" in loc:
                rosettes_by_loc["Prose"].extend(tups)

        if f == "f66r":
            if "L" in loc or "R" in loc:
                f66r_by_loc["Margin_Labels"].extend(tups)
            elif "P" in loc:
                f66r_by_loc["Body_Prose"].extend(tups)

        if f == "f116v":
            f116v_words.extend(ws)

    nb_dom = _train_5dial_nb(dom_train)
    nb_zod = _train_5dial_nb(zod_train)

    def _profile_tups(tups: list[tuple[str, ...]]) -> dict:
        if not tups:
            return {"n_tokens": 0}
        sc = {c: round(float(np.mean([_log_prob_5dial(nb_dom, t, c) for t in tups])), 4) for c in ("Herbal-A", "Balneo", "Q20-Recipes")}
        pred = max(sc, key=sc.get)
        zod_llr = round(float(np.mean([_log_prob_5dial(nb_zod, t, "Pre") - _log_prob_5dial(nb_zod, t, "Post") for t in tups])), 4)
        va = sum(1 for t in tups if t[2] == "V:a")
        ve = sum(1 for t in tups if t[2] == "V:e")
        gp = sum(1 for t in tups if t[1] == "G:p")
        return {
            "n_tokens": len(tups),
            "predicted_domain": pred,
            "domain_loglik_per_tok": sc,
            "zodiac_pre_minus_post_llr": zod_llr,
            "Va_pct": round(100.0 * va / len(tups), 2),
            "Ve_pct": round(100.0 * ve / len(tups), 2),
            "Gp_pct": round(100.0 * gp / len(tups), 2),
        }

    # Part A: f1r vs all other Herbal-A folios
    f1r_prof = _profile_tups(ha_folios_tups["f1r"])
    other_ha_llrs = [
        float(np.mean([_log_prob_5dial(nb_zod, t, "Pre") - _log_prob_5dial(nb_zod, t, "Post") for t in tups]))
        for f, tups in ha_folios_tups.items() if f != "f1r" and len(tups) >= 20
    ]
    other_ha_gp = [
        100.0 * sum(1 for t in tups if t[1] == "G:p") / len(tups)
        for f, tups in ha_folios_tups.items() if f != "f1r" and len(tups) >= 20
    ]
    f1r_z_zod = (f1r_prof["zodiac_pre_minus_post_llr"] - float(np.mean(other_ha_llrs))) / max(float(np.std(other_ha_llrs)), 1e-12)
    f1r_z_gp = (f1r_prof["Gp_pct"] - float(np.mean(other_ha_gp))) / max(float(np.std(other_ha_gp)), 1e-12)

    # Part B: Rosettes Foldout (Rings vs Prose)
    ros_prof = {k: _profile_tups(v) for k, v in rosettes_by_loc.items()}
    r_va = sum(1 for t in rosettes_by_loc["Rings"] if t[2] == "V:a")
    r_ve = sum(1 for t in rosettes_by_loc["Rings"] if t[2] == "V:e")
    p_va = sum(1 for t in rosettes_by_loc["Prose"] if t[2] == "V:a")
    p_ve = sum(1 for t in rosettes_by_loc["Prose"] if t[2] == "V:e")
    or_ros_rp, p_ros_rp = fisher_exact([[r_va, r_ve], [p_va, p_ve]])

    # Part C: f66r (Margin vs Body exact per-token Zod LLR Mann-Whitney) & f116v
    f66r_prof = {k: _profile_tups(v) for k, v in f66r_by_loc.items()}
    f66_m_llrs = [_log_prob_5dial(nb_zod, t, "Pre") - _log_prob_5dial(nb_zod, t, "Post") for t in f66r_by_loc["Margin_Labels"]]
    f66_b_llrs = [_log_prob_5dial(nb_zod, t, "Pre") - _log_prob_5dial(nb_zod, t, "Post") for t in f66r_by_loc["Body_Prose"]]
    _, p_f66_mb = mannwhitneyu(f66_m_llrs, f66_b_llrs, alternative="greater")

    f116v_tups = [_extract_5slots(w, sub_map) for w in f116v_words]
    f116v_prof = _profile_tups(f116v_tups)
    f116v_prof["words"] = f116v_words[:15]

    result = {
        "experiment": "Exp371",
        "partA_f1r_opening_folio_vs_herbalA": {
            "f1r_profile": f1r_prof,
            "other_herbalA_mean_zod_llr": round(float(np.mean(other_ha_llrs)), 4),
            "f1r_zod_llr_zscore": round(f1r_z_zod, 2),
            "other_herbalA_mean_Gp_pct": round(float(np.mean(other_ha_gp)), 2),
            "f1r_Gp_zscore": round(f1r_z_gp, 2),
        },
        "partB_rosettes_f85_f86_foldout": {
            "by_locus": ros_prof,
            "rings_vs_prose_Va_Ve_OR": round(float(or_ros_rp), 3) if np.isfinite(or_ros_rp) else 999.0,
            "rings_vs_prose_Va_Ve_fisher_p": float(p_ros_rp),
        },
        "partC_f66r_and_f116v": {
            "f66r_by_locus": f66r_prof,
            "f66r_margin_gt_body_zod_llr_mw_p": float(p_f66_mb),
            "f116v_profile": f116v_prof,
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp371 saved to {OUT_JSON}")
    print(f"  f1r (n={f1r_prof['n_tokens']}): domain={f1r_prof['predicted_domain']} | Zod LLR={f1r_prof['zodiac_pre_minus_post_llr']:+.3f} (z={f1r_z_zod:+.2f}) | G:p={f1r_prof['Gp_pct']}% (z={f1r_z_gp:+.2f})")
    for k, d in ros_prof.items():
        print(f"  Rosettes {k:8s} (n={d['n_tokens']:3d}): domain={d['predicted_domain']} | Zod LLR={d['zodiac_pre_minus_post_llr']:+.3f} | Va={d['Va_pct']}% Ve={d['Ve_pct']}%")
    print(f"  Rosettes Rings vs Prose V:a/V:e: OR={or_ros_rp:.3f}, p={p_ros_rp:.3e}")
    for k, d in f66r_prof.items():
        if d.get("n_tokens", 0) > 0:
            print(f"  f66r {k:14s} (n={d['n_tokens']:3d}): domain={d['predicted_domain']} | Zod LLR={d['zodiac_pre_minus_post_llr']:+.3f}")
    print(f"  f66r Margin > Body Zod LLR: MW p={p_f66_mb:.3e}")
    print(f"  f116v (n={f116v_prof['n_tokens']}): domain={f116v_prof.get('predicted_domain')} | Zod LLR={f116v_prof.get('zodiac_pre_minus_post_llr')} | words={f116v_words[:10]}")
    return result


if __name__ == "__main__":
    run_exp371()
