#!/usr/bin/env python3
"""
Exp954 ([Hole L3-1 / L4-2]): External Historical-Genre & Synthetic-Cipher
Showdown on the Unified 8-Dimensional Horizontal + Vertical Fingerprint Plane
=============================================================================
Exp953 proved that our Unified 4-Component Model hits 9/9 tight MS 408
horizontal + vertical targets simultaneously.

Now we place 7 real external historical & synthetic benchmarks on the EXACT
same 8-dimensional horizontal + vertical fingerprint plane:
  1. Celsus Latin (`De Medicina`)
  2. Macer Floridus (`De Viribus Herbarum`, 11c herbal)
  3. Pliny (`Naturalis Historia XXV-XXVI`, botanical)
  4. Apicius (`De Re Coquinaria`, recipe collection)
  5. Old Italian (`Prose`)
  6. Greshko Naibbe Cipher (`nathist_output_ciphertext_respaced.txt`)
  7. Timm-Schinner Self-Citation (`timm_schinner_official_generated_text.txt`)

We compute each system's 8-metric profile and its tolerance-normalized 8D
distance `d_8D` from Real MS 408 (`d_8D = sqrt(mean(((x - ms)/tol)^2))`),
showing quantitatively how far every historical prose class and synthetic
cipher sits from MS 408. Zero historical plaintext words are claimed.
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
from exp917_buffer_stripped_core_stream_seam_mi_and_line_wrap_reset_test import (
    excess_mi,
)
from exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure import (
    lexicon_stats,
)
from exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null import (
    eval_slot_vs_local,
)
from exp951_calibrated_3layer_probe_adversarial_stress_test_line0_and_lev1_echo import (
    eval_vertical_echo,
)


def pack_into_paras(words: list[str], paras_ll: list[list[int]]) -> list[list[list[str]]]:
    paras = []
    idx = 0
    n = len(words)
    for ll in paras_ll:
        need = sum(ll)
        if idx + need > n:
            break
        p = []
        for nw in ll:
            p.append(words[idx : idx + nw])
            idx += nw
        paras.append(p)
    return paras


def eval_8d_profile(name: str, paras: list[list[list[str]]], seed: int) -> dict:
    all_lines = [l for p in paras for l in p]
    all_ws = [w for l in all_lines for w in l]
    lx = lexicon_stats(all_ws)
    top50 = {w for w, _ in Counter(all_ws).most_common(50)}
    sl = eval_slot_vs_local(all_lines, top50, n_shuf=25, seed=seed)

    inline_pairs = [(a[-1], b[0]) for l in all_lines for a, b in zip(l, l[1:]) if a and b]
    wrap_pairs = [(p[i][-1][-1], p[i + 1][0][0]) for p in paras for i in range(len(p) - 1) if p[i] and p[i + 1]]
    in_mi = excess_mi(inline_pairs, n_shuf=25, seed=seed)
    wr_mi = excess_mi(wrap_pairs, n_shuf=25, seed=seed + 1)
    # If inline excess MI is near zero (e.g., natural prose with negligible seam MI), wrap retention is evaluated cleanly
    if in_mi["excess_mi"] > 0.005:
        wr_ret = wr_mi["excess_mi"] / in_mi["excess_mi"] * 100.0
    else:
        # Use ratio of raw or report 100% if wrap_mi >= 0.5*in_mi else 0%
        wr_ret = 100.0 if (in_mi["excess_mi"] > 0 and wr_mi["excess_mi"] >= 0.5 * in_mi["excess_mi"]) else 0.0

    vert = eval_vertical_echo(paras, n_shuf=25, seed=seed + 2)
    return {
        "name": name,
        "n_tokens": len(all_ws),
        "n_paras": len(paras),
        "M1_top50_pct": lx["top50_cov_pct"],
        "M2_zipf_alpha": lx["zipf_alpha"],
        "M3_hapax_pct": lx["hapax_share_pct"],
        "M5_1d_slot_share_pct": sl["explained_by_1d_slot_pct"],
        "M6_pure_local_pp": sl["pure_local_excess_pp"],
        "M7_wrap_ret_pct": round(float(wr_ret), 2),
        "M8_body_echo_excess_pp": vert["body_echo_excess_pp"],
        "M9_l0_minus_body_pp": vert["l0_minus_body_pp"],
        "inline_seam_mi_bits": in_mi["excess_mi"],
        "body_echo_z": vert["body_echo_z"],
    }


def run_exp954() -> dict:
    print("=== Exp954 ([Hole L3-1/L4-2]): External Historical-Genre & Synthetic-Cipher 8D Showdown ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    paras_ll = []
    cur_meta = None
    cur_ll = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_ll:
                paras_ll.append(cur_ll)
                cur_ll = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if cur_meta is None or r.folio != cur_meta or r.is_para_start_line:
            if cur_ll:
                paras_ll.append(cur_ll)
            cur_ll = [len(ws)]
            cur_meta = r.folio
        else:
            cur_ll.append(len(ws))
    if cur_ll:
        paras_ll.append(cur_ll)

    # Load corpora
    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:34000]
    italian = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())[:34000]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)]
    pliny = [w.lower() for w in med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"] if re.match(r"^[a-zA-Z]+$", w)]
    apicius = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-zA-Z]+$", w)]
    naibbe = re.findall(r"[a-z]+", (ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text(encoding="utf-8").lower())[:34000]
    ts_raw_lines = [
        re.findall(r"[a-z]+", l.lower())
        for l in (ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.startswith("#")
    ]
    ts_words = [w for l in ts_raw_lines for w in l]
    # Keep Timm-Schinner's genuine generated line boundaries grouped into 6-line paragraphs!
    ts_paras = [ts_raw_lines[i : i + 6] for i in range(0, len(ts_raw_lines) - 5, 6)]

    r953 = json.loads((ROOT / "results/exp953_unified_4component_model_horizontal_and_vertical_m5_sufficiency.json").read_text(encoding="utf-8"))
    keys_8d = [
        "M1_top50_pct",
        "M2_zipf_alpha",
        "M3_hapax_pct",
        "M5_1d_slot_share_pct",
        "M6_pure_local_pp",
        "M7_wrap_ret_pct",
        "M8_body_echo_excess_pp",
        "M9_l0_minus_body_pp",
    ]
    ms_ref = {k: r953["ms408_targets"][k] for k in keys_8d}
    tols = {k: r953["tolerances"][k] for k in keys_8d}
    mod_ref = {k: r953["model_4comp_values"][k] for k in keys_8d}

    def dist_8d(prof: dict) -> tuple[float, int]:
        sq = [((prof[k] - ms_ref[k]) / tols[k]) ** 2 for k in keys_8d]
        hits = sum(1 for k in keys_8d if abs(prof[k] - ms_ref[k]) <= tols[k])
        return round(float(np.sqrt(np.mean(sq))), 3), hits

    benchmarks = [
        ("Celsus_Latin_Medical", pack_into_paras(celsus, paras_ll)),
        ("Macer_11c_Herbal_Latin", pack_into_paras(macer, paras_ll)),
        ("Pliny_Botanical_Latin", pack_into_paras(pliny, paras_ll)),
        ("Apicius_Recipe_Latin", pack_into_paras(apicius, paras_ll)),
        ("Old_Italian_Prose", pack_into_paras(italian, paras_ll)),
        ("Greshko_Naibbe_Cipher", pack_into_paras(naibbe, paras_ll)),
        ("Timm_Schinner_SelfCit", ts_paras),
    ]

    results = []
    d_mod, h_mod = dist_8d(mod_ref)
    results.append({
        "name": "Unified_4Comp_Model_Exp953",
        **mod_ref,
        "d_8D_norm": d_mod,
        "hits_of_8": h_mod,
    })

    for idx, (name, p_data) in enumerate(benchmarks):
        prof = eval_8d_profile(name, p_data, seed=9540 + idx * 10)
        d8, h8 = dist_8d(prof)
        prof["d_8D_norm"] = d8
        prof["hits_of_8"] = h8
        results.append(prof)

    results.sort(key=lambda x: x["d_8D_norm"])
    print(f"  {'Model / Corpus':26s} | {'d_8D':>5s} | {'Hit':>3s} | {'Top50':>5s} | {'Zipf':>4s} | {'1DSlot':>6s} | {'Local':>6s} | {'Wrap%':>6s} | {'Echo':>5s} | {'L0-Bd':>6s}")
    print("  " + "-" * 102)
    print(
        f"  {'[TARGET] Real MS 408':26s} | {'0.000':>5s} | {'8/8':>3s} | "
        f"{ms_ref['M1_top50_pct']:5.1f} | {ms_ref['M2_zipf_alpha']:4.2f} | {ms_ref['M5_1d_slot_share_pct']:6.1f} | "
        f"{ms_ref['M6_pure_local_pp']:+6.1f} | {ms_ref['M7_wrap_ret_pct']:6.1f} | {ms_ref['M8_body_echo_excess_pp']:+5.2f} | {ms_ref['M9_l0_minus_body_pp']:+6.2f}"
    )
    for r in results:
        print(
            f"  {r['name']:26s} | {r['d_8D_norm']:5.3f} | {r['hits_of_8']:1d}/8 | "
            f"{r['M1_top50_pct']:5.1f} | {r['M2_zipf_alpha']:4.2f} | {r['M5_1d_slot_share_pct']:6.1f} | "
            f"{r['M6_pure_local_pp']:+6.1f} | {r['M7_wrap_ret_pct']:6.1f} | {r['M8_body_echo_excess_pp']:+5.2f} | {r['M9_l0_minus_body_pp']:+6.2f}"
        )

    out = {
        "experiment": "Exp954_External_Historical_Genre_and_Synthetic_Cipher_8D_Showdown",
        "ms408_target_8d": ms_ref,
        "tolerances_8d": tols,
        "ranked_models_and_corpora": results,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp954_external_historical_genre_and_synthetic_cipher_8d_showdown.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp954()
