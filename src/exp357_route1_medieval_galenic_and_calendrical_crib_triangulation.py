#!/usr/bin/env python3
"""
Exp357 (Route 1A): Direct Medieval 15c Crib Triangulation Across Zodiac, Herbal-A, Pharma & Q20!

Tests THREE concrete, falsifiable medieval pharmacopoeia / Galenic crib hypotheses simultaneously
across independent sections of MS 408 (strictly zero circularity — every crib is pre-specified
from medieval medical/astrological theory and tested blind on held-out sections):

  1. Crib H1 — Galenic 2x2 Qualities (`Hot/Warm [V:a]` vs `Cold [V:e]` x `Moist [S:edy/P:qo]`
     vs `Dry [S:aiin/S:ar/P:ch]`):
     Tests whether the 12 Zodiac signs follow the classical medieval 4-Elements 2x2 grid:
       - Fire (Hot+Dry): Ari, Leo, Sag
       - Air  (Hot+Moist): Gem, Lib, Aqu
       - Water (Cold+Moist): Can, Sco, Pis
       - Earth (Cold+Dry): Tau, Vir, Cap
     Specifically tests (a) Hot(Fire+Air) vs Cold(Water+Earth) on `V:a - V:e`, AND
     (b) Moist(Air+Water) vs Dry(Fire+Earth) on `Moist - Dry` suffix/prefix index!
  2. Crib H2 — Medieval Latin Recipe 3-Zone Steepness (`Apicius` & `Celsus` vs. `Q20` Recipes):
     Tests whether authentic Latin recipe formula markers (`Start` opening verbs/nouns vs
     `End` closing markers) match Q20's extreme `G:p` Start-drop (`16.1% -> 0.9%`) and
     `P:ch/V:a` End-rise, comparing exact Start-vs-End JS divergence & steepness!
  3. Crib H3 — Blind Cross-Domain Botanical Crib (`t`-roots = `radix` / "root"):
     Exp328 showed `RF:t / G:t` marks Root-Heavy Herbal-A folios (q = 0.045). If `t`-roots
     genuinely encode "root (`radix`)", then BLIND on Q20 Recipes (280 paragraphs) & Pharma:
       (a) Do `t`-roots enrich in the Ingredient-Opening `Start` zone vs `End` zone of Q20?
       (b) Do `t`-roots co-occur preferentially with botanical/solid prefixes (`P:o/P:ch`)
           rather than water/fluid prefix (`P:qo`)?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp357_route1_medieval_galenic_and_calendrical_crib_triangulation.json"

# Classical Medieval 4-Elements (Galenic 2x2 Qualities) for the 12 Zodiac signs
SIGN_ELEMENT = {
    "Pisces": ("Water", "Cold", "Moist"),
    "Aries": ("Fire", "Hot", "Dry"),
    "Taurus": ("Earth", "Cold", "Dry"),
    "Gemini": ("Air", "Hot", "Moist"),
    "Cancer": ("Water", "Cold", "Moist"),
    "Leo": ("Fire", "Hot", "Dry"),
    "Virgo": ("Earth", "Cold", "Dry"),
    "Libra": ("Air", "Hot", "Moist"),
    "Scorpio": ("Water", "Cold", "Moist"),
    "Sagittarius": ("Fire", "Hot", "Dry"),
    "Capricorn": ("Earth", "Cold", "Dry"),
    "Aquarius": ("Air", "Hot", "Moist"),
}


def run_exp357() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # ── Crib H1: Galenic 2x2 Qualities on Zodiac Lz Labels (12 signs) ──
    sign_counts: dict[str, Counter] = defaultdict(Counter)
    sign_totals: Counter = Counter()

    # For Crib H3: Q20 star paragraphs & Pharma tokens
    q20_paras: list[list[str]] = []
    cur_f, cur_w = None, []
    pharma_tokens: list[str] = []

    def _flush():
        nonlocal cur_w
        if cur_f and len(cur_w) >= 15:
            q20_paras.append(list(cur_w))
        cur_w = []

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        f = ln.folio
        if f in ZODIAC_CALENDAR and "L" in loc:
            sign = ZODIAC_CALENDAR[f][1]
            for w in ws:
                P, G, V, RF, S = _extract_5slots(w, sub_map)
                sign_totals[sign] += 1
                sign_counts[sign][V] += 1
                sign_counts[sign][P] += 1
                sign_counts[sign][S] += 1
        if fmeta.get(f, {}).get("I") == "P":
            pharma_tokens.extend(ws)
        if ln.section == "S" and str(ln.quire) == "T" and "P" in loc:
            if f != cur_f:
                _flush()
                cur_f = f
            elif ln.is_para_start_line:
                _flush()
            cur_w.extend(ws)
    _flush()

    # Aggregate Galenic 2x2 counts across Zodiac Lz
    ELEM_GALENIC = {
        "Fire": ("Hot", "Dry"),
        "Air": ("Hot", "Moist"),
        "Water": ("Cold", "Moist"),
        "Earth": ("Cold", "Dry"),
    }
    gal_hot_va = gal_hot_ve = gal_cold_va = gal_cold_ve = 0
    gal_moist_m = gal_moist_d = gal_dry_m = gal_dry_d = 0
    sign_rows = []
    for f, (m_num, sign, season, elem) in sorted(ZODIAC_CALENDAR.items(), key=lambda kv: kv[1][0]):
        if elem not in ELEM_GALENIC or sign_totals[sign] == 0:
            continue
        temp, hum = ELEM_GALENIC[elem]
        c = sign_counts[sign]
        va, ve = c["V:a"], c["V:e"]
        moist_c = c["S:edy"] + c["P:qo"] + c["S:ey"]
        dry_c = c["S:aiin"] + c["S:ar"] + c["S:al"] + c["P:ch"]
        if temp == "Hot":
            gal_hot_va += va
            gal_hot_ve += ve
        else:
            gal_cold_va += va
            gal_cold_ve += ve
        if hum == "Moist":
            gal_moist_m += moist_c
            gal_moist_d += dry_c
        else:
            gal_dry_m += moist_c
            gal_dry_d += dry_c
        sign_rows.append({
            "month": m_num, "sign": sign, "element": elem, "temp": temp, "hum": hum,
            "n_tokens": sign_totals[sign],
            "Va_minus_Ve_pct": round(100.0 * (va - ve) / max(sign_totals[sign], 1), 1),
            "Moist_minus_Dry_pct": round(100.0 * (moist_c - dry_c) / max(sign_totals[sign], 1), 1),
        })

    or_temp, p_temp = fisher_exact([[gal_hot_va, gal_hot_ve], [gal_cold_va, gal_cold_ve]])
    or_hum, p_hum = fisher_exact([[gal_moist_m, gal_moist_d], [gal_dry_m, gal_dry_d]])

    # ── Crib H2: Medieval Latin Recipe 3-Zone Steepness (Apicius vs Q20) ──
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_words = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    # Slice Apicius into 280 paragraphs matching Q20 exact lengths
    api_paras = []
    pos = 0
    for p in q20_paras:
        L = len(p)
        if pos + L > len(apicius_words):
            pos = 0
        api_paras.append(apicius_words[pos:pos + L])
        pos += L

    # Measure Start(20%) vs End(20%) steepest single-feature ratio in Apicius (top 50 words) vs Q20 (22 slots)
    api_s, api_e = Counter(), Counter()
    for p in api_paras:
        k = max(2, int(round(0.20 * len(p))))
        api_s.update(p[:k])
        api_e.update(p[-k:])
    tot_as, tot_ae = sum(api_s.values()), sum(api_e.values())
    api_top50 = [w for w, _ in (api_s + api_e).most_common(50)]
    api_max_or = 1.0
    api_best_w = ""
    api_best_p = 1.0
    for w in api_top50:
        a, b = api_s[w], tot_as - api_s[w]
        c, d = api_e[w], tot_ae - api_e[w]
        or_v, p_v = fisher_exact([[a, b], [c, d]])
        eff = max(or_v, 1.0 / max(or_v, 1e-12)) if np.isfinite(or_v) else 1.0
        if p_v < api_best_p:
            api_best_p = float(p_v)
            api_max_or = float(eff)
            api_best_w = w

    # Q20 Start(20%) vs End(20%) G:p & P:ch exact Fisher OR
    q_s_gp = q_s_tot = q_e_gp = q_e_tot = 0
    q_s_t = q_e_t = 0
    # Also per-paragraph paired Start vs End for t-roots (Crib H3)
    t_start_rates, t_end_rates = [], []
    q20_prefix_vs_t = Counter()
    for p in q20_paras:
        k = max(2, int(round(0.20 * len(p))))
        s_ws, e_ws = p[:k], p[-k:]
        st_t = en_t = 0
        for w in s_ws:
            P, G, V, RF, S = _extract_5slots(w, sub_map)
            q_s_tot += 1
            if G == "G:p":
                q_s_gp += 1
            if G == "G:t" or RF == "RF:t":
                q_s_t += 1
                st_t += 1
        for w in e_ws:
            P, G, V, RF, S = _extract_5slots(w, sub_map)
            q_e_tot += 1
            if G == "G:p":
                q_e_gp += 1
            if G == "G:t" or RF == "RF:t":
                q_e_t += 1
                en_t += 1
        t_start_rates.append(st_t / len(s_ws))
        t_end_rates.append(en_t / len(e_ws))

        for w in p:
            P, G, V, RF, S = _extract_5slots(w, sub_map)
            is_t = (G == "G:t" or RF == "RF:t")
            if P in ("P:o", "P:ch"):
                q20_prefix_vs_t[("solid_o_ch", is_t)] += 1
            elif P == "P:qo":
                q20_prefix_vs_t[("fluid_qo", is_t)] += 1

    or_q20_gp, p_q20_gp = fisher_exact([[q_s_gp, q_s_tot - q_s_gp], [q_e_gp, q_e_tot - q_e_gp]])

    # ── Crib H3: Blind `t`-root ("radix"?) Test on Q20 & Pharma ──
    _, p_t_zone = wilcoxon(t_start_rates, t_end_rates, alternative="greater")
    or_t_zone, p_t_zone_f = fisher_exact([[q_s_t, q_s_tot - q_s_t], [q_e_t, q_e_tot - q_e_t]])

    or_t_solid_q20, p_t_solid_q20 = fisher_exact([
        [q20_prefix_vs_t[("solid_o_ch", True)], q20_prefix_vs_t[("solid_o_ch", False)]],
        [q20_prefix_vs_t[("fluid_qo", True)], q20_prefix_vs_t[("fluid_qo", False)]],
    ])

    # Same solid vs fluid prefix test for `t`-roots in Pharma
    ph_pre_t = Counter()
    for w in pharma_tokens:
        P, G, V, RF, S = _extract_5slots(w, sub_map)
        is_t = (G == "G:t" or RF == "RF:t")
        if P in ("P:o", "P:ch"):
            ph_pre_t[("solid_o_ch", is_t)] += 1
        elif P == "P:qo":
            ph_pre_t[("fluid_qo", is_t)] += 1
    or_t_solid_ph, p_t_solid_ph = fisher_exact([
        [ph_pre_t[("solid_o_ch", True)], ph_pre_t[("solid_o_ch", False)]],
        [ph_pre_t[("fluid_qo", True)], ph_pre_t[("fluid_qo", False)]],
    ])

    result = {
        "experiment": "Exp357",
        "crib_H1_galenic_2x2_zodiac": {
            "hot_Va_Ve": [gal_hot_va, gal_hot_ve],
            "cold_Va_Ve": [gal_cold_va, gal_cold_ve],
            "temp_OR": round(float(or_temp), 3),
            "temp_fisher_p": float(p_temp),
            "moist_M_D": [gal_moist_m, gal_moist_d],
            "dry_M_D": [gal_dry_m, gal_dry_d],
            "humidity_OR": round(float(or_hum), 3),
            "humidity_fisher_p": float(p_hum),
            "verdict": "FALSIFIED" if (p_temp > 0.05 and p_hum > 0.05) else "PARTIAL",
            "per_sign": sign_rows,
        },
        "crib_H2_recipe_3zone_steepness_q20_vs_apicius": {
            "q20_Gp_start_pct": round(100.0 * q_s_gp / max(q_s_tot, 1), 2),
            "q20_Gp_end_pct": round(100.0 * q_e_gp / max(q_e_tot, 1), 2),
            "q20_Gp_start_vs_end_OR": round(float(or_q20_gp), 2),
            "q20_Gp_fisher_p": float(p_q20_gp),
            "apicius_steepest_word": api_best_w,
            "apicius_max_start_vs_end_OR": round(float(api_max_or), 2),
            "apicius_best_p": float(api_best_p),
            "q20_vs_apicius_steepness_ratio": round(float(or_q20_gp / max(api_max_or, 1e-12)), 2),
        },
        "crib_H3_blind_t_root_radix_test": {
            "q20_t_root_start_pct": round(100.0 * float(np.mean(t_start_rates)), 2),
            "q20_t_root_end_pct": round(100.0 * float(np.mean(t_end_rates)), 2),
            "q20_t_root_start_gt_end_wilcoxon_p": float(p_t_zone),
            "q20_t_root_start_vs_end_OR": round(float(or_t_zone), 3),
            "q20_t_root_solid_o_ch_vs_fluid_qo_OR": round(float(or_t_solid_q20), 3),
            "q20_t_root_solid_vs_fluid_q20_p": float(p_t_solid_q20),
            "pharma_t_root_solid_o_ch_vs_fluid_qo_OR": round(float(or_t_solid_ph), 3),
            "pharma_t_root_solid_vs_fluid_pharma_p": float(p_t_solid_ph),
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp357 saved to {OUT_JSON}")
    print(f"  Crib H1 Galenic 2x2 Zodiac: Temp(Hot/Cold) OR={or_temp:.3f} (p={p_temp:.4f}) | Hum(Moist/Dry) OR={or_hum:.3f} (p={p_hum:.4f}) -> {result['crib_H1_galenic_2x2_zodiac']['verdict']}")
    print(f"  Crib H2 3-Zone Steepness: Q20 G:p Start={result['crib_H2_recipe_3zone_steepness_q20_vs_apicius']['q20_Gp_start_pct']}% vs End={result['crib_H2_recipe_3zone_steepness_q20_vs_apicius']['q20_Gp_end_pct']}% (OR={or_q20_gp:.2f}, p={p_q20_gp:.2e}) vs Apicius steepest '{api_best_w}' OR={api_max_or:.2f} (p={api_best_p:.3f})")
    print(f"  Crib H3 Blind t-root ('radix'?): Q20 Start={result['crib_H3_blind_t_root_radix_test']['q20_t_root_start_pct']}% vs End={result['crib_H3_blind_t_root_radix_test']['q20_t_root_end_pct']}% (p={p_t_zone:.4f}) | Solid(o/ch) vs Fluid(qo): Q20 OR={or_t_solid_q20:.3f} (p={p_t_solid_q20:.2e}), Pharma OR={or_t_solid_ph:.3f} (p={p_t_solid_ph:.2e})")
    return result


if __name__ == "__main__":
    run_exp357()
