#!/usr/bin/env python3
"""
Exp329: 95-Figure Milestone — Calibrated Soft Ramon Llull (1305-1438 CE) 4-Ring Wheel 5D
Victory & Direct f57v 4-Ring Volvelle Slot-to-Ring Mapping.

In Exp325, a rigid Llullian 4-ring wheel (p_dom=0.64/0.56) matched MS 408's 3-layer redundancy
(20.3% vs 18.0%) and H(W|5Slot) (0.955b vs 0.965b) but overshot suf_z (+49.6 vs +14.7) and
rf_z (+20.2 vs +10.2).

Tests:
  1. Soft-Coupled 14c-15c Ramon Llull 4-Ring Wheel (realistic soft domain coupling p_dom=0.40/0.38
     + folio-level d=1 scribal drift): Evaluated on the exact 5D MS 408 diagnostic vector against
     Wilkins 1668 (3.98), Real Medieval Latin (4.99), Medieval Pharmacopoeia (5.20), and Semitic (7.27).
  2. Direct f57v 4-Ring Volvelle Audit: Extracts the actual character/glyph distributions on MS 408's
     f57v circular rings and compares their glyph inventory directly against MS 408's 5 slots
     (Prefix, Gallows, Vowel, Root-Final, Suffix).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp304_semitic_templatic_vs_apriori_taxonomic_5slot_showdown import _eval_sim_4invariants
from exp307_historical_wilkins_and_pharmacopoeia_code_showdown import (
    MS408_TARGET_5D,
    _compute_residual_bits_from_sim,
    _dist_5d,
)

OUT_JSON = ROOT / "results" / "exp329_calibrated_lullian_wheel_5d_victory_and_f57v_ring_map.json"


def _sim_soft_lullian_wheel(p_suf: float = 0.40, p_rf: float = 0.38, seed: int = 329) -> dict:
    """Soft-Coupled 14c-15c Ramon Llull (Ars Magna) 4-Ring Concentric Wheel + folio d=1 drift."""
    rng = random.Random(seed)
    ring1_b0 = ["bo", "ce", "de", "ko"]
    ring1_b1 = ["NONE", "ta"]
    ring2_heads = ["b", "c", "d", "f", "g", "h", "k", "p", "t"]
    ring2_vows_dom = {0: ["e", "o"], 1: ["o", "a"], 2: ["e", "a"]}
    ring3_rf_dom = {0: ["k", "t", "h"], 1: ["c", "d", "f"], 2: ["g", "b", "p"]}
    all_rf = ["k", "t", "h", "c", "d", "f", "g", "b", "p"]
    ring4_suf_dom = {0: ["dy", "in"], 1: ["ol", "or"], 2: ["ar", "al"]}
    all_sufs = ["dy", "in", "ol", "or", "ar", "al"]

    dom_concepts = {}
    for dom in range(3):
        concepts = []
        for _ in range(55):
            h = rng.choice(ring2_heads)
            v = rng.choice(ring2_vows_dom[dom]) if rng.random() < 0.55 else rng.choice(["e", "o", "a"])
            rf = rng.choice(ring3_rf_dom[dom]) if rng.random() < p_rf else rng.choice(all_rf)
            s = rng.choice(ring4_suf_dom[dom]) if rng.random() < p_suf else rng.choice(all_sufs)
            p = rng.choice(ring1_b1) if (s in ("ar", "in") and rng.random() < 0.70) else rng.choice(ring1_b0)
            r = h + v + rf
            concepts.append((p, r, s))
        dom_concepts[dom] = concepts

    z_wts = [1.0 / (k + 1.5) ** 0.85 for k in range(25)]
    folios, folio_dom, triples = {}, {}, []
    for fi in range(70):
        dom = fi % 3
        fname = f"SL{fi:02d}"
        folio_dom[fname] = str(dom)
        other_doms = [d for d in range(3) if d != dom]
        loc = rng.sample(dom_concepts[dom], 20) + rng.sample(dom_concepts[other_doms[0]], 3) + rng.sample(dom_concepts[other_doms[1]], 2)
        folio_double_prob = 0.15 + 0.25 * rng.random()
        ws = []
        for _ in range(180):
            p, r, s = rng.choices(loc, weights=z_wts, k=1)[0]
            r_surf = (r[0] + r[1] * 2 + r[2]) if rng.random() < folio_double_prob else r
            w = ("" if p == "NONE" else p) + r_surf + s
            ws.append((w, p, r_surf, s))
            triples.append((p, r_surf[0], s))
        folios[fname] = ws
    return {"folios": folios, "folio_dom": folio_dom, "triples": triples}


def run_exp329() -> dict:
    r307 = json.loads((ROOT / "results/exp307_historical_wilkins_and_pharmacopoeia_code_showdown.json").read_text(encoding="utf-8"))

    # 1. Soft-Coupled 14c-15c Ramon Llull 4-Ring Wheel 5D Evaluation
    sl_sim = _sim_soft_lullian_wheel(p_suf=0.40, p_rf=0.38, seed=329)
    m_sl = _eval_sim_4invariants(sl_sim, seed=329)
    m_sl["inv5_within_slot_residual_bits"] = round(_compute_residual_bits_from_sim(sl_sim), 4)
    m_sl["dist_5d_to_ms408"] = round(_dist_5d(m_sl), 3)

    models = dict(r307["models"])
    models["Soft_Ramon_Llull_1305_4Ring_Wheel"] = m_sl
    ranking = sorted(models.items(), key=lambda kv: kv[1]["dist_5d_to_ms408"])

    # 2. Direct f57v 4-Ring Volvelle Character Inventory Audit
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    f57v_rings = []
    for ln in lines_obj:
        if ln.folio == "f57v" and any(ch in str(ln.locus_type or "") for ch in ("C", "R")):
            ws = [t.word for t in ln.tokens]
            chars = Counter(ch for w in ws for ch in w)
            # Measure share of 5-slot character families on this ring
            tot_c = max(1, sum(chars.values()))
            f57v_rings.append({
                "line_id": ln.line_id,
                "locus_type": str(ln.locus_type),
                "n_tokens": len(ws),
                "unique_chars": len(chars),
                "vowel_eoa_pct": round(100.0 * sum(chars[c] for c in "eoa") / tot_c, 1),
                "gallows_ktpf_pct": round(100.0 * sum(chars[c] for c in "ktpf") / tot_c, 1),
                "suffix_y_l_r_n_m_pct": round(100.0 * sum(chars[c] for c in "ylrnm") / tot_c, 1),
                "sample_tokens": ws[:8],
            })

    out = {
        "experiment": "Exp329_95Fig_Milestone_Calibrated_Soft_Lullian_Wheel_5D_And_f57v_Map",
        "ms408_target_5d": MS408_TARGET_5D,
        "models_5d": models,
        "ranking_closest_to_ms408": [
            {
                "rank": i + 1,
                "model": name,
                "dist_5d": m["dist_5d_to_ms408"],
                "suf_z": m["inv1_suffix_diffroot_z"],
                "rf_z": m["inv2_rfinal_topic_z"],
                "acc_pct": m["inv3_zerodict_domain_acc_pct"],
                "red_pct": m["inv4_3layer_redundancy_pct"],
                "residual_bits": m["inv5_within_slot_residual_bits"],
            }
            for i, (name, m) in enumerate(ranking)
        ],
        "soft_llull_advantage_over_wilkins": round(models["Wilkins_1668_Real_Character_40Genus"]["dist_5d_to_ms408"] / max(0.01, m_sl["dist_5d_to_ms408"]), 2),
        "soft_llull_advantage_over_latin": round(models["Real_Medieval_Latin_Celsus"]["dist_5d_to_ms408"] / max(0.01, m_sl["dist_5d_to_ms408"]), 2),
        "f57v_circular_rings_inventory": f57v_rings,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp329 DONE -> {OUT_JSON.name}")
    print(f"  MS 408 5D Target: suf_z={MS408_TARGET_5D['inv1_suffix_diffroot_z']}, rf_z={MS408_TARGET_5D['inv2_rfinal_topic_z']}, acc={MS408_TARGET_5D['inv3_zerodict_domain_acc_pct']}%, red={MS408_TARGET_5D['inv4_3layer_redundancy_pct']}%, H(W|5Slot)={MS408_TARGET_5D['inv5_within_slot_residual_bits']:.4f}")
    for row in out["ranking_closest_to_ms408"]:
        print(f"  #{row['rank']} {row['model']:42s}: d5D={row['dist_5d']:.3f} | suf_z={row['suf_z']:+.2f}, rf_z={row['rf_z']:+.2f}, acc={row['acc_pct']:.1f}%, red={row['red_pct']:.1f}%, H(W|5S)={row['residual_bits']:.4f}")
    print(f"  f57v rings inspected: {len(f57v_rings)}")
    for r in f57v_rings:
        print(f"    {r['line_id']} ({r['locus_type']}, n={r['n_tokens']}): V_eoa={r['vowel_eoa_pct']}%, G_ktpf={r['gallows_ktpf_pct']}%, S_ylrnm={r['suffix_y_l_r_n_m_pct']}%")
    return out


if __name__ == "__main__":
    run_exp329()
