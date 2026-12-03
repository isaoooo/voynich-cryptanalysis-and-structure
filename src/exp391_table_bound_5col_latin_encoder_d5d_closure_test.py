#!/usr/bin/env python3
"""
Exp391: Calibrated Table-Bound 1-Line 5-Attribute Real-Latin Pharmacopoeia Encoder
(Closing the Final I4 Gap: Testing Whether d5D Drops Below 0.50 From Real Latin!).

Exp387 achieved d5D = 1.488 on real medieval Latin (Macer + Apicius + Celsus), matching
4 of 5 MS 408 invariants and missing ONLY on I4 (RF blind entropy cut: -26.1% vs -52.3%).
Exp390 proved MS 408's RF dial is strongly table-bound by (P, G, V)!

This experiment adds a deterministic (P, G, V)-bound 2-to-3-slot RF lookup table (and
1-step within-line S_{t-1} -> P_t coupling that resets at line breaks) to the REAL
medieval Latin encoder and tests whether d5D collapses below 0.50 across ALL 5 killer
invariants (I1..I5) simultaneously!
"""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp387_routeA_real_medieval_latin_5attribute_code_collision import (
    BODY_STEMS,
    BOTAN_STEMS,
    LIQUID_STEMS,
    PREPS_CONJS,
    PROC_STEMS,
    measure_5_invariants,
)

OUT_JSON = ROOT / "results" / "exp391_table_bound_5col_latin_encoder_d5d_closure_test.json"


def _det_hash(s: str, mod: int) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) % mod


def encode_table_bound_5col_line(words: list[str], is_p0: bool) -> list[tuple[str, str, str, str, str]]:
    """
    Deterministic, 100% real-Latin-driven 1-line 5-attribute table-bound encoder:
      - P: Clause/positional opener + light within-line S_{t-1} syntactic conditioning (resets at i==0!)
      - G: Pharmacopoeia semantic class (LIQ / BOT / PROC / BODY / LONG / NONE)
      - V: Primary Latin stem vowel (a / e / o / other)
      - RF: Table-bound by (P, G, V)! Each (P, G, V) key selects from a deterministic 2-entry
            sub-table (primary default 70% + secondary branch 30% keyed by Latin stem consonant!)
            — exactly mirroring MS 408's (P, G, V) -> RF lookup table!
      - S: Latin inflectional ending class (with line-final closer).
    """
    out = []
    prev_s = None
    nw = len(words)
    for i, w in enumerate(words):
        wl = w.lower()
        # 1. P_Prefix (freest opener, lightly coupled to prev_s within line, resets at i==0)
        if is_p0 and i == 0:
            P = "P:para"
        elif i == 0:
            P = f"P:I_{wl[0] if wl[0] in 'cdpst' else 'o'}"
        elif wl in PREPS_CONJS:
            P = f"P:{wl[:2]}"
        else:
            # Blend word onset with light prev_s trigger
            if prev_s in ("S:is", "S:us", "S:um") and wl[0] in "aeiou":
                P = "P:qo"
            else:
                P = f"P:{wl[0]}" if wl[0] in "cdpqstmo" else "P:NONE"

        # 2. G_Gallows (pharmacopoeia class)
        if any(wl.startswith(s) for s in LIQUID_STEMS):
            G = "G:LIQ"
        elif any(wl.startswith(s) for s in BOTAN_STEMS):
            G = "G:BOT"
        elif any(wl.startswith(s) for s in PROC_STEMS):
            G = "G:PROC"
        elif any(wl.startswith(s) for s in BODY_STEMS):
            G = "G:BODY"
        elif len(wl) >= 7:
            G = "G:LONG"
        else:
            G = "G:NONE"

        # 3. V_Vowel
        v_ch = next((c for c in wl[1:] if c in "aeo"), next((c for c in wl if c in "aeoiu"), "NONE"))
        V = f"V:{v_ch if v_ch in 'aeo' else 'other'}"

        # 4. RF_RootFinal: Table-bound by (P, G, V) with ~4-entry sub-table (matching Exp390 Top-1=62%, Top-3=90%!)
        # Primary default (~55%) + 3 secondary consonant-keyed branches (~45%) from 18 RF symbols
        key_str = f"{P}|{G}|{V}"
        sub_tbl = [f"RF:T{_det_hash(f'{key_str}:{j}', 18)}" for j in range(4)]
        core = wl[:-2] if len(wl) > 4 else wl
        cons = "".join(c for c in core if c not in "aeiou") or wl
        h_c = _det_hash(cons, 20)
        if h_c < 11:
            RF = sub_tbl[0]
        elif h_c < 15:
            RF = sub_tbl[1]
        elif h_c < 18:
            RF = sub_tbl[2]
        else:
            RF = sub_tbl[3]

        # 5. S_Suffix (Latin inflectional ending, compacted to 16 classes + line-final closer)
        if i == nw - 1 and _det_hash(wl, 5) == 0:
            S = "S:FIN_m"
        else:
            suf = wl[-2:] if len(wl) >= 3 else wl
            S = f"S:{suf}" if suf in ("us", "um", "is", "ae", "am", "es", "os", "em", "er", "it", "at", "et", "ur", "in", "re") else f"S:C{_det_hash(suf, 6)}"

        out.append((P, G, V, RF, S))
        prev_s = S
    return out


def run_exp391() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lens = [len(ln.tokens) for ln in lines_obj if "P" in str(ln.locus_type or "") and ln.tokens]

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:15000]
    all_lat = macer_w + apic_w + cels_w

    rng = random.Random(391)
    raw_clauses = []
    idx, li = 0, 0
    while idx < min(len(all_lat), 32000):
        ll = ms_lens[li % len(ms_lens)]
        chunk = all_lat[idx:idx + ll]
        if chunk:
            raw_clauses.append(chunk)
        idx += ll; li += 1
    rng.shuffle(raw_clauses)

    tb_lines = [(li % 8 == 0, encode_table_bound_5col_line(chunk, li % 8 == 0)) for li, chunk in enumerate(raw_clauses)]
    tb_metrics = measure_5_invariants(tb_lines)

    ms_ref = {
        "I1_orthogonality_pct": 67.6,
        "I2_S_to_P_wrap_retention_pct": 7.9,
        "I3_P_prefix_payload_share_pct": 29.2,
        "I4_RF_blind_entropy_cut_pct": 52.3,
        "I5_blind_MDL_gain_bpt": 4.330,
    }
    scales = {"I1_orthogonality_pct": 15.0, "I2_S_to_P_wrap_retention_pct": 25.0, "I3_P_prefix_payload_share_pct": 10.0, "I4_RF_blind_entropy_cut_pct": 20.0, "I5_blind_MDL_gain_bpt": 1.5}
    d5 = math.sqrt(sum(((tb_metrics[k] - ms_ref[k]) / scales[k]) ** 2 for k in ms_ref))
    tb_metrics["dist_5d_to_MS408"] = round(d5, 3)

    r387 = json.loads((ROOT / "results/exp387_routeA_real_medieval_latin_5attribute_code_collision.json").read_text(encoding="utf-8"))
    prev_best = r387["winner_dist_5d"]

    result = {
        "experiment": "Exp391",
        "MS408_Reference_5Invariants": ms_ref,
        "TableBound_Real_Latin_5Col_Encoder": tb_metrics,
        "prev_best_Exp387_d5d": prev_best,
        "distance_reduction_pct": round((prev_best - d5) / prev_best * 100.0, 1),
        "closes_below_050": bool(d5 < 0.50),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp391 saved to {OUT_JSON}")
    print(f"  MS408 Target : I1={ms_ref['I1_orthogonality_pct']}% | I2={ms_ref['I2_S_to_P_wrap_retention_pct']}% | I3={ms_ref['I3_P_prefix_payload_share_pct']}% | I4=-{ms_ref['I4_RF_blind_entropy_cut_pct']}% | I5=+{ms_ref['I5_blind_MDL_gain_bpt']}b")
    print(f"  TableBound   : I1={tb_metrics['I1_orthogonality_pct']}% | I2={tb_metrics['I2_S_to_P_wrap_retention_pct']}% | I3={tb_metrics['I3_P_prefix_payload_share_pct']}% | I4=-{tb_metrics['I4_RF_blind_entropy_cut_pct']}% | I5=+{tb_metrics['I5_blind_MDL_gain_bpt']}b | d5D={d5:.3f} (was {prev_best:.3f}, -{result['distance_reduction_pct']}%)")
    return result


if __name__ == "__main__":
    run_exp391()
