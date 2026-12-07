#!/usr/bin/env python3
"""
Exp808 (Core Bet — Track A + Track B): Medieval 4x13=52 Calendar Audit of f57v
& Operational Word-Generation Showdown of a 108-Entry Morpheme-Slot 3-Ring Volvelle
===================================================================================
Exp805 cleanly FALSIFIED MS 408's literal f57v 4-ring wheel as a direct
character-concatenation word generator (WordCov NULL vs freq-matched wheel;
BigramCov z=-12.12 WORSE than random!).

This raises the decisive Track A + Track B Core Bet:
  - Part A (Track A — Medieval Calendrical Structure of f57v):
    Audit f57v's exact 4-ring numerical architecture (R1=54, R2=52=4x13,
    R3=30, R4=33): inside R2's 4 quadrants of 13 slots, WHICH exact slots
    (1..13) are invariant across all 4 quadrants vs which slot varies by
    quadrant? Compare to 15th-century 4-season x 13-week (52-week) / 30-day
    computus & almanac volvelles.
  - Part B (Track B — Operational Morpheme-Slot 3-Ring Volvelle vs Null Wheels):
    If a 15th-century scribe operates a 1-sheet 108-entry MORPHEME-SLOT
    3-ring volvelle (Ring 1 = 18 Prefixes, Ring 2 = 72 Peeled Stems,
    Ring 3 = 18 Suffixes; learned strictly on ODD folios and evaluated
    ZERO-LEAKAGE on BLIND EVEN folios!), does it beat matched-size
    frequency-weighted null wheels on BOTH WordCov AND BigramCov across
    Zodiac @Lz, Stars @Ls, and Prose_All?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

PREFIXES = ("qo", "ch", "sh", "ok", "ot", "ol", "or", "al", "ar", "da", "o", "d", "s", "y", "k", "t", "p", "f")
SUFFIXES = ("edy", "eedy", "ey", "aiin", "ain", "iin", "in", "ol", "or", "al", "ar", "dy", "hy", "ky", "ly", "ry", "am", "om", "m", "y")


def split_morphemes(w: str) -> tuple[str, str, str]:
    pre = ""
    rem = w
    for p in PREFIXES:
        if rem.startswith(p) and len(rem) > len(p):
            pre = p
            rem = rem[len(p):]
            break
    suf = ""
    for s in SUFFIXES:
        if rem.endswith(s) and len(rem) > len(s):
            suf = s
            rem = rem[:-len(s)]
            break
    return pre, rem, suf


def run_exp808() -> dict:
    print("=== Exp808 (Core Bet — Track A + Track B): f57v 4x13 Calendar Audit & 108-Entry Morpheme-Slot Volvelle ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # --- PART A: Exact 4x13 Quadrant Anatomy of f57v ---
    f57v_rings = {}
    odd_prose, even_prose = [], []
    zod_lz, stars_ls = [], []
    folio_order = []
    seen_f = set()

    for r in lines:
        if not r.tokens:
            continue
        if r.folio not in seen_f:
            seen_f.add(r.folio)
            folio_order.append(r.folio)
        if r.folio == "f57v" and r.locus_type in ("@Cc", "+Cc"):
            f57v_rings[int(r.line_id)] = [t.word for t in r.tokens]
        elif r.locus_type.endswith("Lz"):
            zod_lz.extend(t.word for t in r.tokens)
        elif r.locus_type.endswith("Ls"):
            stars_ls.extend(t.word for t in r.tokens)

    odd_folios = {f for i, f in enumerate(folio_order) if i % 2 == 0}
    for r in lines:
        if not r.tokens or r.locus_class != "P":
            continue
        if r.folio in odd_folios:
            odd_prose.extend(t.word for t in r.tokens)
        else:
            even_prose.extend(t.word for t in r.tokens)

    R1, R2, R3, R4 = f57v_rings[2], f57v_rings[3], f57v_rings[4], f57v_rings[5]
    quads = [R2[i * 13:(i + 1) * 13] for i in range(4)]
    slot_audit = []
    n_perfect_4of4 = 0
    for pos in range(13):
        vals = [q[pos] for q in quads]
        n_uniq = len(set(vals))
        if n_uniq == 1:
            n_perfect_4of4 += 1
        slot_audit.append({"slot_1to13": pos + 1, "quad_values": vals, "n_unique": n_uniq})

    # Also check R3 (30 tokens = 1 zodiac sign / synodic month) for periodicity (lag 3, 5, 6, 10, 15)
    r3_lags = {}
    for lag in (3, 5, 6, 10, 15):
        m = sum(1 for i in range(len(R3)) if R3[i] == R3[(i + lag) % len(R3)])
        r3_lags[f"lag_{lag}"] = round(100.0 * m / len(R3), 1)

    print(f"  Part A (f57v Calendar Audit): R1={len(R1)}, R2={len(R2)} (4x13), R3={len(R3)} (30d/deg), R4={len(R4)}")
    print(f"    R2 4x13 Slots: {n_perfect_4of4}/13 PERFECT 4/4 invariant across all 4 quadrants!")
    for s in slot_audit:
        if s["n_unique"] > 1:
            print(f"    Variable Slot #{s['slot_1to13']:2d}: {s['quad_values']}")

    # --- PART B: Zero-Leakage 108-Entry Morpheme-Slot 3-Ring Volvelle (Trained on ODD, Tested on BLIND EVEN) ---
    pre_c, stem_c, suf_c = Counter(), Counter(), Counter()
    odd_chars = Counter()
    for w in odd_prose:
        p, st, sf = split_morphemes(w)
        pre_c[p] += 1
        stem_c[st] += 1
        suf_c[sf] += 1
        for ch in w:
            odd_chars[ch] += 1

    ring_pre = [k for k, _ in pre_c.most_common(18)]
    ring_stem = [k for k, _ in stem_c.most_common(72)]
    ring_suf = [k for k, _ in suf_c.most_common(18)]

    def gen_morpheme_wheel(r_p: list[str], r_st: list[str], r_sf: list[str]) -> tuple[set[str], set[str]]:
        words = set()
        bis = set()
        for p in r_p:
            for st in r_st:
                for sf in r_sf:
                    w = p + st + sf
                    if w:
                        words.add(w)
        for w in words:
            for a, b in zip(w, w[1:]):
                bis.add(a + b)
        return words, bis

    volv_words, volv_bis = gen_morpheme_wheel(ring_pre, ring_stem, ring_suf)

    def eval_cov(gen_w: set[str], gen_b: set[str], target_ws: list[str]) -> tuple[float, float]:
        wc = 100.0 * sum(1 for w in target_ws if w in gen_w) / max(len(target_ws), 1)
        bt = bh = 0
        for w in target_ws:
            for a, b in zip(w, w[1:]):
                bt += 1
                if (a + b) in gen_b:
                    bh += 1
        bc = 100.0 * bh / max(bt, 1)
        return wc, bc

    targets = {"BlindEven_Prose": even_prose, "Zodiac_Lz": zod_lz, "Stars_Ls": stars_ls}
    obs_cov = {k: eval_cov(volv_words, volv_bis, ws) for k, ws in targets.items()}

    # Matched-size 108-entry Frequency-Weighted Char-Slot Null Wheel (100x Monte Carlo)
    # Same exact entry lengths as ring_pre (18), ring_stem (72), ring_suf (18), sampled from ODD char frequencies!
    rng = np.random.default_rng(808)
    alpha_k = sorted(odd_chars.keys())
    alpha_p = np.array([odd_chars[k] for k in alpha_k], dtype=float)
    alpha_p /= alpha_p.sum()

    len_pre = [len(x) for x in ring_pre]
    len_stem = [len(x) for x in ring_stem]
    len_suf = [len(x) for x in ring_suf]

    n_mc = 100
    null_res = {k: {"w": [], "b": []} for k in targets}
    for _ in range(n_mc):
        np_r = ["".join(rng.choice(alpha_k, size=L, p=alpha_p)) if L > 0 else "" for L in len_pre]
        ns_r = ["".join(rng.choice(alpha_k, size=L, p=alpha_p)) if L > 0 else "" for L in len_stem]
        nf_r = ["".join(rng.choice(alpha_k, size=L, p=alpha_p)) if L > 0 else "" for L in len_suf]
        nw, nb = gen_morpheme_wheel(np_r, ns_r, nf_r)
        for k, ws in targets.items():
            wc, bc = eval_cov(nw, nb, ws)
            null_res[k]["w"].append(wc); null_res[k]["b"].append(bc)

    part_b = {}
    print(f"  Part B (108-Entry Morpheme-Slot 3-Ring Volvelle, Vocab={len(volv_words):,d}, Bigrams={len(volv_bis)}):")
    for k in ("BlindEven_Prose", "Zodiac_Lz", "Stars_Ls"):
        ow, ob = obs_cov[k]
        nw_arr, nb_arr = np.array(null_res[k]["w"]), np.array(null_res[k]["b"])
        zw = float((ow - nw_arr.mean()) / max(nw_arr.std(ddof=1), 1e-9))
        zb = float((ob - nb_arr.mean()) / max(nb_arr.std(ddof=1), 1e-9))
        pw = float((np.sum(nw_arr >= ow) + 1) / (n_mc + 1))
        pb = float((np.sum(nb_arr >= ob) + 1) / (n_mc + 1))
        part_b[k] = {
            "volvelle_word_cov_pct": round(ow, 2),
            "freq_null_word_cov_pct": round(float(nw_arr.mean()), 2),
            "word_z": round(zw, 2),
            "word_p": round(pw, 4),
            "volvelle_bigram_cov_pct": round(ob, 2),
            "freq_null_bigram_cov_pct": round(float(nb_arr.mean()), 2),
            "bigram_z": round(zb, 2),
            "bigram_p": round(pb, 4),
        }
        print(
            f"    [{k:15s}] WordCov: Volv={ow:5.2f}% vs FreqNull={nw_arr.mean():5.2f}% (z={zw:+6.2f}, p={pw:.4f}) | "
            f"BigrCov: Volv={ob:5.2f}% vs FreqNull={nb_arr.mean():5.2f}% (z={zb:+6.2f}, p={pb:.4f})"
        )

    res = {
        "experiment": "Exp808_f57v_4x13_Calendar_Audit_and_Morpheme_Slot_Volvelle_WordGen",
        "part_a_f57v_calendar": {
            "ring_lengths": {"R1": len(R1), "R2": len(R2), "R3": len(R3), "R4": len(R4)},
            "r2_perfect_4of4_slots": n_perfect_4of4,
            "r2_variable_slots": [s for s in slot_audit if s["n_unique"] > 1],
            "r3_30tok_lag_matches_pct": r3_lags,
        },
        "part_b_morpheme_volvelle": {
            "n_entries_total": len(ring_pre) + len(ring_stem) + len(ring_suf),
            "ring_sizes": {"prefix": len(ring_pre), "stem": len(ring_stem), "suffix": len(ring_suf)},
            "generated_vocab_size": len(volv_words),
            "generated_bigrams": len(volv_bis),
            "results": part_b,
        },
    }
    out_p = ROOT / "results/exp808_f57v_4x13_calendar_audit_and_morpheme_slot_volvelle_wordgen.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp808()
