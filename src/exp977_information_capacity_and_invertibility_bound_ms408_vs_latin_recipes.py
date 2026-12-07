#!/usr/bin/env python3
"""
Exp977 ([Hole L4-1 / L4-2]): Information-Theoretic Capacity & Lossless
Invertibility Bound (MS 408 Raw & Peeled Cores vs Latin Medical/Recipe Corpora)
===============================================================================
Exp976 proved that folio-level QAP fails 0/4 across different Latin authors even
at k=10 true cribs. Here we test the complementary fundamental Layer-4 question:
  At strictly matched token length (N = 10,000 tokens), how many bits/token of
  lexical entropy H1(W) and held-out bigram entropy H2_heldout(W) does MS 408
  (Raw words, NonDestructive min-2 stems, Core-18 bare stems) carry compared to
  authentic Latin/Romance corpora (Celsus, Macer, Pliny, Apicius, Old Italian)?

If H1(MS408_Core) << H1(Latin_Stem), then a 1-to-1 lossless word cipher of
natural Latin prose is information-theoretically impossible without either
multi-word expansion, severe lossy compression/homonymy, or a non-prose
compact notation. Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def strip_nondestructive(w: str) -> str:
    rem = w
    if len(rem) >= 3 and rem[0] in ("s", "d", "y", "t", "p", "r", "l"):
        rem = rem[1:]
    for suf in ("aiin", "edy", "dy", "ey", "in", "ol", "or", "ar", "al", "y", "m"):
        if len(rem) - len(suf) >= 2 and rem.endswith(suf):
            rem = rem[: -len(suf)]
            break
    return rem


def shannon_h1(seq: list[str]) -> tuple[float, float, int]:
    n = len(seq)
    cnt = Counter(seq)
    v = len(cnt)
    h_raw = -sum((c / n) * math.log2(c / n) for c in cnt.values())
    # Miller-Madow bias correction: + (V - 1) / (2 * N * ln 2)
    h_mm = h_raw + (v - 1) / (2.0 * n * math.log(2.0))
    return h_raw, h_mm, v


def heldout_unigram_bigram_ce(seq: list[str]) -> tuple[float, float]:
    """2-fold (Odd/Even block) held-out Witten-Bell smoothed unigram & bigram cross-entropy."""
    half = len(seq) // 2
    folds = [(seq[:half], seq[half:]), (seq[half:], seq[:half])]
    u_ces, b_ces = [], []
    for train, test in folds:
        n_tr = len(train)
        c1 = Counter(train)
        v_tr = len(c1)
        # Witten-Bell unigram: P_u(w) = c(w)/(N + V) if seen else (V/(N + V)) / V_unk
        v_unk = max(1, len(set(test) - set(c1)))
        p_unk_mass = v_tr / (n_tr + v_tr)

        def p_uni(w: str) -> float:
            if w in c1:
                return c1[w] / (n_tr + v_tr)
            return p_unk_mass / v_unk

        u_ce = -np.mean([math.log2(p_uni(w)) for w in test])
        u_ces.append(float(u_ce))

        c2 = defaultdict(Counter)
        for a, b in zip(train, train[1:]):
            c2[a][b] += 1
        b_log = []
        for a, b in zip(test, test[1:]):
            ca = c2.get(a)
            if ca:
                tot = sum(ca.values())
                t_types = len(ca)
                lam = tot / (tot + t_types)
                p = lam * (ca.get(b, 0) / tot) + (1.0 - lam) * p_uni(b)
            else:
                p = p_uni(b)
            b_log.append(-math.log2(max(p, 1e-12)))
        b_ces.append(float(np.mean(b_log)))
    return float(np.mean(u_ces)), float(np.mean(b_ces))


def strip_latin_light(w: str) -> str:
    for suf in ("ibus", "orum", "arum", "tur", "mus", "tis", "nt", "is", "us", "um", "am", "em", "ae", "as", "os", "es", "a", "e", "i", "o", "u"):
        if len(w) - len(suf) >= 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def run_exp977() -> dict:
    print("=== Exp977 ([Hole L4-1/L4-2]): Information Capacity & Lossless Invertibility Bound ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core18(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    N = 10000
    # Sample evenly across MS 408 prose to get representative N=10,000 stream
    step = len(all_p_ws) / N
    ms_raw = [all_p_ws[int(i * step)] for i in range(N)]
    ms_nondest = [strip_nondestructive(w) for w in ms_raw]
    ms_core18 = [strip_core18(w) for w in ms_raw]

    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:N]
    italian = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())[:N]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:N]
    pliny = [w.lower() for w in med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:N]
    apicius = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:N]

    streams = [
        ("MS408_Raw_Surface", ms_raw),
        ("MS408_NonDest_Min2_Core", ms_nondest),
        ("MS408_Core18_Bare_Stem", ms_core18),
        ("Apicius_Recipe_Raw", apicius),
        ("Apicius_Recipe_Stem", [strip_latin_light(w) for w in apicius]),
        ("Celsus_Medical_Raw", celsus),
        ("Celsus_Medical_Stem", [strip_latin_light(w) for w in celsus]),
        ("Macer_Herbal_Raw", macer),
        ("Pliny_Botanical_Raw", pliny),
        ("Old_Italian_Raw", italian),
    ]

    rows = []
    for name, seq in streams:
        h_raw, h_mm, v = shannon_h1(seq)
        u_ce, b_ce = heldout_unigram_bigram_ce(seq)
        bg_gain = u_ce - b_ce
        eff_v = 2.0 ** h_mm
        rows.append({
            "stream": name,
            "n_tokens": len(seq),
            "vocab_v": v,
            "h1_raw_bits": round(h_raw, 3),
            "h1_mm_bits": round(h_mm, 3),
            "eff_vocab_2h1": round(eff_v, 1),
            "heldout_uni_ce": round(u_ce, 3),
            "heldout_bi_ce": round(b_ce, 3),
            "bigram_gain_bits": round(bg_gain, 3),
        })
        print(
            f"  {name:24s} (N={len(seq):5d}, V={v:4d}): H1_MM={h_mm:5.2f}b (EffV={eff_v:6.1f}) | "
            f"HeldOut Uni={u_ce:5.2f}b Bi={b_ce:5.2f}b (Gain={bg_gain:+.3f}b)"
        )

    by_name = {r["stream"]: r for r in rows}
    deficit_vs_apicius_stem = round(by_name["Apicius_Recipe_Stem"]["h1_mm_bits"] - by_name["MS408_Core18_Bare_Stem"]["h1_mm_bits"], 3)
    deficit_vs_celsus_stem = round(by_name["Celsus_Medical_Stem"]["h1_mm_bits"] - by_name["MS408_Core18_Bare_Stem"]["h1_mm_bits"], 3)
    deficit_raw_vs_apicius = round(by_name["Apicius_Recipe_Raw"]["h1_mm_bits"] - by_name["MS408_Raw_Surface"]["h1_mm_bits"], 3)
    deficit_raw_vs_celsus = round(by_name["Celsus_Medical_Raw"]["h1_mm_bits"] - by_name["MS408_Raw_Surface"]["h1_mm_bits"], 3)
    effv_ratio_celsus = round(by_name["MS408_Core18_Bare_Stem"]["eff_vocab_2h1"] / by_name["Celsus_Medical_Stem"]["eff_vocab_2h1"], 4)
    effv_ratio_apicius = round(by_name["MS408_Core18_Bare_Stem"]["eff_vocab_2h1"] / by_name["Apicius_Recipe_Stem"]["eff_vocab_2h1"], 4)

    print(f"  Invertibility Gap (Core18 vs Latin Stems): -{deficit_vs_apicius_stem:.2f}b vs Apicius ({effv_ratio_apicius*100:.1f}% EffV) | -{deficit_vs_celsus_stem:.2f}b vs Celsus ({effv_ratio_celsus*100:.1f}% EffV)")
    print(f"  Invertibility Gap (Raw Surface vs Latin Raw): -{deficit_raw_vs_apicius:.2f}b vs Apicius | -{deficit_raw_vs_celsus:.2f}b vs Celsus")

    out = {
        "experiment": "Exp977_Information_Capacity_and_Lossless_Invertibility_Bound",
        "matched_n_tokens": N,
        "streams": rows,
        "invertibility_deficits_bits": {
            "core18_vs_apicius_stem": deficit_vs_apicius_stem,
            "core18_vs_celsus_stem": deficit_vs_celsus_stem,
            "raw_vs_apicius_raw": deficit_raw_vs_apicius,
            "raw_vs_celsus_raw": deficit_raw_vs_celsus,
            "core18_effv_ratio_vs_apicius": effv_ratio_apicius,
            "core18_effv_ratio_vs_celsus": effv_ratio_celsus,
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp977_information_capacity_and_invertibility_bound_ms408_vs_latin_recipes.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp977()
