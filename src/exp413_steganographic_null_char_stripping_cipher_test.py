#!/usr/bin/env python3
"""
Exp413 (Route A1): Steganographic Null / Dummy-Character Stripping Cipher Test
(With 100% Positive Control & Strictly Bijective SA Evaluation).

Tests whether EVA's high-frequency characters (o, e, y, h, q, c) act as meaningless
steganographic NULLS/PADDING inserted around real Latin or Old Italian words:
  1. Positive Control: Inject 40% random dummy letters (from 3 null chars) into real
     Macer Latin words + apply a secret 1-to-1 substitution -> verify that stripping
     the null chars + strictly bijective SA recovers > 90% blind Latin dict4 hits!
  2. MS 408 Test: Systematically strip candidate null subsets ({o}, {e}, {y}, {h},
     {o,y}, {q,o}, {c,h}, {e,y}, {o,e,y}) from MS 408 Odd/Even prose tokens, then run
     strictly bijective SA (zero many-to-one collapse) on Odd -> evaluate 100% BLIND on Even!
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp408_strictly_bijective_mcmc_cipher_solver_3languages import (
    _build_char_lm,
    _solve_bijective_sa,
    _eval_blind,
)

OUT_JSON = ROOT / "results" / "exp413_steganographic_null_char_stripping_cipher_test.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp413() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_ws, even_ws = [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        if _fnum(ln.folio) % 2 == 1:
            odd_ws.extend(t.word for t in ln.tokens)
        else:
            even_ws.extend(t.word for t in ln.tokens)

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    lat_all = macer_w + apic_w + cels_w
    lat_lex = {w for w in lat_all if len(w) >= 4}
    lat_top18 = [ch for ch, _ in Counter("".join(lat_all)).most_common(18)]
    lat_lm = _build_char_lm(cels_w + apic_w, lat_top18)

    # 1. POSITIVE CONTROL: 1-to-1 encrypted Macer Latin + 40% injected null symbols ('X','Y','Z')
    rng = random.Random(413)
    l18 = set(lat_top18)
    macer_18 = [w for w in macer_w if all(ch in l18 for ch in w)]
    secret = list(lat_top18)
    rng.shuffle(secret)
    enc = dict(zip(lat_top18, secret))
    null_syms = ["X", "Y", "Z"]

    def _inject_nulls(w: str) -> str:
        out = []
        for ch in w:
            out.append(enc[ch])
            if rng.random() < 0.40:
                out.append(rng.choice(null_syms))
        return "".join(out)

    stego_odd = [_inject_nulls(w) for w in macer_18[:2500]]
    stego_even = [_inject_nulls(w) for w in macer_18[2500:4500]]
    # Strip the 3 null symbols and solve with strictly bijective SA!
    strip_odd = ["".join(ch for ch in w if ch not in null_syms) for w in stego_odd]
    strip_even = ["".join(ch for ch in w if ch not in null_syms) for w in stego_even]
    pc_perm = _solve_bijective_sa(
        Counter(strip_odd).most_common(450), lat_top18, lat_top18, lat_lm, lat_lex,
        seed=4131, restarts=3, steps=3000
    )
    pc_res = _eval_blind(strip_even, lat_top18, pc_perm, lat_lm, lat_lex)

    # 2. MS 408 Systematic Null-Subset Stripping + Strictly Bijective SA
    null_candidates = [
        ("strip_o", {"o"}),
        ("strip_e", {"e"}),
        ("strip_y", {"y"}),
        ("strip_h", {"h"}),
        ("strip_oy", {"o", "y"}),
        ("strip_qo", {"q", "o"}),
        ("strip_ch", {"c", "h"}),
        ("strip_ey", {"e", "y"}),
        ("strip_oey", {"o", "e", "y"}),
    ]
    ms_trials = []
    for idx, (label, nset) in enumerate(null_candidates):
        s_odd = ["".join(ch for ch in w if ch not in nset) for w in odd_ws]
        s_even = ["".join(ch for ch in w if ch not in nset) for w in even_ws]
        s_odd = [w for w in s_odd if len(w) >= 3]
        s_even = [w for w in s_even if len(w) >= 3]
        rem_alpha = [ch for ch, _ in Counter("".join(s_odd)).most_common(18)]
        ra_set = set(rem_alpha)
        s_odd_c = [w for w in s_odd if all(ch in ra_set for ch in w)]
        s_even_c = [w for w in s_even if all(ch in ra_set for ch in w)]
        tgt_sub = lat_top18[:len(rem_alpha)]
        solved = _solve_bijective_sa(
            Counter(s_odd_c).most_common(400), rem_alpha, tgt_sub, lat_lm, lat_lex,
            seed=4132 + idx, restarts=2, steps=2500
        )
        ev = _eval_blind(s_even_c, rem_alpha, solved, lat_lm, lat_lex)
        ms_trials.append({
            "null_subset": label,
            "n_even_tokens_ge3": len(s_even_c),
            "blind_even_dict4_hit_pct": ev["blind_dict4_hit_pct"],
            "blind_char_ll": ev["blind_char_bigram_ll"],
            "unique_latin_types": ev["unique_dict4_types_hit"],
        })

    best_ms = max(ms_trials, key=lambda x: x["blind_even_dict4_hit_pct"])
    result = {
        "experiment": "Exp413",
        "positive_control_40pct_null_injected_macer": pc_res,
        "ms408_null_stripping_trials": ms_trials,
        "best_ms408_null_subset": best_ms,
        "verdict": (
            "NULL_CHAR_STEGANOGRAPHY_FALSIFIED"
            if (pc_res["blind_dict4_hit_pct"] > 80.0 and best_ms["blind_even_dict4_hit_pct"] < 15.0)
            else "CANDIDATE_FOUND"
        ),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp413 (Steganographic Null-Char Stripping Test) saved to {OUT_JSON}")
    print(f"  PosCtrl 40%-Null Macer : blind_hit={pc_res['blind_dict4_hit_pct']:.2f}% (uniq={pc_res['unique_dict4_types_hit']})")
    print(f"  Best MS408 Null Strip  : {best_ms['null_subset']} -> blind_hit={best_ms['blind_even_dict4_hit_pct']:.2f}% (uniq={best_ms['unique_latin_types']})")
    print(f"  Verdict: {result['verdict']}")
    return result


if __name__ == "__main__":
    run_exp413()
