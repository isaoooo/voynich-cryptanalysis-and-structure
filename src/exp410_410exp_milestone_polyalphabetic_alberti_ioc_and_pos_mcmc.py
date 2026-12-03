#!/usr/bin/env python3
"""
Exp410 (410-Experiment Milestone): Polyalphabetic (Vigenere / 1467 Alberti Disk) &
Position-Dependent Substitution Cipher Test on MS 408 (With Positive Controls).

Part A — Friedman Index of Coincidence (IoC) Periodic Scan (periods p = 1..20):
  - Positive Control 1: Period-5 Vigenere-encrypted Macer Latin (spikes at p=5,10,15!)
  - Positive Control 2: Period-7 Alberti-shifted Macer Latin (spikes at p=7,14!)
  - Raw Macer Latin vs MS 408 prose stream (continuous & within-line reset).

Part B — Position-Dependent 3-Alphabet Bijective Cipher Solver (Init / Medial / Final):
  - Positive Control: Encrypt Macer Latin using 3 DIFFERENT secret 1-to-1 keys for w[0],
    interior, and w[-1] -> solve strictly on Odd with 3-alphabet bijective SA -> blind Even!
  - MS 408: Run the EXACT SAME 3-alphabet position-dependent solver on Odd -> blind Even!
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp408_strictly_bijective_mcmc_cipher_solver_3languages import EVA_TOP18, _build_char_lm

OUT_JSON = ROOT / "results" / "exp410_410exp_milestone_polyalphabetic_alberti_ioc_and_pos_mcmc.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _ioc(seq: str) -> float:
    n = len(seq)
    if n < 2:
        return 0.0
    cnt = Counter(seq)
    return sum(v * (v - 1) for v in cnt.values()) / (n * (n - 1))


def _periodic_ioc_scan(stream: str, max_p: int = 20) -> dict:
    vals = {}
    for p in range(1, max_p + 1):
        cols = [stream[i::p] for i in range(p)]
        vals[p] = float(np.mean([_ioc(c) for c in cols]))
    base = vals[1]
    best_p = max(range(2, max_p + 1), key=lambda p: vals[p])
    # Ratio of max periodic IoC (p>=2) to flat p=1 IoC
    peak_ratio = vals[best_p] / max(base, 1e-9)
    return {
        "base_ioc_p1": round(base, 5),
        "best_period_2_to_20": best_p,
        "best_period_ioc": round(vals[best_p], 5),
        "peak_to_base_ratio": round(peak_ratio, 4),
        "ioc_by_period": {str(p): round(vals[p], 5) for p in range(1, max_p + 1)},
    }


def _vigenere_encrypt(stream: str, alpha: str, key_shifts: list[int]) -> str:
    idx = {ch: i for i, ch in enumerate(alpha)}
    M = len(alpha)
    K = len(key_shifts)
    out = []
    pos = 0
    for ch in stream:
        if ch in idx:
            out.append(alpha[(idx[ch] + key_shifts[pos % K]) % M])
            pos += 1
    return "".join(out)


def _decode_3pos(w: str, m_init: dict, m_med: dict, m_fin: dict) -> str:
    L = len(w)
    if L == 0:
        return ""
    if L == 1:
        return m_init.get(w[0], w[0])
    out = [m_init.get(w[0], w[0])]
    for ch in w[1:-1]:
        out.append(m_med.get(ch, ch))
    out.append(m_fin.get(w[-1], w[-1]))
    return "".join(out)


def _score_3pos(
    type_counts: list[tuple[str, int]],
    src: list[str],
    p_init: list[str],
    p_med: list[str],
    p_fin: list[str],
    lm: dict,
    lex: set[str],
) -> tuple[float, float, float]:
    mi = dict(zip(src, p_init))
    mm = dict(zip(src, p_med))
    mf = dict(zip(src, p_fin))
    ll = 0.0
    nbg = 0
    hits = 0
    tot4 = 0
    for w, c in type_counts:
        mw = _decode_3pos(w, mi, mm, mf)
        s = "^" + mw + "$"
        for i in range(len(s) - 1):
            ll += lm.get((s[i], s[i + 1]), -8.0) * c
        nbg += (len(s) - 1) * c
        if len(mw) >= 4:
            tot4 += c
            if mw in lex:
                hits += c
    mll = ll / max(nbg, 1)
    hr = hits / max(tot4, 1)
    return mll + 2.5 * hr, mll, hr * 100.0


def _solve_3pos_bijective_sa(
    train_types: list[tuple[str, int]],
    src: list[str],
    tgt: list[str],
    lm: dict,
    lex: set[str],
    seed: int = 410,
    restarts: int = 3,
    steps: int = 4500,
) -> tuple[list[str], list[str], list[str]]:
    rng = random.Random(seed)
    K = len(src)
    best_sc = -1e9
    best_p = (list(tgt), list(tgt), list(tgt))
    for _r in range(restarts):
        p0, p1, p2 = list(tgt), list(tgt), list(tgt)
        rng.shuffle(p0); rng.shuffle(p1); rng.shuffle(p2)
        cur_sc, _, _ = _score_3pos(train_types, src, p0, p1, p2, lm, lex)
        for step in range(steps):
            t = 0.35 * ((0.005 / 0.35) ** (step / max(steps - 1, 1)))
            which = rng.randrange(3)
            arr = p0 if which == 0 else (p1 if which == 1 else p2)
            i, j = rng.sample(range(K), 2)
            arr[i], arr[j] = arr[j], arr[i]
            nsc, _, _ = _score_3pos(train_types, src, p0, p1, p2, lm, lex)
            diff = nsc - cur_sc
            if diff >= 0 or rng.random() < math.exp(diff / max(t, 1e-6)):
                cur_sc = nsc
                if cur_sc > best_sc:
                    best_sc = cur_sc
                    best_p = (list(p0), list(p1), list(p2))
            else:
                arr[i], arr[j] = arr[j], arr[i]
    return best_p


def run_exp410() -> dict:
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

    # Part A: IoC Periodic Scan (p = 1..20)
    lat_alpha = "abcdefghijklmnopqrstuvwxyz"
    macer_stream = "".join(macer_w[:4000])
    vig5_stream = _vigenere_encrypt(macer_stream, lat_alpha, [3, 11, 7, 19, 2])
    alb7_stream = _vigenere_encrypt(macer_stream, lat_alpha, [1, 5, 14, 9, 22, 4, 17])
    ms_stream = "".join(odd_ws[:4000])

    ioc_vig5 = _periodic_ioc_scan(vig5_stream, 20)
    ioc_alb7 = _periodic_ioc_scan(alb7_stream, 20)
    ioc_macer = _periodic_ioc_scan(macer_stream, 20)
    ioc_ms408 = _periodic_ioc_scan(ms_stream, 20)

    # Part B: Position-Dependent 3-Alphabet Bijective Cipher (Init / Med / Final)
    rng_pc = random.Random(4100)
    l18 = set(lat_top18)
    macer_18 = [w for w in macer_w if all(ch in l18 for ch in w)]
    k0, k1, k2 = list(lat_top18), list(lat_top18), list(lat_top18)
    rng_pc.shuffle(k0); rng_pc.shuffle(k1); rng_pc.shuffle(k2)
    e0, e1, e2 = dict(zip(lat_top18, k0)), dict(zip(lat_top18, k1)), dict(zip(lat_top18, k2))
    enc_odd = [_decode_3pos(w, e0, e1, e2) for w in macer_18[:2500]]
    enc_even = [_decode_3pos(w, e0, e1, e2) for w in macer_18[2500:4500]]

    pc_p0, pc_p1, pc_p2 = _solve_3pos_bijective_sa(
        Counter(enc_odd).most_common(450), lat_top18, lat_top18, lat_lm, lat_lex, seed=4101
    )
    _, pc_ll, pc_hit = _score_3pos(list(Counter(enc_even).items()), lat_top18, pc_p0, pc_p1, pc_p2, lat_lm, lat_lex)

    e18_set = set(EVA_TOP18)
    ms_odd_18 = [w for w in odd_ws if all(ch in e18_set for ch in w)]
    ms_even_18 = [w for w in even_ws if all(ch in e18_set for ch in w)]
    ms_p0, ms_p1, ms_p2 = _solve_3pos_bijective_sa(
        Counter(ms_odd_18).most_common(450), EVA_TOP18, lat_top18, lat_lm, lat_lex, seed=4102
    )
    _, ms_ll, ms_hit = _score_3pos(list(Counter(ms_even_18).items()), EVA_TOP18, ms_p0, ms_p1, ms_p2, lat_lm, lat_lex)

    result = {
        "experiment": "Exp410",
        "partA_friedman_ioc_periodic_scan_p1_to_20": {
            "PosCtrl_Vigenere_Period5_Macer": ioc_vig5,
            "PosCtrl_Alberti_Period7_Macer": ioc_alb7,
            "Raw_Macer_Latin": ioc_macer,
            "MS408_Voynich": ioc_ms408,
        },
        "partB_position_dependent_3alphabet_bijective_sa": {
            "PosCtrl_3Key_Encrypted_Macer_Latin": {
                "blind_even_dict4_hit_pct": round(pc_hit, 2),
                "blind_even_char_ll": round(pc_ll, 4),
            },
            "MS408_Voynich_to_Latin": {
                "blind_even_dict4_hit_pct": round(ms_hit, 2),
                "blind_even_char_ll": round(ms_ll, 4),
            },
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp410 (Polyalphabetic / Alberti IoC & 3-Pos Bijective SA) saved to {OUT_JSON}")
    print(f"  IoC Peak/Base : Vig5={ioc_vig5['peak_to_base_ratio']:.3f}x (p*={ioc_vig5['best_period_2_to_20']}) | Alb7={ioc_alb7['peak_to_base_ratio']:.3f}x (p*={ioc_alb7['best_period_2_to_20']}) | Macer={ioc_macer['peak_to_base_ratio']:.3f}x | MS408={ioc_ms408['peak_to_base_ratio']:.3f}x (base={ioc_ms408['base_ioc_p1']:.4f})")
    print(f"  3-Pos SA Blind: PosCtrl 3-Key Macer={pc_hit:.2f}% (LL={pc_ll:.4f}) vs MS408={ms_hit:.2f}% (LL={ms_ll:.4f})")
    return result


if __name__ == "__main__":
    run_exp410()
