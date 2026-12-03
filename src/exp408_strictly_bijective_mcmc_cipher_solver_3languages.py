#!/usr/bin/env python3
"""
Exp408: Strictly Bijective (1-to-1, Zero Many-to-One Collapse!) Simulated Annealing / MCMC
Cipher Solver Across 3 Medieval Languages (Latin, Old Italian, Middle High German)
With Encrypted-Latin Positive Control & Blind Even-Folio Evaluation.

Prevents the degenerate many-to-one collapse exposed in Exp405-Exp406 by enforcing a STRICT
mathematical bijection between the 18 most frequent EVA glyphs and 18 distinct target-language
letters (swap-only MCMC moves). Optimizes target char-bigram log-likelihood + dict4 hit rate
strictly on Odd folios, then evaluates 100% BLIND on Even folios vs Positive Control (random
secret 1-to-1 substitution cipher on real Macer Latin) and 200x random bijections!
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
from exp394_option2_medieval_german_and_occitan_5dial_collision import MHG_MEDICAL_CLAUSES

OUT_JSON = ROOT / "results" / "exp408_strictly_bijective_mcmc_cipher_solver_3languages.json"

EVA_TOP18 = list("oeyahcdiknrlstqpmf")


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _build_char_lm(words: list[str], alphabet: list[str]) -> dict[tuple[str, str], float]:
    aset = set(alphabet) | {"^", "$"}
    cnt = Counter()
    row = Counter()
    for w in words:
        s = "^" + "".join(ch for ch in w.lower() if ch in aset) + "$"
        for i in range(len(s) - 1):
            cnt[(s[i], s[i + 1])] += 1
            row[s[i]] += 1
    V = len(aset)
    lm = {}
    for a in aset:
        denom = row[a] + 0.5 * V
        for b in aset:
            lm[(a, b)] = math.log((cnt[(a, b)] + 0.5) / denom)
    return lm


def _score_bijection(
    type_counts: list[tuple[str, int]],
    src_chars: list[str],
    tgt_perm: list[str],
    lm: dict[tuple[str, str], float],
    lexicon: set[str],
) -> tuple[float, float, float]:
    cmap = dict(zip(src_chars, tgt_perm))
    ll = 0.0
    n_bg = 0
    hits = 0
    tot4 = 0
    for w, c in type_counts:
        mw = "".join(cmap.get(ch, ch) for ch in w)
        s = "^" + mw + "$"
        for i in range(len(s) - 1):
            ll += lm.get((s[i], s[i + 1]), -8.0) * c
        n_bg += (len(s) - 1) * c
        if len(mw) >= 4:
            tot4 += c
            if mw in lexicon:
                hits += c
    mean_ll = ll / max(n_bg, 1)
    hit_rate = hits / max(tot4, 1)
    # Combined smooth objective: char bigram log-likelihood + dictionary hit bonus
    return mean_ll + 2.5 * hit_rate, mean_ll, hit_rate * 100.0


def _solve_bijective_sa(
    train_types: list[tuple[str, int]],
    src_chars: list[str],
    tgt_chars: list[str],
    lm: dict[tuple[str, str], float],
    lexicon: set[str],
    seed: int = 408,
    restarts: int = 4,
    steps: int = 3500,
) -> list[str]:
    rng = random.Random(seed)
    K = len(src_chars)
    best_global_perm = list(tgt_chars)
    best_global_sc = -1e9

    for _r in range(restarts):
        perm = list(tgt_chars)
        rng.shuffle(perm)
        cur_sc, _, _ = _score_bijection(train_types, src_chars, perm, lm, lexicon)
        for step in range(steps):
            t = 0.35 * ((0.005 / 0.35) ** (step / max(steps - 1, 1)))
            i, j = rng.sample(range(K), 2)
            perm[i], perm[j] = perm[j], perm[i]
            new_sc, _, _ = _score_bijection(train_types, src_chars, perm, lm, lexicon)
            diff = new_sc - cur_sc
            if diff >= 0 or rng.random() < math.exp(diff / max(t, 1e-6)):
                cur_sc = new_sc
                if cur_sc > best_global_sc:
                    best_global_sc = cur_sc
                    best_global_perm = list(perm)
            else:
                perm[i], perm[j] = perm[j], perm[i]
    return best_global_perm


def _eval_blind(words: list[str], src_chars: list[str], tgt_perm: list[str], lm: dict, lexicon: set[str]) -> dict:
    cmap = dict(zip(src_chars, tgt_perm))
    tc = list(Counter(words).items())
    _, mean_ll, hit_pct = _score_bijection(tc, src_chars, tgt_perm, lm, lexicon)
    matched = Counter()
    for w in words:
        mw = "".join(cmap.get(ch, ch) for ch in w)
        if len(mw) >= 4 and mw in lexicon:
            matched[(w, mw)] += 1
    return {
        "blind_dict4_hit_pct": round(hit_pct, 2),
        "blind_char_bigram_ll": round(mean_ll, 4),
        "unique_dict4_types_hit": len({mw for _, mw in matched}),
        "top5_hits": [{"src": w, "decoded": mw, "count": c} for (w, mw), c in matched.most_common(5)],
    }


def run_exp408() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_ws, even_ws = [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") :
            continue
        if _fnum(ln.folio) % 2 == 1:
            odd_ws.extend(t.word for t in ln.tokens)
        else:
            even_ws.extend(t.word for t in ln.tokens)

    # Filter MS 408 tokens to those composed of EVA_TOP18 (covers >99% of corpus)
    e18_set = set(EVA_TOP18)
    odd_clean = [w for w in odd_ws if all(ch in e18_set for ch in w)]
    even_clean = [w for w in even_ws if all(ch in e18_set for ch in w)]
    odd_top = Counter(odd_clean).most_common(450)

    # Load 3 real medieval target languages
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    ital_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    mhg_w = [w.lower() for cl in MHG_MEDICAL_CLAUSES for w in cl.split() if w.isalpha()]

    lat_all = macer_w + apic_w + cels_w
    lat_top18 = [ch for ch, _ in Counter("".join(lat_all)).most_common(18)]
    ita_top18 = [ch for ch, _ in Counter("".join(ital_w)).most_common(18)]
    mhg_top18 = [ch for ch, _ in Counter("".join(mhg_w)).most_common(18)]

    lat_lex = {w for w in lat_all if len(w) >= 4}
    ita_lex = {w for w in ital_w if len(w) >= 4}
    mhg_lex = {w for w in mhg_w if len(w) >= 4}

    lat_lm = _build_char_lm(cels_w + apic_w, lat_top18)
    ita_lm = _build_char_lm(ital_w, ita_top18)
    mhg_lm = _build_char_lm(mhg_w, mhg_top18)

    # 1. POSITIVE CONTROL: Encrypt held-out Macer Latin (top-18 letters) with random secret bijection!
    rng_pc = random.Random(4080)
    l18_set = set(lat_top18)
    macer_18 = [w for w in macer_w if all(ch in l18_set for ch in w)]
    secret_perm = list(lat_top18)
    rng_pc.shuffle(secret_perm)
    enc_map = dict(zip(lat_top18, secret_perm))
    enc_odd = ["".join(enc_map[ch] for ch in w) for w in macer_18[:2500]]
    enc_even = ["".join(enc_map[ch] for ch in w) for w in macer_18[2500:4500]]
    pc_train = Counter(enc_odd).most_common(450)
    pc_solved_perm = _solve_bijective_sa(pc_train, lat_top18, lat_top18, lat_lm, lat_lex, seed=4081, restarts=4, steps=3500)
    pc_eval = _eval_blind(enc_even, lat_top18, pc_solved_perm, lat_lm, lat_lex)
    # Key letter recovery accuracy
    inv_secret = {v: k for k, v in enc_map.items()}
    key_correct = sum(1 for c_src, c_pred in zip(lat_top18, pc_solved_perm) if inv_secret[c_src] == c_pred)
    pc_eval["key_letters_exact_of_18"] = key_correct

    # 2. MS 408 Strictly Bijective SA across Latin, Old Italian, and MHG German
    ms_results = {}
    for lang, tgt18, lm, lex, sd in (
        ("Latin", lat_top18, lat_lm, lat_lex, 4082),
        ("Old_Italian", ita_top18, ita_lm, ita_lex, 4083),
        ("MHG_German", mhg_top18, mhg_lm, mhg_lex, 4084),
    ):
        solved = _solve_bijective_sa(odd_top, EVA_TOP18, tgt18, lm, lex, seed=sd, restarts=4, steps=3500)
        ev_res = _eval_blind(even_clean, EVA_TOP18, solved, lm, lex)
        # 200x random bijection null on Even sample
        rng_n = random.Random(sd + 100)
        ev_sub = even_clean[:3000]
        tc_sub = list(Counter(ev_sub).items())
        null_hits = []
        for _ in range(200):
            rp = list(tgt18)
            rng_n.shuffle(rp)
            _, _, hp = _score_bijection(tc_sub, EVA_TOP18, rp, lm, lex)
            null_hits.append(hp)
        ev_res["random_bijection_null_hit_pct"] = round(float(np.mean(null_hits)), 2)
        ev_res["learned_bijection"] = dict(zip(EVA_TOP18, solved))
        ms_results[lang] = ev_res

    result = {
        "experiment": "Exp408",
        "positive_control_bijective_encrypted_macer_latin": pc_eval,
        "ms408_strictly_bijective_blind_even": ms_results,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp408 (Strictly Bijective MCMC Cipher Solver — 3 Languages) saved to {OUT_JSON}")
    print(f"  PosCtrl Encrypted Macer : blind_hit={pc_eval['blind_dict4_hit_pct']:.2f}% | LL={pc_eval['blind_char_bigram_ll']:.4f} | key={key_correct}/18")
    for lang, v in ms_results.items():
        print(f"  MS408 -> {lang:12s} : blind_hit={v['blind_dict4_hit_pct']:.2f}% (null {v['random_bijection_null_hit_pct']:.2f}%) | LL={v['blind_char_bigram_ll']:.4f} | uniq={v['unique_dict4_types_hit']}")
    return result


if __name__ == "__main__":
    run_exp408()
