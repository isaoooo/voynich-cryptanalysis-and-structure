#!/usr/bin/env python3
"""
Exp440 (440-Experiment Milestone): Corpus-Agnostic Blind Odd->Even Period-2 Alternating
Cadence Showdown — MS 408 (Q20, Balneo, Herbal-A) vs. 5 Authentic Historical Corpora
(Apicius, Macer Hexameter, Celsus Prose, Old Italian, Bencao) & a 2-Column Formula Table Control!

To avoid ANY hand-picked Voynich-only feature bias, uses a 100% unsupervised, corpus-agnostic
protocol on EVERY stream:
  1. Split lines into Odd (train) and Even (blind test).
  2. On Odd lines ONLY, build the asymmetric transition matrix A[i,j] - A[j,i] among the
     top-40 most frequent word types (or 2-char endings for inflected corpora), and extract
     the leading antisymmetric pair of classes (Class_X -> Class_Y) via top singular vector
     of the skew-symmetric matrix (S = P - P^T)!
  3. Evaluate strictly BLIND on Even lines:
       - Directed asymmetry ratio (X->Y / Y->X)
       - Period-2 (lag-2) alternating lift of Class_X & Class_Y vs. 1,000x within-line shuffle!
       - Oscillation index: lag-2 lift / lag-1 lift (> 1.0 = true alternating 2-beat cadence!).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp433_q20_microsyntax_vs_medieval_latin_apicius_word_order import _lat_role

OUT_JSON = ROOT / "results" / "exp440_440exp_milestone_period2_rhythm_vs_7real_corpora_and_table_ctrl.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _token_key(w: str, mode: str) -> str:
    if mode == "suf2":
        return w[-2:] if len(w) >= 2 else w
    if mode == "pref2_suf2":
        if len(w) >= 4:
            return w[:2] + "_" + w[-2:]
        return w
    return w


def _unsupervised_2beat_eval(lines: list[list[str]], mode: str = "word", seed: int = 440) -> dict:
    odd = [ln for i, ln in enumerate(lines) if i % 2 == 0 and len(ln) >= 6]
    even = [ln for i, ln in enumerate(lines) if i % 2 == 1 and len(ln) >= 6]
    if len(odd) < 20 or len(even) < 20:
        return {"n_even_lines": len(even), "asym_ratio": 1.0, "lag2_lift": 1.0, "lag1_lift": 1.0, "osc_ratio": 1.0, "lag2_perm_p": 1.0}

    # Build top-40 vocabulary on Odd lines ONLY
    cnt = Counter(_token_key(w, mode) for ln in odd for w in ln)
    vocab = [k for k, _ in cnt.most_common(40)]
    v2i = {k: i for i, k in enumerate(vocab)}
    n_v = len(vocab)
    M = np.zeros((n_v, n_v), dtype=float)
    for ln in odd:
        ks = [_token_key(w, mode) for w in ln]
        for i in range(len(ks) - 1):
            a, b = v2i.get(ks[i]), v2i.get(ks[i + 1])
            if a is not None and b is not None and a != b:
                M[a, b] += 1.0

    # Skew-symmetric directed flow matrix S = M - M^T; top SVD left/right vectors separate X -> Y!
    S = M - M.T
    # Simple, deterministic alternating-score partition:
    # Score each token by its net forward flow sum_j S[i, j] / (row_sum + col_sum + 5)
    net = S.sum(axis=1) / (M.sum(axis=1) + M.sum(axis=0) + 5.0)
    order = np.argsort(net)
    # Bottom 25% = sinks (Class Y, typically preceded by X); Top 25% = sources (Class X, precede Y)
    k_cls = max(n_v // 4, 3)
    class_y = {vocab[i] for i in order[:k_cls]}
    class_x = {vocab[i] for i in order[-k_cls:]}

    # Evaluate strictly BLIND on Even lines
    ev_seq = []
    xy, yx = 0, 0
    for ln in even:
        ks = [_token_key(w, mode) for w in ln]
        seq = [1 if k in class_x else (2 if k in class_y else 0) for k in ks]
        ev_seq.append(seq)
        for i in range(len(seq) - 1):
            if seq[i] == 1 and seq[i + 1] == 2:
                xy += 1
            elif seq[i] == 2 and seq[i + 1] == 1:
                yx += 1

    def _lag_lifts(seqs: list[list[int]]) -> tuple[float, float]:
        # Average lag-1 and lag-2 lift across Class X (1) and Class Y (2)
        l1s, l2s = [], []
        for target in (1, 2):
            tot_n = sum(len(s) for s in seqs)
            p = sum(s.count(target) for s in seqs) / max(tot_n, 1)
            if p < 1e-4:
                continue
            n1 = sum(1 for s in seqs for i in range(len(s) - 1) if s[i] == target and s[i + 1] == target)
            d1 = sum(max(len(s) - 1, 0) for s in seqs)
            n2 = sum(1 for s in seqs for i in range(len(s) - 2) if s[i] == target and s[i + 2] == target)
            d2 = sum(max(len(s) - 2, 0) for s in seqs)
            l1s.append((n1 / max(d1, 1)) / (p * p))
            l2s.append((n2 / max(d2, 1)) / (p * p))
        return (float(np.mean(l1s)) if l1s else 1.0), (float(np.mean(l2s)) if l2s else 1.0)

    obs_l1, obs_l2 = _lag_lifts(ev_seq)
    rng = random.Random(seed)
    null_l2 = []
    for _ in range(1000):
        sh = []
        for s in ev_seq:
            s2 = list(s)
            rng.shuffle(s2)
            sh.append(s2)
        null_l2.append(_lag_lifts(sh)[1])
    p_l2 = (1 + sum(v >= obs_l2 - 1e-12 for v in null_l2)) / 1001.0

    return {
        "n_even_lines": len(even),
        "blind_even_X_to_Y": xy,
        "blind_even_Y_to_X": yx,
        "asym_ratio_X_to_Y": round(xy / max(yx, 1), 3),
        "blind_even_lag1_lift": round(obs_l1, 3),
        "blind_even_lag2_lift": round(obs_l2, 3),
        "null_lag2_lift": round(float(np.mean(null_l2)), 3),
        "oscillation_L2_over_L1": round(obs_l2 / max(obs_l1, 1e-6), 3),
        "lag2_perm_p_gt": round(float(p_l2), 4),
    }


def run_exp440() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    q20_ln, bal_ln, ha_ln = [], [], []
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 6:
            continue
        if 103 <= fn <= 116:
            q20_ln.append(ws)
        elif 75 <= fn <= 84:
            bal_ln.append(ws)
        elif ln.section == "H" and str(ln.language) == "A":
            ha_ln.append(ws)

    # Authentic historical corpora chunked into 10-word lines
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    def _chunk10(words: list[str], max_lines: int = 800) -> list[list[str]]:
        ws = [w.lower() for w in words if w.isalpha()]
        return [ws[i:i + 10] for i in range(0, min(len(ws) - 9, max_lines * 10), 10)]

    apic_ln = _chunk10(lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"])
    macer_ln = _chunk10(lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"])
    celsus_w = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split()
    celsus_ln = _chunk10(celsus_w)
    ital_w = (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").split()
    ital_ln = _chunk10(ital_w)
    bencao_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8", errors="ignore")
    bencao_chars = [ch for ch in bencao_txt if "\u4e00" <= ch <= "\u9fff"]
    bencao_ln = [bencao_chars[i:i + 10] for i in range(0, min(len(bencao_chars) - 9, 8000), 10)]

    # Positive Control: Real Apicius nouns & verbs arranged as a 2-column formula table [VERB][NOUN][VERB][NOUN]...
    apic_all = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    verbs = [w for w in apic_all if _lat_role(w) == 1]
    nouns = [w for w in apic_all if _lat_role(w) == 3]
    rng_t = random.Random(4409)
    table_ln = []
    for _ in range(400):
        row = []
        for _ in range(5):
            row.append(rng_t.choice(verbs))
            row.append(rng_t.choice(nouns))
        table_ln.append(row)

    corpora = [
        ("MS408_Q20_Recipes_B", q20_ln, "word"),
        ("MS408_Balneo_B", bal_ln, "word"),
        ("MS408_Herbal_A", ha_ln, "word"),
        ("PosCtrl_2Col_Formula_Table", table_ln, "word"),
        ("Latin_Apicius_Recipes", apic_ln, "word"),
        ("Latin_Macer_Hexameter", macer_ln, "word"),
        ("Latin_Celsus_Prose", celsus_ln, "word"),
        ("Old_Italian_Prose", ital_ln, "word"),
        ("Chinese_Bencao_Chars", bencao_ln, "word"),
    ]

    out_corpora = {}
    for idx, (name, lns, mode) in enumerate(corpora):
        out_corpora[name] = _unsupervised_2beat_eval(lns, mode=mode, seed=4400 + idx)

    # Rank by Oscillation Index (L2/L1)
    ranked = sorted(out_corpora.keys(), key=lambda k: out_corpora[k]["oscillation_L2_over_L1"], reverse=True)

    result = {
        "experiment": "Exp440",
        "ranked_by_oscillation_L2_over_L1": ranked,
        "corpora": out_corpora,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp440 (440-Exp Milestone: Blind Unsupervised Period-2 Cadence Showdown) saved to {OUT_JSON}")
    for name in ranked:
        d = out_corpora[name]
        print(f"  {name:28s}: Osc(L2/L1)={d['oscillation_L2_over_L1']:.3f} | L2={d['blind_even_lag2_lift']:.3f} (p={d['lag2_perm_p_gt']:.4f}) | L1={d['blind_even_lag1_lift']:.3f} | Asym={d['asym_ratio_X_to_Y']:.2f}x")
    return result


if __name__ == "__main__":
    run_exp440()
