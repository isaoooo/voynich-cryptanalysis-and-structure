#!/usr/bin/env python3
"""
Exp244: Pure-Root Layer 5-Language Multilingual Network & Growth Showdown —
Once Circumfixes Are Stripped, Which Real Historical Language Family Matches MS 408's
Pure Peeled Core Roots Closest?

Exp240 showed MS 408's circumfix layer is NOT a naive 1:1 Latin Preposition x Case table.
Exp244 strips circumfixes completely from MS 408 (using Exp199's `_peel_voynich_core`) and
compares MS 408's pure-root layer at strictly matched length (N = 10,000 root tokens) against
5 real historical language/root representations:
  1. Medieval Latin Medical (Celsus — 4-char stemmed roots)
  2. Medieval Latin Herbal (Macer Floridus — 4-char stemmed roots)
  3. Old Italian (Dante/Old Italian — 4-char stemmed roots)
  4. Semitic-Style Consonantal Abjad (Vowel-stripped Latin consonantal roots)
  5. Classical Chinese Herbal (Shennong Bencao Jing Pinyin roots)

Evaluates 4 scale-free root macro-statistics (Heaps beta, Hapax type %, 100w Fano burstiness,
Top-500 Root Bigram H2) -> standardized 4D Euclidean distance to MS 408 + 40x40 Root Graphlet QAP!
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp219_nomenclator_word_graphlet_attack import _build_word_graphlet, _graphlet_qap_align

OUT_JSON = ROOT / "results" / "exp244_pure_root_multilingual_network_showdown.json"
VOWELS = set("aeiouy")


def _root_macro_stats(tokens: list[str]) -> dict:
    toks = tokens[:10000]
    N = len(toks)
    # 1. Heaps beta via log-log regression at N = 1000, 2000, ..., 10000
    xs, ys = [], []
    seen = set()
    for i, w in enumerate(toks, 1):
        seen.add(w)
        if i % 1000 == 0:
            xs.append(math.log(i))
            ys.append(math.log(len(seen)))
    beta = float(np.polyfit(xs, ys, 1)[0])

    # 2. Hapax type share (%)
    cnt = Counter(toks)
    hapax_pct = 100.0 * sum(1 for v in cnt.values() if v == 1) / max(len(cnt), 1)

    # 3. 100-token block Fano burstiness on medium-freq roots (freq >= 5)
    n_blocks = N // 100
    med_vocab = [w for w, c in cnt.items() if c >= 5]
    fanos = []
    for w in med_vocab[:150]:
        bcs = [sum(1 for t in toks[b * 100:(b + 1) * 100] if t == w) for b in range(n_blocks)]
        m = np.mean(bcs)
        if m > 0:
            fanos.append(float(np.var(bcs) / m))
    fano = float(np.mean(fanos)) if fanos else 1.0

    # 4. Top-500 Root Bigram Conditional Entropy H(r_t | r_{t-1})
    top500 = {w for w, _ in cnt.most_common(500)}
    seq = [w if w in top500 else "<UNK>" for w in toks]
    bg = Counter(zip(seq[:-1], seq[1:]))
    ug = Counter(seq[:-1])
    total_bg = sum(bg.values())
    h2 = 0.0
    for (u, v), c in bg.items():
        p_uv = c / total_bg
        p_v_given_u = c / ug[u]
        h2 -= p_uv * math.log2(p_v_given_u)

    return {
        "n_tokens": N,
        "n_unique_roots": len(cnt),
        "heaps_beta": round(beta, 4),
        "hapax_type_pct": round(hapax_pct, 2),
        "fano_burstiness": round(fano, 4),
        "root_bigram_H2": round(h2, 3),
    }


def _to_lines(tokens: list[str], wpl: int = 8) -> list[list[str]]:
    return [tokens[i:i + wpl] for i in range(0, len(tokens) - wpl + 1, wpl)]


def _abjad_root(w: str) -> str:
    cons = "".join(ch for ch in w if ch not in VOWELS)
    return cons[:4] if len(cons) >= 2 else w[:3]


def run_exp244() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ms_roots = []
    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        for t in ln.tokens:
            if t.word.isalpha() and len(t.word) >= 3:
                c = _peel_voynich_core(t.word)
                if len(c) >= 2:
                    ms_roots.append(c)

    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    cel_raw = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha() and len(w) >= 3]
    mac_raw = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and len(w) >= 3]
    ita_raw = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha() and len(w) >= 3]

    # Classical Chinese Herbal (Bencao train/test characters -> 2-char/1-char roots)
    bencao_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8", errors="ignore")
    # Split into whitespace tokens or individual non-whitespace chars if unspaced
    bc_toks = [w for w in bencao_txt.split() if len(w) >= 1]
    if len(bc_toks) < 5000:
        bc_toks = [ch for ch in bencao_txt if not ch.isspace()]

    corpora = {
        "MS408_Peeled_Pure_Roots": ms_roots[:10000],
        "Latin_Celsus_4char_Roots": [w[:4] for w in cel_raw[:10000]],
        "Latin_Macer_4char_Roots": [w[:4] for w in mac_raw[:10000]],
        "Old_Italian_4char_Roots": [w[:4] for w in ita_raw[:10000]],
        "Abjad_Consonantal_Latin_Roots": [_abjad_root(w) for w in cel_raw[:10000]],
        "Chinese_Bencao_Herbal_Roots": bc_toks[:10000],
    }

    stats = {k: _root_macro_stats(v) for k, v in corpora.items()}

    # Compute standardized 4D Euclidean distance to MS 408 across [heaps_beta, hapax_type_pct, fano_burstiness, root_bigram_H2]
    keys4 = ["heaps_beta", "hapax_type_pct", "fano_burstiness", "root_bigram_H2"]
    names = list(corpora.keys())
    X = np.array([[stats[nm][k] for k in keys4] for nm in names], dtype=float)
    Z = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-9)
    ms_z = Z[0]

    # Also compute 40x40 Root Graphlet QAP vs. MS 408 Pure Roots!
    ms_lns = _to_lines(corpora["MS408_Peeled_Pure_Roots"], 8)
    ms_v40 = [w for w, _ in Counter(corpora["MS408_Peeled_Pure_Roots"]).most_common(40)]
    M1, M2, Fm = _build_word_graphlet(ms_lns, ms_v40)

    ranking = []
    for i, nm in enumerate(names):
        dist = float(np.linalg.norm(Z[i] - ms_z))
        if i == 0:
            qap_z, qap_p = 0.0, 1.0
        else:
            lns = _to_lines(corpora[nm], 8)
            v40 = [w for w, _ in Counter(corpora[nm]).most_common(40)]
            A1, A2, Fa = _build_word_graphlet(lns, v40)
            _, _, qst = _graphlet_qap_align(M1, M2, Fm, A1, A2, Fa, n_perm=300, seed=42)
            qap_z, qap_p = qst["rel_z"], qst["perm_p"]
        row = {
            "corpus": nm,
            **stats[nm],
            "dist_4d_to_ms408": round(dist, 3),
            "graphlet_qap_z_vs_ms408": round(qap_z, 3),
            "graphlet_qap_p_vs_ms408": qap_p,
        }
        ranking.append(row)

    ext_ranked = sorted([r for r in ranking if r["corpus"] != "MS408_Peeled_Pure_Roots"], key=lambda x: x["dist_4d_to_ms408"])
    closest = ext_ranked[0]
    best_qap = max(ext_ranked, key=lambda x: x["graphlet_qap_z_vs_ms408"])

    res = {
        "experiment": "Exp244_Pure_Root_5Language_Network_Showdown",
        "matched_tokens": 10000,
        "ms408_pure_roots": ranking[0],
        "external_languages_ranked_by_4d_dist": ext_ranked,
        "headline_metrics": {
            "closest_4d_language": closest["corpus"],
            "closest_4d_dist": closest["dist_4d_to_ms408"],
            "runner_up_4d_language": ext_ranked[1]["corpus"],
            "runner_up_4d_dist": ext_ranked[1]["dist_4d_to_ms408"],
            "best_qap_language": best_qap["corpus"],
            "best_qap_z": best_qap["graphlet_qap_z_vs_ms408"],
            "best_qap_p": best_qap["graphlet_qap_p_vs_ms408"],
            "ms408_root_heaps_beta": ranking[0]["heaps_beta"],
            "ms408_root_bigram_H2": ranking[0]["root_bigram_H2"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Exp244 Pure-Root 5-Language Showdown (N=10,000 matched roots):")
    print(f"  TARGET {ranking[0]['corpus']:30s} | beta={ranking[0]['heaps_beta']:.3f} hapax={ranking[0]['hapax_type_pct']:.1f}% Fano={ranking[0]['fano_burstiness']:.3f} H2={ranking[0]['root_bigram_H2']:.2f}b")
    for r in ext_ranked:
        print(f"  {r['corpus']:30s} | d4D={r['dist_4d_to_ms408']:.3f} | QAP z={r['graphlet_qap_z_vs_ms408']:+5.2f} (p={r['graphlet_qap_p_vs_ms408']}) | "
              f"beta={r['heaps_beta']:.3f} hapax={r['hapax_type_pct']:.1f}% Fano={r['fano_burstiness']:.3f} H2={r['root_bigram_H2']:.2f}b")
    return res


if __name__ == "__main__":
    run_exp244()
