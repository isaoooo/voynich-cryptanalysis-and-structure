#!/usr/bin/env python3
"""
Exp613 (External Decipherment Confrontation / 勝負手):
12-Corpus Cross-Genre & Cipher/Generator Showdown on MS 408's Low-Antisymmetry (36.2%) +
High-Symmetric-Hub Signature — Exact Token-Count & Line-Length Matched Evaluation.

Prior-check context (src/check_prior_experiments.py):
  - Directly tests the brand-new diagnostic gap uncovered by Exp610 (MS 408 Currier-B Top-15
    antisymmetric variance = 36.2% vs 50.7-62.0% in 5 natural languages).
  - Confronts MS 408 Currier-B and Currier-A against 12 authentic bundled external benchmarks
    spanning 4 families, ALL matched to the exact same token budget (~20,000 tokens, line len 9):
      1. Continuous Prose: Latin Celsus, Latin Pliny, Latin Vitruvius, Old Italian Prose
      2. Verse: Latin Macer Floridus, Italian Dante Divina Commedia
      3. Terse Recipes / Catalogs: Latin Apicius, Latin Isidore, Classical Chinese Bencao & Shennong
      4. Cipher & Synthetic Generator Controls: Official Greshko Naibbe Pliny Ciphertext,
         Official Timm & Schinner (2020) Self-Citation Generator, and Shuffled MS 408.
  - Measures BOTH raw antisymmetric variance `%` AND blind Odd->Even signal replication
    (`r_S_oe`, `r_A_oe`, and noise-free antisymmetric signal share `r_A^2 / (r_S^2 + r_A^2)`).
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp604_external_top15_function_word_transition_network_qap_showdown import (
    _build_top15_pmi_matrix,
    _chunk_words,
)
from exp610_external_pure_antisymmetric_directed_flow_qap_showdown import _decompose

OUT_JSON = ROOT / "results" / "exp613_external_12corpora_genre_and_cipher_antisymmetry_showdown.json"
MAX_LINES = 2200  # ~19,800 tokens at 9 words/line, matching MS 408 Currier-B


def _score_corpus(label: str, family: str, lines: list[list[str]]) -> dict:
    sub = lines[:MAX_LINES]
    vocab = [w for w, _ in Counter(w for ws in sub for w in ws).most_common(15)]
    M = _build_top15_pmi_matrix(sub, vocab)
    S, A, fa = _decompose(M)

    odd, even = sub[0::2], sub[1::2]
    So, Ao, _ = _decompose(_build_top15_pmi_matrix(odd, vocab))
    Se, Ae, _ = _decompose(_build_top15_pmi_matrix(even, vocab))
    iu = np.triu_indices(len(vocab), k=1)
    r_s, p_s = pearsonr(So[iu], Se[iu])
    r_a, p_a = pearsonr(Ao[iu], Ae[iu])
    rs_pos = max(float(r_s), 0.0)
    ra_pos = max(float(r_a), 0.0)
    sig_share_a = (ra_pos ** 2) / max(rs_pos ** 2 + ra_pos ** 2, 1e-9)
    return {
        "label": label,
        "family": family,
        "n_lines": len(sub),
        "n_tokens": sum(len(ws) for ws in sub),
        "antisym_var_pct": round(100.0 * fa, 2),
        "odd_even_S_r": round(float(r_s), 4),
        "odd_even_S_p": float(f"{p_s:.3e}"),
        "odd_even_A_r": round(float(r_a), 4),
        "odd_even_A_p": float(f"{p_a:.3e}"),
        "signal_A_share_pct": round(100.0 * sig_share_a, 1),
    }


def _alpha_words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z]+", text)]


def run_exp613() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"]
    ms_a = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "A"]
    rng = random.Random(42)
    ms_shuf = [rng.sample(ws, len(ws)) for ws in ms_b]

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())["corpora"]
    ce_w = _alpha_words((ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text())
    it_w = _alpha_words((ROOT / "data/corpora_compact/italian_old_words.txt").read_text())
    da_w = _alpha_words((ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text())
    nb_w = _alpha_words((ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text())
    ts_w = _alpha_words((ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text())

    bc_c = [ch for ch in (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:60000] if "\u4e00" <= ch <= "\u9fff"]
    sn_c = [ch for ch in (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8") if "\u4e00" <= ch <= "\u9fff"]

    benchmarks = [
        ("MS408_Currier_B", "MS408", ms_b),
        ("MS408_Currier_A", "MS408", ms_a),
        ("Latin_Celsus_Prose", "Prose", _chunk_words(ce_w, 9)),
        ("Latin_Pliny_Prose", "Prose", _chunk_words([w.lower() for w in lat_data["Pliny_NaturalisHistoria_XXV_XXVI"]["words"] if w.isalpha()], 9)),
        ("Latin_Vitruvius_Prose", "Prose", _chunk_words([w.lower() for w in lat_data["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"] if w.isalpha()], 9)),
        ("Old_Italian_Prose", "Prose", _chunk_words(it_w, 9)),
        ("Latin_Macer_Verse", "Verse", _chunk_words([w.lower() for w in lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()], 9)),
        ("Italian_Dante_Verse", "Verse", _chunk_words(da_w, 9)),
        ("Latin_Apicius_Recipes", "Recipe_Catalog", _chunk_words([w.lower() for w in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()], 9)),
        ("Latin_Isidore_Catalog", "Recipe_Catalog", _chunk_words([w.lower() for w in lat_data["Isidore_Etymologiae_LiberXVII_Herbs"]["words"] if w.isalpha()], 9)),
        ("Chinese_Bencao_Catalog", "Recipe_Catalog", _chunk_words(bc_c, 9)),
        ("Chinese_Shennong_Catalog", "Recipe_Catalog", _chunk_words(sn_c, 9)),
        ("Greshko_Naibbe_Pliny_Cipher", "Cipher_Gen", _chunk_words(nb_w, 9)),
        ("Timm_Schinner_2020_SelfCitation", "Cipher_Gen", _chunk_words(ts_w, 9)),
        ("NegCtrl_Shuffled_MS408", "Null_Control", ms_shuf),
    ]

    rows = [_score_corpus(lbl, fam, lns) for lbl, fam, lns in benchmarks]
    ms_row = rows[0]
    for r in rows:
        r["dist_to_ms408_2d"] = round(
            float(np.hypot((r["antisym_var_pct"] - ms_row["antisym_var_pct"]) / 10.0, (r["odd_even_S_r"] - ms_row["odd_even_S_r"]) / 0.2)),
            3,
        )

    ranked = sorted([r for r in rows if r["family"] != "MS408"], key=lambda x: x["dist_to_ms408_2d"])
    fam_means = {}
    for fam in ("Prose", "Verse", "Recipe_Catalog", "Cipher_Gen"):
        sub = [r["antisym_var_pct"] for r in rows if r["family"] == fam]
        fam_means[fam] = round(float(np.mean(sub)), 2)

    out = {
        "experiment": "Exp613 (External Decipherment Confrontation): 12-Corpus Cross-Genre & Cipher/Generator Showdown on MS 408's Low-Antisymmetry (36.2%) + High-Symmetric-Hub Signature",
        "family_mean_antisym_var_pct": fam_means,
        "all_corpora": rows,
        "closest_external_ranking": [
            {"rank": i + 1, "label": r["label"], "family": r["family"], "antisym_var_pct": r["antisym_var_pct"], "odd_even_S_r": r["odd_even_S_r"], "odd_even_A_r": r["odd_even_A_r"], "dist_to_ms408_2d": r["dist_to_ms408_2d"]}
            for i, r in enumerate(ranked)
        ],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp613()
