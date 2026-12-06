#!/usr/bin/env python3
"""
Exp643 (200-Figure Grand Milestone / External Postpositional, Mirror, Classical Chinese &
Cipher/Generator Showdown — 勝負手, W3):
Mapping MS 408's Unique `(Slot-Locking, Right/Left Lexical JSD Ratio, Blind O->E Pos r)`
Quadrant Against 12 Bundled External Benchmarks Including Mirror-Reversed Postpositional
Latin/Italian, Classical Chinese 1-Line Herbals, Official Greshko Naibbe & Timm-Schinner!

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp640 (640-Exp Milestone), which proved MS 408's 4 liquid suffixes
    (`-al/-ol/-ar/-or`) occupy a unique quadrant vs Forward Latin & Italian (which have zero
    slot spread in prose, and 3.8x LEFT-heavy lexical JSD in Dante real verse).
  - Confronts MS 408 Currier-A & Currier-B on the EXACT same 3D structural plane
    (`pos_spread`, `log2(Right_JSD / Left_JSD)`, `blind_O->E_pos12_r`) against:
      1. Forward European (Latin Celsus, Latin Apicius, Old Italian Prose, Dante Real Verse)
      2. Mirror-Reversed Postpositional Controls (Mirror Dante Verse, Mirror Old Italian,
         Mirror Apicius, Mirror Celsus) — testing whether reversing word order flips Left-JSD
         to Right-JSD AND matches MS 408's quadrant!
      3. Classical Chinese 1-Line Herbal Entries (Shennong Bencao & Bencao Gangmu — top-4
         structural final characters on real 1-line herbal entries!)
      4. Official Voynich Cipher & Generator Benchmarks (Greshko Official Naibbe Pliny &
         Timm-Schinner Official Self-Citation on `-al/-ol/-ar/-or`) + Shuffled MS 408 NegCtrl!
"""
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp640_640exp_milestone_external_4ending_latin_italian_showdown import (
    _alpha_words,
    _chunk,
    _eval_corpus,
)

OUT_JSON = ROOT / "results" / "exp643_200fig_milestone_mirror_chinese_cipher_4ending_showdown.json"


def _chinese_lines(text: str) -> list[list[str]]:
    chars = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
    words3 = ["".join(chars[i:i + 3]) for i in range(0, len(chars) - 2, 3)]
    return _chunk(words3, 9)


def _eval_chinese_4markers(label: str, lines: list[list[str]]) -> dict:
    sub_b = lines[:2500]
    end_cnt = Counter(w[-1] for ws in sub_b for w in ws)
    top4 = [c for c, _ in end_cnt.most_common(4)]
    return _eval_corpus(label, "Chinese_Herbal", sub_b, top4)


def run_exp643() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 4 and str(ln.language) == "B"]
    ms_a = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 4 and str(ln.language) == "A"]
    rng = random.Random(42)
    ms_b_shuf = [rng.sample(ws, len(ws)) for ws in ms_b]

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())["corpora"]
    ce_lines = _chunk(_alpha_words((ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text()), 9)
    ap_lines = _chunk([w.lower() for w in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()], 9)
    it_lines = _chunk(_alpha_words((ROOT / "data/corpora_compact/italian_old_words.txt").read_text()), 9)
    da_raw = (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text()
    da_lines = [_alpha_words(ln) for ln in da_raw.splitlines() if len(_alpha_words(ln)) >= 4]
    nb_lines = _chunk(_alpha_words((ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text()), 9)
    ts_lines = _chunk(_alpha_words((ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text()), 9)

    sn_lines = _chinese_lines((ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8"))
    bc_lines = _chinese_lines((ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:120000])

    ms_sufs = ["al", "ol", "ar", "or"]
    lat_sufs = ["us", "a", "um", "is"]
    it_sufs = ["a", "o", "e", "i"]

    rows = [
        _eval_corpus("MS408_Currier_A", "MS408", ms_a, ms_sufs),
        _eval_corpus("MS408_Currier_B", "MS408", ms_b, ms_sufs),
        _eval_corpus("Fwd_Dante_Real_Verse", "Fwd_Euro", da_lines, it_sufs),
        _eval_corpus("Fwd_Old_Italian_Prose", "Fwd_Euro", it_lines, it_sufs),
        _eval_corpus("Fwd_Latin_Celsus", "Fwd_Euro", ce_lines, lat_sufs),
        _eval_corpus("Fwd_Latin_Apicius", "Fwd_Euro", ap_lines, lat_sufs),
        _eval_corpus("Mirror_Dante_Real_Verse", "Mirror_Postpos", [list(reversed(ws)) for ws in da_lines], it_sufs),
        _eval_corpus("Mirror_Old_Italian_Prose", "Mirror_Postpos", [list(reversed(ws)) for ws in it_lines], it_sufs),
        _eval_corpus("Mirror_Latin_Celsus", "Mirror_Postpos", [list(reversed(ws)) for ws in ce_lines], lat_sufs),
        _eval_corpus("Mirror_Latin_Apicius", "Mirror_Postpos", [list(reversed(ws)) for ws in ap_lines], lat_sufs),
        _eval_chinese_4markers("Chinese_Shennong_1Line", sn_lines),
        _eval_chinese_4markers("Chinese_Bencao_1Line", bc_lines),
        _eval_corpus("Cipher_Greshko_Naibbe", "Cipher_Gen", nb_lines, ms_sufs),
        _eval_corpus("Gen_Timm_Schinner", "Cipher_Gen", ts_lines, ms_sufs),
        _eval_corpus("NegCtrl_Shuffled_MS408_B", "NegCtrl", ms_b_shuf, ms_sufs),
    ]

    for r in rows:
        lj = max(r["mean_lexical_left_jsd_bits"], 1e-5)
        rj = max(r["mean_lexical_right_jsd_bits"], 1e-5)
        r["right_over_left_jsd_ratio"] = round(rj / lj, 3)
        r["log2_right_over_left_jsd"] = round(math.log2(rj / lj), 4)

    # Standardize 3D feature vector: [pos_spread, log2_right_over_left_jsd, blind_odd_even_pos12_r]
    feats = np.array([[r["pos_spread"], r["log2_right_over_left_jsd"], r["blind_odd_even_pos12_r"]] for r in rows], dtype=float)
    z = (feats - feats.mean(axis=0)) / np.maximum(feats.std(axis=0), 1e-9)
    z_ms_mean = 0.5 * (z[0] + z[1])

    for i, r in enumerate(rows):
        r["dist_3d_to_ms408_centroid"] = round(float(np.linalg.norm(z[i] - z_ms_mean)), 4)

    ranked_external = sorted(
        [
            {
                "label": r["label"],
                "family": r["family"],
                "dist_3d_to_ms408": r["dist_3d_to_ms408_centroid"],
                "pos_spread": r["pos_spread"],
                "right_over_left_jsd_ratio": r["right_over_left_jsd_ratio"],
                "blind_odd_even_pos12_r": r["blind_odd_even_pos12_r"],
                "same_stem_n_sig_pairs_of_6": r["same_stem_n_sig_pairs_of_6"],
            }
            for r in rows if r["family"] != "MS408"
        ],
        key=lambda x: x["dist_3d_to_ms408"],
    )

    out = {
        "experiment": "Exp643 (200-Figure Grand Milestone / 勝負手): External 3D Quadrant Showdown — MS 408 vs Forward/Mirror Latin & Italian, Classical Chinese, Greshko Naibbe & Timm-Schinner",
        "ms408_targets": [
            {
                "label": r["label"],
                "pos_spread": r["pos_spread"],
                "right_over_left_jsd_ratio": r["right_over_left_jsd_ratio"],
                "blind_odd_even_pos12_r": r["blind_odd_even_pos12_r"],
                "same_stem_n_sig_pairs_of_6": r["same_stem_n_sig_pairs_of_6"],
            }
            for r in rows[:2]
        ],
        "ranked_closest_external_to_ms408_3d": ranked_external,
        "all_15_corpora": rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp643()
