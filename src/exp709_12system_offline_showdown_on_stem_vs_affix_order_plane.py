#!/usr/bin/env python3
"""
Exp709 (Core Decipherment/Origin Bet):
12-System Offline Showdown on the Newly Discovered (Affix > Stem) Order-Bit & Asymmetry Plane
=============================================================================================
Exp706 discovered that MS 408 is the ONLY tested corpus where Affix order (+0.246b) beats
Stem order (+0.160b; StemShare = 39.4% vs 75.5%-98.8% in all 5 natural languages), while
Exp704 showed MS 408's matched-N stem antisymmetry excess is +0.87% (11.8x below Latin +10.28%).

This experiment maps 12 completely offline, reproducible writing/generation systems onto the
EXACT same 4D plane:
  (1) stem_order_bits, (2) affix_order_bits, (3) stem_share_of_order_pct, (4) matched-N stem antisym excess%

12 Systems:
  - Target: MS408_All_SelFused
  - 5 Authentic Natural Languages: Latin Macer, Latin Apicius, Latin Celsus, Old Italian Dante, Mandarin Pinyin
  - 2 Official Bundled Voynich Generators: Greshko Naibbe Official, Timm-Schinner Official
  - 4 Structured Non-Prose / Cipher Systems:
      * Notation_ABC_Music_Bars (bar-structured musical pitch stems + rhythmic/ornament affixes)
      * Notation_Apothecary_SlotTable (ordered 5-slot recipe affixes wrapping real Latin stems)
      * Notation_Taxonomic_WilkinsCode (hierarchical category prefix + subcategory stem + attribute suffix)
      * Cipher_Stateful2Table_Latin (Exp700 100%-lossless stateful 2-table cipher over real Latin)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp700_700exp_milestone_dual_debiased_mechanism_showdown import make_stateful_2table_latin_cipher
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp703_stem_invariant_stateful_affix_and_inverse_stem_showdown import load_pinyin_lines
from exp704_section_stratified_peeled_stem_antisymmetry import eval_matched_n
from exp706_order_free_stem_set_vs_ordered_affix_information_test import eval_order_bits, euro_split, ms_split


def gen_abc_music_bars(n_lines: int = 1800, seed: int = 7091) -> list[list[str]]:
    """Deterministic offline ABC-style musical bar notation: [ornament/accidental] + [pitch_stem] + [duration]."""
    rng = np.random.default_rng(seed)
    pitches = ["c", "d", "e", "f", "g", "a", "b", "C", "D", "E", "F", "G", "A", "B", "cd", "de", "ef", "fg", "ga", "ab"]
    prefs = ["", "", "", "^", "_", "=", "~"]
    # Ordered rhythmic cadences across a bar (beats 1..7)
    slot_durs = [
        ["2", "3", ""],
        ["", "/", "2"],
        ["", "2", "/"],
        ["2", "", "4"],
        ["", "/", "2"],
        ["2", "3", ""],
        ["4", "6", "2"],
    ]
    lines = []
    for _ in range(n_lines):
        # Local melodic scale (4-6 active pitches per tune)
        scale = list(rng.choice(pitches, size=7, replace=False))
        ln = []
        for s in range(7):
            p = str(rng.choice(prefs))
            st = str(rng.choice(scale))
            d = str(rng.choice(slot_durs[s]))
            ln.append(f"{p}|{st}|{d}")
        lines.append(ln)
    return lines


def gen_apothecary_slottable(latin_words: list[str], n_lines: int = 1800, seed: int = 7092) -> list[list[str]]:
    """Structured medieval apothecary slot-table notation: ordered syntactic affixes wrapping Latin ingredient stems."""
    rng = np.random.default_rng(seed)
    stems = sorted({w[:-2] if len(w) > 4 else w for w in latin_words if 3 <= len(w) <= 9})
    # Zipf-like stem pool with folio-level topic clustering
    n_st = min(500, len(stems))
    stems = stems[:n_st]
    # 5 ordered slot affix frames (with seam coupling across adjacent slots)
    slot_frames = [
        [("p", "y"), ("f", "y"), ("t", "y"), ("k", "y")],
        [("qo", "dy"), ("ch", "dy"), ("sh", "dy"), ("o", "l")],
        [("qo", "edy"), ("ch", "ey"), ("o", "r"), ("", "aiin")],
        [("o", "l"), ("o", "r"), ("d", "aiin"), ("", "al")],
        [("", "m"), ("", "y"), ("o", "ry"), ("a", "m")],
    ]
    lines = []
    for i in range(n_lines):
        if i % 15 == 0:
            # New folio topic: pick 25 active stems
            active = list(rng.choice(stems, size=25, replace=False))
            weights = 1.0 / np.arange(1, 26)
            weights /= weights.sum()
        L = int(rng.choice([5, 6, 7, 8]))
        ln = []
        for j in range(L):
            sl = min(4, int(5 * j / L))
            pr, sf = slot_frames[sl][int(rng.integers(0, len(slot_frames[sl])))]
            st = str(rng.choice(active, p=weights))
            ln.append(f"{pr}|{st}|{sf}")
        lines.append(ln)
    return lines


def gen_taxonomic_wilkins(n_lines: int = 1800, seed: int = 7093) -> list[list[str]]:
    """Hierarchical taxonomic code (Wilkins/Dalgarno style): genus prefix + species stem + difference suffix."""
    rng = np.random.default_rng(seed)
    genera = ["ba", "be", "bi", "bo", "da", "de", "di", "do", "ga", "ge", "ka", "ko"]
    stems = [f"r{i:02d}" for i in range(1, 81)]
    diffs = ["l", "r", "n", "s", "m", "y", "d", "t"]
    # Ordered taxonomic progression within a line (e.g. genus -> property -> use)
    slot_g = [genera[:4], genera[2:6], genera[4:8], genera[6:10], genera[8:12]]
    slot_d = [diffs[:3], diffs[1:4], diffs[2:5], diffs[4:7], diffs[5:8]]
    lines = []
    for i in range(n_lines):
        if i % 12 == 0:
            active = list(rng.choice(stems, size=20, replace=False))
        ln = []
        for j in range(6):
            sl = min(4, int(5 * j / 6))
            pr = str(rng.choice(slot_g[sl]))
            st = str(rng.choice(active))
            sf = str(rng.choice(slot_d[sl]))
            ln.append(f"{pr}|{st}|{sf}")
        lines.append(ln)
    return lines


def pipe_split(w: str) -> tuple[str, str]:
    p, st, s = w.split("|")
    return st, f"{p or '_'}+{s or '_'}"


def run_exp709() -> dict:
    print("=== Exp709 (Core Showdown): 12-System Offline Map on (Affix > Stem) Order-Bit Plane ===")
    # 1. MS 408 Selective-ZL Fused
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = set()
    for _, toks, seps in zl_raw:
        for idx, w in enumerate(toks):
            if not (idx > 0 and seps[idx - 1] == ",") and not (idx < len(seps) and seps[idx] == ","):
                clear_zl.add(w)
    ms_lines = [selective_fuse(toks, seps, clear_zl, fuse_all=False)[0] for _, toks, seps in zl_raw]
    ms_lines = [ln for ln in ms_lines if len(ln) >= 4]

    # 2. Natural Languages
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_raw = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lines = [[w.lower() for w in ln if w.isalpha()] if isinstance(ln, list) else [w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in macer_raw]
    macer_lines = [ln for ln in macer_lines if len(ln) >= 4]
    apic_ws = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    apic_lines = [apic_ws[i:i + 8] for i in range(0, len(apic_ws) - 7, 8)]
    cels_ws = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))]
    cels_lines = [cels_ws[i:i + 8] for i in range(0, len(cels_ws) - 7, 8)]
    dante_lines = [[w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8", errors="ignore").splitlines()]
    dante_lines = [ln for ln in dante_lines if len(ln) >= 4]
    pinyin_lines = load_pinyin_lines()

    # 3. Official Bundled Generators (Naibbe & Timm-Schinner)
    naibbe_ws = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text(encoding="utf-8", errors="ignore"))]
    naibbe_lines = [naibbe_ws[i:i + 8] for i in range(0, len(naibbe_ws) - 7, 8)]
    ts_lines = [[w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in (ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text(encoding="utf-8", errors="ignore").splitlines()]
    ts_lines = [ln for ln in ts_lines if len(ln) >= 4]

    # 4. Structured Non-Prose Notations & Stateful Cipher
    abc_lines = gen_abc_music_bars(1800, seed=7091)
    slot_lines = gen_apothecary_slottable(apic_ws, 1800, seed=7092)
    wilk_lines = gen_taxonomic_wilkins(1800, seed=7093)
    c_2tab, _ = make_stateful_2table_latin_cipher(macer_lines, mode="letter_table", seed=7094)

    specs = [
        ("MS408_All_SelFused", ms_lines, ms_split),
        ("Latin_Macer_1Line", macer_lines, euro_split),
        ("Latin_Apicius", apic_lines, euro_split),
        ("Latin_Celsus", cels_lines, euro_split),
        ("OldItalian_Dante", dante_lines, euro_split),
        ("Mandarin_Pinyin", pinyin_lines, lambda w: (w[:-1] if len(w) > 1 else w, w[-1])),
        ("Greshko_Naibbe_Official", naibbe_lines, ms_split),
        ("TimmSchinner_Official", ts_lines, ms_split),
        ("Notation_ABC_Music_Bars", abc_lines, pipe_split),
        ("Notation_Apothecary_SlotTable", slot_lines, pipe_split),
        ("Notation_Taxonomic_WilkinsCode", wilk_lines, pipe_split),
        ("Cipher_Stateful2Table_Latin", c_2tab, euro_split),
    ]

    rows = []
    for idx, (nm, lns, sp) in enumerate(specs):
        ob = eval_order_bits(nm, lns, sp, n_shuf=10, seed=70900 + idx * 10)
        st_lns = [[sp(w)[0] for w in ln] for ln in lns]
        mn = eval_matched_n(st_lns, target_n=2000, n_boot=25, seed=70950 + idx)
        rows.append({
            "name": nm,
            "stem_order_bits": ob["stem_order_bits"],
            "affix_order_bits": ob["affix_order_bits"],
            "stem_share_pct": ob["stem_share_of_order_pct"],
            "matched_stem_antisym_exc_pct": mn["excess_above_shuffle_pct"],
        })

    # Standardized 4D Euclidean distance to MS408_All_SelFused
    fkeys = ["stem_order_bits", "affix_order_bits", "stem_share_pct", "matched_stem_antisym_exc_pct"]
    mat = np.array([[r[k] for k in fkeys] for r in rows], dtype=float)
    sds = mat.std(axis=0)
    sds[sds < 1e-9] = 1.0
    zmat = (mat - mat.mean(axis=0)) / sds
    for idx, r in enumerate(rows):
        r["dist_4d_to_ms408"] = round(float(np.linalg.norm(zmat[0] - zmat[idx])), 3)

    ranked = sorted(rows[1:], key=lambda x: x["dist_4d_to_ms408"])
    for r in [rows[0]] + ranked:
        print(
            f"  {r['name']:32s}: St={r['stem_order_bits']:+.3f}b Af={r['affix_order_bits']:+.3f}b "
            f"Share={r['stem_share_pct']:5.1f}% AntiExc={r['matched_stem_antisym_exc_pct']:+6.2f}% | d4D={r['dist_4d_to_ms408']:.3f}"
        )

    out = {
        "experiment": "Exp709_12System_Offline_Showdown_on_Stem_vs_Affix_Order_Plane",
        "target_ms408": rows[0],
        "ranked_closest_to_ms408": ranked,
        "summary": {
            "rank1_closest": ranked[0]["name"],
            "rank1_d4d": ranked[0]["dist_4d_to_ms408"],
            "rank2_closest": ranked[1]["name"],
            "rank2_d4d": ranked[1]["dist_4d_to_ms408"],
            "rank3_closest": ranked[2]["name"],
            "rank3_d4d": ranked[2]["dist_4d_to_ms408"],
            "closest_natural_lang_d4d": min(r["dist_4d_to_ms408"] for r in ranked if r["name"].startswith(("Latin_", "OldItalian_", "Mandarin_"))),
            "naibbe_d4d": next(r["dist_4d_to_ms408"] for r in ranked if r["name"] == "Greshko_Naibbe_Official"),
            "timm_schinner_d4d": next(r["dist_4d_to_ms408"] for r in ranked if r["name"] == "TimmSchinner_Official"),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp709_12system_offline_showdown_on_stem_vs_affix_order_plane.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp709()
