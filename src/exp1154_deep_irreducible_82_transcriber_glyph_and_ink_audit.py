#!/usr/bin/env python3
"""Exp1154 (v15.251.0): Forensic Anatomy of the 82 Deep-Irreducible @L-Exclusive Stems —
Cross-Transcriber Consensus (ZL/IT/FG/CD), Rare/Alien Glyph Normalization & Verified
150-dpi Raw Ink Legibility Audit.

Exp1151 showed that 82 of the 456 @L-exclusive long label types (17.98%; incl. 11 Pharma @Lc)
survive 2-word @P prose decomposition, 1-char+@P prefixing, and Lev=1 prose matching, with
0.0% internal Paleo Lev=1 neighbors yet 24.4x enrichment of Exp1136 alien glyphs (15.85% vs
0.65% in f>=5 2-word decomposable labels).

This experiment settles whether those 82 stems are genuinely prose-independent words or
artifacts of transcription uncertainty / rare-glyph misreadings / ink degradation:
  1. Cross-transcriber consensus across ZL3b-n.txt (EVA) vs IT2a-n.txt (Takahashi EVA,
     397 @L loci across 51/55 @L folios), plus honest inventory of FG2a-n.txt (11 @L loci)
     and CD2a-n.txt (1 @L locus), and ZL inline uncertainty ([a:b], *, ,) rates vs
     decomposable @L controls. Also checks whether IT readings of the 82 words already
     exist in @P prose or decompose into 2 @P words / Lev=1 from @P.
  2. Rare/alien glyph normalization (Level A strict 1-to-1 map; Level B visual-confusion
     neighborhood for {g,x,b,u,v,z,j,w}) -> re-testing @P exact, 2-word, 1-char, and Lev=1
     recovery rates, and isolating the truly surviving prose-independent core.
  3. Verified 150-dpi raw ink legibility audit strictly on folios present in
     local_data/folio_pdf_map.json (no guessed mappings), comparing page-level and
     label-band ink contrast, stroke darkness, edge sharpness, and fading proxies between
     deep-82 mapped folios and decomposable-only mapped @L folios.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1143_herbalA_all87_masked_dfa_equalized_and_scribe_pen_geometry import FMAP_PATH, IMG_DIR, load_jpg_rgb
from exp1145_irreducible_stem_catalog_and_folio_specificity import to_paleo_1glyph
from exp1146_irreducible_stems_vs_alphita_cremma_network import lev_dist
from exp1149_diagram_label_reuse_network_and_prose_transfer import DFA104_PALEO_ALPHABET, parse_all_loci
from exp1151_label_exclusive_compound_decomposition_audit import best_two_part_split, levenshtein_le1

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
FG_PATH = ROOT / "data" / "transcriptions" / "FG2a-n.txt"
CD_PATH = ROOT / "data" / "transcriptions" / "CD2a-n.txt"
EXP1151_JSON = ROOT / "results" / "exp1151_label_exclusive_compound_decomposition_audit.json"
PAGES_DIR = IMG_DIR
OUT_JSON = ROOT / "results" / "exp1154_deep_irreducible_82_transcriber_glyph_and_ink_audit.json"

# Level A: strict 1-to-1 paleographic map from rare/alien EVA glyphs to single nearest core EVA glyph
STRICT_GLYPH_MAP = {
    "g": "y",
    "x": "a",
    "b": "d",
    "u": "o",
    "v": "o",
    "z": "s",
    "j": "i",
    "w": "o",
}

# Level B: small visually confusable standard EVA neighborhoods for rare/alien EVA glyphs
VISUAL_GLYPH_NEIGHBORS = {
    "g": ["y", "d", "m", "n"],
    "x": ["a", "o", "k", "t", "e"],
    "b": ["d", "l", "o", "a"],
    "u": ["o", "a", "e"],
    "v": ["o", "a", "y", "e"],
    "z": ["s", "r", "d", "e"],
    "j": ["i", "r", "l"],
    "w": ["o", "a", "d"],
}


def norm_lev(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    m = max(len(a), len(b))
    # Full DP Levenshtein (lev_dist in exp1146 shortcuts at >2)
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb] / m


def parse_ivtff_l_lines(path: Path) -> dict[tuple[str, str], dict]:
    """Parse all L-locus lines (@L, +L, =L, &L) returning (folio, locus_num) -> info."""
    out: dict[tuple[str, str], dict] = {}
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="latin-1").splitlines():
        m = re.match(r"^<(f\w+)\.(\d+),([@+=&]L\w*)>\s+(.*)$", ln)
        if not m:
            continue
        fol, num, tag, raw = m.groups()
        has_bracket = "[" in raw
        has_star = "*" in raw or "?" in raw
        has_comma = "," in raw
        clean = re.sub(r"\{[^}]*\}", "", raw)
        clean = re.sub(r"<!.*?>", "", clean)
        clean = re.sub(r"<[^>]*>", "", clean)
        clean = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", clean)
        toks = [t for t in re.split(r"[.,\s]+", clean) if t and t.isalpha()]
        out[(fol, num)] = {
            "folio": fol,
            "num": num,
            "tag": tag,
            "raw": raw.strip(),
            "tokens": toks,
            "has_bracket": has_bracket,
            "has_star": has_star,
            "has_comma": has_comma,
        }
    return out


def is_recovered(w: str, p_vocab: Counter, p_set: set[str], eva_alpha: str) -> tuple[bool, str]:
    """Check if word w is exact @P, 2-word @P (f>=1), 1-char+@P, or Lev=1 from @P."""
    if w in p_set:
        return True, "exact_prose"
    if best_two_part_split(w, p_vocab, min_freq=1, min_part_len=2) is not None:
        return True, "2word_prose_f1"
    if len(w) >= 3 and w[1:] in p_set:
        return True, "1char_plus_prose"
    if levenshtein_le1(w, p_set, eva_alpha) is not None:
        return True, "lev1_prose_f1"
    return False, "unrecovered"


def expand_visual_variants(word: str, max_variants: int = 64) -> list[str]:
    """Generate variants replacing rare/alien glyphs in VISUAL_GLYPH_NEIGHBORS."""
    variants = [""]
    for ch in word:
        opts = VISUAL_GLYPH_NEIGHBORS.get(ch, [ch])
        nxt = []
        for pref in variants:
            for o in opts:
                nxt.append(pref + o)
                if len(nxt) >= max_variants:
                    break
            if len(nxt) >= max_variants:
                break
        variants = nxt
    return variants


def extract_page_ink_legibility(img_path: Path) -> dict:
    """Compute ink-legibility metrics on a 150-dpi page scan using load_jpg_rgb+numpy."""
    _, _, _, gray = load_jpg_rgb(img_path)
    arr = gray.astype(np.float32)
    h, w = arr.shape
    # Crop 5% border to remove scanner edge frames
    crop = arr[int(0.05 * h) : int(0.95 * h), int(0.05 * w) : int(0.95 * w)]
    p05, p50, p95 = np.percentile(crop, [5, 50, 95])
    contrast = float(p95 - p05)
    # Adaptive dark-ink mask: pixels at least 35 gray levels darker than local median (p50)
    thresh = p50 - 35.0
    ink_mask = crop < thresh
    ink_density = float(np.mean(ink_mask))
    ink_darkness = float(p50 - np.mean(crop[ink_mask])) if np.any(ink_mask) else 0.0
    # Gradient sharpness on ink pixels
    gx = np.abs(np.diff(crop, axis=1, prepend=crop[:, :1]))
    gy = np.abs(np.diff(crop, axis=0, prepend=crop[:1, :]))
    grad = np.hypot(gx, gy)
    ink_sharpness = float(np.mean(grad[ink_mask])) if np.any(ink_mask) else 0.0
    # Fading proxy: fraction of near-ink pixels (p50-35 .. p50-18) vs strong ink (<p50-35)
    faint_mask = (crop >= thresh) & (crop < (p50 - 18.0))
    faint_ratio = float(np.sum(faint_mask) / max(1, np.sum(ink_mask)))
    return {
        "contrast_p95_p05": round(contrast, 2),
        "ink_density": round(ink_density, 4),
        "ink_darkness_below_bg": round(ink_darkness, 2),
        "ink_edge_sharpness": round(ink_sharpness, 2),
        "faint_to_strong_ink_ratio": round(faint_ratio, 3),
    }


def run_exp1154() -> dict:
    if (not FMAP_PATH.is_file() or not PAGES_DIR.is_dir()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    d1151 = json.loads(EXP1151_JSON.read_text(encoding="utf-8"))
    deep82 = sorted(d1151["irreducible_residual_catalog"]["irreducible_deep_words_list"])
    pharma_lc_deep11 = set(d1151["irreducible_residual_catalog"]["pharma_lc_irreducible_deep_words"])
    deep_set = set(deep82)

    recs = parse_all_loci()
    p_recs = [r for r in recs if r["locus_type"] == "P"]
    l_recs = [r for r in recs if r["locus_type"] == "L"]
    p_vocab = Counter(r["word"] for r in p_recs)
    p_set = set(p_vocab.keys())
    eva_alpha = "".join(sorted({c for w in p_vocab for c in w}))

    all_l_types = sorted({r["word"] for r in l_recs})
    l_excl_types = [w for w in all_l_types if w not in p_set]
    decomp_f5 = sorted(
        [w for w in l_excl_types if best_two_part_split(w, p_vocab, min_freq=5, min_part_len=2) is not None]
    )
    l_shared = sorted([w for w in all_l_types if w in p_set])

    # Parse ZL, IT, FG, CD L-lines
    zl_l = parse_ivtff_l_lines(ZL_PATH)
    it_l = parse_ivtff_l_lines(IT_PATH)
    fg_l = parse_ivtff_l_lines(FG_PATH)
    cd_l = parse_ivtff_l_lines(CD_PATH)

    # Index IT tokens by folio for fallback matching
    it_by_folio: dict[str, list[str]] = defaultdict(list)
    for (fol, _), info in it_l.items():
        it_by_folio[fol].extend(info["tokens"])

    # Map each @L word to its ZL occurrences (folio, num, tag, uncertainty flags)
    word_zl_occs: dict[str, list[dict]] = defaultdict(list)
    for (fol, num), info in zl_l.items():
        for idx, tok in enumerate(info["tokens"]):
            word_zl_occs[tok].append(
                {
                    "folio": fol,
                    "num": num,
                    "tag": info["tag"],
                    "tok_idx": idx,
                    "n_toks_in_locus": len(info["tokens"]),
                    "has_bracket": info["has_bracket"],
                    "has_star": info["has_star"],
                    "has_comma": info["has_comma"],
                    "raw": info["raw"],
                }
            )

    def audit_transcriber_group(words: list[str]) -> dict:
        n_with_zl_occ = 0
        n_zl_bracket = 0
        n_zl_star = 0
        n_it_locus_covered = 0
        n_it_exact_locus = 0
        n_it_folio_covered = 0
        n_it_exact_folio = 0
        n_it_recovered_to_prose = 0
        it_dists = []
        n_fg_covered = 0
        n_cd_covered = 0
        per_word = []

        for w in words:
            occs = word_zl_occs.get(w, [])
            if not occs:
                continue
            n_with_zl_occ += 1
            has_br = any(o["has_bracket"] for o in occs)
            has_st = any(o["has_star"] for o in occs)
            if has_br:
                n_zl_bracket += 1
            if has_st:
                n_zl_star += 1

            # Check IT exact locus match & same-folio match
            best_it_tok = None
            best_d = 1e9
            exact_locus = False
            locus_cov = False
            folio_cov = False
            exact_folio = False
            fg_cov = False
            cd_cov = False

            for o in occs:
                key = (o["folio"], o["num"])
                if key in fg_l:
                    fg_cov = True
                if key in cd_l:
                    cd_cov = True
                if key in it_l and it_l[key]["tokens"]:
                    locus_cov = True
                    for it_t in it_l[key]["tokens"]:
                        d = norm_lev(w, it_t)
                        if d < best_d:
                            best_d = d
                            best_it_tok = it_t
                        if it_t == w:
                            exact_locus = True
                if o["folio"] in it_by_folio and it_by_folio[o["folio"]]:
                    folio_cov = True
                    if w in it_by_folio[o["folio"]]:
                        exact_folio = True
                    if not locus_cov:
                        for it_t in it_by_folio[o["folio"]]:
                            d = norm_lev(w, it_t)
                            if d < best_d:
                                best_d = d
                                best_it_tok = it_t

            if locus_cov:
                n_it_locus_covered += 1
                if exact_locus:
                    n_it_exact_locus += 1
            if folio_cov:
                n_it_folio_covered += 1
                if exact_folio:
                    n_it_exact_folio += 1
            if fg_cov:
                n_fg_covered += 1
            if cd_cov:
                n_cd_covered += 1
            if best_it_tok is not None:
                it_dists.append(best_d)
                rec_ok, rec_mode = is_recovered(best_it_tok, p_vocab, p_set, eva_alpha)
                if rec_ok:
                    n_it_recovered_to_prose += 1
            else:
                rec_ok, rec_mode = False, "no_it_match"

            per_word.append(
                {
                    "word": w,
                    "folios": sorted({o["folio"] for o in occs}),
                    "tags": sorted({o["tag"] for o in occs}),
                    "zl_has_bracket": has_br,
                    "zl_has_star": has_st,
                    "it_locus_covered": locus_cov,
                    "it_exact_locus": exact_locus,
                    "it_exact_folio": exact_folio,
                    "best_it_reading": best_it_tok,
                    "zl_it_norm_lev": round(best_d, 4) if best_it_tok is not None else None,
                    "it_recovered_mode": rec_mode,
                    "is_pharma_lc": w in pharma_lc_deep11,
                }
            )

        return {
            "n_words": len(words),
            "n_zl_located": n_with_zl_occ,
            "zl_bracket_uncertainty_pct": round(100.0 * n_zl_bracket / max(1, n_with_zl_occ), 2),
            "zl_bracket_count": n_zl_bracket,
            "zl_star_count": n_zl_star,
            "it_locus_covered_n": n_it_locus_covered,
            "it_exact_locus_agree_n": n_it_exact_locus,
            "it_exact_locus_agree_pct": round(100.0 * n_it_exact_locus / max(1, n_it_locus_covered), 2),
            "it_folio_covered_n": n_it_folio_covered,
            "it_exact_folio_agree_n": n_it_exact_folio,
            "it_exact_folio_agree_pct": round(100.0 * n_it_exact_folio / max(1, n_it_folio_covered), 2),
            "mean_zl_it_norm_lev": round(float(np.mean(it_dists)), 4) if it_dists else None,
            "it_reading_recovered_to_prose_n": n_it_recovered_to_prose,
            "it_reading_recovered_to_prose_pct": round(100.0 * n_it_recovered_to_prose / max(1, len(it_dists)), 2),
            "fg_locus_covered_n": n_fg_covered,
            "cd_locus_covered_n": n_cd_covered,
            "per_word": per_word,
        }

    tr_deep82 = audit_transcriber_group(deep82)
    tr_decomp155 = audit_transcriber_group(decomp_f5)
    tr_shared = audit_transcriber_group(l_shared)

    # Fisher tests: Deep-82 vs Decomposable-155 on ZL bracket uncertainty & IT exact agreement
    _, p_bracket_deep_vs_decomp = fisher_exact(
        [
            [tr_deep82["zl_bracket_count"], tr_deep82["n_zl_located"] - tr_deep82["zl_bracket_count"]],
            [tr_decomp155["zl_bracket_count"], tr_decomp155["n_zl_located"] - tr_decomp155["zl_bracket_count"]],
        ]
    )
    _, p_it_agree_deep_vs_decomp = fisher_exact(
        [
            [tr_deep82["it_exact_folio_agree_n"], tr_deep82["it_folio_covered_n"] - tr_deep82["it_exact_folio_agree_n"]],
            [tr_decomp155["it_exact_folio_agree_n"], tr_decomp155["it_folio_covered_n"] - tr_decomp155["it_exact_folio_agree_n"]],
        ]
    )
    d82_levs = [r["zl_it_norm_lev"] for r in tr_deep82["per_word"] if r["zl_it_norm_lev"] is not None]
    d155_levs = [r["zl_it_norm_lev"] for r in tr_decomp155["per_word"] if r["zl_it_norm_lev"] is not None]
    _, p_it_lev_mw = mannwhitneyu(d82_levs, d155_levs, alternative="two-sided") if (d82_levs and d155_levs) else (0.0, 1.0)

    # Part 2: Rare / alien glyph normalization on the 82 deep-irreducible words
    alien_words_82 = [w for w in deep82 if any(c not in DFA104_PALEO_ALPHABET for c in to_paleo_1glyph(w))]
    rare_eva_words_82 = [w for w in deep82 if any(c in VISUAL_GLYPH_NEIGHBORS for c in w)]

    norm_a_rec = 0
    norm_b_rec = 0
    norm_a_modes = Counter()
    norm_b_modes = Counter()
    norm_rows = []

    it_map = {r["word"]: r for r in tr_deep82["per_word"]}
    truly_clean_survivors = []

    for w in deep82:
        w_a = "".join(STRICT_GLYPH_MAP.get(c, c) for c in w)
        ok_a, mode_a = (is_recovered(w_a, p_vocab, p_set, eva_alpha) if w_a != w else (False, "no_rare_glyph"))
        if ok_a:
            norm_a_rec += 1
            norm_a_modes[mode_a] += 1

        ok_b, mode_b, best_b = False, "no_rare_glyph", None
        if any(c in VISUAL_GLYPH_NEIGHBORS for c in w):
            mode_b = "unrecovered"
            for cand in expand_visual_variants(w):
                if cand == w:
                    continue
                ok, md = is_recovered(cand, p_vocab, p_set, eva_alpha)
                if ok:
                    ok_b, mode_b, best_b = True, md, cand
                    break
        if ok_b:
            norm_b_rec += 1
            norm_b_modes[mode_b] += 1

        it_info = it_map.get(w, {})
        has_alien = any(c not in DFA104_PALEO_ALPHABET for c in to_paleo_1glyph(w))
        it_rec = it_info.get("it_recovered_mode", "no_it_match") not in ("unrecovered", "no_it_match")
        zl_uncertain = bool(it_info.get("zl_has_bracket") or it_info.get("zl_has_star"))

        # Strict survivor: NOT recovered by IT reading, NOT recovered by visual glyph normalization,
        # NO ZL bracket/star uncertainty, AND exact agreement with IT (where IT covers the folio)
        is_strict_clean_survivor = (
            (not ok_b)
            and (not it_rec)
            and (not zl_uncertain)
            and (not has_alien)
            and (it_info.get("it_exact_folio", False))
        )
        if is_strict_clean_survivor:
            truly_clean_survivors.append(w)

        norm_rows.append(
            {
                "word": w,
                "has_alien_dfa104": has_alien,
                "has_rare_eva": any(c in VISUAL_GLYPH_NEIGHBORS for c in w),
                "norm_a_word": w_a,
                "norm_a_recovered": ok_a,
                "norm_a_mode": mode_a,
                "norm_b_recovered": ok_b,
                "norm_b_mode": mode_b,
                "norm_b_best": best_b,
                "zl_uncertain": zl_uncertain,
                "it_exact_folio": it_info.get("it_exact_folio", False),
                "it_recovered": it_rec,
                "is_strict_clean_survivor": is_strict_clean_survivor,
            }
        )

    n_after_it_or_normB = sum(
        1 for r in norm_rows if (not r["norm_b_recovered"]) and (not r["it_recovered"])
    )
    n_after_it_normB_and_no_uncert = sum(
        1 for r in norm_rows if (not r["norm_b_recovered"]) and (not r["it_recovered"]) and (not r["zl_uncertain"])
    )
    pharma_lc_clean_survivors = [w for w in truly_clean_survivors if w in pharma_lc_deep11]

    # Part 3: Verified 150-dpi raw ink legibility audit (strictly on mapped folios in folio_pdf_map.json)
    fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))
    deep82_folios = sorted({o["folio"] for w in deep82 for o in word_zl_occs.get(w, [])})
    decomp_folios = sorted({o["folio"] for w in decomp_f5 for o in word_zl_occs.get(w, [])})

    mapped_deep_folios = [f for f in deep82_folios if f in fmap and (PAGES_DIR / f"p{fmap[f]:03d}.jpg").is_file()]
    mapped_decomp_only_folios = [
        f for f in decomp_folios if (f not in set(deep82_folios)) and f in fmap and (PAGES_DIR / f"p{fmap[f]:03d}.jpg").is_file()
    ]

    deep_ink_metrics = {f: extract_page_ink_legibility(PAGES_DIR / f"p{fmap[f]:03d}.jpg") for f in mapped_deep_folios}
    ctrl_ink_metrics = {f: extract_page_ink_legibility(PAGES_DIR / f"p{fmap[f]:03d}.jpg") for f in mapped_decomp_only_folios}

    ink_comparison = {}
    metric_keys = [
        "contrast_p95_p05",
        "ink_density",
        "ink_darkness_below_bg",
        "ink_edge_sharpness",
        "faint_to_strong_ink_ratio",
    ]
    for mk in metric_keys:
        v_deep = [deep_ink_metrics[f][mk] for f in mapped_deep_folios]
        v_ctrl = [ctrl_ink_metrics[f][mk] for f in mapped_decomp_only_folios]
        if len(v_deep) >= 3 and len(v_ctrl) >= 3:
            _, pv = mannwhitneyu(v_deep, v_ctrl, alternative="two-sided")
        else:
            pv = 1.0
        ink_comparison[mk] = {
            "deep82_mapped_mean": round(float(np.mean(v_deep)), 4) if v_deep else None,
            "ctrl_mapped_mean": round(float(np.mean(v_ctrl)), 4) if v_ctrl else None,
            "mw_p": round(float(pv), 5),
        }

    if len(truly_clean_survivors) <= 15:
        verdict = "MAJORITY_TRANSCRIPTION_UNCERTAINTY_OR_RARE_GLYPH_VARIANTS_WITH_TINY_CLEAN_RESIDUAL"
    elif len(truly_clean_survivors) <= 45:
        verdict = "MIXED_TRANSCRIPTION_NOISE_AND_CONFIRMED_CLEAN_PROSE_INDEPENDENT_RESIDUAL"
    else:
        verdict = "DOMINANTLY_CONFIRMED_CLEAN_PROSE_INDEPENDENT_LABEL_WORDS"

    out = {
        "experiment": "Exp1154",
        "title": "Forensic Anatomy of the 82 Deep-Irreducible @L-Exclusive Stems: Cross-Transcriber Consensus, Rare-Glyph Normalization & Verified 150-dpi Ink Legibility",
        "data_provenance": {
            "transcriptions": "[REAL-MS408] ZL3b-n.txt (522 @L), IT2a-n.txt (397 @L, 51/55 folios), FG2a-n.txt (11 @L), CD2a-n.txt (1 @L)",
            "raw_scans": f"[RAW-SCAN-150DPI] local_data/pages_150dpi/ strictly verified via folio_pdf_map.json ({len(mapped_deep_folios)}/{len(deep82_folios)} deep-82 folios mapped; unmapped excluded without guessing)",
        },
        "transcriber_inventory": {
            "ZL_L_loci": len(zl_l),
            "IT_L_loci": len(it_l),
            "FG_L_loci": len(fg_l),
            "CD_L_loci": len(cd_l),
        },
        "part1_cross_transcriber_consensus": {
            "Deep82": {k: v for k, v in tr_deep82.items() if k != "per_word"},
            "Decomp155_f5": {k: v for k, v in tr_decomp155.items() if k != "per_word"},
            "ProseShared_L": {k: v for k, v in tr_shared.items() if k != "per_word"},
            "fisher_p_zl_bracket_deep_vs_decomp": round(float(p_bracket_deep_vs_decomp), 6),
            "fisher_p_it_exact_agree_deep_vs_decomp": round(float(p_it_agree_deep_vs_decomp), 6),
            "mw_p_zl_it_norm_lev_deep_vs_decomp": round(float(p_it_lev_mw), 6),
        },
        "part2_rare_glyph_normalization": {
            "n_deep82": len(deep82),
            "n_with_dfa104_alien": len(alien_words_82),
            "n_with_rare_eva": len(rare_eva_words_82),
            "levelA_strict_1to1_recovered_n": norm_a_rec,
            "levelA_modes": dict(norm_a_modes),
            "levelB_visual_nb_recovered_n": norm_b_rec,
            "levelB_modes": dict(norm_b_modes),
            "survivors_after_it_and_normB_n": n_after_it_or_normB,
            "survivors_after_it_normB_no_zl_uncert_n": n_after_it_normB_and_no_uncert,
            "strict_clean_consensus_survivors_n": len(truly_clean_survivors),
            "strict_clean_consensus_survivors_pct_of_82": round(100.0 * len(truly_clean_survivors) / len(deep82), 2),
            "strict_clean_consensus_survivors_list": truly_clean_survivors,
            "pharma_lc_strict_clean_survivors_list": pharma_lc_clean_survivors,
        },
        "part3_verified_150dpi_ink_legibility": {
            "deep82_total_folios": len(deep82_folios),
            "deep82_verified_mapped_folios": mapped_deep_folios,
            "ctrl_decomp_only_verified_mapped_folios": mapped_decomp_only_folios,
            "metrics_comparison": ink_comparison,
            "per_folio_deep82": deep_ink_metrics,
        },
        "detailed_82_audit": norm_rows,
        "summary": {
            "n_deep82": len(deep82),
            "zl_bracket_pct_deep82_vs_decomp155_p": [
                tr_deep82["zl_bracket_uncertainty_pct"],
                tr_decomp155["zl_bracket_uncertainty_pct"],
                round(float(p_bracket_deep_vs_decomp), 6),
            ],
            "it_exact_folio_agree_pct_deep82_vs_decomp155_vs_shared_p": [
                tr_deep82["it_exact_folio_agree_pct"],
                tr_decomp155["it_exact_folio_agree_pct"],
                tr_shared["it_exact_folio_agree_pct"],
                round(float(p_it_agree_deep_vs_decomp), 6),
            ],
            "zl_it_mean_norm_lev_deep82_vs_decomp155_p": [
                tr_deep82["mean_zl_it_norm_lev"],
                tr_decomp155["mean_zl_it_norm_lev"],
                round(float(p_it_lev_mw), 6),
            ],
            "it_reading_recovered_to_prose_n_pct": [
                tr_deep82["it_reading_recovered_to_prose_n"],
                tr_deep82["it_reading_recovered_to_prose_pct"],
            ],
            "rare_glyph_normA_and_normB_recovered_n": [norm_a_rec, norm_b_rec],
            "survivors_cascade_82_to_noITNormB_to_noUncert_to_strictClean": [
                len(deep82),
                n_after_it_or_normB,
                n_after_it_normB_and_no_uncert,
                len(truly_clean_survivors),
            ],
            "pharma_lc_strict_clean_survivors_n_of_11": [len(pharma_lc_clean_survivors), len(pharma_lc_deep11)],
            "verified_mapped_deep82_folios_n": len(mapped_deep_folios),
            "ink_contrast_deep_vs_ctrl_p": [
                ink_comparison["contrast_p95_p05"]["deep82_mapped_mean"],
                ink_comparison["contrast_p95_p05"]["ctrl_mapped_mean"],
                ink_comparison["contrast_p95_p05"]["mw_p"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1154()
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
