#!/usr/bin/env python3
"""
Exp1120: Multilingual Direct Comparison of the Core vs Hapax Length-Matched h2 Cliff
(W=10,291 Unified Window) + Direct Origin Anatomy of MS 408 Q20's 837 Novel Hapax 3-Grams.

Part 1 — Natural-Language Core (f>=5) vs Hapax (f=1) h2 Cliff Benchmark (W=10,291):
  - Evaluates MS 408 Stars Q20 (N=10,291) alongside ALL major real historical corpora in
    local_data/corpora_full/ with >=10,291 tokens (Medieval Latin, Celsus Latin, Old Italian,
    German, Finnish, Turkish, Ancient Greek, Old Slavonic, Gothic, Hebrew, Persian, Classical
    Chinese, Bencao Gangmu, and Bencao Pinyin) using the EXACT Exp1115 3-factor analyzer:
      * h2_all, h2_core_self, h2_hapax_self, Raw Gap = Hapax - Core
      * Length-Matched Core h2, Length-Matched Hapax h2, LM Gap = LM_Hapax - LM_Core
      * Global-Model Surprisal Core vs Hapax (ZERO sample-size bias!) & Global Surprisal Gap
      * Core 3-gram Closure %, 100%-Closed Hapax %, Novel Hapax 3-gram count, PosAll (S/M/E).

Part 2 — Origin Anatomy of MS 408 Q20's 837 Novel Character 3-Grams:
  - Parses data/ZL3b-n.txt directly at the raw IVTFF token level for Stars Q20 11 complete leaves
    (exact 10,291 tokens matching Exp1115's exclude_uncertain=True) while tagging every token for:
      (a) Boundary / Decorative position: P0 (paragraph-initial line), W0 (line-initial), Wlast (line-final)
      (b) Reading / Split Ambiguity: raw '[x:y]' alternative reading OR adjacent to narrow/uncertain space ','
      (c) Pure Mid-Line Clean: non-P0, 0 < pos < line_len - 1, ZERO '[x:y]', ZERO adjacent ','
  - Traces the exact provenance of all 2,042 Hapax types and all 837 novel character 3-grams,
    and re-measures Core vs Hapax h2 and the Two-Tier Cliff on Pure Mid-Line Clean tokens alone!

Zero historical plaintext words are claimed.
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

from ivtff_parser import parse_ivtff, classify_locus
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import parse_conllu, parse_xml_latin, parse_zh_text
from exp1115_ms408_hapax_h2_pinning_3factor_anatomy import analyze_3factor_h2_anatomy, _calc_h2_words
from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import load_pinyin_map

CORP_DIR = ROOT / "local_data" / "corpora_full"
OUT_JSON = ROOT / "results" / "exp1120_multilingual_core_hapax_cliff_and_q20_novel_trigram_origins.json"


def _parse_q20_with_raw_provenance(ivtff_path: Path) -> list[dict]:
    """
    Parse Stars Q20 11 complete leaves (@P lines) matching parse_ivtff(exclude_uncertain=True)
    while recording exact raw IVTFF provenance flags for every token:
      - is_p0_line: paragraph-start line
      - is_w0: first word of line
      - is_wlast: last word of line
      - has_alt_bracket: raw token contained '[x:y]' alternative reading
      - has_narrow_comma: raw token was immediately preceded or followed by ',' (narrow/uncertain space)
    """
    complete_11 = {"f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"}
    folio_re = re.compile(r"^<(f\d+[rv]\d?)>\s*(?:<!(.*?)>)?")
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")

    cur_meta = {"I": "?", "L": "?", "H": "?", "Q": "?"}
    folio_meta = {}
    records = []

    with ivtff_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            m_fol = folio_re.match(line)
            if m_fol and not line_re.match(line):
                fol = m_fol.group(1)
                meta_str = m_fol.group(2) or ""
                meta = {"I": "?", "L": "?", "H": "?", "Q": "?"}
                for k, v in re.findall(r"\$([A-Z])=([^\s>]+)", meta_str):
                    meta[k] = v
                cur_meta = meta
                folio_meta[fol] = dict(meta)
                continue
            m_line = line_re.match(line)
            if not m_line:
                continue
            fol, lid, ltag, body = m_line.groups()
            meta = folio_meta.get(fol, cur_meta)
            lclass, ltag_start = classify_locus(ltag)
            if lclass != "P":
                continue
            if not (meta.get("I") == "S" and meta.get("Q") == "T" and fol[:-1] in complete_11):
                continue

            is_pstart = ("<%>" in body) or ltag_start
            # Strip comments & XML-like tags, keep delimiters '.' and ','
            s = re.sub(r"<!.*?>", "", body)
            s = re.sub(r"<[^>]*>", " ", s)
            s = re.sub(r"@\d+;", "?", s)
            s = s.replace("{", "").replace("}", "").replace("'", "")

            # Split while keeping delimiters to detect adjacent narrow space ','
            chunks = re.split(r"([.,\s]+)", s.strip())
            raw_toks = []
            for idx_c in range(0, len(chunks), 2):
                tok_raw = chunks[idx_c]
                if not tok_raw:
                    continue
                prev_sep = chunks[idx_c - 1] if idx_c > 0 else ""
                next_sep = chunks[idx_c + 1] if idx_c + 1 < len(chunks) else ""
                has_comma = ("," in prev_sep) or ("," in next_sep)
                has_bracket = ("[" in tok_raw and ":" in tok_raw)
                resolved = re.sub(r"\[([^\]]+)\]", lambda m: m.group(1).split(":")[0], tok_raw)
                cleaned = re.sub(r"[^a-zA-Z?]", "", resolved).lower()
                if not cleaned or cleaned == "?":
                    continue
                if "?" in cleaned:
                    # exclude_uncertain=True drops '?' tokens (identical to Exp1115)
                    continue
                if not re.match(r"^[a-z]+$", cleaned):
                    continue
                raw_toks.append((cleaned, has_bracket, has_comma))

            if not raw_toks:
                continue
            n_ln = len(raw_toks)
            for pos, (w, hb, hc) in enumerate(raw_toks):
                is_w0 = (pos == 0)
                is_wlast = (pos == n_ln - 1)
                is_bound = bool(is_pstart or is_w0 or is_wlast)
                is_ambig = bool(hb or hc)
                is_clean_mid = bool((not is_bound) and (not is_ambig))
                records.append({
                    "word": w,
                    "folio": fol,
                    "line_id": lid,
                    "is_p0_line": is_pstart,
                    "is_w0": is_w0,
                    "is_wlast": is_wlast,
                    "is_boundary": is_bound,
                    "has_alt_bracket": hb,
                    "has_narrow_comma": hc,
                    "is_ambiguous": is_ambig,
                    "is_pure_clean_midline": is_clean_mid,
                })
    return records


def run_exp1120() -> dict:
    print("=== Exp1120: Multilingual Core vs Hapax h2 Cliff + Q20 837 Novel 3-Gram Origin Anatomy ===")

    # Load exact Q20 11-leaf stream with raw provenance
    q20_recs = _parse_q20_with_raw_provenance(ROOT / "data/ZL3b-n.txt")
    q20_ws = [r["word"] for r in q20_recs]
    W = len(q20_ws)  # 10,291
    print(f"  MS408 Q20 Exact Tokens Loaded: N={W}")

    # =========================================================================
    # PART 1: Multilingual Core (f>=5) vs Hapax (f=1) h2 Cliff (Unified W=10,291)
    # =========================================================================
    print(f"\n--- PART 1: MULTILINGUAL CORE vs HAPAX h2 CLIFF (UNIFIED WINDOW W={W}) ---")
    part1_cliff = {}

    def eval_lang(name: str, source_class: str, words: list[str]) -> dict:
        an = analyze_3factor_h2_anatomy(words[:W], ref_len_weights=None)
        f1 = an["factor1_band_and_length"]
        f2 = an["factor2_core_ngram_closure"]
        f3a = an["factor3_word_position_h2"]["all_tokens"]
        raw_gap = round(f1["h2_hapax_self"] - f1["h2_core_self"], 3)
        lm_gap = round(f1["len_matched_hapax_h2"] - f1["len_matched_core_h2"], 3)
        gs_gap = round(f1["global_surp_hapax"] - f1["global_surp_core"], 3)
        lm_gs_gap = round(f1["len_matched_hapax_global_surp"] - f1["len_matched_core_global_surp"], 3)
        rec = {
            "source_class": source_class,
            "n_tokens": f1["n_tokens"],
            "n_core_types": f1["n_core_types"],
            "n_hapax_types": f1["n_hapax_types"],
            "hapax_type_pct": an["fp8"]["hapax_type_pct"],
            "heaps_beta": an["fp8"]["heaps_beta"],
            "h2_all": f1["h2_all"],
            "h2_core_self": f1["h2_core_self"],
            "h2_hapax_self": f1["h2_hapax_self"],
            "raw_gap_hpx_minus_core": raw_gap,
            "lm_core_h2": f1["len_matched_core_h2"],
            "lm_hapax_h2": f1["len_matched_hapax_h2"],
            "lm_gap_hpx_minus_core": lm_gap,
            "global_surp_core": f1["global_surp_core"],
            "global_surp_hapax": f1["global_surp_hapax"],
            "global_surp_gap": gs_gap,
            "lm_global_surp_core": f1["len_matched_core_global_surp"],
            "lm_global_surp_hapax": f1["len_matched_hapax_global_surp"],
            "lm_global_surp_gap": lm_gs_gap,
            "avg_len_core": f1["avg_len_core"],
            "avg_len_hapax": f1["avg_len_hapax"],
            "c3_closure_pct": f2["char3_core_closure_pct"],
            "hapax_100pct_c3_pct": f2["hapax_words_100pct_core_char3_pct"],
            "novel_c3_count": f2["novel_hapax_char3_count"],
            "pos_all_sme": [f3a["start_h2"], f3a["medial_h2"], f3a["end_h2"]],
        }
        part1_cliff[name] = rec
        print(
            f"  {name:24s} | h2={rec['h2_all']:.2f} (C={rec['h2_core_self']:.2f},H={rec['h2_hapax_self']:.2f},d={raw_gap:+.2f}) | "
            f"LM(C={rec['lm_core_h2']:.2f},H={rec['lm_hapax_h2']:.2f},d={lm_gap:+.2f}) | "
            f"GS(C={rec['global_surp_core']:.2f},H={rec['global_surp_hapax']:.2f},d={gs_gap:+.2f}; LMd={lm_gs_gap:+.2f}) | "
            f"C3={rec['c3_closure_pct']:5.1f}% NovC3={rec['novel_c3_count']:4d} | Pos={f3a['start_h2']:.2f}/{f3a['medial_h2']:.2f}/{f3a['end_h2']:.2f}"
        )
        return rec

    ms_rec = eval_lang("MS408_StarsQ20_Real", "MS408_GroundTruth", q20_ws)

    if CORP_DIR.exists():
        conllu_list = [
            ("UD_Latin_Medieval", "latin_medieval.conllu"),
            ("UD_Old_Italian", "italian_old.conllu"),
            ("UD_German", "german.conllu"),
            ("UD_Finnish", "finnish.conllu"),
            ("UD_Turkish", "turkish.conllu"),
            ("UD_Ancient_Greek", "greek_ancient.conllu"),
            ("UD_Old_Slavonic", "slavonic_old.conllu"),
            ("UD_Gothic", "gothic.conllu"),
            ("UD_Hebrew", "hebrew.conllu"),
            ("UD_Persian", "persian.conllu"),
        ]
        for lname, fname in conllu_list:
            fpath = CORP_DIR / fname
            if fpath.exists() and fpath.stat().st_size > 1000:
                p = parse_conllu(fpath, max_keep=W + 500)
                if len(p["forms"]) >= W:
                    eval_lang(lname, "Real_Corpus_Natural", p["forms"][:W])

        # Celsus Latin XML
        celsus_ws = []
        for xf in ("celsus_lat4.xml", "celsus_lat5.xml", "celsus_lat6.xml"):
            xp = CORP_DIR / xf
            if xp.exists() and xp.stat().st_size > 1000:
                celsus_ws.extend(parse_xml_latin(xp, max_keep=W + 500)["forms"])
        if len(celsus_ws) >= W:
            eval_lang("XML_Celsus_Latin", "Real_Corpus_Natural", celsus_ws[:W])

        # Bencao Gangmu Romanized Pinyin (character -> pinyin token stream of W=10,291)
        pmap = load_pinyin_map()
        bc_path = CORP_DIR / "bencao_gangmu.txt"
        if bc_path.exists() and len(pmap) > 2000:
            zh_chars = parse_zh_text(bc_path, max_keep=W * 2 + 500)["forms"]
            # Group into 2-char compound pinyin tokens (avg len ~5-6 chars, comparable to Latin/Voynich!)
            py_2char = []
            for i in range(0, len(zh_chars) - 1, 2):
                a, b = pmap.get(zh_chars[i]), pmap.get(zh_chars[i + 1])
                if a and b:
                    py_2char.append(a + b)
                if len(py_2char) >= W:
                    break
            if len(py_2char) >= W:
                eval_lang("ZH_Bencao_Pinyin2Ch", "Real_Corpus_Natural", py_2char[:W])

    # =========================================================================
    # PART 2: Origin Anatomy of MS 408 Q20's 837 Novel Character 3-Grams
    # =========================================================================
    print("\n--- PART 2: ORIGIN ANATOMY OF MS 408 Q20's 837 NOVEL HAPAX CHAR 3-GRAMS ---")
    cnt_q20 = Counter(q20_ws)
    core_set = {w for w, c in cnt_q20.items() if c >= 5}
    core_c3 = set()
    for w in core_set:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            core_c3.add(s[i - 2:i + 1])

    # Classify every Hapax token (exact 1-to-1 with Hapax types!) into mutually exclusive provenance buckets
    # Buckets:
    #   1. pure_clean_midline: non-boundary AND non-ambiguous
    #   2. boundary_only: boundary (P0/W0/Wlast) AND non-ambiguous
    #   3. ambiguous_only: non-boundary AND ambiguous ([x:y] or narrow comma ',')
    #   4. boundary_and_ambiguous: BOTH boundary AND ambiguous
    hapax_recs = [r for r in q20_recs if cnt_q20[r["word"]] == 1]
    all_cat_counts = Counter()
    hapax_cat_counts = Counter()
    novel_c3_occ_by_cat = Counter()
    novel_c3_types_by_cat = defaultdict(set)
    hapax_words_by_cat = defaultdict(list)

    # Also track sub-flags (P0, W0, Wlast, alt_bracket, narrow_comma)
    hapax_subflag_counts = Counter()
    novel_c3_occ_by_subflag = Counter()
    novel_c3_types_by_subflag = defaultdict(set)
    all_novel_c3_types = set()
    all_novel_c3_occ = 0

    for r in q20_recs:
        if r["is_pure_clean_midline"]:
            cat = "pure_clean_midline"
        elif r["is_boundary"] and r["is_ambiguous"]:
            cat = "boundary_and_ambiguous"
        elif r["is_boundary"]:
            cat = "boundary_only"
        else:
            cat = "ambiguous_only"
        all_cat_counts[cat] += 1

    for r in hapax_recs:
        w = r["word"]
        if r["is_pure_clean_midline"]:
            cat = "pure_clean_midline"
        elif r["is_boundary"] and r["is_ambiguous"]:
            cat = "boundary_and_ambiguous"
        elif r["is_boundary"]:
            cat = "boundary_only"
        else:
            cat = "ambiguous_only"
        hapax_cat_counts[cat] += 1
        hapax_words_by_cat[cat].append(w)

        s = f"^^{w}$"
        nov_in_w = [s[i - 2:i + 1] for i in range(2, len(s)) if s[i - 2:i + 1] not in core_c3]
        for c3 in nov_in_w:
            all_novel_c3_types.add(c3)
            all_novel_c3_occ += 1
            novel_c3_occ_by_cat[cat] += 1
            novel_c3_types_by_cat[cat].add(c3)

        for sf, flag in [
            ("P0_line", r["is_p0_line"]),
            ("W0_line_start", r["is_w0"]),
            ("Wlast_line_end", r["is_wlast"]),
            ("alt_bracket_xy", r["has_alt_bracket"]),
            ("narrow_comma", r["has_narrow_comma"]),
            ("pure_clean_midline", r["is_pure_clean_midline"]),
        ]:
            if flag:
                hapax_subflag_counts[sf] += 1
                for c3 in nov_in_w:
                    novel_c3_occ_by_subflag[sf] += 1
                    novel_c3_types_by_subflag[sf].add(c3)

    # Compute exclusive novel 3-gram types (appearing ONLY in boundary/ambiguous vs appearing in pure clean midline)
    c3_in_clean = novel_c3_types_by_cat["pure_clean_midline"]
    c3_only_nonclean = all_novel_c3_types - c3_in_clean
    c3_only_clean = c3_in_clean - (
        novel_c3_types_by_cat["boundary_only"]
        | novel_c3_types_by_cat["ambiguous_only"]
        | novel_c3_types_by_cat["boundary_and_ambiguous"]
    )

    # Re-evaluate h2 & Two-Tier Cliff on STRICTLY PURE MID-LINE CLEAN subset!
    clean_all_ws = [r["word"] for r in q20_recs if r["is_pure_clean_midline"]]
    clean_an = analyze_3factor_h2_anatomy(clean_all_ws, ref_len_weights=None)
    clean_f1 = clean_an["factor1_band_and_length"]
    clean_f2 = clean_an["factor2_core_ngram_closure"]

    # Also evaluate h2 of each Hapax provenance category directly
    hapax_h2_by_cat = {cat: round(_calc_h2_words(ws), 3) for cat, ws in hapax_words_by_cat.items()}

    # Non-ambiguous clean (allowing boundaries, excluding only [x:y] and narrow comma)
    no_ambig_ws = [r["word"] for r in q20_recs if not r["is_ambiguous"]]
    no_ambig_an = analyze_3factor_h2_anatomy(no_ambig_ws, ref_len_weights=None)
    na_f1 = no_ambig_an["factor1_band_and_length"]

    # Non-boundary clean (excluding P0/W0/Wlast, keeping interior)
    no_bound_ws = [r["word"] for r in q20_recs if not r["is_boundary"]]
    no_bound_an = analyze_3factor_h2_anatomy(no_bound_ws, ref_len_weights=None)
    nb_f1 = no_bound_an["factor1_band_and_length"]

    cat_breakdown = {}
    for cat in ("pure_clean_midline", "boundary_only", "ambiguous_only", "boundary_and_ambiguous"):
        n_all = all_cat_counts[cat]
        n_hpx = hapax_cat_counts[cat]
        n_occ = novel_c3_occ_by_cat[cat]
        n_typ = len(novel_c3_types_by_cat[cat])
        cat_breakdown[cat] = {
            "all_tokens": n_all,
            "all_tokens_pct": round(100.0 * n_all / max(W, 1), 2),
            "hapax_tokens": n_hpx,
            "hapax_share_pct": round(100.0 * n_hpx / max(len(hapax_recs), 1), 2),
            "hapax_rate_within_cat_pct": round(100.0 * n_hpx / max(n_all, 1), 2),
            "hapax_h2": hapax_h2_by_cat.get(cat, 0.0),
            "novel_c3_occurrences": n_occ,
            "novel_c3_occ_share_pct": round(100.0 * n_occ / max(all_novel_c3_occ, 1), 2),
            "novel_c3_unique_types": n_typ,
            "novel_c3_type_coverage_pct": round(100.0 * n_typ / max(len(all_novel_c3_types), 1), 2),
        }
        print(
            f"  [{cat:24s}] AllTok={n_all:4d} ({cat_breakdown[cat]['all_tokens_pct']:5.1f}%) | "
            f"Hpx={n_hpx:4d} ({cat_breakdown[cat]['hapax_share_pct']:5.1f}%, rate={cat_breakdown[cat]['hapax_rate_within_cat_pct']:4.1f}%, h2={hapax_h2_by_cat.get(cat, 0.0):.2f}) | "
            f"NovC3 Occ={n_occ:4d} ({cat_breakdown[cat]['novel_c3_occ_share_pct']:5.1f}%) Types={n_typ:3d}/{len(all_novel_c3_types)}"
        )

    subflag_breakdown = {}
    for sf in ("P0_line", "W0_line_start", "Wlast_line_end", "alt_bracket_xy", "narrow_comma", "pure_clean_midline"):
        subflag_breakdown[sf] = {
            "hapax_tokens": hapax_subflag_counts[sf],
            "hapax_share_pct": round(100.0 * hapax_subflag_counts[sf] / max(len(hapax_recs), 1), 2),
            "novel_c3_occurrences": novel_c3_occ_by_subflag[sf],
            "novel_c3_occ_share_pct": round(100.0 * novel_c3_occ_by_subflag[sf] / max(all_novel_c3_occ, 1), 2),
            "novel_c3_unique_types": len(novel_c3_types_by_subflag[sf]),
        }

    print(
        f"\n  [SUBSET SURVIVAL]\n"
        f"    Full Q20 (N={W}):               h2={ms_rec['h2_all']:.2f} | Core={ms_rec['h2_core_self']:.2f} vs Hpx={ms_rec['h2_hapax_self']:.2f} (d={ms_rec['raw_gap_hpx_minus_core']:+.2f}) | LM Core={ms_rec['lm_core_h2']:.2f} vs Hpx={ms_rec['lm_hapax_h2']:.2f} (d={ms_rec['lm_gap_hpx_minus_core']:+.2f})\n"
        f"    No-Ambiguity (N={na_f1['n_tokens']}):         h2={na_f1['h2_all']:.2f} | Core={na_f1['h2_core_self']:.2f} vs Hpx={na_f1['h2_hapax_self']:.2f} (d={na_f1['h2_hapax_self']-na_f1['h2_core_self']:+.2f}) | LM Core={na_f1['len_matched_core_h2']:.2f} vs Hpx={na_f1['len_matched_hapax_h2']:.2f} (d={na_f1['len_matched_hapax_h2']-na_f1['len_matched_core_h2']:+.2f})\n"
        f"    No-Boundary (N={nb_f1['n_tokens']}):          h2={nb_f1['h2_all']:.2f} | Core={nb_f1['h2_core_self']:.2f} vs Hpx={nb_f1['h2_hapax_self']:.2f} (d={nb_f1['h2_hapax_self']-nb_f1['h2_core_self']:+.2f}) | LM Core={nb_f1['len_matched_core_h2']:.2f} vs Hpx={nb_f1['len_matched_hapax_h2']:.2f} (d={nb_f1['len_matched_hapax_h2']-nb_f1['len_matched_core_h2']:+.2f})\n"
        f"    Pure Clean Mid-Line (N={clean_f1['n_tokens']}):  h2={clean_f1['h2_all']:.2f} | Core={clean_f1['h2_core_self']:.2f} vs Hpx={clean_f1['h2_hapax_self']:.2f} (d={clean_f1['h2_hapax_self']-clean_f1['h2_core_self']:+.2f}) | LM Core={clean_f1['len_matched_core_h2']:.2f} vs Hpx={clean_f1['len_matched_hapax_h2']:.2f} (d={clean_f1['len_matched_hapax_h2']-clean_f1['len_matched_core_h2']:+.2f}) | C3={clean_f2['char3_core_closure_pct']:.1f}%"
    )

    nat_recs = [v for k, v in part1_cliff.items() if k != "MS408_StarsQ20_Real"]
    summary = {
        "ms408_raw_gap": ms_rec["raw_gap_hpx_minus_core"],
        "ms408_lm_gap": ms_rec["lm_gap_hpx_minus_core"],
        "ms408_global_surp_gap": ms_rec["global_surp_gap"],
        "ms408_lm_global_surp_gap": ms_rec["lm_global_surp_gap"],
        "nat_langs_count": len(nat_recs),
        "nat_raw_gap_range": [min(r["raw_gap_hpx_minus_core"] for r in nat_recs), max(r["raw_gap_hpx_minus_core"] for r in nat_recs)] if nat_recs else [],
        "nat_lm_gap_range": [min(r["lm_gap_hpx_minus_core"] for r in nat_recs), max(r["lm_gap_hpx_minus_core"] for r in nat_recs)] if nat_recs else [],
        "nat_global_surp_gap_range": [min(r["global_surp_gap"] for r in nat_recs), max(r["global_surp_gap"] for r in nat_recs)] if nat_recs else [],
        "nat_core_h2_range": [min(r["h2_core_self"] for r in nat_recs), max(r["h2_core_self"] for r in nat_recs)] if nat_recs else [],
        "nat_lm_core_h2_range": [min(r["lm_core_h2"] for r in nat_recs), max(r["lm_core_h2"] for r in nat_recs)] if nat_recs else [],
        "q20_total_novel_c3_types": len(all_novel_c3_types),
        "q20_total_novel_c3_occurrences": all_novel_c3_occ,
        "q20_novel_c3_types_in_pure_clean_midline": len(c3_in_clean),
        "q20_novel_c3_types_only_in_pure_clean_midline": len(c3_only_clean),
        "q20_novel_c3_types_only_in_boundary_or_ambig": len(c3_only_nonclean),
        "pure_clean_midline_survival": {
            "n_tokens": clean_f1["n_tokens"],
            "h2_all": clean_f1["h2_all"],
            "h2_core_self": clean_f1["h2_core_self"],
            "h2_hapax_self": clean_f1["h2_hapax_self"],
            "raw_gap": round(clean_f1["h2_hapax_self"] - clean_f1["h2_core_self"], 3),
            "lm_core_h2": clean_f1["len_matched_core_h2"],
            "lm_hapax_h2": clean_f1["len_matched_hapax_h2"],
            "lm_gap": round(clean_f1["len_matched_hapax_h2"] - clean_f1["len_matched_core_h2"], 3),
            "global_surp_core": clean_f1["global_surp_core"],
            "global_surp_hapax": clean_f1["global_surp_hapax"],
            "global_surp_gap": round(clean_f1["global_surp_hapax"] - clean_f1["global_surp_core"], 3),
            "c3_closure_pct": clean_f2["char3_core_closure_pct"],
        },
    }

    out = {
        "experiment": "Exp1120",
        "title": "Multilingual Core vs Hapax Length-Matched h2 Cliff (W=10,291) & Origin Anatomy of MS 408 Q20's 837 Novel Character 3-Grams",
        "part1_multilingual_core_hapax_cliff": part1_cliff,
        "part2_q20_novel_trigram_origins": {
            "total_q20_tokens": W,
            "total_hapax_types": len(hapax_recs),
            "total_novel_c3_types": len(all_novel_c3_types),
            "total_novel_c3_occurrences": all_novel_c3_occ,
            "mutually_exclusive_category_breakdown": cat_breakdown,
            "individual_subflag_breakdown": subflag_breakdown,
            "subset_survival": {
                "no_ambiguity": {
                    "n_tokens": na_f1["n_tokens"],
                    "h2_all": na_f1["h2_all"],
                    "h2_core_self": na_f1["h2_core_self"],
                    "h2_hapax_self": na_f1["h2_hapax_self"],
                    "raw_gap": round(na_f1["h2_hapax_self"] - na_f1["h2_core_self"], 3),
                    "lm_core_h2": na_f1["len_matched_core_h2"],
                    "lm_hapax_h2": na_f1["len_matched_hapax_h2"],
                    "lm_gap": round(na_f1["len_matched_hapax_h2"] - na_f1["len_matched_core_h2"], 3),
                },
                "no_boundary": {
                    "n_tokens": nb_f1["n_tokens"],
                    "h2_all": nb_f1["h2_all"],
                    "h2_core_self": nb_f1["h2_core_self"],
                    "h2_hapax_self": nb_f1["h2_hapax_self"],
                    "raw_gap": round(nb_f1["h2_hapax_self"] - nb_f1["h2_core_self"], 3),
                    "lm_core_h2": nb_f1["len_matched_core_h2"],
                    "lm_hapax_h2": nb_f1["len_matched_hapax_h2"],
                    "lm_gap": round(nb_f1["len_matched_hapax_h2"] - nb_f1["len_matched_core_h2"], 3),
                },
                "pure_clean_midline": summary["pure_clean_midline_survival"],
            },
        },
        "summary": summary,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp1120()
