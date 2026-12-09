#!/usr/bin/env python3
"""
Exp1125 (v15.241.0, Phase 4 External 15th-Century Primary Sources):
Real Medieval Medical Glossary (Alphita), 1498 Ricettario Fiorentino PDF Provenance Audit,
and Real Nottingham ABC Music Raw Tokens (Note-Token & Bar-Unit levels)
on Exact Length-Histogram-Matched Minimal DFA (DAWG) + W=10,291 / W=5,000 Core-vs-Hapax h2 Cliff & FP8.
"""

from __future__ import annotations

import json
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import match_length_histogram
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import analyze_minimal_dfa_topology
from exp1124_cremma_medieval_latin_diplomatic_vs_ms408_dfa_and_fp8 import (
    eval_window_cliff_and_fp8,
    load_q20_eva_tokens,
)

ALPHITA_PATH = ROOT / "local_data/external_15c/alphita_glossary.txt"
RICETTARIO_PDF = ROOT / "local_data/external_15c/ricettario_fiorentino_1498.pdf"
ABC_CLEANED_DIR = ROOT / "local_data/external_15c/nottingham_abc/ABC_cleaned"
OUT_JSON = ROOT / "results/exp1125_alphita_glossary_and_nottingham_abc_raw_dfa_and_fp8.json"

EN_EDITORIAL_RE = re.compile(
    r"\b(See|ante|post|ibid|ib\.|Sim\.|Jan\.|Diosc\.|Galen|Plin\.|MS\.|MSS\.|fol\.|col\.|"
    r"Eng\.|Fr\.|Germ\.|Angl\.|p\.|pp\.|vol\.|ed\.|cap\.|lib\.|cf\.|Cf\.|Note|footnote|"
    r"the|and|with|from|which|that|this|for|are|was|were|have|has|not|but|also|only|same|"
    r"name|called|plant|root|herb|word|gloss|meaning)\b"
)


def load_alphita_corpus() -> dict:
    if not ALPHITA_PATH.exists():
        return {"available": False}
    raw_txt = ALPHITA_PATH.read_text(encoding="utf-8", errors="replace")
    m_pre = re.search(r"<pre[^>]*>(.*?)</pre>", raw_txt, flags=re.S | re.I)
    pre_txt = m_pre.group(1) if m_pre else raw_txt
    pre_lines = pre_txt.splitlines()
    body_lines = pre_lines[320:17118] if len(pre_lines) > 17118 else pre_lines
    raw_body_tokens = [w.lower() for w in re.findall(r"[A-Za-z]+", "\n".join(body_lines)) if len(w) >= 2]

    clean_lines: list[str] = []
    headword_tokens: list[str] = []
    for l in body_lines:
        s = l.strip()
        if not s:
            continue
        if re.match(r"^[\d\*\[\(§\^]", s):
            continue
        if EN_EDITORIAL_RE.search(s):
            continue
        if s.isupper() and len(s) < 30:
            continue
        clean_lines.append(s)
        m_hw = re.match(r"^([A-Z][a-z]{2,20})\b", s)
        if m_hw:
            headword_tokens.append(m_hw.group(1).lower())

    clean_tokens = [w.lower() for w in re.findall(r"[A-Za-z]+", "\n".join(clean_lines)) if len(w) >= 2]
    return {
        "available": True,
        "raw_file_bytes": len(raw_txt.encode("utf-8")),
        "raw_file_lines": len(raw_txt.splitlines()),
        "pre_body_lines": len(pre_lines),
        "glossary_body_lines": len(body_lines),
        "clean_latin_lines": len(clean_lines),
        "raw_body_tokens_count": len(raw_body_tokens),
        "clean_latin_tokens_count": len(clean_tokens),
        "clean_latin_unique_types": len(set(clean_tokens)),
        "headword_tokens_count": len(headword_tokens),
        "headword_unique_types": len(set(headword_tokens)),
        "raw_body_tokens": raw_body_tokens,
        "clean_tokens": clean_tokens,
        "headword_tokens": headword_tokens,
    }


def audit_ricettario_pdf() -> dict:
    if not RICETTARIO_PDF.exists():
        return {"available": False, "status": "FILE_NOT_FOUND"}
    pdf_bytes = RICETTARIO_PDF.read_bytes()
    n_pages = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    n_fonts = len(re.findall(rb"/Type\s*/Font\b", pdf_bytes))
    n_tounicode = len(re.findall(rb"/ToUnicode\b", pdf_bytes))
    n_images = len(re.findall(rb"/Subtype\s*/Image\b", pdf_bytes))
    bt_streams = 0
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, flags=re.S):
        raw = m.group(1)
        try:
            dec = zlib.decompress(raw)
        except Exception:
            dec = raw
        if b"BT" in dec and (b"Tj" in dec or b"TJ" in dec):
            bt_streams += 1
    return {
        "available": True,
        "file_bytes": len(pdf_bytes),
        "n_pages_detected": n_pages,
        "n_fonts": n_fonts,
        "n_tounicode": n_tounicode,
        "n_images": n_images,
        "streams_with_BT_Tj": bt_streams,
        "extractable_text_layer": bt_streams > 0 and n_fonts > 0,
        "status": "EXCLUDED_IMAGE_SCAN_ONLY_NO_TEXT_LAYER_NOT_FABRICATED" if bt_streams == 0 else "TEXT_LAYER_FOUND",
    }


def load_nottingham_abc_cleaned() -> dict:
    if not ABC_CLEANED_DIR.exists():
        return {"available": False}
    abc_files = sorted(ABC_CLEANED_DIR.glob("*.abc"))
    n_tunes = 0
    note_tokens: list[str] = []
    bar_tokens: list[str] = []
    for af in abc_files:
        txt = af.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            ls = line.strip()
            if ls.startswith("X:"):
                n_tunes += 1
                continue
            if not ls or re.match(r"^[A-Za-z]:", ls) or ls.startswith("%"):
                continue
            mel = re.sub(r'"[^"]*"', " ", ls)
            ntoks = re.findall(r"[_^=]?[A-Ga-gz][,']*\d*(?:/\d*)?", mel)
            note_tokens.extend(ntoks)
            for b in re.split(r"\|+:?|:?\|+", mel):
                compact = re.sub(r"[^A-Ga-gz0-9/_^=,']", "", b)
                if len(compact) >= 2:
                    bar_tokens.append(compact)
    return {
        "available": True,
        "n_files": len(abc_files),
        "n_tunes": n_tunes,
        "n_note_tokens": len(note_tokens),
        "n_note_types": len(set(note_tokens)),
        "n_bar_tokens": len(bar_tokens),
        "n_bar_types": len(set(bar_tokens)),
        "note_tokens": note_tokens,
        "bar_tokens": bar_tokens,
    }


def run_exp1125() -> dict:
    alph = load_alphita_corpus()
    ric = audit_ricettario_pdf()
    abc = load_nottingham_abc_cleaned()
    if not alph.get("available") or not abc.get("available"):
        return {
            "experiment": "Exp1125",
            "title": "Alphita Medical Glossary, 1498 Ricettario Audit & Real Nottingham ABC Raw Tokens on Minimal DFA & FP8",
            "status": "SKIPPED_LOCAL_DATA_ABSENT",
            "historical_plaintext_words_claimed": 0,
        }

    q20_eva = load_q20_eva_tokens()
    eva_core = sorted([w for w, c in Counter(q20_eva).items() if c >= 5])
    paleo_core = sorted(set(to_paleo_1glyph(w) for w in eva_core))
    eva_hist = Counter(len(w) for w in eva_core)
    paleo_hist = Counter(len(w) for w in paleo_core)

    pools = {
        "Alphita_Latin_Clean": Counter(alph["clean_tokens"]),
        "Alphita_Raw_Body": Counter(alph["raw_body_tokens"]),
        "Nottingham_ABC_BarTokens": Counter(abc["bar_tokens"]),
        "Nottingham_ABC_NoteTokens": Counter(abc["note_tokens"]),
    }

    part1_dfa = {}
    for regime_name, target_label, target_core, target_hist in [
        ("RegimeA_MS408_RawEVA_Hist", "MS408_Q20_RawEVA", eva_core, eva_hist),
        ("RegimeB_MS408_Paleo1G_Hist", "MS408_Q20_Paleo1Glyph", paleo_core, paleo_hist),
    ]:
        res_reg = {
            "n_target_types": len(target_core),
            "total_chars": int(sum(len(w) for w in target_core)),
            "mean_word_len": round(sum(len(w) for w in target_core) / len(target_core), 3),
            "systems": {},
        }
        t_dfa = analyze_minimal_dfa_topology(target_core)
        t_dfa["exact_hist_match"] = True
        res_reg["systems"][target_label] = t_dfa
        for name, cnt in pools.items():
            sampled, exact_ok = match_length_histogram(cnt, target_hist)
            d = analyze_minimal_dfa_topology(sampled)
            d["exact_hist_match"] = exact_ok
            d["ratio_states_over_ms408"] = round(d["min_dfa_states"] / t_dfa["min_dfa_states"], 3)
            res_reg["systems"][name] = d
        part1_dfa[regime_name] = res_reg

    part2_cliff = {}
    streams = {
        "MS408_Q20_RawEVA": q20_eva,
        "Alphita_Latin_Clean": alph["clean_tokens"],
        "Alphita_Raw_Body": alph["raw_body_tokens"],
        "Nottingham_ABC_BarTokens": abc["bar_tokens"],
        "Nottingham_ABC_NoteTokens": abc["note_tokens"],
    }
    for w_label, w_size in [("W10291", 10291), ("W5000", 5000)]:
        part2_cliff[w_label] = {}
        for name, toks in streams.items():
            cls = "MS408" if name.startswith("MS408") else ("Medieval_Glossary" if name.startswith("Alphita") else "Real_ABC_Music")
            part2_cliff[w_label][name] = eval_window_cliff_and_fp8(toks, w_size, cls)

    alph_prov = {k: v for k, v in alph.items() if not k.endswith("_tokens")}
    abc_prov = {k: v for k, v in abc.items() if not k.endswith("_tokens")}

    eva_s = part1_dfa["RegimeA_MS408_RawEVA_Hist"]["systems"]
    pal_s = part1_dfa["RegimeB_MS408_Paleo1G_Hist"]["systems"]
    w10 = part2_cliff["W10291"]

    out = {
        "experiment": "Exp1125",
        "title": "Real Medieval Medical Glossary (Alphita), 1498 Ricettario PDF Audit & Real Nottingham ABC Raw Music on Minimal DFA & FP8",
        "provenance": {
            "alphita_glossary": alph_prov,
            "ricettario_fiorentino_1498_pdf": ric,
            "nottingham_abc_cleaned": abc_prov,
        },
        "part1_exact_hist_minimal_dfa": part1_dfa,
        "part2_core_vs_hapax_h2_cliff_and_fp8": part2_cliff,
        "summary": {
            "ricettario_1498_excluded_image_only": not ric.get("extractable_text_layer", False),
            "eva_hist_ms408_q": eva_s["MS408_Q20_RawEVA"]["min_dfa_states"],
            "eva_hist_alphita_clean_q": eva_s["Alphita_Latin_Clean"]["min_dfa_states"],
            "eva_hist_abc_bar_q": eva_s["Nottingham_ABC_BarTokens"]["min_dfa_states"],
            "eva_hist_abc_note_q": eva_s["Nottingham_ABC_NoteTokens"]["min_dfa_states"],
            "paleo_hist_ms408_q": pal_s["MS408_Q20_Paleo1Glyph"]["min_dfa_states"],
            "paleo_hist_alphita_clean_q": pal_s["Alphita_Latin_Clean"]["min_dfa_states"],
            "paleo_hist_abc_bar_q": pal_s["Nottingham_ABC_BarTokens"]["min_dfa_states"],
            "w10291_alphita_h2": w10["Alphita_Latin_Clean"]["h2_all"],
            "w10291_alphita_fp8": w10["Alphita_Latin_Clean"]["passes_fp8"],
            "w10291_abc_bar_h2": w10["Nottingham_ABC_BarTokens"]["h2_all"],
            "w10291_abc_bar_fp8": w10["Nottingham_ABC_BarTokens"]["passes_fp8"],
            "w10291_abc_note_h2": w10["Nottingham_ABC_NoteTokens"]["h2_all"],
            "w10291_abc_note_fp8": w10["Nottingham_ABC_NoteTokens"]["passes_fp8"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1125()
    print("=== Exp1125 Summary ===")
    print(json.dumps(res["summary"], indent=2))
    print("Ricettario PDF audit:", res["provenance"]["ricettario_fiorentino_1498_pdf"])
    for reg, d in res["part1_exact_hist_minimal_dfa"].items():
        print(f"\n[{reg}] n={d['n_target_types']} ch={d['total_chars']} meanLen={d['mean_word_len']}")
        for k, v in d["systems"].items():
            print(
                f"  {k:28s} n={v['n_types']:3d} exact={str(v['exact_hist_match']):5s} |Sig|={v['alphabet_size']:2d} "
                f"|Q|={v['min_dfa_states']:3d} |E|={v['min_dfa_edges']:3d} Comp={v['trie_to_dfa_compression']:.2f}x "
                f"MDL={v['mdl_bits_per_type']:.1f}b/t Top3={v['top3_interior_path_share_sum']:.2f} S/P={v['suffix_to_prefix_merge_ratio']:.2f}"
            )
    for wlbl in ("W10291", "W5000"):
        print(f"\n[{wlbl} Core vs Hapax h2 Cliff & FP8]")
        for k, v in res["part2_core_vs_hapax_h2_cliff_and_fp8"][wlbl].items():
            print(
                f"  {k:28s} h2={v['h2_all']:.2f} (C={v['h2_core']:.2f},H={v['h2_hapax']:.2f},d={v['raw_gap_hapax_minus_core']:+.2f}) "
                f"C3={v['hapax_core3gram_closure_pct']:.1f}% B={v['heaps_beta']:.3f} Hpx={v['hapax_type_pct']:.1f}% FP8={v['passes_fp8']}"
            )
