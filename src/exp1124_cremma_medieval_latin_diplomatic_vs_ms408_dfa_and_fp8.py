#!/usr/bin/env python3
"""
Exp1124 (v15.241.0, Phase 4 External 15th-Century Primary Sources):
Unexpanded Medieval Latin Manuscript Abbreviations (CREMMA-Medieval-LAT Alto-XML)
vs MS 408 (Raw EVA & Paleo 1-Glyph) and Expanded Medieval Latin (UD_Latin_Medieval, Celsus)
on Exact Length-Histogram-Matched Minimal DFA (DAWG) + Topology + W=10,291 / W=5,000 Core-vs-Hapax h2 Cliff & FP8.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import _basic_fp8_metrics, parse_conllu
from exp1115_ms408_hapax_h2_pinning_3factor_anatomy import analyze_3factor_h2_anatomy
from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import match_length_histogram
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import (
    COMPLETE_11_Q20,
    analyze_minimal_dfa_topology,
)

CREMMA_DIR = ROOT / "local_data/external_15c/cremma_medieval_lat"
CORP_DIR = ROOT / "local_data/corpora_full"
ZL_PATH = ROOT / "data/ZL3b-n.txt"
OUT_JSON = ROOT / "results/exp1124_cremma_medieval_latin_diplomatic_vs_ms408_dfa_and_fp8.json"


def _strip_punct(tok: str) -> str:
    return tok.strip(".,;:!?\"'()[]{}«»—–-·/\\|†*¶§0123456789")


def to_grapheme_clusters(word: str) -> list[str]:
    """Group base character + following Unicode combining marks (Mn/Mc/Me) into 1 atomic glyph."""
    clusters: list[str] = []
    for ch in word:
        if unicodedata.category(ch).startswith("M") and clusters:
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


def encode_clusters_as_single_chars(tokens: list[str]) -> tuple[list[str], dict[str, str]]:
    """Map every unique grapheme cluster (e.g. 'ã', 'q̃', '⁊', 'ꝑ') to a unique 1-char PUA symbol."""
    cluster_counts = Counter()
    tok_clusters = []
    for t in tokens:
        cl = to_grapheme_clusters(t)
        tok_clusters.append(cl)
        for c in cl:
            cluster_counts[c] += 1
    cmap: dict[str, str] = {}
    next_pua = 0xE000
    for c, _ in cluster_counts.most_common():
        if len(c) == 1:
            cmap[c] = c
        else:
            cmap[c] = chr(next_pua)
            next_pua += 1
    encoded = ["".join(cmap[c] for c in cl) for cl in tok_clusters]
    return encoded, cmap


def load_q20_eva_tokens() -> list[str]:
    from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import parse_tokens_clean
    toks, _ = parse_tokens_clean(ZL_PATH, folio_filter=lambda ln: ln.folio[:-1] in COMPLETE_11_Q20)
    return toks


def load_cremma_diplomatic() -> dict:
    """Load strictly the 121 deduplicated *.chocomufin.xml folios from CREMMA-Medieval-LAT."""
    if not CREMMA_DIR.exists():
        return {"available": False}
    all_xml = sorted(CREMMA_DIR.rglob("*.xml"))
    choco_xml = [x for x in all_xml if x.name.endswith(".chocomufin.xml")]
    raw_xml = [x for x in all_xml if not x.name.endswith(".chocomufin.xml")]

    tokens_raw: list[str] = []
    lines_cnt = 0
    non_ascii_cnt = Counter()
    comb_cnt = Counter()
    ms_dirs = Counter()

    for xf in choco_xml:
        ms_dirs[xf.parent.name] += 1
        root = ET.parse(xf).getroot()
        for el in root.iter():
            if el.tag.split("}")[-1] == "String":
                content = el.attrib.get("CONTENT", "").strip()
                if not content:
                    continue
                lines_cnt += 1
                for ch in content:
                    if ord(ch) > 127:
                        non_ascii_cnt[ch] += 1
                    if unicodedata.category(ch).startswith("M"):
                        comb_cnt[ch] += 1
                for w in re.split(r"\s+", content):
                    w = _strip_punct(w).lower()
                    if len(w) >= 1 and any(ch.isalpha() or ord(ch) > 127 for ch in w):
                        tokens_raw.append(w)

    tokens_atomic, cluster_map = encode_clusters_as_single_chars(tokens_raw)
    multi_char_clusters = {k: v for k, v in cluster_map.items() if len(k) > 1}
    return {
        "available": True,
        "total_xml_files_in_dir": len(all_xml),
        "dedup_chocomufin_folios": len(choco_xml),
        "raw_xml_folios_excluded_to_avoid_duplication": len(raw_xml),
        "n_manuscripts": len(ms_dirs),
        "n_lines": lines_cnt,
        "n_tokens": len(tokens_raw),
        "n_types_raw": len(set(tokens_raw)),
        "n_types_atomic": len(set(tokens_atomic)),
        "n_non_ascii_unique": len(non_ascii_cnt),
        "n_non_ascii_occurrences": int(sum(non_ascii_cnt.values())),
        "n_combining_unique": len(comb_cnt),
        "n_combining_occurrences": int(sum(comb_cnt.values())),
        "n_combined_atomic_glyph_clusters": len(multi_char_clusters),
        "top10_non_ascii": [
            {"char": ch, "codepoint": f"U+{ord(ch):04X}", "name": unicodedata.name(ch, "MUFI/PUA"), "count": cnt}
            for ch, cnt in non_ascii_cnt.most_common(10)
        ],
        "tokens_raw": tokens_raw,
        "tokens_atomic": tokens_atomic,
    }


def load_celsus_tokens() -> list[str]:
    toks: list[str] = []
    if not CORP_DIR.exists():
        return toks
    for p in sorted(CORP_DIR.glob("celsus*.xml")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        txt = re.sub(r"<[^>]+>", " ", txt)
        words = [w.lower() for w in re.findall(r"[A-Za-z]+", txt) if len(w) >= 2]
        if len(words) > 100:
            toks.extend(words)
    return toks


def eval_window_cliff_and_fp8(tokens: list[str], w_size: int, source_class: str) -> dict:
    w_slice = tokens[:w_size]
    fp8 = _basic_fp8_metrics(w_slice)
    an = analyze_3factor_h2_anatomy(w_slice, ref_len_weights=None)
    f1 = an["factor1_band_and_length"]
    f2 = an["factor2_core_ngram_closure"]
    return {
        "source_class": source_class,
        "n_tokens_eval": len(w_slice),
        "h2_all": round(fp8["h2_char_bits"], 3),
        "h2_core": round(f1["h2_core_self"], 3),
        "h2_hapax": round(f1["h2_hapax_self"], 3),
        "raw_gap_hapax_minus_core": round(f1["h2_hapax_self"] - f1["h2_core_self"], 3),
        "lm_h2_core": round(f1["len_matched_core_h2"], 3),
        "lm_h2_hapax": round(f1["len_matched_hapax_h2"], 3),
        "lm_gap": round(f1["len_matched_hapax_h2"] - f1["len_matched_core_h2"], 3),
        "hapax_core3gram_closure_pct": round(f2["char3_core_closure_pct"], 2),
        "n_novel_core3grams": int(f2["novel_hapax_char3_count"]),
        "heaps_beta": round(fp8["heaps_beta"], 4),
        "hapax_type_pct": round(fp8["hapax_type_pct"], 2),
        "passes_fp8": bool(fp8["passes_fp8_double_paradox"]),
    }


def run_exp1124() -> dict:
    cremma = load_cremma_diplomatic()
    if not cremma.get("available"):
        return {
            "experiment": "Exp1124",
            "title": "CREMMA-Medieval-LAT Unexpanded Diplomatic Manuscripts vs MS 408 (Minimal DFA & FP8)",
            "status": "SKIPPED_LOCAL_DATA_ABSENT",
            "historical_plaintext_words_claimed": 0,
        }

    q20_eva = load_q20_eva_tokens()
    q20_paleo = [to_paleo_1glyph(w) for w in q20_eva]
    ud_latin_p = parse_conllu(CORP_DIR / "latin_medieval.conllu", max_keep=60000)
    ud_latin = [w.lower() for w in ud_latin_p["forms"] if w.isalpha()]
    celsus = load_celsus_tokens()

    eva_core = sorted([w for w, c in Counter(q20_eva).items() if c >= 5])
    paleo_core = sorted(set(to_paleo_1glyph(w) for w in eva_core))
    eva_hist = Counter(len(w) for w in eva_core)
    paleo_hist = Counter(len(w) for w in paleo_core)

    pools = {
        "CREMMA_Diplomatic_Raw": Counter(cremma["tokens_raw"]),
        "CREMMA_Diplomatic_Atomic1G": Counter(cremma["tokens_atomic"]),
        "UD_Latin_Medieval_Expanded": Counter(ud_latin),
        "Celsus_Latin_Expanded": Counter(celsus),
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
    all_streams = {
        "MS408_Q20_RawEVA": q20_eva,
        "MS408_Q20_Paleo1Glyph": q20_paleo,
        "CREMMA_Diplomatic_Raw": cremma["tokens_raw"],
        "CREMMA_Diplomatic_Atomic1G": cremma["tokens_atomic"],
        "UD_Latin_Medieval_Expanded": ud_latin,
        "Celsus_Latin_Expanded": celsus,
    }
    for w_label, w_size in [("W10291", 10291), ("W5000", 5000)]:
        part2_cliff[w_label] = {}
        for name, toks in all_streams.items():
            src_cls = "MS408" if name.startswith("MS408") else ("Diplomatic_Unexpanded_15c" if name.startswith("CREMMA") else "Expanded_Latin")
            part2_cliff[w_label][name] = eval_window_cliff_and_fp8(toks, w_size, src_cls)

    p_ms_q = part1_dfa["RegimeB_MS408_Paleo1G_Hist"]["systems"]["MS408_Q20_Paleo1Glyph"]["min_dfa_states"]
    p_cr_raw_q = part1_dfa["RegimeB_MS408_Paleo1G_Hist"]["systems"]["CREMMA_Diplomatic_Raw"]["min_dfa_states"]
    p_cr_at_q = part1_dfa["RegimeB_MS408_Paleo1G_Hist"]["systems"]["CREMMA_Diplomatic_Atomic1G"]["min_dfa_states"]
    p_ud_q = part1_dfa["RegimeB_MS408_Paleo1G_Hist"]["systems"]["UD_Latin_Medieval_Expanded"]["min_dfa_states"]
    p_cel_q = part1_dfa["RegimeB_MS408_Paleo1G_Hist"]["systems"]["Celsus_Latin_Expanded"]["min_dfa_states"]

    e_ms_q = part1_dfa["RegimeA_MS408_RawEVA_Hist"]["systems"]["MS408_Q20_RawEVA"]["min_dfa_states"]
    e_cr_raw_q = part1_dfa["RegimeA_MS408_RawEVA_Hist"]["systems"]["CREMMA_Diplomatic_Raw"]["min_dfa_states"]
    e_cr_at_q = part1_dfa["RegimeA_MS408_RawEVA_Hist"]["systems"]["CREMMA_Diplomatic_Atomic1G"]["min_dfa_states"]
    e_ud_q = part1_dfa["RegimeA_MS408_RawEVA_Hist"]["systems"]["UD_Latin_Medieval_Expanded"]["min_dfa_states"]

    w10_cr_raw = part2_cliff["W10291"]["CREMMA_Diplomatic_Raw"]
    w10_cr_at = part2_cliff["W10291"]["CREMMA_Diplomatic_Atomic1G"]
    w10_ud = part2_cliff["W10291"]["UD_Latin_Medieval_Expanded"]

    verdict = (
        "DIPLOMATIC_ABBREV_STILL_DIVERGES_FROM_MS408"
        if (p_cr_at_q > p_ms_q * 1.5 and not w10_cr_at["passes_fp8"] and not w10_cr_raw["passes_fp8"])
        else "DIPLOMATIC_ABBREV_APPROACHES_MS408"
    )

    provenance = {k: v for k, v in cremma.items() if k not in ("tokens_raw", "tokens_atomic")}
    out = {
        "experiment": "Exp1124",
        "title": "Unexpanded 15c Medieval Latin Abbreviations (CREMMA-Medieval-LAT) vs MS 408 on Minimal DFA, h2 Floor & FP8",
        "cremma_provenance": provenance,
        "part1_exact_hist_minimal_dfa": part1_dfa,
        "part2_core_vs_hapax_h2_cliff_and_fp8": part2_cliff,
        "summary": {
            "eva_hist_ms408_q": e_ms_q,
            "eva_hist_cremma_raw_q": e_cr_raw_q,
            "eva_hist_cremma_atomic_q": e_cr_at_q,
            "eva_hist_ud_latin_q": e_ud_q,
            "paleo_hist_ms408_q": p_ms_q,
            "paleo_hist_cremma_raw_q": p_cr_raw_q,
            "paleo_hist_cremma_atomic_q": p_cr_at_q,
            "paleo_hist_ud_latin_q": p_ud_q,
            "paleo_hist_celsus_q": p_cel_q,
            "paleo_ratio_cremma_atomic_over_ms408": round(p_cr_at_q / p_ms_q, 3),
            "paleo_ratio_cremma_raw_over_ms408": round(p_cr_raw_q / p_ms_q, 3),
            "w10291_cremma_raw_h2": w10_cr_raw["h2_all"],
            "w10291_cremma_atomic_h2": w10_cr_at["h2_all"],
            "w10291_ud_latin_h2": w10_ud["h2_all"],
            "w10291_cremma_raw_fp8": w10_cr_raw["passes_fp8"],
            "w10291_cremma_atomic_fp8": w10_cr_at["passes_fp8"],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1124()
    print("=== Exp1124 Summary ===")
    print(json.dumps(res["summary"], indent=2))
    for reg, d in res["part1_exact_hist_minimal_dfa"].items():
        print(f"\n[{reg}] n={d['n_target_types']} ch={d['total_chars']} meanLen={d['mean_word_len']}")
        for k, v in d["systems"].items():
            print(
                f"  {k:28s} |Sig|={v['alphabet_size']:3d} |Q|={v['min_dfa_states']:3d} |E|={v['min_dfa_edges']:3d} "
                f"Comp={v['trie_to_dfa_compression']:.2f}x MDL={v['mdl_bits_per_type']:.1f}b/t "
                f"Top3={v['top3_interior_path_share_sum']:.2f} S/P={v['suffix_to_prefix_merge_ratio']:.2f} "
                f"InD={v['mean_in_deg_nonstart']:.2f}"
            )
    for wlbl in ("W10291", "W5000"):
        print(f"\n[{wlbl} Core vs Hapax h2 Cliff & FP8]")
        for k, v in res["part2_core_vs_hapax_h2_cliff_and_fp8"][wlbl].items():
            print(
                f"  {k:28s} h2={v['h2_all']:.2f} (C={v['h2_core']:.2f},H={v['h2_hapax']:.2f},d={v['raw_gap_hapax_minus_core']:+.2f}) "
                f"LM({v['lm_h2_core']:.2f},{v['lm_h2_hapax']:.2f},{v['lm_gap']:+.2f}) "
                f"C3={v['hapax_core3gram_closure_pct']:.1f}% B={v['heaps_beta']:.3f} Hpx={v['hapax_type_pct']:.1f}% FP8={v['passes_fp8']}"
            )
