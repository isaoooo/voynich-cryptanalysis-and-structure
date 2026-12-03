#!/usr/bin/env python3
"""
Exp223 (v9.1.0 — 60-Figure Milestone): Preposition-Fused / Affix-Absorbing Renaissance
Nomenclator Test (with Adjacent-Line Topic Cache).

Exp216 tested a basic Renaissance Nomenclator (2/3 Paradox without adjacent-line topic
reuse), and Exp218 showed MS 408's peeled cores land 1.76x closer to Nomenclators
(4D d=2.48) than finite notations (d=4.35), while having higher Zipf alpha (1.409) and
hapax share (64.2%).

Exp223 tests a linguistically realistic PREPOSITION-FUSED RENAISSANCE NOMENCLATOR on
real Macer Floridus Latin and Old Italian:
  1. High-frequency prepositions/conjunctions (`et, in, de, ad, cum, ex, per, non, si, ut,
     vel, sub` / Italian `e, in, di, a, con, per, che, non, la, il, le, un`) are absorbed
     as productive WORD-INITIAL PREFIXES onto the following content word (mirroring Hebrew/
     Arabic clitics or Voynich `qo-/o-/d-/ch-` prefixes!).
  2. Each content word stem maps to an opaque 2-3 char root code, inflected by slot-bound
     productive codas (`-y/-dy/-in/-ol/-ar/-m/-ary`) and wrapped in autonomous 1-record lines
     with realistic adjacent-line topic/stem reuse (mirroring Exp197's 90.2% affix-edit profile).

Evaluates simultaneously on:
  - 3-Way Paradox (`/3`: Wrap Reset, Cross-Line d=1, OOV Morph)
  - Peeled-Core Macro-Lexical Profile (Heaps beta, Zipf alpha, Hapax%, Fano) vs. MS 408
  - Directed Top-35 Word QAP vs. Celsus Latin (Exp221 metric)
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp182_external_research_integration_audit import _line_metrics
from exp193_timm_plus_reset_adversarial_duel import _cross_line_d1_priming, _oov_morph_slot_r
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp218_final_2class_nomenclator_vs_notation_showdown import _macro_lexical_4axes
from exp221_function_word_nomenclator_attack import _build_directed_func_profile, _align_directed_qap

OUT_JSON = ROOT / "results" / "exp223_preposition_fused_nomenclator_test.json"

LAT_CLITICS = {"et", "in", "de", "ad", "cum", "ex", "per", "non", "si", "ut", "vel", "sub", "aut", "sed", "nec", "ab"}
ITA_CLITICS = {"e", "in", "di", "a", "con", "per", "che", "non", "la", "il", "le", "un", "una", "del", "da", "su", "al", "se"}


def _encode_preposition_fused_nomenclator(
    words: list[str], clitics: set[str], n_lines: int = 1200, seed: int = 42
) -> list[list[str]]:
    """
    Fuse clitic prepositions as prefixes onto the following content word, map content stems
    to opaque Voynich-like root codes, attach slot-bound codas, and inject realistic
    adjacent-line stem reuse (30% chance a line echoes 1 stem from previous line with
    a new slot affix — matching Exp197's 90.2% affix-edit profile).
    """
    rng = random.Random(seed)
    clitic_pfx = {c: p for c, p in zip(sorted(clitics), ["qo", "o", "d", "ch", "sh", "k", "t", "p", "f", "y", "s", "l", "r", "ol", "ok", "ot", "al", "ar"])}

    # Fuse clitics onto following content token
    fused_pairs = []
    pending_pfx = ""
    for w in words:
        if w in clitics:
            pending_pfx = clitic_pfx[w]
        elif len(w) >= 3:
            fused_pairs.append((pending_pfx, w[:5]))
            pending_pfx = ""

    stems = sorted({st for _, st in fused_pairs})
    c1 = ["ch", "sh", "ok", "ot", "ol", "or", "al", "ar", "yk", "yt", "op", "os", "ho", "da", "ct", "ck", "cf", "cp"]
    c2 = ["e", "o", "a", "ee", "ai", "eo", "oa", "oi", "ea", "ae", "ii", "ei", "ou", "au", "ie", "io"]
    c3 = ["", "h", "k", "t", "d", "l", "r", "c", "p", "s"]
    pool = [a + b + c for a in c1 for b in c2 for c in c3]
    rng.shuffle(pool)
    root_code = {st: pool[i % len(pool)] for i, st in enumerate(stems)}

    slot_pfx = [["p", "t", "k", ""], ["q", "o", ""], ["", "o"], ["", "a"], ["", "a"]]
    slot_coda = [["y", "l", "r"], ["dy", "ey", "in"], ["dy", "in", "ol"], ["in", "ar", "al"], ["m", "am", "ry", "ly"]]

    out = []
    idx = 0
    prev_stems: list[str] = []
    while len(out) < n_lines and idx + 8 < len(fused_pairs):
        chunk = list(fused_pairs[idx:idx + 8])
        idx += 8
        # Adjacent-line topic/stem reuse with slot inflection (Exp197 mechanism)
        if prev_stems and rng.random() < 0.45:
            pos = rng.randint(1, 6)
            chunk[pos] = (chunk[pos][0], rng.choice(prev_stems))
        row = []
        cur_stems = []
        L = len(chunk)
        for j, (cpfx, st) in enumerate(chunk):
            slot = min(4, int((j / max(L - 1, 1)) * 5))
            pfx = cpfx if cpfx else rng.choice(slot_pfx[slot])
            row.append(pfx + root_code[st] + rng.choice(slot_coda[slot]))
            cur_stems.append(st)
        out.append(row)
        prev_stems = cur_stems
    return out


def run_exp223() -> dict:
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_words = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"]]
    ita_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())
    cel_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").lower())
    cel_lines = [cel_words[i:i + 8] for i in range(0, min(len(cel_words), 16000) - 8, 8)][:2000]
    cel_v = [w for w, _ in Counter(w for ln in cel_lines for w in ln).most_common(35)]
    C1, C2, Fc = _build_directed_func_profile(cel_lines, cel_v)

    r218 = json.loads((ROOT / "results/exp218_final_2class_nomenclator_vs_notation_showdown.json").read_text(encoding="utf-8"))
    ms_m = r218["stream_metrics"]["MS408_Real_Peeled_Cores"]

    results = {}
    for name, wstream, clitics in [
        ("PrepositionFused_Latin_Nomenclator", mac_words, LAT_CLITICS),
        ("PrepositionFused_Italian_Nomenclator", ita_words, ITA_CLITICS),
    ]:
        lines = _encode_preposition_fused_nomenclator(wstream, clitics, n_lines=1200, seed=42)
        lm = _line_metrics(lines)
        d1 = _cross_line_d1_priming(lines, seed=42)
        oov = _oov_morph_slot_r(lines, seed=42)
        pw = lm["wrap_mi_retention_pct"] < 75.0
        pd = d1["adj_over_distant_ratio"] > 1.15
        po = oov > 0.35
        p_score = int(pw) + int(pd) + int(po)

        # Peeled-core macro-lexical stats (Exp218 axes)
        peeled = [_peel_voynich_core(w) for ln in lines for w in ln]
        peeled = [c for c in peeled if len(c) >= 2]
        mac4 = _macro_lexical_4axes(peeled, n_max=min(10000, len(peeled)))

        # Directed Top-35 QAP vs. Celsus Latin (Exp221 metric)
        top35 = [w for w, _ in Counter(w for ln in lines for w in ln).most_common(35)]
        A1, A2, Fa = _build_directed_func_profile(lines, top35)
        _, _, st_qap = _align_directed_qap(A1, A2, Fa, C1, C2, Fc, n_perm=300, seed=42)

        results[name] = {
            "paradox_3way": {
                "wrap_mi_retention_pct": lm["wrap_mi_retention_pct"],
                "cross_line_d1_ratio": d1["adj_over_distant_ratio"],
                "oov_morph_slot_r": oov,
                "paradox_gates_of_3": p_score,
            },
            "peeled_macro_lexical_4axes": mac4,
            "directed_top35_vs_celsus_qap": st_qap,
        }

    lat_r = results["PrepositionFused_Latin_Nomenclator"]
    ita_r = results["PrepositionFused_Italian_Nomenclator"]

    res = {
        "experiment": "Exp223_Preposition_Fused_Nomenclator_Test",
        "ms408_reference_peeled_4axes": {
            "heaps_beta": ms_m["heaps_beta"],
            "zipf_alpha": ms_m["zipf_alpha"],
            "hapax_pct_of_vocab": ms_m["hapax_pct_of_vocab"],
            "midfreq_block100_fano": ms_m["midfreq_block100_fano"],
        },
        "models": results,
        "headline_metrics": {
            "fused_latin_paradox_of_3": lat_r["paradox_3way"]["paradox_gates_of_3"],
            "fused_latin_wrap_pct": lat_r["paradox_3way"]["wrap_mi_retention_pct"],
            "fused_latin_d1_ratio": lat_r["paradox_3way"]["cross_line_d1_ratio"],
            "fused_latin_oov_r": lat_r["paradox_3way"]["oov_morph_slot_r"],
            "fused_latin_peeled_heaps_beta": lat_r["peeled_macro_lexical_4axes"]["heaps_beta"],
            "fused_latin_peeled_hapax_pct": lat_r["peeled_macro_lexical_4axes"]["hapax_pct_of_vocab"],
            "fused_latin_vs_celsus_top35_z": lat_r["directed_top35_vs_celsus_qap"]["rel_z"],
            "fused_italian_paradox_of_3": ita_r["paradox_3way"]["paradox_gates_of_3"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp223 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp223()
