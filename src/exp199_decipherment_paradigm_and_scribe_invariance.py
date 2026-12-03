#!/usr/bin/env python3
"""
Exp199: Per-Scribe/Dialect 3-Way Paradox Invariance, 10-Corpus Arena & Decipherment-Oriented
Slot-Coda Peeling Paradigm Alignment.

Part A — Per-Scribe & Per-Dialect 3-Way Paradox Invariance + 10-Corpus Arena:
  Tests whether MS 408's 3-Way Paradox (Wrap < 75%, Cross-Line d=1 > 1.15x, OOV r > 0.35)
  holds independently within Davis Scribe 1, Scribe 2, Scribe 3, Currier A, and Currier B
  (ruling out multi-scribe mixture artifacts), and adds Real Medieval Latin Herbal Verse
  (Macer Floridus) + Real Apicius Latin Recipes to complete a 10-corpus Paradox Arena.

Part B — Decipherment Attack: Does Peeling Productive Slot-Codas Unlock Cross-Lingual Alignment?
  Motivated by Exp197 (where surface words = [Slot-Prefix] + [Content-Root] + [Slot-Coda]):
  1. Extracts MS 408's Top-20 Multi-Form Inflectional Paradigms (content cores taking >= 4
     distinct slot-bound surface forms) with section distributions & slot profiles.
  2. Compares Raw Surface Co-Occurrence PMI Spectral Geometry vs. Slot-Peeled Content-Core
     PMI Spectral Geometry against Medieval Latin (Macer Floridus + Celsus) and Old Italian,
     calibrated on a Positive Control (Slot-Inflected Encrypted Latin from Exp197's encoder!).
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp182_external_research_integration_audit import _line_metrics
from exp193_timm_plus_reset_adversarial_duel import _cross_line_d1_priming, _oov_morph_slot_r

OUT_JSON = ROOT / "results" / "exp199_decipherment_paradigm_and_scribe_invariance.json"

# Productive slot-coda suffixes & prefixes identified in Exp73/Exp80/Exp102/Exp197
SLOT_CODAS = ["eedy", "edy", "ody", "ain", "aiin", "iin", "ary", "aly", "am", "ym", "dy", "ey", "hy", "ky", "ty", "in", "ol", "or", "al", "ar", "y", "m", "n", "l", "r", "g"]
SLOT_PREFIXES = ["qok", "qot", "qo", "ok", "ot", "ch", "sh", "cth", "ckh", "cph", "cfh", "p", "t", "k", "f", "d", "s", "y"]


def _peel_voynich_core(w: str) -> str:
    """Peel productive slot-bound prefix & coda to expose the inner content core."""
    s = w
    for c in SLOT_CODAS:
        if s.endswith(c) and len(s) - len(c) >= 2:
            s = s[:-len(c)]
            break
    for p in SLOT_PREFIXES:
        if s.startswith(p) and len(s) - len(p) >= 2:
            s = s[len(p):]
            break
    return s


def _eval_paradox(lines: list[list[str]]) -> dict:
    lm = _line_metrics(lines)
    d1 = _cross_line_d1_priming(lines)
    oov = _oov_morph_slot_r(lines)
    pw = lm["wrap_mi_retention_pct"] < 75.0
    pd = d1["adj_over_distant_ratio"] > 1.15
    po = oov > 0.35
    return {
        "n_lines": len(lines),
        "wrap_mi_retention_pct": lm["wrap_mi_retention_pct"],
        "cross_line_d1_ratio": d1["adj_over_distant_ratio"],
        "oov_morph_slot_r": oov,
        "paradox_gates_passed_of_3": int(pw) + int(pd) + int(po),
    }


def _top_k_pmi_eigenspectrum(lines: list[list[str]], k: int = 40) -> np.ndarray:
    """Compute sorted singular-value spectrum + degree-normalized PMI distribution of top-K tokens."""
    cnt = Counter(w for ln in lines for w in ln if len(w) >= 2)
    vocab = [w for w, _ in cnt.most_common(k)]
    v2i = {w: i for i, w in enumerate(vocab)}
    M = np.zeros((k, k), dtype=float)
    for ln in lines:
        idxs = [v2i[w] for w in ln if w in v2i]
        for a in range(len(idxs)):
            for b in range(a + 1, min(a + 4, len(idxs))):
                M[idxs[a], idxs[b]] += 1.0
                M[idxs[b], idxs[a]] += 1.0
    tot = M.sum() + 1e-12
    row_s = M.sum(axis=1, keepdims=True) + 1e-12
    col_s = M.sum(axis=0, keepdims=True) + 1e-12
    pmi = np.maximum(0.0, np.log2((M * tot) / (row_s * col_s) + 1e-12))
    # Normalized eigenvalues of symmetric PPMI graph (captures relational topology invariant to word labels!)
    sv = np.linalg.svd(pmi, compute_uv=False)
    sv = sv / (np.linalg.norm(sv) + 1e-12)
    return sv[:20]


def _make_slot_inflected_latin_posctrl(lat_lines: list[list[str]], seed: int = 42) -> list[list[str]]:
    """Encrypt real Macer Latin words with a bijective stem cipher + productive slot-bound codas."""
    rng = random.Random(seed)
    vocab = sorted({w for ln in lat_lines for w in ln if len(w) >= 2})
    # Assign deterministic opaque 4-char core to each Latin word
    alpha = "abcdefghiklmnopqrstuy"
    stem_map = {w: "".join(rng.choices(alpha, k=4)) for w in vocab}
    codas = ["y", "dy", "in", "ol", "m"]
    out = []
    for ln in lat_lines:
        row = []
        L = len(ln)
        for j, w in enumerate(ln):
            if w not in stem_map:
                continue
            slot = min(4, int((j / max(L - 1, 1)) * 5))
            row.append(stem_map[w] + codas[slot])
        if len(row) >= 2:
            out.append(row)
    return out


def run_exp199() -> dict:
    # Load MS 408 with folio/scribe/dialect metadata
    lines_obj, _, folio_meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    # Build per-scribe & per-dialect prose lines
    by_group: dict[str, list[list[str]]] = defaultdict(list)
    all_prose_lines = []
    core_forms: dict[str, Counter] = defaultdict(Counter)
    core_sections: dict[str, Counter] = defaultdict(Counter)
    core_slots: dict[str, list[float]] = defaultdict(list)

    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        cur = ln.language
        scr = str(ln.hand)
        sec = ln.section
        toks = [t.word for t in ln.tokens if t.word.isalpha()]
        if len(toks) < 3:
            continue
        all_prose_lines.append(toks)
        if scr in ("1", "2", "3"):
            by_group[f"Davis_Scribe_{scr}"].append(toks)
        if cur in ("A", "B"):
            by_group[f"Currier_{cur}"].append(toks)
        L = len(toks)
        for j, w in enumerate(toks):
            if len(w) >= 3:
                c = _peel_voynich_core(w)
                core_forms[c][w] += 1
                core_sections[c][sec] += 1
                core_slots[c].append(j / max(L - 1, 1))

    partA_scribes = {}
    for gname in ["Davis_Scribe_1", "Davis_Scribe_2", "Davis_Scribe_3", "Currier_A", "Currier_B"]:
        lns = by_group[gname][:1200]
        partA_scribes[gname] = _eval_paradox(lns)

    # Load Macer Floridus & Apicius from bundled medieval_herbal_and_recipe_latin.json
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    corp_dict = med_lat["corpora"]
    macer_raw = corp_dict.get("Macer_Floridus_DeViribusHerbarum_11c", "")
    apicius_raw = corp_dict.get("Apicius_DeReCoquinaria_LibriI_III", "")

    def _to_lines(txt: str, max_l: int = 1200) -> list[list[str]]:
        if isinstance(txt, list):
            txt = "\n".join(str(x) for x in txt)
        out = []
        for raw_ln in str(txt).splitlines():
            w = re.findall(r"[a-z]+", raw_ln.lower())
            if len(w) >= 3:
                out.append(w)
        if len(out) < 50:
            ws = re.findall(r"[a-z]+", str(txt).lower())
            out = [ws[i:i + 8] for i in range(0, len(ws) - 8, 8)]
        return out[:max_l]

    macer_lines = _to_lines(macer_raw, 1200)
    apicius_lines = _to_lines(apicius_raw, 1200)
    partA_extra_external = {
        "Macer_Floridus_11c_Latin_Verse": _eval_paradox(macer_lines),
        "Apicius_Latin_Recipes": _eval_paradox(apicius_lines),
    }

    # Part B: Decipherment-Oriented Slot-Coda Peeling & Spectral PMI Alignment
    # 1. Top-15 Productive Multi-Form Content Paradigms in MS 408
    paradigms = []
    for core, fcnt in core_forms.items():
        if len(core) < 2 or len(fcnt) < 4:
            continue
        tot = sum(fcnt.values())
        if tot < 30:
            continue
        top_sec = core_sections[core].most_common(1)[0]
        sec_share = round(100.0 * top_sec[1] / tot, 1)
        paradigms.append({
            "peeled_core": core,
            "total_tokens": tot,
            "n_surface_forms": len(fcnt),
            "top4_forms": [w for w, _ in fcnt.most_common(4)],
            "dominant_section": top_sec[0],
            "dominant_section_pct": sec_share,
            "mean_line_slot": round(float(np.mean(core_slots[core])), 3),
        })
    paradigms.sort(key=lambda x: -x["total_tokens"])

    # 2. Spectral PMI Alignment: Raw vs. Peeled on Positive Control (Slot-Inflected Encrypted Latin) & Real MS 408
    # Reference natural-language target: Macer Floridus Latin + Old Italian
    ital_w = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())
    ital_lines = [ital_w[i:i + 8] for i in range(0, min(len(ital_w), 9600) - 8, 8)]

    spec_macer = _top_k_pmi_eigenspectrum(macer_lines)
    spec_ital = _top_k_pmi_eigenspectrum(ital_lines)

    # Positive Control: Slot-Inflected Encrypted Macer Latin
    enc_macer_raw = _make_slot_inflected_latin_posctrl(macer_lines)
    enc_macer_peeled = [[w[:4] for w in ln] for ln in enc_macer_raw]
    spec_pos_raw = _top_k_pmi_eigenspectrum(enc_macer_raw)
    spec_pos_peeled = _top_k_pmi_eigenspectrum(enc_macer_peeled)

    pos_raw_cos = float(np.dot(spec_pos_raw, spec_macer))
    pos_peeled_cos = float(np.dot(spec_pos_peeled, spec_macer))

    # Real MS 408 Raw vs. Slot-Peeled Content Cores
    ms_raw_1200 = all_prose_lines[:1200]
    ms_peeled_1200 = [[_peel_voynich_core(w) for w in ln if len(w) >= 3] for ln in ms_raw_1200]
    spec_ms_raw = _top_k_pmi_eigenspectrum(ms_raw_1200)
    spec_ms_peeled = _top_k_pmi_eigenspectrum(ms_peeled_1200)

    ms_raw_vs_macer = float(np.dot(spec_ms_raw, spec_macer))
    ms_peeled_vs_macer = float(np.dot(spec_ms_peeled, spec_macer))
    ms_raw_vs_ital = float(np.dot(spec_ms_raw, spec_ital))
    ms_peeled_vs_ital = float(np.dot(spec_ms_peeled, spec_ital))

    n_scribes_pass_3 = sum(1 for k, v in partA_scribes.items() if v["paradox_gates_passed_of_3"] == 3)

    res = {
        "experiment": "Exp199_PerScribe_3Way_Invariance_and_Decipherment_Peeling_Audit",
        "partA_per_scribe_and_dialect_3way_paradox": partA_scribes,
        "partA_extra_historical_corpora": partA_extra_external,
        "partB_top15_multi_form_content_paradigms": paradigms[:15],
        "partB_peeling_spectral_pmi_alignment": {
            "PosCtrl_SlotInflected_Latin_raw_vs_Macer_cos": round(pos_raw_cos, 4),
            "PosCtrl_SlotInflected_Latin_peeled_vs_Macer_cos": round(pos_peeled_cos, 4),
            "PosCtrl_peeling_gain": round(pos_peeled_cos - pos_raw_cos, 4),
            "MS408_raw_vs_Macer_cos": round(ms_raw_vs_macer, 4),
            "MS408_peeled_vs_Macer_cos": round(ms_peeled_vs_macer, 4),
            "MS408_peeling_gain_vs_Macer": round(ms_peeled_vs_macer - ms_raw_vs_macer, 4),
            "MS408_raw_vs_OldItalian_cos": round(ms_raw_vs_ital, 4),
            "MS408_peeled_vs_OldItalian_cos": round(ms_peeled_vs_ital, 4),
        },
        "headline_metrics": {
            "n_scribe_dialect_subsets_passing_3of3": n_scribes_pass_3,
            "macer_paradox_gates_of_3": partA_extra_external["Macer_Floridus_11c_Latin_Verse"]["paradox_gates_passed_of_3"],
            "apicius_paradox_gates_of_3": partA_extra_external["Apicius_Latin_Recipes"]["paradox_gates_passed_of_3"],
            "n_multi_form_paradigms_found": len(paradigms),
            "posctrl_peeling_gain": round(pos_peeled_cos - pos_raw_cos, 4),
            "ms408_peeling_gain_vs_macer": round(ms_peeled_vs_macer - ms_raw_vs_macer, 4),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp199 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp199()
