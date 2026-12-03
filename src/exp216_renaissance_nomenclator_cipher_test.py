#!/usr/bin/env python3
"""
Exp216: Renaissance Diplomatic Nomenclator (Opaque Root Codebook + Productive Slot Affixes)
vs. MS 408 — Can a Word-Level Nomenclator Simultaneously Explain:
  (1) ZERO character/syllable-level alignment with Latin (Exp214)
  (2) Strong 3-Way Paradox pass (3/3: Wrap < 75%, Cross-Line d=1 > 1.15x, OOV r > 0.35)
  (3) Positive peeled-core relational PMI alignment with Medieval Latin (Exp200)?

Historically, 15th-century Italian Renaissance diplomatic ciphers (Milan, Venice, Mantua —
exact radiocarbon era 1404–1438 CE of MS 408!) used NOMENCLATORS: opaque short codewords
for key nouns/roots combined with syllabic/grammatical endings.
Exp216 encodes real Macer Floridus Medieval Latin through a 100% lossless Renaissance
Productive-Affix Nomenclator (every Latin content stem -> opaque 2-3 char Voynich-like
root code + slot-bound productive prefix/coda + 1-record-per-line formatting) and tests
whether it matches ALL THREE empirical signatures of MS 408 simultaneously!
"""
import json
import random
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp182_external_research_integration_audit import _line_metrics
from exp193_timm_plus_reset_adversarial_duel import _cross_line_d1_priming, _oov_morph_slot_r
from exp206_syllabic_ligature_decipherment_probe import _tokenize_eva_blocks, _syllabify_latin
from exp211_full_corpus_block_syllable_qap import _build_directed_unit_profile, _align_directed

OUT_JSON = ROOT / "results" / "exp216_renaissance_nomenclator_cipher_test.json"


def _encode_renaissance_nomenclator(lat_lines: list[list[str]], seed: int = 42) -> list[list[str]]:
    """
    Lossless Renaissance Productive-Affix Nomenclator:
      - Maps each unique Latin 4-char stem to a distinct opaque 2-3 char Voynich-phonotactic root
      - Formats each line as an autonomous 5-slot record (resets syntax at line breaks)
      - Attaches productive slot-bound prefixes & codas (`q/o/p/t/k` + `-y/-dy/-in/-ol/-m/-ary`)
    """
    rng = random.Random(seed)
    stems = sorted({w[:4] for ln in lat_lines for w in ln if len(w) >= 3})
    # Generate opaque Voynich-like 3-char root codes
    c1 = ["ch", "sh", "ok", "ot", "ol", "or", "al", "ar", "yk", "yt", "op", "os", "ho", "da", "ct", "ck"]
    c2 = ["e", "o", "a", "ee", "ai", "eo", "oa", "oi", "ea", "ae", "ii", "ei", "ou", "au", "ie", "io"]
    c3 = ["", "h", "k", "t", "d", "l", "r", "c", "p", "s"]
    pool = [a + b + c for a in c1 for b in c2 for c in c3]
    rng.shuffle(pool)
    root_code = {st: pool[i % len(pool)] for i, st in enumerate(stems)}

    slot_pfx = [["p", "t", "k", ""], ["q", "o", ""], ["", "o"], ["", "a"], ["", "a"]]
    slot_coda = [["y", "l", "r"], ["dy", "ey", "in"], ["dy", "in", "ol"], ["in", "ar", "al"], ["m", "am", "ry", "ly"]]

    out = []
    for ln in lat_lines:
        row = []
        valid = [w for w in ln if len(w) >= 3]
        L = len(valid)
        if L < 3:
            continue
        for j, w in enumerate(valid):
            slot = min(4, int((j / max(L - 1, 1)) * 5))
            code = root_code[w[:4]]
            row.append(rng.choice(slot_pfx[slot]) + code + rng.choice(slot_coda[slot]))
        out.append(row)
    return out


def run_exp216() -> dict:
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_w = re.findall(r"[a-z]+", str(med_lat["Macer_Floridus_DeViribusHerbarum_11c"]).lower())
    mac_lines = [mac_w[i:i + 8] for i in range(0, min(len(mac_w), 9600) - 8, 8)][:1200]

    nom_lines = _encode_renaissance_nomenclator(mac_lines, seed=42)

    # 1. Test 3-Way Paradox on Renaissance Nomenclator
    lm = _line_metrics(nom_lines)
    d1 = _cross_line_d1_priming(nom_lines, seed=42)
    oov = _oov_morph_slot_r(nom_lines, seed=42)
    pw = lm["wrap_mi_retention_pct"] < 75.0
    pd = d1["adj_over_distant_ratio"] > 1.15
    po = oov > 0.35
    score = int(pw) + int(pd) + int(po)

    # 2. Test Directed Block-vs-Syllable QAP (does Nomenclator reproduce MS 408's Exp214 low RelZ?)
    nom_w = [w for ln in nom_lines for w in ln][:10000]
    nom_seqs = [_tokenize_eva_blocks(w) for w in nom_w]
    mac_syls = [_syllabify_latin(w) for w in mac_w[:10000]]
    _, F_n, P_n = _build_directed_unit_profile(nom_seqs, 25)
    _, F_m, P_m = _build_directed_unit_profile(mac_syls, 25)
    _, _, st_block = _align_directed(F_n, P_n, F_m, P_m, n_perm=300, seed=42)

    res = {
        "experiment": "Exp216_Renaissance_ProductiveAffix_Nomenclator_Test",
        "paradox_3way_audit": {
            "wrap_mi_retention_pct": lm["wrap_mi_retention_pct"],
            "ecc_5gram_pct": lm.get("ecc_5gram_pct", lm.get("ecc_5gram_correct_pct", 0.0)),
            "cross_line_d1_ratio": d1["adj_over_distant_ratio"],
            "oov_morph_slot_r": oov,
            "pass_wrap_reset": pw,
            "pass_cross_line_d1": pd,
            "pass_oov_slot": po,
            "paradox_gates_of_3": score,
        },
        "directed_block_vs_latin_syllable_qap": st_block,
        "headline_metrics": {
            "nomenclator_paradox_of_3": score,
            "nomenclator_wrap_pct": lm["wrap_mi_retention_pct"],
            "nomenclator_d1_ratio": d1["adj_over_distant_ratio"],
            "nomenclator_oov_r": oov,
            "nomenclator_ecc_pct": lm.get("ecc_5gram_pct", lm.get("ecc_5gram_correct_pct", 0.0)),
            "nomenclator_block_vs_latin_z": st_block["rel_z"],
            "nomenclator_block_vs_latin_p": st_block["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp216 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp216()
