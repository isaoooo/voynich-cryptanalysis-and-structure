#!/usr/bin/env python3
"""
Exp217: Definitive 12-Cipher & Language Hypothesis Elimination Scorecard (Exp1–Exp216).

Synthesizes every major decipherment & encoding hypothesis quantitatively audited with
positive controls across the entire 217-experiment suite into a single machine-readable
elimination ledger separating:
  - FALSIFIED (10 hypotheses: Naibbe, Monoalphabetic, Homophonic Char, Polyalphabetic/Alberti,
    1:1 Syllabic, 2:1 Homophonic Syllabic, Consonant Abjad, Sorted-Letter Anagram, Bax 2014
    Phonetic Key, Antenore EVA->Abjad Key)
  - SURVIVING / COMPATIBLE (2 formal classes: Productive-Affix Renaissance Nomenclator &
    Non-Linguistic Structured Recording/Notation System — formally indistinguishable without
    external bilingual cribs!).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "results" / "exp217_12cipher_elimination_scorecard.json"


def run_exp217() -> dict:
    r203 = json.loads((ROOT / "results/exp203_zodiac_latin_month_deep_audit.json").read_text(encoding="utf-8"))
    r211 = json.loads((ROOT / "results/exp211_full_corpus_block_syllable_qap.json").read_text(encoding="utf-8"))
    r214 = json.loads((ROOT / "results/exp214_external_keys_and_homophonic_multiscript_showdown.json").read_text(encoding="utf-8"))
    r215 = json.loads((ROOT / "results/exp215_sorted_letter_anagram_cipher_audit.json").read_text(encoding="utf-8"))
    r216 = json.loads((ROOT / "results/exp216_renaissance_nomenclator_cipher_test.json").read_text(encoding="utf-8"))

    scorecard = [
        {"id": 1, "hypothesis": "Greshko (2025) Naibbe Substitution", "exp": "Exp1/196", "posctrl": "21.8-33.9% Latin/Ita", "ms408_result": "0.5-0.8% noise; 0/3 Paradox", "status": "FALSIFIED"},
        {"id": 2, "hypothesis": "Monoalphabetic Latin/Italian Cipher", "exp": "Exp152/203", "posctrl": "94.5% Zodiac LOFO", "ms408_result": "Ring-Start p=0.960; 0/3 Wrap", "status": "FALSIFIED"},
        {"id": 3, "hypothesis": "Homophonic Character Cipher", "exp": "Exp106/152", "posctrl": "57.5% neural char", "ms408_result": "6.3% (=noise 5.8%)", "status": "FALSIFIED"},
        {"id": 4, "hypothesis": "Polyalphabetic / Alberti Cipher", "exp": "Exp106/113", "posctrl": "8-invariant signature", "ms408_result": "Fails H2, OOV & Wrap", "status": "FALSIFIED"},
        {"id": 5, "hypothesis": "1:1 Bijective Syllabic Cipher", "exp": "Exp211", "posctrl": f"{r211['headline_metrics']['posctrl_syllable_top1_pct']:.1f}% Top-1 (z=+7.24)", "ms408_result": f"Latin z={r211['headline_metrics']['ms408_vs_latin_syl_z']:+.2f}, Ita -0.96", "status": "FALSIFIED"},
        {"id": 6, "hypothesis": "2:1 Homophonic Syllable Cipher", "exp": "Exp214", "posctrl": f"Control z={r214['headline_metrics']['homophonic_2to1_latin_z']:+.2f}", "ms408_result": f"len>=3 Latin z={r214['headline_metrics']['ms408_vs_latin_syl_z']:+.2f}", "status": "FALSIFIED"},
        {"id": 7, "hypothesis": "Consonant-Only Latin/Semitic Abjad", "exp": "Exp203/214", "posctrl": "PosCtrl verified", "ms408_result": f"Zodiac p=0.918; 10k z={r214['headline_metrics']['ms408_vs_latin_abjad_z']:+.2f}", "status": "FALSIFIED"},
        {"id": 8, "hypothesis": "Sorted-Letter / Intra-Word Anagram", "exp": "Exp215", "posctrl": f"{r215['headline_metrics']['posctrl_anagram_char_recovery_pct']:.1f}% char (z={r215['headline_metrics']['posctrl_anagram_z']:+.2f})", "ms408_result": f"Sorted Lat {r215['headline_metrics']['sorted_latin_paradox_of_3']}/3; QAP z={r215['headline_metrics']['ms408_vs_latin_anagram_z']:+.2f}", "status": "FALSIFIED"},
        {"id": 9, "hypothesis": "Stephen Bax (2014) Phonetic Key", "exp": "Exp214", "posctrl": "100.0% true-key hits", "ms408_result": f"{r214['headline_metrics']['bax_2014_latin_hit_pct']:.1f}% hits (p={r214['headline_metrics']['bax_2014_latin_p']:.3f})", "status": "FALSIFIED"},
        {"id": 10, "hypothesis": "Antenore EVA->Abjad Key", "exp": "Exp214", "posctrl": "100.0% true-key hits", "ms408_result": f"{r214['headline_metrics']['antenore_abjad_hit_pct']:.1f}% hits (p={r214['headline_metrics']['antenore_abjad_p']:.3f})", "status": "FALSIFIED"},
        {"id": 11, "hypothesis": "Productive-Affix Renaissance Nomenclator", "exp": "Exp197/216", "posctrl": f"{r216['headline_metrics']['nomenclator_paradox_of_3']}/3 Paradox; Block z={r216['headline_metrics']['nomenclator_block_vs_latin_z']:+.2f}", "ms408_result": "Matches 3/3 Paradox + block null", "status": "SURVIVING_COMPATIBLE"},
        {"id": 12, "hypothesis": "Structured Non-Linguistic Notation", "exp": "Exp162/180", "posctrl": "ABC/SMILES beat 9 langs", "ms408_result": "Workshop C #1 (6/6 Arena)", "status": "SURVIVING_COMPATIBLE"},
    ]

    n_fals = sum(1 for row in scorecard if row["status"] == "FALSIFIED")
    n_surv = sum(1 for row in scorecard if row["status"] == "SURVIVING_COMPATIBLE")

    res = {
        "experiment": "Exp217_Definitive_12Cipher_Elimination_Scorecard",
        "n_hypotheses_audited": len(scorecard),
        "n_falsified": n_fals,
        "n_surviving_compatible": n_surv,
        "scorecard": scorecard,
        "headline_metrics": {
            "n_hypotheses_audited": len(scorecard),
            "n_falsified": n_fals,
            "n_surviving_compatible": n_surv,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp217 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp217()
