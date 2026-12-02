#!/usr/bin/env python3
"""
Exp180: 5-Workshop Blind Manuscript Genesis Showdown (Adding External Challenger
6-Table Verbose Workshop Cipher) on LOCKED_TEST_Q {J,L,N,P,R,S,T}.

Consumes `data/ms408_colab_gpu_v770_suite.json` and produces
`results/exp180_five_workshop_showdown.json`.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "data" / "ms408_colab_gpu_v770_suite.json"
OUT_JSON = ROOT / "results" / "exp180_five_workshop_showdown.json"


def run_exp180() -> dict:
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    d = raw["exp180_5workshop_showdown"]
    ws = d["workshops"]
    ref = d["real_ms408_locked_test_reference"]

    ranking = sorted(ws.keys(), key=lambda k: ws[k]["locked_9d_dist"])
    out = {
        "experiment": "Exp180_Five_Workshop_Blind_Showdown_w_6Table_Verbose_Cipher",
        "gpu_device": raw["gpu_device"],
        "real_ms408_locked_test_reference": ref,
        "workshopC_best_genome": d["workshopC_best_genome"],
        "workshopE_best_params": d["workshopE_best_params"],
        "workshops": ws,
        "ranking_by_locked_9d_dist": ranking,
        "winner_locked_test": d["winner_locked_test"],
        "headline_metrics": {
            "winner": d["winner_locked_test"],
            "workshopC_9d_dist": ws["WorkshopC_Evolved_Structured_Notation"]["locked_9d_dist"],
            "workshopE_6table_9d_dist": ws["WorkshopE_6Table_Verbose_Cipher"]["locked_9d_dist"],
            "workshopC_ecc_correct_pct": ws["WorkshopC_Evolved_Structured_Notation"]["ecc_blind_sub_correct_pct"],
            "workshopE_6table_ecc_correct_pct": ws["WorkshopE_6Table_Verbose_Cipher"]["ecc_blind_sub_correct_pct"],
            "real_ms408_ecc_correct_pct": ref["ecc_blind_sub_correct_pct"],
            "workshopC_bpc": ws["WorkshopC_Evolved_Structured_Notation"]["char_3gram_bpc"],
            "workshopE_6table_bpc": ws["WorkshopE_6Table_Verbose_Cipher"]["char_3gram_bpc"],
            "real_ms408_bpc": ref["char_3gram_bpc"],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp180 saved ->", OUT_JSON.name, out["headline_metrics"])
    return out


if __name__ == "__main__":
    run_exp180()
