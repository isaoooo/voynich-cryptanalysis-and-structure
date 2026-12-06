#!/usr/bin/env python3
"""
Exp628 (Physical-Anchor Decipherment Confrontation / 勝負手):
All 6 Physical Diagram Label Classes (`Lc` Pharma Jars, `Lf` Plant Parts, `Lz` Zodiac Nymphs,
`Ln` Balneo Nymphs, `Lt` Balneo Tubes, `Ls` Stars) Mapped Directly Onto Currier-B's 2-Register Axis
(`Comm A [-edy/qo-]` vs `Comm B [ol/ar/al/or/aiin/-ey]`), Including Same-Page Scribe-2 Balneo Control!

Prior-check context (src/check_prior_experiments.py):
  - Graduating beyond Top-15 QAP (closed cleanly in Exp625), directly anchors Currier-B's
    2-register axis (`Comm A` vs `Comm B`, Exp617/621/623) to MS 408's concrete physical diagrams!
  - Tests whether physical object/entity labels (`Lc`, `Lf`, `Lz`, `Ln`, `Lt`, `Ls`) map
    overwhelmingly onto `Comm B` (nominal/object register) while rejecting `Comm A` (`-edy/qo-`
    action/predicate register) — BOTH globally vs Currier-B prose AND strictly within-section
    on the EXACT same Scribe-2 Currier-B Balneo folios (`Ln/Lt` labels vs Balneo `@P` prose)!
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp628_physical_diagram_labels_mapped_onto_currier_b_2register_axis.json"


def _is_comm_a(w: str) -> bool:
    return w.startswith("qo") or w.endswith("edy")


def _is_comm_b(w: str) -> bool:
    return (not _is_comm_a(w)) and w.endswith(("aiin", "ain", "in", "ol", "al", "or", "ar", "ey"))


def _summarize(words: list[str], ref_a: int, ref_b: int) -> dict:
    n = len(words)
    na = sum(1 for w in words if _is_comm_a(w))
    nb = sum(1 for w in words if _is_comm_b(w))
    nqo = sum(1 for w in words if w.startswith("qo"))
    nedy = sum(1 for w in words if w.endswith("edy"))
    nin = sum(1 for w in words if w.endswith(("aiin", "ain", "in")))
    nol = sum(1 for w in words if w.endswith(("ol", "al")))
    nor = sum(1 for w in words if w.endswith(("or", "ar")))
    ney = sum(1 for w in words if w.endswith("ey"))

    a_share = na / max(na + nb, 1)
    r_score = (na - nb) / max(na + nb, 1)
    orv, pv = fisher_exact([[na, nb], [ref_a, ref_b]]) if (na + nb) > 0 else (1.0, 1.0)
    return {
        "n_tokens": n,
        "n_commA": na,
        "n_commB": nb,
        "commA_share_of_AB_pct": round(100.0 * a_share, 2),
        "commB_share_of_AB_pct": round(100.0 * (1.0 - a_share), 2),
        "register_score_R": round(r_score, 4),
        "breakdown_pct": {
            "P:qo": round(100.0 * nqo / max(n, 1), 2),
            "S:edy": round(100.0 * nedy / max(n, 1), 2),
            "S:in": round(100.0 * nin / max(n, 1), 2),
            "S:ol/al": round(100.0 * nol / max(n, 1), 2),
            "S:or/ar": round(100.0 * nor / max(n, 1), 2),
            "S:ey": round(100.0 * ney / max(n, 1), 2),
        },
        "fisher_or_commA_vs_ref": round(float(orv), 3),
        "fisher_p_vs_ref": float(f"{pv:.3e}"),
    }


def run_exp628() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    prose_b, prose_bal, prose_a = [], [], []
    labels = defaultdict(list)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if "P" in lt:
            if str(ln.language) == "B":
                prose_b.extend(ws)
                if ln.section == "B":
                    prose_bal.extend(ws)
            elif str(ln.language) == "A":
                prose_a.extend(ws)
        elif "L" in lt:
            if lt.endswith("Lc"):
                labels["Lc_Pharma_Jars"].extend(ws)
            elif lt.endswith("Lf"):
                labels["Lf_Pharma_Plants"].extend(ws)
            elif lt.endswith("Lz"):
                labels["Lz_Zodiac_Nymphs"].extend(ws)
            elif lt.endswith("Ln"):
                labels["Ln_Balneo_Nymphs"].extend(ws)
            elif lt.endswith("Lt"):
                labels["Lt_Balneo_Tubes"].extend(ws)
            elif lt.endswith("Ls"):
                labels["Ls_Star_Labels"].extend(ws)

    ref_b_a = sum(1 for w in prose_b if _is_comm_a(w))
    ref_b_b = sum(1 for w in prose_b if _is_comm_b(w))
    ref_bal_a = sum(1 for w in prose_bal if _is_comm_a(w))
    ref_bal_b = sum(1 for w in prose_bal if _is_comm_b(w))

    all_label_words = [w for ws in labels.values() for w in ws]
    bal_label_words = labels["Ln_Balneo_Nymphs"] + labels["Lt_Balneo_Tubes"]

    out = {
        "experiment": "Exp628 (Physical-Anchor Confrontation): All 6 Physical Diagram Label Classes Mapped Onto Currier-B's 2-Register Axis (`Comm A` vs `Comm B`)",
        "prose_baselines": {
            "Currier_B_Prose_Full": _summarize(prose_b, ref_b_a, ref_b_b),
            "Currier_B_Balneo_S2_Prose": _summarize(prose_bal, ref_b_a, ref_b_b),
            "Currier_A_Prose_Full": _summarize(prose_a, ref_b_a, ref_b_b),
        },
        "diagram_labels_vs_currier_b_prose": {
            "ALL_6_Physical_Labels_Pooled": _summarize(all_label_words, ref_b_a, ref_b_b),
            **{k: _summarize(v, ref_b_a, ref_b_b) for k, v in sorted(labels.items())},
        },
        "same_page_scribe2_balneo_control": {
            "Balneo_Prose_S2": _summarize(prose_bal, ref_bal_a, ref_bal_b),
            "Balneo_Labels_Ln_plus_Lt_S2": _summarize(bal_label_words, ref_bal_a, ref_bal_b),
            "Balneo_Nymphs_Ln_Only": _summarize(labels["Ln_Balneo_Nymphs"], ref_bal_a, ref_bal_b),
            "Balneo_Tubes_Lt_Only": _summarize(labels["Lt_Balneo_Tubes"], ref_bal_a, ref_bal_b),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp628()
