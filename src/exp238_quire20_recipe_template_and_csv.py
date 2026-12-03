#!/usr/bin/env python3
"""
Exp238: Quire 20 Starred-Recipe (`1-Paragraph = 1-Recipe`) Structural Zone x Circumfix Atlas
& Open Machine-Readable Template Table (`data/ms408_quire20_recipe_templates.csv`).

Exp163 showed Quire 20's ~260 starred paragraphs exhibit line-level positional scaffolding (z=+3.28)
without verbatim boilerplate, and Exp227–232 mapped MS 408's Top-40 circumfix paradigm frames.

Exp238 maps every `@P` token in Quire 20 (`section == 'S'`, f103r–f116v) into 5 recipe zones:
  - Z0_ParaStart_W0    : Paragraph Line 1, word 0 (opening gallows / recipe initiator)
  - Z1_Line1_Body      : Paragraph Line 1, words 1..L-2 (opening clause)
  - Z2_ContLine_Start  : Continuation lines (line >= 2), word 0
  - Z3_Body_Interior   : Continuation lines, words 1..L-2 (core procedure body)
  - Z4_LineEnd         : Final word of any line (clause/line terminator)

Tests:
  1. Chi-square contingency of Top-30 Quire-20 circumfix frames x 5 recipe zones.
  2. Strict blind Odd-folio vs. Even-folio replication (Spearman r) of the 30x5 zone-enrichment matrix
     across Quire 20 folios (f103..f116).
  3. Exports `data/ms408_quire20_recipe_templates.csv` (30 rows, SHA-256 verifiable, 0 plaintext words claimed)
     for direct comparison against medieval Latin/Italian *Antidotarium* / *Apicius* recipe openings & closers.
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix

OUT_JSON = ROOT / "results" / "exp238_quire20_recipe_template_and_csv.json"
OUT_CSV = ROOT / "data" / "ms408_quire20_recipe_templates.csv"
ZONES = ["Z0_ParaStart_W0", "Z1_Line1_Body", "Z2_ContLine_Start", "Z3_Body_Interior", "Z4_LineEnd"]


def _folio_num(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def run_exp238() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect Quire 20 starred-recipe @P lines
    q20_lines = [ln for ln in lines_obj if ln.locus_class == "P" and ln.section == "S"]

    frame_total = Counter()
    zone_total = Counter()
    fz_all = defaultdict(Counter)
    fz_odd = defaultdict(Counter)
    fz_even = defaultdict(Counter)
    frame_examples = defaultdict(Counter)
    n_paras = 0
    n_toks_q20 = 0

    for ln in q20_lines:
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 2:
            continue
        is_p0 = bool(ln.is_para_start_line)
        if is_p0:
            n_paras += 1
        is_odd = (_folio_num(ln.folio) % 2 == 1)
        L = len(toks)
        for j, w in enumerate(toks):
            n_toks_q20 += 1
            pfx = _extract_ms_prefix(w)
            suf = _extract_ms_suffix(w)
            frame = f"{pfx}-...-{suf}"
            if j == L - 1:
                z = "Z4_LineEnd"
            elif is_p0 and j == 0:
                z = "Z0_ParaStart_W0"
            elif is_p0:
                z = "Z1_Line1_Body"
            elif j == 0:
                z = "Z2_ContLine_Start"
            else:
                z = "Z3_Body_Interior"

            frame_total[frame] += 1
            zone_total[z] += 1
            fz_all[frame][z] += 1
            if is_odd:
                fz_odd[frame][z] += 1
            else:
                fz_even[frame][z] += 1
            frame_examples[frame][w] += 1

    # Exclude bare "NONE-...-NONE" so we catalog productive circumfix templates
    top30_frames = [f for f, _ in frame_total.most_common() if f != "NONE-...-NONE"][:30]
    cov_pct = 100.0 * sum(frame_total[f] for f in top30_frames) / max(n_toks_q20, 1)

    mat_all = np.array([[fz_all[f][z] for z in ZONES] for f in top30_frames], dtype=float)
    chi2_val, chi2_p, dof, _ = chi2_contingency(mat_all)

    # Blind Odd-folio vs. Even-folio zone-share replication across all 30 x 5 = 150 cells
    odd_vec, even_vec = [], []
    for f in top30_frames:
        otot = max(sum(fz_odd[f].values()), 1)
        etot = max(sum(fz_even[f].values()), 1)
        for z in ZONES:
            odd_vec.append(fz_odd[f][z] / otot)
            even_vec.append(fz_even[f][z] / etot)
    r_oe, p_oe = spearmanr(odd_vec, even_vec)

    # Export CSV
    rows_out = []
    zone_winners = defaultdict(list)
    for rank, f in enumerate(top30_frames, 1):
        tot = frame_total[f]
        shares = {z: fz_all[f][z] / max(tot, 1) for z in ZONES}
        lifts = {z: shares[z] / max(zone_total[z] / max(n_toks_q20, 1), 1e-9) for z in ZONES}
        dom_z = max(ZONES, key=lambda z: lifts[z])
        zone_winners[dom_z].append((f, round(lifts[dom_z], 2), tot))
        top_ex = ";".join(w for w, _ in frame_examples[f].most_common(4))
        row = {
            "rank": rank,
            "circumfix_frame": f,
            "q20_count": int(tot),
            "dominant_zone": dom_z,
            "dominant_zone_lift": round(lifts[dom_z], 2),
            "Z0_ParaStart_pct": round(100.0 * shares["Z0_ParaStart_W0"], 2),
            "Z1_Line1_pct": round(100.0 * shares["Z1_Line1_Body"], 2),
            "Z2_ContStart_pct": round(100.0 * shares["Z2_ContLine_Start"], 2),
            "Z3_BodyMid_pct": round(100.0 * shares["Z3_Body_Interior"], 2),
            "Z4_LineEnd_pct": round(100.0 * shares["Z4_LineEnd"], 2),
            "top_exemplars": top_ex,
            "claimed_plaintext_word": "NONE_UNPROVEN",
        }
        rows_out.append(row)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    # Summarize top 3 enriched frames per recipe zone
    zone_summary = {}
    for z in ZONES:
        ranked = sorted(
            [(f, round((fz_all[f][z] / max(frame_total[f], 1)) / max(zone_total[z] / max(n_toks_q20, 1), 1e-9), 2), int(fz_all[f][z]))
             for f in top30_frames],
            key=lambda x: -x[1],
        )[:4]
        zone_summary[z] = {
            "zone_tokens": int(zone_total[z]),
            "zone_share_pct": round(100.0 * zone_total[z] / max(n_toks_q20, 1), 2),
            "top_enriched_frames": [{"frame": f, "lift": lft, "count": c} for f, lft, c in ranked],
        }

    res = {
        "experiment": "Exp238_Quire20_Recipe_Template_Atlas_and_CSV",
        "quire20_corpus_stats": {
            "n_lines": len(q20_lines),
            "n_para_starts": n_paras,
            "n_tokens_len_ge3": n_toks_q20,
            "top30_frame_coverage_pct": round(cov_pct, 2),
        },
        "zone_x_frame_contingency": {
            "chi2": round(float(chi2_val), 2),
            "dof": int(dof),
            "p_value": float(f"{chi2_p:.3e}"),
            "odd_even_zone_profile_spearman_r": round(float(r_oe), 4),
            "odd_even_zone_profile_p": float(f"{p_oe:.3e}"),
        },
        "recipe_zone_summary": zone_summary,
        "csv_export": {
            "path": "data/ms408_quire20_recipe_templates.csv",
            "n_rows": len(rows_out),
            "n_cols": len(rows_out[0]),
            "claimed_plaintext_words": 0,
        },
        "headline_metrics": {
            "q20_zone_chi2": round(float(chi2_val), 2),
            "q20_zone_p": float(f"{chi2_p:.3e}"),
            "q20_odd_even_zone_r": round(float(r_oe), 4),
            "q20_odd_even_zone_p": float(f"{p_oe:.3e}"),
            "q20_top30_cov_pct": round(cov_pct, 2),
            "csv_rows_exported": len(rows_out),
            "claimed_plaintext_words": 0,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp238: Quire 20 ({n_paras} paras, {n_toks_q20} toks, Top-30 cov={cov_pct:.2f}%): "
          f"Zone x Frame chi2={chi2_val:.1f} (p={chi2_p:.2e}), "
          f"Blind Odd->Even zone profile r={r_oe:+.4f} (p={p_oe:.2e})")
    for z in ZONES:
        top2 = [(x["frame"], f"{x['lift']}x") for x in zone_summary[z]["top_enriched_frames"][:2]]
        print(f"  {z}: {top2}")
    return res


if __name__ == "__main__":
    run_exp238()
