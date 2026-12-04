#!/usr/bin/env python3
"""
Exp464: Codex-Wide Scan of the Canonical 4-Stage Vertical Flowchart
(P0 -> {P:o, P:d} -> P:qo -> P:ch -> {P:o, P:d}) Across ALL Prose Sections!

Tests whether the exact paragraph-entry rule (avoiding P:qo, enriching {P:o, P:d})
and the exact clockwise vertical loop edges (P:o->P:qo, P:qo->P:ch, P:ch->P:o, P:d->P:qo)
discovered on Herbal-A (S1) + Balneo (S2) generalize blindly to ALL remaining prose sections:
  - Q20_Recipes_S3 (strictly within starred paragraphs)
  - Herbal_B (Currier B herbal folios)
  - Pharma_Prose_A (Currier A pharmaceutical prose)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp464_codex_wide_canonical_vertical_flowchart_all_sections_scan.json"
CORE5 = ["P:o", "P:ch", "P:sh", "P:d", "P:qo"]
CORE5_SET = set(CORE5)
CANON_EDGES = [("P:o", "P:qo"), ("P:qo", "P:ch"), ("P:ch", "P:o")]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _bin_p(p: str) -> str:
    return p if p in CORE5_SET else "OTHER"


def _eval_section_paragraphs(paras: list[list[tuple[bool, str]]]) -> dict:
    p0_next = Counter()
    body_base = Counter()
    trans = Counter()

    for rows in paras:
        body = []
        for idx, (is_p0, p) in enumerate(rows):
            if is_p0:
                if idx + 1 < len(rows) and not rows[idx + 1][0] and rows[idx + 1][1] in CORE5_SET:
                    p0_next[rows[idx + 1][1]] += 1
            else:
                body.append(p)
                if p in CORE5_SET:
                    body_base[p] += 1
        for i in range(len(body) - 1):
            a, b = body[i], body[i + 1]
            if a in CORE5_SET and b in CORE5_SET and a != b:
                trans[(a, b)] += 1

    n_p0 = max(sum(p0_next.values()), 1)
    n_bb = max(sum(body_base.values()), 1)
    p0_lifts = {
        c: round((p0_next[c] / n_p0) / max(body_base[c] / n_bb, 1e-9), 3)
        for c in CORE5
    }
    od_entry_obs = (p0_next["P:o"] + p0_next["P:d"]) / n_p0
    od_base = (body_base["P:o"] + body_base["P:d"]) / n_bb
    od_lift = round(od_entry_obs / max(od_base, 1e-9), 3)

    edges = {}
    tot_fwd = tot_rev = 0
    for a, b in CANON_EDGES:
        f, r = int(trans[(a, b)]), int(trans[(b, a)])
        edges[f"{a}->{b}"] = {"fwd": f, "rev": r}
        tot_fwd += f
        tot_rev += r
    edges["P:d->P:qo"] = {"fwd": int(trans[("P:d", "P:qo")]), "rev": int(trans[("P:qo", "P:d")])}

    n_tot = tot_fwd + tot_rev
    p_bin = float(binomtest(tot_fwd, n_tot, 0.5, alternative="greater").pvalue) if n_tot > 0 else 1.0
    return {
        "n_p0_entries": int(sum(p0_next.values())),
        "p0_entry_lifts": p0_lifts,
        "p0_entry_od_lift": od_lift,
        "p0_entry_qo_lift": p0_lifts["P:qo"],
        "loop_edges": edges,
        "loop_3edge_pooled_fwd": tot_fwd,
        "loop_3edge_pooled_rev": tot_rev,
        "loop_3edge_fwd_pct": round(100.0 * tot_fwd / max(n_tot, 1), 2),
        "binom_p_gt_05": round(p_bin, 5),
    }


def run_exp464() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    sec_paras = {
        "Herbal_A_S1": [],
        "Balneo_S2": [],
        "Q20_Recipes_S3": [],
        "Herbal_B": [],
        "Pharma_Prose_A": [],
    }
    cur_sec = None
    cur_folio = None
    cur_para = []

    def _flush():
        nonlocal cur_para, cur_sec
        if cur_sec and cur_para:
            sec_paras[cur_sec].append(cur_para)
        cur_para = []

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        sec = None
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            sec = "Herbal_A_S1"
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            sec = "Balneo_S2"
        elif 103 <= fn <= 116 and str(ln.hand) == "3":
            sec = "Q20_Recipes_S3"
        elif ln.section == "H" and str(ln.language) == "B":
            sec = "Herbal_B"
        elif ln.section == "P" and str(ln.language) == "A":
            sec = "Pharma_Prose_A"

        if not sec:
            continue
        p0 = _bin_p(_extract_5slots(ws[0], sub_map)[0])
        if sec != cur_sec or ln.folio != cur_folio or ln.is_para_start_line:
            _flush()
            cur_sec = sec
            cur_folio = ln.folio
        cur_para.append((bool(ln.is_para_start_line), p0))
    _flush()

    sections_out = {s: _eval_section_paragraphs(ps) for s, ps in sec_paras.items()}

    # Blind generalization pooled across ALL 3 unseen sections (Q20 + Herbal_B + Pharma_Prose_A)
    unseen_paras = sec_paras["Q20_Recipes_S3"] + sec_paras["Herbal_B"] + sec_paras["Pharma_Prose_A"]
    unseen_pooled = _eval_section_paragraphs(unseen_paras)

    # Whole-codex pooled across all 5 prose sections
    all_paras = [p for ps in sec_paras.values() for p in ps]
    all_pooled = _eval_section_paragraphs(all_paras)

    result = {
        "experiment": "Exp464",
        "by_section": sections_out,
        "blind_unseen_3sections_pooled": unseen_pooled,
        "all_5_prose_sections_pooled": all_pooled,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp464 (Codex-Wide Canonical Vertical Flowchart Scan) saved to {OUT_JSON}")
    for sec, d in sections_out.items():
        print(f"  {sec:16s}: P0->o/d={d['p0_entry_od_lift']:.2f}x, P0->qo={d['p0_entry_qo_lift']:.2f}x | 3-edge loop={d['loop_3edge_pooled_fwd']}-{d['loop_3edge_pooled_rev']} ({d['loop_3edge_fwd_pct']}%, p={d['binom_p_gt_05']:.4f})")
    print(f"  UNSEEN 3-SEC POOL: P0->o/d={unseen_pooled['p0_entry_od_lift']:.2f}x, P0->qo={unseen_pooled['p0_entry_qo_lift']:.2f}x | 3-edge loop={unseen_pooled['loop_3edge_pooled_fwd']}-{unseen_pooled['loop_3edge_pooled_rev']} ({unseen_pooled['loop_3edge_fwd_pct']}%, p={unseen_pooled['binom_p_gt_05']:.4f})")
    print(f"  ALL 5-SEC POOL   : P0->o/d={all_pooled['p0_entry_od_lift']:.2f}x, P0->qo={all_pooled['p0_entry_qo_lift']:.2f}x | 3-edge loop={all_pooled['loop_3edge_pooled_fwd']}-{all_pooled['loop_3edge_pooled_rev']} ({all_pooled['loop_3edge_fwd_pct']}%, p={all_pooled['binom_p_gt_05']:.2e})")
    return result


if __name__ == "__main__":
    run_exp464()
