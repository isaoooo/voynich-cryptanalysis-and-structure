#!/usr/bin/env python3
"""
Voynich 17-Gate, Mahalanobis-14D & 6-Axis Structural Benchmark CLI (`voynich_bench.py`).

A standalone, zero-extra-dependency evaluation harness allowing researchers to test any
candidate plaintext, ciphertext, constructed language, or generative model stream against
Yale Beinecke MS 408's seventeen empirical structural gates (`exp13`–`exp54`), model-set-invariant
Fixed-Anchor & Mahalanobis 14D distances (`exp51A`), and six standardized fingerprint axes (`exp16`).
See `BENCHMARK.md` for the comparative leaderboard.

Usage:
    # Run built-in demonstration comparing Real MS 408 vs. a memoryless Domino FST:
    python3 voynich_bench.py --demo

    # Evaluate a plain-text candidate file (1 physical line per line; blank lines = paragraph breaks;
    # optional `===` lines = folio breaks, or automatic 18-line folio / 4-bifolio quire packaging):
    python3 voynich_bench.py --input candidate.txt --name MyHypothesis --json-out report.json
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp16_structural_fingerprint_and_cipher_generators import compute_6axis_fingerprint, synthesize_benchmark_streams
from exp21_minimal_multiscale_generator_and_capacity import build_codex_from_flat_lines
from exp41_thirteen_gate_manual_model_showdown import evaluate_13gate_scorecard
from exp46_calibrated_denovo_and_14d_distance import AXES_14D, _tx_logz, compute_14d_distances
from exp50_relational_slot_coupling_tiebreaker import evaluate_nonadjacent_relational_coupling
from exp73_zeroshot_oov_morphology_slot_prediction import _evaluate_zeroshot_oov_split


def parse_candidate_file(path: Path) -> tuple[list[dict], bool]:
    """
    Parses either an IVTFF-formatted file (`<f1r...>` lines) or a plain whitespace/line-wrapped text file
    into the uniform `codex` list of folio dicts (`folio, leaf_num, quire, bifolio, paragraphs`).
    Returns `(codex, has_explicit_bifolios)`.
    """
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    if re.search(r"^<f\d+[rv]\d?\.", raw_text, flags=re.M):
        lines, _, fmeta = parse_ivtff(str(path), exclude_uncertain=True)
        p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]
        by_fol = {}
        fol_order = []
        cur_p = []
        prev_f = None
        for ln in p_lines:
            ws = [t.word for t in ln.tokens]
            if ln.folio != prev_f or ln.is_para_start_line:
                if cur_p and prev_f is not None:
                    by_fol.setdefault(prev_f, []).append(cur_p)
                cur_p = [ws]
                if ln.folio not in by_fol:
                    fol_order.append(ln.folio)
                    by_fol[ln.folio] = []
                prev_f = ln.folio
            else:
                cur_p.append(ws)
            if ln.is_para_end_line and cur_p:
                by_fol[ln.folio].append(cur_p)
                cur_p = []
        if cur_p and prev_f is not None:
            by_fol[prev_f].append(cur_p)

        codex = []
        has_bif = False
        for idx, fol in enumerate(fol_order):
            m = fmeta.get(fol, {})
            q = m.get("Q", "?")
            b = m.get("B", "?")
            lg = m.get("L", "A")
            if q != "?" and b != "?":
                has_bif = True
            m_num = re.match(r"^f(\d+)", fol)
            lnum = int(m_num.group(1)) if m_num else (idx // 2 + 1)
            codex.append({
                "folio": fol,
                "leaf_num": lnum,
                "quire": f"{q}_{lg}" if q != "?" else f"Q{idx // 16 + 1:02d}",
                "bifolio": b if b != "?" else str(min((idx // 2) % 8, 7 - ((idx // 2) % 8)) + 1),
                "paragraphs": by_fol[fol],
            })
        return codex, has_bif

    has_explicit_folios = ("===" in raw_text)
    if has_explicit_folios:
        raw_folios = [blk.strip() for blk in raw_text.split("===") if blk.strip()]
        codex = []
        for fi, fblk in enumerate(raw_folios):
            raw_paras = [p.strip() for p in re.split(r"\n\s*\n", fblk) if p.strip()]
            paras = []
            for rp in raw_paras:
                lns = []
                for ln in rp.splitlines():
                    ws = [re.sub(r"[^a-zA-Z0-9]", "", w).lower() for w in ln.split()]
                    ws = [w for w in ws if w]
                    if ws:
                        lns.append(ws)
                if lns:
                    paras.append(lns)
            if paras:
                leaf_idx = fi // 2
                pos_in_q = leaf_idx % 8
                codex.append({
                    "folio": f"f{leaf_idx + 1}{'r' if fi % 2 == 0 else 'v'}",
                    "leaf_num": leaf_idx + 1,
                    "quire": f"Q{leaf_idx // 8 + 1:02d}",
                    "bifolio": str(min(pos_in_q, 7 - pos_in_q) + 1),
                    "paragraphs": paras,
                })
        return codex, False

    flat_lines = []
    for ln in raw_text.splitlines():
        ws = [re.sub(r"[^a-zA-Z0-9]", "", w).lower() for w in ln.split()]
        ws = [w for w in ws if w]
        if ws:
            flat_lines.append(ws)
    if len(flat_lines) < 36:
        all_w = [w for row in flat_lines for w in row]
        flat_lines = [all_w[i:i + 9] for i in range(0, len(all_w) - 8, 9)]
    return build_codex_from_flat_lines(flat_lines), False


def compute_standardized_6d_distance(codex: list[dict]) -> dict:
    flat_lines = [ln for f in codex for p in f["paragraphs"] for ln in p if len(ln) >= 4]
    cand_fp = compute_6axis_fingerprint(flat_lines[:1800], seed=16)

    ref_path = ROOT / "results/exp16_structural_fingerprints.json"
    if not ref_path.is_file():
        return {"metrics_6d": cand_fp, "standardized_distance_to_ms408": None}

    r16 = json.loads(ref_path.read_text(encoding="utf-8"))
    axes = r16["metric_axes"]
    items = r16["ranked_by_proximity_to_voynich"]
    ref_mat = np.array([[it["metrics"][a] for a in axes] for it in items], dtype=np.float64)
    mu = ref_mat.mean(axis=0)
    sd = ref_mat.std(axis=0) + 1e-9

    voy_item = next(it for it in items if it["stream"] == "Voynich_MS408_Real")
    voy_z = (np.array([voy_item["metrics"][a] for a in axes]) - mu) / sd
    cand_z = (np.array([cand_fp[a] for a in axes]) - mu) / sd
    dist = float(np.linalg.norm(cand_z - voy_z))
    return {
        "metrics_6d": cand_fp,
        "standardized_distance_to_ms408": round(dist, 3),
    }


def compute_14d_benchmark_distances(cand_metrics: dict) -> tuple[float | None, float | None, float | None]:
    dist_14d = None
    ref_path = ROOT / "results/exp45_page_continuity_and_leaderboard.json"
    if ref_path.is_file():
        r45 = json.loads(ref_path.read_text(encoding="utf-8"))
        stream_metrics = {row["stream"]: row["metrics"] for row in r45["45B_fourteen_gate_leaderboard"]}
        if "Voynich_MS408_Real" in stream_metrics:
            stream_metrics["__CANDIDATE__"] = cand_metrics
            d = compute_14d_distances(stream_metrics["Voynich_MS408_Real"], stream_metrics)
            dist_14d = d["__CANDIDATE__"]["dist_14d_logz"]

    fixed_14d = None
    maha_14d = None
    p51 = ROOT / "results/exp51_adversarial_critic_and_mahalanobis.json"
    if p51.is_file():
        r51 = json.loads(p51.read_text(encoding="utf-8"))
        sec = r51.get("51A_fixed_anchor_and_mahalanobis_bootstrap_distances", {})
        if "ms408_logz_14d_anchor" in sec and "fixed_anchor_scale_vector" in sec:
            ms_pt = np.array(sec["ms408_logz_14d_anchor"], dtype=np.float64)
            scale = np.array(sec["fixed_anchor_scale_vector"], dtype=np.float64)
            v = np.array([_tx_logz(a, cand_metrics[a]) for a in AXES_14D], dtype=np.float64)
            diff = v - ms_pt
            fixed_14d = round(float(np.linalg.norm(diff / scale)), 3)
            if "mahalanobis_precision_14x14" in sec:
                cov_inv = np.array(sec["mahalanobis_precision_14x14"], dtype=np.float64)
                maha_14d = round(float(math.sqrt(max(float(diff @ cov_inv @ diff), 0.0))), 3)
    return dist_14d, fixed_14d, maha_14d


def _compute_c15_c16_folio_stats(codex: list[dict]) -> tuple[float, float, float, float]:
    """Computes folio-mean C15 word length, C16 prefix-suffix entropy asymmetry, medial gallows %, and L-1 drop."""
    wlens_f, presuf_f, gal_f, drop_f = [], [], [], []
    fols = [f for f in codex if sum(len(ws) for p in f["paragraphs"] for ws in p if len(ws) >= 2) >= 80]
    if not fols:
        fols = codex
    for f in fols:
        lns = [ws for p in f["paragraphs"] for ws in p if len(ws) >= 2]
        toks = [w for ws in lns for w in ws]
        if not toks:
            continue
        wlens_f.append(float(np.mean([len(w) for w in toks])))
        w_ge2 = [w for w in toks if len(w) >= 2]
        if w_ge2:
            n2 = float(len(w_ge2))
            c_pre = Counter(w[:2] for w in w_ge2)
            c_suf = Counter(w[-2:] for w in w_ge2)
            h_pre = -sum((v / n2) * math.log2(v / n2) for v in c_pre.values())
            h_suf = -sum((v / n2) * math.log2(v / n2) for v in c_suf.values())
            presuf_f.append(h_pre - h_suf)
        gal_f.append(100.0 * sum(any(ch in ("k", "t", "p", "f") for ch in w[1:]) for w in toks) / len(toks))
        fin_l = [len(ws[-1]) for ws in lns if len(ws) >= 4]
        int_l = [len(w) for ws in lns if len(ws) >= 4 for w in ws[1:-1]]
        if fin_l and int_l:
            drop_f.append(float(np.mean(fin_l)) - float(np.mean(int_l)))
    return (
        float(np.mean(wlens_f)) if wlens_f else 0.0,
        float(np.mean(presuf_f)) if presuf_f else 0.0,
        float(np.mean(gal_f)) if gal_f else 0.0,
        float(np.mean(drop_f)) if drop_f else 0.0,
    )


def evaluate_candidate(name: str, codex: list[dict], has_bifolio_meta: bool) -> dict:
    sc13 = evaluate_13gate_scorecard(codex, name=name, fast_perm=True, seed=2026)
    fp = compute_standardized_6d_distance(codex)
    dist_14d, fixed_14d, maha_14d = compute_14d_benchmark_distances(sc13["metrics"])
    if not has_bifolio_meta:
        sc13["codicology_note"] = "Input lacked explicit IVTFF ($Q, $B) bifolio metadata; Gate C9 evaluated on default 4-bifolio quire folding."
    arrow_z = float(sc13["metrics"]["diagnostic_renyi2_arrow_z"])
    f14 = bool(abs(arrow_z) <= 2.00)

    m14 = dict(sc13["metrics"]) | {"C14_renyi2_arrow_abs_z": round(abs(arrow_z), 2)}
    fl14 = dict(sc13["gate_pass_flags"]) | {"C14_time_symmetric_arrow_le_20": f14}
    n14 = int(sc13["n_gates_passed"]) + (1 if f14 else 0)

    sc14 = {
        "n_gates_passed": n14,
        "n_gates_total": 14,
        "standardized_14d_distance_logz": dist_14d,
        "fixed_anchor_14d_distance": fixed_14d,
        "mahalanobis_14d_distance": maha_14d,
        "metrics": m14,
        "gate_pass_flags": fl14,
    }
    if "codicology_note" in sc13:
        sc14["codicology_note"] = sc13["codicology_note"]

    # Extended Gates C15–C17 (`exp50`, `exp51B`, `exp54`)
    wlen_mean, pre_suf_diff, med_gal, l1_drop = _compute_c15_c16_folio_stats(codex)
    lns_fol = [(f["folio"], ws) for f in codex for p in f["paragraphs"] for ws in p if len(ws) >= 2]
    rel = evaluate_nonadjacent_relational_coupling(lns_fol, name, n_perm=150, seed=2103)
    lag2_z = float(rel["lag2_skip1_root60_coupling"]["z_score"])
    el_z = float(rel["early_to_late_slot_root60_coupling"]["z_score"])

    ok15 = bool(4.30 <= wlen_mean <= 5.60)
    ok16 = bool((0.15 <= pre_suf_diff <= 1.15) and (med_gal <= 52.0))
    ok17 = bool((lag2_z >= 2.00) and (abs(el_z) <= 2.20))

    m17 = dict(m14) | {
        "C15_word_len_mean_chars": round(wlen_mean, 3),
        "C16_pre2_minus_suf2_h1_bits": round(pre_suf_diff, 3),
        "C16b_medial_gallows_pct": round(med_gal, 2),
        "C17_lag2_skip1_root_z": round(lag2_z, 2),
        "C17b_early_late_slot_z": round(el_z, 2),
        "diagnostic_line_final_len_drop_chars": round(l1_drop, 3),
    }
    fl17 = dict(fl14) | {
        "C15_word_len_430_to_560": ok15,
        "C16_prefix_gt_suffix_h1_and_gallows_le_52": ok16,
        "C17_lag2_ge_20_and_early_late_le_22": ok17,
    }
    n17 = n14 + int(ok15) + int(ok16) + int(ok17)
    sc17 = {
        "n_gates_passed": n17,
        "n_gates_total": 17,
        "standardized_14d_distance_logz": dist_14d,
        "fixed_anchor_14d_distance": fixed_14d,
        "mahalanobis_14d_distance": maha_14d,
        "metrics": m17,
        "gate_pass_flags": fl17,
    }
    if "codicology_note" in sc13:
        sc17["codicology_note"] = sc13["codicology_note"]

    # Extended Gates C18 (`exp63` -m shortening) & C19 (`exp73` Zero-Shot OOV Morphology)
    m_pct = 100.0 * sum(
        ws[-1].endswith("m")
        for f in codex for p in f["paragraphs"] for ws in p if len(ws) >= 4
    ) / max(sum(1 for f in codex for p in f["paragraphs"] for ws in p if len(ws) >= 4), 1)
    ok18 = bool((-0.55 <= l1_drop <= -0.04) and (m_pct >= 8.0))

    quires = sorted({f.get("quire", "Q01") for f in codex})
    if len(quires) >= 4:
        odd_q = {q for i, q in enumerate(quires) if i % 2 == 0}
        tr_sf = [("S", f) for f in codex if f.get("quire", "Q01") in odd_q]
        te_sf = [("S", f) for f in codex if f.get("quire", "Q01") not in odd_q]
    else:
        mid_f = max(len(codex) // 2, 1)
        tr_sf = [("S", f) for f in codex[:mid_f]]
        te_sf = [("S", f) for f in codex[mid_f:]]
    oov_eval = _evaluate_zeroshot_oov_split(tr_sf, te_sf, use_peeling=True, min_test_occ=3, seed=7301) if te_sf else {}
    oov_r = float(oov_eval.get("oov_spearman_r", 0.0))
    ok19 = bool(oov_r >= 0.25)

    m19 = dict(m17) | {
        "C18_line_final_len_drop_chars": round(l1_drop, 3),
        "C18b_line_final_m_pct": round(m_pct, 2),
        "C19_zeroshot_oov_stem_pos_r": round(oov_r, 4),
    }
    fl19 = dict(fl17) | {
        "C18_line_final_shortening_and_m_closure": ok18,
        "C19_zeroshot_oov_morphology_r_ge_025": ok19,
    }
    sc19 = {
        "n_gates_passed": n17 + int(ok18) + int(ok19),
        "n_gates_total": 19,
        "n_gates_passed_18": n17 + int(ok18),
        "standardized_14d_distance_logz": dist_14d,
        "fixed_anchor_14d_distance": fixed_14d,
        "mahalanobis_14d_distance": maha_14d,
        "metrics": m19,
        "gate_pass_flags": fl19,
    }

    return {
        "candidate_name": name,
        "n_folios": len(codex),
        "n_tokens": sum(len(ln) for f in codex for p in f["paragraphs"] for ln in p),
        "nineteen_gate_scorecard": sc19,
        "seventeen_gate_scorecard": sc17,
        "fourteen_gate_scorecard": sc14,
        "thirteen_gate_scorecard": sc13,
        "nine_gate_scorecard": {
            "n_gates_passed": sc13["nine_gate_subtotal"],
            "metrics": {k: v for k, v in sc13["metrics"].items() if k.startswith("C") and int(k[1:].split("_")[0]) <= 9},
            "gate_pass_flags": {k: v for k, v in sc13["gate_pass_flags"].items() if k.startswith("C") and int(k[1:].split("_")[0]) <= 9},
        },
        "six_axis_fingerprint": fp,
    }


def print_scorecard_report(rep: dict):
    sc = rep["seventeen_gate_scorecard"]
    m = sc["metrics"]
    fl = sc["gate_pass_flags"]
    dist = rep["six_axis_fingerprint"]["standardized_distance_to_ms408"]
    print("=" * 92)
    print(f"VOYNICH 17-GATE BENCHMARK REPORT — {rep['candidate_name']} ({rep['n_folios']} fols, {rep['n_tokens']:,} tokens)")
    print("=" * 92)
    rows = [
        ("C1.  Char Conditional Entropy H2", f"{m['C1_char_h2_bits']:.3f} bits", "[1.85, 2.45]", fl["C1_char_h2_in_185_245"]),
        ("C2.  Within-Line Domino Excess MI", f"{m['C2_within_line_domino_mi_bits']:.4f} bits", ">= 0.0800", fl["C2_domino_mi_ge_008"]),
        ("C3.  Line-Wrap Domino Retention", f"{m['C3_line_wrap_retention_ratio']:.3f}", "<= 0.150 (Reset)", fl["C3_wrap_reset_le_015"]),
        ("C4.  Self-Valence Reduplication r", f"{m['C4_self_valence_redup_r']:+.3f}", ">= +0.250", fl["C4_self_redup_r_ge_025"]),
        ("C5.  Open-Vocab Pos+Domino Gain", f"{m['C5_oov_pos_domino_gain_bits']:+.3f} b/w", ">= +0.100", fl["C5_oov_gain_ge_010"]),
        ("C6.  Cross-Line 1-Edit Stem z", f"{m['C6_cross_line_lev1_z']:+.2f}", ">= +3.00", fl["C6_cross_line_lev1_z_ge_30"]),
        ("C7.  100w-Block Burstiness Fano", f"{m['C7_block100_fano_burstiness']:.4f}", ">= 1.0400", fl["C7_burstiness_fano_ge_104"]),
        ("C8.  Para-Start Hapax Spike Diff", f"{m['C8_para_start_hapax_diff_pct']:+.2f}%", ">= +12.00%", fl["C8_para_hapax_diff_ge_12pct"]),
        ("C9.  Conjoint Bifolio Cosine Gap", f"{m['C9_conjoint_bifolio_cos_gap']:+.4f}", ">= +0.0500", fl["C9_bifolio_gap_ge_005"]),
        ("C10. PPMI Co-Occur Clique Ratio", f"{m['C10_ppmi_clustering_ratio']:.2f}x null", "<= 1.50x", fl["C10_no_clique_le_150x"]),
        ("C11. PPMI Spectral Eff. Rank", f"{m['C11_ppmi_spectral_rank_ratio']:.3f}", "<= 0.105", fl["C11_low_spectral_rank_le_0105"]),
        ("C12. Interior Pos-Slot Syntax z", f"{m['C12_interior_pos_slot_syntax_z']:+.2f}", ">= +3.00", fl["C12_pos_slot_syntax_z_ge_30"]),
        ("C13. Supra-Domino Idiom Excess z", f"{m['C13_supra_domino_idiom_z']:+.2f}", ">= +3.00", fl["C13_supra_domino_idiom_z_ge_30"]),
        ("C14. Rényi-2 Arrow Symmetry |z|", f"{m['C14_renyi2_arrow_abs_z']:.2f} ({m['diagnostic_renyi2_arrow_z']:+.2f})", "<= 2.00", fl["C14_time_symmetric_arrow_le_20"]),
        ("C15. Folio-Mean Word Length", f"{m['C15_word_len_mean_chars']:.2f} chars", "[4.30, 5.60]", fl["C15_word_len_430_to_560"]),
        ("C16. Pre2-Suf2 H1 & Gallows%", f"{m['C16_pre2_minus_suf2_h1_bits']:+.2f}b, {m['C16b_medial_gallows_pct']:.1f}%", "[+0.15,+1.15] & <=52%", fl["C16_prefix_gt_suffix_h1_and_gallows_le_52"]),
        ("C17. Lag-2 & |Early↔Late| z", f"{m['C17_lag2_skip1_root_z']:+.2f}, {abs(m['C17b_early_late_slot_z']):.2f}", ">=+2.0 & <=2.2", fl["C17_lag2_ge_20_and_early_late_le_22"]),
    ]
    for label, val, target, ok in rows:
        status = "PASS" if ok else "FAIL"
        print(f"  {label:35s} | Value: {val:16s} | Target: {target:21s} | [{status}]")
    print("-" * 92)
    d14_s = f"{sc['standardized_14d_distance_logz']:.2f}" if sc.get("standardized_14d_distance_logz") is not None else "N/A"
    maha_s = f"{sc['mahalanobis_14d_distance']:.2f}" if sc.get("mahalanobis_14d_distance") is not None else "N/A"
    n14 = rep["fourteen_gate_scorecard"]["n_gates_passed"]
    sc19 = rep["nineteen_gate_scorecard"]
    m19 = sc19["metrics"]
    fl19 = sc19["gate_pass_flags"]
    print(f"  {'C18. L-1 Drop & -m Closure':35s} | Value: {m19['C18_line_final_len_drop_chars']:+.2f}c, {m19['C18b_line_final_m_pct']:.1f}%   | Target: [-0.55,-0.04] & >=8%  | [{'PASS' if fl19['C18_line_final_shortening_and_m_closure'] else 'FAIL'}]")
    print(f"  {'C19. Zero-Shot OOV Stem Pos r':35s} | Value: {m19['C19_zeroshot_oov_stem_pos_r']:+.3f}            | Target: >= +0.250             | [{'PASS' if fl19['C19_zeroshot_oov_morphology_r_ge_025'] else 'FAIL'}]")
    print("-" * 92)
    print(f"  GATES PASSED: {sc19['n_gates_passed']}/19 ({sc['n_gates_passed']}/17, {n14}/14) | Dist_14D: {d14_s} | Maha_14D: {maha_s} | 6D Dist: {dist}")
    if "codicology_note" in sc:
        print(f"  Note: {sc['codicology_note']}")
    print("=" * 92)


def main():
    parser = argparse.ArgumentParser(description="Voynich MS 408 17-Gate, Mahalanobis-14D & 6-Axis Structural Benchmark CLI")
    parser.add_argument("--input", type=str, help="Path to candidate plaintext/ciphertext or IVTFF file")
    parser.add_argument("--name", type=str, default="Candidate_Stream", help="Display name for candidate")
    parser.add_argument("--demo", action="store_true", help="Run built-in demo on Real MS 408 vs. Memoryless FST")
    parser.add_argument("--json-out", type=str, help="Optional path to save machine-readable JSON report")
    args = parser.parse_args()

    if args.demo:
        voy_codex, has_b = parse_candidate_file(ROOT / "data/ZL3b-n.txt")
        rep_voy = evaluate_candidate("Voynich_MS408_Real", voy_codex, has_b)
        print_scorecard_report(rep_voy)

        streams = synthesize_benchmark_streams()
        fst_codex = build_codex_from_flat_lines(streams["Gen_LineReset_Domino_FST"])
        rep_fst = evaluate_candidate("Gen_LineReset_Domino_FST", fst_codex, False)
        print_scorecard_report(rep_fst)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({"ms408": rep_voy, "fst": rep_fst}, indent=2), encoding="utf-8")
        return

    if not args.input:
        parser.error("Provide either `--demo` or `--input <file_path>`.")

    in_path = Path(args.input)
    codex, has_b = parse_candidate_file(in_path)
    rep = evaluate_candidate(args.name, codex, has_b)
    print_scorecard_report(rep)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
