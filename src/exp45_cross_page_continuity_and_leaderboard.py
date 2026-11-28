#!/usr/bin/env python3
"""
Experiment 45: Cross-Page Boundary Continuity (`Last Line of Page -> First Line of Next Page`
in Catalog Herbal vs. Continuous Balneo/Recipes) & Auto-Generated 14-Gate Leaderboard (`BENCHMARK.md`).

  45A. Cross-Page Boundary Continuity Test:
       Tests whether lexical/stem priming (`d=1` Levenshtein variants & shared 4-char stems)
       carries directly across **page turns (`last @P line of page i -> first @P line of page i+1`
       within the same intact quire & dialect)** above a `2,000x` within-section page-order
       permutation null — comparing:
         1. **Same-Leaf Recto -> Verso (`fXr_last -> fXv_first`)** vs. **Cross-Leaf Verso -> Recto
            (`fXv_last -> f(X+1)r_first`)**, AND
         2. **Single-Plant Catalog Folios (`Herbal-A` & `Herbal-B`)** vs. **Continuous Text
            Sections (`Balneological Q13` + `Starred Recipes Q20`)**!

  45B. Deterministic 14-Gate Public Benchmark Leaderboard Generator (`BENCHMARK.md`):
       Compiles all candidate languages, ciphers, automata, and 15th-century manual protocols
       evaluated across `exp16`–`exp43` into a unified, machine-verified **14-Gate Public
       Leaderboard (`BENCHMARK.md`)** at the repository root!
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams
from exp17_cross_line_stem_and_lexical_priming import build_lev1_and_stem4_sets
from exp21_minimal_multiscale_generator_and_capacity import (
    build_codex_from_flat_lines,
    synthesize_stateful_allomorphic_latin_cipher,
)
from exp43_de_novo_14gate_and_arrow_resolution import evaluate_14gate_scorecard


def run_exp45():
    print("\n=== EXP 45: CROSS-PAGE BOUNDARY CONTINUITY & 14-GATE PUBLIC LEADERBOARD ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 3]

    all_vocab = sorted({t.word for ln in p_lines for t in ln.tokens})
    lev1_map, stem4_map = build_lev1_and_stem4_sets(all_vocab)

    # Group first and last `@P` line per folio in physical manuscript order
    fol_order = []
    fol_lines = defaultdict(list)
    for ln in p_lines:
        if ln.folio not in fol_lines:
            fol_order.append(ln.folio)
        fol_lines[ln.folio].append([t.word for t in ln.tokens])

    def pair_sim(ws_a: list[str], ws_b: list[str]) -> tuple[int, int, int]:
        n = len(ws_a) * len(ws_b)
        l1 = s4 = 0
        for u in ws_a:
            l1u = lev1_map.get(u, set())
            s4u = stem4_map.get(u, set())
            for v in ws_b:
                if u == v or v in l1u:
                    l1 += 1
                if u == v or v in s4u:
                    s4 += 1
        return n, l1, s4

    def leaf_num(fol: str) -> tuple[int, str]:
        m = re.match(r"^f(\d+)([rv])", fol)
        return (int(m.group(1)), m.group(2)) if m else (-1, "?")

    # Collect consecutive intact folio transitions within same quire & same dialect
    transitions = []
    for i in range(len(fol_order) - 1):
        fa, fb = fol_order[i], fol_order[i + 1]
        ma, mb = fmeta.get(fa, {}), fmeta.get(fb, {})
        if ma.get("Q", "?") == "?" or ma.get("Q") != mb.get("Q") or ma.get("L") != mb.get("L"):
            continue
        na, sa = leaf_num(fa)
        nb, sb = leaf_num(fb)
        if na < 0 or nb < 0:
            continue
        is_rv = (na == nb and sa == "r" and sb == "v")
        is_vr = (nb == na + 1 and sa == "v" and sb == "r")
        if not (is_rv or is_vr):
            continue
        sec = ma.get("I", "?")
        transitions.append({
            "fa": fa,
            "fb": fb,
            "kind": "recto_to_verso_same_leaf" if is_rv else "verso_to_recto_cross_leaf",
            "stratum": f"{sec}_{ma.get('L')}",
            "macro_genre": "Catalog_Herbal" if sec == "H" else ("Continuous_Balneo_Recipes" if sec in ("B", "S") else "Other"),
        })

    def test_page_turn_group(sub_trans: list[dict], seed=45):
        rng = np.random.default_rng(seed)
        if len(sub_trans) < 8:
            return None
        # Precompute cross-page `(last_line(fa), first_line(fb))` within each `stratum` so permutation holds section+dialect exact!
        by_st = defaultdict(list)
        for tr in sub_trans:
            by_st[tr["stratum"]].append((fol_lines[tr["fa"]][-1], fol_lines[tr["fb"]][0]))

        obs_n = obs_l1 = obs_s4 = 0
        st_mats = []
        for st, pairs in by_st.items():
            K = len(pairs)
            mn = np.zeros((K, K), dtype=np.int32)
            ml1 = np.zeros((K, K), dtype=np.int32)
            ms4 = np.zeros((K, K), dtype=np.int32)
            for ia in range(K):
                for ib in range(K):
                    n_p, c_l1, c_s4 = pair_sim(pairs[ia][0], pairs[ib][1])
                    mn[ia, ib] = n_p; ml1[ia, ib] = c_l1; ms4[ia, ib] = c_s4
                    if ia == ib:
                        obs_n += n_p; obs_l1 += c_l1; obs_s4 += c_s4
            if K >= 2:
                st_mats.append((K, mn, ml1, ms4))

        obs_l1_pct = 100.0 * obs_l1 / max(obs_n, 1)
        obs_s4_pct = 100.0 * obs_s4 / max(obs_n, 1)
        null_l1 = np.empty(2000, dtype=np.float64)
        null_s4 = np.empty(2000, dtype=np.float64)
        for r in range(2000):
            tn = tl = ts = 0
            for K, mn, ml1, ms4 in st_mats:
                pm = rng.permutation(K)
                ar = np.arange(K)
                tn += int(mn[ar, pm].sum())
                tl += int(ml1[ar, pm].sum())
                ts += int(ms4[ar, pm].sum())
            null_l1[r] = 100.0 * tl / max(tn, 1)
            null_s4[r] = 100.0 * ts / max(tn, 1)

        zl1 = (obs_l1_pct - float(null_l1.mean())) / (float(null_l1.std()) + 1e-12)
        pl1 = float((1 + int(np.sum(null_l1 >= obs_l1_pct - 1e-12))) / 2001.0)
        zs4 = (obs_s4_pct - float(null_s4.mean())) / (float(null_s4.std()) + 1e-12)
        ps4 = float((1 + int(np.sum(null_s4 >= obs_s4_pct - 1e-12))) / 2001.0)
        return {
            "n_page_transitions": len(sub_trans),
            "exact_or_lev1_pct": round(obs_l1_pct, 3),
            "within_section_null_lev1_pct": round(float(null_l1.mean()), 3),
            "lev1_z_score": round(zl1, 2),
            "lev1_perm_p": round(pl1, 5),
            "stem4_pct": round(obs_s4_pct, 3),
            "within_section_null_stem4_pct": round(float(null_s4.mean()), 3),
            "stem4_z_score": round(zs4, 2),
            "stem4_perm_p": round(ps4, 5),
        }

    pt_rv = test_page_turn_group([t for t in transitions if t["kind"] == "recto_to_verso_same_leaf"], seed=451)
    pt_vr = test_page_turn_group([t for t in transitions if t["kind"] == "verso_to_recto_cross_leaf"], seed=452)
    pt_herb = test_page_turn_group([t for t in transitions if t["macro_genre"] == "Catalog_Herbal"], seed=453)
    pt_cont = test_page_turn_group([t for t in transitions if t["macro_genre"] == "Continuous_Balneo_Recipes"], seed=454)

    print(
        f"  [45A] Page-Turn Stem Continuity (Last Line -> Next First Line, stratified by section+dialect):\n"
        f"        Same-Leaf Recto->Verso (n={pt_rv['n_page_transitions']}): d<=1 = {pt_rv['exact_or_lev1_pct']:.2f}% vs {pt_rv['within_section_null_lev1_pct']:.2f}% (z={pt_rv['lev1_z_score']:+.2f}, p={pt_rv['lev1_perm_p']:.4f})\n"
        f"        Cross-Leaf Verso->Recto(n={pt_vr['n_page_transitions']}): d<=1 = {pt_vr['exact_or_lev1_pct']:.2f}% vs {pt_vr['within_section_null_lev1_pct']:.2f}% (z={pt_vr['lev1_z_score']:+.2f}, p={pt_vr['lev1_perm_p']:.4f})\n"
        f"        Catalog Herbal Pages   (n={pt_herb['n_page_transitions']}): d<=1 = {pt_herb['exact_or_lev1_pct']:.2f}% vs {pt_herb['within_section_null_lev1_pct']:.2f}% (z={pt_herb['lev1_z_score']:+.2f}, p={pt_herb['lev1_perm_p']:.4f})\n"
        f"        Continuous Balneo+Rec  (n={pt_cont['n_page_transitions']}): d<=1 = {pt_cont['exact_or_lev1_pct']:.2f}% vs {pt_cont['within_section_null_lev1_pct']:.2f}% (z={pt_cont['lev1_z_score']:+.2f}, p={pt_cont['lev1_perm_p']:.4f})"
    )

    # ---------- 45B: Compile Unified 14-Gate Public Leaderboard (`BENCHMARK.md`) ----------
    r41 = json.loads((ROOT / "results/exp41_thirteen_gate_showdown.json").read_text(encoding="utf-8"))["thirteen_gate_scorecards"]
    r43 = json.loads((ROOT / "results/exp43_denovo_14gate.json").read_text(encoding="utf-8"))["43C_fourteen_gate_comparison"]

    # Evaluate external baselines (Celsus Latin, Rugg Cardan Grille, Stateful Allomorphic Latin Cipher) on 14 gates!
    streams16 = synthesize_benchmark_streams()
    lat_codex = build_codex_from_flat_lines(streams16["Natural_Latin_Celsus"])
    rugg_codex = build_codex_from_flat_lines(streams16["Gen_Rugg_Cardan_Grille_Table"])
    ciph_codex, _ = synthesize_stateful_allomorphic_latin_cipher(seed=2102)

    sc_lat = evaluate_14gate_scorecard(lat_codex, "Natural_Latin_Celsus", seed=455)
    sc_rugg = evaluate_14gate_scorecard(rugg_codex, "Gen_Rugg_Cardan_Grille_Table", seed=456)
    sc_ciph = evaluate_14gate_scorecard(ciph_codex, "Cipher_Stateful_Allomorphic_Latin_7500w", seed=457)

    def upgrade_r41_to_14(entry: dict) -> dict:
        az = float(entry["metrics"].get("diagnostic_renyi2_arrow_z", 0.0))
        ok14 = bool(abs(az) <= 2.00)
        e = json.loads(json.dumps(entry))
        e["metrics"]["C14_renyi2_arrow_abs_z"] = round(abs(az), 2)
        e["gate_pass_flags"]["C14_time_symmetric_arrow_le_20"] = ok14
        e["n_gates_passed_14"] = int(entry["n_gates_passed"]) + (1 if ok14 else 0)
        return e

    board = [
        ("Voynich_MS408_Real", "Target Manuscript (`@P`)", r43["Voynich_MS408_Real"]),
        ("Gen_DeNovo_15c_SlotMorpheme_Workshop", "15c Manual Desk (*De Novo*, Zero MS408 Words, `exp43`)", r43["Gen_DeNovo_15c_SlotMorpheme_Workshop"]),
        ("Gen_SlotTemplate_Manual_Workshop_15c", "15c Manual Desk (Borrowed Section Vocab, `exp41`)", upgrade_r41_to_14(r41["Gen_SlotTemplate_Manual_Workshop_15c"])),
        ("Cipher_Stateful_Allomorphic_Latin_7500w", "100%-Lossless Stateful Latin Codebook (`exp21B`)", sc_ciph),
        ("Gen_SectionRegister_Manual_SelfCitation", "4-Section Vorlage + Self-Citation (`exp37`)", upgrade_r41_to_14(r41["Gen_SectionRegister_Manual_SelfCitation_exp37"])),
        ("Gen_Hierarchical_Sheet_Line_Automaton", "3-Scale Dirichlet Automaton (`exp21A`)", upgrade_r41_to_14(r41["Gen_Hierarchical_Sheet_Line_Automaton_exp21"])),
        ("Gen_LineReset_Domino_FST", "Memoryless Line-Reset Domino FST (`exp16`)", upgrade_r41_to_14(r41["Gen_LineReset_Domino_FST"])),
        ("Gen_Rugg_Cardan_Grille_Table", "Uncoupled Rugg Cardan Grille (`exp16`)", sc_rugg),
        ("Natural_Latin_Celsus", "Sequential Medical Latin (*De Medicina*, `exp16`)", sc_lat),
    ]

    # Build deterministic `BENCHMARK.md`
    md = [
        "# Voynich MS 408 — Unified 14-Gate Structural Benchmark Leaderboard",
        "",
        "Automatically generated by [`src/exp45_cross_page_continuity_and_leaderboard.py`](src/exp45_cross_page_continuity_and_leaderboard.py).",
        "To evaluate any custom plaintext, ciphertext, or generator stream from the command line, run:",
        "",
        "```bash",
        "python3 voynich_bench.py --input your_stream.txt --name MyCandidate --json-out my_report.json",
        "```",
        "",
        "## 14 Empirical Gates (`C1`–`C14`)",
        "",
        "| Gate | Empirical Property (`MS 408` Reference) | Pass Criterion | Primary Experiment |",
        "| :--- | :--- | :--- | :--- |",
        "| **C1** | Conditional Character Entropy $H_2$ (`2.17`b) | `[1.85, 2.45]` bits | `exp16`, `exp21` |",
        "| **C2** | Within-Line `Ending -> Onset` Domino Excess MI (`0.104`b) | `>= 0.080` bits | `exp3`, `exp6` |",
        "| **C3** | Mid-Paragraph Line-Wrap Domino Retention (`0.088` global / `~0.0` within-folio) | `<= 0.150` (Reset) | `exp13A` |",
        "| **C4** | Self-Valence Word Reduplication Spearman $r$ (`+0.46`) | `>= +0.250` | `exp3A` |",
        "| **C5** | Open-Vocabulary `Pos + Domino` OOV Gain (`+0.159` b/w) | `>= +0.100` b/w | `exp12B` |",
        "| **C6** | Cross-Line 1-Edit (`d=1`) Stem Priming $z$ (`+10.80`) | `>= +3.00` | `exp17` |",
        "| **C7** | Fixed 100-Word-Block Katz/Fano Burstiness (`1.100`) | `>= 1.040` | `exp18B` |",
        "| **C8** | Paragraph-Initial `Line 1, w_0` Hapax Spike (`+36.5%`) | `>= +12.0%` | `exp19A`, `exp22A` |",
        "| **C9** | Conjoint Bifolio Sheet Cosine Gap (`+0.150`) | `>= +0.050` | `exp14B`, `exp20A` |",
        "| **C10** | PPMI Co-Occurrence Clique Enrichment Ratio (`1.00x` null) | `<= 1.50x` (No Clique) | `exp28` |",
        "| **C11** | PPMI Effective Spectral Rank Ratio `PR / V` (`0.059`) | `<= 0.105` (4-Reg) | `exp28`, `exp37` |",
        "| **C12** | Boundary-Excluded Interior Positional Slot Syntax $z$ (`+16.0`) | `>= +3.00` | `exp35A`, `exp39` |",
        "| **C13** | Supra-Domino Non-Identical Collocations $z$ (`+9.1`) | `>= +3.00` | `exp36` |",
        "| **C14** | Root-Level Rényi-2 Directional Arrow Symmetry `|z|` (`0.11`) | `<= 2.00` (Symmetric) | `exp35B`, `exp43` |",
        "",
        "## Comparative Leaderboard (`v2.4.0`)",
        "",
        "| Stream / Hypothesis | Category | Score (`/14`) | C1 $H_2$ | C2 Dom | C3 Wrap | C4 Redup | C6 d1-z | C7 Fano | C10 Cliq | C11 Rank | C12 Slot-z | C13 Idiom-z | C14 `|Arr-z|` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    leaderboard_json = []
    for key, cat, sc in board:
        m = sc["metrics"]
        g14 = sc["n_gates_passed_14"]
        md.append(
            f"| **`{key}`** | {cat} | **`{g14} / 14`** | "
            f"`{m['C1_char_h2_bits']:.2f}` | `{m['C2_within_line_domino_mi_bits']:.3f}` | `{m['C3_line_wrap_retention_ratio']:.2f}` | "
            f"`{m['C4_self_valence_redup_r']:+.2f}` | `{m['C6_cross_line_lev1_z']:+.1f}` | `{m['C7_block100_fano_burstiness']:.3f}` | "
            f"`{m['C10_ppmi_clustering_ratio']:.2f}x` | `{m['C11_ppmi_spectral_rank_ratio']:.3f}` | "
            f"`{m['C12_interior_pos_slot_syntax_z']:+.1f}` | `{m['C13_supra_domino_idiom_z']:+.1f}` | `{m['C14_renyi2_arrow_abs_z']:.2f}` |"
        )
        leaderboard_json.append({
            "stream": key,
            "category": cat,
            "gates_passed_14": g14,
            "metrics": m,
            "gate_pass_flags": sc["gate_pass_flags"],
        })

    md.extend([
        "",
        "> **Epistemic Scope Note**: Passing `14 / 14` gates (`Gen_DeNovo_15c_SlotMorpheme_Workshop`) establishes **constructive manual sufficiency**—proving that a 15th-century quill-and-parchment desk procedure with zero borrowed Voynich words can reproduce all 14 measured statistical regularities simultaneously. As proved in `exp21B` (`~94.5%` residual word-entropy freedom) and `exp24`, statistical sufficiency neither proves non-linguistic generation nor excludes a lossless word-level codebook/shorthand system operated under the same 1-line slot protocol.",
        "",
    ])
    (ROOT / "BENCHMARK.md").write_text("\n".join(md), encoding="utf-8")
    print(f"  [45B] Wrote BENCHMARK.md with {len(board)} streams across 14 gates.")

    out = {
        "45A_cross_page_boundary_continuity": {
            "SameLeaf_Recto_to_Verso": pt_rv,
            "CrossLeaf_Verso_to_Recto": pt_vr,
            "Catalog_Herbal_Pages": pt_herb,
            "Continuous_Balneo_and_Recipes": pt_cont,
        },
        "45B_fourteen_gate_leaderboard": leaderboard_json,
    }
    (ROOT / "results/exp45_page_continuity_and_leaderboard.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp45()
