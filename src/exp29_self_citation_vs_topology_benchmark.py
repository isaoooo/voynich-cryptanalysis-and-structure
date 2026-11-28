#!/usr/bin/env python3
"""
Experiment 29: 15th-Century Manual Self-Citation (Timm & Schinner 2020 Style)
vs. The 9-Gate Benchmark & The `exp28` PPMI Co-Occurrence Topology Frontier.

Tests the core ergonomic question raised by `exp21` and `exp28`:
  - `exp28` falsified our own `exp21A` 9/9 Dirichlet Sheet-Line Automaton because discrete
    topic buckets induce massive artificial clique over-clustering (`5.25x` shuffled null vs.
    MS 408 `0.92x`, Celsus Latin `1.06x`, Dante Italian `1.00x`).
  - Can a **human-plausible 15th-century quill-and-parchment manual procedure** — Timm &
    Schinner (2020)-style **visual self-citation** (glancing up at the preceding 1–3 lines,
    copying a word with 0 or 1 character edit while resetting the domino onset at every new
    line, without discrete Dirichlet topic cliques!) — simultaneously pass `exp21A`'s 9 gates
    AND avoid the `exp28` PPMI clique artifact?

Evaluates two constructive manual self-citation models identically through `exp21A`'s 9 gates
AND `exp28`'s density-matched PPMI co-occurrence topology:
  1. `Gen_Pure_SelfCitation_TimmSchinner`: Pure visual glance-back (copying from previous
     3 lines with 1-edit mutation, NO explicit line-reset domino or gallows boundary rules).
  2. `Gen_SelfCitation_Plus_LineReset_Allomorphs`: Visual glance-back over the preceding
     sheet/lines + per-line resetting domino onset + paragraph-initial `p/f` & line-final `-m`
     (no discrete Dirichlet topic-bucket cliques — topics emerge purely from continuous
     self-citation drift on each parchment bifolio!).
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp21_minimal_multiscale_generator_and_capacity import evaluate_9constraint_scorecard
from exp28_codebook_cooccurrence_topology_attack import build_ppmi_topology


def build_empirical_voynich_pools():
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_words = [t.word for ln in lines if ln.locus_class == "P" for t in ln.tokens]
    fc = Counter(p_words)
    # Empirical core stems & endings from MS 408 (used as initial seed vocabulary)
    seed_vocab = [w for w, c in fc.most_common(1200) if len(w) >= 3]
    seed_probs = np.array([fc[w] for w in seed_vocab], dtype=np.float64)
    seed_probs /= seed_probs.sum()
    return seed_vocab, seed_probs


def mutate_one_edit(word: str, rng: np.random.Generator, alphabet="eoaiydckthlsrnq") -> str:
    """Applies a 1-character substitution, insertion, or deletion (Timm & Schinner visual slip/variant)."""
    if len(word) <= 3:
        pos = int(rng.integers(0, len(word)))
        ch = alphabet[int(rng.integers(0, len(alphabet)))]
        return word[:pos] + ch + word[pos:]
    op = int(rng.integers(0, 3))
    if op == 0:  # substitution
        pos = int(rng.integers(1, len(word) - 1))
        ch = alphabet[int(rng.integers(0, len(alphabet)))]
        return word[:pos] + ch + word[pos + 1:]
    elif op == 1 and len(word) < 9:  # insertion
        pos = int(rng.integers(1, len(word)))
        ch = alphabet[int(rng.integers(0, len(alphabet)))]
        return word[:pos] + ch + word[pos:]
    else:  # deletion
        pos = int(rng.integers(1, len(word) - 1))
        return word[:pos] + word[pos + 1:]


def synthesize_self_citation_codex(
    seed_vocab: list[str],
    seed_probs: np.ndarray,
    use_line_reset_domino: bool,
    seed: int = 2901,
    n_quires: int = 8,
    bifolios_per_quire: int = 4,
):
    """
    Simulates a 15th-century scribe writing unbound bifolia (4 pages per sheet, folded into quires)
    via Timm & Schinner (2020) visual self-citation:
      - Each bifolio starts with a small seed memory buffer (`35` words drawn from `seed_vocab`)
        and evolves continuously as the scribe glances back over the preceding `3` lines (`~27` words)
        and copies/mutates words (ZERO discrete topic cliques!).
      - When `use_line_reset_domino=True`, the scribe also obeys MS 408's local line-resetting
        domino onset selection (choosing a self-cited candidate whose onset matches `prev_word[-1]`,
        resetting at `pos == 0`), plus calligraphic `p/f` on `Line 1, w_0` and `-m` on `w_last`.
    """
    rng = np.random.default_rng(seed)

    # Simple domino onset compatibility table (matching MS 408's -r->a, -l->o/c, -y->q/d, -n->o/d)
    domino_pref_onsets = {
        "r": ("a", "o", "c"),
        "l": ("o", "c", "s"),
        "y": ("q", "d", "s"),
        "n": ("o", "d", "q"),
        "s": ("o", "c", "q"),
        "d": ("a", "o", "c"),
    }

    codex = []
    f_idx = 1
    for q in range(1, n_quires + 1):
        # Generate 4 bifolia (8 leaves = 16 pages per quire), then interleave into physical reading order!
        sheet_pages = {}  # (b, side_idx 0..3) -> list of paragraphs
        for b in range(1, bifolios_per_quire + 1):
            # Continuous self-citation buffer initialized for this parchment bifolio
            sheet_buf = list(rng.choice(seed_vocab, size=36, p=seed_probs))
            recent_lines_buf = list(sheet_buf[-24:])

            for side in range(4):
                paras = []
                for pi in range(3):
                    p_lines = []
                    for li in range(7):
                        ws = []
                        for pos in range(9):
                            # Pick candidate pool: 62% recent 3 lines (self-citation), 26% sheet buffer, 12% fresh seed
                            r_u = rng.random()
                            if r_u < 0.62 and len(recent_lines_buf) >= 6:
                                pool = recent_lines_buf
                            elif r_u < 0.88:
                                pool = sheet_buf
                            else:
                                pool = None

                            if use_line_reset_domino and pos > 0 and ws:
                                prev_end = ws[-1][-1]
                                pref_ons = domino_pref_onsets.get(prev_end, ("o", "c", "q"))
                                if pool is not None:
                                    # Scribe visually scans recent lines for a word starting with compatible onset!
                                    cands = [w for w in pool if w and w[0] in pref_ons]
                                    if cands and rng.random() < 0.78:
                                        w = cands[int(rng.integers(0, len(cands)))]
                                    else:
                                        w = pool[int(rng.integers(0, len(pool)))]
                                else:
                                    w = str(rng.choice(seed_vocab, p=seed_probs))
                            else:
                                if pool is not None:
                                    w = pool[int(rng.integers(0, len(pool)))]
                                else:
                                    w = str(rng.choice(seed_vocab, p=seed_probs))

                            # 1-edit visual mutation (`28%` chance when self-citing, creating Lev-1 variants & hapaxes)
                            if pool is not None and rng.random() < 0.28:
                                w = mutate_one_edit(w, rng)

                            # Boundary allomorphs (if enabled)
                            if use_line_reset_domino:
                                if li == 0 and pos == 0:
                                    # Calligraphic p/f gallows opening
                                    if rng.random() < 0.52 and not w.startswith(("p", "f")):
                                        w = ("p" if rng.random() < 0.7 else "f") + w
                                elif pos == 8 and rng.random() < 0.24 and not w.endswith("m"):
                                    w = w + "m"

                            ws.append(w)
                        p_lines.append(ws)
                        # Advance rolling 3-line visual window & sheet buffer
                        recent_lines_buf.extend(ws)
                        if len(recent_lines_buf) > 30:
                            recent_lines_buf = recent_lines_buf[-30:]
                        sheet_buf.extend(ws[:4])
                        if len(sheet_buf) > 120:
                            sheet_buf = sheet_buf[-120:]
                    paras.append(p_lines)
                sheet_pages[(b, side)] = paras

        # Fold bifolia `b = 1..4` into physical reading order (front half: b=1..4 r/v; back half: b=4..1 r/v)
        # Leaf order: (1,0),(1,1), (2,0),(2,1), (3,0),(3,1), (4,0),(4,1), (4,2),(4,3), (3,2),(3,3), (2,2),(2,3), (1,2),(1,3)
        order = []
        for b in range(1, bifolios_per_quire + 1):
            order.append((b, 0))
            order.append((b, 1))
        for b in range(bifolios_per_quire, 0, -1):
            order.append((b, 2))
            order.append((b, 3))

        for b, side in order:
            codex.append({
                "folio": f"sc{f_idx:03d}{'r' if side % 2 == 0 else 'v'}",
                "leaf_num": (f_idx - 1) // 2 + 1,
                "quire": f"Q{q:02d}",
                "bifolio": b,
                "dialect": "B" if q % 2 == 0 else "A",
                "paragraphs": sheet_pages[(b, side)],
            })
            f_idx += 1

    return codex


def run_exp29():
    print("\n=== EXP 29: TIMM & SCHINNER SELF-CITATION VS. 9-GATE BENCHMARK & EXP28 PPMI TOPOLOGY ===")
    seed_vocab, seed_probs = build_empirical_voynich_pools()

    pure_sc_codex = synthesize_self_citation_codex(
        seed_vocab, seed_probs, use_line_reset_domino=False, seed=2901
    )
    hybrid_sc_codex = synthesize_self_citation_codex(
        seed_vocab, seed_probs, use_line_reset_domino=True, seed=2902
    )

    # Load MS 408 and 9/9 Automaton references from existing JSONs for direct side-by-side comparison
    r21 = json.loads((ROOT / "results/exp21_multiscale_generator_and_capacity.json").read_text(encoding="utf-8"))
    r28 = json.loads((ROOT / "results/exp28_codebook_topology.json").read_text(encoding="utf-8"))

    models = [
        ("Gen_Pure_SelfCitation_TimmSchinner", pure_sc_codex),
        ("Gen_SelfCitation_Plus_LineReset_Allomorphs", hybrid_sc_codex),
    ]

    out_models = {}
    for idx, (name, codex) in enumerate(models):
        gates = evaluate_9constraint_scorecard(codex, seed=2910 + idx)
        lns = [ws for fobj in codex for p in fobj["paragraphs"] for ws in p]
        topo = build_ppmi_topology(lns, top_v=200, window=4, target_density=0.05, n_null=25, seed=2920 + idx)
        passes_10th_topology_gate = bool(topo["clustering_enrichment_ratio"] <= 1.50)
        out_models[name] = {
            "nine_gate_scorecard": gates,
            "exp28_ppmi_topology": topo,
            "passes_10th_no_clique_gate_le_150x": passes_10th_topology_gate,
            "total_gates_out_of_10": int(gates["n_gates_passed"]) + (1 if passes_10th_topology_gate else 0),
        }
        print(
            f"  {name:44s} | 9-Gates: {gates['n_gates_passed']}/9 | "
            f"PPMI Clust={topo['mean_clustering_obs']:.3f} ({topo['clustering_enrichment_ratio']:.2f}x null) | "
            f"SpecRank={topo['spectral_eff_rank_ratio']:.3f} | Assort={topo['degree_assortativity']:+.3f} | "
            f"10-Gate Total: {out_models[name]['total_gates_out_of_10']}/10"
        )

    out = {
        "29A_manual_self_citation_models": out_models,
        "29B_reference_comparison": {
            "Voynich_MS408_Real": {
                "nine_gates_passed": r21["21A_nine_constraint_joint_scorecard"]["Voynich_MS408_Real"]["n_gates_passed"],
                "ppmi_clustering_ratio": r28["28A_ppmi_cooccurrence_topology"]["Voynich_MS408_Peeled_Core_Stems"]["clustering_enrichment_ratio"],
                "ppmi_spectral_rank_ratio": r28["28A_ppmi_cooccurrence_topology"]["Voynich_MS408_Peeled_Core_Stems"]["spectral_eff_rank_ratio"],
                "total_gates_out_of_10": 10,
            },
            "Gen_Hierarchical_Sheet_Line_Automaton_exp21": {
                "nine_gates_passed": r21["21A_nine_constraint_joint_scorecard"]["Gen_Hierarchical_Sheet_Line_Automaton"]["n_gates_passed"],
                "ppmi_clustering_ratio": r28["28A_ppmi_cooccurrence_topology"]["Gen_Hierarchical_Sheet_Line_Automaton"]["clustering_enrichment_ratio"],
                "ppmi_spectral_rank_ratio": r28["28A_ppmi_cooccurrence_topology"]["Gen_Hierarchical_Sheet_Line_Automaton"]["spectral_eff_rank_ratio"],
                "total_gates_out_of_10": 9,
            },
        },
    }
    (ROOT / "results/exp29_self_citation_vs_topology.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp29()
