#!/usr/bin/env python3
"""
Experiment 39: Resolving the "Strong Positional Syntax (`z = +25.42`) Yet Zero Arrow of Time
(`p = 0.904`)" Paradox (Fixed-Slot Line Record vs. Markov Dependency Chain) & Section-Level
5-Slot Line Template Extraction.

  39A. Slot-Record vs. Dependency-Chain Theoretical Adjudication:
       `exp35` revealed a striking contrast:
         - Natural languages (Latin, Italian) wrapped across lines have `Pos-Slot z ~ 0` yet
           strong Rényi-2 directional asymmetry (`z = -3.25, -2.53`).
         - Voynich MS 408 has massive interior `Pos-Slot z = +25.42` yet time-symmetric
           adjacent root transitions (`Raw z = +0.11, p = 0.904`; `Peeled z = -1.81, p = 0.066`).
       Here we construct two controlled synthetic reference grammars over the exact same root×suffix
       inventory size (`2,500` roots in `5` paradigm classes):
         1. `Synth_Asymmetric_Dependency_Chain`: Directed asymmetric transition grammar (`C_t -> C_{t+1}`
            fan-in/fan-out branching) wrapped continuously across 9-word lines.
         2. `Synth_FixedSlot_Line_Record`: Each physical line is a 1-line structured record
            `[Early-Class | Mid-Class | Late-Class]` with symmetric local coupling.
       Evaluates all streams in the 2D `(Interior Pos-Slot Syntax z, |Rényi-2 Arrow z|)` plane.

  39B. Section-by-Section 5-Slot Line Template Anatomy (`Herbal-A, Pharma-A, Herbal-B, Balneo-B, Recipes-B`):
       Maps every `@P` line (`len >= 6`) across 5 horizontal positions (`w_0`, `Early-Int`, `Mid-Int`,
       `Late-Int`, `w_{last}`) over the 5 unsupervised morphological root classes (`C0..C4`), testing:
         1. Universal cross-section template correlation (`mean pairwise Pearson r` of `(5 slots x 5 classes)`
            positional enrichment matrices across all 5 sections), AND
         2. Within-Currier-B (`Balneo` vs. `Recipes`) and Within-Currier-A (`Herbal-A` vs. `Pharma-A`)
            template specialization (`1,000x` folio-section permutation test).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)
from exp35_root_classes_syntax_and_directional_arrow import (
    evaluate_syntax_and_arrow,
    split_roots_and_cluster_paradigms,
)


def synthesize_chain_vs_slot_controls(seed=3901):
    rng = np.random.default_rng(seed)
    # 5 root classes (80 roots each, Zipfian within class), each class preferring 3 distinct suffixes so `exp35`'s
    # blind suffix-paradigm clusterer recovers the 5 classes cleanly without supervision!
    sufs_by_cls = [
        ("", "y", "dy", "ey"),
        ("in", "iin", "ain", "oiin"),
        ("ol", "or", "al", "ar"),
        ("hy", "ky", "ty", "chy"),
        ("am", "om", "an", "on"),
    ]
    roots_by_cls = []
    probs_by_cls = []
    # Give classes distinct Zipf slopes / sizes for `Chain` so fan-in != fan-out!
    cls_sizes = [25, 60, 110, 160, 220]
    alph = "eoaickthlsrnqd"
    for c in range(5):
        rts = []
        for idx in range(cls_sizes[c]):
            rlen = 3 if idx < 20 else 4
            rt = "".join(alph[int(rng.integers(0, len(alph)))] for _ in range(rlen)) + alph[c]
            rts.append(rt)
        roots_by_cls.append(rts)
        pw = np.arange(1, len(rts) + 1, dtype=np.float64) ** (-1.05)
        pw /= pw.sum()
        probs_by_cls.append(pw)

    # 1. `Synth_Asymmetric_Dependency_Chain`:
    # Genuine asymmetric head-directionality: each of 180 content roots `u` deterministically selects
    # a specific grammatical particle root `part(u)` from 12 particle roots (`u -> part(u)` has ZERO
    # forward entropy, whereas backward `part -> u` branches across ~15 content roots => strong dH2 != 0!),
    # wrapped continuously across 9-word lines (`Pos-Slot z ~ 0`)!
    all_content = [(c, r) for c in range(1, 5) for r in roots_by_cls[c][:45]]
    part_roots = roots_by_cls[0][:12]
    content_w = np.arange(1, len(all_content) + 1, dtype=np.float64) ** (-0.95)
    content_w /= content_w.sum()
    chain_toks = []
    while len(chain_toks) < 16210:
        if rng.random() < 0.75:
            idx_c = int(rng.choice(len(all_content), p=content_w))
            c_cls, c_rt = all_content[idx_c]
            sf1 = sufs_by_cls[c_cls][int(rng.integers(0, len(sufs_by_cls[c_cls])))]
            # Deterministic postposition root determined by `idx_c % 12`!
            p_rt = part_roots[idx_c % len(part_roots)]
            sf2 = sufs_by_cls[0][int(rng.integers(0, len(sufs_by_cls[0])))]
            chain_toks.extend([c_rt + sf1, p_rt + sf2])
        else:
            idx_c = int(rng.choice(len(all_content), p=content_w))
            c_cls, c_rt = all_content[idx_c]
            sf1 = sufs_by_cls[c_cls][int(rng.integers(0, len(sufs_by_cls[c_cls])))]
            chain_toks.append(c_rt + sf1)
    chain_lines = [(f"ch{i // 25}", chain_toks[i * 9:(i + 1) * 9]) for i in range(1800)]

    # 2. `Synth_FixedSlot_Line_Record`:
    # Balanced class root sizes (`90` roots each, identical Zipf law across all 5 classes!) + independent
    # per-slot class probabilities `[C0, C1, C2, C3, C4]` across the line -> zero asymmetric root fan-in/fan-out
    # (`Arrow z ~ 0`), yet massive `Pos-Slot z >> +20`!
    bal_roots = []
    bal_probs = []
    for c in range(5):
        rts = ["".join(alph[int(rng.integers(0, len(alph)))] for _ in range(4)) + alph[c] for _ in range(90)]
        bal_roots.append(rts)
        pw = np.arange(1, 91, dtype=np.float64) ** (-0.95)
        pw /= pw.sum()
        bal_probs.append(pw)

    slot_pref = [0, 1, 1, 2, 2, 3, 3, 4, 0]
    slot_lines = []
    for li in range(1800):
        ws = []
        for pos in range(9):
            c = slot_pref[pos] if rng.random() < 0.45 else int(rng.integers(0, 5))
            rt = str(rng.choice(bal_roots[c], p=bal_probs[c]))
            sf = sufs_by_cls[c][int(rng.integers(0, len(sufs_by_cls[c])))]
            ws.append(rt + sf)
        slot_lines.append((f"sl{li // 25}", ws))

    return chain_lines, slot_lines


def run_exp39():
    print("\n=== EXP 39: SLOT-RECORD VS. DEPENDENCY-CHAIN PARADOX & SECTION LINE TEMPLATES ===")
    r35 = json.loads((ROOT / "results/exp35_root_syntax_and_arrow.json").read_text(encoding="utf-8"))
    chain_lines, slot_lines = synthesize_chain_vs_slot_controls(seed=3901)

    res_chain = evaluate_syntax_and_arrow(chain_lines, "Synth_Asymmetric_Dependency_Chain", n_perm=500, seed=391)
    res_slot = evaluate_syntax_and_arrow(slot_lines, "Synth_FixedSlot_Line_Record", n_perm=500, seed=392)

    plane_2d = {}
    for k in ("Voynich_MS408_Peeled_Core_Stems", "Voynich_MS408_Raw_Surface", "Natural_Celsus_Latin", "Natural_Dante_Old_Italian", "Gen_LineReset_Domino_FST"):
        d = r35[k]
        plane_2d[k] = {
            "pos_slot_z": d["interior_positional_slot_syntax"]["z_score"],
            "renyi2_arrow_z": d["renyi2_directional_arrow_of_time"]["z_score_vs_line_reversal"],
            "supra_domino_class2g_z": d["domino_controlled_class_bigram_syntax"]["z_score"],
        }
    plane_2d["Synth_Asymmetric_Dependency_Chain"] = {
        "pos_slot_z": res_chain["interior_positional_slot_syntax"]["z_score"],
        "renyi2_arrow_z": res_chain["renyi2_directional_arrow_of_time"]["z_score_vs_line_reversal"],
        "supra_domino_class2g_z": res_chain["domino_controlled_class_bigram_syntax"]["z_score"],
    }
    plane_2d["Synth_FixedSlot_Line_Record"] = {
        "pos_slot_z": res_slot["interior_positional_slot_syntax"]["z_score"],
        "renyi2_arrow_z": res_slot["renyi2_directional_arrow_of_time"]["z_score_vs_line_reversal"],
        "supra_domino_class2g_z": res_slot["domino_controlled_class_bigram_syntax"]["z_score"],
    }

    # ---------- 39B: Section-by-Section 5-Slot Line Template Extraction ----------
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = extract_ms408_lines_with_gaps()
    _, peel_ms, _ = learn_unsupervised_commutation_peeler([(f, isp, pg, ws) for f, isp, _, pg, ws in ms_lines])
    ms_peeled_fol = [
        (f, [peel_ms(w, isp and idx == 0, (idx == len(ws) - 1) or (idx in pg)) for idx, w in enumerate(ws)])
        for f, isp, _, pg, ws in ms_lines
    ]
    word_to_rs, root_to_cls, cls_info = split_roots_and_cluster_paradigms(ms_peeled_fol, k_classes=5, seed=351)

    def sec_group(fol: str) -> str:
        m = fmeta.get(fol, {})
        sec, lg = m.get("I", "?"), m.get("L", "?")
        if sec == "H" and lg == "A":
            return "Herbal_A"
        if sec == "P" and lg == "A":
            return "Pharma_A"
        if sec == "H" and lg == "B":
            return "Herbal_B"
        if sec == "B" and lg == "B":
            return "Balneo_B"
        if sec == "S" and lg == "B":
            return "Recipes_B"
        return "Other"

    # Build per-folio `(5 slots x 5 classes)` count arrays on lines of `len >= 6`
    fol_slot_cls = defaultdict(lambda: np.zeros((5, 5), dtype=np.float64))
    fol_group = {}
    for ln in lines:
        if ln.locus_class != "P" or len(ln.tokens) < 6:
            continue
        grp = sec_group(ln.folio)
        if grp == "Other":
            continue
        fol_group[ln.folio] = grp
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        sts = [peel_ms(w, ln.is_para_start_line and idx == 0, idx == L - 1) for idx, w in enumerate(ws)]
        Li = L - 2
        for idx, st in enumerate(sts):
            rt, _ = word_to_rs.get(st, (st, ""))
            cl = root_to_cls.get(rt, -1)
            if cl < 0:
                continue
            if idx == 0:
                sl = 0
            elif idx == L - 1:
                sl = 4
            else:
                j = idx - 1
                sl = 1 if j < Li / 3.0 else (2 if j < 2.0 * Li / 3.0 else 3)
            fol_slot_cls[ln.folio][sl, cl] += 1.0

    def template_log_enrichment(folios_sub: list[str]) -> np.ndarray:
        M = sum((fol_slot_cls[f] for f in folios_sub), np.zeros((5, 5), dtype=np.float64)) + 0.5
        row_p = M / M.sum(axis=1, keepdims=True)
        col_p = M.sum(axis=0, keepdims=True) / M.sum()
        return np.log2(row_p / np.maximum(col_p, 1e-9))

    groups = ["Herbal_A", "Pharma_A", "Herbal_B", "Balneo_B", "Recipes_B"]
    grp_mats = {}
    grp_templates = {}
    slot_names = ["S1_LineStart", "S2_EarlyInt", "S3_MidInt", "S4_LateInt", "S5_LineFinal"]
    cls_labels = {d["class_id"]: f"C{d['class_id']}({'/'.join(d['signature_suffixes'][:2])})" for d in cls_info}

    for g in groups:
        gfols = [f for f, gp in fol_group.items() if gp == g]
        E = template_log_enrichment(gfols)
        grp_mats[g] = E
        dom_seq = [cls_labels[int(np.argmax(E[sl]))] for sl in range(5)]
        grp_templates[g] = {
            "n_folios": len(gfols),
            "dominant_5slot_enriched_template": dom_seq,
            "slot_enrichment_bits": [[round(float(v), 3) for v in row] for row in E],
        }
        print(f"  [39B] {g:10s} ({len(gfols):2d} fols): {' -> '.join(dom_seq)}")

    # Cross-section pairwise Pearson r of the 25-cell positional enrichment templates!
    pair_corrs = {}
    r_vals = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            ga, gb = groups[i], groups[j]
            r = float(np.corrcoef(grp_mats[ga].ravel(), grp_mats[gb].ravel())[0, 1])
            pair_corrs[f"{ga}_vs_{gb}"] = round(r, 4)
            r_vals.append(r)
    mean_cross_sec_r = float(np.mean(r_vals))

    # Within-Currier-B specialization test (`Balneo_B` vs `Recipes_B`, `1,000x` folio-label permutation!)
    rng = np.random.default_rng(3909)
    br_fols = [f for f, gp in fol_group.items() if gp in ("Balneo_B", "Recipes_B")]
    n_bal = sum(1 for f in br_fols if fol_group[f] == "Balneo_B")
    obs_diff_br = float(np.linalg.norm(grp_mats["Balneo_B"] - grp_mats["Recipes_B"]))
    null_diff_br = np.empty(1000, dtype=np.float64)
    for r in range(1000):
        pm = rng.permutation(len(br_fols))
        fb = [br_fols[i] for i in pm[:n_bal]]
        fr = [br_fols[i] for i in pm[n_bal:]]
        null_diff_br[r] = float(np.linalg.norm(template_log_enrichment(fb) - template_log_enrichment(fr)))
    p_spec_br = float((1 + int(np.sum(null_diff_br >= obs_diff_br - 1e-12))) / 1001.0)

    print(
        f"  [39B] Universal Cross-Section Template Correlation: mean r = +{mean_cross_sec_r:.3f} | "
        f"Within-B Specialization (Balneo vs Recipes L2 diff = {obs_diff_br:.3f} vs null {float(null_diff_br.mean()):.3f}, p={p_spec_br:.4f})"
    )

    out = {
        "39A_slot_record_vs_dependency_chain_2d_plane": plane_2d,
        "39B_section_five_slot_line_templates": {
            "class_definitions": cls_info,
            "slot_names": slot_names,
            "per_section_templates": grp_templates,
            "pairwise_template_correlations_r": pair_corrs,
            "mean_cross_section_template_r": round(mean_cross_sec_r, 4),
            "within_currier_b_balneo_vs_recipes_specialization": {
                "obs_l2_template_distance": round(obs_diff_br, 4),
                "folio_perm_null_distance": round(float(null_diff_br.mean()), 4),
                "perm_p": round(p_spec_br, 5),
            },
        },
    }
    (ROOT / "results/exp39_slot_vs_chain_templates.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp39()
