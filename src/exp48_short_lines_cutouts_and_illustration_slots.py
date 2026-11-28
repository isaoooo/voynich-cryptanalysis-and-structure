#!/usr/bin/env python3
"""
Experiment 48: Short Paragraph-Final Lines, Illustration-Split `<->` Cutouts &
Illustration-Regime 5-Slot Semantics (`Compression vs. Truncation`).

Directly tests Reviewer AI2's Idea #1 and Reviewer AI1's Priority #2:
  48A. **Short Paragraph-Final Lines (`3 <= L <= 5` words) — Compression vs. Truncation**:
       Learns the canonical `5-slot x 5-root-class` template on full-width non-final lines
       (`8 <= L <= 11` words) and tests two competing cognitive production models on short
       paragraph-ending lines (`3 <= L <= 5` words):
         - **Elastic Record Compression**: Token `j` in `[0..L-1]` maps onto `Slot int(5*j/L)`
           so even a 4-word final line completes the full `[Start .. End]` 5-slot cycle.
         - **Left-to-Right Stream Truncation**: Token `j` maps onto `Slot int(5*j/9.5)`
           so a 4-word line fills only `Slots 0..1` and stops abruptly when text runs out.
       Evaluates both root-class held-out log-likelihood (`paired Wilcoxon`) AND terminal
       `-m` closing rate (`L-1` on short final lines vs. full lines vs. interior `L-2`)!

  48B. **Illustration-Split `<->` Lines (`Left_Seg <-> Right_Seg` around botanical/nymph drawings)**:
       Tests whether the 5-slot line template **spans continuously across the drawing**
       (`Continuous_1Line_Span`: `0..4` across `Left + Right`) or **resets into two sub-records**
       (`Dual_SubLine_Reset`: `Left` mapped `0..4` and `Right` mapped `0..4` independently),
       alongside pre-`<->` `-m` closure!

  48C. **Illustration-Regime Slot Semantics (`5 Sections x 5 Slots`)**:
       Decomposes cross-section variance **slot by slot (`Slot 0 .. Slot 4`)** across MS 408's
       five major visual regimes (`Herbal-A`, `Pharma-A`, `Herbal-B`, `Balneo-B`, `Recipes-B`)
       to identify which horizontal slots shift most strongly with page illustration genre vs.
       remain invariant (`1,000x` folio-permutation test).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp35_root_classes_syntax_and_directional_arrow import split_roots_and_cluster_paradigms
from ivtff_parser import parse_ivtff


def extract_segmented_prose_lines(path: Path):
    """
    Parses `@P` prose lines while preserving `<->` illustration-gap segment boundaries!
    """
    _, _, fmeta = parse_ivtff(str(path), exclude_uncertain=True)
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    rows = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw or raw.startswith("#"):
            continue
        m = line_re.match(raw)
        if not m:
            continue
        fol, lid, ltag, body = m.groups()
        core = re.sub(r"^[@+*=~&]+", "", ltag)
        if not core.startswith("P"):
            continue
        is_pstart = ltag.startswith("@") or ltag.startswith("*") or ("<%>" in body)
        is_pend = ltag.startswith("=") or ("<$>" in body)
        s = re.sub(r"<!.*?>", "", body)
        s = s.replace("<%>", ".").replace("<$>", ".")
        # Split explicitly on `<->` illustration gaps before stripping remaining tags
        raw_segs = s.split("<->")
        segs = []
        for rs in raw_segs:
            rs = re.sub(r"<[^>]*>", ".", rs)
            rs = re.sub(r"@\d+;", "?", rs)
            rs = re.sub(r"\[([^\]]+)\]", lambda x: x.group(1).split(":")[0], rs)
            rs = rs.replace("{", "").replace("}", "").replace("'", "")
            ws = [re.sub(r"[^a-zA-Z?]", "", w).lower() for w in re.split(r"[.,\s]+", rs)]
            ws = [w for w in ws if w and "?" not in w]
            if ws:
                segs.append(ws)
        if segs:
            flat_ws = [w for sg in segs for w in sg]
            rows.append({
                "folio": fol,
                "is_pstart": is_pstart,
                "is_pend": is_pend,
                "segments": segs,
                "words": flat_ws,
            })
    return rows, fmeta


def run_exp48():
    print("\n=== EXP 48: SHORT-LINE & CUTOUT (<->) COMPRESSION VS. TRUNCATION + ILLUSTRATION SLOT SEMANTICS ===")
    rows, fmeta = extract_segmented_prose_lines(ROOT / "data/ZL3b-n.txt")

    # Learn unsupervised 5 root classes from suffix distributions ONLY (zero positional leakage!)
    lns_with_fol = [(r["folio"], r["words"]) for r in rows if len(r["words"]) >= 2]
    word_to_rs, root_to_cls, _ = split_roots_and_cluster_paradigms(lns_with_fol, k_classes=5, seed=480)

    def w_cls(w: str) -> int:
        rt, _ = word_to_rs.get(w, (w, ""))
        return root_to_cls.get(rt, -1)

    # ---------- 48A: Canonical Full-Line Template (`8 <= L <= 11`, unsplit, non-final) vs Short Para-Final (`3 <= L <= 5`) ----------
    full_lines = [r for r in rows if len(r["segments"]) == 1 and not r["is_pend"] and 8 <= len(r["words"]) <= 11]
    short_end_lines = [r for r in rows if len(r["segments"]) == 1 and r["is_pend"] and not r["is_pstart"] and 3 <= len(r["words"]) <= 5]

    M_full = np.full((5, 5), 0.5, dtype=np.float64)
    full_slot_m = [[0, 0] for _ in range(5)]
    for r in full_lines:
        ws = r["words"]
        L = len(ws)
        for j, w in enumerate(ws):
            s = min(int(5 * j / L), 4)
            full_slot_m[s][1] += 1
            if w.endswith("m"):
                full_slot_m[s][0] += 1
            c = w_cls(w)
            if c >= 0:
                M_full[s, c] += 1.0
    LP_full = np.log2(M_full / M_full.sum(axis=1, keepdims=True))

    ll_comp_lines, ll_trunc_lines = [], []
    short_final_m = [0, 0]
    short_penult_m = [0, 0]
    for r in short_end_lines:
        ws = r["words"]
        L = len(ws)
        if ws[-1].endswith("m"):
            short_final_m[0] += 1
        short_final_m[1] += 1
        if ws[-2].endswith("m"):
            short_penult_m[0] += 1
        short_penult_m[1] += 1

        lc = lt = 0.0
        n_assigned = 0
        for j, w in enumerate(ws):
            c = w_cls(w)
            if c < 0:
                continue
            n_assigned += 1
            s_comp = min(int(5 * j / L), 4)
            s_trunc = min(int(5 * j / 9.5), 4)
            lc += float(LP_full[s_comp, c])
            lt += float(LP_full[s_trunc, c])
        if n_assigned >= 2:
            ll_comp_lines.append(lc / n_assigned)
            ll_trunc_lines.append(lt / n_assigned)

    diffs_short = np.array(ll_comp_lines) - np.array(ll_trunc_lines)
    _, p_short_wilc = wilcoxon(diffs_short)
    _, p_short_m = fisher_exact([
        [short_final_m[0], short_final_m[1] - short_final_m[0]],
        [short_penult_m[0], short_penult_m[1] - short_penult_m[0]],
    ])

    # ---------- 48B: Illustration-Split `<->` Lines (`2` segments, each `>= 3` words) ----------
    split_lines = [r for r in rows if len(r["segments"]) == 2 and len(r["segments"][0]) >= 3 and len(r["segments"][1]) >= 3]
    ll_span_list, ll_dual_list = [], []
    pre_gap_m = [0, 0]
    pre_gap_penult_m = [0, 0]

    for r in split_lines:
        seg_l, seg_r = r["segments"]
        ws_all = seg_l + seg_r
        L_all = len(ws_all)
        if seg_l[-1].endswith("m"):
            pre_gap_m[0] += 1
        pre_gap_m[1] += 1
        if seg_l[-2].endswith("m"):
            pre_gap_penult_m[0] += 1
        pre_gap_penult_m[1] += 1

        l_span = l_dual = 0.0
        n_as = 0
        for j, w in enumerate(ws_all):
            c = w_cls(w)
            if c < 0:
                continue
            n_as += 1
            s_span = min(int(5 * j / L_all), 4)
            if j < len(seg_l):
                s_dual = min(int(5 * j / len(seg_l)), 4)
            else:
                jr = j - len(seg_l)
                s_dual = min(int(5 * jr / len(seg_r)), 4)
            l_span += float(LP_full[s_span, c])
            l_dual += float(LP_full[s_dual, c])
        if n_as >= 3:
            ll_span_list.append(l_span / n_as)
            ll_dual_list.append(l_dual / n_as)

    diffs_dual_minus_span = np.array(ll_dual_list) - np.array(ll_span_list)
    _, p_cut_wilc = wilcoxon(diffs_dual_minus_span)
    _, p_pre_gap_m = fisher_exact([
        [pre_gap_m[0], pre_gap_m[1] - pre_gap_m[0]],
        [pre_gap_penult_m[0], pre_gap_penult_m[1] - pre_gap_penult_m[0]],
    ])

    # ---------- 48C: Illustration-Regime Slot Semantics (`5 Visual Sections x 5 Slots`) ----------
    sec_names = ["Herbal_A", "Pharma_A", "Herbal_B", "Balneo_B", "Recipes_B"]
    fol_to_sec = {}
    fol_slot_cls = defaultdict(lambda: np.zeros((5, 5), dtype=np.float64))

    for r in rows:
        ws = r["words"]
        if len(ws) < 5:
            continue
        fol = r["folio"]
        m = fmeta.get(fol, {})
        sec_i, lg = m.get("I", "?"), m.get("L", "?")
        sname = None
        if sec_i == "H" and lg == "A":
            sname = "Herbal_A"
        elif sec_i == "P" and lg == "A":
            sname = "Pharma_A"
        elif sec_i == "H" and lg == "B":
            sname = "Herbal_B"
        elif sec_i == "B" and lg == "B":
            sname = "Balneo_B"
        elif sec_i == "S" and lg == "B":
            sname = "Recipes_B"
        if sname is None:
            continue
        fol_to_sec[fol] = sname
        L = len(ws)
        for j, w in enumerate(ws):
            c = w_cls(w)
            if c >= 0:
                fol_slot_cls[fol][min(int(5 * j / L), 4), c] += 1.0

    def slot_cross_section_spread(f_sec_map: dict[str, str]) -> np.ndarray:
        mats = []
        for sn in sec_names:
            M = np.full((5, 5), 0.5, dtype=np.float64)
            for fl, s in f_sec_map.items():
                if s == sn:
                    M += fol_slot_cls[fl]
            P_cond = M / M.sum(axis=1, keepdims=True)
            mats.append(P_cond)
        arr = np.stack(mats, axis=0)  # (5_sections, 5_slots, 5_classes)
        # Total variance across the 5 illustration regimes for each slot s in 0..4
        return np.sum(np.var(arr, axis=0), axis=1)

    obs_slot_var = slot_cross_section_spread(fol_to_sec)
    obs_edge_vs_mid_ratio = float(np.mean([obs_slot_var[0], obs_slot_var[4]]) / max(float(np.mean(obs_slot_var[1:4])), 1e-12))

    # 1,000x folio-label permutation null for total cross-section slot specialization
    rng = np.random.default_rng(483)
    fl_keys = list(fol_to_sec.keys())
    fl_vals = [fol_to_sec[k] for k in fl_keys]
    null_tot_var = np.empty(1000, dtype=np.float64)
    for it in range(1000):
        perm_v = list(rng.permutation(fl_vals))
        null_tot_var[it] = float(np.sum(slot_cross_section_spread(dict(zip(fl_keys, perm_v)))))
    p_sec_slot = float((1 + int(np.sum(null_tot_var >= float(np.sum(obs_slot_var)) - 1e-12))) / 1001.0)

    short_winner = "Elastic_Compression" if float(np.mean(diffs_short)) > 0 else "Left_Stream_Truncation"
    cut_winner = "Dual_SubLine_Reset" if float(np.mean(diffs_dual_minus_span)) > 0 else "Continuous_1Line_Span"

    print(
        f"  [48A] Short Para-Final Lines (3..5w, n={len(short_end_lines)}): Winner = {short_winner} "
        f"(dLL Comp-Trunc = {float(np.mean(diffs_short)):+.5f} b/tok, Wilcoxon p={p_short_wilc:.4e}) | "
        f"Short Final -m = {100*short_final_m[0]/short_final_m[1]:.2f}% vs Penult {100*short_penult_m[0]/short_penult_m[1]:.2f}% (p={p_short_m:.4e})\n"
        f"  [48B] Illustration-Split <-> Lines (n={len(split_lines)}): Winner = {cut_winner} "
        f"(dLL Dual-Span = {float(np.mean(diffs_dual_minus_span)):+.5f} b/tok, Wilcoxon p={p_cut_wilc:.4e}) | "
        f"Pre-<-> -m = {100*pre_gap_m[0]/pre_gap_m[1]:.2f}% vs Penult {100*pre_gap_penult_m[0]/pre_gap_penult_m[1]:.2f}% (p={p_pre_gap_m:.4e})\n"
        f"  [48C] 5-Section Illustration Slot Variance S0..S4: {[round(float(x), 5) for x in obs_slot_var]} "
        f"(Edge/Mid Ratio = {obs_edge_vs_mid_ratio:.2f}x, Folio-Perm p={p_sec_slot:.4f})"
    )

    out = {
        "48A_short_para_final_lines_compression_vs_truncation": {
            "n_full_reference_lines_8_to_11w": len(full_lines),
            "n_short_para_final_lines_3_to_5w": len(short_end_lines),
            "n_scored_short_lines": len(ll_comp_lines),
            "mean_ll_elastic_compression_bits": round(float(np.mean(ll_comp_lines)), 5),
            "mean_ll_left_truncation_bits": round(float(np.mean(ll_trunc_lines)), 5),
            "delta_ll_compression_minus_truncation_bits": round(float(np.mean(diffs_short)), 5),
            "wilcoxon_p": float(p_short_wilc),
            "winning_model": short_winner,
            "short_line_final_m_pct": round(100.0 * short_final_m[0] / max(short_final_m[1], 1), 2),
            "short_line_penultimate_m_pct": round(100.0 * short_penult_m[0] / max(short_penult_m[1], 1), 2),
            "full_line_final_m_pct": round(100.0 * full_slot_m[4][0] / max(full_slot_m[4][1], 1), 2),
            "fisher_p_short_final_m_jump": float(p_short_m),
        },
        "48B_illustration_cutout_split_lines": {
            "n_two_segment_cutout_lines": len(split_lines),
            "n_scored_cutout_lines": len(ll_span_list),
            "mean_ll_continuous_span_bits": round(float(np.mean(ll_span_list)), 5),
            "mean_ll_dual_subline_reset_bits": round(float(np.mean(ll_dual_list)), 5),
            "delta_ll_dual_minus_span_bits": round(float(np.mean(diffs_dual_minus_span)), 5),
            "wilcoxon_p": float(p_cut_wilc),
            "winning_model": cut_winner,
            "pre_cutout_word_m_pct": round(100.0 * pre_gap_m[0] / max(pre_gap_m[1], 1), 2),
            "pre_cutout_penultimate_m_pct": round(100.0 * pre_gap_penult_m[0] / max(pre_gap_penult_m[1], 1), 2),
            "fisher_p_pre_cutout_m_jump": float(p_pre_gap_m),
        },
        "48C_illustration_regime_five_slot_variance": {
            "evaluated_sections": sec_names,
            "n_folios": len(fol_to_sec),
            "slot_variance_across_5_sections": {f"Slot_{i}": round(float(obs_slot_var[i]), 6) for i in range(5)},
            "boundary_slots_0_4_vs_interior_1_3_variance_ratio": round(obs_edge_vs_mid_ratio, 3),
            "folio_permutation_p_total_specialization": round(p_sec_slot, 5),
        },
    }
    (ROOT / "results/exp48_short_lines_cutouts_and_slots.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp48()
