#!/usr/bin/env python3
"""
Experiment 47: Cross-Transcriber Paleographic Verification of Narrow `,` Gaps (`ZL` vs.
`IT`, `FG`, `CD`) & Structural Survival under Word Re-Segmentation.

Directly answers Reviewer AI1's Priority #1 ("Verify whether `,` reflects real manuscript
spacing ambiguity rather than a single transcriber's notation") and Reviewer AI2's Idea #2
("Re-evaluate domino MI, line-wrap reset, root count, and `or.aiin` fixed collocations when
narrow `,` gaps are fused into single words"):

  47A. **Four-Transcriber Paleographic Space Concordance (`ZL`, `IT`, `FG`, `CD`)**:
       1. Exact EVA Locus Comparison (`ZL` Zandbergen vs. `IT` Takahashi 1999):
          On identical `<folio.line>` `@P` loci, when `ZL` records an uncertain narrow gap
          `u,v`, does Takahashi (`IT`, reading directly from manuscript facsimile images!)
          transcribe the unbroken single word **`uv`** at a massively higher rate than when
          `ZL` records a clear space `u.v`?
       2. Cross-Alphabet Line Word-Count Deficit (`ZL` vs. `IT`, `FG` Friedman/FSG, `CD` Currier):
          Across thousands of matched `<folio.line>` prose lines, does `N_words(ZL_split) -
          N_words(Transcriber)` rise monotonically with the number of narrow `,` gaps recorded
          by `ZL` on that line across ALL THREE independent paleographers (`IT`, `FG`, `CD`)?

  47B. **Structural Law & Idiom Re-Evaluation under `,`-Fusion Re-Segmentation**:
       Tests three segmentation regimes of `ZL3b-n.txt` `@P` prose:
         - `Regime_0_Standard_Split`: Both `.` and `,` split words (`exp1`–`exp45` baseline).
         - `Regime_1_Attested_Seam_Fusion`: Fuses `u,v -> uv` whenever `uv` is an independently
           attested `>= 2x` clear `.`-bounded word.
         - `Regime_2_Maximal_All_Comma_Fusion`: Fuses **100% of narrow `,` gaps** (`2,433`
           merges!) so ONLY unambiguous clear `.` spaces separate words.
       Re-evaluates Within-Line Domino MI, Mid-Paragraph Line-Wrap Reset, `exp32` Surviving
       Roots & Selectivity `U`, and `exp36` Supra-Domino Collocations (including `or.aiin`!).
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import mi_from_2d_counts
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp32_root_suffix_paradigm_and_productivity import unsupervised_root_suffix_audit
from exp36_supra_domino_collocations_and_idioms import audit_supra_domino_collocations
from ivtff_parser import parse_ivtff


def parse_loci_with_separators(path: Path) -> dict[tuple[str, str], dict]:
    """
    Returns `{(folio, line_id): {'is_pstart': bool, 'is_pend': bool, 'has_gap': bool,
    'toks': list[str], 'seps': list[str]}}` for clean `@P` prose lines.
    """
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    out = {}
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
        has_gap = ("<->" in body)
        s = re.sub(r"<!.*?>", "", body)
        s = re.sub(r"<[^>]*>", ".", s)
        s = re.sub(r"@\d+;", "?", s)
        s = re.sub(r"\[([^\]]+)\]", lambda x: x.group(1).split(":")[0], s)
        s = s.replace("{", "").replace("}", "").replace("'", "")
        s = re.sub(r"\s+", ".", s.strip(". ,"))

        parts = re.split(r"([.,]+)", s)
        toks, seps = [], []
        for idx in range(0, len(parts), 2):
            w = re.sub(r"[^a-zA-Z0-9?]", "", parts[idx]).lower()
            if not w:
                continue
            if idx > 0 and toks:
                delim = "," if ("," in parts[idx - 1] and "." not in parts[idx - 1]) else "."
                seps.append(delim)
            toks.append(w)
        if len(toks) >= 2 and len(seps) == len(toks) - 1:
            out[(fol, lid)] = {
                "folio": fol,
                "line_id": lid,
                "is_pstart": is_pstart,
                "is_pend": is_pend,
                "has_gap": has_gap,
                "toks": toks,
                "seps": seps,
            }
    return out


def evaluate_domino_and_wrap_reset(ordered_lines: list[dict], seed: int = 47) -> dict:
    """
    Computes within-line `Ending -> Onset` Excess MI vs. mid-paragraph line-wrap Excess MI
    against a `600x` within-folio word-order shuffle null (`exp13A` protocol).
    """
    rng = np.random.default_rng(seed)
    # Assign integer class IDs to `word_ending_class` and `word_onset_class`
    all_w = [w for d in ordered_lines for w in d["words"] if "?" not in w]
    e_set = sorted({word_ending_class(w) for w in all_w})
    o_set = sorted({word_onset_class(w) for w in all_w})
    e2i = {c: i for i, c in enumerate(e_set)}
    o2i = {c: i for i, c in enumerate(o_set)}
    Ke, Ko = len(e_set), len(o_set)

    clean_lns = []
    for d in ordered_lines:
        ws = [w for w in d["words"] if "?" not in w]
        if len(ws) >= 2:
            clean_lns.append({
                "folio": d["folio"],
                "is_pstart": d["is_pstart"],
                "is_pend": d["is_pend"],
                "e": [e2i[word_ending_class(w)] for w in ws],
                "o": [o2i[word_onset_class(w)] for w in ws],
            })

    in_e, in_o = [], []
    wr_e, wr_o = [], []
    for i, ln in enumerate(clean_lns):
        for j in range(len(ln["e"]) - 1):
            in_e.append(ln["e"][j])
            in_o.append(ln["o"][j + 1])
        if i + 1 < len(clean_lns):
            nx = clean_lns[i + 1]
            if nx["folio"] == ln["folio"] and not ln["is_pend"] and not nx["is_pstart"]:
                wr_e.append(ln["e"][-1])
                wr_o.append(nx["o"][0])

    in_e, in_o = np.array(in_e, dtype=np.int32), np.array(in_o, dtype=np.int32)
    wr_e, wr_o = np.array(wr_e, dtype=np.int32), np.array(wr_o, dtype=np.int32)

    obs_in = mi_from_2d_counts(np.bincount(in_e * Ko + in_o, minlength=Ke * Ko).reshape(Ke, Ko))
    obs_wr = mi_from_2d_counts(np.bincount(wr_e * Ko + wr_o, minlength=Ke * Ko).reshape(Ke, Ko))

    # 600x marginal shuffle null
    null_in = np.empty(600, dtype=np.float64)
    null_wr = np.empty(600, dtype=np.float64)
    io_p = in_o.copy()
    wo_p = wr_o.copy()
    for r in range(600):
        rng.shuffle(io_p)
        rng.shuffle(wo_p)
        null_in[r] = mi_from_2d_counts(np.bincount(in_e * Ko + io_p, minlength=Ke * Ko).reshape(Ke, Ko))
        null_wr[r] = mi_from_2d_counts(np.bincount(wr_e * Ko + wo_p, minlength=Ke * Ko).reshape(Ke, Ko))

    ex_in = obs_in - float(null_in.mean())
    ex_wr = obs_wr - float(null_wr.mean())
    p_wr = float((1 + int(np.sum(null_wr >= obs_wr - 1e-12))) / 601.0)
    return {
        "n_within_line_pairs": int(len(in_e)),
        "within_line_excess_mi_bits": round(ex_in, 5),
        "n_mid_para_wrap_pairs": int(len(wr_e)),
        "mid_para_wrap_excess_mi_bits": round(ex_wr, 5),
        "mid_para_wrap_perm_p": round(p_wr, 4),
    }


def run_exp47():
    print("\n=== EXP 47: 4-TRANSCRIBER NARROW-SPACE VERIFICATION & RE-SEGMENTATION SURVIVAL ===")
    zl_loci = parse_loci_with_separators(ROOT / "data/ZL3b-n.txt")
    it_loci = parse_loci_with_separators(ROOT / "data/transcriptions/IT2a-n.txt")
    fg_loci = parse_loci_with_separators(ROOT / "data/transcriptions/FG2a-n.txt")
    cd_loci = parse_loci_with_separators(ROOT / "data/transcriptions/CD2a-n.txt")

    # ---------- 47A.1: Direct EVA Substring Fusion Check (`ZL` vs. Takahashi `IT`) ----------
    zl_comma_fused_in_it = zl_comma_tot = 0
    zl_dot_fused_in_it = zl_dot_tot = 0

    for key, zd in zl_loci.items():
        if key not in it_loci:
            continue
        it_word_set = {w for w in it_loci[key]["toks"] if "?" not in w}
        zt, zs = zd["toks"], zd["seps"]
        for j, sep in enumerate(zs):
            u, v = zt[j], zt[j + 1]
            if "?" in u or "?" in v:
                continue
            fused_in_it = ((u + v) in it_word_set)
            if sep == ",":
                zl_comma_tot += 1
                if fused_in_it:
                    zl_comma_fused_in_it += 1
            else:
                zl_dot_tot += 1
                if fused_in_it:
                    zl_dot_fused_in_it += 1

    _, p_it_fuse = fisher_exact([
        [zl_comma_fused_in_it, zl_comma_tot - zl_comma_fused_in_it],
        [zl_dot_fused_in_it, zl_dot_tot - zl_dot_fused_in_it],
    ])

    # ---------- 47A.2: Cross-Transcriber Word-Count Deficit (`ZL` vs `IT`, `FG`, `CD`) ----------
    trans_deficits = {}
    for tname, tloci in [("IT_Takahashi_1999", it_loci), ("FG_Friedman_FSG", fg_loci), ("CD_Currier_1970s", cd_loci)]:
        n_commas_list = []
        deficit_list = []
        def_zero = []
        def_pos = []
        for key, zd in zl_loci.items():
            if key not in tloci:
                continue
            td = tloci[key]
            # Compare lines without '?' token-drop artifacts
            if any("?" in w for w in zd["toks"]) or any("?" in w for w in td["toks"]):
                continue
            nc = zd["seps"].count(",")
            # Word-count deficit: how many FEWER words did the independent transcriber record than ZL's maximal split?
            df = len(zd["toks"]) - len(td["toks"])
            n_commas_list.append(nc)
            deficit_list.append(df)
            if nc == 0:
                def_zero.append(df)
            else:
                def_pos.append(df)

        rho, p_rho = spearmanr(n_commas_list, deficit_list)
        _, p_mw = mannwhitneyu(def_pos, def_zero, alternative="greater")
        trans_deficits[tname] = {
            "n_matched_clean_lines": len(n_commas_list),
            "mean_word_deficit_when_zl_comma_eq_0": round(float(np.mean(def_zero)), 4),
            "mean_word_deficit_when_zl_comma_ge_1": round(float(np.mean(def_pos)), 4),
            "spearman_r_comma_count_vs_deficit": round(float(rho), 4),
            "spearman_p": float(p_rho),
            "mannwhitney_p_gt_zero_comma": float(p_mw),
        }

    print(
        f"  [47A] Cross-Transcriber Verification of ZL Narrow ',' Spaces:\n"
        f"        Takahashi (IT) reads 'u+v' as ONE UNBROKEN WORD: {100*zl_comma_fused_in_it/zl_comma_tot:.2f}% on ZL ',' (n={zl_comma_tot}) "
        f"vs {100*zl_dot_fused_in_it/zl_dot_tot:.2f}% on ZL '.' (n={zl_dot_tot}) [Fisher p={p_it_fuse:.4e}]\n"
        + "\n".join(
            f"        {tn:18s} (n={d['n_matched_clean_lines']:4d} lines): Word Deficit = {d['mean_word_deficit_when_zl_comma_ge_1']:+.3f} (','>=1) "
            f"vs {d['mean_word_deficit_when_zl_comma_eq_0']:+.3f} (','==0) | Spearman r=+{d['spearman_r_comma_count_vs_deficit']:.3f} (p={d['spearman_p']:.3e})"
            for tn, d in trans_deficits.items()
        )
    )

    # ---------- 47B: Structural Re-Evaluation under 3 Segmentation Regimes ----------
    # Build strictly clear-spaced vocabulary (`>= 2x`)
    clear_cnt = Counter()
    ordered_keys = list(zl_loci.keys())
    for k in ordered_keys:
        zt, zs = zl_loci[k]["toks"], zl_loci[k]["seps"]
        L = len(zt)
        for i, w in enumerate(zt):
            if "?" in w:
                continue
            if (i == 0 or zs[i - 1] == ".") and (i == L - 1 or zs[i] == "."):
                clear_cnt[w] += 1
    attested_ge2 = {w for w, c in clear_cnt.items() if c >= 2}

    def fuse_line(toks: list[str], seps: list[str], mode: str) -> list[str]:
        if mode == "standard":
            return list(toks)
        cur = toks[0]
        res = []
        for j, sep in enumerate(seps):
            nxt = toks[j + 1]
            do_merge = False
            if sep == "," and "?" not in cur and "?" not in nxt:
                if mode == "maximal":
                    do_merge = True
                elif mode == "attested" and (cur + nxt) in attested_ge2:
                    do_merge = True
            if do_merge:
                cur = cur + nxt
            else:
                res.append(cur)
                cur = nxt
        res.append(cur)
        return res

    regimes_out = {}
    for r_idx, (r_label, mode) in enumerate([
        ("Regime_0_Standard_Split", "standard"),
        ("Regime_1_Attested_Seam_Fusion", "attested"),
        ("Regime_2_Maximal_All_Comma_Fusion", "maximal"),
    ]):
        reg_lines = []
        peel_in = []
        lns_with_fol = []
        or_aiin_clear_cnt = 0
        oraiin_single_cnt = 0

        for k in ordered_keys:
            zd = zl_loci[k]
            ws_raw = fuse_line(zd["toks"], zd["seps"], mode)
            ws_clean = [w for w in ws_raw if "?" not in w]
            if len(ws_clean) < 2:
                continue
            reg_lines.append({
                "folio": zd["folio"],
                "is_pstart": zd["is_pstart"],
                "is_pend": zd["is_pend"],
                "words": ws_clean,
            })
            peel_in.append((zd["folio"], zd["is_pstart"], set(), ws_clean))
            lns_with_fol.append((zd["folio"], ws_clean))
            for w in ws_clean:
                if w == "oraiin":
                    oraiin_single_cnt += 1
            for j in range(len(ws_clean) - 1):
                if ws_clean[j] == "or" and ws_clean[j + 1] == "aiin":
                    or_aiin_clear_cnt += 1

        dom = evaluate_domino_and_wrap_reset(reg_lines, seed=470 + r_idx)
        _, peel_fn, _ = learn_unsupervised_commutation_peeler(peel_in)
        peeled_toks = [
            peel_fn(w, isp and idx == 0, idx == len(ws) - 1)
            for _, isp, _, ws in peel_in
            for idx, w in enumerate(ws)
        ]
        rs = unsupervised_root_suffix_audit(peeled_toks, r_label, seed=475 + r_idx)
        idiom = audit_supra_domino_collocations(lns_with_fol, r_label, n_perm=300, seed=480 + r_idx)

        regimes_out[r_label] = {
            "n_total_clean_tokens": len(peeled_toks),
            "n_surface_types": len(set(w for _, ws in lns_with_fol for w in ws)),
            "domino_and_wrap_reset": dom,
            "peeled_root_suffix_audit": {
                "n_peeled_stem_types": rs["n_input_stem_types"],
                "n_final_unique_roots": rs["n_final_unique_roots"],
                "normalized_paradigm_selectivity_U": rs["normalized_paradigm_selectivity_U"],
            },
            "supra_domino_collocations": {
                "n_recurring_ge4_types": idiom["obs_collocation_types_ge4"],
                "n_recurring_ge4_tokens": idiom["obs_collocation_tokens_ge4"],
                "z_score": idiom["z_score"],
                "perm_p": idiom["perm_p"],
                "or_dot_aiin_bigram_count": or_aiin_clear_cnt,
                "oraiin_fused_unigram_count": oraiin_single_cnt,
            },
        }
        print(
            f"  [47B] {r_label:34s} | Toks={len(peeled_toks):5d} | Domino={dom['within_line_excess_mi_bits']:.4f}b "
            f"(Wrap={dom['mid_para_wrap_excess_mi_bits']:+.4f}b, p={dom['mid_para_wrap_perm_p']:.3f}) | "
            f"Roots={rs['n_final_unique_roots']} (U={rs['normalized_paradigm_selectivity_U']:.3f}) | "
            f"Idiom z={idiom['z_score']:+.2f} ('or aiin'={or_aiin_clear_cnt}x, 'oraiin'={oraiin_single_cnt}x)"
        )

    out = {
        "47A_four_transcriber_narrow_space_verification": {
            "zl_vs_takahashi_it_exact_eva_fusion": {
                "n_zl_comma_pairs": zl_comma_tot,
                "n_zl_comma_fused_as_single_word_in_it": zl_comma_fused_in_it,
                "zl_comma_fused_in_it_pct": round(100.0 * zl_comma_fused_in_it / max(zl_comma_tot, 1), 2),
                "n_zl_dot_pairs": zl_dot_tot,
                "n_zl_dot_fused_as_single_word_in_it": zl_dot_fused_in_it,
                "zl_dot_fused_in_it_pct": round(100.0 * zl_dot_fused_in_it / max(zl_dot_tot, 1), 2),
                "enrichment_ratio": round((zl_comma_fused_in_it / max(zl_comma_tot, 1)) / max(zl_dot_fused_in_it / max(zl_dot_tot, 1), 1e-9), 2),
                "fisher_p": float(p_it_fuse),
            },
            "cross_alphabet_line_word_count_deficits": trans_deficits,
        },
        "47B_resegmentation_structural_survival": regimes_out,
    }
    (ROOT / "results/exp47_comma_resegmentation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp47()
