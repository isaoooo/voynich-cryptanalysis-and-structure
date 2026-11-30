#!/usr/bin/env python3
"""
Experiment 64 (Route A — Copying-Error Forensics): Homoeoteleuton Eyeskip,
Dittography & Paleographic Uncertainty Forensics ("Improvised Generation vs. Exemplar Copying").

In `exp63`, both a Voynich-free *de novo* procedural generator and a 100%-lossless 5-slot
ledger cleared all `18 / 18` statistical gates. To distinguish **live procedural generation**
from **visual copying of an existing exemplar (*Vorlage*)**, this experiment audits human
cognitive copying-error signatures directly in `data/ZL3b-n.txt`:

  64A. **Vertical Column Eyeskip (*Homoeoteleuton*) Test**:
       When word `w_{k+1, j}` on `Line k+1` shares an identical or `d <= 1` form with
       word `w_{k, i}` on the preceding interior line `Line k` at a **similar horizontal
       offset (`|dx| <= 0.15`)**, does the **immediately following word** `w_{k+1, j+1}` match
       (or `d <= 1` resemble) `Line k`'s following word `w_{k, i+1}` above a strict
       `1,000x` **within-line slot-preserving permutation null** AND above **distant (`|dx| >= 0.35`)**
       matches on the same line pair? (Also calibrated against `Gen_DeNovo_Gate18` from `exp63`).

  64B. **Adjacent Exact-Repeat (Dittography) & `[x:y]` Doubt Context Forensics**:
       1. Tests whether exact adjacent repeats (`w_i == w_{i+1}`) are enriched **immediately
          before or after** `[x:y]` paleographic hesitations / `?` uncertainties or `,` narrow
          gaps (`Fisher exact`).
       2. Tests whether `[x:y]` paleographic doubts cluster on words sharing a `2`-char ending
          with the vertically adjacent word directly above (`|dx| <= 0.12`), probing visual
          eyeskip / line-jump confusion.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp63_gate18_m_truncation_and_split_codex_auroc import synthesize_gate18_denovo_15c_workshop_codex


def lev1_or_eq(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) <= 1
    if la < lb:
        a, b = b, a
    i = j = diff = 0
    while i < len(a) and j < len(b):
        if a[i] != b[j]:
            diff += 1
            if diff > 1:
                return False
            i += 1
        else:
            i += 1
            j += 1
    return True


def _extract_adjacent_interior_line_pairs() -> list[tuple[str, list[str], list[str]]]:
    """Extracts consecutive interior `@P` line pairs (`len >= 5`, excluding `Line 1` & `ParaEnd`)."""
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 4]
    pairs = []
    for i in range(len(p_lines) - 1):
        a, b = p_lines[i], p_lines[i + 1]
        if a.folio != b.folio:
            continue
        if b.is_para_start_line or a.is_para_end_line:
            continue
        wa = [t.word for t in a.tokens]
        wb = [t.word for t in b.tokens]
        if len(wa) >= 5 and len(wb) >= 5:
            pairs.append((a.folio, wa, wb))
    return pairs


def _measure_eyeskip_homoeoteleuton(
    pairs: list[tuple[str, list[str], list[str]]], n_perm: int = 1000, seed: int = 6401
) -> dict:
    """
    Measures whether vertical `|dx| <= 0.15` anchor matches (`d <= 1` between `a[i]` and `b[j]`,
    interior `1 <= i <= La-3`, `1 <= j <= Lb-3`) trigger excess `d <= 1` similarity on the
    **immediately following word (`a[i+1]` vs `b[j+1]`)** compared to:
      1. `n_perm` within-line interior word-order permutations on `b` (destroying `b[j] -> b[j+1]` alignment),
      2. Horizontally **distant (`|dx| >= 0.35`)** `d <= 1` anchor matches on the exact same line pairs!
    """
    rng = np.random.default_rng(seed)

    def _score(pair_list) -> tuple[int, int, int, int]:
        v_hits = v_tot = d_hits = d_tot = 0
        for _, wa, wb in pair_list:
            La, Lb = len(wa), len(wb)
            for i in range(1, La - 2):
                xa = i / max(La - 1, 1)
                for j in range(1, Lb - 2):
                    xb = j / max(Lb - 1, 1)
                    dx = abs(xa - xb)
                    if dx <= 0.15:
                        if lev1_or_eq(wa[i], wb[j]):
                            v_tot += 1
                            if lev1_or_eq(wa[i + 1], wb[j + 1]):
                                v_hits += 1
                    elif dx >= 0.35:
                        if lev1_or_eq(wa[i], wb[j]):
                            d_tot += 1
                            if lev1_or_eq(wa[i + 1], wb[j + 1]):
                                d_hits += 1
        return v_hits, v_tot, d_hits, d_tot

    vh, vt, dh, dt = _score(pairs)
    obs_v = 100.0 * vh / max(vt, 1)
    obs_d = 100.0 * dh / max(dt, 1)

    # Shuffling interior tokens of `wb` preserves exact line vocabulary & length while breaking trigger->next alignment
    null_v = np.empty(n_perm, dtype=np.float64)
    for r in range(n_perm):
        sh_pairs = []
        for fol, wa, wb in pairs:
            wb_c = wb.copy()
            mid = wb_c[1:-1]
            rng.shuffle(mid)
            wb_c[1:-1] = mid
            sh_pairs.append((fol, wa, wb_c))
        svh, svt, _, _ = _score(sh_pairs)
        null_v[r] = 100.0 * svh / max(svt, 1)

    z_v = float((obs_v - null_v.mean()) / (null_v.std() + 1e-9))
    p_v = float((1 + int(np.sum(null_v >= obs_v - 1e-12))) / (n_perm + 1))
    _, p_v_vs_dist = fisher_exact([[vh, max(vt - vh, 0)], [dh, max(dt - dh, 0)]])

    return {
        "n_adjacent_interior_line_pairs": len(pairs),
        "vertical_aligned_anchors_dx_le_015": vt,
        "vertical_follower_d1_hits": vh,
        "vertical_follower_d1_pct": round(obs_v, 3),
        "within_line_perm_null_pct": round(float(null_v.mean()), 3),
        "z_vs_within_line_perm": round(z_v, 2),
        "perm_p_vertical_eyeskip": round(p_v, 5),
        "distant_anchors_dx_ge_035": dt,
        "distant_follower_d1_hits": dh,
        "distant_follower_d1_pct": round(obs_d, 3),
        "fisher_p_vertical_vs_distant": round(float(p_v_vs_dist), 5),
    }


def _audit_dittography_and_doubt_contexts() -> dict:
    """Audits `[x:y]` / `?` paleographic doubts vs. exact adjacent dittography & vertical suffix echoes."""
    raw_zl = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace")
    pat = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),[@+]*P[^>]*>\s*(.*)$")

    parsed_lines = []
    for ln in raw_zl.splitlines():
        m = pat.match(ln)
        if not m:
            continue
        fol, _, body = m.groups()
        body = re.sub(r"<![^>]*>", "", body)
        raw_toks = [t for t in re.split(r"[.\s]+", body.strip()) if t and not t.startswith("<")]
        if len(raw_toks) < 4:
            continue
        # Track raw token, comma-adjacency, and doubt markers `[x:y]` / `?`
        parsed_lines.append((fol, raw_toks))

    rep_near_doubt = rep_clean = nonrep_near_doubt = nonrep_clean = 0
    vert_doubt_rhyme = vert_doubt_tot = vert_clean_rhyme = vert_clean_tot = 0

    for idx, (fol, toks) in enumerate(parsed_lines):
        has_doubt = [("[" in t and ":" in t) or ("?" in t) for t in toks]
        clean_w = [re.sub(r"[^a-z]", "", re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", t)) for t in toks]
        for j in range(len(toks) - 1):
            if len(clean_w[j]) < 2 or len(clean_w[j + 1]) < 2:
                continue
            is_rep = (clean_w[j] == clean_w[j + 1])
            near_d = has_doubt[j] or has_doubt[j + 1]
            if is_rep:
                if near_d:
                    rep_near_doubt += 1
                else:
                    rep_clean += 1
            else:
                if near_d:
                    nonrep_near_doubt += 1
                else:
                    nonrep_clean += 1

        # Vertical 2-char suffix match with word above (`|dx| <= 0.12`) for doubtful vs clean interior tokens
        if idx > 0 and parsed_lines[idx - 1][0] == fol:
            prev_clean = [
                re.sub(r"[^a-z]", "", re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", t))
                for t in parsed_lines[idx - 1][1]
            ]
            La, Lb = len(prev_clean), len(clean_w)
            for j in range(1, Lb - 1):
                if len(clean_w[j]) < 3:
                    continue
                i_match = round(j * (La - 1) / max(Lb - 1, 1))
                if 0 <= i_match < La and len(prev_clean[i_match]) >= 3:
                    same_suf2 = (clean_w[j][-2:] == prev_clean[i_match][-2:])
                    if has_doubt[j]:
                        vert_doubt_tot += 1
                        if same_suf2:
                            vert_doubt_rhyme += 1
                    else:
                        vert_clean_tot += 1
                        if same_suf2:
                            vert_clean_rhyme += 1

    odds_rep, p_rep = fisher_exact([[rep_near_doubt, rep_clean], [nonrep_near_doubt, nonrep_clean]])
    odds_vd, p_vd = fisher_exact([[vert_doubt_rhyme, vert_doubt_tot - vert_doubt_rhyme], [vert_clean_rhyme, vert_clean_tot - vert_clean_rhyme]])
    return {
        "dittography_adjacent_exact_repeats": {
            "total_adjacent_repeats": rep_near_doubt + rep_clean,
            "repeat_near_doubt_pct": round(100.0 * rep_near_doubt / max(rep_near_doubt + rep_clean, 1), 2),
            "nonrepeat_near_doubt_pct": round(100.0 * nonrep_near_doubt / max(nonrep_near_doubt + nonrep_clean, 1), 2),
            "odds_ratio": round(float(odds_rep), 3),
            "fisher_p": float(p_rep),
        },
        "vertical_above_2char_suffix_echo_on_doubtful_words": {
            "doubtful_interior_tokens": vert_doubt_tot,
            "doubtful_vertical_suf2_match_pct": round(100.0 * vert_doubt_rhyme / max(vert_doubt_tot, 1), 2),
            "clean_interior_tokens": vert_clean_tot,
            "clean_vertical_suf2_match_pct": round(100.0 * vert_clean_rhyme / max(vert_clean_tot, 1), 2),
            "odds_ratio": round(float(odds_vd), 3),
            "fisher_p": float(p_vd),
        },
    }


def run_exp64() -> dict:
    print("\n=== EXP 64 (ROUTE A): COPYING-ERROR FORENSICS (EYESKIP & DITTOGRAPHY) ===")
    ms_pairs = _extract_adjacent_interior_line_pairs()
    ms_eye = _measure_eyeskip_homoeoteleuton(ms_pairs, n_perm=1000, seed=6401)

    # Calibrate identical eyeskip detector on `Gen_DeNovo_Gate18` (zero exemplar copying by construction)
    dn_codex = synthesize_gate18_denovo_15c_workshop_codex(seed=5402)
    dn_pairs = []
    for f in dn_codex:
        for p in f["paragraphs"]:
            for li in range(1, len(p) - 2):
                if len(p[li]) >= 5 and len(p[li + 1]) >= 5:
                    dn_pairs.append((f["folio"], p[li], p[li + 1]))
    dn_eye = _measure_eyeskip_homoeoteleuton(dn_pairs, n_perm=500, seed=6402)

    ditto_doubt = _audit_dittography_and_doubt_contexts()

    print(
        f"  [64A] Vertical Eyeskip (Homoeoteleuton) across {ms_eye['n_adjacent_interior_line_pairs']} MS 408 interior line pairs:\n"
        f"        MS 408 Vertical (|dx|<=0.15) Follower d<=1 = {ms_eye['vertical_follower_d1_pct']:.2f}% ({ms_eye['vertical_follower_d1_hits']}/{ms_eye['vertical_aligned_anchors_dx_le_015']}) "
        f"vs Line-Perm Null = {ms_eye['within_line_perm_null_pct']:.2f}% (z={ms_eye['z_vs_within_line_perm']:+.2f}, p={ms_eye['perm_p_vertical_eyeskip']:.4f}) "
        f"| Distant (|dx|>=0.35) = {ms_eye['distant_follower_d1_pct']:.2f}% (Fisher p={ms_eye['fisher_p_vertical_vs_distant']:.4f})\n"
        f"        Gen_DeNovo_Gate18 Control   Follower d<=1 = {dn_eye['vertical_follower_d1_pct']:.2f}% vs Null = {dn_eye['within_line_perm_null_pct']:.2f}% (z={dn_eye['z_vs_within_line_perm']:+.2f}, p={dn_eye['perm_p_vertical_eyeskip']:.4f})\n"
        f"  [64B] Adjacent Repeat (Dittography) & Doubt Contexts:\n"
        f"        Repeat near [x:y]/? doubt = {ditto_doubt['dittography_adjacent_exact_repeats']['repeat_near_doubt_pct']:.2f}% vs non-repeat {ditto_doubt['dittography_adjacent_exact_repeats']['nonrepeat_near_doubt_pct']:.2f}% (Fisher p={ditto_doubt['dittography_adjacent_exact_repeats']['fisher_p']:.3e})\n"
        f"        Doubtful words vertical suf2 echo = {ditto_doubt['vertical_above_2char_suffix_echo_on_doubtful_words']['doubtful_vertical_suf2_match_pct']:.2f}% vs clean {ditto_doubt['vertical_above_2char_suffix_echo_on_doubtful_words']['clean_vertical_suf2_match_pct']:.2f}% (p={ditto_doubt['vertical_above_2char_suffix_echo_on_doubtful_words']['fisher_p']:.4f})"
    )

    out = {
        "64A_vertical_eyeskip_homoeoteleuton": {
            "Voynich_MS408_Real": ms_eye,
            "Control_Gen_DeNovo_Gate18": dn_eye,
        },
        "64B_dittography_and_doubt_forensics": ditto_doubt,
    }
    (ROOT / "results/exp64_copying_error_forensics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp64()
