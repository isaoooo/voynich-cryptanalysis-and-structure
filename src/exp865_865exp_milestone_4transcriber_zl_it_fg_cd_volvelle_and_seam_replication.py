#!/usr/bin/env python3
"""
Exp865 (Core Bet — 865-Experiment Milestone, Track B):
4-Transcriber, 3-Alphabet Independent Replication of the K*=108 Concentric
Volvelle & R3(t)->R1(t+1) Seam Domino Mechanism (ZL, IT, FG-FSG, CD-Currier)
=============================================================================
Could the K*=108 (18x72x18) volvelle compression, concentric outer-ring
independence I(R1;R3) << I(R1;R2), I(R2;R3), or R3(t)->R1(t+1) seam domino
be artifacts of the EVA transcription alphabet?

Here we run the EXACT SAME unsupervised pipeline independently on ALL 4
historical transliterations spanning 3 completely distinct alphabets:
  1. ZL3b-n  (Zandbergen-Landini EVA)
  2. IT2a-n  (Takeshi Takahashi EVA)
  3. FG2a-n  (Friedman Study Group FSG — 1940s-60s alphabet!)
  4. CD2a-n  (Prescott Currier — 1970s alphabet!)
evaluating:
  - Blind Odd->Even K*=108 <=Lev1 coverage (%)
  - Ring-2 Top-72 mass (%) & H(R2) (vs Celsus Latin 48.4% / 9.40b)
  - Concentric outer-to-hub MI ratio I(R1;R3) / mean(I(R1;R2), I(R2;R3))
  - Within-line R3(t)->R1(t+1) excess MI, z-score, and Line-Wrap Retention (%)
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    mutual_info,
    shannon_entropy,
    strip_with_rings,
)
from exp854_adjacent_word_3ring_transition_domino_mapping import excess_mi_perm


def load_trans_lines(path: Path) -> list[tuple[str, bool, list[str]]]:
    """Generic IVTFF line loader supporting EVA, FSG (digits+uppercase), and Currier alphabets."""
    out = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith("<f"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if ",P" not in loc and "@P" not in loc and "+P" not in loc:
            continue
        is_cont = "+P" in loc or ("," in loc and not loc.startswith("1,"))
        txt = re.sub(r"<[^>]*>", "", body)
        txt = re.sub(r"\{[^}]*\}", "", txt)
        txt = re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", txt)
        ws = []
        for tok in re.split(r"[.,=\s]+", txt):
            tok = re.sub(r"[!?*%$-]", "", tok).strip()
            if len(tok) >= 1:
                ws.append(tok)
        if ws:
            out.append((fol, is_cont, ws))
    return out


def run_exp865() -> dict:
    print("=== Exp865 (Core Bet — 865-Exp Milestone, Track B): 4-Transcriber 3-Alphabet Volvelle & Seam Replication ===")
    sources = [
        ("ZL3b_EVA", ROOT / "data/ZL3b-n.txt"),
        ("IT2a_EVA", ROOT / "data/transcriptions/IT2a-n.txt"),
        ("FG2a_FSG", ROOT / "data/transcriptions/FG2a-n.txt"),
        ("CD2a_Currier", ROOT / "data/transcriptions/CD2a-n.txt"),
    ]

    rng = np.random.default_rng(865)
    reports = {}
    n_pass_all = 0

    for name, path in sources:
        lines = load_trans_lines(path)
        all_ws = [w for _, _, ws in lines for w in ws]
        # Deterministic folio-index Odd/Even split across all 4 transliterations
        fol_order = []
        seen = set()
        for f, _, _ in lines:
            if f not in seen:
                seen.add(f)
                fol_order.append(f)
        fol_idx = {f: i for i, f in enumerate(fol_order)}
        odd_ws = [w for f, _, ws in lines if fol_idx[f] % 2 == 0 for w in ws]
        evn_ws = [w for f, _, ws in lines if fol_idx[f] % 2 == 1 for w in ws]

        # 1. Blind Odd->Even K*=108 <=Lev1 coverage
        r1_o, r2_o, r3_o, gv_o = extract_volvelle_108(odd_ws, 18, 72, 18)
        alpha = "".join(sorted({c for w in all_ws for c in w}))
        ex_n = sum(1 for w in evn_ws if w in gv_o)
        out_t = {w for w in evn_ws if w not in gv_o}
        l1_map = {w: has_lev1_in_set(w, gv_o, alpha) for w in out_t}
        l1_n = sum(1 for w in evn_ws if w not in gv_o and l1_map[w])
        lev1_pct = round(100.0 * (ex_n + l1_n) / max(len(evn_ws), 1), 2)

        # 2. Full-corpus 3-ring entropy & concentric MI ratio
        r1_a, r2_a, r3_a, _ = extract_volvelle_108(all_ws, 18, 72, 18)
        r1_s = sorted([p for p in r1_a if p], key=len, reverse=True)
        r3_s = sorted([s for s in r3_a if s], key=len, reverse=True)
        triples_lines = [(f, ic, [strip_with_rings(w, r1_s, r3_s) for w in ws]) for f, ic, ws in lines]
        flat = [t for _, _, ts in triples_lines for t in ts]

        c2 = Counter(st for _, st, _ in flat)
        h2 = round(shannon_entropy(c2), 3)
        top72_pct = round(100.0 * sum(c for _, c in c2.most_common(72)) / max(len(flat), 1), 2)
        mi12 = mutual_info([(p, st) for p, st, _ in flat])
        mi23 = mutual_info([(st, s) for _, st, s in flat])
        mi13 = mutual_info([(p, s) for p, _, s in flat])
        outer_ratio = round(mi13 / max(0.5 * (mi12 + mi23), 1e-6), 3)

        # 3. Within-line R3->R1 seam domino & line-wrap reset
        inl_p, wrp_p = [], []
        prev_f, prev_last = None, None
        for f, ic, ts in triples_lines:
            for j in range(len(ts) - 1):
                inl_p.append((ts[j][2], ts[j + 1][0]))
            if ic and f == prev_f and prev_last is not None:
                wrp_p.append((prev_last[2], ts[0][0]))
            prev_f, prev_last = f, ts[-1]

        inl = excess_mi_perm(inl_p, rng, n_perm=60)
        wrp = excess_mi_perm(wrp_p, rng, n_perm=60)
        ret = round(100.0 * wrp["excess_mi"] / max(inl["excess_mi"], 1e-6), 1) if inl["excess_mi"] > 0.005 else 0.0

        passed = (lev1_pct >= 88.0) and (top72_pct >= 70.0) and (outer_ratio <= 0.35) and (inl["z"] >= 20.0) and (ret <= 20.0)
        if passed:
            n_pass_all += 1

        reports[name] = {
            "n_tokens": len(all_ws),
            "n_folios": len(fol_order),
            "blind_even_lev1_pct": lev1_pct,
            "H_R2_bits": h2,
            "top72_R2_pct": top72_pct,
            "MI_R1_R2": round(mi12, 3),
            "MI_R2_R3": round(mi23, 3),
            "MI_R1_R3": round(mi13, 3),
            "outer_to_hub_ratio": outer_ratio,
            "seam_inline_excess": inl["excess_mi"],
            "seam_inline_z": inl["z"],
            "seam_inline_p": inl["p"],
            "seam_wrap_excess": wrp["excess_mi"],
            "seam_wrap_ret_pct": ret,
            "all_5_signatures_pass": passed,
        }
        print(
            f"  [{name:12s}] N={len(all_ws):5d} | <=L1={lev1_pct:5.2f}% | H2={h2:.2f}b top72={top72_pct:5.1f}% | "
            f"MI_ratio={outer_ratio:.2f} | Seam InLine={inl['excess_mi']:+.4f}b (z={inl['z']:+6.1f}) WrapRet={ret:4.1f}% | PASS={passed}"
        )

    print(f"  4-Transcriber / 3-Alphabet Replication Summary: {n_pass_all}/4 PASS ALL 5 Volvelle + Seam Signatures!")

    res = {
        "experiment": "Exp865_865Exp_Milestone_4Transcriber_ZL_IT_FG_CD_Volvelle_and_Seam_Replication",
        "transcribers": reports,
        "n_pass_all_5_of_4": n_pass_all,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp865_865exp_milestone_4transcriber_zl_it_fg_cd_volvelle_and_seam_replication.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp865()
