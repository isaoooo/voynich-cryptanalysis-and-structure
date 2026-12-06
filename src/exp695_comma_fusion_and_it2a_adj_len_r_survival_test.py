#!/usr/bin/env python3
"""
Exp695: Does Fusing All Narrow `,` Comma Gaps (and Independent IT2a-n / FG2a-n Transcriptions)
Erase MS 408's Positive Adjacent Word-Length Correlation (adj_len_r = +0.170) & Seam Coupling?
==============================================================================================
Exp693 discovered that 31.99% of BARE->BARE pairs (which drive 55.2% of adj_len_r covariance)
are separated by narrow/uncertain comma gaps (`,`) in ZL3b-n.txt vs only 1.63% of Aff->Aff
(OR = 28.35, p < 1e-300).

This experiment tests directly whether adj_len_r = +0.170 and Seam coupling (z = +27.6) are
artifacts of narrow `,` gaps splitting single words, or whether a real signal survives across:
  1. ZL3b_Raw_CommaAsSpace (baseline: `.` and `,` both treated as word breaks)
  2. ZL3b_CommaFused_All   (ALL `,` fused into single words; only `.` as word breaks)
  3. ZL3b_ClearDot_Only    (keep `,` as space, evaluate adj_len_r ONLY on clear `.` pairs)
  4. IT2a_Takahashi_EVA    (independent Takahashi transcription, which fuses many `,` gaps)
  5. FG2a_Friedman_FSG     (independent Friedman Study Group transcription in FSG alphabet)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph


def parse_zl_with_seps(path: Path):
    """Return list of (folio, tokens, seps_between_tokens) for clean @P prose lines."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    out = []
    for ln in raw.splitlines():
        if not ln.startswith("<f"):
            continue
        m = re.match(r"^<([^>]+)>\s+(.*)$", ln)
        if not m:
            continue
        loc_id, body = m.groups()
        if not re.search(r"\.[0-9]+,[=@+*]?P", loc_id):
            continue
        folio = loc_id.split(".")[0]
        body = re.sub(r"<[^>]*>", "", body)
        body = re.sub(r"\{[^}]*\}", "", body)
        body = re.sub(r"[!%\[\]\-\s]+", "", body)
        parts = re.split(r"([.,])", body)
        toks, seps = [], []
        # Build clean alternating token / sep list
        cur_tok = None
        for i in range(0, len(parts), 2):
            w = parts[i]
            sep_after = parts[i + 1] if (i + 1 < len(parts)) else None
            if w and w.isalpha() and "?" not in w:
                toks.append(w)
                if sep_after is not None:
                    seps.append(sep_after)
            else:
                # Break chain cleanly
                if toks and len(seps) == len(toks):
                    seps.pop()
        if len(seps) >= len(toks):
            seps = seps[:max(0, len(toks) - 1)]
        if len(toks) >= 3 and len(seps) == len(toks) - 1:
            out.append((folio, toks, seps))
    return out


def eval_lines_stream(name: str, lines_ws: list[list[str]], eval_seam: bool = True, n_shuf: int = 100, seed: int = 695) -> dict:
    mlines = []
    for ws in lines_ws:
        if len(ws) >= 3:
            if eval_seam:
                ml = [(len(w), len(split_morph(w)[0]), len(split_morph(w)[2])) for w in ws]
            else:
                ml = [(len(w), 0, 0) for w in ws]
            mlines.append(ml)

    def get_stats(lns):
        l1a, l1b, l2a, l2b, sa, sb = [], [], [], [], [], []
        for ln in lns:
            for j in range(len(ln) - 1):
                l1a.append(ln[j][0]); l1b.append(ln[j + 1][0])
                if eval_seam:
                    sa.append(ln[j][2]); sb.append(ln[j + 1][1])
            for j in range(len(ln) - 2):
                l2a.append(ln[j][0]); l2b.append(ln[j + 2][0])
        r1, p1 = spearmanr(l1a, l1b)
        r2, _ = spearmanr(l2a, l2b)
        rs, ps = spearmanr(sa, sb) if eval_seam else (0.0, 1.0)
        return float(r1), float(p1), float(r2), float(rs), float(ps), len(l1a)

    r1_o, p1_o, r2_o, rs_o, ps_o, n_pairs = get_stats(mlines)

    # Across line-wrap
    wa, wb = [], []
    for i in range(len(mlines) - 1):
        wa.append(mlines[i][-1][0]); wb.append(mlines[i + 1][0][0])
    rw, pw = spearmanr(wa, wb) if len(wa) >= 20 else (0.0, 1.0)

    rng = np.random.default_rng(seed)
    sh1, sh2, shs = [], [], []
    for _ in range(n_shuf):
        sl = []
        for ln in mlines:
            p = ln.copy(); rng.shuffle(p); sl.append(p)
        a, _, b, c, _, _ = get_stats(sl)
        sh1.append(a); sh2.append(b); shs.append(c)

    def zsc(obs, arr):
        mu, sd = float(np.mean(arr)), float(np.std(arr))
        return round(obs - mu, 4), round((obs - mu) / sd if sd > 1e-9 else 0.0, 2)

    l1_exc, l1_z = zsc(r1_o, sh1)
    l2_exc, l2_z = zsc(r2_o, sh2)
    sm_exc, sm_z = zsc(rs_o, shs) if eval_seam else (0.0, 0.0)
    m_len = float(np.mean([x[0] for ln in mlines for x in ln]))

    return {
        "stream": name,
        "n_lines": len(mlines),
        "n_pairs": n_pairs,
        "mean_len": round(m_len, 2),
        "lag1_obs_r": round(r1_o, 4),
        "lag1_obs_p": float(f"{p1_o:.3e}"),
        "lag1_excess_r": l1_exc,
        "lag1_perm_z": l1_z,
        "seam_obs_r": round(rs_o, 4) if eval_seam else None,
        "seam_excess_r": sm_exc if eval_seam else None,
        "seam_perm_z": sm_z if eval_seam else None,
        "lag2_excess_r": l2_exc,
        "wrap_obs_r": round(float(rw), 4),
        "wrap_obs_p": float(f"{pw:.3e}"),
    }


def run_exp695() -> dict:
    zl_parsed = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    _, _, folio_meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Raw ZL3b (both . and , as space)
    raw_lines = [toks for _, toks, _ in zl_parsed]

    # 2. Comma-Fused ZL3b (ALL `,` fused into 1 word!)
    fused_lines = []
    fused_curA, fused_curB = [], []
    n_commas_fused = 0
    for fol, toks, seps in zl_parsed:
        fl = [toks[0]]
        for j, sep in enumerate(seps):
            if sep == ",":
                fl[-1] = fl[-1] + toks[j + 1]
                n_commas_fused += 1
            else:
                fl.append(toks[j + 1])
        if len(fl) >= 3:
            fused_lines.append(fl)
            dial = folio_meta.get(fol, {}).get("L", "?")
            if dial == "A":
                fused_curA.append(fl)
            elif dial == "B":
                fused_curB.append(fl)

    # 3. Clear-Dot-Only pairs (directly on non-comma adjacent pairs inside raw lines)
    dot_a, dot_b = [], []
    for _, toks, seps in zl_parsed:
        for j, sep in enumerate(seps):
            if sep == ".":
                dot_a.append(len(toks[j])); dot_b.append(len(toks[j + 1]))
    r_dot, p_dot = spearmanr(dot_a, dot_b)

    # 4-5. Independent transcriptions: IT2a-n (Takahashi EVA) & FG2a-n (Friedman FSG)
    it_lines_obj, _, _ = parse_ivtff(str(ROOT / "data/transcriptions/IT2a-n.txt"), exclude_uncertain=True)
    it_lines = [[t.word for t in ln.tokens] for ln in it_lines_obj if ln.locus_class == "P" and len(ln.tokens) >= 3]

    fg_lines_obj, _, _ = parse_ivtff(str(ROOT / "data/transcriptions/FG2a-n.txt"), exclude_uncertain=True)
    fg_lines = [[t.word for t in ln.tokens] for ln in fg_lines_obj if ln.locus_class == "P" and len(ln.tokens) >= 3]

    res_raw = eval_lines_stream("ZL3b_Raw_CommaAsSpace", raw_lines, eval_seam=True, n_shuf=100, seed=6951)
    res_fused = eval_lines_stream("ZL3b_CommaFused_All", fused_lines, eval_seam=True, n_shuf=100, seed=6952)
    res_fused_A = eval_lines_stream("ZL3b_CommaFused_CurrierA", fused_curA, eval_seam=True, n_shuf=100, seed=6953)
    res_fused_B = eval_lines_stream("ZL3b_CommaFused_CurrierB", fused_curB, eval_seam=True, n_shuf=100, seed=6954)
    res_it = eval_lines_stream("IT2a_Takahashi_EVA", it_lines, eval_seam=True, n_shuf=100, seed=6955)
    res_fg = eval_lines_stream("FG2a_Friedman_FSG", fg_lines, eval_seam=False, n_shuf=100, seed=6956)

    retention_obs_pct = round(100.0 * res_fused["lag1_obs_r"] / res_raw["lag1_obs_r"], 1) if res_raw["lag1_obs_r"] > 0 else 0.0
    retention_exc_pct = round(100.0 * res_fused["lag1_excess_r"] / res_raw["lag1_excess_r"], 1) if res_raw["lag1_excess_r"] > 0 else 0.0
    retention_seam_pct = round(100.0 * res_fused["seam_excess_r"] / res_raw["seam_excess_r"], 1) if res_raw["seam_excess_r"] > 0 else 0.0

    out = {
        "experiment": "Exp695: Comma-Fusion (100% `,` Fused) & Independent Transcription (IT2a-n / FG2a-n) Audit of adj_len_r & Seam Coupling",
        "n_commas_fused_in_zl3b": n_commas_fused,
        "streams": [res_raw, res_fused, res_fused_A, res_fused_B, res_it, res_fg],
        "clear_dot_only_pairs": {"n_pairs": len(dot_a), "spearman_r": round(float(r_dot), 4), "p": float(f"{p_dot:.3e}")},
        "summary": {
            "raw_lag1_obs_r": res_raw["lag1_obs_r"],
            "raw_lag1_excess_r": res_raw["lag1_excess_r"],
            "raw_lag1_z": res_raw["lag1_perm_z"],
            "fused_lag1_obs_r": res_fused["lag1_obs_r"],
            "fused_lag1_excess_r": res_fused["lag1_excess_r"],
            "fused_lag1_z": res_fused["lag1_perm_z"],
            "fused_seam_excess_r": res_fused["seam_excess_r"],
            "fused_seam_z": res_fused["seam_perm_z"],
            "it2a_lag1_obs_r": res_it["lag1_obs_r"],
            "it2a_lag1_excess_r": res_it["lag1_excess_r"],
            "it2a_lag1_z": res_it["lag1_perm_z"],
            "fg2a_lag1_obs_r": res_fg["lag1_obs_r"],
            "fg2a_lag1_excess_r": res_fg["lag1_excess_r"],
            "fg2a_lag1_z": res_fg["lag1_perm_z"],
            "retention_obs_after_comma_fusion_pct": retention_obs_pct,
            "retention_excess_after_comma_fusion_pct": retention_exc_pct,
            "retention_seam_after_comma_fusion_pct": retention_seam_pct,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp695_comma_fusion_and_it2a_adj_len_r_survival_test.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 104)
    print(f"EXP695 — COMMA-FUSION ({n_commas_fused} `,` FUSED) & INDEPENDENT TRANSCRIPTIONS (IT2a / FG2a)")
    print("=" * 104)
    print(f"{'Stream':26s} | {'Len':>4s} | {'L1_obs':>7s} | {'L1_exc':>7s} | {'L1_z':>6s} | {'Sm_exc':>7s} | {'Sm_z':>6s} | {'L2_ex':>6s}")
    print("-" * 104)
    for r in out["streams"]:
        sm_e = f"{r['seam_excess_r']:+7.4f}" if r["seam_excess_r"] is not None else "    N/A"
        sm_z = f"{r['seam_perm_z']:+6.2f}" if r["seam_perm_z"] is not None else "   N/A"
        print(f"{r['stream']:26s} | {r['mean_len']:4.2f} | {r['lag1_obs_r']:+7.4f} | {r['lag1_excess_r']:+7.4f} | {r['lag1_perm_z']:+6.2f} | {sm_e} | {sm_z} | {r['lag2_excess_r']:+6.3f}")
    print(f"\nClear-Dot-Only pairs (n={len(dot_a)}): r={r_dot:+.4f} (p={p_dot:.2e})")
    print(f"Retention after 100% comma fusion: obs={retention_obs_pct}%, excess={retention_exc_pct}%, seam={retention_seam_pct}%")
    return out


if __name__ == "__main__":
    run_exp695()
