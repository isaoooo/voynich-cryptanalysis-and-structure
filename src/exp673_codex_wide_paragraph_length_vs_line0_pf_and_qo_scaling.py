#!/usr/bin/env python3
"""
Exp673 (勝負手・W3/W4 — 210-Figure Milestone): Codex-Wide Paragraph-Length vs Line-0 `p/f` Header
& `W_0 P:qo` Scaling Across All Prose Paragraphs
==================================================================================================
Exp670 showed that Hand-2's starred folio `f86v6` sits on an exact Herbal-B (`H_B`) substrate yet
has unusually long paragraphs (11.25 lines/para, z=+2.13) AND elevated `Line-0 p/f` (66.7%, z=+2.59)
and `W_0 P:qo` (20.0%).

Is there a CODEX-WIDE structural law that longer paragraphs carry denser `Line-0 p/f` headers
and/or higher `W_0 P:qo` rates — or is `f86v6` an outlier even among length-matched long paragraphs?

Tests:
  1. Paragraph-Level Scaling Across ALL Prose Paragraphs (`n >= 2` lines) in MS 408:
     - Global & Section-by-Section (`H_A`, `P`, `H_B`, `B`, `S`) Spearman r between `n_lines`
       and: `Line-0 p/f%`, `Line-0 word count`, `body W_0 P:qo%`, `W_last -m%`.
     - Strict Within-Folio Demeaned Control (removes 100% of folio/section/scribe confounds!) +
       blind Odd vs Even folio replication!
  2. Exact Length-Matched Control for `f86v6` (`>= 9` lines/para):
     Compare `f86v6`'s long paragraphs strictly against other `>= 9`-line paragraphs in `H_B`, `B`, `S`!
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def run_exp673() -> dict:
    print("=" * 72)
    print("EXP 673 (210-FIG MILESTONE): CODEX-WIDE PARAGRAPH LENGTH VS LINE-0 p/f")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    prose_by_fol = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "P" and len(ln.tokens) >= 1:
            prose_by_fol[ln.folio].append(ln)

    paras = []
    for fol, flines in sorted(prose_by_fol.items()):
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "?")
        dial = fm.get("L", "?")
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        is_odd = (folio_num(fol) % 2 == 1)

        blocks = []
        cur = []
        for ln in flines:
            if ln.is_para_start_line and cur:
                blocks.append(cur)
                cur = []
            cur.append(ln)
        if cur:
            blocks.append(cur)

        for blk in blocks:
            n_l = len(blk)
            if n_l < 2:
                continue
            l0_ws = [t.word for t in blk[0].tokens]
            l0_pf = sum(1 for w in l0_ws if ("p" in w or "f" in w))
            l0_pf_pct = 100.0 * l0_pf / max(1, len(l0_ws))
            body_lns = blk[1:]
            w0_qo = sum(1 for ln in body_lns if ln.tokens[0].word.startswith("qo"))
            w0_qo_pct = 100.0 * w0_qo / max(1, len(body_lns))
            wl_m = sum(1 for ln in blk if ln.tokens[-1].word.endswith("m"))
            wl_m_pct = 100.0 * wl_m / n_l

            paras.append({
                "folio": fol, "sec": sec_key, "dial": dial, "is_odd": is_odd,
                "n_lines": n_l, "l0_len": len(l0_ws),
                "l0_pf_hits": l0_pf, "l0_tokens": len(l0_ws), "l0_pf_pct": l0_pf_pct,
                "w0_qo_pct": w0_qo_pct, "wl_m_pct": wl_m_pct,
            })

    def eval_group(sub: list[dict], demean_folio: bool = False) -> dict:
        if len(sub) < 10:
            return {"n_paras": len(sub)}
        if demean_folio:
            by_f = defaultdict(list)
            for p in sub:
                by_f[p["folio"]].append(p)
            xs, ys_pf, ys_qo, ys_m, ys_l0 = [], [], [], [], []
            for f, ps in by_f.items():
                if len(ps) < 2:
                    continue
                mx = np.mean([p["n_lines"] for p in ps])
                mpf = np.mean([p["l0_pf_pct"] for p in ps])
                mqo = np.mean([p["w0_qo_pct"] for p in ps])
                mm = np.mean([p["wl_m_pct"] for p in ps])
                ml0 = np.mean([p["l0_len"] for p in ps])
                for p in ps:
                    xs.append(p["n_lines"] - mx)
                    ys_pf.append(p["l0_pf_pct"] - mpf)
                    ys_qo.append(p["w0_qo_pct"] - mqo)
                    ys_m.append(p["wl_m_pct"] - mm)
                    ys_l0.append(p["l0_len"] - ml0)
        else:
            xs = [p["n_lines"] for p in sub]
            ys_pf = [p["l0_pf_pct"] for p in sub]
            ys_qo = [p["w0_qo_pct"] for p in sub]
            ys_m = [p["wl_m_pct"] for p in sub]
            ys_l0 = [p["l0_len"] for p in sub]

        r_pf, p_pf = spearmanr(xs, ys_pf)
        r_qo, p_qo = spearmanr(xs, ys_qo)
        r_m, p_m = spearmanr(xs, ys_m)
        r_l0, p_l0 = spearmanr(xs, ys_l0)
        return {
            "n_paras": len(xs),
            "l0_pf_r": round(float(r_pf), 4), "l0_pf_p": float(f"{p_pf:.4g}"),
            "w0_qo_r": round(float(r_qo), 4), "w0_qo_p": float(f"{p_qo:.4g}"),
            "wl_m_r": round(float(r_m), 4), "wl_m_p": float(f"{p_m:.4g}"),
            "l0_len_r": round(float(r_l0), 4), "l0_len_p": float(f"{p_l0:.4g}"),
        }

    groups = {
        "All_MS408_Raw": (paras, False),
        "All_MS408_FolioDemeaned": (paras, True),
        "Odd_FolioDemeaned": ([p for p in paras if p["is_odd"]], True),
        "Even_FolioDemeaned": ([p for p in paras if not p["is_odd"]], True),
        "H_A": ([p for p in paras if p["sec"] == "H_A"], False),
        "H_B": ([p for p in paras if p["sec"] == "H_B"], False),
        "B": ([p for p in paras if p["sec"] == "B"], False),
        "S": ([p for p in paras if p["sec"] == "S"], False),
    }

    res = {}
    print(f"  Total Prose Paragraphs (n_lines >= 2): N={len(paras)}")
    for nm, (sub, dm) in groups.items():
        d = eval_group(sub, demean_folio=dm)
        res[nm] = d
        print(
            f"  {nm:24s} (n={d['n_paras']:3d}): "
            f"L0_pf r={d['l0_pf_r']:+.3f} (p={d['l0_pf_p']:.2e}) | "
            f"W0_qo r={d['w0_qo_r']:+.3f} (p={d['w0_qo_p']:.2e}) | "
            f"Wlast_m r={d['wl_m_r']:+.3f} (p={d['wl_m_p']:.2e}) | "
            f"L0_len r={d['l0_len_r']:+.3f} (p={d['l0_len_p']:.2e})"
        )

    # Length-matched control for f86v6: compare f86v6 paras vs other long paras (>=9 lines) in H_B, B, S
    p86 = [p for p in paras if p["folio"] == "f86v6"]
    pf86_h = sum(p["l0_pf_hits"] for p in p86)
    pf86_t = sum(p["l0_tokens"] for p in p86)

    lm_ctrl = {}
    print(f"\n  Length-Matched Control for f86v6 (L0 p/f = {100*pf86_h/max(1,pf86_t):.1f}%, {pf86_h}/{pf86_t}):")
    for sec in ("H_B", "B", "S", "ALL_LONG"):
        if sec == "ALL_LONG":
            sub = [p for p in paras if p["folio"] != "f86v6" and p["n_lines"] >= 9]
        else:
            sub = [p for p in paras if p["folio"] != "f86v6" and p["sec"] == sec and p["n_lines"] >= 9]
        sh = sum(p["l0_pf_hits"] for p in sub)
        st = sum(p["l0_tokens"] for p in sub)
        or_l, p_l = fisher_exact([[pf86_h, pf86_t - pf86_h], [sh, st - sh]]) if st > 0 else (1.0, 1.0)
        lm_ctrl[sec] = {
            "n_long_paras": len(sub),
            "l0_pf_pct": round(100.0 * sh / max(1, st), 2),
            "f86v6_vs_ctrl_or": round(float(or_l), 3), "p": float(f"{p_l:.4g}"),
        }
        print(f"    Long (>={9}L) {sec:8s} (n={len(sub):3d} paras): L0 p/f={lm_ctrl[sec]['l0_pf_pct']:5.2f}% | f86v6 OR={or_l:.2f} (p={p_l:.3e})")

    out = {
        "experiment": "Exp673 (210-Fig Milestone): Codex-Wide Paragraph-Length vs Line-0 p/f & W_0 qo- Scaling",
        "n_total_paragraphs": len(paras),
        "scaling_by_group": res,
        "f86v6_length_matched_control": lm_ctrl,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp673_codex_wide_paragraph_length_vs_line0_pf_and_qo_scaling.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp673()
