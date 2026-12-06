#!/usr/bin/env python3
"""
Exp667 (勝負手・W3): Multi-Layer Independent Verification of Quire-14's Internal Genre Split
(Hand-2 Unstarred `f85r1/f86v3/f86v5/<fRos>` = `H_B` vs Hand-2 Starred `f86v6` = `S`)
===========================================================================================
Exp664 discovered a striking zero-shot split INSIDE single-scribe Hand-2's Quire 14 foldout:
  - Unstarred panels (`f85r1`, `f86v3`, `f86v5`) & `<fRos>` projected cleanly to `H_B` (Herbal-B).
  - Starred-paragraph panel `f86v6` (physically decorated with Quire-20-style marginal stars!)
    projected zero-shot to `S` (Stars/Recipes, cos=+0.612, OE=OK), even though Hand-2 never wrote Q20!

Here we independently cross-check this exact Quire-14 split using 4 orthogonal layers NOT used in
Exp664's 12D classifier:
  1. Layer 1 — Whole-Word Content Vocabulary Cosine Similarity (`len >= 4`, excluding top-20 global
     function words): Compare `f86v6` vs `Q14_HB (f85r1+f86v3+f86v5)` vs `<fRos>` against reference
     `H_B`, `B`, `S`, `H_A` (with blind Odd/Even reference split stability)!
  2. Layer 2 — `aiin / (aiin + ain)` Domain Ratio (`Exp659/663`): `H_B = 80.8%` vs `S = 64.0%` vs `B = 46.4%`!
  3. Layer 3 — Paragraph-Opening `Line-0` `p/f` Gallows Rate & Paragraph-Count Density (`Exp540/552`):
     Does `f86v6` adopt Q20's short starred-recipe paragraph cadence and `p/f` header rate?
  4. Layer 4 — 4-Liquid Nominal Balance (`-l%` & `V:a%`, `Exp648/651`) & Line-Final `-m` Rate:
     Does `f86v6` shift from `H_B` toward `S` on liquid suffixes and `-m` line-closers?
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def cos_counter(a: Counter, b: Counter) -> float:
    keys = set(a) & set(b)
    if not keys:
        return 0.0
    num = sum(a[k] * b[k] for k in keys)
    da = np.sqrt(sum(v * v for v in a.values()))
    db = np.sqrt(sum(v * v for v in b.values()))
    return float(num / (da * db)) if (da > 0 and db > 0) else 0.0


def run_exp667() -> dict:
    print("=" * 72)
    print("EXP 667 (勝負手): 4-LAYER INDEPENDENT AUDIT OF QUIRE-14 SPLIT (H_B VS f86v6=S)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Extract <fRos> tokens too
    ros_ws = []
    for raw in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        if raw.startswith("<fRos."):
            m = re.match(r"^<fRos\.[^>]+>\s+(.+)$", raw)
            if not m:
                continue
            txt = re.sub(r"<[^>]+>", "", m.group(1))
            txt = re.sub(r"\{[^}]+\}", "", txt)
            for tok in re.split(r"[.,=\s]+", txt):
                tok = re.sub(r"[^a-z]", "", tok.lower())
                if tok and "?" not in tok and "*" not in tok:
                    ros_ws.append(tok)

    # Build global word counts to exclude top-20 function words in Layer 1
    global_wc = Counter(t.word for ln in lines for t in ln.tokens)
    stop20 = {w for w, _ in global_wc.most_common(20)}

    # Collect per-group tokens & prose lines
    q14_hb_fols = {"f85r1", "f86v3", "f86v5"}
    q14_star_fols = {"f86v6"}
    q14_mid_fols = {"f85r2", "f86v4"}

    grp_ws = defaultdict(list)
    grp_lines = defaultdict(list)
    ref_odd = defaultdict(Counter)
    ref_ev = defaultdict(Counter)

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        is_odd = (folio_num(fol) % 2 == 1)
        ws = [t.word for t in ln.tokens]

        if fol in q14_hb_fols:
            grp_ws["Q14_HB"].extend(ws)
            grp_lines["Q14_HB"].append(ln)
        elif fol in q14_star_fols:
            grp_ws["f86v6"].extend(ws)
            grp_lines["f86v6"].append(ln)
        elif fol in q14_mid_fols:
            grp_ws["Q14_MID"].extend(ws)
            grp_lines["Q14_MID"].append(ln)
        elif sec_key in ("H_A", "H_B", "B", "S"):
            grp_ws[sec_key].extend(ws)
            grp_lines[sec_key].append(ln)
            for w in ws:
                if len(w) >= 4 and w not in stop20:
                    (ref_odd if is_odd else ref_ev)[sec_key][w] += 1

    grp_ws["fRos"] = ros_ws

    # Layer 1: Content Vocabulary Cosine Similarity (len>=4, stop20 excluded)
    def content_c(ws):
        return Counter(w for w in ws if len(w) >= 4 and w not in stop20)

    refs = ["H_B", "S", "B", "H_A"]
    ref_cs = {r: content_c(grp_ws[r]) for r in refs}
    layer1 = {}
    print("\n  [Layer 1] Content Vocabulary Cosine (len>=4, stop-20 excluded):")
    for tgt in ["Q14_HB", "f86v6", "Q14_MID", "fRos"]:
        tc = content_c(grp_ws[tgt])
        sims = {r: round(cos_counter(tc, ref_cs[r]), 4) for r in refs}
        sims_o = {r: round(cos_counter(tc, ref_odd[r]), 4) for r in refs}
        sims_e = {r: round(cos_counter(tc, ref_ev[r]), 4) for r in refs}
        best = max(refs, key=lambda r: sims[r])
        best_o = max(refs, key=lambda r: sims_o[r])
        best_e = max(refs, key=lambda r: sims_e[r])
        # Direct S-vs-H_B differential
        diff_s_hb = round(sims["S"] - sims["H_B"], 4)
        layer1[tgt] = {
            "n_tokens": len(grp_ws[tgt]),
            "sims": sims, "best": best,
            "best_odd": best_o, "best_even": best_e,
            "S_minus_HB": diff_s_hb,
        }
        print(f"    {tgt:8s} (n={len(grp_ws[tgt]):4d}): H_B={sims['H_B']:.4f} | S={sims['S']:.4f} | B={sims['B']:.4f} | H_A={sims['H_A']:.4f} -> BEST={best} (O/E={best_o}/{best_e}, S-H_B={diff_s_hb:+.4f})")

    # Layer 2: aiin / (aiin + ain) ratio
    def aiin_stats(ws):
        a = sum(1 for w in ws if w.endswith("aiin"))
        an = sum(1 for w in ws if w.endswith("ain") and not w.endswith("aiin"))
        return {"aiin": a, "ain": an, "n": a + an, "aiin_pct": round(100.0 * a / max(1, a + an), 2)}

    layer2 = {g: aiin_stats(grp_ws[g]) for g in ["H_B", "Q14_HB", "fRos", "f86v6", "S", "B"]}
    or_l2, p_l2 = fisher_exact([
        [layer2["Q14_HB"]["aiin"], layer2["Q14_HB"]["ain"]],
        [layer2["f86v6"]["aiin"], layer2["f86v6"]["ain"]],
    ])
    print(f"\n  [Layer 2] aiin/(aiin+ain) Domain Ratio:")
    for g in ["H_B", "Q14_HB", "fRos", "f86v6", "S", "B"]:
        d = layer2[g]
        print(f"    {g:8s}: {d['aiin_pct']:5.2f}% (n={d['n']})")
    print(f"    Q14_HB vs f86v6 Fisher: OR={or_l2:.3f}, p={p_l2:.3e}")

    # Layer 3: Paragraph Cadence (mean lines/para) & Line-0 p/f Gallows Rate
    def para_stats(lns):
        p_lns = [ln for ln in lns if ln.locus_class == "P" and len(ln.tokens) >= 1]
        n_para = sum(1 for ln in p_lns if ln.is_para_start_line)
        l0_ws = [t.word for ln in p_lns if ln.is_para_start_line for t in ln.tokens]
        pf_l0 = sum(1 for w in l0_ws if ("p" in w or "f" in w))
        # Also measure W_0 P:qo rate across prose lines
        w0_qo = sum(1 for ln in p_lns if ln.tokens[0].word.startswith("qo"))
        return {
            "n_prose_lines": len(p_lns), "n_paras": n_para,
            "lines_per_para": round(len(p_lns) / max(1, n_para), 2),
            "l0_pf_hits": pf_l0, "l0_tokens": len(l0_ws),
            "l0_pf_pct": round(100.0 * pf_l0 / max(1, len(l0_ws)), 2),
            "w0_qo_hits": w0_qo, "w0_qo_pct": round(100.0 * w0_qo / max(1, len(p_lns)), 2),
        }

    layer3 = {g: para_stats(grp_lines[g]) for g in ["H_B", "Q14_HB", "f86v6", "S", "B"]}
    or_pf, p_pf = fisher_exact([
        [layer3["f86v6"]["l0_pf_hits"], layer3["f86v6"]["l0_tokens"] - layer3["f86v6"]["l0_pf_hits"]],
        [layer3["Q14_HB"]["l0_pf_hits"], layer3["Q14_HB"]["l0_tokens"] - layer3["Q14_HB"]["l0_pf_hits"]],
    ])
    or_qo, p_qo = fisher_exact([
        [layer3["f86v6"]["w0_qo_hits"], layer3["f86v6"]["n_prose_lines"] - layer3["f86v6"]["w0_qo_hits"]],
        [layer3["Q14_HB"]["w0_qo_hits"], layer3["Q14_HB"]["n_prose_lines"] - layer3["Q14_HB"]["w0_qo_hits"]],
    ])
    print(f"\n  [Layer 3] Paragraph Cadence, Line-0 p/f & W_0 P:qo:")
    for g in ["H_B", "Q14_HB", "f86v6", "S", "B"]:
        d = layer3[g]
        print(f"    {g:8s}: {d['lines_per_para']:4.2f} lines/para (n={d['n_paras']:3d}) | L0 p/f={d['l0_pf_pct']:5.2f}% | W_0 qo-={d['w0_qo_pct']:5.2f}%")
    print(f"    f86v6 vs Q14_HB: L0 p/f OR={or_pf:.3f} (p={p_pf:.3e}) | W_0 qo- OR={or_qo:.3f} (p={p_qo:.3e})")

    # Layer 4: 4-Liquid Nominal Balance (-l% vs -r%, V:a% vs V:o%) & W_last -m%
    def liq_m_stats(ws, lns):
        al = sum(1 for w in ws if w.endswith("al"))
        ol = sum(1 for w in ws if w.endswith("ol"))
        ar = sum(1 for w in ws if w.endswith("ar"))
        or_c = sum(1 for w in ws if w.endswith("or"))
        tot = al + ol + ar + or_c
        p_lns = [ln for ln in lns if ln.locus_class == "P" and len(ln.tokens) >= 2]
        wm = sum(1 for ln in p_lns if ln.tokens[-1].word.endswith("m"))
        return {
            "liq_n": tot,
            "l_pct": round(100.0 * (al + ol) / max(1, tot), 2),
            "va_pct": round(100.0 * (al + ar) / max(1, tot), 2),
            "al": al, "ol": ol, "ar": ar, "or": or_c,
            "wlast_m_n": wm, "prose_lines": len(p_lns),
            "wlast_m_pct": round(100.0 * wm / max(1, len(p_lns)), 2),
        }

    layer4 = {g: liq_m_stats(grp_ws[g], grp_lines.get(g, [])) for g in ["H_B", "Q14_HB", "fRos", "f86v6", "S", "B"]}
    or_va, p_va = fisher_exact([
        [layer4["f86v6"]["al"] + layer4["f86v6"]["ar"], layer4["f86v6"]["ol"] + layer4["f86v6"]["or"]],
        [layer4["Q14_HB"]["al"] + layer4["Q14_HB"]["ar"], layer4["Q14_HB"]["ol"] + layer4["Q14_HB"]["or"]],
    ])
    or_l, p_l = fisher_exact([
        [layer4["f86v6"]["al"] + layer4["f86v6"]["ol"], layer4["f86v6"]["ar"] + layer4["f86v6"]["or"]],
        [layer4["Q14_HB"]["al"] + layer4["Q14_HB"]["ol"], layer4["Q14_HB"]["ar"] + layer4["Q14_HB"]["or"]],
    ])
    print(f"\n  [Layer 4] 4-Liquid Nominal Balance (-l%, V:a%) & W_last -m%:")
    for g in ["H_B", "Q14_HB", "fRos", "f86v6", "S", "B"]:
        d = layer4[g]
        print(f"    {g:8s}: -l={d['l_pct']:5.2f}% | V:a={d['va_pct']:5.2f}% (n={d['liq_n']:4d}) | W_last -m={d['wlast_m_pct']:5.2f}%")
    print(f"    f86v6 vs Q14_HB: V:a OR={or_va:.3f} (p={p_va:.3e}) | -l OR={or_l:.3f} (p={p_l:.3e})")

    # Formal Bootstrap / Permutation Test on Layer 1: Is f86v6's (S - H_B) content-vocab shift > Q14_HB's?
    rng = np.random.default_rng(42)
    ws_s_pool = [w for w in grp_ws["f86v6"] if len(w) >= 4 and w not in stop20]
    ws_hb_pool = [w for w in grp_ws["Q14_HB"] if len(w) >= 4 and w not in stop20]
    obs_diff = (cos_counter(Counter(ws_s_pool), ref_cs["S"]) - cos_counter(Counter(ws_s_pool), ref_cs["H_B"])) - (
        cos_counter(Counter(ws_hb_pool), ref_cs["S"]) - cos_counter(Counter(ws_hb_pool), ref_cs["H_B"])
    )
    pooled = ws_s_pool + ws_hb_pool
    n1 = len(ws_s_pool)
    n_perm = 1000
    ge = 0
    for _ in range(n_perm):
        idx = rng.permutation(len(pooled))
        c1 = Counter(pooled[i] for i in idx[:n1])
        c2 = Counter(pooled[i] for i in idx[n1:])
        d_p = (cos_counter(c1, ref_cs["S"]) - cos_counter(c1, ref_cs["H_B"])) - (
            cos_counter(c2, ref_cs["S"]) - cos_counter(c2, ref_cs["H_B"])
        )
        if d_p >= obs_diff:
            ge += 1
    p_l1_perm = (ge + 1) / (n_perm + 1)
    print(f"\n  [Layer 1 Permutation Test] (f86v6 S-HB) - (Q14_HB S-HB) = {obs_diff:+.4f} (perm p={p_l1_perm:.4g}, n_perm={n_perm})")

    out = {
        "experiment": "Exp667 (勝負手): 4-Layer Independent Audit of Quire-14's Internal Split (Q14_HB vs Starred f86v6=S)",
        "layer1_content_vocab_cosine": {
            "by_group": layer1,
            "f86v6_vs_Q14HB_S_shift_obs": round(float(obs_diff), 4),
            "f86v6_vs_Q14HB_S_shift_perm_p": float(f"{p_l1_perm:.4g}"),
        },
        "layer2_aiin_ratio": {
            "by_group": layer2,
            "Q14_HB_vs_f86v6": {"or": round(float(or_l2), 3), "p": float(f"{p_l2:.4g}")},
        },
        "layer3_paragraph_and_headers": {
            "by_group": layer3,
            "f86v6_vs_Q14HB_l0_pf": {"or": round(float(or_pf), 3), "p": float(f"{p_pf:.4g}")},
            "f86v6_vs_Q14HB_w0_qo": {"or": round(float(or_qo), 3), "p": float(f"{p_qo:.4g}")},
        },
        "layer4_liquids_and_wlast_m": {
            "by_group": layer4,
            "f86v6_vs_Q14HB_va": {"or": round(float(or_va), 3), "p": float(f"{p_va:.4g}")},
            "f86v6_vs_Q14HB_l": {"or": round(float(or_l), 3), "p": float(f"{p_l:.4g}")},
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp667_quire14_4layer_independent_split_hb_vs_f86v6_stars.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp667()
