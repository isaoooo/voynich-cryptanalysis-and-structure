#!/usr/bin/env python3
"""
Exp1054 (Layer-4 Pivot — Currier B Herbal-B vs Balneo Physical Interruption Anatomy:
Decomposing Intervening Labels vs <-> Illustration-Wrap Gaps & Within-Line <-> Gap Reset):
In Exp1051 Part A, we observed a striking contrast inside Currier B:
  - Herbal_B: Clean unbroken para breaks flowed strongly (+0.0927, p=3.79e-5; Scribe-2 p=1.46e-4)
              while Interrupted breaks collapsed to -0.1113 (p=0.771 NULL).
  - Balneo:   Clean breaks were weak (+0.0087, p=0.201) while Interrupted breaks (n=12) were
              HIGHER (+0.1098, p=0.0123)!

Here we dissect the exact physical mechanism:
  Part A: Split EVERY adjacent paragraph boundary in Herbal_B and Balneo into 3 exact subtypes:
    1. Clean_Unbroken         (no intervening @L/@C/@R locus AND no <-> illustration-wrap gap)
    2. Intervening_Label_Only (an @L/@C label sits between para p & p+1, no <-> gap on boundary lines)
    3. IllusGap_Present       (a <-> illustration-wrap gap occurs on last line of p or first line of p+1)
    and break down by dial (L18, T50, R18, C86) + list exact folios!
  Part B: Compare with WITHIN-LINE <-> illustration-wrap gap continuity (Left-of-<-> vs Right-of-<->
          on the same line vs matched non-gap lines split at the same position) in Balneo, Herbal_B,
          and Herbal_A, testing whether physical drawing interruption resets the 3 dials differently
          in Balneo (nymph/pipe streams) vs Herbal_B (plant drawings)!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff, clean_ivtff_text
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def run_exp1054() -> dict:
    print("=== Exp1054 (Layer-4 Pivot): Currier B Herbal-B vs Balneo Interruption & Within-Line <-> Gap Anatomy ===")
    zl_path = ROOT / "data/ZL3b-n.txt"
    lines, _, _ = parse_ivtff(str(zl_path))

    raw_map = {}
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    for raw in zl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = line_re.match(raw)
        if m:
            raw_map[(m.group(1), m.group(2))] = m.group(4)

    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    def feat_vecs(ws: list[str]) -> dict[str, np.ndarray]:
        vl, vt, vr = np.zeros(18), np.zeros(50), np.zeros(18)
        n = len(ws)
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            vl[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
            vr[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
            st = rem if rem else w
            if st in t50_idx:
                vt[t50_idx[st]] += 1.0 / n
        return {"L18": vl, "T50": vt, "R18": vr, "C86": np.concatenate([vl, vt, vr])}

    # Group paragraphs for Balneo, Herbal_B, Herbal_A
    sec_fol_paras = defaultdict(lambda: defaultdict(list))
    cur = None
    non_p_types = []
    last_fol = None
    for r in lines:
        if r.folio != last_fol:
            non_p_types = []
            last_fol = r.folio
        if r.locus_class != "P":
            non_p_types.append(r.locus_class)
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "B":
            sec = "Balneo"
        elif r.section == "H" and r.language == "B":
            sec = "Herbal_B"
        elif r.section == "H" and r.language == "A":
            sec = "Herbal_A"
        else:
            continue
        raw_txt = raw_map.get((r.folio, r.line_id), "")
        has_gap = ("<->" in raw_txt)
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None:
                sec_fol_paras[cur["sec"]][cur["folio"]].append(cur)
            cur = {
                "folio": r.folio,
                "sec": sec,
                "hand": r.hand,
                "intervening_non_p": list(non_p_types),
                "lines": [],
            }
        cur["lines"].append({"ws": ws, "has_gap": has_gap, "raw": raw_txt})
        non_p_types = []
    if cur is not None:
        sec_fol_paras[cur["sec"]][cur["folio"]].append(cur)

    # Part A: 3-way interruption subtype breakdown in Balneo & Herbal_B
    part_a = {}
    for sec in ("Herbal_B", "Balneo"):
        fol_map = sec_fol_paras[sec]
        unit_lines = []
        slot_vecs = {k: defaultdict(list) for k in ("L18", "T50", "R18", "C86")}
        for fol, paras in sorted(fol_map.items()):
            lns, pid = [], 0
            for pr in paras:
                pid += 1
                m_pr = len(pr["lines"])
                for li, item in enumerate(pr["lines"]):
                    if len(item["ws"]) < 4:
                        continue
                    slot = "L0" if li == 0 else ("L_last" if li == m_pr - 1 else ("L1" if li == 1 else "L_mid"))
                    fv = feat_vecs(item["ws"])
                    for k in slot_vecs:
                        slot_vecs[k][slot].append(fv[k])
                    lns.append({
                        "fol": fol,
                        "pid": pid,
                        "slot": slot,
                        "fv": fv,
                        "has_gap": item["has_gap"],
                        "inter_non_p": bool(pr["intervening_non_p"]),
                    })
            if len(lns) >= 4:
                unit_lines.append((fol, lns))

        slot_delta = {}
        for k in ("L18", "T50", "R18", "C86"):
            all_v = [v for vs in slot_vecs[k].values() for v in vs]
            g_mu = np.mean(all_v, axis=0)
            slot_delta[k] = {s: np.mean(vs, axis=0) - g_mu for s, vs in slot_vecs[k].items()}

        sec_out = {}
        for k in ("L18", "T50", "R18", "C86"):
            sub = {"Clean_Unbroken": [], "Label_Only": [], "IllusGap_Present": []}
            sub_fols = {"Clean_Unbroken": [], "Label_Only": [], "IllusGap_Present": []}
            bg = []
            for fol, lns in unit_lines:
                mu = np.mean([x["fv"][k] for x in lns], axis=0)
                vs = [x["fv"][k] - mu - slot_delta[k][x["slot"]] for x in lns]
                for i in range(len(lns)):
                    for j in range(i + 1, len(lns)):
                        pdiff = lns[j]["pid"] - lns[i]["pid"]
                        if j == i + 1 and pdiff == 1:
                            c = cos_sim(vs[i], vs[j])
                            has_g = lns[i]["has_gap"] or lns[j]["has_gap"]
                            has_l = lns[j]["inter_non_p"]
                            if has_g:
                                stype = "IllusGap_Present"
                            elif has_l:
                                stype = "Label_Only"
                            else:
                                stype = "Clean_Unbroken"
                            sub[stype].append(c)
                            sub_fols[stype].append(fol)
                        elif pdiff >= 1 and (j - i) % 3 == 0:
                            bg.append(cos_sim(vs[i], vs[j]))
            k_res = {"bg_mean": round(float(np.mean(bg)), 4)}
            for stype in ("Clean_Unbroken", "Label_Only", "IllusGap_Present"):
                vals = sub[stype]
                p = float(f"{mannwhitneyu(vals, bg, alternative='two-sided')[1]:.4e}") if len(vals) >= 4 else 1.0
                k_res[stype] = {
                    "n": len(vals),
                    "mean": round(float(np.mean(vals)), 4) if vals else None,
                    "p_vs_bg": p,
                    "top_folios": [f for f, _ in Counter(sub_fols[stype]).most_common(5)],
                }
            sec_out[k] = k_res
        part_a[sec] = sec_out
        c86 = sec_out["C86"]
        print(
            f"  [Part A {sec:8s} C86] Clean(n={c86['Clean_Unbroken']['n']:2d})={c86['Clean_Unbroken']['mean']} (p={c86['Clean_Unbroken']['p_vs_bg']:.2e}) | "
            f"LabelOnly(n={c86['Label_Only']['n']:2d})={c86['Label_Only']['mean']} (p={c86['Label_Only']['p_vs_bg']:.2e}) | "
            f"IllusGap(n={c86['IllusGap_Present']['n']:2d})={c86['IllusGap_Present']['mean']} (p={c86['IllusGap_Present']['p_vs_bg']:.2e}) | BG={c86['bg_mean']}"
        )

    # Part B: Within-Line <-> Illustration-Wrap Gap Continuity vs Matched Unbroken Lines
    part_b = {}
    for sec in ("Herbal_B", "Balneo", "Herbal_A"):
        gap_pairs = []
        clean_pairs = []
        all_half_vecs = []
        for fol, paras in sorted(sec_fol_paras[sec].items()):
            for pr in paras:
                for item in pr["lines"]:
                    if item["has_gap"]:
                        parts = item["raw"].split("<->", 1)
                        wL = [w for w, unc in clean_ivtff_text(parts[0])[0] if not unc and re.match(r"^[a-z]+$", w)]
                        wR = [w for w, unc in clean_ivtff_text(parts[1])[0] if not unc and re.match(r"^[a-z]+$", w)]
                        if len(wL) >= 2 and len(wR) >= 2:
                            vL, vR = feat_vecs(wL)["C86"], feat_vecs(wR)["C86"]
                            gap_pairs.append((vL, vR))
                            all_half_vecs.extend([vL, vR])
                    else:
                        ws = item["ws"]
                        if len(ws) >= 6:
                            mid = len(ws) // 2
                            vL, vR = feat_vecs(ws[:mid])["C86"], feat_vecs(ws[mid:])["C86"]
                            clean_pairs.append((vL, vR))
                            all_half_vecs.extend([vL, vR])
        if not all_half_vecs:
            continue
        mu = np.mean(all_half_vecs, axis=0)
        g_cos = [cos_sim(u - mu, v - mu) for u, v in gap_pairs]
        c_cos = [cos_sim(u - mu, v - mu) for u, v in clean_pairs]
        _, p_mw = mannwhitneyu(g_cos, c_cos, alternative="two-sided") if (len(g_cos) >= 5 and len(c_cos) >= 5) else (0, 1.0)
        part_b[sec] = {
            "n_gap_lines": len(g_cos),
            "gap_lr_cos": round(float(np.mean(g_cos)), 4) if g_cos else None,
            "n_clean_lines": len(c_cos),
            "clean_lr_cos": round(float(np.mean(c_cos)), 4) if c_cos else None,
            "diff_gap_minus_clean": round(float(np.mean(g_cos) - np.mean(c_cos)), 4) if (g_cos and c_cos) else None,
            "p_mw": float(f"{p_mw:.4e}"),
        }
        print(
            f"  [Part B {sec:8s} <->] Gap(n={len(g_cos):3d})={part_b[sec]['gap_lr_cos']} vs "
            f"Clean(n={len(c_cos):3d})={part_b[sec]['clean_lr_cos']} (diff={part_b[sec]['diff_gap_minus_clean']}, p={p_mw:.2e})"
        )

    out = {
        "experiment": "Exp1054",
        "title": "Currier B Herbal-B vs Balneo Physical Interruption Subtypes (Label vs <-> Gap) & Within-Line <-> Gap Continuity",
        "part_a_boundary_subtypes": part_a,
        "part_b_within_line_gap_continuity": part_b,
    }
    out_path = ROOT / "results/exp1054_currierB_herbalB_vs_balneo_interruption_and_gap_anatomy.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1054()
