#!/usr/bin/env python3
"""
Exp1051 (Layer-4 Pivot — Currier A vs B Cross-Paragraph Flow: Illustration-Break Control
& Dissection of the Herbal-A Lag-2 Word-Count Clock Paradox):
In Exp1048, all 3 Currier B sections (Stars p=9.5e-5, Balneo p=0.030, Herbal-B p=1.5e-3)
showed continuous cross-paragraph line flow (XP1 > BG), whereas Currier A (Herbal-A p=0.541,
Pharma p=0.841) had ZERO cross-paragraph flow — yet Herbal-A's N=20 Lag-2 paragraph pairs
showed a strong apparent word-count clock (partial rho=-0.687, p=8.25e-4)!

Part A (Illustration / Label Interruption Control across 5 sections + Same-Scribe-2 Balneo vs Herbal-B):
  Classifies every adjacent paragraph boundary into:
    - Clean_Unbroken: zero intervening @L/@C/@R loci AND zero <-> illustration-wrap gaps
    - Interrupted: intervening diagram/label locus OR <-> illustration gap
  Tests R1 C86 Cross_L1 vs BG_DiffPara separately on Clean vs Interrupted boundaries!

Part B (Dissection of the Herbal-A Lag-2 Paradox: N=20, rho=-0.687 vs XP1 NULL p=0.541):
  Checks whether Herbal-A's rho=-0.687 is a genuine elapsed word-count clock OR a small-K
  per-folio demeaning artifact (on folios with ONLY K=3 paragraphs, demeaning forces
  v0 + v1 + v2 = 0, mechanically coupling cos(v0, v2) to the variance/length of v1!) by:
    1. Splitting Herbal-A Lag-2 pairs into K=3 folios vs K>=4 folios
    2. Comparing Per-Folio Demeaning vs Section-Mean Demeaning (zero small-K sum-to-zero constraint)
    3. Running a 2,000x Within-Folio Paragraph-Order Permutation Null on K=3 folios (if shuffled
       paragraph order ALSO gives negative rho, it's a mathematical K=3 demeaning artifact!).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    r, p = spearmanr(ex, ey)
    return float(r), float(p)


def run_exp1051() -> dict:
    print("=== Exp1051 (Layer-4 Pivot): Currier A vs B Illustration-Break Control & Herbal-A Lag-2 Paradox ===")
    zl_path = ROOT / "data/ZL3b-n.txt"
    lines, _, _ = parse_ivtff(str(zl_path))

    # Map (folio, line_id) -> whether raw IVTFF line contains <-> illustration-wrap gap
    gap_map = {}
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    for raw in zl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = line_re.match(raw)
        if m:
            gap_map[(m.group(1), m.group(2))] = ("<->" in m.group(4))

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

    def vec86(ws: list[str]) -> np.ndarray:
        vl, vt, vr = np.zeros(18), np.zeros(50), np.zeros(18)
        n = len(ws)
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            vl[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
            vr[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
            st = rem if rem else w
            if st in t50_idx:
                vt[t50_idx[st]] += 1.0 / n
        return np.concatenate([vl, vt, vr])

    # Track ALL loci per folio in exact file order so we know if non-P locus intervenes between paras
    sec_fol_paras = defaultdict(lambda: defaultdict(list))
    cur = None
    non_p_since_last_p = False
    last_fol = None
    for r in lines:
        if r.folio != last_fol:
            non_p_since_last_p = False
            last_fol = r.folio
        if r.locus_class != "P":
            non_p_since_last_p = True
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "H":
            sec5 = "Herbal_A" if r.language == "A" else ("Herbal_B" if r.language == "B" else None)
        elif r.section == "S":
            sec5 = "Stars"
        elif r.section == "B":
            sec5 = "Balneo"
        elif r.section == "P":
            sec5 = "Pharma"
        else:
            sec5 = None
        if sec5 is None:
            continue
        has_gap = gap_map.get((r.folio, r.line_id), False)
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None:
                sec_fol_paras[cur["sec5"]][cur["folio"]].append(cur)
            cur = {
                "folio": r.folio,
                "sec5": sec5,
                "hand": r.hand,
                "intervening_non_p": non_p_since_last_p,
                "lines": [],
            }
        cur["lines"].append({"ws": ws, "has_gap": has_gap})
        non_p_since_last_p = False
    if cur is not None:
        sec_fol_paras[cur["sec5"]][cur["folio"]].append(cur)

    # Part A: Clean vs Interrupted Cross_L1 across 5 sections + Scribe-2 Balneo vs Herbal-B
    part_a = {}
    for label, sec_key, hand_filter in [
        ("Stars", "Stars", None),
        ("Balneo_All", "Balneo", None),
        ("Herbal_B_All", "Herbal_B", None),
        ("Herbal_B_Scribe2", "Herbal_B", "2"),
        ("Herbal_A", "Herbal_A", None),
        ("Pharma", "Pharma", None),
    ]:
        fol_map = sec_fol_paras[sec_key]
        unit_lines = []
        slot_vecs = defaultdict(list)
        for fol, paras in sorted(fol_map.items()):
            if hand_filter is not None and (not paras or paras[0]["hand"] != hand_filter):
                continue
            lns, pid = [], 0
            for pr in paras:
                pid += 1
                m_pr = len(pr["lines"])
                for li, item in enumerate(pr["lines"]):
                    if len(item["ws"]) < 4:
                        continue
                    slot = "L0" if li == 0 else ("L_last" if li == m_pr - 1 else ("L1" if li == 1 else "L_mid"))
                    v = vec86(item["ws"])
                    slot_vecs[slot].append(v)
                    lns.append({
                        "pid": pid,
                        "slot": slot,
                        "vec": v,
                        "has_gap": item["has_gap"],
                        "para_intervening_non_p": pr["intervening_non_p"],
                    })
            if len(lns) >= 4:
                unit_lines.append((fol, lns))

        all_v = [v for vs in slot_vecs.values() for v in vs]
        g_mu = np.mean(all_v, axis=0)
        slot_delta = {s: np.mean(vs, axis=0) - g_mu for s, vs in slot_vecs.items()}

        xp_clean, xp_inter, bg = [], [], []
        for _, lns in unit_lines:
            mu = np.mean([x["vec"] for x in lns], axis=0)
            vs = [x["vec"] - mu - slot_delta[x["slot"]] for x in lns]
            for i in range(len(lns)):
                for j in range(i + 1, len(lns)):
                    pdiff = lns[j]["pid"] - lns[i]["pid"]
                    if j == i + 1 and pdiff == 1:
                        c = cos_sim(vs[i], vs[j])
                        interrupted = lns[j]["para_intervening_non_p"] or lns[i]["has_gap"] or lns[j]["has_gap"]
                        if interrupted:
                            xp_inter.append(c)
                        else:
                            xp_clean.append(c)
                    elif pdiff >= 1 and (j - i) % 3 == 0:
                        bg.append(cos_sim(vs[i], vs[j]))

        def smw(a, b):
            if len(a) < 5 or len(b) < 5:
                return 1.0
            _, p = mannwhitneyu(a, b, alternative="two-sided")
            return float(f"{p:.4e}")

        part_a[label] = {
            "n_clean": len(xp_clean),
            "clean_mean": round(float(np.mean(xp_clean)), 4) if xp_clean else None,
            "p_clean_vs_bg": smw(xp_clean, bg),
            "n_interrupted": len(xp_inter),
            "inter_mean": round(float(np.mean(xp_inter)), 4) if xp_inter else None,
            "p_inter_vs_bg": smw(xp_inter, bg),
            "bg_mean": round(float(np.mean(bg)), 4) if bg else None,
        }
        print(
            f"  [Part A] {label:16s}: Clean(n={len(xp_clean):3d})={part_a[label]['clean_mean']} (p={part_a[label]['p_clean_vs_bg']:.2e}) | "
            f"Inter(n={len(xp_inter):3d})={part_a[label]['inter_mean']} (p={part_a[label]['p_inter_vs_bg']:.2e}) | BG={part_a[label]['bg_mean']}"
        )

    # Part B: Dissecting Herbal-A Lag-2 Paradox (K=3 vs K>=4, Per-Folio vs Section Demeaning, 2000x Order Perm)
    def dissect_para_clock(sec_key: str, seed: int = 42) -> dict:
        rng = np.random.default_rng(seed)
        fol_map = sec_fol_paras[sec_key]
        raw_folios = []
        all_p_vecs = []
        for fol, paras in sorted(fol_map.items()):
            pvs, pls = [], []
            for pr in paras:
                ws = [w for item in pr["lines"] for w in item["ws"]]
                if len(ws) >= 8:
                    v = vec86(ws)
                    pvs.append(v)
                    pls.append(len(ws))
                    all_p_vecs.append(v)
            if len(pls) >= 3:
                raw_folios.append((fol, np.array(pvs), np.array(pls)))
        sec_mu = np.mean(all_p_vecs, axis=0)

        def eval_set(f_list, use_folio_demean: bool):
            s_l2, mt, et = [], [], []
            for _, M_raw, tl in f_list:
                M = M_raw - (M_raw.mean(axis=0, keepdims=True) if use_folio_demean else sec_mu)
                for i in range(len(M) - 2):
                    s_l2.append(cos_sim(M[i], M[i + 2]))
                    mt.append(tl[i + 1])
                    et.append(tl[i] + tl[i + 2])
            if len(s_l2) < 5:
                return {"n": len(s_l2), "rho": None, "p": None}
            rho, p = partial_spearman(np.array(s_l2), np.array(mt), np.array(et))
            return {"n": len(s_l2), "rho": round(rho, 4), "p": float(f"{p:.4e}")}

        k3_fols = [x for x in raw_folios if len(x[2]) == 3]
        k4p_fols = [x for x in raw_folios if len(x[2]) >= 4]

        # 2000x Within-Folio Paragraph-Order Permutation Null (under Per-Folio Demeaning!)
        perm_rhos_fol = []
        perm_rhos_sec = []
        for _ in range(2000):
            s_f, s_s, mt, et = [], [], [], []
            for _, M_raw, tl in raw_folios:
                perm = rng.permutation(len(tl))
                Mp = M_raw[perm]
                tlp = tl[perm]
                Mf = Mp - Mp.mean(axis=0, keepdims=True)
                Ms = Mp - sec_mu
                for i in range(len(tlp) - 2):
                    s_f.append(cos_sim(Mf[i], Mf[i + 2]))
                    s_s.append(cos_sim(Ms[i], Ms[i + 2]))
                    mt.append(tlp[i + 1])
                    et.append(tlp[i] + tlp[i + 2])
            rf, _ = partial_spearman(np.array(s_f), np.array(mt), np.array(et))
            rs, _ = partial_spearman(np.array(s_s), np.array(mt), np.array(et))
            perm_rhos_fol.append(rf)
            perm_rhos_sec.append(rs)

        obs_fol = eval_set(raw_folios, True)
        obs_sec = eval_set(raw_folios, False)
        p_perm_fol = float((np.sum(np.array(perm_rhos_fol) <= obs_fol["rho"]) + 1) / (len(perm_rhos_fol) + 1))
        p_perm_sec = float((np.sum(np.array(perm_rhos_sec) <= obs_sec["rho"]) + 1) / (len(perm_rhos_sec) + 1))

        return {
            "n_folios_ge3": len(raw_folios),
            "n_folios_k3": len(k3_fols),
            "n_folios_k4plus": len(k4p_fols),
            "per_folio_demean_all": obs_fol,
            "per_folio_demean_k3_only": eval_set(k3_fols, True),
            "per_folio_demean_k4plus_only": eval_set(k4p_fols, True),
            "section_demean_all": obs_sec,
            "section_demean_k3_only": eval_set(k3_fols, False),
            "section_demean_k4plus_only": eval_set(k4p_fols, False),
            "order_perm_null_folio_demean_mean_rho": round(float(np.mean(perm_rhos_fol)), 4),
            "order_perm_p_folio_demean": float(f"{p_perm_fol:.4e}"),
            "order_perm_null_section_demean_mean_rho": round(float(np.mean(perm_rhos_sec)), 4),
            "order_perm_p_section_demean": float(f"{p_perm_sec:.4e}"),
        }

    part_b = {}
    for sk in ("Herbal_A", "Balneo", "Stars"):
        res_b = dissect_para_clock(sk, seed=42)
        part_b[sk] = res_b
        print(
            f"  [Part B] {sk:8s} (F={res_b['n_folios_ge3']:2d}, K3={res_b['n_folios_k3']:2d}, K4+={res_b['n_folios_k4plus']:2d}): "
            f"FolDemean rho={res_b['per_folio_demean_all']['rho']} (permNull={res_b['order_perm_null_folio_demean_mean_rho']:+.4f}, perm_p={res_b['order_perm_p_folio_demean']:.3e}) | "
            f"SecDemean rho={res_b['section_demean_all']['rho']} (p={res_b['section_demean_all']['p']:.2e}, permNull={res_b['order_perm_null_section_demean_mean_rho']:+.4f}, perm_p={res_b['order_perm_p_section_demean']:.3e})"
        )

    out = {
        "experiment": "Exp1051",
        "title": "Currier A vs B Illustration-Break Control & Dissection of the Herbal-A Lag-2 Word-Count Clock Paradox",
        "part_a_illustration_break_control": part_a,
        "part_b_paradox_dissection": part_b,
    }
    out_path = ROOT / "results/exp1051_currier_ab_illustration_break_control_and_herbalA_lag2_paradox.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1051()
