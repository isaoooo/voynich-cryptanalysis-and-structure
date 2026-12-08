#!/usr/bin/env python3
"""
Exp1052 (Layer-4 Pivot — Bias-Free Line-Level & Order-Permutation-Calibrated Paragraph
Word-Count Clock Across Stars, Balneo, Herbal-B, Herbal-A & Authentic Latin Celsus/Apicius):
In Exp1051, we caught a mathematical small-K (K=3..6) per-folio demeaning artifact that
induced negative null slopes (permNull=-0.482 in Herbal-A, -0.259 in Balneo) even under
random within-folio paragraph-order shuffles.

Here we re-establish the manuscript-wide elapsed word-count clock with ZERO small-K bias via:
  Part A (Order-Permutation-Calibrated Paragraph Lag-2 Clock, 2000x shuffles):
    For Stars, Balneo, Herbal_A, Latin_Celsus (StarsLen & BalneoLen), and Latin_Apicius
    (StarsLen & BalneoLen), reports obs_rho, permNull_rho, excess_rho = obs - permNull,
    and exact 1-sided perm_p under BOTH Per-Folio Demeaning AND Section Demeaning!
  Part B (High-Power Line-Level Lag-2 Clock, N=200..900 lines/section, 1000x line-order shuffles):
    Tests whether cos(Line_i, Line_{i+2}) decays with intervening line token length len(Line_{i+1})
    (controlling endpoint line lengths, R1 line-pos residualized, section-demeaned) across
    Stars, Balneo, Herbal_B, Herbal_A, Pharma, and matched-line-length Latin Celsus & Apicius!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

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


def eval_para_clock_calibrated(raw_blocks: list[tuple[np.ndarray, np.ndarray]], n_perm: int = 2000, seed: int = 42) -> dict:
    """raw_blocks: list of (M_raw [K x D], lens [K]) with K >= 3."""
    rng = np.random.default_rng(seed)
    all_rows = np.vstack([M for M, _ in raw_blocks])
    sec_mu = all_rows.mean(axis=0, keepdims=True)

    def calc(blocks, use_folio: bool) -> tuple[float, int]:
        s_l2, mt, et = [], [], []
        for M_raw, tl in blocks:
            M = M_raw - (M_raw.mean(axis=0, keepdims=True) if use_folio else sec_mu)
            for i in range(len(M) - 2):
                s_l2.append(cos_sim(M[i], M[i + 2]))
                mt.append(tl[i + 1])
                et.append(tl[i] + tl[i + 2])
        r, _ = partial_spearman(np.array(s_l2), np.array(mt), np.array(et))
        return r, len(s_l2)

    obs_fol, n_pairs = calc(raw_blocks, True)
    obs_sec, _ = calc(raw_blocks, False)

    p_fol, p_sec = [], []
    for _ in range(n_perm):
        shuf = []
        for M_raw, tl in raw_blocks:
            idx = rng.permutation(len(tl))
            shuf.append((M_raw[idx], tl[idx]))
        rf, _ = calc(shuf, True)
        rs, _ = calc(shuf, False)
        p_fol.append(rf)
        p_sec.append(rs)
    p_fol_arr, p_sec_arr = np.array(p_fol), np.array(p_sec)
    return {
        "n_blocks": len(raw_blocks),
        "n_lag2": n_pairs,
        "folio_demean": {
            "obs_rho": round(obs_fol, 4),
            "perm_null_rho": round(float(p_fol_arr.mean()), 4),
            "excess_rho": round(obs_fol - float(p_fol_arr.mean()), 4),
            "perm_p_less": float(f"{(np.sum(p_fol_arr <= obs_fol) + 1) / (n_perm + 1):.4e}"),
        },
        "section_demean": {
            "obs_rho": round(obs_sec, 4),
            "perm_null_rho": round(float(p_sec_arr.mean()), 4),
            "excess_rho": round(obs_sec - float(p_sec_arr.mean()), 4),
            "perm_p_less": float(f"{(np.sum(p_sec_arr <= obs_sec) + 1) / (n_perm + 1):.4e}"),
        },
    }


def eval_line_clock_calibrated(unit_lines: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_perm: int = 1000, seed: int = 42) -> dict:
    """
    unit_lines: list of (M_r1_sec_demeaned [L x D], tok_lens [L], para_ids [L]).
    Evaluates BOTH all consecutive line triples AND strictly within-paragraph line triples!
    """
    rng = np.random.default_rng(seed)

    def calc(blocks, within_para_only: bool) -> tuple[float, int]:
        s_l2, mt, et = [], [], []
        for M, tl, pids in blocks:
            for i in range(len(M) - 2):
                if within_para_only and not (pids[i] == pids[i + 1] == pids[i + 2]):
                    continue
                s_l2.append(cos_sim(M[i], M[i + 2]))
                mt.append(tl[i + 1])
                et.append(tl[i] + tl[i + 2])
        if len(s_l2) < 15:
            return 0.0, len(s_l2)
        r, _ = partial_spearman(np.array(s_l2), np.array(mt), np.array(et))
        return r, len(s_l2)

    out = {}
    for mode_name, wp_only in [("all_folio_lines", False), ("within_para_lines", True)]:
        obs_r, n_p = calc(unit_lines, wp_only)
        if n_p < 15:
            out[mode_name] = {"n_lag2": n_p, "obs_rho": None, "perm_null_rho": None, "excess_rho": None, "perm_p_less": 1.0}
            continue
        null_rs = []
        for _ in range(n_perm):
            shuf = []
            for M, tl, pids in unit_lines:
                if wp_only:
                    # Permute lines strictly within each paragraph
                    idx = np.arange(len(tl))
                    for p in np.unique(pids):
                        pos = np.where(pids == p)[0]
                        if len(pos) >= 3:
                            idx[pos] = rng.permutation(pos)
                    shuf.append((M[idx], tl[idx], pids))
                else:
                    idx = rng.permutation(len(tl))
                    shuf.append((M[idx], tl[idx], pids))
            r_s, _ = calc(shuf, wp_only)
            null_rs.append(r_s)
        arr = np.array(null_rs)
        out[mode_name] = {
            "n_lag2": n_p,
            "obs_rho": round(obs_r, 4),
            "perm_null_rho": round(float(arr.mean()), 4),
            "excess_rho": round(obs_r - float(arr.mean()), 4),
            "perm_p_less": float(f"{(np.sum(arr <= obs_r) + 1) / (n_perm + 1):.4e}"),
        }
    return out


def run_exp1052() -> dict:
    print("=== Exp1052 (Layer-4 Pivot): Bias-Free Line-Level & Order-Permutation-Calibrated Word-Count Clock ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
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

    def vec86_ms(ws: list[str]) -> np.ndarray:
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

    sec_fol_paras = defaultdict(lambda: defaultdict(list))
    cur = None
    for r in lines:
        if r.locus_class != "P":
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
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None:
                sec_fol_paras[cur["sec5"]][cur["folio"]].append(cur["lines"])
            cur = {"folio": r.folio, "sec5": sec5, "lines": []}
        cur["lines"].append(ws)
    if cur is not None:
        sec_fol_paras[cur["sec5"]][cur["folio"]].append(cur["lines"])

    # Build MS408 paragraph blocks & R1-residualized line blocks
    ms_para_blocks = {}
    ms_line_blocks = {}
    stars_para_templates = []
    bal_para_templates = []
    stars_line_templates = []

    for sec5 in ("Stars", "Balneo", "Herbal_B", "Herbal_A", "Pharma"):
        p_blks = []
        raw_l_units = []
        slot_vecs = defaultdict(list)
        for fol, paras in sorted(sec_fol_paras[sec5].items()):
            pvs, pls = [], []
            lns = []
            pid = 0
            for pr in paras:
                pid += 1
                p_ws = [w for lw in pr for w in lw]
                if len(p_ws) >= 8:
                    pvs.append(vec86_ms(p_ws))
                    pls.append(len(p_ws))
                m_pr = len(pr)
                for li, lw in enumerate(pr):
                    if len(lw) < 4:
                        continue
                    slot = "L0" if li == 0 else ("L_last" if li == m_pr - 1 else ("L1" if li == 1 else "L_mid"))
                    v = vec86_ms(lw)
                    slot_vecs[slot].append(v)
                    lns.append((v, len(lw), pid, slot))
            if len(pls) >= 3:
                p_blks.append((np.array(pvs), np.array(pls)))
                if sec5 == "Stars":
                    stars_para_templates.append(pls)
                elif sec5 == "Balneo":
                    bal_para_templates.append(pls)
            if len(lns) >= 4:
                raw_l_units.append(lns)
                if sec5 == "Stars":
                    stars_line_templates.append([(x[1], x[2]) for x in lns])

        all_lv = [v for vs in slot_vecs.values() for v in vs]
        g_mu = np.mean(all_lv, axis=0)
        slot_delta = {s: np.mean(vs, axis=0) - g_mu for s, vs in slot_vecs.items()}
        l_blks = []
        for lns in raw_l_units:
            M = np.array([v - g_mu - slot_delta[sl] for v, _, _, sl in lns])
            tl = np.array([ln for _, ln, _, _ in lns])
            pids = np.array([p for _, _, p, _ in lns])
            l_blks.append((M, tl, pids))
        ms_para_blocks[sec5] = p_blks
        ms_line_blocks[sec5] = l_blks

    # Load Latin Celsus & Apicius
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if re.match(r"^[a-z]+$", w)]
    med_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_ws = [w.lower() for w in med_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-z]+$", w.lower())]

    def make_latin_vec_fn(ws: list[str]):
        lr1, _, lr3, _ = extract_volvelle_108(ws, 18, 72, 18)
        lr1_s = sorted([p for p in lr1 if p], key=len, reverse=True)
        lr3_s = sorted([s for s in lr3 if s], key=len, reverse=True)
        lpl = sorted(list(lr1), key=lambda x: (x == "", x))
        lsl = sorted(list(lr3), key=lambda x: (x == "", x))
        lpi, lsi = {p: i for i, p in enumerate(lpl)}, {s: i for i, s in enumerate(lsl)}
        sc = Counter()
        for w in ws:
            _, rem, _ = strip_with_rings(w, lr1_s, lr3_s)
            sc[rem if rem else w] += 1
        lt50 = {st: i for i, (st, _) in enumerate(sc.most_common(50))}

        def vfn(chunk: list[str]) -> np.ndarray:
            vl, vt, vr = np.zeros(18), np.zeros(50), np.zeros(18)
            n = len(chunk)
            for w in chunk:
                p, rem, s = strip_with_rings(w, lr1_s, lr3_s)
                vl[lpi[p] if p in lpi else lpi[""]] += 1.0 / n
                vr[lsi[s] if s in lsi else lsi[""]] += 1.0 / n
                st = rem if rem else w
                if st in lt50:
                    vt[lt50[st]] += 1.0 / n
            return np.concatenate([vl, vt, vr])
        return vfn

    celsus_vfn = make_latin_vec_fn(celsus_ws)
    apicius_vfn = make_latin_vec_fn(apicius_ws)

    def slice_latin_paras(ws: list[str], vfn, templates: list[list[int]]) -> list[tuple[np.ndarray, np.ndarray]]:
        blks, pos = [], 0
        for tl in templates:
            if pos + sum(tl) > len(ws):
                break
            M = []
            for n in tl:
                M.append(vfn(ws[pos:pos + n]))
                pos += n
            blks.append((np.array(M), np.array(tl)))
        return blks

    def slice_latin_lines(ws: list[str], vfn, templates: list[list[tuple[int, int]]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        raw_blks, pos = [], 0
        all_v = []
        for tl in templates:
            tot = sum(x[0] for x in tl)
            if pos + tot > len(ws):
                break
            M, lens, pids = [], [], []
            for n, pid in tl:
                v = vfn(ws[pos:pos + n])
                M.append(v)
                all_v.append(v)
                lens.append(n)
                pids.append(pid)
                pos += n
            raw_blks.append((np.array(M), np.array(lens), np.array(pids)))
        g_mu = np.mean(all_v, axis=0)
        return [(M - g_mu, lens, pids) for M, lens, pids in raw_blks]

    part_a_para = {}
    for name, blks in [
        ("MS408_Stars", ms_para_blocks["Stars"]),
        ("MS408_Balneo", ms_para_blocks["Balneo"]),
        ("MS408_Herbal_A", ms_para_blocks["Herbal_A"]),
        ("Latin_Celsus_StarsLen", slice_latin_paras(celsus_ws, celsus_vfn, stars_para_templates)),
        ("Latin_Celsus_BalneoLen", slice_latin_paras(celsus_ws, celsus_vfn, bal_para_templates)),
        ("Latin_Apicius_StarsLen", slice_latin_paras(apicius_ws, apicius_vfn, stars_para_templates)),
        ("Latin_Apicius_BalneoLen", slice_latin_paras(apicius_ws, apicius_vfn, bal_para_templates)),
    ]:
        r = eval_para_clock_calibrated(blks, n_perm=2000, seed=42)
        part_a_para[name] = r
        fd, sd = r["folio_demean"], r["section_demean"]
        print(
            f"  [ParaClock] {name:24s} (N={r['n_lag2']:3d}): "
            f"FolExc={fd['excess_rho']:+.4f} (obs={fd['obs_rho']:+.3f}, null={fd['perm_null_rho']:+.3f}, p={fd['perm_p_less']:.2e}) | "
            f"SecExc={sd['excess_rho']:+.4f} (obs={sd['obs_rho']:+.3f}, p={sd['perm_p_less']:.2e})"
        )

    part_b_line = {}
    for name, blks in [
        ("MS408_Stars", ms_line_blocks["Stars"]),
        ("MS408_Balneo", ms_line_blocks["Balneo"]),
        ("MS408_Herbal_B", ms_line_blocks["Herbal_B"]),
        ("MS408_Herbal_A", ms_line_blocks["Herbal_A"]),
        ("MS408_Pharma", ms_line_blocks["Pharma"]),
        ("Latin_Celsus_Lines", slice_latin_lines(celsus_ws, celsus_vfn, stars_line_templates)),
        ("Latin_Apicius_Lines", slice_latin_lines(apicius_ws, apicius_vfn, stars_line_templates)),
    ]:
        r = eval_line_clock_calibrated(blks, n_perm=1000, seed=42)
        part_b_line[name] = r
        af, wp = r["all_folio_lines"], r["within_para_lines"]
        print(
            f"  [LineClock] {name:20s}: All(N={af['n_lag2']:4d}) exc={af['excess_rho']} (p={af['perm_p_less']:.2e}) | "
            f"WithinPara(N={wp['n_lag2']:3d}) exc={wp['excess_rho']} (p={wp['perm_p_less']:.2e})"
        )

    out = {
        "experiment": "Exp1052",
        "title": "Bias-Free Line-Level & Order-Permutation-Calibrated Paragraph Word-Count Clock Across MS 408 & Latin",
        "part_a_para_clock_calibrated": part_a_para,
        "part_b_line_clock_calibrated": part_b_line,
    }
    out_path = ROOT / "results/exp1052_bias_free_line_and_calibrated_para_word_clock_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1052()
