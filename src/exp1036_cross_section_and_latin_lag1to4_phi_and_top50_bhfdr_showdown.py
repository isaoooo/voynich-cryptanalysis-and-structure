#!/usr/bin/env python3
"""
Exp1036 (Layer-4 Pivot — Cross-Section MS 408 vs Authentic Latin Recipes:
Lag-1..4 AR(1) Half-Life phi & Identical Top-50 Individual Stem BH-FDR Chaining Showdown):
Directly answers the critical qualitative question requested:
  Is MS 408 Stars' "1/50 BH-FDR stem (e) + affix-driven AR(1) random walk" qualitatively the SAME
  as authentic Latin recipe topic chaining (Apicius & Celsus), OR fundamentally different?

We run the EXACT SAME two tests across:
  1. MS408_Stars (25 folios, 292 paras)
  2. MS408_Balneo (15 folios, 84 paras)
  3. MS408_Herbal_A (18 folios, 56 paras)
  4. Latin_Celsus_Matched (25 pseudo-folios x 12 paras x 35 tokens, identical 18x72x18 stripper)
  5. Latin_Apicius_Matched (7 pseudo-folios x 12 paras x 35 tokens, identical 18x72x18 stripper)
  6. Latin_Celsus_RawWords (25 pseudo-folios x 12 paras x 35 tokens, raw unstripped Top-50 words)
  7. Latin_Apicius_RawWords (7 pseudo-folios x 12 paras x 35 tokens, raw unstripped Top-50 words)
Comparing:
  - Part A: Lag-1..Lag-4 autocorrelation decay & AR(1) half-life phi on Left-18, Top-50, Right-18
  - Part B: Exact Exp1032 vectorized 2,000-shuffle Top-50 individual stem BH-FDR (<0.05) survivor count!
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=float)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        q = min(prev, pvals[idx] * m / (rank + 1))
        qvals[idx] = q
        prev = q
    return [float(x) for x in qvals]


def run_lag1_to_4_and_top50_bhfdr(by_fol: dict[str, list[dict]], top50_names: list[str], n_perm: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    fols_ge3 = sorted(f for f, pl in by_fol.items() if len(pl) >= 3)
    fols_ge6 = sorted(f for f, pl in by_fol.items() if len(pl) >= 6)

    # Part A: Lag-1..4 decay on folios with >= 6 paras (or >= 3 for Lag-1)
    decay = {}
    for dname, key in [("Left_18", "vp"), ("Top50_Stems", "v50"), ("Right_18", "vs")]:
        if key not in by_fol[fols_ge3[0]][0]:
            continue
        target_fols = fols_ge6 if len(fols_ge6) >= 3 else fols_ge3
        max_lag = 4 if len(fols_ge6) >= 3 else 2
        sims = []
        for f in target_fols:
            V = np.array([p[key] for p in by_fol[f]], dtype=float)
            M = V - V.mean(axis=0, keepdims=True)
            nm = np.linalg.norm(M, axis=1, keepdims=True)
            Mn = M / np.where(nm > 1e-12, nm, 1.0)
            sims.append(Mn @ Mn.T)

        lags_out = {}
        nets = []
        for k in range(1, max_lag + 1):
            def calc_k(ords):
                vals = []
                for S, o in zip(sims, ords):
                    m = len(o)
                    if m > k:
                        vals.extend(S[o[i], o[i + k]] for i in range(m - k))
                return float(np.mean(vals)) if vals else 0.0

            obs = calc_k([np.arange(len(S)) for S in sims])
            nulls = np.array([calc_k([rng.permutation(len(S)) for S in sims]) for _ in range(500)])
            mu_n = float(nulls.mean())
            sd_n = float(max(1e-12, nulls.std()))
            net = obs - mu_n
            nets.append(net)
            lags_out[f"lag_{k}"] = {"net": round(net, 4), "z": round(float((obs - mu_n) / sd_n), 2)}

        pos_k = [(k + 1, v) for k, v in enumerate(nets) if v > 0.005]
        if len(pos_k) >= 2:
            ks = np.array([x[0] for x in pos_k], dtype=float)
            ys = np.log(np.array([x[1] for x in pos_k], dtype=float))
            slope, _ = np.polyfit(ks, ys, 1)
            phi = float(min(0.99, max(0.05, math.exp(slope))))
            hl = float(-math.log(2.0) / math.log(phi)) if phi < 0.99 else 99.0
        else:
            phi, hl = 0.0, 0.0
        decay[dname] = {"n_folios": len(sims), "lags": lags_out, "phi": round(phi, 3), "half_life_paras": round(hl, 2)}

    # Part B: Exact Exp1032 vectorized 2,000-shuffle Top-50 individual stem BH-FDR (<0.05)
    dm_by_f = {}
    for f in fols_ge3:
        V = np.array([p["v50"] for p in by_fol[f]], dtype=float)
        dm_by_f[f] = V - V.mean(axis=0, keepdims=True)

    def lag1_cov_all(orders):
        num = np.zeros(50, dtype=float)
        den = 0
        for f in fols_ge3:
            M = dm_by_f[f][orders[f]]
            num += np.sum(M[:-1] * M[1:], axis=0)
            den += len(M) - 1
        return num / max(1, den)

    obs = lag1_cov_all({f: np.arange(len(dm_by_f[f])) for f in fols_ge3})
    nulls = np.empty((n_perm, 50), dtype=float)
    for t in range(n_perm):
        nulls[t] = lag1_cov_all({f: rng.permutation(len(dm_by_f[f])) for f in fols_ge3})
    n_mu = nulls.mean(axis=0)
    n_sd = np.where(nulls.std(axis=0) > 1e-12, nulls.std(axis=0), 1.0)
    zs = (obs - n_mu) / n_sd
    ps_ge = (np.sum(nulls >= obs[None, :], axis=0) + 1) / (n_perm + 1)
    qs = bh_fdr([float(p) for p in ps_ge])

    ranked = sorted(
        [{"stem": top50_names[i], "z": round(float(zs[i]), 2), "p": float(f"{ps_ge[i]:.3e}"), "q": float(f"{qs[i]:.3e}")} for i in range(50)],
        key=lambda r: -r["z"],
    )
    return {
        "n_folios_ge3": len(fols_ge3),
        "n_paras": sum(len(by_fol[f]) for f in fols_ge3),
        "lag_decay": decay,
        "top50_bhfdr_chaining": {
            "n_sig_p05": sum(1 for r in ranked if r["p"] < 0.05),
            "n_sig_bh_fdr_005": sum(1 for r in ranked if r["q"] < 0.05),
            "mean_z_all50": round(float(np.mean(zs)), 3),
            "top8_stems": ranked[:8],
        },
    }


def run_exp1036() -> dict:
    print("=== Exp1036 (Layer-4 Pivot): Cross-Section MS 408 vs Latin Lag-1..4 Decay & Top-50 BH-FDR Showdown ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    ms_sc = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        ms_sc[rem if rem else w] += 1
    ms_top50 = [st for st, _ in ms_sc.most_common(50)]
    ms_t50_idx = {st: i for i, st in enumerate(ms_top50)}

    sec_paras = defaultdict(lambda: defaultdict(list))
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        sec_key = f"{r.section}_{r.language}" if r.section == "H" else r.section
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["toks"]) >= 8:
                sec_paras[cur["sec"]][cur["folio"]].append(cur["toks"])
            cur = {"folio": r.folio, "sec": sec_key, "toks": []}
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            cur["toks"].append((p if p in p_idx else "", st, s if s in s_idx else ""))
    if cur is not None and len(cur["toks"]) >= 8:
        sec_paras[cur["sec"]][cur["folio"]].append(cur["toks"])

    all_res = {}
    for label, code in [("MS408_Stars", "S"), ("MS408_Balneo", "B"), ("MS408_Herbal_A", "H_A")]:
        by_fol = defaultdict(list)
        for f, plist in sec_paras[code].items():
            for toks in plist:
                vp, v50, vs = np.zeros(18), np.zeros(50), np.zeros(18)
                n = len(toks)
                for p, st, s in toks:
                    vp[p_idx[p]] += 1.0 / n
                    if st in ms_t50_idx:
                        v50[ms_t50_idx[st]] += 1.0 / n
                    vs[s_idx[s]] += 1.0 / n
                by_fol[f].append({"vp": vp, "v50": v50, "vs": vs})
        r = run_lag1_to_4_and_top50_bhfdr(by_fol, ms_top50, n_perm=2000, seed=42)
        all_res[label] = r
        t50 = r["top50_bhfdr_chaining"]
        print(
            f"  {label:24s}: Top50 BH-FDR={t50['n_sig_bh_fdr_005']:2d}/50 (p05={t50['n_sig_p05']:2d}, meanZ={t50['mean_z_all50']:+.2f}) | "
            f"phi(L/T50/R)={r['lag_decay']['Left_18']['phi']:.2f}/{r['lag_decay']['Top50_Stems']['phi']:.2f}/{r['lag_decay']['Right_18']['phi']:.2f}"
        )

    # Authentic Latin Corpora (BOTH 18x72x18 stripped AND raw words!)
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if re.match(r"^[a-z]+$", w)]
    med_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_ws = [w.lower() for w in med_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-z]+$", w.lower())]

    for cname, ws in [("Latin_Celsus", celsus_ws), ("Latin_Apicius", apicius_ws)]:
        # Stripped 18x72x18
        lr1, _, lr3, _ = extract_volvelle_108(ws, 18, 72, 18)
        lr1_s = sorted([p for p in lr1 if p], key=len, reverse=True)
        lr3_s = sorted([s for s in lr3 if s], key=len, reverse=True)
        lpl = sorted(list(lr1), key=lambda x: (x == "", x))
        lsl = sorted(list(lr3), key=lambda x: (x == "", x))
        lpi, lsi = {p: i for i, p in enumerate(lpl)}, {s: i for i, s in enumerate(lsl)}
        lsc = Counter()
        parsed = []
        for w in ws:
            p, rem, s = strip_with_rings(w, lr1_s, lr3_s)
            st = rem if rem else w
            lsc[st] += 1
            parsed.append((p if p in lpi else "", st, s if s in lsi else ""))
        lt50 = [st for st, _ in lsc.most_common(50)]
        lt50_i = {st: i for i, st in enumerate(lt50)}

        n_fols = min(25, len(parsed) // (12 * 35))
        by_fol = defaultdict(list)
        for fi in range(n_fols):
            for pi in range(12):
                chunk = parsed[(fi * 12 + pi) * 35:(fi * 12 + pi + 1) * 35]
                vp, v50, vs = np.zeros(18), np.zeros(50), np.zeros(18)
                for p, st, s in chunk:
                    vp[lpi[p]] += 1.0 / 35
                    if st in lt50_i:
                        v50[lt50_i[st]] += 1.0 / 35
                    vs[lsi[s]] += 1.0 / 35
                by_fol[f"pf{fi+1:02d}"].append({"vp": vp, "v50": v50, "vs": vs})
        r_str = run_lag1_to_4_and_top50_bhfdr(by_fol, lt50, n_perm=2000, seed=42)
        all_res[f"{cname}_Stripped"] = r_str
        t50 = r_str["top50_bhfdr_chaining"]
        print(
            f"  {cname+'_Stripped':24s}: Top50 BH-FDR={t50['n_sig_bh_fdr_005']:2d}/50 (p05={t50['n_sig_p05']:2d}, meanZ={t50['mean_z_all50']:+.2f}) | "
            f"phi(L/T50/R)={r_str['lag_decay']['Left_18']['phi']:.2f}/{r_str['lag_decay']['Top50_Stems']['phi']:.2f}/{r_str['lag_decay']['Right_18']['phi']:.2f} | "
            f"top3={[x['stem'] for x in t50['top8_stems'][:3]]}"
        )

        # Raw unstripped Top-50 words (content + function)
        rw_cnt = Counter(ws)
        rt50 = [w for w, _ in rw_cnt.most_common(50)]
        rt50_i = {w: i for i, w in enumerate(rt50)}
        by_fol_r = defaultdict(list)
        for fi in range(n_fols):
            for pi in range(12):
                chunk = ws[(fi * 12 + pi) * 35:(fi * 12 + pi + 1) * 35]
                v50 = np.zeros(50)
                for w in chunk:
                    if w in rt50_i:
                        v50[rt50_i[w]] += 1.0 / 35
                by_fol_r[f"pf{fi+1:02d}"].append({"v50": v50})
        r_raw = run_lag1_to_4_and_top50_bhfdr(by_fol_r, rt50, n_perm=2000, seed=42)
        all_res[f"{cname}_RawWords"] = r_raw
        t50r = r_raw["top50_bhfdr_chaining"]
        print(
            f"  {cname+'_RawWords':24s}: Top50 BH-FDR={t50r['n_sig_bh_fdr_005']:2d}/50 (p05={t50r['n_sig_p05']:2d}, meanZ={t50r['mean_z_all50']:+.2f}) | "
            f"phi(T50)={r_raw['lag_decay']['Top50_Stems']['phi']:.2f} | top3={[x['stem'] for x in t50r['top8_stems'][:3]]}"
        )

    out = {
        "experiment": "Exp1036",
        "title": "Cross-Section MS 408 vs Authentic Latin Recipes: Lag-1..4 AR(1) Half-Life & Top-50 BH-FDR Chaining Showdown",
        "results": all_res,
    }
    out_path = ROOT / "results/exp1036_cross_section_and_latin_lag1to4_phi_and_top50_bhfdr_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1036()
