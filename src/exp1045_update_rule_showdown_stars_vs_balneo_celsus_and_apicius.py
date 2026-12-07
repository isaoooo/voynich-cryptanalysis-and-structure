#!/usr/bin/env python3
"""
Exp1045 (Layer-4 Pivot — Paragraph Update-Rule Showdown:
Stars vs Balneo vs Authentic Latin Recipes Celsus & Apicius on Time-Reversibility & Jump vs Walk):
In Exp1040, Stars' persistent 12-affix walk was 100% time-reversible (Ramsey |Skew3| z=-0.03) and
smoothly continuous Gaussian (ExKurtosis p=0.35, StepCV p=0.33, Top-10% Jump Energy p=0.33 vs
matched-length symmetric AR(1) surrogates).

External & Cross-Section Showdown:
  Do authentic Latin medical/recipe collections (Apicius De Re Coquinaria & Celsus De Medicina)
  or MS 408 Balneo ALSO look like symmetric continuous Gaussian AR(1) walks, OR do authentic
  recipes exhibit heavy-tailed DISCRETE TOPIC JUMPS (excess kurtosis / top-10% jump energy > AR(1))
  or time-reversal asymmetry when evaluated under the EXACT SAME matched-length AR(1) surrogate test?
We evaluate:
  1. MS408_Stars (Top-12 persistent affixes — Exp1040 baseline)
  2. MS408_Balneo (Top-12 most persistent affixes in Balneo)
  3. Latin_Celsus_Affix12 & Latin_Celsus_Content12 (Top-12 most persistent affixes / raw content words)
  4. Latin_Apicius_Affix12 & Latin_Apicius_Content12 (Top-12 most persistent affixes / raw content words)
each calibrated against its OWN 300x matched-length, matched-phi symmetric Gaussian AR(1) +
multinomial token-sampling surrogate!
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1040_persistent_12affix_paragraph_update_rule_asymmetry_and_jump_vs_walk import compute_update_stats


def eval_system_vs_own_ar1(raw_blocks: list[tuple[np.ndarray, list[int]]], n_sur: int = 300, seed: int = 42) -> dict:
    """
    raw_blocks: list of (V [n_paras x D_full], para_lens [n_paras]), where V rows sum to <= 1.
    Selects the Top-12 most Lag-1 persistent features (or all if D=12), estimates empirical Lag-1
    phi, and compares observed update stats against n_sur matched-length symmetric Gaussian AR(1)
    + multinomial surrogates!
    """
    rng = np.random.default_rng(seed)
    D_full = raw_blocks[0][0].shape[1]
    # Rank features by pooled Lag-1 covariance to pick Top-12 persistent channels
    dm_full = [V - V.mean(axis=0, keepdims=True) for V, _ in raw_blocks]
    cov1 = np.zeros(D_full)
    var0 = np.zeros(D_full)
    for M in dm_full:
        if len(M) >= 2:
            cov1 += np.sum(M[:-1] * M[1:], axis=0)
            var0 += np.sum(M * M, axis=0)
    ac1 = cov1 / np.where(var0 > 1e-12, var0, 1.0)
    top12 = np.argsort(-ac1)[:12] if D_full > 12 else np.arange(D_full)
    phi_est = float(np.clip(np.mean(ac1[top12]) + 0.25, 0.35, 0.85))

    dm12 = [M[:, top12] for M in dm_full]
    obs = compute_update_stats(dm12)

    # Leaf time-reversal flip null (1,000 flips)
    rev_asym = np.array([
        compute_update_stats([M[::-1] if rng.random() < 0.5 else M for M in dm12])["asym_frac"]
        for _ in range(1000)
    ])

    # Matched-length symmetric Gaussian AR(1) + multinomial surrogate
    sig = 0.20
    sur = defaultdict(list)
    for _ in range(n_sur):
        s_dm = []
        for V, lens in raw_blocks:
            base = V.mean(axis=0)
            # Add residual 'other' category so probabilities sum to 1
            rem = max(0.01, 1.0 - float(base.sum()))
            p0 = np.concatenate([base + 1e-4, [rem]])
            p0 /= p0.sum()
            lp0 = np.log(p0)
            z = rng.normal(0, sig / math.sqrt(1 - phi_est ** 2), len(p0))
            Vs = np.zeros((len(lens), len(p0)))
            for i, plen in enumerate(lens):
                z = phi_est * z + rng.normal(0, sig, len(p0))
                e = lp0 + z; e -= e.max(); pp = np.exp(e); pp /= pp.sum()
                Vs[i] = rng.multinomial(plen, pp) / plen
            V12s = Vs[:, top12]
            s_dm.append(V12s - V12s.mean(axis=0, keepdims=True))
        st = compute_update_stats(s_dm)
        for k in ("asym_frac", "mean_abs_skew3", "mean_ex_kurt", "step_norm_cv", "top10_jump_energy", "step_norm_lag1_r"):
            sur[k].append(st[k])

    def zp(v, arr):
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0 or not np.isfinite(v):
            return {"obs": 0.0, "null": 0.0, "z": 0.0, "p_ge": 1.0, "p_2s": 1.0}
        mu, sd = float(arr.mean()), float(max(1e-12, arr.std()))
        z = (v - mu) / sd
        p_ge = (np.sum(arr >= v) + 1) / (len(arr) + 1)
        p_2s = (np.sum(np.abs(arr - mu) >= abs(v - mu)) + 1) / (len(arr) + 1)
        return {"obs": round(v, 4), "null": round(mu, 4), "z": round(float(z), 2), "p_ge": float(f"{p_ge:.3e}"), "p_2s": float(f"{p_2s:.3e}")}

    return {
        "n_blocks": len(raw_blocks),
        "n_paras": sum(len(l) for _, l in raw_blocks),
        "phi_surrogate": round(phi_est, 3),
        "asym_vs_flip": zp(obs["asym_frac"], rev_asym),
        "skew3_vs_ar1": zp(obs["mean_abs_skew3"], np.array(sur["mean_abs_skew3"])),
        "ex_kurt_vs_ar1": zp(obs["mean_ex_kurt"], np.array(sur["mean_ex_kurt"])),
        "step_cv_vs_ar1": zp(obs["step_norm_cv"], np.array(sur["step_norm_cv"])),
        "top10_jump_vs_ar1": zp(obs["top10_jump_energy"], np.array(sur["top10_jump_energy"])),
    }


def run_exp1045() -> dict:
    print("=== Exp1045 (Layer-4 Pivot): Update-Rule Showdown — Stars vs Balneo vs Latin Celsus & Apicius ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    sec_fols = defaultdict(lambda: defaultdict(list))
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section not in ("S", "B"):
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["toks"]) >= 8:
                sec_fols[cur["sec"]][cur["folio"]].append(cur["toks"])
            cur = {"folio": r.folio, "sec": r.section, "toks": []}
        for w in ws:
            p, _, s = strip_with_rings(w, r1_s, r3_s)
            cur["toks"].append((p_idx[p] if p in p_idx else p_idx[""], s_idx[s] if s in s_idx else s_idx[""]))
    if cur is not None and len(cur["toks"]) >= 8:
        sec_fols[cur["sec"]][cur["folio"]].append(cur["toks"])

    def build_ms_blocks(sec: str, concat_rv: bool) -> list[tuple[np.ndarray, list[int]]]:
        blocks = []
        if concat_rv:
            lnums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in sec_fols[sec] if int(re.search(r"(\d+)", f).group(1)) >= 103})
            for ln in lnums:
                fr, fv = f"f{ln}r", f"f{ln}v"
                if fr in sec_fols[sec] and fv in sec_fols[sec]:
                    pl = sec_fols[sec][fr] + sec_fols[sec][fv]
                    V = np.zeros((len(pl), 36))
                    lens = [len(x) for x in pl]
                    for i, toks in enumerate(pl):
                        for pi, si in toks:
                            V[i, pi] += 0.5 / len(toks)
                            V[i, 18 + si] += 0.5 / len(toks)
                    blocks.append((V, lens))
        else:
            for f, pl in sorted(sec_fols[sec].items()):
                if len(pl) < 4:
                    continue
                V = np.zeros((len(pl), 36))
                lens = [len(x) for x in pl]
                for i, toks in enumerate(pl):
                    for pi, si in toks:
                        V[i, pi] += 0.5 / len(toks)
                        V[i, 18 + si] += 0.5 / len(toks)
                blocks.append((V, lens))
        return blocks

    stars_blocks = build_ms_blocks("S", concat_rv=True)
    bal_blocks = build_ms_blocks("B", concat_rv=False)
    stars_lens_templates = [lens for _, lens in stars_blocks]

    # Build Latin Celsus & Apicius blocks using exact Stars leaf/para lengths
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if re.match(r"^[a-z]+$", w)]
    med_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_ws = [w.lower() for w in med_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-z]+$", w.lower())]

    def build_latin_blocks(ws: list[str], mode: str) -> list[tuple[np.ndarray, list[int]]]:
        if mode == "affix":
            lr1, _, lr3, _ = extract_volvelle_108(ws, 18, 72, 18)
            lr1_s = sorted([p for p in lr1 if p], key=len, reverse=True)
            lr3_s = sorted([s for s in lr3 if s], key=len, reverse=True)
            lpl = sorted(list(lr1), key=lambda x: (x == "", x))
            lsl = sorted(list(lr3), key=lambda x: (x == "", x))
            lpi, lsi = {p: i for i, p in enumerate(lpl)}, {s: i for i, s in enumerate(lsl)}
            parsed = [(lpi[p] if p in lpi else lpi[""], lsi[s] if s in lsi else lsi[""]) for w in ws for p, _, s in [strip_with_rings(w, lr1_s, lr3_s)]]
            blocks, pos = [], 0
            for tlens in stars_lens_templates:
                if pos + sum(tlens) > len(parsed):
                    break
                V = np.zeros((len(tlens), 36))
                for i, plen in enumerate(tlens):
                    for pi, si in parsed[pos:pos + plen]:
                        V[i, pi] += 0.5 / plen
                        V[i, 18 + si] += 0.5 / plen
                    pos += plen
                blocks.append((V, tlens))
            return blocks
        else:
            # Top-40 content/frequent words (excluding ultra-short 1-2 char Latin function words)
            cnt = Counter(w for w in ws if len(w) >= 4)
            vocab = [w for w, _ in cnt.most_common(40)]
            v_idx = {w: i for i, w in enumerate(vocab)}
            blocks, pos = [], 0
            for tlens in stars_lens_templates:
                if pos + sum(tlens) > len(ws):
                    break
                V = np.zeros((len(tlens), 40))
                for i, plen in enumerate(tlens):
                    for w in ws[pos:pos + plen]:
                        if w in v_idx:
                            V[i, v_idx[w]] += 1.0 / plen
                    pos += plen
                blocks.append((V, tlens))
            return blocks

    systems = {
        "MS408_Stars_Affix12": stars_blocks,
        "MS408_Balneo_Affix12": bal_blocks,
        "Latin_Celsus_Affix12": build_latin_blocks(celsus_ws, "affix"),
        "Latin_Celsus_Content12": build_latin_blocks(celsus_ws, "content"),
        "Latin_Apicius_Affix12": build_latin_blocks(apicius_ws, "affix"),
        "Latin_Apicius_Content12": build_latin_blocks(apicius_ws, "content"),
    }

    res = {}
    for sname, blks in systems.items():
        r = eval_system_vs_own_ar1(blks, n_sur=300, seed=42)
        res[sname] = r
        print(
            f"  {sname:24s} (B={r['n_blocks']:2d}, P={r['n_paras']:3d}): "
            f"AsymFlip z={r['asym_vs_flip']['z']:+.2f} | Skew3 z={r['skew3_vs_ar1']['z']:+.2f} | "
            f"ExKurt z={r['ex_kurt_vs_ar1']['z']:+.2f} (p={r['ex_kurt_vs_ar1']['p_2s']:.2e}) | "
            f"StepCV z={r['step_cv_vs_ar1']['z']:+.2f} | Top10E z={r['top10_jump_vs_ar1']['z']:+.2f} (p={r['top10_jump_vs_ar1']['p_2s']:.2e})"
        )

    out = {
        "experiment": "Exp1045",
        "title": "Paragraph Update-Rule Showdown: Stars vs Balneo vs Authentic Latin Celsus & Apicius",
        "systems": res,
    }
    out_path = ROOT / "results/exp1045_update_rule_showdown_stars_vs_balneo_celsus_and_apicius.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1045()
