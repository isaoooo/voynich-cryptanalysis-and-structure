#!/usr/bin/env python3
"""
Exp1046 (Layer-4 Pivot — MS 408 Stem Frequency-Band Update-Rule Showdown vs Authentic Latin):
In Exp1045, authentic Latin recipes (Celsus & Apicius) showed strong time-reversal asymmetry
(Skew3 z=+2.97..+5.79) and discrete topic-switch jumps (StepCV z=+2.26..+3.10, ExKurt z=+2.94,
Top10E z=+2.86) on CONTENT words (while Latin affixes stayed smooth), whereas MS 408 Stars
Affix-12 was a 100% symmetric continuous Gaussian AR(1) walk.

Here we test MS 408 STEMS across 4 distinct frequency bands (+ 33 Physical Anchors) in BOTH
Stars and Balneo, side-by-side with Latin Celsus & Apicius content/mid-frequency bands:
  1. Top12_Stems      (ranks 1..12, function/carrier-like high-frequency stems)
  2. Top50_Stems      (ranks 1..50, full core stem vocabulary — evaluated on ALL 50 dims AND Top-12)
  3. MidFreq_16_100   (ranks 16..100, excluding top-15 function-like carriers)
  4. Rare_51_200      (ranks 51..200, beyond Top-50 rare content candidates)
  5. Anchors_33       (Exp961 frozen 33 physical-anchor stems)
Each band is calibrated against its OWN 300x matched-length, matched-phi symmetric Gaussian AR(1)
+ multinomial token-sampling surrogate.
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
from exp1040_persistent_12affix_paragraph_update_rule_asymmetry_and_jump_vs_walk import compute_update_stats


def eval_band_vs_own_ar1(
    raw_blocks: list[tuple[np.ndarray, list[int]]],
    select_top_k: int | None = 12,
    n_sur: int = 300,
    seed: int = 42,
) -> dict:
    """
    Evaluate update-rule statistics (AsymFlip, Skew3, ExKurt, StepCV, Top10E) on a feature band
    against n_sur matched-length symmetric Gaussian AR(1) + multinomial surrogates.
    If select_top_k is None, uses ALL active columns (with >= 5 total occurrences); otherwise
    selects the top-k most Lag-1 persistent active columns.
    """
    rng = np.random.default_rng(seed)
    D_full = raw_blocks[0][0].shape[1]
    # Keep only columns with non-trivial support across blocks
    tot_counts = np.zeros(D_full)
    for V, lens in raw_blocks:
        tot_counts += (V * np.array(lens)[:, None]).sum(axis=0)
    active = np.where(tot_counts >= 5.0)[0]
    if len(active) < 3:
        return {"error": "insufficient_active_features", "n_active": int(len(active))}

    dm_full = [V[:, active] - V[:, active].mean(axis=0, keepdims=True) for V, _ in raw_blocks]
    cov1 = np.zeros(len(active))
    var0 = np.zeros(len(active))
    for M in dm_full:
        if len(M) >= 2:
            cov1 += np.sum(M[:-1] * M[1:], axis=0)
            var0 += np.sum(M * M, axis=0)
    ac1 = cov1 / np.where(var0 > 1e-12, var0, 1.0)

    if select_top_k is not None and len(active) > select_top_k:
        sel_local = np.argsort(-ac1)[:select_top_k]
    else:
        sel_local = np.arange(len(active))
    sel_cols = active[sel_local]
    phi_est = float(np.clip(np.mean(ac1[sel_local]) + 0.25, 0.20, 0.85))
    mean_ac1 = float(np.mean(ac1[sel_local]))

    dm_sel = [M[:, sel_local] for M in dm_full]
    obs = compute_update_stats(dm_sel)

    rev_asym = np.array([
        compute_update_stats([M[::-1] if rng.random() < 0.5 else M for M in dm_sel])["asym_frac"]
        for _ in range(1000)
    ])

    sig = 0.20
    sur = defaultdict(list)
    for _ in range(n_sur):
        s_dm = []
        for V, lens in raw_blocks:
            base = V[:, sel_cols].mean(axis=0)
            rem = max(0.01, 1.0 - float(base.sum()))
            p0 = np.concatenate([base + 1e-5, [rem]])
            p0 /= p0.sum()
            lp0 = np.log(p0)
            z = rng.normal(0, sig / math.sqrt(1 - phi_est ** 2), len(p0))
            Vs = np.zeros((len(lens), len(p0)))
            for i, plen in enumerate(lens):
                z = phi_est * z + rng.normal(0, sig, len(p0))
                e = lp0 + z
                e -= e.max()
                pp = np.exp(e)
                pp /= pp.sum()
                Vs[i] = rng.multinomial(plen, pp) / plen
            Vsel = Vs[:, :-1]
            s_dm.append(Vsel - Vsel.mean(axis=0, keepdims=True))
        st = compute_update_stats(s_dm)
        for k in ("asym_frac", "mean_abs_skew3", "mean_ex_kurt", "step_norm_cv", "top10_jump_energy"):
            sur[k].append(st[k])

    def zp(v, arr):
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0 or not np.isfinite(v):
            return {"obs": 0.0, "null": 0.0, "z": 0.0, "p_ge": 1.0, "p_2s": 1.0}
        mu, sd = float(arr.mean()), float(max(1e-12, arr.std()))
        z = (v - mu) / sd
        p_ge = (np.sum(arr >= v) + 1) / (len(arr) + 1)
        p_2s = (np.sum(np.abs(arr - mu) >= abs(v - mu)) + 1) / (len(arr) + 1)
        return {
            "obs": round(float(v), 4),
            "null": round(mu, 4),
            "z": round(float(z), 2),
            "p_ge": float(f"{p_ge:.3e}"),
            "p_2s": float(f"{p_2s:.3e}"),
        }

    return {
        "n_blocks": len(raw_blocks),
        "n_paras": sum(len(l) for _, l in raw_blocks),
        "n_features_used": int(len(sel_cols)),
        "mean_ac1": round(mean_ac1, 4),
        "phi_surrogate": round(phi_est, 3),
        "asym_vs_flip": zp(obs["asym_frac"], rev_asym),
        "skew3_vs_ar1": zp(obs["mean_abs_skew3"], sur["mean_abs_skew3"]),
        "ex_kurt_vs_ar1": zp(obs["mean_ex_kurt"], sur["mean_ex_kurt"]),
        "step_cv_vs_ar1": zp(obs["step_norm_cv"], sur["step_norm_cv"]),
        "top10_jump_vs_ar1": zp(obs["top10_jump_energy"], sur["top10_jump_energy"]),
    }


def run_exp1046() -> dict:
    print("=== Exp1046 (Layer-4 Pivot): MS 408 Stem Frequency-Band Update-Rule Showdown vs Latin ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Load frozen 33 physical anchor stems from Exp961
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    anchors33 = sorted({a["stem"] for a in r961["anchors"]})

    # Parse paragraphs of stems for Stars (S) and Balneo (B)
    sec_fols = defaultdict(lambda: defaultdict(list))
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section not in ("S", "B"):
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["stems"]) >= 8:
                sec_fols[cur["sec"]][cur["folio"]].append(cur["stems"])
            cur = {"folio": r.folio, "sec": r.section, "stems": []}
        for w in ws:
            _, rem, _ = strip_with_rings(w, r1_s, r3_s)
            cur["stems"].append(rem if rem else w)
    if cur is not None and len(cur["stems"]) >= 8:
        sec_fols[cur["sec"]][cur["folio"]].append(cur["stems"])

    # Global stem frequency ranking across all MS 408 prose
    all_stems = []
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        all_stems.append(rem if rem else w)
    global_ranked = [st for st, _ in Counter(all_stems).most_common(300)]

    ms_bands = {
        "Top12_Stems": (global_ranked[:12], None),
        "Top50_Stems_Full": (global_ranked[:50], None),
        "MidFreq_16_100": (global_ranked[15:100], 12),
        "Rare_51_200": (global_ranked[50:200], 12),
        "Anchors_33": (anchors33, None),
    }

    def build_ms_stem_blocks(sec: str, concat_rv: bool, vocab: list[str]) -> list[tuple[np.ndarray, list[int]]]:
        v_idx = {w: i for i, w in enumerate(vocab)}
        blocks = []
        if concat_rv:
            lnums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in sec_fols[sec] if int(re.search(r"(\d+)", f).group(1)) >= 103})
            for ln in lnums:
                fr, fv = f"f{ln}r", f"f{ln}v"
                if fr in sec_fols[sec] and fv in sec_fols[sec]:
                    pl = sec_fols[sec][fr] + sec_fols[sec][fv]
                    V = np.zeros((len(pl), len(vocab)))
                    lens = [len(x) for x in pl]
                    for i, st_list in enumerate(pl):
                        for st in st_list:
                            if st in v_idx:
                                V[i, v_idx[st]] += 1.0 / len(st_list)
                    blocks.append((V, lens))
        else:
            for f, pl in sorted(sec_fols[sec].items()):
                if len(pl) < 4:
                    continue
                V = np.zeros((len(pl), len(vocab)))
                lens = [len(x) for x in pl]
                for i, st_list in enumerate(pl):
                    for st in st_list:
                        if st in v_idx:
                            V[i, v_idx[st]] += 1.0 / len(st_list)
                blocks.append((V, lens))
        return blocks

    # Get Stars leaf/para length templates for Latin controls
    stars_lens_templates = [lens for _, lens in build_ms_stem_blocks("S", True, global_ranked[:12])]

    # Latin positive controls (Top50_Full, MidFreq_16_100, Rare_51_200 on len>=4 words)
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if re.match(r"^[a-z]+$", w)]
    med_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_ws = [w.lower() for w in med_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-z]+$", w.lower())]

    def build_latin_band_blocks(ws: list[str], lo: int, hi: int) -> list[tuple[np.ndarray, list[int]]]:
        ranked = [w for w, _ in Counter(w for w in ws if len(w) >= 4).most_common(300)]
        vocab = ranked[lo:hi]
        v_idx = {w: i for i, w in enumerate(vocab)}
        blocks, pos = [], 0
        for tlens in stars_lens_templates:
            if pos + sum(tlens) > len(ws):
                break
            V = np.zeros((len(tlens), len(vocab)))
            for i, plen in enumerate(tlens):
                for w in ws[pos:pos + plen]:
                    if w in v_idx:
                        V[i, v_idx[w]] += 1.0 / plen
                pos += plen
            blocks.append((V, tlens))
        return blocks

    results = {}
    for sec_name, sec_code, concat_rv in [("Stars", "S", True), ("Balneo", "B", False)]:
        for bname, (vocab, topk) in ms_bands.items():
            key = f"MS408_{sec_name}_{bname}"
            blks = build_ms_stem_blocks(sec_code, concat_rv, vocab)
            r = eval_band_vs_own_ar1(blks, select_top_k=topk, n_sur=300, seed=42)
            results[key] = r
            if "error" not in r:
                print(
                    f"  {key:28s} (D={r['n_features_used']:2d}, ac1={r['mean_ac1']:+.3f}): "
                    f"Skew3 z={r['skew3_vs_ar1']['z']:+.2f} | ExKurt z={r['ex_kurt_vs_ar1']['z']:+.2f} | "
                    f"StepCV z={r['step_cv_vs_ar1']['z']:+.2f} | Top10E z={r['top10_jump_vs_ar1']['z']:+.2f} "
                    f"(p_cv={r['step_cv_vs_ar1']['p_ge']:.2e})"
                )
            else:
                print(f"  {key:28s}: {r}")

    for cname, ws in [("Latin_Celsus", celsus_ws), ("Latin_Apicius", apicius_ws)]:
        for bname, lo, hi, topk in [
            ("Top50_Full", 0, 50, None),
            ("MidFreq_16_100", 15, 100, 12),
            ("Rare_51_200", 50, 200, 12),
        ]:
            key = f"{cname}_{bname}"
            blks = build_latin_band_blocks(ws, lo, hi)
            r = eval_band_vs_own_ar1(blks, select_top_k=topk, n_sur=300, seed=42)
            results[key] = r
            if "error" not in r:
                print(
                    f"  {key:28s} (D={r['n_features_used']:2d}, ac1={r['mean_ac1']:+.3f}): "
                    f"Skew3 z={r['skew3_vs_ar1']['z']:+.2f} | ExKurt z={r['ex_kurt_vs_ar1']['z']:+.2f} | "
                    f"StepCV z={r['step_cv_vs_ar1']['z']:+.2f} | Top10E z={r['top10_jump_vs_ar1']['z']:+.2f} "
                    f"(p_cv={r['step_cv_vs_ar1']['p_ge']:.2e})"
                )

    out = {
        "experiment": "Exp1046",
        "title": "MS 408 Stem Frequency-Band Update-Rule Showdown (Top12, Top50, MidFreq 16-100, Rare 51-200, 33 Anchors) vs Authentic Latin",
        "systems": results,
    }
    out_path = ROOT / "results/exp1046_ms408_stem_frequency_band_update_rule_showdown_vs_latin.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1046()
