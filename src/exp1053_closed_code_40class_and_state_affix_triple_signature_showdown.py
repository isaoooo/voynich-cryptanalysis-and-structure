#!/usr/bin/env python3
"""
Exp1053 (Layer-4 Pivot — Testing the Triple Signature of MS 408 Stars:
40-Class Many-to-One Closed-Code Stems + Latin Grammatical Affixes vs State-Affix Code):
In Exp1036, Exp1037, Exp1046, and Exp1049, MS 408 Stars exhibited a sharp TRIPLE signature:
  S1 (Weak Stem Chaining):       Top-50 individual stem Lag-1 meanZ ~ +0.17 (vs Latin +0.51..+0.78)
  S2 (Strong Affix AR(1) 9-10x): Individual affix Lag-1 meanZ ~ +1.58..+1.77 (9-10x stems!)
  S3 (Zero Discrete Jumps):      Both stems AND affixes are 100% NULL on Skew3/ExKurt/StepCV

Here we test 4 Latin-derived encoding models on BOTH Celsus and Apicius (matched to Stars'
exact leaf & paragraph lengths), side-by-side with Real MS 408 Stars:
  M0_Raw_Latin:                   Uncompressed Latin stems + Latin affixes
  M1_RandHash40_LatinAffix:       40-class RandHash many-to-one stems + Latin grammatical affixes
  M2_Semantic40_LatinAffix:       40-class Semantic SVD/KMeans stems + Latin grammatical affixes
  M3_RandHash40_StateAffix:       40-class RandHash stems + STATE-AFFIX dial (local Latin topic
                                  state encoded onto 18 prefixes + 18 suffixes!)
  M4_Semantic40_StateAffix:       40-class Semantic stems + STATE-AFFIX dial
Directly checks:
  (1) Does 40-class compression shrink Latin stem meanZ (+0.51..+0.78) to ~+0.17 or to ~0.00?
  (2) Does keeping Latin grammatical affixes fail S2 (Affix >> Stem), while encoding local topic
      state onto the Affix dial simultaneously reproduces ALL THREE (S1 + S2 + S3)?
Zero historical plaintext words are claimed.
"""
import json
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
from exp1046_ms408_stem_frequency_band_update_rule_showdown_vs_latin import eval_band_vs_own_ar1
from exp1049_external_cipher_closed_code_verse_and_self_citation_jump_showdown import (
    build_semantic_40class_map,
    build_random_hash_40class_map,
)


def per_feature_lag1_meanz(raw_blocks: list[tuple[np.ndarray, list[int]]], n_perm: int = 500, seed: int = 42) -> dict:
    """
    Exact Exp1032/1036/1037 per-feature within-leaf Lag-1 autocorrelation z-score across
    all active features (total count >= 5), calibrated by n_perm within-leaf paragraph shuffles!
    """
    rng = np.random.default_rng(seed)
    D = raw_blocks[0][0].shape[1]
    tot = np.zeros(D)
    for V, lens in raw_blocks:
        tot += (V * np.array(lens)[:, None]).sum(axis=0)
    active = np.where(tot >= 5.0)[0]
    if len(active) == 0:
        return {"n_active": 0, "mean_z": 0.0, "n_bh_fdr_005": 0}

    dm = [V[:, active] - V[:, active].mean(axis=0, keepdims=True) for V, _ in raw_blocks]

    def lag1_vec(mats):
        cov = np.zeros(len(active))
        var = np.zeros(len(active))
        for M in mats:
            if len(M) >= 2:
                cov += np.sum(M[:-1] * M[1:], axis=0)
                var += np.sum(M * M, axis=0)
        return cov / np.where(var > 1e-12, var, 1.0)

    obs = lag1_vec(dm)
    nulls = np.zeros((n_perm, len(active)))
    for t in range(n_perm):
        shuf = [M[rng.permutation(len(M))] for M in dm]
        nulls[t] = lag1_vec(shuf)
    mu = nulls.mean(axis=0)
    sd = np.maximum(1e-12, nulls.std(axis=0))
    zs = (obs - mu) / sd
    pvals = (np.sum(nulls >= obs[None, :], axis=0) + 1) / (n_perm + 1)
    # BH-FDR < 0.05
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.zeros(m)
    prev = 1.0
    for rk_rev, idx in enumerate(order[::-1]):
        rk = m - rk_rev
        val = min(prev, pvals[idx] * m / rk)
        q[idx] = val
        prev = val
    return {
        "n_active": int(len(active)),
        "mean_z": round(float(zs.mean()), 3),
        "median_z": round(float(np.median(zs)), 3),
        "n_bh_fdr_005": int(np.sum(q < 0.05)),
        "max_z": round(float(zs.max()), 2),
    }


def build_state_affix_blocks(
    ws: list[str],
    stars_lens_templates: list[list[int]],
    seed: int = 42,
) -> list[tuple[np.ndarray, list[int]]]:
    """
    Encode the local Latin document/paragraph topic state (low-rank SVD projection of each
    paragraph's full content vocabulary) onto a 36-slot Affix dial (18 left + 18 right) via
    smooth softmax token sampling, simulating a 'State-Affix Code' where local topic/register
    state is carried by affixes rather than raw stems!
    """
    rng = np.random.default_rng(seed)
    # First slice into paragraphs
    paras_raw = []
    block_sizes = []
    pos = 0
    for tl in stars_lens_templates:
        if pos + sum(tl) > len(ws):
            break
        block_sizes.append(tl)
        for n in tl:
            paras_raw.append(ws[pos:pos + n])
            pos += n
    # Build content TF-IDF matrix across all paragraphs (top 200 len>=4 words)
    cnt = Counter(w for p in paras_raw for w in p if len(w) >= 4)
    vocab = [w for w, _ in cnt.most_common(200)]
    v_idx = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(paras_raw), len(vocab)))
    for i, p in enumerate(paras_raw):
        for w in p:
            if w in v_idx:
                X[i, v_idx[w]] += 1.0 / len(p)
    X_dm = X - X.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(X_dm, full_matrices=False)
    k_lat = min(6, U.shape[1])
    Z = U[:, :k_lat] * S[:k_lat]
    # Standardize latent topic coordinates
    Z = Z / np.where(Z.std(axis=0, keepdims=True) > 1e-12, Z.std(axis=0, keepdims=True), 1.0)
    # Random fixed projection from 6D topic state -> 18 left + 18 right affix logits
    W_L = rng.normal(0, 0.35, size=(k_lat, 18))
    W_R = rng.normal(0, 0.35, size=(k_lat, 18))

    blocks = []
    p_cursor = 0
    for tl in block_sizes:
        V = np.zeros((len(tl), 36))
        for i, plen in enumerate(tl):
            z = Z[p_cursor]
            p_cursor += 1
            l_log = z @ W_L
            l_log -= l_log.max()
            pL = np.exp(l_log)
            pL /= pL.sum()
            r_log = z @ W_R
            r_log -= r_log.max()
            pR = np.exp(r_log)
            pR /= pR.sum()
            cL = rng.multinomial(plen, pL) / plen
            cR = rng.multinomial(plen, pR) / plen
            V[i, :18] = 0.5 * cL
            V[i, 18:] = 0.5 * cR
        blocks.append((V, tl))
    return blocks


def eval_system(name: str, stem_blks, affix_blks) -> dict:
    st_z = per_feature_lag1_meanz(stem_blks, n_perm=500, seed=42)
    af_z = per_feature_lag1_meanz(affix_blks, n_perm=500, seed=42)
    st_j = eval_band_vs_own_ar1(stem_blks, select_top_k=12, n_sur=200, seed=42)
    af_j = eval_band_vs_own_ar1(affix_blks, select_top_k=12, n_sur=200, seed=42)
    ratio = round(af_z["mean_z"] / max(0.05, st_z["mean_z"]), 2) if st_z["mean_z"] > 0 else None
    print(
        f"  {name:34s} | StemZ={st_z['mean_z']:+.3f} (BH={st_z['n_bh_fdr_005']:2d}) | "
        f"AffixZ={af_z['mean_z']:+.3f} (BH={af_z['n_bh_fdr_005']:2d}, Af/St={ratio}) | "
        f"StJump(Sk/CV)={st_j['skew3_vs_ar1']['z']:+.2f}/{st_j['step_cv_vs_ar1']['z']:+.2f} | "
        f"AfJump(Sk/CV)={af_j['skew3_vs_ar1']['z']:+.2f}/{af_j['step_cv_vs_ar1']['z']:+.2f}"
    )
    return {
        "stem_chaining": st_z,
        "affix_chaining": af_z,
        "affix_over_stem_z_ratio": ratio,
        "stem_jump_test": {
            "skew3_z": st_j["skew3_vs_ar1"]["z"],
            "ex_kurt_z": st_j["ex_kurt_vs_ar1"]["z"],
            "step_cv_z": st_j["step_cv_vs_ar1"]["z"],
            "p_sk": st_j["skew3_vs_ar1"]["p_2s"],
            "p_cv": st_j["step_cv_vs_ar1"]["p_2s"],
        },
        "affix_jump_test": {
            "skew3_z": af_j["skew3_vs_ar1"]["z"],
            "ex_kurt_z": af_j["ex_kurt_vs_ar1"]["z"],
            "step_cv_z": af_j["step_cv_vs_ar1"]["z"],
            "p_sk": af_j["skew3_vs_ar1"]["p_2s"],
            "p_cv": af_j["step_cv_vs_ar1"]["p_2s"],
        },
    }


def run_exp1053() -> dict:
    print("=== Exp1053 (Layer-4 Pivot): 40-Class Closed-Code Stems + Latin Affix vs State-Affix Showdown ===")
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

    # Build Real MS 408 Stars stem & affix blocks (11 full leaves)
    fol_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["ws"]) >= 8:
                fol_paras[cur["folio"]].append(cur["ws"])
            cur = {"folio": r.folio, "ws": []}
        cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        fol_paras[cur["folio"]].append(cur["ws"])

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in fol_paras if int(re.search(r"(\d+)", f).group(1)) >= 103})
    ms_stem_blks, ms_affix_blks, stars_lens_templates = [], [], []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr not in fol_paras or fv not in fol_paras:
            continue
        pl = fol_paras[fr] + fol_paras[fv]
        lens = [len(x) for x in pl]
        stars_lens_templates.append(lens)
        Vs = np.zeros((len(pl), 50))
        Va = np.zeros((len(pl), 36))
        for i, ws in enumerate(pl):
            for w in ws:
                p, rem, s = strip_with_rings(w, r1_s, r3_s)
                st = rem if rem else w
                if st in t50_idx:
                    Vs[i, t50_idx[st]] += 1.0 / len(ws)
                Va[i, p_idx[p] if p in p_idx else p_idx[""]] += 0.5 / len(ws)
                Va[i, 18 + (s_idx[s] if s in s_idx else s_idx[""])] += 0.5 / len(ws)
        ms_stem_blks.append((Vs, lens))
        ms_affix_blks.append((Va, lens))

    results = {}
    results["MS408_Stars_Real"] = eval_system("MS408_Stars_Real", ms_stem_blks, ms_affix_blks)

    # Load Latin Celsus & Apicius
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if re.match(r"^[a-z]+$", w)]
    med_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_ws = [w.lower() for w in med_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-z]+$", w.lower())]

    for cname, ws in [("Celsus", celsus_ws), ("Apicius", apicius_ws)]:
        # Raw Latin stems & affixes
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

        raw_st_blks, lat_af_blks = [], []
        pos = 0
        for tl in stars_lens_templates:
            if pos + sum(tl) > len(ws):
                break
            Vs = np.zeros((len(tl), 50))
            Va = np.zeros((len(tl), 36))
            for i, plen in enumerate(tl):
                for w in ws[pos:pos + plen]:
                    p, rem, s = strip_with_rings(w, lr1_s, lr3_s)
                    st = rem if rem else w
                    if st in lt50:
                        Vs[i, lt50[st]] += 1.0 / plen
                    Va[i, lpi[p] if p in lpi else lpi[""]] += 0.5 / plen
                    Va[i, 18 + (lsi[s] if s in lsi else lsi[""])] += 0.5 / plen
                pos += plen
            raw_st_blks.append((Vs, tl))
            lat_af_blks.append((Va, tl))

        # 40-class RandHash & Semantic stem blocks
        rnd40 = build_random_hash_40class_map(ws, k=40, seed=123)
        sem40 = build_semantic_40class_map(ws, k=40, seed=42)

        def build_c40(cmap):
            blks, p0 = [], 0
            for tl in stars_lens_templates:
                if p0 + sum(tl) > len(ws):
                    break
                V = np.zeros((len(tl), 40))
                for i, plen in enumerate(tl):
                    for w in ws[p0:p0 + plen]:
                        if w in cmap:
                            V[i, cmap[w]] += 1.0 / plen
                    p0 += plen
                blks.append((V, tl))
            return blks

        rnd_st_blks = build_c40(rnd40)
        sem_st_blks = build_c40(sem40)
        state_af_blks = build_state_affix_blocks(ws, stars_lens_templates, seed=42)

        results[f"{cname}_M0_RawLatin"] = eval_system(f"{cname}_M0_RawLatin", raw_st_blks, lat_af_blks)
        results[f"{cname}_M1_RandHash40_LatAffix"] = eval_system(f"{cname}_M1_RandHash40_LatAffix", rnd_st_blks, lat_af_blks)
        results[f"{cname}_M2_Semantic40_LatAffix"] = eval_system(f"{cname}_M2_Semantic40_LatAffix", sem_st_blks, lat_af_blks)
        results[f"{cname}_M3_RandHash40_StateAffix"] = eval_system(f"{cname}_M3_RandHash40_StateAffix", rnd_st_blks, state_af_blks)
        results[f"{cname}_M4_Semantic40_StateAffix"] = eval_system(f"{cname}_M4_Semantic40_StateAffix", sem_st_blks, state_af_blks)

    out = {
        "experiment": "Exp1053",
        "title": "40-Class Many-to-One Closed-Code Stems + Latin Affixes vs State-Affix Code Showdown Against MS 408 Stars",
        "systems": results,
    }
    out_path = ROOT / "results/exp1053_closed_code_40class_and_state_affix_triple_signature_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1053()
