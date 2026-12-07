#!/usr/bin/env python3
"""
Exp1028 (Layer-4 Pivot — Cross-Section & Authentic Latin Recipe 3-Dial Paragraph Chaining Benchmark):
In Exp1025, Stars' 292 paragraphs showed strong adjacent-paragraph (Lag-1) chaining strictly on the
TWO AFFIX DIALS (Left-18 Prefix z=+5.11, Right-18 Suffix demeaned z=+4.70, p=2.0e-4) while
Center-6 Stem Class was 100% independent NULL (z=-1.14, p=0.256).

Research Question:
  1. Does this exact "Affix-Chaining / Stem-Independent" signature hold across OTHER multi-paragraph
     MS 408 sections (Balneo, Herbal-A, Herbal-B)?
  2. In authentic medieval/classical Latin medical & recipe prose (Celsus De Medicina & Apicius
     De Re Coquinaria) decomposed with the EXACT SAME language-agnostic 18x72x18 volvelle stripper
     and sliced into matched 25 pseudo-folios x 12 paragraphs x 35 tokens, which dial chains
     across adjacent paragraphs — Stems/Center, or Affixes?
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def eval_chaining_on_folios(by_fol: dict[str, list[dict]], n_perm: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    fols_ge3 = sorted(f for f, pl in by_fol.items() if len(pl) >= 3)
    if len(fols_ge3) < 2:
        return {"n_folios_ge3": len(fols_ge3), "note": "insufficient_folios"}

    # Demean within folio
    for f in fols_ge3:
        pl = by_fol[f]
        for k in ("vp", "vc", "vs", "v50"):
            mu = np.mean([p[k] for p in pl], axis=0)
            for p in pl:
                p[k + "_dm"] = p[k] - mu

    res = {"n_folios_ge3": len(fols_ge3), "n_paras": sum(len(by_fol[f]) for f in fols_ge3)}
    for label, key in [
        ("Left_18_Raw", "vp"),
        ("Center_6_Raw", "vc"),
        ("Top50_Stem_Raw", "v50"),
        ("Right_18_Raw", "vs"),
        ("Left_18_Demeaned", "vp_dm"),
        ("Center_6_Demeaned", "vc_dm"),
        ("Top50_Stem_Demeaned", "v50_dm"),
        ("Right_18_Demeaned", "vs_dm"),
    ]:
        sim_mats = {}
        for f in fols_ge3:
            V = np.array([p[key] for p in by_fol[f]], dtype=float)
            norms = np.linalg.norm(V, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            Vn = V / norms
            sim_mats[f] = Vn @ Vn.T

        def calc(orders):
            l1, na = [], []
            for f in fols_ge3:
                S = sim_mats[f]
                o = orders[f]
                m = len(o)
                l1.extend(S[o[i], o[i + 1]] for i in range(m - 1))
                na.extend(S[o[i], o[j]] for i in range(m) for j in range(i + 2, m))
            return float(np.mean(l1)) - float(np.mean(na))

        obs_exc = calc({f: np.arange(len(by_fol[f])) for f in fols_ge3})
        nulls = np.empty(n_perm, dtype=float)
        for t in range(n_perm):
            nulls[t] = calc({f: rng.permutation(len(by_fol[f])) for f in fols_ge3})
        z = float((obs_exc - nulls.mean()) / max(1e-12, nulls.std()))
        p_ge = float((np.sum(nulls >= obs_exc) + 1) / (n_perm + 1))
        p_two = float((np.sum(np.abs(nulls - nulls.mean()) >= abs(obs_exc - nulls.mean())) + 1) / (n_perm + 1))
        res[label] = {
            "lag1_excess": round(obs_exc, 4),
            "perm_z": round(z, 2),
            "p_greater": float(f"{p_ge:.4e}"),
            "p_two": float(f"{p_two:.4e}"),
        }
    return res


def build_latin_3dial_folios(words: list[str], n_folios: int = 25, paras_per_fol: int = 12, toks_per_para: int = 35) -> dict:
    r1_set, _, r3_set, _ = extract_volvelle_108(words, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    parsed = []
    stem_counts = Counter()
    for w in words:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        st = rem if rem else w
        stem_counts[st] += 1
        parsed.append((p if p in p_idx else "", st, s if s in s_idx else ""))

    top50 = [st for st, _ in stem_counts.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}
    # Partition top50 into 6 distributional classes by simple co-occurrence with neighbors (fast & language-agnostic)
    ctx = np.zeros((50, 50), dtype=float)
    for i in range(len(parsed) - 1):
        a, b = parsed[i][1], parsed[i + 1][1]
        if a in t50_idx and b in t50_idx:
            ctx[t50_idx[a], t50_idx[b]] += 1.0
            ctx[t50_idx[b], t50_idx[a]] += 1.0
    norms = np.linalg.norm(ctx, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    labs = fcluster(linkage(ctx / norms, method="ward"), t=6, criterion="maxclust")
    stem_to_cls = {st: int(lb) - 1 for st, lb in zip(top50, labs)}

    by_fol = defaultdict(list)
    total_needed = n_folios * paras_per_fol * toks_per_para
    usable = parsed[:min(len(parsed), total_needed)]
    actual_paras = len(usable) // toks_per_para
    actual_fols = actual_paras // paras_per_fol
    for fi in range(actual_fols):
        fol_id = f"pf{fi+1:02d}"
        for pi in range(paras_per_fol):
            start = (fi * paras_per_fol + pi) * toks_per_para
            chunk = usable[start:start + toks_per_para]
            vp, vc, vs, v50 = np.zeros(18), np.zeros(6), np.zeros(18), np.zeros(50)
            n = len(chunk)
            for p, st, s in chunk:
                vp[p_idx[p]] += 1.0 / n
                if st in stem_to_cls:
                    vc[stem_to_cls[st]] += 1.0 / n
                if st in t50_idx:
                    v50[t50_idx[st]] += 1.0 / n
                vs[s_idx[s]] += 1.0 / n
            by_fol[fol_id].append({"vp": vp, "vc": vc, "vs": vs, "v50": v50})
    return by_fol


def run_exp1028() -> dict:
    print("=== Exp1028 (Layer-4 Pivot): Cross-Section & Authentic Latin Recipe 3-Dial Paragraph Chaining ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    stem_to_cls = {m: c["class_id"] for c in r1007["stem_paradigm_classes"] for m in c["members"]}
    cls_list = ["C1", "C2", "C3", "C4", "C5", "C6"]
    c_idx = {c: i for i, c in enumerate(cls_list)}

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    # Top-50 MS 408 stems
    ms_stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        ms_stem_cnt[rem if rem else w] += 1
    ms_top50 = [st for st, _ in ms_stem_cnt.most_common(50)]
    ms_t50_idx = {st: i for i, st in enumerate(ms_top50)}

    # Build paragraphs per MS 408 section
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
                sec_paras[cur["sec"]][cur["folio"]].append(cur)
            cur = {"folio": r.folio, "sec": sec_key, "toks": []}
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            cur["toks"].append((p if p in p_idx else "", st, s if s in s_idx else ""))
    if cur is not None and len(cur["toks"]) >= 8:
        sec_paras[cur["sec"]][cur["folio"]].append(cur)

    # Convert to vectors
    results = {}
    for sec_name, code in [("MS408_Stars", "S"), ("MS408_Balneo", "B"), ("MS408_Herbal_A", "H_A"), ("MS408_Herbal_B", "H_B")]:
        by_fol = defaultdict(list)
        for f, plist in sec_paras[code].items():
            for pr in plist:
                vp, vc, vs, v50 = np.zeros(18), np.zeros(6), np.zeros(18), np.zeros(50)
                n = len(pr["toks"])
                for p, st, s in pr["toks"]:
                    vp[p_idx[p]] += 1.0 / n
                    cl = stem_to_cls.get(st)
                    if cl in c_idx:
                        vc[c_idx[cl]] += 1.0 / n
                    if st in ms_t50_idx:
                        v50[ms_t50_idx[st]] += 1.0 / n
                    vs[s_idx[s]] += 1.0 / n
                by_fol[f].append({"vp": vp, "vc": vc, "vs": vs, "v50": v50})
        res = eval_chaining_on_folios(by_fol, n_perm=2000, seed=42)
        results[sec_name] = res
        if "Left_18_Demeaned" in res:
            print(
                f"  {sec_name:18s} (F={res['n_folios_ge3']:2d}, P={res['n_paras']:3d}): "
                f"Left_dm z={res['Left_18_Demeaned']['perm_z']:+.2f} | "
                f"Right_dm z={res['Right_18_Demeaned']['perm_z']:+.2f} | "
                f"Ctr6_dm z={res['Center_6_Demeaned']['perm_z']:+.2f} | "
                f"Top50_dm z={res['Top50_Stem_Demeaned']['perm_z']:+.2f}"
            )

    # Authentic Latin Controls: Celsus & Apicius
    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if re.match(r"^[a-z]+$", w)]
    med_json = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apicius_ws = [w.lower() for w in med_json["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-z]+$", w.lower())]

    for cname, ws in [("Latin_Celsus_Matched", celsus_ws), ("Latin_Apicius_Matched", apicius_ws)]:
        by_fol = build_latin_3dial_folios(ws, n_folios=25, paras_per_fol=12, toks_per_para=35)
        res = eval_chaining_on_folios(by_fol, n_perm=2000, seed=42)
        results[cname] = res
        if "Left_18_Demeaned" in res:
            print(
                f"  {cname:21s} (F={res['n_folios_ge3']:2d}, P={res['n_paras']:3d}): "
                f"Left_dm z={res['Left_18_Demeaned']['perm_z']:+.2f} | "
                f"Right_dm z={res['Right_18_Demeaned']['perm_z']:+.2f} | "
                f"Ctr6_dm z={res['Center_6_Demeaned']['perm_z']:+.2f} | "
                f"Top50_dm z={res['Top50_Stem_Demeaned']['perm_z']:+.2f}"
            )

    out = {
        "experiment": "Exp1028",
        "title": "Cross-Section MS 408 & Authentic Latin Recipe 3-Dial Paragraph Chaining Benchmark",
        "n_permutations": 2000,
        "section_and_latin_results": results,
    }
    out_path = ROOT / "results/exp1028_cross_section_and_latin_recipe_3dial_paragraph_chaining_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1028()
