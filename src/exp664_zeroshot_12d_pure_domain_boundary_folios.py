#!/usr/bin/env python3
"""
Exp664 (勝負手・W3/W4): Zero-Shot De-Scribalized 12D Pure-Domain Classifier (Exp660) Projected
Onto All Unmapped / Boundary / Diagram / Enigmatic Folios
=============================================================================================
Exp660 established the 12-dimensional Pure-Domain feature vector (7 domain prefixes/internals:
`qo, l, y, OTHER, G_k, G_f, ee_dbl` + 5 pure-domain suffixes: `dy_other, ol, edy, ey, y_bare`),
100% free of the sole scribal feature `-in_n`, achieving 81.7% 5-Section LOFO and 0.9697/0.9132
unseen-scribe LOSO transfer.

Here we freeze the 5-Section centroids trained ONLY on the 5 major prose sections (`H_A, P, H_B, B, S`,
with blind Odd/Even centroid stability check) and project ZERO-SHOT onto EVERY enigmatic, boundary,
astronomical, cosmological, zodiac, and marginal-key folio in MS 408:
  1. Astronomical (`A`): `f67r1..f70r2`
  2. Zodiac (`Z`): `f70v2..f73v` (Pre-Solstice vs Post-Solstice!)
  3. Quire-14 Cosmological Foldout (`C`): `f85r1, f85r2, <fRos>, f86v3, f86v4, f86v5, f86v6`
  4. Iconic / Marginal-Key / Boundary Landmarks: `f1r, f49v, f57v, f66r, f66v, f116v`
  5. Permutation Test of Group Coherence: Do projected target groups (`A`, `Z`, `C_H2`, `C_other`)
     cluster more coherently in 12D pure-domain space than random label permutations?
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

FEATS_12D = [
    "qo", "l", "y", "OTHER", "G_k", "G_f", "ee_dbl",
    "suf_dy_other", "suf_ol", "suf_edy", "suf_ey", "suf_y_bare",
]
MAJOR_5 = ["H_A", "P", "H_B", "B", "S"]


def classify_pref10(w: str) -> str:
    if w.startswith("qo"):
        return "qo"
    if w.startswith("ch"):
        return "ch"
    if w.startswith("sh"):
        return "sh"
    if w.startswith(("p", "f")):
        return "pf"
    if w.startswith("d"):
        return "d"
    if w.startswith("o"):
        return "o"
    if w.startswith("s"):
        return "s"
    if w.startswith("l"):
        return "l"
    if w.startswith("y"):
        return "y"
    return "OTHER"


def classify_suf10(w: str) -> str:
    if w.endswith(("edy", "eedy")):
        return "edy"
    if w.endswith(("ey", "eey")):
        return "ey"
    if w.endswith("dy"):
        return "dy_other"
    if w.endswith("al"):
        return "al"
    if w.endswith("ol"):
        return "ol"
    if w.endswith("ar"):
        return "ar"
    if w.endswith("or"):
        return "or"
    if w.endswith(("in", "n")):
        return "in_n"
    if w.endswith("y"):
        return "y_bare"
    return "OTHER_cons"


def vec_12d(ws: list[str]) -> np.ndarray:
    nt = max(1, len(ws))
    cp = Counter(classify_pref10(w) for w in ws)
    cs = Counter(classify_suf10(w) for w in ws)
    d = {
        "qo": cp["qo"] / nt,
        "l": cp["l"] / nt,
        "y": cp["y"] / nt,
        "OTHER": cp["OTHER"] / nt,
        "G_k": sum(1 for w in ws if "k" in w) / nt,
        "G_f": sum(1 for w in ws if "f" in w) / nt,
        "ee_dbl": sum(1 for w in ws if "ee" in w) / nt,
        "suf_dy_other": cs["dy_other"] / nt,
        "suf_ol": cs["ol"] / nt,
        "suf_edy": cs["edy"] / nt,
        "suf_ey": cs["ey"] / nt,
        "suf_y_bare": cs["y_bare"] / nt,
    }
    return np.array([d[k] for k in FEATS_12D], dtype=np.float64)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 0.0


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def run_exp664() -> dict:
    print("=" * 72)
    print("EXP 664 (勝負手): ZERO-SHOT 12D PURE-DOMAIN PROJECTION OF ALL BOUNDARY FOLIOS")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_ws = defaultdict(list)
    for ln in lines:
        fol_ws[ln.folio].extend(t.word for t in ln.tokens)

    # Also extract <fRos> (9-Rosette foldout) cleanly from ZL3b-n.txt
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
    if ros_ws:
        fol_ws["fRos"] = ros_ws
        fmeta["fRos"] = {"I": "C", "H": "2", "L": "?"}

    # 1. Build 5-Section Training Centroids (ONLY H_A, P, H_B, B, S with >=25 tokens)
    train_by_sec = defaultdict(list)
    train_odd = defaultdict(list)
    train_even = defaultdict(list)
    train_all = []
    for fol in sorted(fol_ws):
        ws = fol_ws[fol]
        if len(ws) < 25:
            continue
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        if sec_key not in MAJOR_5:
            continue
        v = vec_12d(ws)
        train_by_sec[sec_key].append(v)
        train_all.append((fol, sec_key, v))
        if folio_num(fol) % 2 == 1:
            train_odd[sec_key].append(v)
        else:
            train_even[sec_key].append(v)

    # Z-score standardization across training folios so all 12 pure-domain features have equal scale
    X_tr = np.vstack([v for _, _, v in train_all])
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-9, X_tr.std(axis=0), 1.0)

    def zvec(v: np.ndarray) -> np.ndarray:
        return (v - mu) / sd

    # Verify LOFO accuracy with Z-scored cosine centroids AND blind Odd->Even centroid stability
    lofo_hits = 0
    for i, (_, true_s, v) in enumerate(train_all):
        cents = {s: np.mean([zvec(train_all[j][2]) for j in range(len(train_all)) if j != i and train_all[j][1] == s], axis=0) for s in MAJOR_5}
        if max(MAJOR_5, key=lambda s: cos_sim(zvec(v), cents[s])) == true_s:
            lofo_hits += 1
    lofo_acc = 100.0 * lofo_hits / len(train_all)

    cents_full = {s: np.mean([zvec(v) for v in train_by_sec[s]], axis=0) for s in MAJOR_5}
    cents_odd = {s: np.mean([zvec(v) for v in train_odd[s]], axis=0) for s in MAJOR_5}
    cents_even = {s: np.mean([zvec(v) for v in train_even[s]], axis=0) for s in MAJOR_5}

    odd_flat = np.concatenate([cents_odd[s] for s in MAJOR_5])
    even_flat = np.concatenate([cents_even[s] for s in MAJOR_5])
    r_oe_cent, p_oe_cent = spearmanr(odd_flat, even_flat)
    print(f"  5-Section 12D Z-Cosine LOFO (n={len(train_all)}): {lofo_acc:.2f}% ({lofo_hits}/{len(train_all)}) | Odd->Even Centroid r={r_oe_cent:+.4f} (p={p_oe_cent:.2e})")

    # 2. Zero-Shot Project ALL target folios (A, C, Z, T [text-only], fRos, plus iconic/boundary landmarks)
    landmarks = ["f1r", "f49v", "f57v", "f66r", "f66v", "f76r", "f116v"]
    target_folios = []
    for fol in sorted(fol_ws):
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        if sec in ("A", "C", "Z", "T") or fol in landmarks or fol == "fRos":
            target_folios.append(fol)

    proj_rows = []
    group_preds = defaultdict(Counter)
    group_vecs = defaultdict(list)

    for fol in target_folios:
        ws = fol_ws[fol]
        if len(ws) < 10:
            continue
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "?")
        hand = fm.get("H", "?")
        dial = fm.get("L", "?")
        zv = zvec(vec_12d(ws))
        sims = {s: round(cos_sim(zv, cents_full[s]), 4) for s in MAJOR_5}
        ranked = sorted(sims.items(), key=lambda kv: -kv[1])
        pred1, sim1 = ranked[0]
        pred2, sim2 = ranked[1]
        # Blind Odd vs Even agreement check
        p_odd = max(MAJOR_5, key=lambda s: cos_sim(zv, cents_odd[s]))
        p_even = max(MAJOR_5, key=lambda s: cos_sim(zv, cents_even[s]))
        oe_agree = (p_odd == p_even == pred1)

        # Assign logical group for summary
        if fol in landmarks:
            grp = "LANDMARK"
        elif sec == "Z":
            grp = "ZODIAC"
        elif sec == "A":
            grp = "ASTRO"
        elif fol in ("f85r1", "f86v5", "f86v6"):
            grp = "Q14_TEXT_H2"
        elif fol in ("f85r2", "f86v3", "f86v4"):
            grp = "Q14_COSMO_H2"
        elif fol == "fRos" or "Ros" in fol:
            grp = "ROSETTES"
        else:
            grp = "COSMO_OTHER"

        group_preds[grp][pred1] += 1
        if grp in ("ZODIAC", "ASTRO", "Q14_COSMO_H2", "Q14_TEXT_H2", "COSMO_OTHER"):
            group_vecs[grp].append(zv)

        proj_rows.append({
            "folio": fol, "group": grp, "sec_meta": sec, "hand": hand, "dial": dial,
            "n_tokens": len(ws),
            "pred1": pred1, "sim1": sim1, "pred2": pred2, "sim2": sim2,
            "margin": round(sim1 - sim2, 4),
            "oe_agree": oe_agree,
            "sims": sims,
        })

    # 3. Permutation Test: Do the target groups (ASTRO, ZODIAC, Q14_COSMO_H2, COSMO_OTHER)
    # show higher within-group cosine similarity than random label permutations?
    rng = np.random.default_rng(42)
    coh_items = [(g, v) for g, vs in group_vecs.items() for v in vs]

    def within_minus_between(items):
        w_s, b_s = [], []
        n = len(items)
        for i in range(n):
            for j in range(i + 1, n):
                c = cos_sim(items[i][1], items[j][1])
                if items[i][0] == items[j][0]:
                    w_s.append(c)
                else:
                    b_s.append(c)
        return float(np.mean(w_s) - np.mean(b_s)) if (w_s and b_s) else 0.0

    obs_coh = within_minus_between(coh_items)
    n_perm = 2000
    labels_arr = [g for g, _ in coh_items]
    vecs_arr = [v for _, v in coh_items]
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(labels_arr)
        if within_minus_between(list(zip(perm, vecs_arr))) >= obs_coh:
            ge += 1
    p_coh = (ge + 1) / (n_perm + 1)

    oe_agree_n = sum(1 for r in proj_rows if r["oe_agree"])
    print(f"  Zero-Shot Target Folios Projected: n={len(proj_rows)} | Odd/Even Centroid Agreement: {oe_agree_n}/{len(proj_rows)} ({100.0*oe_agree_n/max(1,len(proj_rows)):.1f}%)")
    print(f"  Target-Group 12D Coherence (Within - Between cos): {obs_coh:+.4f} (perm p={p_coh:.4g}, n_perm={n_perm})")
    print("\n  Group Projection Summary:")
    for g in ["ASTRO", "ZODIAC", "Q14_TEXT_H2", "Q14_COSMO_H2", "ROSETTES", "COSMO_OTHER", "LANDMARK"]:
        if g in group_preds:
            print(f"    {g:14s}: {dict(group_preds[g])}")

    print("\n  Key Individual Projections:")
    for r in proj_rows:
        if r["group"] in ("Q14_TEXT_H2", "Q14_COSMO_H2", "ROSETTES", "COSMO_OTHER", "LANDMARK") or r["folio"] in ("f67r1", "f67v2", "f70r1", "f70r2", "f70v2", "f72r3", "f73v"):
            print(f"    {r['folio']:7s} ({r['group']:12s}, H{r['hand']}, n={r['n_tokens']:4d}) -> {r['pred1']:3s} ({r['sim1']:+.3f}) | 2nd={r['pred2']:3s} ({r['sim2']:+.3f}) | OE={'OK' if r['oe_agree'] else 'DIFF'}")

    out = {
        "experiment": "Exp664 (勝負手): Zero-Shot De-Scribalized 12D Pure-Domain Projection of All Boundary & Enigmatic Folios",
        "training_5sec": {
            "n_folios": len(train_all),
            "lofo_zcos_pct": round(lofo_acc, 2),
            "odd_even_centroid_r": round(float(r_oe_cent), 4),
            "odd_even_centroid_p": float(f"{p_oe_cent:.4g}"),
        },
        "target_projection_summary": {
            "n_targets": len(proj_rows),
            "oe_agreement_n": oe_agree_n,
            "oe_agreement_pct": round(100.0 * oe_agree_n / max(1, len(proj_rows)), 2),
            "group_coherence_delta_cos": round(obs_coh, 4),
            "group_coherence_perm_p": float(f"{p_coh:.4g}"),
            "group_predictions": {g: dict(c) for g, c in group_preds.items()},
        },
        "folio_projections": proj_rows,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp664_zeroshot_12d_pure_domain_boundary_folios.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp664()
