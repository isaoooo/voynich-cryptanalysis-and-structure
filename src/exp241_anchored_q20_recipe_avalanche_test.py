#!/usr/bin/env python3
"""
Exp241: Anchored Quire 20 Recipe Avalanche Litmus Test (k = 5, 10, 15 Anchors) —
Do Exp239's Top Recipe-Frame Anchors Trigger a Genuine Unanchored-Word Decoding Avalanche
Above Scrambled-Anchor Nulls?

Any genuine decipherment crib set must satisfy the **Avalanche Criterion**:
  When k known anchor words are fixed between Source and Target, the remaining (N - k)
  UNANCHORED words must snap into significantly higher cross-anchor co-occurrence / transition
  alignment than when the exact same k anchors are randomly scrambled!

Exp241 tests this litmus test on:
  1. PosCtrl1 (Split-Half Celsus Remedies, N=40): True k=5, 10, 15 anchors vs. 200x Scrambled Anchors
     -> measures exact unanchored Top-1 / Top-5 recovery & avalanche z-score!
  2. PosCtrl2 (Cross-Author Celsus -> Apicius, N=40): True k=5, 10, 15 anchors vs. 200x Scrambled!
  3. Real MS 408 Quire 20 -> Celsus Latin (N=40): Exp239's top k=5, 10, 15 exploratory frame anchors
     vs. 200x Scrambled Anchors -> directly tests whether Exp239's exploratory anchors produce
     a genuine avalanche on the remaining unanchored Quire 20 vocabulary!
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix
from exp239_q20_recipe_zone_latin_alignment import _chunk_latin_to_recipe_paras

OUT_JSON = ROOT / "results" / "exp241_anchored_q20_recipe_avalanche_test.json"


def _cooc_trans_profile(paras: list[list[list[str]]], vocab: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Build directed transition T (N x N) and window-3 co-occurrence C (N x N) matrices."""
    idx = {w: i for i, w in enumerate(vocab)}
    N = len(vocab)
    T = np.zeros((N, N), dtype=float)
    C = np.zeros((N, N), dtype=float)
    for p in paras:
        for ln in p:
            L = len(ln)
            for j, u in enumerate(ln):
                if u not in idx:
                    continue
                iu = idx[u]
                if j + 1 < L and ln[j + 1] in idx:
                    T[iu, idx[ln[j + 1]]] += 1.0
                for d in range(1, 4):
                    if j + d < L and ln[j + d] in idx:
                        iv = idx[ln[j + d]]
                        C[iu, iv] += 1.0
                        C[iv, iu] += 1.0
    for M in (T, C):
        M[:] = np.log1p(M)
        sd = M.std()
        if sd > 1e-9:
            M[:] = (M - M.mean()) / sd
    return T, C


def _anchored_avalanche_eval(
    T1: np.ndarray,
    C1: np.ndarray,
    T2: np.ndarray,
    C2: np.ndarray,
    anchor_pairs: list[tuple[int, int]],
    true_map_known: bool = False,
    n_perm: int = 200,
    seed: int = 42,
) -> dict:
    """
    Given k fixed anchor pairs (src_i -> tgt_j), score every unanchored src_u against every
    unanchored tgt_v using their cross-anchor profiles:
      [T_out(u, anchors), T_in(anchors, u), C(u, anchors)]
    Solve Hungarian assignment on unanchored words and compare mean similarity against
    200x scrambled anchor pairings!
    """
    N = T1.shape[0]
    src_anch = [a for a, _ in anchor_pairs]
    tgt_anch = [b for _, b in anchor_pairs]
    un_src = [i for i in range(N) if i not in set(src_anch)]
    un_tgt = [j for j in range(N) if j not in set(tgt_anch)]

    def _run_with_tgt_anchors(t_anch: list[int]) -> tuple[float, np.ndarray, np.ndarray]:
        # Build (U x 3k) feature matrices for unanchored words relative to anchors
        F1 = np.hstack([T1[np.ix_(un_src, src_anch)], T1[np.ix_(src_anch, un_src)].T, C1[np.ix_(un_src, src_anch)]])
        F2 = np.hstack([T2[np.ix_(un_tgt, t_anch)], T2[np.ix_(t_anch, un_tgt)].T, C2[np.ix_(un_tgt, t_anch)]])
        # Row-normalize for cosine similarity
        n1 = np.linalg.norm(F1, axis=1, keepdims=True) + 1e-9
        n2 = np.linalg.norm(F2, axis=1, keepdims=True) + 1e-9
        S = (F1 / n1) @ (F2 / n2).T
        _, col_ind = linear_sum_assignment(-S)
        score = float(np.mean([S[r, col_ind[r]] for r in range(len(un_src))]))
        return score, col_ind, S

    obs_sc, obs_col, obs_S = _run_with_tgt_anchors(tgt_anch)

    # Scrambled-anchor null: randomly permute which target anchor corresponds to which source anchor!
    rng = np.random.default_rng(seed)
    null_scs = []
    for _ in range(n_perm):
        shuf_tgt = list(rng.permutation(tgt_anch))
        sc_n, _, _ = _run_with_tgt_anchors(shuf_tgt)
        null_scs.append(sc_n)
    null_arr = np.array(null_scs)
    av_z = float((obs_sc - null_arr.mean()) / max(null_arr.std(), 1e-9))
    av_p = float((np.sum(null_arr >= obs_sc) + 1) / (n_perm + 1))

    out = {
        "k_anchors": len(anchor_pairs),
        "n_unanchored": len(un_src),
        "obs_unanchored_cos": round(obs_sc, 4),
        "scrambled_anchor_null_cos": round(float(null_arr.mean()), 4),
        "avalanche_z": round(av_z, 3),
        "avalanche_p": float(f"{av_p:.5f}"),
    }
    if true_map_known:
        # True identity is un_src[r] == un_tgt[c]
        top1 = 100.0 * float(np.mean([un_tgt[obs_col[r]] == un_src[r] for r in range(len(un_src))]))
        top5_hits = 0
        for r in range(len(un_src)):
            top5_idx = np.argsort(-obs_S[r])[:5]
            if un_src[r] in [un_tgt[c] for c in top5_idx]:
                top5_hits += 1
        top5 = 100.0 * top5_hits / max(len(un_src), 1)
        out["unanchored_exact_top1_pct"] = round(top1, 1)
        out["unanchored_exact_top5_pct"] = round(top5, 1)
    return out


def run_exp241() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. MS 408 Quire 20 starred-recipe paragraphs in circumfix-frame representation (Top-40)
    q20_paras: list[list[list[str]]] = []
    cur_p: list[list[str]] = []
    fc = Counter()
    for ln in lines_obj:
        if ln.locus_class != "P" or ln.section != "S":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 2:
            continue
        frames = [f"{_extract_ms_prefix(w)}-...-{_extract_ms_suffix(w)}" for w in toks]
        for f in frames:
            fc[f] += 1
        if ln.is_para_start_line and cur_p:
            q20_paras.append(cur_p)
            cur_p = []
        cur_p.append(frames)
    if cur_p:
        q20_paras.append(cur_p)
    ms_v40 = [f for f, _ in fc.most_common() if f != "NONE-...-NONE"][:40]

    # 2. Medieval Latin (Celsus + Macer)
    cel_words = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha()]
    cel_paras = _chunk_latin_to_recipe_paras(cel_words[:24000], 4, 9)
    cel_odd, cel_even = cel_paras[0::2], cel_paras[1::2]
    v_cel40 = [w for w, _ in Counter(w for p in cel_paras for ln in p for w in ln).most_common(40)]

    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_words = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    mac_paras = _chunk_latin_to_recipe_paras(mac_words, 4, 9)
    cc = Counter(w for p in cel_paras for ln in p for w in ln)
    cm = Counter(w for p in mac_paras for ln in p for w in ln)
    shared40 = sorted([w for w in cc if cc[w] >= 5 and cm[w] >= 5], key=lambda w: -(cc[w] + cm[w]))[:40]

    # Build matrices
    Tc_o, Cc_o = _cooc_trans_profile(cel_odd, v_cel40)
    Tc_e, Cc_e = _cooc_trans_profile(cel_even, v_cel40)

    Tc_s, Cc_s = _cooc_trans_profile(cel_paras, shared40)
    Tm_s, Cm_s = _cooc_trans_profile(mac_paras, shared40)

    T_ms, C_ms = _cooc_trans_profile(q20_paras, ms_v40)
    T_cel, C_cel = _cooc_trans_profile(cel_paras, v_cel40)

    # Load Exp239's exploratory MS 408 -> Celsus top pairings as candidate anchors
    r239 = json.loads((ROOT / "results/exp239_q20_recipe_zone_latin_alignment.json").read_text(encoding="utf-8"))
    exp239_anchors = []
    used_tgt = set()
    for row in r239["top12_exploratory_frame_pairings"]:
        f = row["ms408_q20_frame"]
        c = row["exploratory_celsus_match"]
        if f in ms_v40 and c in v_cel40 and v_cel40.index(c) not in used_tgt:
            exp239_anchors.append((ms_v40.index(f), v_cel40.index(c)))
            used_tgt.add(v_cel40.index(c))

    # Evaluate k = 5, 10, 12 anchors across PosCtrl1, PosCtrl2, and MS 408 Q20!
    ks = [5, 10, min(12, len(exp239_anchors))]
    p1_res, p2_res, ms_res = {}, {}, {}
    for k in ks:
        id_anch = [(i, i) for i in range(k)]
        p1_res[f"k={k}"] = _anchored_avalanche_eval(Tc_o, Cc_o, Tc_e, Cc_e, id_anch, true_map_known=True, n_perm=200, seed=42)
        p2_res[f"k={k}"] = _anchored_avalanche_eval(Tc_s, Cc_s, Tm_s, Cm_s, id_anch, true_map_known=True, n_perm=200, seed=42)
        ms_res[f"k={k}"] = _anchored_avalanche_eval(T_ms, C_ms, T_cel, C_cel, exp239_anchors[:k], true_map_known=False, n_perm=200, seed=42)

    kmax = f"k={ks[-1]}"
    res = {
        "experiment": "Exp241_Anchored_Quire20_Recipe_Avalanche_Litmus_Test",
        "PosCtrl1_SplitCelsus_TrueAnchors": p1_res,
        "PosCtrl2_CrossAuthor_Celsus_to_Macer_TrueAnchors": p2_res,
        "Real_MS408_Q20_Exp239_CandidateAnchors_vs_Scrambled": ms_res,
        "headline_metrics": {
            "posctrl1_k12_top1_pct": p1_res[kmax]["unanchored_exact_top1_pct"],
            "posctrl1_k12_top5_pct": p1_res[kmax]["unanchored_exact_top5_pct"],
            "posctrl1_k12_avalanche_z": p1_res[kmax]["avalanche_z"],
            "posctrl1_k12_avalanche_p": p1_res[kmax]["avalanche_p"],
            "posctrl2_k12_top1_pct": p2_res[kmax]["unanchored_exact_top1_pct"],
            "posctrl2_k12_top5_pct": p2_res[kmax]["unanchored_exact_top5_pct"],
            "posctrl2_k12_avalanche_z": p2_res[kmax]["avalanche_z"],
            "posctrl2_k12_avalanche_p": p2_res[kmax]["avalanche_p"],
            "ms408_exp239_k12_avalanche_z": ms_res[kmax]["avalanche_z"],
            "ms408_exp239_k12_avalanche_p": ms_res[kmax]["avalanche_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp241 ({kmax} anchors):")
    print(f"  PosCtrl1 Split Celsus:      Top-1={p1_res[kmax]['unanchored_exact_top1_pct']}%, Top-5={p1_res[kmax]['unanchored_exact_top5_pct']}%, Avalanche z={p1_res[kmax]['avalanche_z']:+.2f} (p={p1_res[kmax]['avalanche_p']})")
    print(f"  PosCtrl2 CrossAuthor Latin: Top-1={p2_res[kmax]['unanchored_exact_top1_pct']}%, Top-5={p2_res[kmax]['unanchored_exact_top5_pct']}%, Avalanche z={p2_res[kmax]['avalanche_z']:+.2f} (p={p2_res[kmax]['avalanche_p']})")
    print(f"  Real MS 408 (Exp239 Anch):  cos={ms_res[kmax]['obs_unanchored_cos']:.4f} vs null {ms_res[kmax]['scrambled_anchor_null_cos']:.4f}, Avalanche z={ms_res[kmax]['avalanche_z']:+.2f} (p={ms_res[kmax]['avalanche_p']})")
    return res


if __name__ == "__main__":
    run_exp241()
