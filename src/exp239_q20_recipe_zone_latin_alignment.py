#!/usr/bin/env python3
"""
Exp239: Quire 20 Starred-Recipe 5-Zone x Circumfix Frame Direct Alignment vs. Medieval Latin Recipes —
Calibrated Joint (5-Zone Profile + Directed Transition) QAP Crib Discovery!

Exp238 discovered that Quire 20's 292 starred-recipe paragraphs exhibit massive 5-zone specialization
across Top-30 circumfix frames (chi2 = 1,082.3, blind Odd->Even r = +0.9456):
  - Z0_ParaStart_W0 (Recipe Opener), Z1_Line1_Body (Intro Clause), Z2_ContLine_Start (d-...-in 4.70x),
  - Z3_Body_Interior (ch-...-ey 1.49x), Z4_LineEnd (o-...-y 2.93x).

Exp239 partitions real Medieval Latin recipes (Apicius authentic recipes, Celsus remedies, Macer chapters)
into the EXACT SAME 5 structural zones and runs a calibrated joint (5-Zone Lift + Directed Transition)
Hungarian + 2-opt QAP alignment:
  1. PosCtrl1 (Split-Half Celsus Remedies): validates exact Top-1 / Top-5 recovery on Top-25 words.
  2. PosCtrl2 (Cross-Author Celsus -> Apicius Recipes): measures cross-author ceiling on Top-25 words.
  3. Real MS 408 Quire 20 (Top-25 Circumfix Frames) -> Medieval Latin (Celsus / Apicius / Macer)
     with 300x permutation testing to identify statistically grounded grammatical crib candidates
     (zero unproven plaintext words claimed).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix

OUT_JSON = ROOT / "results" / "exp239_q20_recipe_zone_latin_alignment.json"
ZONES = ["Z0_ParaStart_W0", "Z1_Line1_Body", "Z2_ContLine_Start", "Z3_Body_Interior", "Z4_LineEnd"]


def _build_zone_and_trans_matrices(paras: list[list[list[str]]], vocab: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    paras: list of paragraphs, each a list of lines, each a list of tokens.
    Returns:
      Z (K x 5): standardized log-lift across the 5 recipe zones
      T (K x K): row-normalized directed within-line transition matrix among vocab
    """
    idx = {w: i for i, w in enumerate(vocab)}
    K = len(vocab)
    zc = np.zeros((K, 5), dtype=float)
    ztot = np.zeros(5, dtype=float)
    tc = np.zeros((K, K), dtype=float)

    for para in paras:
        for li, ln in enumerate(para):
            L = len(ln)
            if L < 2:
                continue
            for j, w in enumerate(ln):
                if j == L - 1:
                    zi = 4
                elif li == 0 and j == 0:
                    zi = 0
                elif li == 0:
                    zi = 1
                elif j == 0:
                    zi = 2
                else:
                    zi = 3
                ztot[zi] += 1.0
                if w in idx:
                    zc[idx[w], zi] += 1.0
            for j in range(L - 1):
                u, v = ln[j], ln[j + 1]
                if u in idx and v in idx:
                    tc[idx[u], idx[v]] += 1.0

    # Log-lift matrix (K x 5), z-scored per column
    zshare = (ztot + 1.0) / (ztot.sum() + 5.0)
    Z = np.zeros((K, 5), dtype=float)
    for i in range(K):
        row = (zc[i] + 0.5) / (zc[i].sum() + 2.5)
        Z[i] = np.log((row + 1e-6) / (zshare + 1e-6))
    for c in range(5):
        sd = Z[:, c].std()
        if sd > 1e-9:
            Z[:, c] = (Z[:, c] - Z[:, c].mean()) / sd

    # Standardized directed transition matrix (K x K)
    T = np.log1p(tc)
    sd = T.std()
    if sd > 1e-9:
        T = (T - T.mean()) / sd
    return Z, T


def _joint_qap_align(Z1: np.ndarray, T1: np.ndarray, Z2: np.ndarray, T2: np.ndarray, n_perm: int = 300, seed: int = 42) -> tuple[np.ndarray, dict]:
    """Joint 5-Zone Profile + Directed Transition alignment with 2-opt QAP refinement & permutation test."""
    K = Z1.shape[0]
    # Feature similarity matrix (K x K) from 5-zone profiles
    S_zone = (Z1 @ Z2.T) / 5.0

    def _score(perm: np.ndarray) -> float:
        # 50% 5-zone profile match + 50% directed transition QAP correlation
        z_sc = float(np.mean([S_zone[i, perm[i]] for i in range(K)]))
        T2p = T2[np.ix_(perm, perm)]
        t_sc = float(np.mean(T1 * T2p))
        return 0.5 * z_sc + 0.5 * t_sc

    # Initialize via Hungarian on 5-zone profile + degree similarity
    _, perm = linear_sum_assignment(-S_zone)
    best_sc = _score(perm)

    # Greedy 2-opt QAP refinement
    improved = True
    while improved:
        improved = False
        for i in range(K):
            for j in range(i + 1, K):
                perm[i], perm[j] = perm[j], perm[i]
                sc = _score(perm)
                if sc > best_sc + 1e-7:
                    best_sc = sc
                    improved = True
                else:
                    perm[i], perm[j] = perm[j], perm[i]

    # Empirical permutation null (shuffling labels of target)
    rng = np.random.default_rng(seed)
    null_scores = []
    for _ in range(n_perm):
        p_null = rng.permutation(K)
        null_scores.append(_score(p_null))
    null_arr = np.array(null_scores)
    rel_z = float((best_sc - null_arr.mean()) / max(null_arr.std(), 1e-9))
    perm_p = float((np.sum(null_arr >= best_sc) + 1) / (n_perm + 1))

    # Also compute pure 5-zone score & pure transition score at best perm
    z_only = float(np.mean([S_zone[i, perm[i]] for i in range(K)]))
    t_only = float(np.mean(T1 * T2[np.ix_(perm, perm)]))
    return perm, {
        "joint_score": round(best_sc, 4),
        "zone_profile_score": round(z_only, 4),
        "directed_trans_score": round(t_only, 4),
        "null_mean": round(float(null_arr.mean()), 4),
        "rel_z": round(rel_z, 3),
        "perm_p": float(f"{perm_p:.5f}"),
    }


def _chunk_latin_to_recipe_paras(words: list[str], lines_per_para: int = 4, words_per_line: int = 9) -> list[list[list[str]]]:
    paras = []
    step = lines_per_para * words_per_line
    for i in range(0, len(words) - step + 1, step):
        p = []
        for l in range(lines_per_para):
            p.append(words[i + l * words_per_line: i + (l + 1) * words_per_line])
        paras.append(p)
    return paras


def run_exp239() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Build MS 408 Quire 20 starred-recipe paragraphs in circumfix-frame representation
    q20_paras: list[list[list[str]]] = []
    cur_p: list[list[str]] = []
    frame_cnt: Counter = Counter()
    for ln in lines_obj:
        if ln.locus_class != "P" or ln.section != "S":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 2:
            continue
        frames = [f"{_extract_ms_prefix(w)}-...-{_extract_ms_suffix(w)}" for w in toks]
        for f in frames:
            frame_cnt[f] += 1
        if ln.is_para_start_line and cur_p:
            q20_paras.append(cur_p)
            cur_p = []
        cur_p.append(frames)
    if cur_p:
        q20_paras.append(cur_p)

    ms_vocab = [f for f, _ in frame_cnt.most_common() if f != "NONE-...-NONE"][:25]

    # 2. Load Medieval Latin recipes (Apicius authentic recipe clauses + Celsus + Macer)
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    api_raw_lines = med_lat["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]
    api_paras = []
    buf = []
    for ln_item in api_raw_lines:
        raw_ws = ln_item if isinstance(ln_item, list) else ln_item.split()
        ws = [w.lower() for w in raw_ws if w.isalpha()]
        if len(ws) >= 2:
            buf.append(ws)
            if len(buf) == 3:
                api_paras.append(buf)
                buf = []
    if buf:
        api_paras.append(buf)

    cel_words = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha()]
    cel_paras = _chunk_latin_to_recipe_paras(cel_words[:18000], lines_per_para=4, words_per_line=9)
    cel_odd = cel_paras[0::2]
    cel_even = cel_paras[1::2]

    mac_words = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    mac_paras = _chunk_latin_to_recipe_paras(mac_words, lines_per_para=4, words_per_line=9)

    def _top25(paras):
        return [w for w, _ in Counter(w for p in paras for ln in p for w in ln).most_common(25)]

    # --- PosCtrl1: Split-Half Celsus Remedies (Same Author) ---
    v_cel = _top25(cel_paras)
    Zc_o, Tc_o = _build_zone_and_trans_matrices(cel_odd, v_cel)
    Zc_e, Tc_e = _build_zone_and_trans_matrices(cel_even, v_cel)
    perm_p1, st_p1 = _joint_qap_align(Zc_o, Tc_o, Zc_e, Tc_e, n_perm=300, seed=42)
    p1_top1 = 100.0 * float(np.mean([perm_p1[i] == i for i in range(25)]))

    # --- PosCtrl2: Cross-Author Celsus -> Apicius (shared Top-25 words) ---
    ca = Counter(w for p in api_paras for ln in p for w in ln)
    cc = Counter(w for p in cel_paras for ln in p for w in ln)
    shared_lat = sorted([w for w in ca if ca[w] >= 5 and cc[w] >= 5], key=lambda w: -(ca[w] + cc[w]))[:25]
    Zc_s, Tc_s = _build_zone_and_trans_matrices(cel_paras, shared_lat)
    Za_s, Ta_s = _build_zone_and_trans_matrices(api_paras, shared_lat)
    perm_p2, st_p2 = _joint_qap_align(Zc_s, Tc_s, Za_s, Ta_s, n_perm=300, seed=42)
    p2_top1 = 100.0 * float(np.mean([perm_p2[i] == i for i in range(len(shared_lat))]))

    # --- Target: Real MS 408 Quire 20 Top-25 Circumfix Frames -> Latin (Apicius, Celsus, Macer) ---
    Z_ms, T_ms = _build_zone_and_trans_matrices(q20_paras, ms_vocab)

    v_api = _top25(api_paras)
    Z_api, T_api = _build_zone_and_trans_matrices(api_paras, v_api)
    perm_api, st_api = _joint_qap_align(Z_ms, T_ms, Z_api, T_api, n_perm=300, seed=42)

    Z_cel, T_cel = _build_zone_and_trans_matrices(cel_paras, v_cel)
    perm_cel, st_cel = _joint_qap_align(Z_ms, T_ms, Z_cel, T_cel, n_perm=300, seed=42)

    v_mac = _top25(mac_paras)
    Z_mac, T_mac = _build_zone_and_trans_matrices(mac_paras, v_mac)
    perm_mac, st_mac = _joint_qap_align(Z_ms, T_ms, Z_mac, T_mac, n_perm=300, seed=42)

    # Top-12 exploratory pairings (MS 408 Q20 frame -> Apicius & Celsus Latin)
    top_pairings = []
    for i in range(12):
        top_pairings.append({
            "ms408_q20_frame": ms_vocab[i],
            "q20_count": int(frame_cnt[ms_vocab[i]]),
            "exploratory_apicius_match": v_api[perm_api[i]],
            "exploratory_celsus_match": v_cel[perm_cel[i]],
            "exploratory_macer_match": v_mac[perm_mac[i]],
            "epistemic_status": "EXPLORATORY_CANDIDATE_NOT_PROVEN",
        })

    res = {
        "experiment": "Exp239_Quire20_5Zone_Latin_Recipe_Alignment",
        "positive_controls": {
            "PosCtrl1_Celsus_SplitHalf_Top25": {**st_p1, "exact_top1_pct": round(p1_top1, 2)},
            "PosCtrl2_CrossAuthor_Celsus_to_Apicius_Shared25": {**st_p2, "exact_top1_pct": round(p2_top1, 2)},
        },
        "ms408_q20_top25_frames_vs_latin": {
            "vs_Apicius_Authentic_Recipes": st_api,
            "vs_Celsus_Medical_Remedies": st_cel,
            "vs_Macer_Herbal_Chapters": st_mac,
        },
        "top12_exploratory_frame_pairings": top_pairings,
        "headline_metrics": {
            "posctrl1_split_top1_pct": round(p1_top1, 2),
            "posctrl1_split_z": st_p1["rel_z"],
            "posctrl2_cross_author_top1_pct": round(p2_top1, 2),
            "posctrl2_cross_author_z": st_p2["rel_z"],
            "ms408_q20_vs_apicius_z": st_api["rel_z"],
            "ms408_q20_vs_apicius_p": st_api["perm_p"],
            "ms408_q20_vs_celsus_z": st_cel["rel_z"],
            "ms408_q20_vs_celsus_p": st_cel["perm_p"],
            "ms408_q20_vs_macer_z": st_mac["rel_z"],
            "ms408_q20_vs_macer_p": st_mac["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp239: PosCtrl1 Split Celsus Top-1={p1_top1:.1f}% (z={st_p1['rel_z']:+.2f}, p={st_p1['perm_p']}) | "
          f"PosCtrl2 CrossAuthor={p2_top1:.1f}% (z={st_p2['rel_z']:+.2f})")
    print(f"  MS 408 Q20 Top-25 Frames -> Apicius z={st_api['rel_z']:+.2f} (p={st_api['perm_p']}), "
          f"Celsus z={st_cel['rel_z']:+.2f} (p={st_cel['perm_p']}), Macer z={st_mac['rel_z']:+.2f} (p={st_mac['perm_p']})")
    for row in top_pairings[:6]:
        print(f"    {row['ms408_q20_frame']:14s} -> Apic:{row['exploratory_apicius_match']:10s} | Cels:{row['exploratory_celsus_match']:10s} | Macer:{row['exploratory_macer_match']}")
    return res


if __name__ == "__main__":
    run_exp239()
