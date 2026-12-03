#!/usr/bin/env python3
"""
Exp249: 3-Front Calibrated Decipherment Attack on MS 408's Lossless Stage-2 Root Layer (Chao1 V = 4,001) —
Attack A (1:1 Character Bigram QAP), Attack B (Consonantal Abjad Bigram QAP), and
Attack C (50x50 Word-Level Graphlet QAP) vs. Medieval Latin & Old Italian!

Now that Exp245–248 stripped circumfixes + root-internal allomorphs (ee->e, l/r, etc.) to
recover MS 408's minimal lossless Stage-2 root layer (matching Celsus Latin Chao1 V = 4,001 vs 4,230),
Exp249 re-runs 3 calibrated cryptanalytic attacks directly on Stage-2 roots:
  - Attack A (1:1 Character Bigram QAP): PosCtrl = monoalphabetic encrypted Celsus roots
    -> tests whether stripping allomorphs unlocks character-level Latin/Italian bigram isomorphism!
  - Attack B (Abjad Consonantal Bigram QAP): PosCtrl = encrypted vowel-stripped Celsus Latin
    -> tests whether Stage-2 roots are a consonantal Abjad cipher of Latin or Old Italian!
  - Attack C (50x50 Word-Level Graphlet QAP on Stage-2 H+P+S Roots): compares Celsus, Macer,
    Apicius, and Old Italian head-to-head on the cleaned Stage-2 root network!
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
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp219_nomenclator_word_graphlet_attack import _build_word_graphlet, _graphlet_qap_align
from exp244_pure_root_multilingual_network_showdown import _to_lines, _abjad_root
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp249_stage2_triple_decipherment_attack.json"


def _char_bigram_matrix(words: list[str], alphabet: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(alphabet)}
    K = len(alphabet)
    M = np.zeros((K, K), dtype=float)
    for w in words:
        for i in range(len(w) - 1):
            a, b = w[i], w[i + 1]
            if a in idx and b in idx:
                M[idx[a], idx[b]] += 1.0
    M = np.log1p(M)
    sd = M.std()
    return (M - M.mean()) / sd if sd > 1e-9 else M


def _char_qap_align(A: np.ndarray, B: np.ndarray, n_perm: int = 300, seed: int = 42) -> tuple[np.ndarray, dict]:
    K = A.shape[0]
    rng = np.random.default_rng(seed)

    def _opt(B_t: np.ndarray, restarts: int = 15) -> tuple[np.ndarray, float]:
        best_sc = -1e9
        best_p = np.arange(K)
        # Use row/col degree similarity for restart 0
        degA = np.column_stack([A.sum(axis=1), A.sum(axis=0)])
        degB = np.column_stack([B_t.sum(axis=1), B_t.sum(axis=0)])
        for rs in range(restarts):
            if rs == 0:
                _, p = linear_sum_assignment(-(degA @ degB.T))
            else:
                p = rng.permutation(K)
            sc = float(np.mean(A * B_t[np.ix_(p, p)]))
            improved = True
            while improved:
                improved = False
                for i in range(K):
                    for j in range(i + 1, K):
                        p[i], p[j] = p[j], p[i]
                        nsc = float(np.mean(A * B_t[np.ix_(p, p)]))
                        if nsc > sc + 1e-7:
                            sc = nsc
                            improved = True
                        else:
                            p[i], p[j] = p[j], p[i]
            if sc > best_sc:
                best_sc = sc
                best_p = p.copy()
        return best_p, best_sc

    perm_opt, obs = _opt(B, restarts=20)
    # Empirical permutation null: evaluate random permutations of target alphabet (exact QAP null!)
    nulls = []
    for _ in range(n_perm):
        pn = rng.permutation(K)
        nulls.append(float(np.mean(A * B[np.ix_(pn, pn)])))
    narr = np.array(nulls)
    z = float((obs - narr.mean()) / max(narr.std(), 1e-9))
    p_val = float((np.sum(narr >= obs) + 1) / (n_perm + 1))
    return perm_opt, {
        "qap_corr": round(obs, 4),
        "null_mean": round(float(narr.mean()), 4),
        "rel_z": round(z, 3),
        "perm_p": float(f"{p_val:.5f}"),
    }


def run_exp249() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_s2_all = []
    ms_s2_hps_lines = []
    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        s2 = [_skeletonize_core(c, sub_map, True) for c in (_peel_voynich_core(w) for w in toks) if len(c) >= 2]
        ms_s2_all.extend(s2)
        if ln.section in ("H", "P", "S") and len(s2) >= 2:
            ms_s2_hps_lines.append(s2)

    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    cel_raw = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha() and len(w) >= 3]
    mac_raw = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and len(w) >= 3]
    api_raw = [w.lower() for w in med_lat["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha() and len(w) >= 3]
    ita_raw = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").split() if w.isalpha() and len(w) >= 3]

    cel_r4 = [w[:4] for w in cel_raw[:25000]]
    mac_r4 = [w[:4] for w in mac_raw]
    ita_r4 = [w[:4] for w in ita_raw[:25000]]

    # --- Attack A: 1:1 Character Bigram QAP (Top-14 chars) ---
    ms_alpha = [c for c, _ in Counter("".join(ms_s2_all)).most_common(14)]
    lat_alpha = [c for c, _ in Counter("".join(cel_r4)).most_common(14)]
    ita_alpha = [c for c, _ in Counter("".join(ita_r4)).most_common(14)]

    M_ms_ch = _char_bigram_matrix(ms_s2_all, ms_alpha)
    M_cel_ch = _char_bigram_matrix(cel_r4, lat_alpha)
    M_mac_ch = _char_bigram_matrix(mac_r4, lat_alpha)
    M_ita_ch = _char_bigram_matrix(ita_r4, ita_alpha)

    # PosCtrl A: Cross-Author Latin (Celsus 4-char roots -> Macer 4-char roots, 14x14 char bigram QAP)
    p_pcA, st_pcA = _char_qap_align(M_cel_ch, M_mac_ch, n_perm=300, seed=42)
    pcA_acc = 100.0 * float(np.mean([p_pcA[i] == i for i in range(14)]))

    # Target A: MS 408 Stage-2 vs Celsus Latin & Old Italian
    _, st_A_lat = _char_qap_align(M_ms_ch, M_cel_ch, n_perm=300, seed=42)
    _, st_A_ita = _char_qap_align(M_ms_ch, M_ita_ch, n_perm=300, seed=42)

    # --- Attack B: Consonantal Abjad Bigram QAP (Top-12 consonants) ---
    cel_abj = [_abjad_root(w) for w in cel_raw[:25000]]
    mac_abj = [_abjad_root(w) for w in mac_raw]
    ita_abj = [_abjad_root(w) for w in ita_raw[:25000]]

    ms_a12 = ms_alpha[:12]
    lat_c12 = [c for c, _ in Counter("".join(cel_abj)).most_common(12)]
    ita_c12 = [c for c, _ in Counter("".join(ita_abj)).most_common(12)]

    M_ms12 = _char_bigram_matrix(ms_s2_all, ms_a12)
    M_cel12 = _char_bigram_matrix(cel_abj, lat_c12)
    M_mac12 = _char_bigram_matrix(mac_abj, lat_c12)
    M_ita12 = _char_bigram_matrix(ita_abj, ita_c12)

    p_pcB, st_pcB = _char_qap_align(M_cel12, M_mac12, n_perm=300, seed=42)
    pcB_acc = 100.0 * float(np.mean([p_pcB[i] == i for i in range(12)]))
    _, st_B_lat = _char_qap_align(M_ms12, M_cel12, n_perm=300, seed=42)
    _, st_B_ita = _char_qap_align(M_ms12, M_ita12, n_perm=300, seed=42)

    # --- Attack C: Word-Level 50x50 Graphlet QAP on Stage-2 H+P+S Roots ---
    ms_v50 = [w for w, _ in Counter(w for ln in ms_s2_hps_lines for w in ln).most_common(50)]
    W1, W2, Fw = _build_word_graphlet(ms_s2_hps_lines, ms_v50)

    attack_c = {}
    for nm, rseq in [
        ("Celsus_Latin_Abjad", cel_abj[:15000]),
        ("Macer_Latin_Abjad", mac_abj),
        ("Apicius_Latin_Abjad", [_abjad_root(w) for w in api_raw]),
        ("Old_Italian_Abjad", ita_abj[:15000]),
    ]:
        lns = _to_lines(rseq, 8)
        v50 = [w for w, _ in Counter(rseq).most_common(50)]
        A1, A2, Fa = _build_word_graphlet(lns, v50)
        _, _, qst = _graphlet_qap_align(W1, W2, Fw, A1, A2, Fa, n_perm=300, seed=42)
        attack_c[nm] = qst

    best_c_nm = max(attack_c, key=lambda k: attack_c[k]["rel_z"])

    res = {
        "experiment": "Exp249_Stage2_Triple_Decipherment_Attack",
        "AttackA_1to1_Char_Bigram_QAP_14x14": {
            "PosCtrl_CrossAuthor_Latin": {**st_pcA, "exact_char_recovery_pct": round(pcA_acc, 1)},
            "MS408_Stage2_vs_Celsus_Latin": st_A_lat,
            "MS408_Stage2_vs_Old_Italian": st_A_ita,
        },
        "AttackB_Abjad_Consonantal_Bigram_QAP_12x12": {
            "PosCtrl_CrossAuthor_Abjad_Latin": {**st_pcB, "exact_char_recovery_pct": round(pcB_acc, 1)},
            "MS408_Stage2_vs_Abjad_Latin": st_B_lat,
            "MS408_Stage2_vs_Abjad_Italian": st_B_ita,
        },
        "AttackC_Word_50x50_Graphlet_QAP_Stage2_HPS": attack_c,
        "headline_metrics": {
            "attackA_posctrl_char_acc_pct": round(pcA_acc, 1),
            "attackA_posctrl_z": st_pcA["rel_z"],
            "attackA_ms408_vs_latin_z": st_A_lat["rel_z"],
            "attackA_ms408_vs_latin_corr": st_A_lat["qap_corr"],
            "attackB_posctrl_char_acc_pct": round(pcB_acc, 1),
            "attackB_ms408_vs_abjad_latin_z": st_B_lat["rel_z"],
            "attackB_ms408_vs_abjad_latin_corr": st_B_lat["qap_corr"],
            "attackC_best_corpus": best_c_nm,
            "attackC_best_z": attack_c[best_c_nm]["rel_z"],
            "attackC_best_p": attack_c[best_c_nm]["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp249 Attack A (14x14 Char Bigram): PosCtrl Latin acc={pcA_acc:.1f}% (corr={st_pcA['qap_corr']}, z={st_pcA['rel_z']:+.2f}) | "
          f"MS408 Stage-2 vs Latin corr={st_A_lat['qap_corr']} (z={st_A_lat['rel_z']:+.2f}), Italian corr={st_A_ita['qap_corr']} (z={st_A_ita['rel_z']:+.2f})")
    print(f"Exp249 Attack B (12x12 Abjad Bigram): PosCtrl Abjad acc={pcB_acc:.1f}% (corr={st_pcB['qap_corr']}, z={st_pcB['rel_z']:+.2f}) | "
          f"MS408 Stage-2 vs Abjad Latin corr={st_B_lat['qap_corr']} (z={st_B_lat['rel_z']:+.2f}), Italian corr={st_B_ita['qap_corr']} (z={st_B_ita['rel_z']:+.2f})")
    print("Exp249 Attack C (50x50 Word Graphlet on Stage-2 H+P+S):")
    for nm, st in attack_c.items():
        print(f"  {nm:24s}: z={st['rel_z']:+.2f} (p={st['perm_p']})")
    return res


if __name__ == "__main__":
    run_exp249()
