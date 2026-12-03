#!/usr/bin/env python3
"""
Exp224: Direct Prefix-to-Preposition Alignment Attack on Voynich MS 408.

Exp223 showed that a Preposition-Fused Renaissance Nomenclator (fusing Latin/Italian
clitics like `et, in, de, ad, cum, ex, per, non, si, ut` as word-initial prefixes onto
opaque root codewords + slot codas) is the first real-language cipher to pass 3/3 Paradox
and match MS 408's peeled hapax ratio (62.8% vs 64.2%).

Crucially, even when the root codebook is 100% opaque, the SEQUENCE OF PREFIXES
(`qo, o, d, ch, sh, y, k, t, p, f`) preserves the directed transition matrix, relative
line-slot profile, and frequency hierarchy of the underlying clitics!

Exp224 tests Directed Prefix-Transition + Slot + Frequency QAP:
  - PosCtrl1 (Same-Author Held-Out): Macer Latin Preposition-Fused Nomenclator (Odd lines)
    vs. Unencrypted Macer Latin clitics (Even lines)
  - PosCtrl2 (Cross-Author): Macer Latin Preposition-Fused Nomenclator vs. Celsus Latin clitics
  - Target 1: MS 408 Top-10 Prefixes vs. Medieval Latin clitics (Macer & Celsus)
  - Target 2: MS 408 Top-10 Prefixes vs. Old Italian clitics
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp224_prefix_preposition_alignment_attack.json"

MS_PREFIXES = ["qo", "ch", "sh", "o", "d", "y", "k", "t", "p", "f"]
LAT_CLITICS_10 = ["et", "in", "cum", "non", "si", "ut", "ad", "de", "vel", "per"]
ITA_CLITICS_10 = ["e", "che", "di", "non", "la", "in", "a", "il", "per", "con"]


def _extract_ms_prefix(w: str) -> str:
    for p in ("qo", "ch", "sh"):
        if w.startswith(p) and len(w) > len(p) + 1:
            return p
    if len(w) >= 3 and w[0] in ("o", "d", "y", "k", "t", "p", "f"):
        return w[0]
    return "NONE"


def _extract_clitic_prefix_lines(words: list[str], clitics: list[str], line_len: int = 8) -> list[list[str]]:
    """Simulate preposition fusion by attaching each clitic as a prefix tag on the next content word."""
    cset = set(clitics)
    seq = []
    pend = "NONE"
    for w in words:
        if w in cset:
            pend = w
        elif len(w) >= 3:
            seq.append(pend)
            pend = "NONE"
    return [seq[i:i + line_len] for i in range(0, len(seq) - line_len, line_len)]


def _build_prefix_profile(pfx_lines: list[list[str]], labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (Directed_Transition_PPMI_10x10_norm, Node_Feats_10x3[log_freq, mean_slot, self_repeat_rate])."""
    l2i = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    T = np.zeros((n, n), dtype=float)
    cnt = np.zeros(n, dtype=float)
    slot_sum = np.zeros(n, dtype=float)
    self_rep = np.zeros(n, dtype=float)

    for ln in pfx_lines:
        L = len(ln)
        if L < 3:
            continue
        for j, p in enumerate(ln):
            if p not in l2i:
                continue
            u = l2i[p]
            cnt[u] += 1.0
            slot_sum[u] += j / max(L - 1, 1)
            # Look at next non-NONE prefix within window 1..2
            for step in (1, 2):
                if j + step < L and ln[j + step] in l2i:
                    v = l2i[ln[j + step]]
                    T[u, v] += (1.0 if step == 1 else 0.5)
                    if step == 1 and u == v:
                        self_rep[u] += 1.0
                    break

    tot = T.sum() + 1e-12
    rs = T.sum(axis=1, keepdims=True) + 1e-12
    cs = T.sum(axis=0, keepdims=True) + 1e-12
    ppmi = np.maximum(0.0, np.log2((T * tot) / (rs * cs) + 1e-12))
    ppmi_n = ppmi / (np.linalg.norm(ppmi) + 1e-12)

    mean_slot = slot_sum / np.maximum(cnt, 1.0)
    rep_rate = self_rep / np.maximum(cnt, 1.0)
    feats = np.column_stack([np.log1p(cnt), mean_slot, rep_rate])
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-8)
    return ppmi_n, feats


def _align_10x10_qap(
    A: np.ndarray, Fa: np.ndarray, B: np.ndarray, Fb: np.ndarray, n_perm: int = 500, seed: int = 42
) -> tuple[np.ndarray, dict]:
    n = A.shape[0]
    dmat = np.linalg.norm(Fa[:, None, :] - Fb[None, :, :], axis=2)
    S_node = np.exp(-0.5 * dmat)
    rng = np.random.default_rng(seed)

    best_sc = -1e9
    best_perm = np.arange(n)
    for trial in range(25):
        noise = 0.0 if trial == 0 else rng.normal(0.0, 0.3, size=S_node.shape)
        r, c = linear_sum_assignment(-(S_node + noise))
        P = np.zeros((n, n), dtype=float)
        P[r, c] = 1.0
        for _ in range(15):
            grad = (A @ P @ B.T + A.T @ P @ B) + 0.35 * S_node
            r2, c2 = linear_sum_assignment(-grad)
            Pn = np.zeros((n, n), dtype=float)
            Pn[r2, c2] = 1.0
            if np.array_equal(Pn, P):
                break
            P = Pn
        sc = float(np.sum((P @ B) * (A @ P)) + 0.35 * np.sum(P * S_node))
        if sc > best_sc:
            best_sc = sc
            best_perm = np.argmax(P, axis=1)

    # Pure transition-matrix score (excluding node feature bias) for permutation test
    obs_trans = float(np.sum(A * B[np.ix_(best_perm, best_perm)]))
    null_vals = []
    for _ in range(n_perm):
        p = rng.permutation(n)
        Bp = B[np.ix_(p, p)]
        null_vals.append(float(np.sum(A * Bp[np.ix_(best_perm, best_perm)])))
    arr = np.array(null_vals)
    mu, sd = float(arr.mean()), float(arr.std() + 1e-12)
    z = (obs_trans - mu) / sd
    pval = float((np.sum(arr >= obs_trans) + 1) / (n_perm + 1))

    return best_perm, {
        "transition_qap_score": round(obs_trans, 4),
        "null_mean": round(mu, 4),
        "rel_z": round(z, 3),
        "perm_p": round(pval, 5),
    }


def run_exp224() -> dict:
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_words = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"]]
    cel_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").lower())[:25000]
    ita_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())[:25000]

    mac_pfx_lines = _extract_clitic_prefix_lines(mac_words, LAT_CLITICS_10, 8)
    cel_pfx_lines = _extract_clitic_prefix_lines(cel_words, LAT_CLITICS_10, 8)
    ita_pfx_lines = _extract_clitic_prefix_lines(ita_words, ITA_CLITICS_10, 8)

    # PosCtrl 1: Same-Author Held-Out (Macer Odd vs Macer Even, shuffled label names)
    rng = np.random.default_rng(42)
    perm_secret = rng.permutation(10)
    enc_map = {LAT_CLITICS_10[i]: f"p{perm_secret[i]}" for i in range(10)}
    inv_map = {v: k for k, v in enc_map.items()}
    enc_labels = [f"p{i}" for i in range(10)]

    mac_odd_enc = [[enc_map.get(w, "NONE") for w in ln] for i, ln in enumerate(mac_pfx_lines) if i % 2 == 0]
    mac_even = [ln for i, ln in enumerate(mac_pfx_lines) if i % 2 == 1]

    A_odd, Fa_odd = _build_prefix_profile(mac_odd_enc, enc_labels)
    B_even, Fb_even = _build_prefix_profile(mac_even, LAT_CLITICS_10)
    p1, st_pos1 = _align_10x10_qap(A_odd, Fa_odd, B_even, Fb_even, n_perm=500, seed=42)
    hits1 = sum(1 for i in range(10) if LAT_CLITICS_10[p1[i]] == inv_map[enc_labels[i]])
    st_pos1["exact_top1_pct"] = round(100.0 * hits1 / 10.0, 1)

    # PosCtrl 2: Cross-Author (Macer Encrypted Clitics vs Celsus Latin Clitics)
    mac_full_enc = [[enc_map.get(w, "NONE") for w in ln] for ln in mac_pfx_lines]
    A_m, Fa_m = _build_prefix_profile(mac_full_enc, enc_labels)
    B_c, Fb_c = _build_prefix_profile(cel_pfx_lines, LAT_CLITICS_10)
    p2, st_pos2 = _align_10x10_qap(A_m, Fa_m, B_c, Fb_c, n_perm=500, seed=42)
    hits2 = sum(1 for i in range(10) if LAT_CLITICS_10[p2[i]] == inv_map[enc_labels[i]])
    st_pos2["exact_top1_pct"] = round(100.0 * hits2 / 10.0, 1)

    # Target: MS 408 Top-10 Prefixes
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_pfx_lines = [[_extract_ms_prefix(t.word) for t in ln.tokens if t.word.isalpha()] for ln in lines_obj if ln.locus_class == "P"]
    ms_pfx_lines = [ln for ln in ms_pfx_lines if len(ln) >= 3]

    M_ms, F_ms = _build_prefix_profile(ms_pfx_lines, MS_PREFIXES)
    B_mac, Fb_mac = _build_prefix_profile(mac_pfx_lines, LAT_CLITICS_10)
    B_ita, Fb_ita = _build_prefix_profile(ita_pfx_lines, ITA_CLITICS_10)

    p_ms_mac, st_ms_mac = _align_10x10_qap(M_ms, F_ms, B_mac, Fb_mac, n_perm=500, seed=42)
    p_ms_cel, st_ms_cel = _align_10x10_qap(M_ms, F_ms, B_c, Fb_c, n_perm=500, seed=42)
    p_ms_ita, st_ms_ita = _align_10x10_qap(M_ms, F_ms, B_ita, Fb_ita, n_perm=500, seed=42)

    res = {
        "experiment": "Exp224_Prefix_to_Preposition_Alignment_Attack",
        "ms408_prefixes_10": MS_PREFIXES,
        "positive_controls": {
            "PosCtrl1_SameAuthor_Macer_Odd_vs_Even": st_pos1,
            "PosCtrl2_CrossAuthor_Macer_vs_Celsus": st_pos2,
        },
        "ms408_prefix_alignments": {
            "MS408_vs_Macer_Latin_Clitics": st_ms_mac,
            "MS408_vs_Celsus_Latin_Clitics": st_ms_cel,
            "MS408_vs_Old_Italian_Clitics": st_ms_ita,
        },
        "headline_metrics": {
            "posctrl1_sameauthor_prefix_top1_pct": st_pos1["exact_top1_pct"],
            "posctrl1_sameauthor_z": st_pos1["rel_z"],
            "posctrl2_crossauthor_prefix_top1_pct": st_pos2["exact_top1_pct"],
            "posctrl2_crossauthor_z": st_pos2["rel_z"],
            "ms408_vs_macer_prefix_z": st_ms_mac["rel_z"],
            "ms408_vs_macer_prefix_p": st_ms_mac["perm_p"],
            "ms408_vs_celsus_prefix_z": st_ms_cel["rel_z"],
            "ms408_vs_celsus_prefix_p": st_ms_cel["perm_p"],
            "ms408_vs_italian_prefix_z": st_ms_ita["rel_z"],
            "ms408_vs_italian_prefix_p": st_ms_ita["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp224 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp224()
