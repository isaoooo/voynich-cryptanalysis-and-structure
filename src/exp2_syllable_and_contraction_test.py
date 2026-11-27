#!/usr/bin/env python3
"""
Experiment 2: Positive-Control Keyless Decipherment Benchmark for Non-Alphabetic Alternatives:
  2A. Monosyllabic Tonal Syllable Script (1 token = 1 syllable: Tone x Initial x Rime),
      tested with Classical Chinese Materia Medica (Shennong Bencao Jing / Bencao Gangmu).
  2B. 15th-Century Cappelli-Style Medical Word Contraction (1 token = 1 contracted Latin word:
      Initial/Prep x Root Consonant Skeleton x Grammatical Ending), tested on Celsus De Medicina.
"""
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

HELDOUT_FOLIOS = {"f107r", "f111r", "f77v", "f82r", "f19r", "f33r", "f39r", "f50v", "f88r", "f99v"}

VOY_PREFS = ["qo", "ch", "sh", "o", "d", "y", "s"]
VOY_CORES = ["ckh", "cth", "cph", "cfh", "kch", "tch", "ch", "sh", "ke", "te", "k", "t", "p", "f", "d", "l", "r", "m", "n"]
VOY_RIMES = ["eedy", "aiin", "oiin", "edy", "eey", "ain", "iin", "ody", "oky", "oty", "ol", "or", "ar", "al", "am", "an", "ey", "dy", "in", "y", "o", "a"]


def decompose_voy_3slot(w):
    rem, pref = w, "0"
    for p in VOY_PREFS:
        if rem.startswith(p) and len(rem) > len(p):
            pref, rem = p, rem[len(p):]
            break
    rime = "other"
    for r in VOY_RIMES:
        if rem.endswith(r) and len(rem) >= len(r):
            rime, rem = r, rem[:-len(r)]
            break
    core = "0"
    if rem:
        for c in VOY_CORES:
            if c in rem:
                core = c
                break
        else:
            core = rem[0]
    return (pref, core, rime)


class Factored3SlotLM:
    def __init__(self, triples_train, surface_units_train, top_na=6, top_nb=18, top_nc=20):
        ca = Counter(x[0] for x in triples_train)
        cb = Counter(x[1] for x in triples_train)
        cc = Counter(x[2] for x in triples_train)
        self.listA = [k for k, _ in ca.most_common(top_na - 1)] + ["OTH_A"]
        self.listB = [k for k, _ in cb.most_common(top_nb - 1)] + ["OTH_B"]
        self.listC = [k for k, _ in cc.most_common(top_nc - 1)] + ["OTH_C"]
        self.a2i = {k: i for i, k in enumerate(self.listA)}
        self.b2i = {k: i for i, k in enumerate(self.listB)}
        self.c2i = {k: i for i, k in enumerate(self.listC)}
        self.NA, self.NB, self.NC = len(self.listA), len(self.listB), len(self.listC)
        self.NS = self.NA * self.NB * self.NC

        def pack(a, b, c):
            return (self.a2i.get(a, self.NA - 1) * self.NB + self.b2i.get(b, self.NB - 1)) * self.NC + self.c2i.get(c, self.NC - 1)

        self.pack = pack
        s_ids = [pack(*t) for t in triples_train]

        self.mat_BC = np.zeros((self.NB, self.NC), dtype=np.float64) + 0.5
        for (_, b, c) in triples_train:
            self.mat_BC[self.b2i.get(b, self.NB - 1), self.c2i.get(c, self.NC - 1)] += 1.0
        self.mat_BC /= self.mat_BC.sum()

        self.pA = np.zeros(self.NA) + 1.0
        self.pB = np.zeros(self.NB) + 1.0
        self.pC = np.zeros(self.NC) + 1.0
        for sid in s_ids:
            rem, ic = divmod(sid, self.NC)
            ia, ib = divmod(rem, self.NB)
            self.pA[ia] += 1.0; self.pB[ib] += 1.0; self.pC[ic] += 1.0
        self.pA /= self.pA.sum(); self.pB /= self.pB.sum(); self.pC /= self.pC.sum()

        uni = np.zeros(self.NS, dtype=np.float64) + 0.05
        for sid in s_ids:
            uni[sid] += 1.0
        p_uni = uni / uni.sum()
        bi = np.zeros((self.NS, self.NS), dtype=np.float64)
        for u, v in zip(s_ids[:-1], s_ids[1:]):
            bi[u, v] += 1.0
        rsum = bi.sum(axis=1, keepdims=True)
        lam = rsum / (rsum + 7.0)
        self.log_bi = np.log(np.maximum(lam * (bi / np.maximum(rsum, 1.0)) + (1.0 - lam) * p_uni[None, :], 1e-9))

        code2u = defaultdict(Counter)
        u_bi = defaultdict(Counter)
        u_uni = Counter(surface_units_train)
        for u, sid in zip(surface_units_train, s_ids):
            code2u[sid][u] += 1
        for u1, u2 in zip(surface_units_train[:-1], surface_units_train[1:]):
            u_bi[u1][u2] += 1
        self.code_top = {sid: [u for u, _ in cnt.most_common(6)] for sid, cnt in code2u.items()}
        self.u_bi = u_bi
        self.u_uni = u_uni
        self.tot_u = sum(u_uni.values())
        self.attested_pairs = {
            (u1, u2) for u1, cnts in u_bi.items() for u2, c in cnts.items() if c >= 6
        }

    def viterbi_decode(self, s_ids):
        beam = [([], 0.0, None)]
        for sid in s_ids[:500]:
            cands = self.code_top.get(sid, ["?"])
            nxt = {}
            for seq, sc, prev in beam:
                for u in cands:
                    if u == "?":
                        lp = -11.0
                    elif prev is None or prev == "?":
                        lp = math.log((self.u_uni[u] + 0.5) / self.tot_u)
                    else:
                        bc = self.u_bi[prev].get(u, 0)
                        uc = self.u_uni[prev]
                        pu = (self.u_uni[u] + 0.5) / self.tot_u
                        p = 0.75 * (bc / max(uc, 1)) + 0.25 * pu if uc > 0 else pu
                        lp = math.log(max(p, 1e-9))
                    if u not in nxt or sc + lp > nxt[u][1]:
                        nxt[u] = (seq + [u], sc + lp, u)
            beam = sorted(nxt.values(), key=lambda x: x[1], reverse=True)[:5]
        return beam[0][0]


def solve_factored_3slot(train_trips, test_trips, lm: Factored3SlotLM, join_str="", seed=42):
    rng = np.random.default_rng(seed)
    cA = [k for k, _ in Counter(x[0] for x in train_trips).most_common(lm.NA + 3)]
    cB = [k for k, _ in Counter(x[1] for x in train_trips).most_common(lm.NB + 3)]
    cC = [k for k, _ in Counter(x[2] for x in train_trips).most_common(lm.NC + 3)]
    a2i = {k: i for i, k in enumerate(cA)}
    b2i = {k: i for i, k in enumerate(cB)}
    c2i = {k: i for i, k in enumerate(cC)}
    NA, NB, NC = len(cA), len(cB), len(cC)

    trA = np.array([a2i.get(x[0], NA - 1) for x in train_trips], dtype=np.int32)
    trB = np.array([b2i.get(x[1], NB - 1) for x in train_trips], dtype=np.int32)
    trC = np.array([c2i.get(x[2], NC - 1) for x in train_trips], dtype=np.int32)
    N = len(trA)

    cntA = np.bincount(trA, minlength=NA) / N
    cntB = np.bincount(trB, minlength=NB) / N
    cntC = np.bincount(trC, minlength=NC) / N

    M_cip = np.zeros((NB, NC), dtype=np.float64) + 0.5
    np.add.at(M_cip, (trB, trC), 1.0)
    M_cip /= M_cip.sum()
    Uc, Sc, Vct = np.linalg.svd(np.sqrt(M_cip), full_matrices=False)
    Ul, Sl, Vlt = np.linalg.svd(np.sqrt(lm.mat_BC), full_matrices=False)
    kd = min(4, Uc.shape[1], Ul.shape[1])

    NTrip = NA * NB * NC
    tids = (trA * NB + trB) * NC + trC
    pkey = tids[:-1].astype(np.int64) * NTrip + tids[1:].astype(np.int64)
    uk, uc = np.unique(pkey, return_counts=True)
    ul, ur = (uk // NTrip).astype(np.int32), (uk % NTrip).astype(np.int32)
    uw = uc.astype(np.float64) / max(N - 1, 1)
    lA, rL = divmod(ul, NB * NC); lB, lC = divmod(rL, NC)
    rA, rR = divmod(ur, NB * NC); rB, rC = divmod(rR, NC)

    def fast_sc(mA, mB, mC, kl_w=1.8):
        sl = (mA[lA] * lm.NB + mB[lB]) * lm.NC + mC[lC]
        sr = (mA[rA] * lm.NB + mB[rB]) * lm.NC + mC[rC]
        ll = float(np.dot(uw, lm.log_bi[sl, sr]))
        qA = np.bincount(mA, weights=cntA, minlength=lm.NA) + 1e-6
        qB = np.bincount(mB, weights=cntB, minlength=lm.NB) + 1e-6
        qC = np.bincount(mC, weights=cntC, minlength=lm.NC) + 1e-6
        kl = float(np.sum(lm.pA * np.log(lm.pA / qA)) + np.sum(lm.pB * np.log(lm.pB / qB)) + np.sum(lm.pC * np.log(lm.pC / qC)))
        return ll - kl_w * kl

    best_sc, best_maps = -1e18, None
    signs = [(1, s1, s2, 1) for s1 in (-1, 1) for s2 in (-1, 1)]
    for rst in range(6):
        if rst < len(signs) and kd >= 3:
            sg = np.array(signs[rst][:kd], dtype=float)
            r_i, c_i = linear_sum_assignment(np.linalg.norm((Uc[:, :kd] * Sc[:kd])[:, None, :] - (Ul[:, :kd] * Sl[:kd] * sg)[None, :, :], axis=2))
            mB = np.arange(NB) % lm.NB
            for r, c in zip(r_i, c_i): mB[r] = c
            r_i, c_i = linear_sum_assignment(np.linalg.norm((Vct[:kd, :].T * Sc[:kd])[:, None, :] - ((Vlt[:kd, :].T * Sl[:kd]) * sg)[None, :, :], axis=2))
            mC = np.arange(NC) % lm.NC
            for r, c in zip(r_i, c_i): mC[r] = c
            mA = np.arange(NA) % lm.NA
        else:
            mA = np.array([i % lm.NA for i in rng.permutation(NA)], dtype=np.int32)
            mB = np.array([i % lm.NB for i in rng.permutation(NB)], dtype=np.int32)
            mC = np.array([i % lm.NC for i in rng.permutation(NC)], dtype=np.int32)
        mA, mB, mC = mA.astype(np.int32), mB.astype(np.int32), mC.astype(np.int32)

        for kl_w in (2.0, 0.8):
            cur = fast_sc(mA, mB, mC, kl_w)
            for _ in range(6):
                imp = False
                for arr, dom in ((mA, lm.NA), (mB, lm.NB), (mC, lm.NC)):
                    L = len(arr)
                    for i in range(L):
                        for j in range(i + 1, L):
                            if arr[i] == arr[j]: continue
                            arr[i], arr[j] = arr[j], arr[i]
                            ns = fast_sc(mA, mB, mC, kl_w)
                            if ns > cur + 1e-6: cur, imp = ns, True
                            else: arr[i], arr[j] = arr[j], arr[i]
                    for i in range(L):
                        old, bv = arr[i], arr[i]
                        for v in range(dom):
                            if v == old: continue
                            arr[i] = v
                            ns = fast_sc(mA, mB, mC, kl_w)
                            if ns > cur + 1e-6: cur, bv, imp = ns, v, True
                        arr[i] = bv
                if not imp:
                    break
        sc = fast_sc(mA, mB, mC, 0.5)
        if sc > best_sc:
            best_sc, best_maps = sc, (mA.copy(), mB.copy(), mC.copy())

    mA, mB, mC = best_maps
    te_sids = [(int(mA[a2i.get(a, NA - 1)]) * lm.NB + int(mB[b2i.get(b, NB - 1)])) * lm.NC + int(mC[c2i.get(c, NC - 1)]) for (a, b, c) in test_trips]
    ll = float(np.mean([lm.log_bi[u, v] for u, v in zip(te_sids[:-1], te_sids[1:])]))
    dec = lm.viterbi_decode(te_sids)
    uniq_pairs = len({(dec[i], dec[i + 1]) for i in range(len(dec) - 1) if (dec[i], dec[i + 1]) in lm.attested_pairs})
    return {
        "heldout_bi_ll": round(ll, 3),
        "unique_attested_bigrams": uniq_pairs,
        "sample_decoded": join_str.join(dec[:32]),
    }


LATIN_ENDINGS = ["orum", "arum", "ibus", "ntur", "tur", "ae", "is", "um", "am", "em", "us", "os", "as", "er", "ur", "re", "it", "at", "et", "a", "e", "i", "o", "u"]

def contract_latin_3slot(w):
    if len(w) <= 3:
        return ("FUNC", w[:2], w[-1])
    suf, stem = "0", w
    for e in LATIN_ENDINGS:
        if w.endswith(e) and len(w) > len(e) + 1:
            suf, stem = e, w[:-len(e)]
            break
    c0 = stem[0]
    init = ("V_" + c0) if c0 in "aeiouy" else c0
    cons = [c for c in stem[1:] if c not in "aeiouy"]
    skel = c0 if not cons else (cons[0] if len(cons) == 1 else cons[0] + (cons[1] if cons[1] != cons[0] else ""))
    return (init, skel, suf)


def encrypt_triples(triples, lm: Factored3SlotLM, seed=42):
    rng = np.random.default_rng(seed)
    pa = [f"A{i}" for i in rng.permutation(lm.NA)]
    pb = [f"B{i}" for i in rng.permutation(lm.NB)]
    pc = [f"C{i}" for i in rng.permutation(lm.NC)]
    return [(pa[lm.a2i.get(a, lm.NA - 1)], pb[lm.b2i.get(b, lm.NB - 1)], pc[lm.c2i.get(c, lm.NC - 1)]) for (a, b, c) in triples]


def run_exp2():
    t0 = time.time()
    print("\n=== EXP 2: MONOSYLLABIC TONAL SYLLABLE & CAPPELLI MEDICAL CONTRACTION TESTS ===")
    mand = {}
    for ln in (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8").splitlines():
        ch, ini, rim, ton = ln.split("\t")
        mand[ch] = (ton, ini, rim)

    bencao_tr = [c for c in (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8") if c in mand]
    shennong_te = [c for c in (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8") if c in mand]
    lm_zh = Factored3SlotLM([mand[c] for c in bencao_tr], bencao_tr, top_na=5, top_nb=18, top_nc=22)

    pos_zh_enc = encrypt_triples([mand[c] for c in shennong_te], lm_zh, seed=101)

    lat_all = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split()
    lm_lat = Factored3SlotLM([contract_latin_3slot(w) for w in lat_all[:80000]], lat_all[:80000], top_na=10, top_nb=20, top_nc=16)
    pos_lat_enc = encrypt_triples([contract_latin_3slot(w) for w in lat_all[80000:102000]], lm_lat, seed=202)

    _, vtoks, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    vh_tr = [decompose_voy_3slot(t.word) for t in vtoks if t.section == "H" and t.locus_class == "P" and t.folio not in HELDOUT_FOLIOS]
    vh_te = [decompose_voy_3slot(t.word) for t in vtoks if t.section == "H" and t.locus_class == "P" and t.folio in HELDOUT_FOLIOS]
    vs_tr = [decompose_voy_3slot(t.word) for t in vtoks if t.section == "S" and t.locus_class == "P" and t.folio not in HELDOUT_FOLIOS]
    vs_te = [decompose_voy_3slot(t.word) for t in vtoks if t.section == "S" and t.locus_class == "P" and t.folio in HELDOUT_FOLIOS]

    rng = np.random.default_rng(99)
    shuf_tr, shuf_te = list(vs_tr), list(vs_te)
    rng.shuffle(shuf_tr); rng.shuffle(shuf_te)

    results = {
        "Mandarin_Bencao_PosCtrl_Shennong": solve_factored_3slot(pos_zh_enc[:15000], pos_zh_enc[15000:], lm_zh, join_str=""),
        "Mandarin_Bencao_NegCtrl_ShuffledVoy": solve_factored_3slot(shuf_tr, shuf_te, lm_zh, join_str=""),
        "Mandarin_Bencao_Voynich_Herbal": solve_factored_3slot(vh_tr, vh_te, lm_zh, join_str=""),
        "Mandarin_Bencao_Voynich_Recipes": solve_factored_3slot(vs_tr, vs_te, lm_zh, join_str=""),
        "Cappelli_Latin_PosCtrl_CelsusBookVI": solve_factored_3slot(pos_lat_enc[:16000], pos_lat_enc[16000:], lm_lat, join_str=" "),
        "Cappelli_Latin_NegCtrl_ShuffledVoy": solve_factored_3slot(shuf_tr, shuf_te, lm_lat, join_str=" "),
        "Cappelli_Latin_Voynich_Recipes": solve_factored_3slot(vs_tr, vs_te, lm_lat, join_str=" "),
        "Cappelli_Latin_Voynich_Herbal": solve_factored_3slot(vh_tr, vh_te, lm_lat, join_str=" "),
    }
    for k, r in results.items():
        print(f"  [{k:37s}] HeldLL={r['heldout_bi_ll']:7.3f} | UniqPairs={r['unique_attested_bigrams']:3d} | {r['sample_decoded'][:46]}")

    out_path = ROOT / "results/exp2_syllable_and_contraction.json"
    out_path.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_exp2()
