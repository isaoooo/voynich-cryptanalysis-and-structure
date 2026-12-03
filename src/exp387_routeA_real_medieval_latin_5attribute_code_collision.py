#!/usr/bin/env python3
"""
Exp387 (Route A): Real Medieval Latin Medical Texts (Macer Floridus + Apicius + Celsus)
Deterministically Encoded Into a 1-Line 5-Attribute Pharmacopoeia Code vs MS 408.

Takes REAL medieval Latin medical/herbal/recipe texts on disk and deterministically
encodes every word into a 5-attribute pharmacopoeia code:
  - P (Prefix): Clause/Syntactic Opener (sentence-init, conjunction/prep, or content-class)
  - G (Gallows): Domain/Action class (herbal/botanical, liquid/decoction, dosage/measure, body/illness, process, none)
  - V (Vowel): Primary Latin stem vowel (a, e, i/o/u -> a/e/o/NONE)
  - RF (RootFinal): Stem-final consonant class
  - S (Suffix): Latin grammatical inflection / 2-char ending
formatted into 1-line autonomous records (matching medieval tabular herbals/recipes) vs
continuous wrapped Latin, and directly compares BOTH against MS 408 on the 5 killer
structural invariants from Exp360-Exp386:
  I1: 5-Dial Orthogonality Ratio (MS 408 = 67.6%)
  I2: S->P Mid-Paragraph Line-Wrap Retention (MS 408 = 7.9%)
  I3: P_Prefix Share of Blind Residual Entropy (MS 408 = 29.2%)
  I4: RF_RootFinal Blind Entropy Cut (MS 408 = -52.3%)
  I5: Blind Odd->Even 5-Dial MDL Gain (MS 408 = +4.40 b/tok)
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp379_5dial_vs_latin_25pair_syntax_wrap_reset_contrast import _latin_5seg, _mi_bc

OUT_JSON = ROOT / "results" / "exp387_routeA_real_medieval_latin_5attribute_code_collision.json"

PREPS_CONJS = {"et", "in", "cum", "ad", "de", "ex", "per", "vel", "aut", "si", "ut", "non", "sed", "nec", "ab", "pro", "sub"}
LIQUID_STEMS = ("aqu", "vin", "ole", "mel", "ace", "lac", "suc", "dec", "bib", "pot", "bal", "lav", "cal", "fri")
BOTAN_STEMS = ("rad", "fol", "flo", "sem", "cor", "her", "ram", "fru", "arb", "ros", "rut", "abs", "men", "sal")
PROC_STEMS = ("coq", "ter", "mis", "pon", "dab", "fac", "imp", "ung", "cat", "pul", "tri", "add", "sum", "col")
BODY_STEMS = ("cap", "ocu", "sto", "ven", "cor", "hep", "ren", "feb", "dol", "vul", "tuss", "san", "ner", "cut")


def _encode_latin_5attr(w: str, is_line_init: bool, is_para_init: bool) -> tuple[str, str, str, str, str]:
    wl = w.lower()
    # P: Clause/Role Opener
    if is_para_init:
        P = "P:para"
    elif is_line_init:
        P = "P:init"
    elif wl in PREPS_CONJS:
        P = f"P:{wl[:2]}"
    else:
        P = f"P:{wl[:1]}" if wl[0] in "cdpqstmo" else "P:NONE"

    # G: Pharmacopoeia Semantic Class
    if any(wl.startswith(s) for s in LIQUID_STEMS):
        G = "G:LIQ"
    elif any(wl.startswith(s) for s in BOTAN_STEMS):
        G = "G:BOT"
    elif any(wl.startswith(s) for s in PROC_STEMS):
        G = "G:PROC"
    elif any(wl.startswith(s) for s in BODY_STEMS):
        G = "G:BODY"
    elif len(wl) >= 7:
        G = "G:LONG"
    else:
        G = "G:NONE"

    # V: Primary stem vowel
    v_ch = next((c for c in wl[1:] if c in "aeo"), next((c for c in wl if c in "aeoiu"), "NONE"))
    V = f"V:{v_ch if v_ch in 'aeo' else 'other'}"

    # RF: Stem-final consonant class (penultimate consonant before ending)
    core = wl[:-2] if len(wl) > 4 else wl
    cons = [c for c in core if c not in "aeiou"]
    RF = f"RF:{cons[-1]}" if cons else "RF:NONE"

    # S: Latin inflectional ending (top suffix classes)
    S = f"S:{wl[-2:]}" if len(wl) >= 3 else f"S:{wl}"
    return (P, G, V, RF, S)


def measure_5_invariants(lines_tups: list[tuple[bool, list[tuple[str, str, str, str, str]]]]) -> dict:
    """Measure the exact 5 invariants (I1..I5) on any stream of (is_para_start, [5-tuples])."""
    rng = random.Random(387)
    all_tups = [t for _, ts in lines_tups for t in ts]
    n_tok = len(all_tups)

    # I1: 5-Dial Orthogonality Ratio = H(P,G,V,RF,S) / sum_d H(Dial_d)
    def _H(items):
        c = Counter(items)
        nt = len(items)
        return -sum((v / nt) * math.log2(v / nt) for v in c.values())

    h_joint = _H(all_tups)
    h_sum = sum(_H([t[d] for t in all_tups]) for d in range(5))
    i1_orth = (h_joint / max(h_sum, 1e-9)) * 100.0

    # I2: S->P Mid-Paragraph Line-Wrap Retention
    inline_sp, wrap_sp = [], []
    prev_last = None
    for is_p0, ts in lines_tups:
        if not ts:
            continue
        if (not is_p0) and prev_last is not None:
            wrap_sp.append((prev_last[4], ts[0][0]))
        for i in range(len(ts) - 1):
            inline_sp.append((ts[i][4], ts[i + 1][0]))
        prev_last = ts[-1]
    mi_in = _mi_bc(inline_sp, rng, n_shuf=10)
    mi_wr = _mi_bc(wrap_sp, rng, n_shuf=10)
    i2_wrap_ret = (mi_wr / max(mi_in, 1e-9)) * 100.0 if mi_in > 0.005 else 0.0

    # I3, I4, I5: Strict Odd -> Even 25-line folio split using Exp380/381 chain rule!
    odd_lns, even_by_fol = [], defaultdict(list)
    for li, (is_p0, ts) in enumerate(lines_tups):
        f_idx = li // 25
        if f_idx % 2 == 1:
            odd_lns.append((is_p0, ts))
        else:
            even_by_fol[f_idx].append((is_p0, ts))

    dial_c = [Counter() for _ in range(5)]
    dial_v = [set() for _ in range(5)]
    tot_odd = 0
    c_g_p = defaultdict(Counter); n_g_p = Counter()
    c_v_pg = defaultdict(Counter); n_v_pg = Counter()
    c_rf_pgv = defaultdict(Counter); n_rf_pgv = Counter()
    c_s_vr = defaultdict(Counter); n_s_vr = Counter()
    c_s_pgvr = defaultdict(Counter); n_s_pgvr = Counter()
    ctx_p = defaultdict(Counter); ctx_n = Counter()
    ctx_gp = defaultdict(Counter); ctx_n_gp = Counter()
    ctx_vpg = defaultdict(Counter); ctx_n_vpg = Counter()
    ctx_rfpgv = defaultdict(Counter); ctx_n_rfpgv = Counter()
    ctx_spgvr = defaultdict(Counter); ctx_n_spgvr = Counter()
    syn_p = defaultdict(Counter); syn_n_p = Counter()
    syn_gp = defaultdict(Counter); syn_n_gp = Counter()
    syn_vpg = defaultdict(Counter); syn_n_vpg = Counter()
    syn_rfpgv = defaultdict(Counter); syn_n_rfpgv = Counter()
    syn_spgvr = defaultdict(Counter); syn_n_spgvr = Counter()

    for is_p0, ts in odd_lns:
        nw = len(ts)
        for i, tup in enumerate(ts):
            P, G, V, RF, S = tup
            tot_odd += 1
            pos = "INIT" if i == 0 else ("FIN" if i == nw - 1 else "MED")
            ctx = (pos, is_p0)
            for d in range(5):
                dial_c[d][tup[d]] += 1; dial_v[d].add(tup[d])
            c_g_p[P][G] += 1; n_g_p[P] += 1
            c_v_pg[(P, G)][V] += 1; n_v_pg[(P, G)] += 1
            c_rf_pgv[(P, G, V)][RF] += 1; n_rf_pgv[(P, G, V)] += 1
            c_s_vr[(V, RF)][S] += 1; n_s_vr[(V, RF)] += 1
            c_s_pgvr[(P, G, V, RF)][S] += 1; n_s_pgvr[(P, G, V, RF)] += 1
            ctx_p[ctx][P] += 1; ctx_n[ctx] += 1
            ctx_gp[(ctx, P)][G] += 1; ctx_n_gp[(ctx, P)] += 1
            ctx_vpg[(ctx, P, G)][V] += 1; ctx_n_vpg[(ctx, P, G)] += 1
            ctx_rfpgv[(ctx, P, G, V)][RF] += 1; ctx_n_rfpgv[(ctx, P, G, V)] += 1
            ctx_spgvr[(ctx, P, G, V, RF)][S] += 1; ctx_n_spgvr[(ctx, P, G, V, RF)] += 1
            if i > 0:
                sp = ts[i - 1][4]
                syn_p[(ctx, sp)][P] += 1; syn_n_p[(ctx, sp)] += 1
                syn_gp[(ctx, sp, P)][G] += 1; syn_n_gp[(ctx, sp, P)] += 1
                syn_vpg[(ctx, sp, P, G)][V] += 1; syn_n_vpg[(ctx, sp, P, G)] += 1
                syn_rfpgv[(ctx, sp, P, G, V)][RF] += 1; syn_n_rfpgv[(ctx, sp, P, G, V)] += 1
                syn_spgvr[(ctx, sp, P, G, V, RF)][S] += 1; syn_n_spgvr[(ctx, sp, P, G, V, RF)] += 1

    M_WW, M_CTX, M_SYN = 10.0, 25.0, 30.0
    d0 = [0.0] * 5; d3 = [0.0] * 5; nt = 0
    for f_idx, flns in even_by_fol.items():
        mid = max(1, len(flns) // 2)
        for is_p0, ts in flns[mid:]:
            nw = len(ts)
            for i, tup in enumerate(ts):
                nt += 1
                P, G, V, RF, S = tup
                pos = "INIT" if i == 0 else ("FIN" if i == nw - 1 else "MED")
                ctx = (pos, is_p0)
                p0d = [(dial_c[d][tup[d]] + 0.5) / (tot_odd + 0.5 * (len(dial_v[d]) + 1)) for d in range(5)]
                q4_vr = (c_s_vr[(V, RF)][S] + M_WW * p0d[4]) / (n_s_vr[(V, RF)] + M_WW)
                p1d = [
                    p0d[0],
                    (c_g_p[P][G] + M_WW * p0d[1]) / (n_g_p[P] + M_WW),
                    (c_v_pg[(P, G)][V] + M_WW * p0d[2]) / (n_v_pg[(P, G)] + M_WW),
                    (c_rf_pgv[(P, G, V)][RF] + M_WW * p0d[3]) / (n_rf_pgv[(P, G, V)] + M_WW),
                    (c_s_pgvr[(P, G, V, RF)][S] + M_WW * q4_vr) / (n_s_pgvr[(P, G, V, RF)] + M_WW),
                ]
                p2d = [
                    (ctx_p[ctx][P] + M_CTX * p1d[0]) / (ctx_n[ctx] + M_CTX),
                    (ctx_gp[(ctx, P)][G] + M_CTX * p1d[1]) / (ctx_n_gp[(ctx, P)] + M_CTX),
                    (ctx_vpg[(ctx, P, G)][V] + M_CTX * p1d[2]) / (ctx_n_vpg[(ctx, P, G)] + M_CTX),
                    (ctx_rfpgv[(ctx, P, G, V)][RF] + M_CTX * p1d[3]) / (ctx_n_rfpgv[(ctx, P, G, V)] + M_CTX),
                    (ctx_spgvr[(ctx, P, G, V, RF)][S] + M_CTX * p1d[4]) / (ctx_n_spgvr[(ctx, P, G, V, RF)] + M_CTX),
                ]
                if i > 0:
                    sp = ts[i - 1][4]
                    p3d = [
                        (syn_p[(ctx, sp)][P] + M_SYN * p2d[0]) / (syn_n_p[(ctx, sp)] + M_SYN),
                        (syn_gp[(ctx, sp, P)][G] + M_SYN * p2d[1]) / (syn_n_gp[(ctx, sp, P)] + M_SYN),
                        (syn_vpg[(ctx, sp, P, G)][V] + M_SYN * p2d[2]) / (syn_n_vpg[(ctx, sp, P, G)] + M_SYN),
                        (syn_rfpgv[(ctx, sp, P, G, V)][RF] + M_SYN * p2d[3]) / (syn_n_rfpgv[(ctx, sp, P, G, V)] + M_SYN),
                        (syn_spgvr[(ctx, sp, P, G, V, RF)][S] + M_SYN * p2d[4]) / (syn_n_spgvr[(ctx, sp, P, G, V, RF)] + M_SYN),
                    ]
                else:
                    p3d = p2d
                for d in range(5):
                    d0[d] += -math.log2(max(p0d[d], 1e-15))
                    d3[d] += -math.log2(max(p3d[d], 1e-15))

    b0 = [x / max(nt, 1) for x in d0]
    b3 = [x / max(nt, 1) for x in d3]
    tot_b3 = sum(b3)
    i3_p_share = (b3[0] / max(tot_b3, 1e-9)) * 100.0
    i4_rf_cut = ((b0[3] - b3[3]) / max(b0[3], 1e-9)) * 100.0
    i5_mdl_gain = sum(b0) - tot_b3

    return {
        "n_tokens": n_tok,
        "I1_orthogonality_pct": round(i1_orth, 1),
        "I2_S_to_P_wrap_retention_pct": round(i2_wrap_ret, 1),
        "I3_P_prefix_payload_share_pct": round(i3_p_share, 1),
        "I4_RF_blind_entropy_cut_pct": round(i4_rf_cut, 1),
        "I5_blind_MDL_gain_bpt": round(i5_mdl_gain, 3),
        "blind_T3_total_bpt": round(tot_b3, 3),
    }


def run_exp387() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lens = [len(ln.tokens) for ln in lines_obj if "P" in str(ln.locus_type or "") and ln.tokens]

    # Load real Macer + Apicius + Celsus Latin texts
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:15000]
    all_lat = macer_w + apic_w + cels_w

    # 1. Real Latin Continuous Wrapped (5-seg)
    cont_lines = []
    idx, li = 0, 0
    while idx < min(len(all_lat), 32000):
        ll = ms_lens[li % len(ms_lens)]
        chunk = all_lat[idx:idx + ll]
        if chunk:
            cont_lines.append((li % 8 == 0, [_latin_5seg(w) for w in chunk]))
        idx += ll; li += 1

    # 2. Real Latin 1-Line 5-Attribute Pharmacopoeia Record Code (each line is an independent clause/record!)
    # Shuffle clause blocks across lines (simulating independent 1-line pharmacopoeia entries drawn from real Macer/Apicius/Celsus)
    rng = random.Random(3870)
    raw_clauses = []
    idx, li = 0, 0
    while idx < min(len(all_lat), 32000):
        ll = ms_lens[li % len(ms_lens)]
        chunk = all_lat[idx:idx + ll]
        if chunk:
            raw_clauses.append(chunk)
        idx += ll; li += 1
    rng.shuffle(raw_clauses)
    code_lines = []
    for li, chunk in enumerate(raw_clauses):
        is_p0 = (li % 8 == 0)
        tups = [_encode_latin_5attr(w, i == 0, is_p0 and i == 0) for i, w in enumerate(chunk)]
        code_lines.append((is_p0, tups))

    # 3. Real Latin 5-Attribute Code WITHOUT line-reset (continuous prose encoded by 5-attr)
    code_cont = []
    idx, li = 0, 0
    while idx < min(len(all_lat), 32000):
        ll = ms_lens[li % len(ms_lens)]
        chunk = all_lat[idx:idx + ll]
        if chunk:
            is_p0 = (li % 8 == 0)
            tups = [_encode_latin_5attr(w, False, is_p0 and i == 0) for i, w in enumerate(chunk)]
            code_cont.append((is_p0, tups))
        idx += ll; li += 1

    ms_ref = {
        "I1_orthogonality_pct": 67.6,
        "I2_S_to_P_wrap_retention_pct": 7.9,
        "I3_P_prefix_payload_share_pct": 29.2,
        "I4_RF_blind_entropy_cut_pct": 52.3,
        "I5_blind_MDL_gain_bpt": 4.330,
    }
    scales = {"I1_orthogonality_pct": 15.0, "I2_S_to_P_wrap_retention_pct": 25.0, "I3_P_prefix_payload_share_pct": 10.0, "I4_RF_blind_entropy_cut_pct": 20.0, "I5_blind_MDL_gain_bpt": 1.5}

    models = {
        "Real_Latin_1Line_5Attr_PharmaCode": measure_5_invariants(code_lines),
        "Real_Latin_Continuous_5Attr_NoReset": measure_5_invariants(code_cont),
        "Real_Latin_Continuous_Wrapped_Raw": measure_5_invariants(cont_lines),
    }
    for nm, m in models.items():
        d5 = math.sqrt(sum(((m[k] - ms_ref[k]) / scales[k]) ** 2 for k in ms_ref))
        m["dist_5d_to_MS408"] = round(d5, 3)

    ranked = sorted(models.items(), key=lambda kv: kv[1]["dist_5d_to_MS408"])
    result = {
        "experiment": "Exp387",
        "MS408_Reference_5Invariants": ms_ref,
        "models": models,
        "winner": ranked[0][0],
        "winner_dist_5d": ranked[0][1]["dist_5d_to_MS408"],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp387 (Route A) saved to {OUT_JSON}")
    print(f"  MS408 Target: I1={ms_ref['I1_orthogonality_pct']}% | I2={ms_ref['I2_S_to_P_wrap_retention_pct']}% | I3={ms_ref['I3_P_prefix_payload_share_pct']}% | I4=-{ms_ref['I4_RF_blind_entropy_cut_pct']}% | I5=+{ms_ref['I5_blind_MDL_gain_bpt']}b")
    for nm, m in ranked:
        print(f"  {nm:36s}: d5D={m['dist_5d_to_MS408']:.3f} | I1={m['I1_orthogonality_pct']:4.1f}% | I2={m['I2_S_to_P_wrap_retention_pct']:4.1f}% | I3={m['I3_P_prefix_payload_share_pct']:4.1f}% | I4=-{m['I4_RF_blind_entropy_cut_pct']:4.1f}% | I5=+{m['I5_blind_MDL_gain_bpt']:.2f}b")
    return result


if __name__ == "__main__":
    run_exp387()
