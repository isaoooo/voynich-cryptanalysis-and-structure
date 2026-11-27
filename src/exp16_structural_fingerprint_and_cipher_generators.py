#!/usr/bin/env python3
"""
Experiment 16: Unified 6-Axis Structural Fingerprint Mapping Across Natural Languages,
15th-Century Diplomatic Nomenclator+Null Ciphers, Abjad/Transposition Streams,
Scribal-Dittography Simulations, and Rugg/FST Generators (Axes 1 & 5).

Applies the EXACT same assumption-free 6-metric structural pipeline across 9 streams:
  1. `Voynich_MS408_Real`               — Real MS 408 `@P` paragraphs
  2. `Natural_Latin_Celsus`             — Classical/medieval medical Latin (*De Medicina*)
  3. `Natural_OldItalian_Dante`         — Early Italian (*Divina Commedia*)
  4. `Natural_Chinese_Pinyin_Bencao`    — Tonal syllable-tokenized *Bencao* materia medica
  5. `Latin_Plus_Scribal_Dittography`   — Latin + 1.5% medieval scribal word-repeat noise + contractions
  6. `Cipher_15c_Nomenclator_Plus_Nulls`— 15th-c. Italian diplomatic cipher (top-60 word codebooks +
                                          homophonic substitution + 18% word-edge null glyphs)
  7. `Cipher_Abjad_Plus_Transposition`  — Vowel-stripped Latin abjad + 25% adjacent internal char swap
  8. `Gen_Rugg_Cardan_Grille_Table`     — Gordon Rugg (2004)-style 36-cell prefix/mid/suffix table
                                          swept horizontally by a 3-hole grille (resetting per line)
  9. `Gen_LineReset_Domino_FST`         — Explicit finite-state line-resetting boundary-domino generator

Computes standardized fingerprint distances to Real MS 408 and 2D PCA coordinates, pinpointing
which properties each mechanism reproduces vs. fails to reproduce.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp6_transition_matrix_memory_and_dialects import mi_from_2d_counts
from exp8_generative_model_and_anomaly_ranking import char_h2


def wrap_words_into_lines(words, line_len=9):
    return [words[i:i + line_len] for i in range(0, len(words) - line_len, line_len)]


def compute_6axis_fingerprint(lines_ws, seed=16):
    """
    Computes 6 assumption-free structural metrics on `lines_ws` (list of word lists, ~12,000+ words):
      1. char_h2_bits: Character conditional entropy H(c_t | c_{t-1})
      2. lag1_edge_excess_mi_bits: Raw last-2 -> first-2 char excess MI above line-position-stratified shuffle
      3. lag2_to_lag1_ratio: Ratio of Lag-2 excess MI to Lag-1 excess MI
      4. line_wrap_retention_ratio: Cross-line-wrap MI divided by sample-matched within-line MI
      5. self_valence_redup_r: Spearman r between non-identical edge self-valence and exact repeat ratio
      6. open_vocab_pos_dom_gain_bits: Out-of-sample (last 15% lines) bits/word gained by adding
         line-edge position + previous-word last-2-char domino over character 3-gram!
    """
    rng = np.random.default_rng(seed)
    lines_clean = [[w for w in ws if len(w) >= 1] for ws in lines_ws if len(ws) >= 4]
    flat_words = [w for ws in lines_clean for w in ws]

    # 1. Character conditional entropy H2
    h2 = char_h2(flat_words)

    # Map top 14 raw 2-char endings and top 14 raw 2-char onsets
    e_raw = [w[-2:] for w in flat_words]
    o_raw = [w[:2] for w in flat_words]
    top_e = [k for k, _ in Counter(e_raw).most_common(14)] + ["OTHER"]
    top_o = [k for k, _ in Counter(o_raw).most_common(14)] + ["OTHER"]
    e2i = {c: i for i, c in enumerate(top_e)}
    o2i = {c: i for i, c in enumerate(top_o)}
    Ke, Ko = len(top_e), len(top_o)

    # 2 & 3. Lag-1 and Lag-2 Excess MI above line-position-stratified shuffle
    obs_c1 = np.zeros((Ke, Ko), dtype=np.float64)
    obs_c2 = np.zeros((Ke, Ko), dtype=np.float64)
    within_pairs, wrap_pairs = [], []
    for li, ws in enumerate(lines_clean):
        for i in range(len(ws) - 1):
            ei, oi = e2i.get(ws[i][-2:], Ke - 1), o2i.get(ws[i + 1][:2], Ko - 1)
            obs_c1[ei, oi] += 1.0
            within_pairs.append((ei, oi))
        for i in range(len(ws) - 2):
            obs_c2[e2i.get(ws[i][-2:], Ke - 1), o2i.get(ws[i + 2][:2], Ko - 1)] += 1.0
        if li + 1 < len(lines_clean):
            wrap_pairs.append((e2i.get(ws[-1][-2:], Ke - 1), o2i.get(lines_clean[li + 1][0][:2], Ko - 1)))

    mi1_obs, mi2_obs = mi_from_2d_counts(obs_c1), mi_from_2d_counts(obs_c2)
    inits = [ws[0] for ws in lines_clean]
    meds = [w for ws in lines_clean for w in ws[1:-1]]
    fins = [ws[-1] for ws in lines_clean]
    lens = [len(ws) for ws in lines_clean]

    n1_arr, n2_arr = [], []
    for _ in range(120):
        ins_c, mds_c, fns_c = inits.copy(), meds.copy(), fins.copy()
        rng.shuffle(ins_c); rng.shuffle(mds_c); rng.shuffle(fns_c)
        c1s, c2s = np.zeros((Ke, Ko)), np.zeros((Ke, Ko))
        mp = 0
        for li, L in enumerate(lens):
            mc = L - 2
            seg = [ins_c[li], *mds_c[mp:mp + mc], fns_c[li]]
            mp += mc
            for i in range(L - 1):
                c1s[e2i.get(seg[i][-2:], Ke - 1), o2i.get(seg[i + 1][:2], Ko - 1)] += 1.0
            for i in range(L - 2):
                c2s[e2i.get(seg[i][-2:], Ke - 1), o2i.get(seg[i + 2][:2], Ko - 1)] += 1.0
        n1_arr.append(mi_from_2d_counts(c1s))
        n2_arr.append(mi_from_2d_counts(c2s))

    ex1 = max(mi1_obs - float(np.mean(n1_arr)), 0.0)
    ex2 = max(mi2_obs - float(np.mean(n2_arr)), 0.0)
    lag2_ratio = ex2 / max(ex1, 1e-4)

    # 4. Line-wrap retention ratio (matched N)
    def simple_pair_ex(prs):
        ea = np.array([a for a, _ in prs], dtype=np.int32)
        oa = np.array([b for _, b in prs], dtype=np.int32)
        ob = mi_from_2d_counts(np.bincount(ea * Ko + oa, minlength=Ke * Ko).reshape(Ke, Ko))
        ns = []
        op = oa.copy()
        for _ in range(120):
            rng.shuffle(op)
            ns.append(mi_from_2d_counts(np.bincount(ea * Ko + op, minlength=Ke * Ko).reshape(Ke, Ko)))
        return max(ob - float(np.mean(ns)), 0.0)

    Nw = len(wrap_pairs)
    wrap_ex = simple_pair_ex(wrap_pairs)
    sub_idx = rng.choice(len(within_pairs), size=min(Nw, len(within_pairs)), replace=False)
    in_matched_ex = simple_pair_ex([within_pairs[i] for i in sub_idx])
    wrap_ret = min(wrap_ex / max(in_matched_ex, 1e-4), 1.5)

    # 5. Self-valence reduplication Spearman r (strictly on u != v)
    uni_w = Counter(flat_words)
    obs_rep = Counter()
    ec_c, oc_c, eo_c = Counter(), Counter(), Counter()
    tot_neq = 0
    for ws in lines_clean:
        for i in range(len(ws) - 1):
            u, v = ws[i], ws[i + 1]
            if u == v:
                obs_rep[u] += 1
            else:
                eu, ov = e2i.get(u[-2:], Ke - 1), o2i.get(v[:2], Ko - 1)
                ec_c[eu] += 1; oc_c[ov] += 1; eo_c[(eu, ov)] += 1; tot_neq += 1

    N_tot = len(flat_words)
    n_adj_tot = sum(len(ws) - 1 for ws in lines_clean)
    vals, rep_rats = [], []
    for w, cnt in uni_w.most_common(80):
        if len(w) < 2 or cnt < 15:
            continue
        exp_r = n_adj_tot * ((cnt / N_tot) ** 2)
        if exp_r < 0.2:
            continue
        eu, ou = e2i.get(w[-2:], Ke - 1), o2i.get(w[:2], Ko - 1)
        if ec_c[eu] == 0 or oc_c[ou] == 0:
            continue
        val = (eo_c[(eu, ou)] / ec_c[eu]) / (oc_c[ou] / tot_neq)
        vals.append(val)
        rep_rats.append(obs_rep[w] / exp_r)
    sp_r = float(spearmanr(vals, rep_rats)[0]) if len(vals) >= 8 and np.std(rep_rats) > 1e-9 else 0.0
    if math.isnan(sp_r):
        sp_r = 0.0

    # 6. Out-of-sample (85% train / 15% test lines) Open-Word-Vocab Pos+Domino Gain over Char 3-Gram
    split = int(0.85 * len(lines_clean))
    tr_lns, te_lns = lines_clean[:split], lines_clean[split:]
    alpha = sorted({ch for ws in tr_lns for w in ws for ch in w})
    alpha_s = set(alpha)
    Vi, Vs = len(alpha) + 1, len(alpha) + 2
    c1, c3, c3_t = Counter(), defaultdict(Counter), Counter()
    z_i, z_it, z_e, z_et = defaultdict(Counter), Counter(), defaultdict(Counter), Counter()
    dc0, dc0_t = defaultdict(Counter), Counter()
    c1_tot = 0
    for ws in tr_lns:
        nt = len(ws)
        for idx, w in enumerate(ws):
            z = "START" if idx == 0 else ("END" if idx == nt - 1 else "MID")
            z_i[z][w[0]] += 1; z_it[z] += 1
            if idx > 0:
                ps2 = ws[idx - 1][-2:]
                dc0[ps2][w[0]] += 1; dc0_t[ps2] += 1
            seq = "^^" + w + "$"
            for k in range(2, len(seq)):
                ctx, ch = seq[k - 2:k], seq[k]
                c1[ch] += 1; c1_tot += 1; c3[ctx][ch] += 1; c3_t[ctx] += 1
                z_e[(z, ctx)][ch] += 1; z_et[(z, ctx)] += 1
    c1_ft = sum(c1[a] for a in alpha)

    b_c3, b_dom, n_te = 0.0, 0.0, 0
    for ws in te_lns:
        nt = len(ws)
        for idx, w in enumerate(ws):
            n_te += 1
            z = "START" if idx == 0 else ("END" if idx == nt - 1 else "MID")
            ps2 = ws[idx - 1][-2:] if idx > 0 else None
            seq = ["^", "^"] + [c if c in alpha_s else "<UNK>" for c in w] + ["$"]
            for st_i, k in enumerate(range(2, len(seq))):
                ctx, ch = seq[k - 2] + seq[k - 1], seq[k]
                isf = (st_i == 0)
                p1 = (c1[ch] + 0.1) / ((c1_ft + 0.1 * Vi) if isf else (c1_tot + 0.1 * Vs))
                tot3 = sum(c3["^^"][a] for a in alpha) if isf else c3_t[ctx]
                p3 = (c3["^^" if isf else ctx][ch] + 2.0 * p1) / (tot3 + 2.0)
                if isf:
                    pp = 0.6 * (z_i[z][ch] / max(z_it[z], 1)) + 0.4 * p3
                    if ps2 is not None and dc0_t[ps2] > 0:
                        lam = 0.55 * (dc0_t[ps2] / (dc0_t[ps2] + 15.0))
                        pd = (1.0 - lam) * pp + lam * (dc0[ps2][ch] / dc0_t[ps2])
                    else:
                        pd = pp
                else:
                    zt = z_et[(z, ctx)]
                    lamz = zt / (zt + 12.0)
                    pd = lamz * (z_e[(z, ctx)][ch] / max(zt, 1)) + (1.0 - lamz) * p3
                b_c3 -= math.log2(p3)
                b_dom -= math.log2(pd)

    gain_bw = (b_c3 - b_dom) / max(n_te, 1)
    return {
        "char_h2_bits": round(h2, 3),
        "lag1_edge_excess_mi_bits": round(ex1, 4),
        "lag2_to_lag1_mi_ratio": round(lag2_ratio, 3),
        "line_wrap_retention_ratio": round(wrap_ret, 3),
        "self_valence_redup_spearman_r": round(sp_r, 3),
        "open_vocab_pos_domino_gain_bits": round(gain_bw, 3),
    }


def synthesize_benchmark_streams():
    rng = np.random.default_rng(1450)
    lines_v, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    voy_lines = [[t.word for t in ln.tokens] for ln in lines_v if ln.locus_class == "P" and len(ln.tokens) >= 4][:1800]

    lat_w = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if len(w) >= 2][:16500]
    ita_w = [w for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if len(w) >= 2][:16500]

    # Chinese Pinyin full tonal syllable stream (initial + final + tone) from bencao_train + pinyin_mandarin
    py_map = {}
    for raw in (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8").splitlines():
        parts = raw.split("\t")
        if len(parts) >= 4:
            ini = "" if parts[1] == "0" else parts[1]
            syl = re.sub(r"[^a-z1-5]", "", (ini + parts[2] + parts[3]).lower())
            if len(syl) >= 2:
                py_map[parts[0]] = syl
    zh_chars = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")
    zh_syls = [py_map[c] for c in zh_chars if c in py_map][:16500]

    # 5. Latin + Medieval Scribal Noise (1.5% dittography w -> w w + Cappelli suffix contractions)
    scribal_lat = []
    suf_rep = (("ibus", "ib"), ("orum", "or"), ("arum", "ar"), ("ione", "on"), ("tur", "tr"), ("que", "q"))
    for w in lat_w:
        wc = w
        for a, b in suf_rep:
            if wc.endswith(a) and len(wc) > len(a) + 1:
                wc = wc[:-len(a)] + b
                break
        scribal_lat.append(wc)
        if rng.random() < 0.015:
            scribal_lat.append(wc)  # Scribal dittography!

    # 6. 15th-Century Diplomatic Nomenclator + Homophonic Substitution + 18% Edge Nulls (on Dante Italian)
    top60 = [w for w, _ in Counter(ita_w).most_common(60)]
    nom_codes = {w: f"k{chr(97 + i // 10)}{chr(97 + i % 10)}y" for i, w in enumerate(top60)}
    homophones = {c: (c, chr(97 + ((ord(c) - 97 + 7) % 26)) + "h") for c in "abcdefghijklmnopqrstuvwxyz"}
    null_edges = ("qo", "da", "ol", "or", "dy")
    nom_stream = []
    for w in ita_w:
        if w in nom_codes:
            enc = nom_codes[w]
        else:
            enc = "".join(homophones.get(c, (c,))[int(rng.integers(0, len(homophones.get(c, (c,)))))] for c in w)
        if rng.random() < 0.18:
            enc = null_edges[int(rng.integers(0, len(null_edges)))] + enc
        if rng.random() < 0.18:
            enc = enc + null_edges[int(rng.integers(0, len(null_edges)))]
        nom_stream.append(enc)

    # 7. Abjad (Vowel-Stripped Latin) + 25% Internal Adjacent Character Transposition
    abjad_stream = []
    for w in lat_w:
        cons = w[0] + re.sub(r"[aeiou]", "", w[1:])
        if len(cons) < 2:
            cons = w[:2]
        ch_l = list(cons)
        if len(ch_l) >= 3 and rng.random() < 0.25:
            j = int(rng.integers(1, len(ch_l) - 1))
            ch_l[j], ch_l[j + 1] = ch_l[j + 1], ch_l[j]
        abjad_stream.append("".join(ch_l))

    # 8. Gordon Rugg (2004)-Style Cardan Grille over a 6x6 Prefix/Mid/Suffix Table (resetting horizontal sweep per line!)
    prefs = ["qo", "ch", "sh", "ok", "ot", "da"]
    mids = ["ke", "te", "ee", "cth", "ckh", "o"]
    sufs = ["edy", "aiin", "dy", "ol", "or", "y"]
    rugg_lines = []
    for _ in range(1800):
        row = int(rng.integers(0, 6))
        col = int(rng.integers(0, 6))
        line_w = []
        for pos in range(9):
            # Grille steps rightward across table along the line, creating gentle drift but NO Ending->Onset domino!
            p = prefs[(row + pos) % 6] if rng.random() < 0.8 else ""
            m = mids[(col + pos // 2) % 6] if rng.random() < 0.75 else ""
            s = sufs[(row * 2 + col + pos) % 6]
            w = (p + m + s) or "daiin"
            line_w.append(w)
        rugg_lines.append(line_w)

    # 9. Noisy Line-Resetting Boundary-Domino FST (probabilistic 40% suffix->prefix bias within line, reset at line start!)
    dom_map = {
        "edy": ["qo", "qo", "ok", "ch"],
        "aiin": ["ch", "sh", "ok", "da"],
        "dy": ["qo", "da", "ch", "ok"],
        "ol": ["ch", "sh", "da", "da"],
        "or": ["ai", "ar", "ot", "sh"],
        "y": ["qo", "ot", "sh", "da"],
    }
    free_prefs = ["qo", "ch", "sh", "ok", "ot", "da", "ol", "or", "ai", "ar", "yk", "sa"]
    fst_lines = []
    for _ in range(1800):
        line_w = []
        prev_s = None
        for pos in range(9):
            if pos == 0 or prev_s is None:
                p = ["da", "da", "ys", "sa", "ok", "ch", "sh", "qo"][int(rng.integers(0, 8))]
            elif rng.random() < 0.42 and prev_s in dom_map:
                cands = dom_map[prev_s]
                p = cands[int(rng.integers(0, len(cands)))]
            else:
                p = free_prefs[int(rng.integers(0, len(free_prefs)))]
            m = mids[int(rng.integers(0, 6))] if rng.random() < 0.65 else ""
            s = "am" if (pos == 8 and rng.random() < 0.16) else sufs[int(rng.integers(0, 6))]
            prev_s = s
            line_w.append(p + m + s)
        fst_lines.append(line_w)

    return {
        "Voynich_MS408_Real": voy_lines,
        "Natural_Latin_Celsus": wrap_words_into_lines(lat_w),
        "Natural_OldItalian_Dante": wrap_words_into_lines(ita_w),
        "Natural_Chinese_Pinyin_Bencao": wrap_words_into_lines(zh_syls),
        "Latin_Plus_Scribal_Dittography": wrap_words_into_lines(scribal_lat),
        "Cipher_15c_Nomenclator_Plus_Nulls": wrap_words_into_lines(nom_stream),
        "Cipher_Abjad_Plus_Transposition": wrap_words_into_lines(abjad_stream),
        "Gen_Rugg_Cardan_Grille_Table": rugg_lines,
        "Gen_LineReset_Domino_FST": fst_lines,
    }


def run_exp16():
    print("\n=== EXP 16: 6-AXIS STRUCTURAL FINGERPRINT MAPPING ACROSS LANGUAGES, CIPHERS & GENERATORS ===")
    streams = synthesize_benchmark_streams()
    metric_names = [
        "char_h2_bits",
        "lag1_edge_excess_mi_bits",
        "lag2_to_lag1_mi_ratio",
        "line_wrap_retention_ratio",
        "self_valence_redup_spearman_r",
        "open_vocab_pos_domino_gain_bits",
    ]
    fps = {}
    for name, lns in streams.items():
        fps[name] = compute_6axis_fingerprint(lns)

    names = list(fps.keys())
    X = np.array([[fps[nm][mk] for mk in metric_names] for nm in names], dtype=np.float64)
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)
    voy_z = Xz[0]
    _, _, Vt = np.linalg.svd(Xz, full_matrices=False)
    coords_2d = Xz @ Vt[:2].T

    ranking = []
    for i, nm in enumerate(names):
        dist = float(np.linalg.norm(Xz[i] - voy_z))
        entry = {
            "stream": nm,
            "standardized_distance_to_voynich": round(dist, 3),
            "pca_2d": [round(float(coords_2d[i, 0]), 3), round(float(coords_2d[i, 1]), 3)],
            "metrics": fps[nm],
        }
        ranking.append(entry)
    ranking.sort(key=lambda d: d["standardized_distance_to_voynich"])

    for r in ranking:
        m = r["metrics"]
        print(
            f"  [16] {r['stream']:34s} | dist={r['standardized_distance_to_voynich']:4.2f} | "
            f"H2={m['char_h2_bits']:.2f}, Lag1MI={m['lag1_edge_excess_mi_bits']:.4f}, "
            f"WrapRet={m['line_wrap_retention_ratio']:.2f}, RedupR={m['self_valence_redup_spearman_r']:+.2f}, "
            f"PosDomGain={m['open_vocab_pos_domino_gain_bits']:+.3f}"
        )

    out = {
        "metric_axes": metric_names,
        "ranked_by_proximity_to_voynich": ranking,
    }
    (ROOT / "results/exp16_structural_fingerprints.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp16()
