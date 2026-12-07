#!/usr/bin/env python3
"""
Exp869 (Solid 1 — Track B): 1-Sheet K*=108 Concentric Volvelle vs 3 Classic
15th–16th-Century Historical Ciphers on the 5D Alphabet-Invariant Fingerprint
=============================================================================
Exp865-Exp868 proved that MS 408's 5D volvelle fingerprint is 100% invariant
across 4 transcribers and 3 distinct alphabets (EVA, FSG, Currier).

Here we test whether ANY classic 15th-16th century historical cipher applied
to real medieval Latin medical prose (Celsus De Medicina, N = 33,000 words)
can reproduce MS 408's 5D volvelle fingerprint:
  1. Plain Celsus Latin (unencrypted medical prose baseline)
  2. Alberti 1467 Polyalphabetic Disk (Leon Battista Alberti, De Cifris 1467:
     26-letter rotating disk shifting pointer periodically every 3 words)
  3. Vigenere / Bellaso Polyalphabetic (1553/1586: periodic keyword shift)
  4. 15th-Century Italian Homophonic Nomenclator (frequency-proportional
     1-to-many substitution over a 24-glyph cipher alphabet)

All 5 corpora are scored on the EXACT same 5D Alphabet-Invariant Volvelle
Fingerprint:
  - D1: Blind Odd->Even K*=108 <=Lev1 coverage (%)       [Gate >= 90%]
  - D2: Ring-2 Closed-Class Top-72 coverage (%)          [Gate >= 75%]
  - D3: Concentric Outer-to-Hub MI ratio I(1;3)/mean_hub [Gate <= 0.30]
  - D4: Within-Line R3(t)->R1(t+1) Seam Domino z-score   [Gate >= +30]
  - D5: Line-Wrap Seam Retention (%)                     [Gate <= 25%]
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    mutual_info,
    shannon_entropy,
    strip_with_rings,
)
from exp865_865exp_milestone_4transcriber_zl_it_fg_cd_volvelle_and_seam_replication import (
    load_trans_lines,
)

ALPHA26 = "abcdefghijklmnopqrstuvwxyz"


def encrypt_alberti_1467(words: list[str], seed: int = 1467) -> list[str]:
    """Alberti (1467) rotating disk: inner mixed alphabet shifts every 3 words."""
    rng = np.random.default_rng(seed)
    inner = list(ALPHA26)
    rng.shuffle(inner)
    inner_s = "".join(inner)
    out = []
    shift = 0
    for idx, w in enumerate(words):
        if idx % 3 == 0:
            shift = int(rng.integers(0, 26))
        cw = []
        for ch in w:
            if ch in ALPHA26:
                p = (ord(ch) - 97 + shift) % 26
                cw.append(inner_s[p])
        if cw:
            out.append("".join(cw))
    return out


def encrypt_vigenere(words: list[str], key: str = "medicina") -> list[str]:
    """Classic periodic Vigenere/Bellaso polyalphabetic cipher."""
    ks = [ord(c) - 97 for c in key]
    klen = len(ks)
    pos = 0
    out = []
    for w in words:
        cw = []
        for ch in w:
            if ch in ALPHA26:
                p = (ord(ch) - 97 + ks[pos % klen]) % 26
                cw.append(ALPHA26[p])
                pos += 1
        if cw:
            out.append("".join(cw))
    return out


def encrypt_homophonic_15c(words: list[str], seed: int = 1470) -> list[str]:
    """15th-century Italian diplomatic homophonic substitution (freq-balanced)."""
    rng = np.random.default_rng(seed)
    # 52-symbol homophonic pool (a-z + A-Z) allocated proportionally to Latin letter freq
    pool = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    cnt = Counter(c for w in words for c in w if c in ALPHA26)
    tot = sum(cnt.values())
    alloc = {}
    # At least 1 symbol per letter; remaining 26 distributed by frequency
    counts = {c: 1 for c in ALPHA26}
    rem = len(pool) - 26
    ranked = sorted(ALPHA26, key=lambda c: cnt[c], reverse=True)
    for c in ranked:
        extra = int(round(rem * cnt[c] / max(tot, 1)))
        counts[c] += extra
    # Adjust exact sum to 52
    while sum(counts.values()) > len(pool):
        c_max = max(counts, key=lambda k: counts[k])
        counts[c_max] -= 1
    while sum(counts.values()) < len(pool):
        c_top = ranked[0]
        counts[c_top] += 1
    rng.shuffle(pool)
    idx = 0
    for c in ALPHA26:
        alloc[c] = pool[idx : idx + counts[c]]
        idx += counts[c]
    out = []
    for w in words:
        cw = [alloc[ch][int(rng.integers(0, len(alloc[ch])))] for ch in w if ch in alloc]
        if cw:
            out.append("".join(cw))
    return out


def words_to_pseudo_lines(words: list[str], words_per_line: int = 8) -> list[tuple[str, bool, list[str]]]:
    """Partition flat words into realistic 8-word manuscript lines grouped into 40-line folios."""
    lines = []
    for li in range(0, len(words), words_per_line):
        chunk = words[li : li + words_per_line]
        if not chunk:
            continue
        f_idx = (li // words_per_line) // 40 + 1
        is_cont = ((li // words_per_line) % 40) > 0
        lines.append((f"f{f_idx}r", is_cont, chunk))
    return lines


def evaluate_5d_fingerprint(
    name: str,
    lines: list[tuple[str, bool, list[str]]],
    rng: np.random.Generator,
    n_perm: int = 100,
) -> dict:
    all_ws = [w for _, _, ws in lines for w in ws]
    fol_order = []
    seen = set()
    for f, _, _ in lines:
        if f not in seen:
            seen.add(f)
            fol_order.append(f)
    fol_idx = {f: i for i, f in enumerate(fol_order)}
    odd_ws = [w for f, _, ws in lines if fol_idx[f] % 2 == 0 for w in ws]
    evn_ws = [w for f, _, ws in lines if fol_idx[f] % 2 == 1 for w in ws]

    # D1: Blind Odd->Even K*=108 <=Lev1
    r1_o, r2_o, r3_o, gv_o = extract_volvelle_108(odd_ws, 18, 72, 18)
    alpha = "".join(sorted({c for w in all_ws for c in w}))
    ex_n = sum(1 for w in evn_ws if w in gv_o)
    out_t = {w for w in evn_ws if w not in gv_o}
    l1_map = {w: has_lev1_in_set(w, gv_o, alpha) for w in out_t}
    l1_n = sum(1 for w in evn_ws if w not in gv_o and l1_map[w])
    lev1_pct = round(100.0 * (ex_n + l1_n) / max(len(evn_ws), 1), 2)

    # D2 & D3: Ring-2 Top-72 & Outer-to-Hub MI Ratio
    r1_a, r2_a, r3_a, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_a if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_a if s], key=len, reverse=True)
    t_lines = [(f, ic, [strip_with_rings(w, r1_s, r3_s) for w in ws]) for f, ic, ws in lines]
    flat = [t for _, _, ts in t_lines for t in ts]

    c2 = Counter(st for _, st, _ in flat)
    h2 = round(shannon_entropy(c2), 3)
    top72_pct = round(100.0 * sum(c for _, c in c2.most_common(72)) / max(len(flat), 1), 2)
    mi12 = mutual_info([(p, st) for p, st, _ in flat])
    mi23 = mutual_info([(st, s) for _, st, s in flat])
    mi13 = mutual_info([(p, s) for p, _, s in flat])
    outer_ratio = round(mi13 / max(0.5 * (mi12 + mi23), 1e-6), 3)

    # D4 & D5: Within-line R3->R1 seam & Line-wrap retention
    in_pairs, wr_pairs = [], []
    for i, (f, ic, ts) in enumerate(t_lines):
        for j in range(len(ts) - 1):
            in_pairs.append((ts[j][2], ts[j + 1][0]))
        if i + 1 < len(t_lines):
            nf, nic, nts = t_lines[i + 1]
            if nf == f and nic and ts and nts:
                wr_pairs.append((ts[-1][2], nts[0][0]))

    def seam_z(pairs):
        if len(pairs) < 20:
            return 0.0, 0.0, 0.0
        obs = mutual_info(pairs)
        xs = [x for x, _ in pairs]
        ys = np.array([y for _, y in pairs])
        nulls = []
        for _ in range(n_perm):
            yp = rng.permutation(ys)
            nulls.append(mutual_info(list(zip(xs, yp.tolist()))))
        mu = float(np.mean(nulls))
        sd = max(float(np.std(nulls)), 1e-6)
        return obs - mu, (obs - mu) / sd, obs

    in_exc, in_z, _ = seam_z(in_pairs)
    wr_exc, wr_z, _ = seam_z(wr_pairs)
    wrap_ret = round(100.0 * wr_exc / in_exc, 1) if in_exc > 1e-4 else None

    gates = {
        "G1_blind_lev1_ge_90": bool(lev1_pct >= 90.0),
        "G2_top72_R2_ge_75": bool(top72_pct >= 75.0),
        "G3_outer_hub_le_030": bool(outer_ratio <= 0.30),
        "G4_seam_z_ge_30": bool(in_z >= 30.0),
        "G5_wrap_ret_le_25_with_seam": bool(in_z >= 30.0 and wrap_ret is not None and wrap_ret <= 25.0),
    }
    n_pass = sum(gates.values())
    return {
        "corpus": name,
        "n_tokens": len(all_ws),
        "blind_even_lev1_pct": lev1_pct,
        "H_R2_bits": h2,
        "top72_R2_pct": top72_pct,
        "outer_to_hub_ratio": outer_ratio,
        "seam_inline_excess_bits": round(in_exc, 5),
        "seam_inline_z": round(in_z, 2),
        "seam_wrap_z": round(wr_z, 2),
        "wrap_retention_pct": wrap_ret,
        "gates": gates,
        "gates_passed": n_pass,
        "gates_total": 5,
    }


def run_exp869() -> dict:
    print("=== Exp869 (Solid 1 — Track B): 1-Sheet Volvelle vs 3 Classic 15c-16c Ciphers (5D Fingerprint) ===")
    ms408_lines = load_trans_lines(ROOT / "data/ZL3b-n.txt")
    lat_name, lat_words = load_latin_benchmark(max_tokens=33000)
    print(f"  Latin benchmark loaded: {lat_name} ({len(lat_words)} tokens)")

    alb_words = encrypt_alberti_1467(lat_words)
    vig_words = encrypt_vigenere(lat_words, key="medicina")
    hom_words = encrypt_homophonic_15c(lat_words)

    rng = np.random.default_rng(869)
    corpora = [
        ("MS408_ZL3b", ms408_lines),
        ("Plain_Celsus_Latin", words_to_pseudo_lines(lat_words)),
        ("Alberti_1467_Disk", words_to_pseudo_lines(alb_words)),
        ("Vigenere_Polyalphabetic", words_to_pseudo_lines(vig_words)),
        ("Homophonic_15c_Nomenclator", words_to_pseudo_lines(hom_words)),
    ]

    results = {}
    for name, lns in corpora:
        r = evaluate_5d_fingerprint(name, lns, rng, n_perm=100)
        results[name] = r
        print(
            f"  [{name:26s}] Lev1={r['blind_even_lev1_pct']:5.2f}% | Top72={r['top72_R2_pct']:5.2f}% | "
            f"MI_rat={r['outer_to_hub_ratio']:.3f} | Seam_z={r['seam_inline_z']:+7.2f} | "
            f"Wrap={r['wrap_retention_pct']} | Gates={r['gates_passed']}/5"
        )

    ciphers_passing_all = sum(
        1 for k in ("Plain_Celsus_Latin", "Alberti_1467_Disk", "Vigenere_Polyalphabetic", "Homophonic_15c_Nomenclator")
        if results[k]["gates_passed"] == 5
    )
    max_cipher_gates = max(
        results[k]["gates_passed"]
        for k in ("Plain_Celsus_Latin", "Alberti_1467_Disk", "Vigenere_Polyalphabetic", "Homophonic_15c_Nomenclator")
    )

    out = {
        "experiment": "Exp869_1Sheet_Volvelle_vs_3_Classic_15c_16c_Ciphers_5D_Fingerprint",
        "latin_source": lat_name,
        "results": results,
        "ms408_gates_passed": results["MS408_ZL3b"]["gates_passed"],
        "max_control_or_cipher_gates_passed": max_cipher_gates,
        "ciphers_passing_all_5_gates": ciphers_passing_all,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp869_1sheet_volvelle_vs_3_classic_15c_16c_ciphers_5d_fingerprint.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp869()
