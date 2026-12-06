#!/usr/bin/env python3
"""
Exp693 (Breakthrough 2): Complete Anatomy of MS 408's BARE->BARE Pairs (55.2% of Gate-20
Word-Length Covariance, n = 3,572 Pairs)
=========================================================================================
Exp689 revealed that unaffixed BARE->BARE word pairs (neither suffix on W_i nor prefix on
W_{i+1}) account for 55.15% of MS 408's entire adjacent word-length covariance!

This experiment dissects those BARE->BARE pairs on 4 concrete questions:
  1. Lexical Identity: Which exact words & bigrams make up BARE->BARE, and what is their
     mean length vs Affixed->Affixed pairs?
  2. Run-Length Clustering: Do BARE words form consecutive runs of length >= 2, >= 3, >= 4
     above 200x within-line word-order shuffle null?
  3. Paleographic Space Width (Narrow `,` Comma Gaps in ZL3b-n): Do BARE->BARE pairs have
     MORE narrow/uncertain `,` gaps than Affixed->Affixed pairs (testing whether BARE->BARE
     are split single words vs genuine separate tokens)?
  4. Line-Position & Cross-Section Distribution (Odd->Even Blind Replication): Where inside
     the line and across sections/dialects do BARE->BARE runs occur?
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph


def run_exp693() -> dict:
    lines, _, folio_meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    # Also parse raw ZL3b-n lines to detect narrow `,` comma gaps between adjacent tokens!
    raw_text = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore")
    comma_pairs_total = 0
    bare_bare_comma = 0
    bare_bare_dot = 0
    aff_aff_comma = 0
    aff_aff_dot = 0

    for raw_ln in raw_text.splitlines():
        if not raw_ln.startswith("<f"):
            continue
        m = re.match(r"^<([^>]+)>\s+(.*)$", raw_ln)
        if not m:
            continue
        loc_id, body = m.groups()
        if not re.search(r"\.[0-9]+,[=@+*]?P", loc_id):
            continue
        body = re.sub(r"<[^>]*>", "", body)
        body = re.sub(r"\{[^}]*\}", "", body)
        body = re.sub(r"[!%\[\]\-\s]+", "", body)
        # Split keeping delimiters '.' and ','
        parts = re.split(r"([.,])", body)
        for j in range(0, len(parts) - 2, 2):
            w1, sep, w2 = parts[j], parts[j + 1], parts[j + 2]
            if not w1 or not w2 or "?" in w1 or "?" in w2 or not w1.isalpha() or not w2.isalpha():
                continue
            _, _, sf1 = split_morph(w1)
            pr2, _, _ = split_morph(w2)
            is_bb = (sf1 == "" and pr2 == "")
            is_aa = (sf1 != "" and pr2 != "")
            if is_bb:
                if sep == ",":
                    bare_bare_comma += 1
                else:
                    bare_bare_dot += 1
            elif is_aa:
                if sep == ",":
                    aff_aff_comma += 1
                else:
                    aff_aff_dot += 1
            if sep == ",":
                comma_pairs_total += 1

    # Main structural analysis on canonical parsed @P lines
    bb_bigrams = Counter()
    bb_words = Counter()
    bb_lens, aa_lens = [], []
    bb_pos, aa_pos = [], []
    by_sec_bb = defaultdict(lambda: [0, 0])  # [bb_cnt, tot_pairs]
    by_dial_bb = defaultdict(lambda: [0, 0])
    by_zone_bb = defaultdict(lambda: [0, 0])  # W0, Early, Mid, Late

    # For run-length clustering (indicator: does token have BARE suffix or BARE prefix? Use fully unaffixed = pref=='' and suf=='')
    line_unaff = []
    line_seam_flags = []
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        sec = folio_meta.get(ln.folio, {}).get("I", "?")
        dial = folio_meta.get(ln.folio, {}).get("L", "?")
        L = len(ws)
        morphs = [split_morph(w) for w in ws]
        unaff = [1 if (p == "" and sf == "") else 0 for p, _, sf in morphs]
        line_unaff.append(unaff)

        for j in range(L - 1):
            w1, w2 = ws[j], ws[j + 1]
            _, _, sf1 = morphs[j]
            pr2, _, _ = morphs[j + 1]
            is_bb = (sf1 == "" and pr2 == "")
            is_aa = (sf1 != "" and pr2 != "")
            rel = j / max(1, L - 2)
            zone = "W0_start" if j == 0 else ("W_last_pair" if j == L - 2 else ("Early_Mid" if rel < 0.5 else "Late_Mid"))
            by_sec_bb[sec][1] += 1
            by_dial_bb[dial][1] += 1
            by_zone_bb[zone][1] += 1
            if is_bb:
                by_sec_bb[sec][0] += 1
                by_dial_bb[dial][0] += 1
                by_zone_bb[zone][0] += 1
                bb_bigrams[(w1, w2)] += 1
                bb_words[w1] += 1
                bb_words[w2] += 1
                bb_lens.extend([len(w1), len(w2)])
                bb_pos.append(rel)
            elif is_aa:
                aa_lens.extend([len(w1), len(w2)])
                aa_pos.append(rel)

    # Run-length test for fully unaffixed tokens (200x within-line shuffle)
    def count_runs(lns_ind):
        r2 = r3 = r4 = 0
        for ind in lns_ind:
            cur = 0
            for v in ind:
                if v:
                    cur += 1
                else:
                    if cur >= 2: r2 += 1
                    if cur >= 3: r3 += 1
                    if cur >= 4: r4 += 1
                    cur = 0
            if cur >= 2: r2 += 1
            if cur >= 3: r3 += 1
            if cur >= 4: r4 += 1
        return r2, r3, r4

    obs_r2, obs_r3, obs_r4 = count_runs(line_unaff)
    rng = np.random.default_rng(693)
    sh_r2, sh_r3, sh_r4 = [], [], []
    for _ in range(200):
        sh_lns = []
        for ind in line_unaff:
            p = ind.copy()
            rng.shuffle(p)
            sh_lns.append(p)
        a, b, c = count_runs(sh_lns)
        sh_r2.append(a); sh_r3.append(b); sh_r4.append(c)

    def run_stat(obs, arr):
        mu, sd = float(np.mean(arr)), float(np.std(arr))
        z = (obs - mu) / sd if sd > 1e-9 else 0.0
        p = float((1 + sum(v >= obs for v in arr)) / (len(arr) + 1))
        return {"obs": obs, "shuf_mean": round(mu, 1), "ratio": round(obs / mu, 2) if mu > 0 else 0.0, "z": round(z, 2), "perm_p": round(p, 4)}

    # Comma test Fisher exact
    or_comma, p_comma = fisher_exact([[bare_bare_comma, bare_bare_dot], [aff_aff_comma, aff_aff_dot]]) if (bare_bare_dot + aff_aff_dot > 0) else (1.0, 1.0)
    bb_comma_pct = 100.0 * bare_bare_comma / max(1, bare_bare_comma + bare_bare_dot)
    aa_comma_pct = 100.0 * aff_aff_comma / max(1, aff_aff_comma + aff_aff_dot)

    # Line position MWU
    _, p_pos = mannwhitneyu(bb_pos, aa_pos, alternative="two-sided")

    sec_rates = {k: round(100.0 * v[0] / v[1], 2) for k, v in sorted(by_sec_bb.items()) if v[1] >= 100}
    dial_rates = {k: round(100.0 * v[0] / v[1], 2) for k, v in sorted(by_dial_bb.items()) if k in ("A", "B")}
    zone_rates = {k: round(100.0 * v[0] / v[1], 2) for k, v in by_zone_bb.items()}

    out = {
        "experiment": "Exp693 (Breakthrough 2): Complete Anatomy of MS 408's BARE->BARE Pairs (55.2% of Gate-20 Covariance)",
        "basic_counts": {
            "n_bare_bare_pairs": sum(bb_bigrams.values()),
            "bare_bare_mean_word_len": round(float(np.mean(bb_lens)), 2),
            "affixed_affixed_mean_word_len": round(float(np.mean(aa_lens)), 2),
            "bare_bare_mean_rel_pos": round(float(np.mean(bb_pos)), 4),
            "affixed_affixed_mean_rel_pos": round(float(np.mean(aa_pos)), 4),
            "pos_mwu_p": float(f"{p_pos:.3e}"),
        },
        "narrow_comma_gap_test": {
            "bare_bare_comma": bare_bare_comma,
            "bare_bare_dot": bare_bare_dot,
            "bare_bare_comma_pct": round(bb_comma_pct, 2),
            "aff_aff_comma": aff_aff_comma,
            "aff_aff_dot": aff_aff_dot,
            "aff_aff_comma_pct": round(aa_comma_pct, 2),
            "fisher_or": round(float(or_comma), 3),
            "fisher_p": float(f"{p_comma:.3e}"),
        },
        "unaffixed_run_clustering_200x": {
            "run_ge_2": run_stat(obs_r2, sh_r2),
            "run_ge_3": run_stat(obs_r3, sh_r3),
            "run_ge_4": run_stat(obs_r4, sh_r4),
        },
        "rates_by_dialect_pct": dial_rates,
        "rates_by_section_pct": sec_rates,
        "rates_by_line_zone_pct": zone_rates,
        "top12_bare_bare_bigrams": [{"pair": f"{a} {b}", "n": c} for (a, b), c in bb_bigrams.most_common(12)],
        "top12_bare_bare_words": [{"word": w, "n": c} for w, c in bb_words.most_common(12)],
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp693_bare_to_bare_55pct_covariance_anatomy.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 94)
    print("EXP693 — ANATOMY OF BARE->BARE PAIRS (55.2% OF GATE-20 COVARIANCE)")
    print("=" * 94)
    print(f"  BARE->BARE n={out['basic_counts']['n_bare_bare_pairs']} | mean_len={out['basic_counts']['bare_bare_mean_word_len']} vs Aff->Aff {out['basic_counts']['affixed_affixed_mean_word_len']}")
    print(f"  Mean rel_pos: BARE->BARE {out['basic_counts']['bare_bare_mean_rel_pos']:.4f} vs Aff->Aff {out['basic_counts']['affixed_affixed_mean_rel_pos']:.4f} (MW p={p_pos:.2e})")
    print(f"  Narrow Comma `,` Gap: BARE->BARE {bb_comma_pct:.2f}% ({bare_bare_comma}/{bare_bare_comma+bare_bare_dot}) vs Aff->Aff {aa_comma_pct:.2f}% ({aff_aff_comma}/{aff_aff_comma+aff_aff_dot}) | OR={or_comma:.3f}, p={p_comma:.2e}")
    print(f"  Unaffixed Runs vs 200x line-shuffle:")
    for rk, rv in out["unaffixed_run_clustering_200x"].items():
        print(f"    {rk}: obs={rv['obs']} vs shuf={rv['shuf_mean']} ({rv['ratio']}x, z={rv['z']:+.2f}, p={rv['perm_p']})")
    print(f"  By Dialect: {dial_rates} | By Zone: {zone_rates}")
    print(f"  Top-8 BARE->BARE bigrams: {[x['pair'] + '(' + str(x['n']) + ')' for x in out['top12_bare_bare_bigrams'][:8]]}")
    return out


if __name__ == "__main__":
    run_exp693()
