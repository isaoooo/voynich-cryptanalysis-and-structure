#!/usr/bin/env python3
"""
Exp1089 (Layer-4 Direct Test — 5 Object-Linked Label Vocabularies [@Lc, @Lf, @Ln, @Lz, @Ls]:
Lexical Independence Controlling Currier A/B, Length & a/e Vowels + Frequency-Matched Body-Slot Mapping):
Directly tests whether the 5 physical-object label vocabularies:
  - @Lc (Pharma containers/jars)
  - @Lf (Pharma plants/roots)
  - @Ln (Balneo nymphs)
  - @Lz (Zodiac circular labels)
  - @Ls (Astro/Cosmo star labels)
(1) remain lexically independent categories after controlling Currier A/B language, word length,
    and a/e vowels (testing Raw Word, No-a/e Consonant Skeleton, Affix-Stripped Stem, and No-a/e Stem),
    including length-stratified within-Currier-A @Lc vs @Lf permutation tests; and
(2) map preferentially onto specific body-text slots — Stars Q20 pure-interior 1st-half vs 2nd-half
    (linking to Exp1088), paragraph-initial P0, line-initial W0, line-final Wlast, and section bodies —
    strictly evaluated against corpus-frequency-matched non-hapax (freq >= 2) baselines.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        idx = order[r]
        val = min(prev, pvals[idx] * m / (r + 1))
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def char_bg_vec(words: list[str], bg_vocab: list[str]) -> np.ndarray:
    idx = {b: i for i, b in enumerate(bg_vocab)}
    v = np.zeros(len(bg_vocab), dtype=float)
    for w in words:
        s = f"^{w}$"
        for i in range(len(s) - 1):
            b = s[i:i + 2]
            if b in idx:
                v[idx[b]] += 1.0
    tot = v.sum()
    return v / tot if tot > 0 else v


def stratified_perm_jsd_test(
    items: list[tuple[str, str, str]],  # (group_label, stratum_key, token_str)
    bg_vocab: list[str],
    rng: np.random.Generator,
    n_perm: int = 2000,
) -> dict:
    """
    Computes mean pairwise squared JSD across groups on character-bigram distributions,
    and tests significance via n_perm permutations strictly WITHIN each stratum_key
    (e.g., Currier_Language x Length_Bin).
    """
    groups = sorted({g for g, _, _ in items})
    g_idx = {g: i for i, g in enumerate(groups)}
    G = len(groups)
    B = len(bg_vocab)
    b_idx = {b: i for i, b in enumerate(bg_vocab)}

    # Precompute bigram count row for each token
    tok_rows = np.zeros((len(items), B), dtype=float)
    g_arr = np.zeros(len(items), dtype=int)
    strata = defaultdict(list)
    for i, (g, st, w) in enumerate(items):
        g_arr[i] = g_idx[g]
        strata[st].append(i)
        s = f"^{w}$"
        for k in range(len(s) - 1):
            bg = s[k:k + 2]
            if bg in b_idx:
                tok_rows[i, b_idx[bg]] += 1.0

    def mean_pair_jsd(ga: np.ndarray) -> float:
        dists = []
        for gi in range(G):
            v = tok_rows[ga == gi].sum(axis=0) + 1e-6
            v /= v.sum()
            dists.append(v)
        jsds = []
        for a in range(G):
            for b in range(a + 1, G):
                jsds.append(float(jensenshannon(dists[a], dists[b]) ** 2))
        return float(np.mean(jsds)) if jsds else 0.0

    obs = mean_pair_jsd(g_arr)
    nulls = []
    strata_indices = [np.array(idxs, dtype=int) for idxs in strata.values() if len(idxs) > 1]
    for _ in range(n_perm):
        gp = g_arr.copy()
        for idxs in strata_indices:
            gp[idxs] = rng.permutation(gp[idxs])
        nulls.append(mean_pair_jsd(gp))
    na = np.array(nulls)
    z = float((obs - na.mean()) / (na.std() + 1e-12))
    p = float((np.sum(na >= obs - 1e-15) + 1) / (n_perm + 1))
    return {
        "n_tokens": len(items),
        "n_groups": G,
        "groups": groups,
        "obs_mean_jsd_bits": round(obs / np.log(2), 5),
        "null_mean_jsd_bits": round(float(na.mean()) / np.log(2), 5),
        "z_score": round(z, 2),
        "p_perm": float(f"{p:.4e}"),
    }


def run_exp1089() -> dict:
    print("=== Exp1089 (Layer-4 Direct Test): 5 Object-Linked Label Vocabularies Independence & Frequency-Matched Body-Slot Mapping ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def peel_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st if st else w

    def no_ae(w: str) -> str:
        s = re.sub(r"[ae]", "", w)
        return s if s else "<V>"

    def peel_no_ae_stem(w: str) -> str:
        return no_ae(peel_stem(w))

    def len_bin(w: str) -> str:
        L = len(w)
        if L <= 4:
            return "L<=4"
        if L <= 6:
            return "L5-6"
        return "L7+"

    # 1. Extract the 5 object-linked label vocabularies from ZL3b-n.txt directly by locus code
    raw_txt = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore")
    # Build folio -> Currier language map from fmeta
    cur_lang = {f: (m.get("L", "?") if isinstance(m, dict) else getattr(m, "language", "?")) for f, m in fmeta.items()}

    target_map = {"Lc": "@Lc", "Lf": "@Lf", "Ln": "@Ln", "Lz": "@Lz", "Ls": "@Ls"}
    label_records = []  # (cat, currier, word)
    for ln in raw_txt.splitlines():
        m = re.match(r"^<(f\d+[rv]\d*)\.\d+,([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        # Match locus ending in Lc, Lf, Ln, Lz, Ls
        cat = None
        for code, cname in target_map.items():
            if loc.endswith(code):
                cat = cname
                break
        if cat is None:
            continue
        # Clean IVTFF comments/uncertain tags
        clean = re.sub(r"<[^>]*>", " ", body)
        clean = re.sub(r"\{[^}]*\}", "", clean)
        clean = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", clean)
        clean = re.sub(r"[!,?*%]", "", clean)
        ws = [w for w in re.split(r"[.\s]+", clean.strip()) if re.match(r"^[a-z]+$", w)]
        lang = cur_lang.get(fol, "?")
        for w in ws:
            label_records.append((cat, lang, w))

    cat_counts = Counter(c for c, _, _ in label_records)
    cat_lang_counts = {c: dict(Counter(l for cc, l, _ in label_records if cc == c)) for c in sorted(cat_counts)}
    print("  Label token counts:", dict(cat_counts))
    print("  Label Currier breakdown:", cat_lang_counts)

    rng = np.random.default_rng(1089)

    # Part 1: Lexical Independence Tests across 4 representations
    # (A) 5-way stratified by Length_Bin (and separately by Currier x Length_Bin)
    # (B) Pairwise within-Currier-A: @Lc vs @Lf (stratified by Length_Bin)
    # (C) Pairwise @Lz vs @Ls (both Astro/Zodiac, stratified by Currier x Length_Bin)
    # (D) Pairwise @Ln vs @Ls (stratified by Length_Bin)
    reprs = [
        ("Raw_Word", lambda w: w),
        ("NoAE_Skeleton", no_ae),
        ("Affix_Stripped_Stem", peel_stem),
        ("NoAE_Stripped_Stem", peel_no_ae_stem),
    ]
    part1_results = {}
    for rname, fn in reprs:
        # Build top-80 char bigrams for this representation
        bg_c = Counter()
        for _, _, w in label_records:
            s = f"^{fn(w)}$"
            for i in range(len(s) - 1):
                bg_c[s[i:i + 2]] += 1
        bg_vocab = [b for b, _ in bg_c.most_common(80)]

        # 5-way controlling Length_Bin
        items_5w_len = [(c, len_bin(w), fn(w)) for c, _, w in label_records]
        res_5w_len = stratified_perm_jsd_test(items_5w_len, bg_vocab, rng, n_perm=2000)

        # 5-way controlling Currier x Length_Bin
        items_5w_cl = [(c, f"{l}_{len_bin(w)}", fn(w)) for c, l, w in label_records]
        res_5w_cl = stratified_perm_jsd_test(items_5w_cl, bg_vocab, rng, n_perm=2000)

        # Within-Currier-A @Lc vs @Lf controlling Length_Bin
        items_lclf = [(c, len_bin(w), fn(w)) for c, l, w in label_records if c in ("@Lc", "@Lf") and l == "A"]
        res_lclf = stratified_perm_jsd_test(items_lclf, bg_vocab, rng, n_perm=2000)

        # @Lz vs @Ls controlling Currier x Length_Bin
        items_lzls = [(c, f"{l}_{len_bin(w)}", fn(w)) for c, l, w in label_records if c in ("@Lz", "@Ls")]
        res_lzls = stratified_perm_jsd_test(items_lzls, bg_vocab, rng, n_perm=2000)

        part1_results[rname] = {
            "five_way_ctrl_length": res_5w_len,
            "five_way_ctrl_currier_and_length": res_5w_cl,
            "lc_vs_lf_within_curA_ctrl_length": res_lclf,
            "lz_vs_ls_ctrl_currier_and_length": res_lzls,
        }
        print(
            f"  [Part1 {rname:20s}] 5-way(len) z={res_5w_len['z_score']:+.2f} (p={res_5w_len['p_perm']:.4f}) | "
            f"5-way(Cur+Len) z={res_5w_cl['z_score']:+.2f} (p={res_5w_cl['p_perm']:.4f}) | "
            f"@Lc vs @Lf (CurA+Len) z={res_lclf['z_score']:+.2f} (p={res_lclf['p_perm']:.4f}) | "
            f"@Lz vs @Ls z={res_lzls['z_score']:+.2f} (p={res_lzls['p_perm']:.4f})"
        )

    # Part 2: Body-Slot Mapping with Frequency-Matched Non-Hapax Baselines
    # Build body token table with exact slot flags
    # First identify Q20 pure-interior 1st-half vs 2nd-half tokens
    q20_para_lines = []
    cur_l, cur_f = [], None
    for r in lines:
        if r.locus_class != "P" or not (r.section == "S" and r.quire == "T"):
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or r.folio != cur_f:
            if cur_l:
                q20_para_lines.append(cur_l)
            cur_l = [ws]; cur_f = r.folio
        else:
            cur_l.append(ws)
    if cur_l:
        q20_para_lines.append(cur_l)

    q20_h1_toks, q20_h2_toks = [], []
    for l_list in q20_para_lines:
        if len(l_list) >= 3:
            inter = [w for ln in l_list[1:-1] for w in ln]
            if len(inter) >= 10:
                m = len(inter) // 2
                q20_h1_toks.extend(inter[:m])
                q20_h2_toks.extend(inter[m:])

    # Collect all prose tokens with slot indicators
    prose_slots = []  # (word, section, currier, is_p0, is_w0, is_wlast)
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        sec = r.section
        lang = cur_lang.get(r.folio, "?")
        for i, w in enumerate(ws):
            prose_slots.append((
                w, sec, lang,
                bool(r.is_para_start_line and i == 0),
                bool(i == 0),
                bool(i == len(ws) - 1),
            ))

    def fbin(f: int) -> int:
        return int(round(np.log2(max(f, 1))))

    part2_results = {}
    all_slot_tests_flat = []

    for rname, fn in [("Raw_Word", lambda w: w), ("NoAE_Skeleton", no_ae), ("Affix_Stripped_Stem", peel_stem)]:
        # Count corpus frequencies in prose
        body_freq = Counter(fn(w) for w, *_ in prose_slots)
        # Per-type slot occurrence counts in prose
        type_tot = Counter()
        type_p0 = Counter()
        type_w0 = Counter()
        type_wlast = Counter()
        type_sec_s = Counter()
        type_sec_b = Counter()
        type_sec_ha = Counter()
        for w, sec, lang, is_p0, is_w0, is_wl in prose_slots:
            t = fn(w)
            type_tot[t] += 1
            if is_p0: type_p0[t] += 1
            if is_w0: type_w0[t] += 1
            if is_wl: type_wlast[t] += 1
            if sec == "S": type_sec_s[t] += 1
            if sec == "B": type_sec_b[t] += 1
            if sec == "H" and lang == "A": type_sec_ha[t] += 1

        q20_h1_c = Counter(fn(w) for w in q20_h1_toks)
        q20_h2_c = Counter(fn(w) for w in q20_h2_toks)

        # Build frequency-binned pool of non-hapax body types (body_freq >= 2)
        nonhapax_types = [t for t, f in body_freq.items() if f >= 2 and t != "<V>"]
        bin_pool = defaultdict(list)
        for t in nonhapax_types:
            bin_pool[fbin(body_freq[t])].append(t)

        def sample_fm_types(types_in: list[str], n_mult: int = 10) -> list[str]:
            out_t = []
            for t in types_in:
                b = fbin(body_freq[t])
                pool = None
                for d in (0, 1, -1, 2, -2):
                    if bin_pool.get(b + d):
                        pool = bin_pool[b + d]
                        break
                if pool:
                    for _ in range(n_mult):
                        out_t.append(pool[int(rng.integers(len(pool)))])
            return out_t

        part2_results[rname] = {}
        for cat in ["@Lc", "@Lf", "@Ln", "@Lz", "@Ls"]:
            cat_types_all = sorted({fn(w) for c, _, w in label_records if c == cat and fn(w) != "<V>"})
            cat_nh = [t for t in cat_types_all if body_freq[t] >= 2]
            fm_nh = sample_fm_types(cat_nh, n_mult=10)

            def slot_test(name_s: str, hit_c: Counter, tot_c: Counter) -> dict:
                oh = sum(hit_c[t] for t in cat_nh)
                ot = sum(tot_c[t] for t in cat_nh)
                bh = sum(hit_c[t] for t in fm_nh)
                bt = sum(tot_c[t] for t in fm_nh)
                r1 = oh / max(ot, 1); r2 = bh / max(bt, 1)
                if ot > 0 and bt > 0:
                    _, p2s = fisher_exact([[oh, ot - oh], [bh, bt - bh]], alternative="two-sided")
                else:
                    p2s = 1.0
                rec = {
                    "repr": rname, "label_cat": cat, "slot": name_s,
                    "n_label_nh_types": len(cat_nh),
                    "obs_hits": int(oh), "obs_total": int(ot), "obs_pct": round(100.0 * r1, 2),
                    "fm_hits": int(bh), "fm_total": int(bt), "fm_pct": round(100.0 * r2, 2),
                    "ratio_vs_fm": round(r1 / max(r2, 1e-9), 3),
                    "p_2sided": float(f"{p2s:.4e}"),
                }
                all_slot_tests_flat.append(rec)
                return rec

            # Q20 2nd-half share among Q20 pure-interior tokens (H2 / (H1+H2))
            q20_tot_c = Counter({t: q20_h1_c[t] + q20_h2_c[t] for t in set(q20_h1_c) | set(q20_h2_c)})

            part2_results[rname][cat] = {
                "n_unique_types_total": len(cat_types_all),
                "n_nonhapax_in_body": len(cat_nh),
                "q20_interior_2nd_half_share": slot_test("Q20_2ndHalf_Share", q20_h2_c, q20_tot_c),
                "body_p0_share": slot_test("Body_P0", type_p0, type_tot),
                "body_w0_share": slot_test("Body_W0", type_w0, type_tot),
                "body_wlast_share": slot_test("Body_Wlast", type_wlast, type_tot),
                "section_stars_share": slot_test("Sec_StarsQ20", type_sec_s, type_tot),
                "section_balneo_share": slot_test("Sec_BalneoQ13", type_sec_b, type_tot),
                "section_herbalA_share": slot_test("Sec_HerbalA", type_sec_ha, type_tot),
            }

    # Global BH-FDR across all Part 2 slot tests
    qs = bh_fdr([r["p_2sided"] for r in all_slot_tests_flat])
    for r, q in zip(all_slot_tests_flat, qs):
        r["q_bh"] = round(q, 4)

    n_bh_all = sum(1 for r in all_slot_tests_flat if r["q_bh"] < 0.05)
    q20_tests = [r for r in all_slot_tests_flat if r["slot"] == "Q20_2ndHalf_Share"]
    n_bh_q20 = sum(1 for r in q20_tests if r["q_bh"] < 0.05)
    print(f"  [Part2 Body-Slot Mapping] Total tests={len(all_slot_tests_flat)}, BH-FDR<0.05={n_bh_all} | Q20 1st-vs-2nd half tests={len(q20_tests)}, BH-FDR<0.05={n_bh_q20}")
    print("  Top 8 Part 2 slot hits (by p_2sided):")
    for r in sorted(all_slot_tests_flat, key=lambda x: x["p_2sided"])[:8]:
        print(
            f"    {r['repr']:19s} {r['label_cat']} -> {r['slot']:16s}: {r['obs_hits']}/{r['obs_total']} ({r['obs_pct']}%) vs FM {r['fm_pct']}% ({r['ratio_vs_fm']:.2f}x, p={r['p_2sided']:.2e}, q={r['q_bh']:.4f})"
        )
    print("  Q20 1st-vs-2nd half tests (NoAE_Skeleton & Affix_Stripped_Stem):")
    for r in q20_tests:
        if r["repr"] in ("Raw_Word", "NoAE_Skeleton", "Affix_Stripped_Stem"):
            print(
                f"    {r['repr']:19s} {r['label_cat']}: H2={r['obs_hits']}/{r['obs_total']} ({r['obs_pct']}%) vs FM {r['fm_pct']}% ({r['ratio_vs_fm']:.2f}x, p={r['p_2sided']:.3f}, q={r['q_bh']:.3f})"
            )

    out = {
        "experiment": "Exp1089",
        "title": "5 Object-Linked Label Vocabularies (@Lc, @Lf, @Ln, @Lz, @Ls): Lexical Independence & Frequency-Matched Body-Slot Mapping",
        "label_token_counts": dict(cat_counts),
        "label_currier_breakdown": cat_lang_counts,
        "part1_lexical_independence": part1_results,
        "part2_body_slot_mapping": part2_results,
        "part2_summary": {
            "n_total_tests": len(all_slot_tests_flat),
            "n_bh_fdr_005": n_bh_all,
            "n_q20_half_tests": len(q20_tests),
            "n_q20_half_bh_005": n_bh_q20,
            "top_10_hits": sorted(all_slot_tests_flat, key=lambda x: x["p_2sided"])[:10],
        },
    }
    out_path = ROOT / "results/exp1089_five_object_label_vocab_independence_and_body_slot_mapping.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1089()
