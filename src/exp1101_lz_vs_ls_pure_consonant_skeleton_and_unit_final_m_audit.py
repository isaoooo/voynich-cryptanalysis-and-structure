#!/usr/bin/env python3
"""
Exp1101 (Layer-4 Deep Dissection — `@Lz` vs `@Ls` Pure Consonant Skeleton `NoAEOY` / `NoAEOYI`
Driver Decomposition & Cross-Sectional `-m` Unit-Final vs Physical-Line-End Audit):
Follows up Exp1098 (where `@Lz` vs `@Ls` FolioBlock z=+4.29 and Zodiac solar declination
rho=-0.765 survived complete `ch`/`sh` token exclusion) with two decisive audits:
  1. Part 1 (Character-by-Character Decomposition & Pure Consonant Skeleton):
     - Ranks every residual character (`o, y, k, t, p, f, d, l, r, s, m, n, i`, etc.) by its
       exact Fisher/BH-FDR difference between `@Lz` and `@Ls` after `ch`/`sh` removal.
     - Strips ALL vowel/ending-like characters (`a, e, o, y`, plus strict `a, e, o, y, i` and
       `-m` exclusion) to test whether `@Lz` vs `@Ls` separation AND the Zodiac 12-month solar
       declination correlation SURVIVE or COLLAPSE on the pure consonant skeleton!
  2. Part 2 (`-m` Ending: Physical Line-End vs Standalone Unit-Final Audit):
     - Compares exact `-m` ending rates across ALL label & prose unit types in MS 408:
       isolated 1-word labels (`@Lz`, `&Lz 1-word`, `@Ls`, `@Lf`, `@Lc`, all `@L` 1-word),
       multi-word label final vs non-final, 1-word prose lines/paragraphs, normal prose `Wlast`
       (Full, Stars Q20, Herbal-A, Balneo Q13), paragraph-final `=P` last word, `Pre-<->`,
       and regular prose `Interior`.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1094_lz_vs_ls_tag_confound_folio_block_lofo_and_bigram_drivers import (
    bh_fdr,
    folio_block_perm_jsd,
    lofo_ridge_auroc,
    perm_jsd_tokens,
)


def run_exp1101() -> dict:
    print("=== Exp1101 (Layer-4 Deep Dissection): @Lz vs @Ls Pure Consonant Skeleton (NoAEOY) & Cross-Sectional `-m` Unit-Final Audit ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def peel_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st if st else w

    def peel_no_ae(w: str) -> str:
        s = re.sub(r"[ae]", "", peel_stem(w))
        return s if s else "<V>"

    def peel_no_aeoy(w: str) -> str:
        s = re.sub(r"[aeoy]", "", peel_stem(w))
        return s if s else "<V>"

    def peel_no_aeoy_nochsh(w: str) -> str:
        s = re.sub(r"[cs]h", "", peel_stem(w))
        s = re.sub(r"[aeoy]", "", s)
        return s if s else "<V>"

    def peel_no_aeoyi(w: str) -> str:
        s = re.sub(r"[aeoyi]", "", peel_stem(w))
        return s if s else "<V>"

    def peel_no_aeoy_nom(w: str) -> str:
        s = re.sub(r"[aeoy]", "", peel_stem(w))
        s = re.sub(r"m$", "", s)
        return s if s else "<V>"

    def len_bin(w: str) -> str:
        L = len(w)
        return "L<=4" if L <= 4 else ("L5-6" if L <= 6 else "L7+")

    cur_lang = {f: (m.get("L", "?") if isinstance(m, dict) else getattr(m, "language", "?")) for f, m in fmeta.items()}
    prose_A_ws = [t.word for r in lines if r.locus_class == "P" and cur_lang.get(r.folio) == "A" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    prose_B_ws = [t.word for r in lines if r.locus_class == "P" and cur_lang.get(r.folio) == "B" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]

    raw_txt = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore")
    def clean_ws(seg: str) -> list[str]:
        c = re.sub(r"<[^>]*>|\{[^}]*\}|[!,?*%]", " ", seg)
        c = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", c)
        return [w for w in re.split(r"[.\s]+", c.strip()) if re.match(r"^[a-z]+$", w)]

    recs = []
    for ln in raw_txt.splitlines():
        m = re.match(r"^<(f\d+[rv]\d*)\.\d+,([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if loc.endswith("Lz"):
            cat = "@Lz"
        elif loc.endswith("Ls"):
            cat = "@Ls"
        else:
            continue
        tp = loc[0]
        for w in clean_ws(body):
            recs.append((cat, tp, fol, w))

    # --- PART 1A: Character-by-character contribution after `ch`/`sh` token exclusion ---
    no_chsh_recs = [r for r in recs if "ch" not in r[3] and "sh" not in r[3]]
    lz_ch, ls_ch = Counter(), Counter()
    for cat, _, _, w in no_chsh_recs:
        st = peel_no_ae(w)
        if st == "<V>":
            continue
        if cat == "@Lz":
            lz_ch.update(st)
        else:
            ls_ch.update(st)
    nlz_c, nls_c = max(sum(lz_ch.values()), 1), max(sum(ls_ch.values()), 1)
    char_rows = []
    for ch in sorted(set(lz_ch) | set(ls_ch)):
        if lz_ch[ch] + ls_ch[ch] < 5:
            continue
        a, c = ls_ch[ch], lz_ch[ch]
        _, pv = fisher_exact([[a, nls_c - a], [c, nlz_c - c]], alternative="two-sided")
        char_rows.append({
            "char": ch, "is_vowel_oy": ch in ("o", "y"),
            "ls_cnt": a, "ls_pct": round(100.0 * a / nls_c, 2),
            "lz_cnt": c, "lz_pct": round(100.0 * c / nlz_c, 2),
            "diff_ls_minus_lz_pp": round(100.0 * a / nls_c - 100.0 * c / nlz_c, 2),
            "p": float(f"{pv:.4e}"),
        })
    cqs = bh_fdr([r["p"] for r in char_rows])
    for r, q in zip(char_rows, cqs):
        r["q_bh"] = round(q, 4)
    char_rows.sort(key=lambda z: z["p"])
    print("  [Part 1A: Residual Char Drivers after Drop_CHSH_NoAE]")
    for r in char_rows[:8]:
        print(f"    char='{r['char']}' (oy={r['is_vowel_oy']}): @Ls={r['ls_pct']:5.2f}% ({r['ls_cnt']:3d}) vs @Lz={r['lz_pct']:5.2f}% ({r['lz_cnt']:3d}) | diff={r['diff_ls_minus_lz_pp']:+6.2f}pp | p={r['p']:.2e}, q={r['q_bh']:.4f}")

    # --- PART 1B: Progressive Vowel/Ending Stripping (`NoAEOY`, `NoAEOYI`, `NoAEOY_NoM`) ---
    rng = np.random.default_rng(1101)
    zod_order = ["f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"]
    zod_decl = [-8.0, 4.0, 4.0, 16.0, 16.0, 23.0, 21.0, 14.0, 2.0, -10.0, -19.0, -23.0]

    conditions = [
        ("DropCHSH_NoAE_Ref", peel_no_ae, True),
        ("StripCHSH_NoAEOY_PureCons", peel_no_aeoy_nochsh, False),
        ("DropCHSH_NoAEOY_PureCons", peel_no_aeoy, True),
        ("DropCHSH_NoAEOYI_StrictCons", peel_no_aeoyi, True),
        ("DropCHSH_NoAEOY_NoM_PureCons", peel_no_aeoy_nom, True),
    ]
    part1b = {}
    print("\n  [Part 1B: Pure Consonant Skeleton Ablation]")
    for cname, fn, drop_chsh in conditions:
        sub = [r for r in recs if (not drop_chsh) or ("ch" not in r[3] and "sh" not in r[3])]
        cA = Counter(fn(w) for w in prose_A_ws)
        cB = Counter(fn(w) for w in prose_B_ws)
        nA, nB = len(prose_A_ws), len(prose_B_ws)

        tok_data = []
        for cat, tp, fol, w in sub:
            t = fn(w)
            a, b = cA[t], cB[t]
            lor = float(np.log2(((a + 0.5) / (nA + 1.0)) / ((b + 0.5) / (nB + 1.0))))
            tok_data.append((1 if cat == "@Ls" else 0, tp, fol, w, t, lor, (a + b) >= 1))

        seen_lors = np.array([x[5] for x in tok_data if x[6]])
        q25, q50, q75 = np.percentile(seen_lors, [25, 50, 75]) if len(seen_lors) >= 8 else (-0.5, 0.0, 0.5)
        def lbin(lor, inp):
            if not inp: return "UNSEEN"
            return "Q1" if lor <= q25 else ("Q2" if lor <= q50 else ("Q3" if lor <= q75 else "Q4"))

        bg_c = Counter()
        for x in tok_data:
            s = f"^{x[4]}$"
            for i in range(len(s) - 1):
                bg_c[s[i:i + 2]] += 1
        bg_vocab = [b for b, _ in bg_c.most_common(60)]
        b_idx = {b: i for i, b in enumerate(bg_vocab)}

        res_all = perm_jsd_tokens([(x[0], f"{len_bin(x[3])}_{lbin(x[5], x[6])}", x[4]) for x in tok_data], bg_vocab, rng, n_perm=5000)
        res_iso = perm_jsd_tokens([(x[0], f"{len_bin(x[3])}_{lbin(x[5], x[6])}", x[4]) for x in tok_data if x[1] == "@"], bg_vocab, rng, n_perm=5000)

        f_agg = defaultdict(lambda: np.zeros(len(bg_vocab), dtype=float))
        for x in tok_data:
            s = f"^{x[4]}$"
            for i in range(len(s) - 1):
                if s[i:i + 2] in b_idx:
                    f_agg[(x[2], x[0])][b_idx[s[i:i + 2]]] += 1.0
        res_fblk = folio_block_perm_jsd([(f, y, v) for (f, y), v in sorted(f_agg.items())], rng, n_perm=5000)

        X_base = np.array([[x[5], float(x[6]), float(len(x[3]))] for x in tok_data], dtype=float)
        X_bg = np.zeros((len(tok_data), min(40, len(bg_vocab))), dtype=float)
        for i, x in enumerate(tok_data):
            s = f"^{x[4]}$"
            for k in range(len(s) - 1):
                bg = s[k:k + 2]
                if bg in b_idx and b_idx[bg] < 40:
                    X_bg[i, b_idx[bg]] += 1.0
        yv = np.array([x[0] for x in tok_data], dtype=int)
        fl = [x[2] for x in tok_data]
        lofo_b = lofo_ridge_auroc(X_base, yv, fl, alpha=1.0)
        lofo_f = lofo_ridge_auroc(np.hstack([X_base, X_bg]), yv, fl, alpha=5.0)

        # Bigram BH-FDR & Zodiac declination
        lz_b, ls_b = Counter(), Counter()
        for x in tok_data:
            s = f"^{x[4]}$"
            bgs = [s[i:i + 2] for i in range(len(s) - 1)]
            if x[0] == 0: lz_b.update(bgs)
            else: ls_b.update(bgs)
        nlz_b, nls_b = max(sum(lz_b.values()), 1), max(sum(ls_b.values()), 1)
        cands = [b for b in set(lz_b) | set(ls_b) if lz_b[b] + ls_b[b] >= 8]
        brows = []
        for b in cands:
            a, c = ls_b[b], lz_b[b]
            _, pv = fisher_exact([[a, nls_b - a], [c, nlz_b - c]], alternative="two-sided")
            brows.append({"bigram": b, "ls_pct": round(100.0 * a / nls_b, 2), "lz_pct": round(100.0 * c / nlz_b, 2), "p": float(f"{pv:.4e}")})
        bqs = bh_fdr([r["p"] for r in brows])
        for r, q in zip(brows, bqs):
            r["q_bh"] = round(q, 4)
        n_bh = sum(1 for r in brows if r["q_bh"] < 0.05)

        bw = {r["bigram"]: np.log2((r["ls_pct"] + 0.1) / (r["lz_pct"] + 0.1)) for r in brows}
        m_sc = []
        for fol in zod_order:
            ts = [x[4] for x in tok_data if x[0] == 0 and x[2] == fol]
            vals = [float(np.mean([bw.get(f"^{t}$"[i:i + 2], 0.0) for i in range(len(t) + 1)])) for t in ts if t]
            m_sc.append(float(np.mean(vals)) if vals else 0.0)
        rho_d, p_d = spearmanr(zod_decl, m_sc)

        part1b[cname] = {
            "n_lz": int(np.sum(yv == 0)), "n_ls": int(np.sum(yv == 1)),
            "all_ctrl_len_curAB": res_all,
            "isolated_ctrl_len_curAB": res_iso,
            "folio_block_perm": res_fblk,
            "lofo_auroc_base": round(lofo_b, 4),
            "lofo_auroc_full": round(lofo_f, 4),
            "lofo_delta": round(lofo_f - lofo_b, 4),
            "n_bigrams_bh_005": n_bh,
            "top_5_bigrams": sorted(brows, key=lambda z: z["p"])[:5],
            "zodiac_decl_rho": round(float(rho_d), 4),
            "zodiac_decl_p": round(float(p_d), 4),
        }
        print(
            f"    [{cname:28s} Lz={np.sum(yv==0):3d}, Ls={np.sum(yv==1):2d}] All z={res_all['z_score']:+.2f} (p={res_all['p_perm']:.4f}) | "
            f"Iso z={res_iso['z_score']:+.2f} (p={res_iso['p_perm']:.4f}) | FBlk z={res_fblk['z_score']:+.2f} (p={res_fblk['p_perm']:.4f}) | "
            f"LOFO {lofo_b:.3f}->{lofo_f:.3f} | BH={n_bh}/{len(brows)} | ZodDecl rho={rho_d:+.3f} (p={p_d:.3f})"
        )

    # --- PART 2: Cross-Sectional `-m` Ending Audit (Standalone Unit-Final vs Physical Line-End) ---
    cats_m = defaultdict(list)
    for ln in raw_txt.splitlines():
        m = re.match(r"^<(f\d+[rv]\d*)\.\d+,([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        ws = clean_ws(body)
        if not ws:
            continue
        fnum = int(re.search(r"\d+", fol).group())
        # Label loci
        if "L" in loc:
            is_1w = (len(ws) == 1)
            if loc.endswith("Lz"):
                if loc.startswith("@") and is_1w: cats_m["Label_@Lz_1word"].extend(ws)
                elif loc.startswith("&") and is_1w: cats_m["Label_&Lz_1word"].extend(ws)
                elif not is_1w:
                    cats_m["Label_Lz_multi_final"].append(ws[-1])
                    cats_m["Label_Lz_multi_nonfinal"].extend(ws[:-1])
            elif loc.endswith("Ls"):
                if is_1w: cats_m["Label_@Ls_1word"].extend(ws)
                else:
                    cats_m["Label_Ls_multi_final"].append(ws[-1])
                    cats_m["Label_Ls_multi_nonfinal"].extend(ws[:-1])
            elif loc.endswith("Lf"):
                if is_1w: cats_m["Label_@Lf_1word"].extend(ws)
                else:
                    cats_m["Label_Lf_multi_final"].append(ws[-1])
                    cats_m["Label_Lf_multi_nonfinal"].extend(ws[:-1])
            elif loc.endswith("Lc"):
                if is_1w: cats_m["Label_@Lc_1word"].extend(ws)
                else:
                    cats_m["Label_Lc_multi_final"].append(ws[-1])
                    cats_m["Label_Lc_multi_nonfinal"].extend(ws[:-1])
            else:
                if is_1w: cats_m["Label_Other_1word"].extend(ws)
            if is_1w:
                cats_m["Label_ALL_1word"].extend(ws)
            else:
                cats_m["Label_ALL_multi_final"].append(ws[-1])
                cats_m["Label_ALL_multi_nonfinal"].extend(ws[:-1])
        elif "P" in loc:
            if "<->" in body:
                parts = body.split("<->")
                lws = clean_ws(parts[0])
                if lws:
                    cats_m["Prose_PreGap"].append(lws[-1])
            if len(ws) == 1:
                cats_m["Prose_1word_line"].append(ws[0])
                if "=" in loc:
                    cats_m["Prose_1word_parafinal"].append(ws[0])
            else:
                if "=" in loc:
                    cats_m["Prose_ParaFinal_Wlast"].append(ws[-1])
                else:
                    cats_m["Prose_Normal_Wlast_ALL"].append(ws[-1])
                    if fnum >= 103:
                        cats_m["Prose_Normal_Wlast_StarsQ20"].append(ws[-1])
                    elif cur_lang.get(fol) == "A" and fnum <= 57:
                        cats_m["Prose_Normal_Wlast_HerbalA"].append(ws[-1])
                    elif 75 <= fnum <= 84:
                        cats_m["Prose_Normal_Wlast_BalneoQ13"].append(ws[-1])
                if len(ws) >= 3:
                    cats_m["Prose_Interior_ALL"].extend(ws[1:-1])

    part2 = {}
    print("\n  [Part 2: Cross-Sectional `-m` Ending Audit (Unit-Final vs Line-End)]")
    order_keys = [
        "Label_@Lz_1word", "Label_&Lz_1word", "Label_Lz_multi_final", "Label_Lz_multi_nonfinal",
        "Label_@Ls_1word", "Label_@Lf_1word", "Label_@Lc_1word", "Label_Other_1word",
        "Label_ALL_1word", "Label_ALL_multi_final", "Label_ALL_multi_nonfinal",
        "Prose_1word_line", "Prose_Normal_Wlast_StarsQ20", "Prose_Normal_Wlast_BalneoQ13",
        "Prose_Normal_Wlast_HerbalA", "Prose_Normal_Wlast_ALL", "Prose_ParaFinal_Wlast",
        "Prose_PreGap", "Prose_Interior_ALL",
    ]
    for k in order_keys:
        ws = cats_m[k]
        h = sum(1 for w in ws if w.endswith("m"))
        n = len(ws)
        pct = round(100.0 * h / max(n, 1), 2)
        part2[k] = {"hits": h, "total": n, "pct": pct}
        print(f"    {k:30s}: {h:4d}/{n:5d} ({pct:5.2f}%)")

    # Key Fisher contrasts
    def f_p(k1, k2):
        a, b = part2[k1]["hits"], part2[k1]["total"] - part2[k1]["hits"]
        c, d = part2[k2]["hits"], part2[k2]["total"] - part2[k2]["hits"]
        return float(f"{fisher_exact([[a, b], [c, d]])[1]:.4e}")

    part2_tests = {
        "p_Label1w_vs_ProseInterior": f_p("Label_ALL_1word", "Prose_Interior_ALL"),
        "p_LabelMultiFinal_vs_NonFinal": f_p("Label_ALL_multi_final", "Label_ALL_multi_nonfinal"),
        "p_Prose1wLine_vs_ProseInterior": f_p("Prose_1word_line", "Prose_Interior_ALL"),
        "p_Prose1wLine_vs_ProseWlastALL": f_p("Prose_1word_line", "Prose_Normal_Wlast_ALL"),
        "p_AtLz1w_vs_AtLs1w": f_p("Label_@Lz_1word", "Label_@Ls_1word"),
        "p_AtLz1w_vs_AtLc1w": f_p("Label_@Lz_1word", "Label_@Lc_1word"),
        "p_ParaFinalWlast_vs_NormalWlast": f_p("Prose_ParaFinal_Wlast", "Prose_Normal_Wlast_ALL"),
    }
    print(f"    Key Fisher p-values: {part2_tests}")

    out = {
        "experiment": "Exp1101",
        "title": "Pure Consonant Skeleton (NoAEOY/NoAEOYI) Dissection of @Lz vs @Ls & Cross-Sectional `-m` Unit-Final Audit",
        "part1a_residual_char_drivers": char_rows,
        "part1b_pure_consonant_ablation": part1b,
        "part2_m_ending_cross_section": part2,
        "part2_fisher_tests": part2_tests,
    }
    out_path = ROOT / "results/exp1101_lz_vs_ls_pure_consonant_skeleton_and_unit_final_m_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1101()
