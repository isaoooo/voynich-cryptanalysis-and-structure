#!/usr/bin/env python3
"""
Exp1104 (Layer-4 Final Closure on `@Lz` vs `@Ls` Pure Consonant Skeleton — Removing Bench-Gallows
`cth/ckh/cph/cfh`, Unit-Final `-m`, and Auditing `-l`/`-ol`/`-al` Suffix Leakage):
Exp1101 found that after `Drop_CHSH_NoAE`, the only 4 BH-FDR<0.05 residual characters between
`@Lz` and `@Ls` were `c, h` (@Ls-enriched -> suspected bench-gallows `cth/ckh/cph/cfh`), `m`
(@Lz-enriched -> proven unit-final/line-end marker), and `l` (@Lz-enriched -> suspected unstripped
`-l`/`-ol`/`-al` suffix leakage).
This experiment closes `@Lz` vs `@Ls` decisively in two parts:
  Part 1 (Positional Anatomy of Residual `c, h, m, l` in `Drop_CHSH` Tokens):
    Quantifies exact fraction of `c, h` coming from bench-gallows (`cth/ckh/cph/cfh`), exact
    fraction of `m` at word-final position, and exact positional breakdown of `l` (word-final
    `-ol/-al/-yl/-el/-l` suffix vs stem-internal `l`).
  Part 2 (Complete Ablation Ladder with All 3 Decisive Metrics):
    Evaluates progressive removal of (a) `ch/sh` + bench-gallows (`cth/ckh/cph/cfh`), (b) `-m`,
    (c) word-final `-l` (and `-ol/-al` suffix leakage), and (d) all `l` on `NoAEOY` and `NoAEOYI`,
    reporting ALL 3 decisive metrics on every step:
      1. LOFO Ridge AUROC (`base -> full`, `delta`)
      2. Folio-Block Permutation JSD (`z`, `p`)
      3. Zodiac 12-Month Solar Declination Spearman `rho` (`rho`, `p`)
    plus `All ctrl len+CurAB` and `Isolated @Lz vs @Ls` JSD `z/p`.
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


def run_exp1104() -> dict:
    print("=== Exp1104 (Layer-4 Final Closure): @Lz vs @Ls Bench-Gallows, `-m`, and `-l`/`-ol`/`-al` Suffix Leakage Ablation ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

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

    def peel_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st if st else w

    bg_re = re.compile(r"c[tkpf]h")

    # =========================================================================
    # PART 1: POSITIONAL ANATOMY OF `c`, `h`, `m`, `l` AFTER `ch`/`sh` EXCLUSION
    # =========================================================================
    no_chsh = [r for r in recs if "ch" not in r[3] and "sh" not in r[3]]
    anat = {}
    for cat in ("@Lz", "@Ls"):
        ws = [r[3] for r in no_chsh if r[0] == cat]
        sts = [peel_stem(w) for w in ws]
        n = len(ws)
        bg_toks = sum(1 for w in ws if bg_re.search(w))
        c_total = sum(s.count("c") for s in sts)
        c_in_bg = sum(len(bg_re.findall(s)) for s in sts)
        h_total = sum(s.count("h") for s in sts)
        h_in_bg = sum(len(bg_re.findall(s)) for s in sts)
        m_total = sum(s.count("m") for s in sts)
        m_final_raw = sum(1 for w in ws if w.endswith("m"))
        # Positional anatomy of 'l' in raw word AND stripped stem
        l_stem_total = sum(s.count("l") for s in sts)
        l_stem_final = sum(1 for s in sts if s.endswith("l"))
        l_stem_nonfinal = sum(s[:-1].count("l") for s in sts if len(s) >= 1)
        l_raw_final = sum(1 for w in ws if w.endswith("l"))
        l_raw_ol_al = sum(1 for w in ws if w.endswith(("ol", "al", "yl", "el")))
        l_raw_internal = sum(w[:-1].count("l") for w in ws if len(w) >= 1)
        anat[cat] = {
            "n_tokens_no_chsh": n,
            "bench_gallows_tokens": bg_toks,
            "bench_gallows_pct": round(100.0 * bg_toks / max(n, 1), 2),
            "stem_c_total": c_total, "stem_c_in_bench_gallows": c_in_bg,
            "stem_h_total": h_total, "stem_h_in_bench_gallows": h_in_bg,
            "stem_m_total": m_total, "raw_word_final_m": m_final_raw,
            "stem_l_total": l_stem_total, "stem_l_final": l_stem_final,
            "stem_l_nonfinal": l_stem_nonfinal,
            "raw_word_final_l": l_raw_final, "raw_word_final_ol_al_yl_el": l_raw_ol_al,
            "raw_word_internal_l": l_raw_internal,
            "raw_final_l_pct": round(100.0 * l_raw_final / max(n, 1), 2),
            "raw_internal_l_toks": sum(1 for w in ws if "l" in w[:-1]),
            "raw_internal_l_pct": round(100.0 * sum(1 for w in ws if "l" in w[:-1]) / max(n, 1), 2),
        }
    _, p_bg = fisher_exact([
        [anat["@Ls"]["bench_gallows_tokens"], anat["@Ls"]["n_tokens_no_chsh"] - anat["@Ls"]["bench_gallows_tokens"]],
        [anat["@Lz"]["bench_gallows_tokens"], anat["@Lz"]["n_tokens_no_chsh"] - anat["@Lz"]["bench_gallows_tokens"]],
    ])
    _, p_l_final = fisher_exact([
        [anat["@Lz"]["raw_word_final_l"], anat["@Lz"]["n_tokens_no_chsh"] - anat["@Lz"]["raw_word_final_l"]],
        [anat["@Ls"]["raw_word_final_l"], anat["@Ls"]["n_tokens_no_chsh"] - anat["@Ls"]["raw_word_final_l"]],
    ])
    _, p_l_int = fisher_exact([
        [anat["@Lz"]["raw_internal_l_toks"], anat["@Lz"]["n_tokens_no_chsh"] - anat["@Lz"]["raw_internal_l_toks"]],
        [anat["@Ls"]["raw_internal_l_toks"], anat["@Ls"]["n_tokens_no_chsh"] - anat["@Ls"]["raw_internal_l_toks"]],
    ])
    print("  [Part 1: Positional Anatomy after ch/sh Exclusion]")
    print(f"    Bench-gallows (cth/ckh/cph/cfh): @Ls={anat['@Ls']['bench_gallows_tokens']}/{anat['@Ls']['n_tokens_no_chsh']} ({anat['@Ls']['bench_gallows_pct']}%) vs @Lz={anat['@Lz']['bench_gallows_tokens']}/{anat['@Lz']['n_tokens_no_chsh']} ({anat['@Lz']['bench_gallows_pct']}%) p={p_bg:.3e}")
    print(f"    Stem `c` from bench-gallows: @Ls={anat['@Ls']['stem_c_in_bench_gallows']}/{anat['@Ls']['stem_c_total']}, @Lz={anat['@Lz']['stem_c_in_bench_gallows']}/{anat['@Lz']['stem_c_total']}")
    print(f"    Raw word-final `-l`: @Lz={anat['@Lz']['raw_word_final_l']}/{anat['@Lz']['n_tokens_no_chsh']} ({anat['@Lz']['raw_final_l_pct']}%, of which ol/al/yl/el={anat['@Lz']['raw_word_final_ol_al_yl_el']}) vs @Ls={anat['@Ls']['raw_word_final_l']}/{anat['@Ls']['n_tokens_no_chsh']} ({anat['@Ls']['raw_final_l_pct']}%) p={p_l_final:.3e}")
    print(f"    Raw internal `l` (non-final): @Lz={anat['@Lz']['raw_internal_l_toks']}/{anat['@Lz']['n_tokens_no_chsh']} ({anat['@Lz']['raw_internal_l_pct']}%) vs @Ls={anat['@Ls']['raw_internal_l_toks']}/{anat['@Ls']['n_tokens_no_chsh']} ({anat['@Ls']['raw_internal_l_pct']}%) p={p_l_int:.3e}")

    # =========================================================================
    # PART 2: COMPLETE ABLATION LADDER (ALL 3 DECISIVE METRICS)
    # =========================================================================
    def strip_extra_l_suffix(w: str) -> str:
        # First remove trailing -ol/-al/-yl/-el/-l suffix leakage on raw word BEFORE ring stripping
        w2 = re.sub(r"(?:ol|al|yl|el|l)$", "", w)
        return w2 if w2 else w

    def make_fn(vowels: str, strip_bg: bool, strip_m: bool, strip_final_l: bool, strip_all_l: bool):
        def fn(w: str) -> str:
            w0 = strip_extra_l_suffix(w) if strip_final_l else w
            st = peel_stem(w0)
            if strip_bg:
                st = re.sub(r"c[tkpf]h", "", st)
                st = re.sub(r"[cs]h", "", st)
            if strip_m:
                st = re.sub(r"m$", "", st)
                st = st.replace("m", "")
            if strip_final_l:
                st = re.sub(r"l$", "", st)
            if strip_all_l:
                st = st.replace("l", "")
            st = re.sub(f"[{vowels}]", "", st)
            return st if st else "<V>"
        return fn

    def len_bin(w: str) -> str:
        L = len(w)
        return "L<=4" if L <= 4 else ("L5-6" if L <= 6 else "L7+")

    rng = np.random.default_rng(1104)
    zod_order = ["f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"]
    zod_decl = [-8.0, 4.0, 4.0, 16.0, 16.0, 23.0, 21.0, 14.0, 2.0, -10.0, -19.0, -23.0]

    # Drop tokens containing ch/sh/bench-gallows vs stripping them across all tokens
    def has_chsh_or_bg(w: str) -> bool:
        return ("ch" in w) or ("sh" in w) or bool(bg_re.search(w))

    conditions = [
        ("C1_DropCHSHBG_NoM_NoAEOY", make_fn("aeoy", True, True, False, False), True),
        ("C2_DropCHSHBG_NoM_NoAEOYI", make_fn("aeoyi", True, True, False, False), True),
        ("C3_DropCHSHBG_NoM_NoFinalL_NoAEOY", make_fn("aeoy", True, True, True, False), True),
        ("C4_DropCHSHBG_NoM_NoFinalL_NoAEOYI", make_fn("aeoyi", True, True, True, False), True),
        ("C5_StripAll_NoCHSHBG_NoM_NoFinalL_NoAEOYI", make_fn("aeoyi", True, True, True, False), False),
        ("C6_DropCHSHBG_NoM_NoAllL_NoAEOYI", make_fn("aeoyi", True, True, True, True), True),
    ]

    part2 = {}
    print("\n  [Part 2: Complete Ablation Ladder — LOFO AUROC, FolioBlock Perm, Zodiac Declination rho]")
    for cname, fn, drop_toks in conditions:
        sub = [r for r in recs if (not drop_toks) or (not has_chsh_or_bg(r[3]))]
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
        bqs = bh_fdr([r["p"] for r in brows]) if brows else []
        for r, q in zip(brows, bqs):
            r["q_bh"] = round(q, 4)
        n_bh = sum(1 for r in brows if r["q_bh"] < 0.05)

        bw = {r["bigram"]: np.log2((r["ls_pct"] + 0.1) / (r["lz_pct"] + 0.1)) for r in brows}
        m_sc = []
        for fol in zod_order:
            ts = [x[4] for x in tok_data if x[0] == 0 and x[2] == fol]
            vals = [float(np.mean([bw.get(f"^{t}$"[i:i + 2], 0.0) for i in range(len(t) + 1)])) for t in ts if t]
            m_sc.append(float(np.mean(vals)) if vals else 0.0)
        rho_d, p_d = spearmanr(zod_decl, m_sc) if np.std(m_sc) > 1e-12 else (0.0, 1.0)

        # Residual single-char check on this condition
        lz_c, ls_c = Counter(), Counter()
        for x in tok_data:
            if x[4] == "<V>": continue
            if x[0] == 0: lz_c.update(x[4])
            else: ls_c.update(x[4])
        n_lc, n_sc = max(sum(lz_c.values()), 1), max(sum(ls_c.values()), 1)
        ch_rows = []
        for ch in sorted(set(lz_c) | set(ls_c)):
            if lz_c[ch] + ls_c[ch] >= 5:
                _, pv = fisher_exact([[ls_c[ch], n_sc - ls_c[ch]], [lz_c[ch], n_lc - lz_c[ch]]])
                ch_rows.append({"char": ch, "ls_pct": round(100.0 * ls_c[ch] / n_sc, 2), "lz_pct": round(100.0 * lz_c[ch] / n_lc, 2), "p": float(f"{pv:.4e}")})
        cqs = bh_fdr([r["p"] for r in ch_rows]) if ch_rows else []
        for r, q in zip(ch_rows, cqs):
            r["q_bh"] = round(q, 4)
        n_ch_bh = sum(1 for r in ch_rows if r["q_bh"] < 0.05)

        part2[cname] = {
            "n_lz": int(np.sum(yv == 0)), "n_ls": int(np.sum(yv == 1)),
            "all_ctrl_len_curAB": res_all,
            "isolated_ctrl_len_curAB": res_iso,
            "folio_block_perm": res_fblk,
            "lofo_auroc_base": round(lofo_b, 4),
            "lofo_auroc_full": round(lofo_f, 4),
            "lofo_delta": round(lofo_f - lofo_b, 4),
            "n_bigrams_bh_005": n_bh,
            "n_chars_bh_005": n_ch_bh,
            "top_3_chars": sorted(ch_rows, key=lambda z: z["p"])[:3],
            "zodiac_decl_rho": round(float(rho_d), 4),
            "zodiac_decl_p": round(float(p_d), 4),
        }
        print(
            f"    [{cname:41s} Lz={np.sum(yv==0):3d}, Ls={np.sum(yv==1):2d}] "
            f"FBlk z={res_fblk['z_score']:+.2f} (p={res_fblk['p_perm']:.4f}) | "
            f"LOFO {lofo_b:.3f}->{lofo_f:.3f} (d={lofo_f-lofo_b:+.3f}) | "
            f"ZodDecl rho={rho_d:+.3f} (p={p_d:.3f}) | Iso z={res_iso['z_score']:+.2f} | BH_bg={n_bh} BH_ch={n_ch_bh}"
        )

    out = {
        "experiment": "Exp1104",
        "title": "Final Closure on @Lz vs @Ls Pure Consonant Skeleton: Bench-Gallows, `-m`, and `-l`/`-ol`/`-al` Suffix Leakage",
        "part1_positional_anatomy": {
            "counts": anat,
            "p_fisher_bench_gallows_ls_vs_lz": float(f"{p_bg:.4e}"),
            "p_fisher_raw_final_l_lz_vs_ls": float(f"{p_l_final:.4e}"),
            "p_fisher_raw_internal_l_lz_vs_ls": float(f"{p_l_int:.4e}"),
        },
        "part2_complete_ablation_ladder": part2,
    }
    out_path = ROOT / "results/exp1104_lz_vs_ls_bench_gallows_m_and_l_suffix_closure.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1104()
