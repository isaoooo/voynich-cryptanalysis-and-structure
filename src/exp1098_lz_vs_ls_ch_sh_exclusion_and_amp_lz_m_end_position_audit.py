#!/usr/bin/env python3
"""
Exp1098 (Layer-4 Direct Confound Elimination — @Lz vs @Ls `ch`/`sh` Exclusion Audit &
`&Lz` Ring-Final `-m` Position Check):
In Exp1094, @Lz vs @Ls separated on NoAE_Stripped_Stem (FolioBlock z=+4.37, LOFO AUROC 0.636),
driven by 5 BH-FDR consonant bigrams: @Ls-enriched `ch, ^c, h$, ho` (all `ch`-related!) and
@Lz-enriched `m$` (30/1101 vs 0/292), and the axis correlated with Zodiac solar declination
(rho=-0.709, p=0.010).
This experiment performs two surgical checks:
  1. `ch`/`sh` Exclusion & Control: Tests whether `@Lz` vs `@Ls` separation AND the Zodiac
     12-month solar declination correlation (rho=-0.709) SURVIVE or COLLAPSE when:
       (a) `ch` and `sh` digraphs are stripped from NoAE_Stripped_Stem (`NoAE_NoCHSH_Stem`), and
       (b) all tokens containing `ch` or `sh` are excluded completely (`Drop_CHSH_Tokens`).
  2. `&Lz` Ring-Final `-m` Check: Tests whether `m$` in `@Lz`/`&Lz` is concentrated at the final
     position of continuous ring sequences `&Lz` (analogous to Exp1092's structural line-end `-m`)
     rather than distributed uniformly across ring interior tokens.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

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


def run_exp1098() -> dict:
    print("=== Exp1098 (Layer-4 Confound Check): @Lz vs @Ls `ch`/`sh` Exclusion & `&Lz` Ring-Final `-m` Position Audit ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def peel_no_ae_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        s = re.sub(r"[ae]", "", st if st else w)
        return s if s else "<V>"

    def peel_no_ae_no_chsh(w: str) -> str:
        s = peel_no_ae_stem(w)
        s2 = re.sub(r"[cs]h", "", s)
        return s2 if s2 else "<CH>"

    def len_bin(w: str) -> str:
        L = len(w)
        return "L<=4" if L <= 4 else ("L5-6" if L <= 6 else "L7+")

    cur_lang = {f: (m.get("L", "?") if isinstance(m, dict) else getattr(m, "language", "?")) for f, m in fmeta.items()}
    prose_A_ws = [t.word for r in lines if r.locus_class == "P" and cur_lang.get(r.folio) == "A" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    prose_B_ws = [t.word for r in lines if r.locus_class == "P" and cur_lang.get(r.folio) == "B" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]

    # Extract @Lz and @Ls preserving line-level word position (for Part 2 ring-final -m audit!)
    raw_txt = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore")
    recs = []  # (cat, tag_pref, folio, word, is_line_last, is_multi_word_line)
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
        clean = re.sub(r"<[^>]*>|\{[^}]*\}|[!,?*%]", " ", body)
        clean = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", clean)
        ws = [w for w in re.split(r"[.\s]+", clean.strip()) if re.match(r"^[a-z]+$", w)]
        for i, w in enumerate(ws):
            recs.append((cat, tp, fol, w, bool(i == len(ws) - 1), bool(len(ws) >= 2)))

    rng = np.random.default_rng(1098)
    zod_order = ["f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"]
    zod_decl = [-8.0, 4.0, 4.0, 16.0, 16.0, 23.0, 21.0, 14.0, 2.0, -10.0, -19.0, -23.0]

    part1 = {}
    for cond_name, fn, drop_chsh in [
        ("Baseline_NoAE_Stem", peel_no_ae_stem, False),
        ("Strip_CHSH_NoAE_Stem", peel_no_ae_no_chsh, False),
        ("Drop_CHSH_Tokens_NoAE", peel_no_ae_stem, True),
    ]:
        sub_recs = [r for r in recs if (not drop_chsh) or ("ch" not in r[3] and "sh" not in r[3])]
        cA = Counter(fn(w) for w in prose_A_ws)
        cB = Counter(fn(w) for w in prose_B_ws)
        nA, nB = len(prose_A_ws), len(prose_B_ws)

        tok_data = []
        for cat, tp, fol, w, _, _ in sub_recs:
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

        # 1. All-token stratified perm (Length x Currier_logOR_AB)
        res_all_ab = perm_jsd_tokens([(x[0], f"{len_bin(x[3])}_{lbin(x[5], x[6])}", x[4]) for x in tok_data], bg_vocab, rng, n_perm=5000)
        # 2. Isolated-only (@Lz vs @Ls) stratified perm
        res_iso_ab = perm_jsd_tokens([(x[0], f"{len_bin(x[3])}_{lbin(x[5], x[6])}", x[4]) for x in tok_data if x[1] == "@"], bg_vocab, rng, n_perm=5000)
        # 3. Folio-block perm
        f_agg = defaultdict(lambda: np.zeros(len(bg_vocab), dtype=float))
        for x in tok_data:
            s = f"^{x[4]}$"
            for i in range(len(s) - 1):
                if s[i:i + 2] in b_idx:
                    f_agg[(x[2], x[0])][b_idx[s[i:i + 2]]] += 1.0
        res_fblk = folio_block_perm_jsd([(f, y, v) for (f, y), v in sorted(f_agg.items())], rng, n_perm=5000)
        # 4. LOFO AUROC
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

        # 5. Top bigrams & Zodiac 12-month solar declination gradient on this condition's axis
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

        part1[cond_name] = {
            "n_lz": int(np.sum(yv == 0)), "n_ls": int(np.sum(yv == 1)),
            "all_ctrl_len_curAB": res_all_ab,
            "isolated_ctrl_len_curAB": res_iso_ab,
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
            f"  [{cond_name:22s} Lz={np.sum(yv==0):3d}, Ls={np.sum(yv==1):2d}] All(CurAB) z={res_all_ab['z_score']:+.2f} (p={res_all_ab['p_perm']:.4f}) | "
            f"Iso z={res_iso_ab['z_score']:+.2f} (p={res_iso_ab['p_perm']:.4f}) | FolioBlk z={res_fblk['z_score']:+.2f} (p={res_fblk['p_perm']:.4f}) | "
            f"LOFO {lofo_b:.3f}->{lofo_f:.3f} | BH={n_bh}/{len(brows)} | ZodDecl rho={rho_d:+.3f} (p={p_d:.3f})"
        )

    # --- PART 2: @Lz / &Lz `-m` End-Position Audit ---
    # Check raw `-m` ending across:
    # (a) &Lz multi-word line-final vs &Lz multi-word non-final vs &Lz single-word (each &Lz label is a 1-word or multi-word locus!)
    lz_all = [r for r in recs if r[0] == "@Lz"]
    ls_all = [r for r in recs if r[0] == "@Ls"]
    lz_m_total = sum(1 for r in lz_all if r[3].endswith("m"))
    ls_m_total = sum(1 for r in ls_all if r[3].endswith("m"))
    amp_lz_single = [r for r in lz_all if r[1] == "&" and not r[5]]
    amp_lz_multi_last = [r for r in lz_all if r[1] == "&" and r[5] and r[4]]
    amp_lz_multi_nonlast = [r for r in lz_all if r[1] == "&" and r[5] and not r[4]]
    at_lz = [r for r in lz_all if r[1] == "@"]

    def m_stat(lst):
        n = len(lst); h = sum(1 for r in lst if r[3].endswith("m"))
        return {"hits": h, "total": n, "pct": round(100.0 * h / max(n, 1), 2)}

    p2_m = {
        "lz_all_m_end": m_stat(lz_all),
        "ls_all_m_end": m_stat(ls_all),
        "at_lz_isolated_m_end": m_stat(at_lz),
        "amp_lz_single_word_locus": m_stat(amp_lz_single),
        "amp_lz_multi_word_final": m_stat(amp_lz_multi_last),
        "amp_lz_multi_word_nonfinal": m_stat(amp_lz_multi_nonlast),
    }
    _, p_m_pos = fisher_exact([
        [p2_m["amp_lz_multi_word_final"]["hits"], p2_m["amp_lz_multi_word_final"]["total"] - p2_m["amp_lz_multi_word_final"]["hits"]],
        [p2_m["amp_lz_multi_word_nonfinal"]["hits"], p2_m["amp_lz_multi_word_nonfinal"]["total"] - p2_m["amp_lz_multi_word_nonfinal"]["hits"]],
    ]) if p2_m["amp_lz_multi_word_final"]["total"] > 0 and p2_m["amp_lz_multi_word_nonfinal"]["total"] > 0 else (1.0, 1.0)
    _, p_m_single_vs_ls = fisher_exact([
        [p2_m["amp_lz_single_word_locus"]["hits"], p2_m["amp_lz_single_word_locus"]["total"] - p2_m["amp_lz_single_word_locus"]["hits"]],
        [p2_m["ls_all_m_end"]["hits"], p2_m["ls_all_m_end"]["total"] - p2_m["ls_all_m_end"]["hits"]],
    ])
    p2_m["p_fisher_multi_final_vs_nonfinal"] = float(f"{p_m_pos:.4e}")
    p2_m["p_fisher_amp_single_vs_ls"] = float(f"{p_m_single_vs_ls:.4e}")
    print(f"  [Part2 -m Audit]: @Lz all={p2_m['lz_all_m_end']} | @Ls all={p2_m['ls_all_m_end']} | @Lz iso={p2_m['at_lz_isolated_m_end']} | &Lz 1-word={p2_m['amp_lz_single_word_locus']} | &Lz multi-final={p2_m['amp_lz_multi_word_final']} vs nonfinal={p2_m['amp_lz_multi_word_nonfinal']} (p={p_m_pos:.3e})")

    out = {
        "experiment": "Exp1098",
        "title": "Dissecting @Lz vs @Ls: `ch`/`sh` Exclusion Audit & `&Lz` Ring-Final `-m` Position Check",
        "part1_chsh_exclusion": part1,
        "part2_lz_m_end_position": p2_m,
    }
    out_path = ROOT / "results/exp1098_lz_vs_ls_ch_sh_exclusion_and_amp_lz_m_end_position_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1098()
