#!/usr/bin/env python3
"""
Exp1062 (Layer-4 Pivot — Stars Top-50 Stem 3-Dial Internal Wiring Diagram:
Same-Word Included vs Strict Cross-Word Other-Token Affix Control):
In Exp1038, Stars' within-leaf Top-50 stems synced strongly with Right-18 (z=+16.8) and
Left-18 (z=+9.3). However, a stem's frequency in a paragraph could correlate with an affix
axis merely through WITHIN-WORD orthographic co-occurrence (Layer-1 morphology: e.g. stem 'e'
attaching to '-edy' inside the same word).

Here we cleanly separate within-word orthographic coupling from TRUE cross-word paragraph
state coupling for ALL Top-50 stems across the 11 full Stars leaves (277 paragraphs):
  1. SameWord_Included:   Correlate within-leaf demeaned stem s frequency against the paragraph's
                          Right-18 ZodiacSummer score & Left-18 AR(1) PC1 score (all tokens).
  2. CrossWord_Controlled: For each stem s, compute the paragraph's Right-18 ZodiacSummer score
                          and Left-18 AR(1) PC1 score STRICTLY FROM ALL OTHER TOKENS IN THE
                          PARAGRAPH WHOSE STEM != s!
Compares BH-FDR (m=50) survivors under SameWord vs CrossWord for both axes, mapping which
stems genuinely co-vary with the Right-18 Summer/Winter dial vs the Left-18 independent dial!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.zeros(m)
    prev = 1.0
    for rk_rev, idx in enumerate(order[::-1]):
        rk = m - rk_rev
        val = min(prev, pvals[idx] * m / rk)
        q[idx] = val
        prev = val
    return [float(f"{x:.4e}") for x in q]


def run_exp1062() -> dict:
    print("=== Exp1062 (Layer-4 Pivot): Stars Top-50 Stem 3-Dial Wiring — Same-Word vs Cross-Word Control ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    # 1. Freeze Right-18 ZodiacSummer axis (from @Lz labels)
    zodiac_months = [
        ("Pisces", ["f70v2"], -4.0), ("Aries", ["f70v1", "f71r"], +8.0), ("Taurus", ["f71v"], +18.0),
        ("Gemini", ["f72r1"], +23.0), ("Cancer", ["f72r2"], +21.5), ("Leo", ["f72r3"], +14.0),
        ("Virgo", ["f72v3"], +3.0), ("Libra", ["f72v2"], -8.5), ("Scorpio", ["f72v1"], -18.5),
        ("Sagittarius", ["f73r"], -23.0), ("Capricorn", ["f73v"], -21.0),
    ]
    z_vecs, z_decls = [], []
    for _, fols, decl in zodiac_months:
        ws_m = [t.word for r in lines if r.folio in fols and r.locus_class == "L" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws_m:
            v = np.zeros(18)
            for w in ws_m:
                _, _, s = strip_with_rings(w, r1_s, r3_s)
                v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / len(ws_m)
            z_vecs.append(v)
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    z_decl = np.array(z_decls)
    zod_r = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_r18 = zod_r / max(1e-12, float(np.linalg.norm(zod_r)))

    # 2. Parse Stars 11 full leaves into per-token (pi, st, si) tuples
    fol_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["toks"]) >= 8:
                fol_paras[cur["folio"]].append(cur["toks"])
            cur = {"folio": r.folio, "toks": []}
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            cur["toks"].append((p_idx[p] if p in p_idx else p_idx[""], rem if rem else w, s_idx[s] if s in s_idx else s_idx[""]))
    if cur is not None and len(cur["toks"]) >= 8:
        fol_paras[cur["folio"]].append(cur["toks"])

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in fol_paras if int(re.search(r"(\d+)", f).group(1)) >= 103})
    leaves = []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr in fol_paras and fv in fol_paras:
            leaves.append(fol_paras[fr] + fol_paras[fv])

    # Extract Stars within-leaf Left-18 AR(1) PC1 (oriented <NULL> positive)
    dms_p = []
    for pl in leaves:
        Vp = np.zeros((len(pl), 18))
        for i, toks in enumerate(pl):
            for pi, _, _ in toks:
                Vp[i, pi] += 1.0 / len(toks)
        dms_p.append(Vp - Vp.mean(axis=0, keepdims=True))
    C1_p = sum(0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) for M in dms_p)
    _, vecs_p = np.linalg.eigh(C1_p)
    u_l18 = vecs_p[:, -1]
    if u_l18[p_idx[""]] < 0:
        u_l18 = -u_l18

    # 3. For every stem s in Top-50, compute SameWord AND CrossWord (strictly excluding tokens with stem==s!)
    rows = []
    p_r_same, p_r_cross, p_l_same, p_l_cross = [], [], [], []
    for st in top50:
        xs, r_same, r_cross, l_same, l_cross = [], [], [], [], []
        for pl in leaves:
            fx, rs, rc, ls, lc = [], [], [], [], []
            for toks in pl:
                n_all = len(toks)
                n_st = sum(1 for _, st_i, _ in toks if st_i == st)
                # All-token affix scores
                v_r_all = np.zeros(18)
                v_l_all = np.zeros(18)
                v_r_oth = np.zeros(18)
                v_l_oth = np.zeros(18)
                n_oth = 0
                for pi, st_i, si in toks:
                    v_r_all[si] += 1.0 / n_all
                    v_l_all[pi] += 1.0 / n_all
                    if st_i != st:
                        v_r_oth[si] += 1.0
                        v_l_oth[pi] += 1.0
                        n_oth += 1
                if n_oth > 0:
                    v_r_oth /= n_oth
                    v_l_oth /= n_oth
                fx.append(n_st / n_all)
                rs.append(float(np.dot(v_r_all, u_r18)))
                rc.append(float(np.dot(v_r_oth, u_r18)))
                ls.append(float(np.dot(v_l_all, u_l18)))
                lc.append(float(np.dot(v_l_oth, u_l18)))
            # Within-leaf demean
            fx = np.array(fx) - np.mean(fx)
            rs = np.array(rs) - np.mean(rs)
            rc = np.array(rc) - np.mean(rc)
            ls = np.array(ls) - np.mean(ls)
            lc = np.array(lc) - np.mean(lc)
            xs.extend(fx)
            r_same.extend(rs)
            r_cross.extend(rc)
            l_same.extend(ls)
            l_cross.extend(lc)

        xs = np.array(xs)
        if xs.std() < 1e-12:
            rr_s = pr_s = rr_c = pr_c = rl_s = pl_s = rl_c = pl_c = (0.0, 1.0)[0]
            r_rs, p_rs = 0.0, 1.0
            r_rc, p_rc = 0.0, 1.0
            r_ls, p_ls = 0.0, 1.0
            r_lc, p_lc = 0.0, 1.0
        else:
            r_rs, p_rs = pearsonr(xs, r_same)
            r_rc, p_rc = pearsonr(xs, r_cross)
            r_ls, p_ls = pearsonr(xs, l_same)
            r_lc, p_lc = pearsonr(xs, l_cross)
        p_r_same.append(float(p_rs))
        p_r_cross.append(float(p_rc))
        p_l_same.append(float(p_ls))
        p_l_cross.append(float(p_lc))
        rows.append({
            "stem": st,
            "r18_same_r": round(float(r_rs), 4),
            "r18_same_p": float(f"{p_rs:.3e}"),
            "r18_cross_r": round(float(r_rc), 4),
            "r18_cross_p": float(f"{p_rc:.3e}"),
            "l18_same_r": round(float(r_ls), 4),
            "l18_same_p": float(f"{p_ls:.3e}"),
            "l18_cross_r": round(float(r_lc), 4),
            "l18_cross_p": float(f"{p_lc:.3e}"),
        })

    q_rs, q_rc, q_ls, q_lc = map(bh_fdr, (p_r_same, p_r_cross, p_l_same, p_l_cross))
    for i, row in enumerate(rows):
        row["r18_same_q"] = q_rs[i]
        row["r18_cross_q"] = q_rc[i]
        row["l18_same_q"] = q_ls[i]
        row["l18_cross_q"] = q_lc[i]

    n_r_same = sum(1 for r in rows if r["r18_same_q"] < 0.05)
    n_r_cross = sum(1 for r in rows if r["r18_cross_q"] < 0.05)
    n_l_same = sum(1 for r in rows if r["l18_same_q"] < 0.05)
    n_l_cross = sum(1 for r in rows if r["l18_cross_q"] < 0.05)
    r_only = [r["stem"] for r in rows if r["r18_cross_q"] < 0.05 and r["l18_cross_q"] >= 0.05]
    l_only = [r["stem"] for r in rows if r["l18_cross_q"] < 0.05 and r["r18_cross_q"] >= 0.05]
    both_cross = [r["stem"] for r in rows if r["r18_cross_q"] < 0.05 and r["l18_cross_q"] < 0.05]

    mean_abs_r_same = float(np.mean([abs(r["r18_same_r"]) for r in rows]))
    mean_abs_r_cross = float(np.mean([abs(r["r18_cross_r"]) for r in rows]))
    mean_abs_l_same = float(np.mean([abs(r["l18_same_r"]) for r in rows]))
    mean_abs_l_cross = float(np.mean([abs(r["l18_cross_r"]) for r in rows]))

    print(f"  [Summary R18 ZodiacSummer] BH-FDR<0.05: SameWord={n_r_same}/50 (mean|r|={mean_abs_r_same:.3f}) -> CrossWord={n_r_cross}/50 (mean|r|={mean_abs_r_cross:.3f}, retention={100*mean_abs_r_cross/mean_abs_r_same:.1f}%)")
    print(f"  [Summary L18 IndepAR1    ] BH-FDR<0.05: SameWord={n_l_same}/50 (mean|r|={mean_abs_l_same:.3f}) -> CrossWord={n_l_cross}/50 (mean|r|={mean_abs_l_cross:.3f}, retention={100*mean_abs_l_cross/mean_abs_l_same:.1f}%)")
    print(f"  [CrossWord Wiring Split  ] R18-only={len(r_only)} {r_only[:8]} | L18-only={len(l_only)} {l_only[:8]} | Both={len(both_cross)} {both_cross}")

    top_r_cross = sorted(rows, key=lambda x: -abs(x["r18_cross_r"]))[:8]
    print("  [Top-8 CrossWord R18 Stems]:")
    for r in top_r_cross:
        print(f"    {r['stem']:6s}: R18 same={r['r18_same_r']:+.3f} -> cross={r['r18_cross_r']:+.3f} (q={r['r18_cross_q']:.2e}) | L18 cross={r['l18_cross_r']:+.3f} (q={r['l18_cross_q']:.2e})")

    out = {
        "experiment": "Exp1062",
        "title": "Stars Top-50 Stem 3-Dial Internal Wiring: Same-Word vs Strict Cross-Word Other-Token Control",
        "summary": {
            "r18_same_bh_fdr": n_r_same,
            "r18_cross_bh_fdr": n_r_cross,
            "r18_mean_abs_r_same": round(mean_abs_r_same, 4),
            "r18_mean_abs_r_cross": round(mean_abs_r_cross, 4),
            "r18_cross_retention_pct": round(100.0 * mean_abs_r_cross / max(1e-12, mean_abs_r_same), 1),
            "l18_same_bh_fdr": n_l_same,
            "l18_cross_bh_fdr": n_l_cross,
            "l18_mean_abs_r_same": round(mean_abs_l_same, 4),
            "l18_mean_abs_r_cross": round(mean_abs_l_cross, 4),
            "l18_cross_retention_pct": round(100.0 * mean_abs_l_cross / max(1e-12, mean_abs_l_same), 1),
            "crossword_r18_only": r_only,
            "crossword_l18_only": l_only,
            "crossword_both": both_cross,
        },
        "top50_wiring": rows,
    }
    out_path = ROOT / "results/exp1062_stars_top50_stem_3dial_wiring_sameword_vs_crossword_control.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1062()
