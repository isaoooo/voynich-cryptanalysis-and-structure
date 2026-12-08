#!/usr/bin/env python3
"""
Exp1069 (Layer-4 Pivot — Herbal-B Single-Scribe Hand 2 (10 Summer / 10 Winter) Bimodality vs
Continuous Gradient, Quire vs Within-Quire Bifolium Variance Decomposition & 3-Scribe Quire Map):
In Exp1064, strictly inside Herbal-B Hand 2 alone (n=20: 10 Summer / 10 Winter), within-scribe
PC1 matched the frozen @Lz ZodiacSummer axis at r=+0.913 (p=1.92e-8).

Here we dissect Herbal-B Hand 2 and all 3 Herbal-B scribes (n=32) in direct parallel to Exp1068:
  Part A (Bimodality vs Continuous Gradient Inside Hand 2):
    Tests 1-component vs 2-component Gaussian mixture (Ashman D, dBIC, parametric bootstrap p)
    on Hand 2's 20 folios (both on frozen ZodiacSummer and on within-Hand-2 Right-18 PC1),
    comparing directly with Stars (n=25) and Herbal-A (n=95).
  Part B (Variance Decomposition Inside Hand 2 — Direct Parallel to Exp1068):
    Computes exact 4-level nested SS decomposition (Between-Quire Blocks vs Within-Quire
    Between-Bifolium Switching vs Within-Bifolium Between-Leaf vs Within-Leaf R/V) + Same-Leaf
    R/V and Conjoint Bifolio concordance strictly inside Hand 2!
  Part C (3-Scribe Quire/Bifolio Territorial Map & Hand-2 Length/Density Confound Audit):
    Maps all 32 Herbal-B folios across Quires & Scribes (Hand 2 / 3 / 5) and checks whether
    Hand 2's Summer/Winter split is confounded by word length, folio token count, or rare stem rate.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import (
    ashman_d_1d,
    leaf_num,
    nested_variance_decomp,
)


def bootstrap_bimodality(x: np.ndarray, n_boot: int = 1000, seed: int = 1069) -> dict:
    obs = ashman_d_1d(x)
    rng = np.random.default_rng(seed)
    mu, sd = float(x.mean()), max(1e-12, float(x.std()))
    n = len(x)
    b_dbic, b_ash = [], []
    for _ in range(n_boot):
        sim = rng.normal(mu, sd, size=n)
        res = ashman_d_1d(sim)
        b_dbic.append(res["dbic_1_minus_2"])
        b_ash.append(res["ashman_d"])
    b_dbic = np.array(b_dbic)
    b_ash = np.array(b_ash)
    obs["boot_p_dbic"] = float(f"{(np.sum(b_dbic >= obs['dbic_1_minus_2']) + 1) / (n_boot + 1):.4e}")
    obs["boot_p_ashman"] = float(f"{(np.sum(b_ash >= obs['ashman_d']) + 1) / (n_boot + 1):.4e}")
    return obs


def run_exp1069() -> dict:
    print("=== Exp1069 (Layer-4 Pivot): Herbal-B Hand 2 Bimodality, Quire vs Bifolium Variance & 3-Scribe Quire Map ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50_set = {st for st, _ in stem_cnt.most_common(50)}

    def vec_r18(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        return v

    # Freeze @Lz ZodiacSummer axis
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
            z_vecs.append(vec_r18(ws_m))
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    z_decl = np.array(z_decls)
    u_zod = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod /= max(1e-12, float(np.linalg.norm(u_zod)))

    hb_ws = defaultdict(list)
    hb_lines = defaultdict(int)
    stars_ws = defaultdict(list)
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "H" and r.language == "B":
            hb_ws[r.folio].extend(ws)
            hb_lines[r.folio] += 1
        elif r.section == "S":
            stars_ws[r.folio].extend(ws)

    hb_fols = sorted(hb_ws.keys(), key=lambda f: (leaf_num(f), f))
    h2_fols = [f for f in hb_fols if fmeta[f].get("H") == "2"]
    st_fols = sorted(stars_ws.keys(), key=lambda f: (leaf_num(f), f))

    # Project onto frozen ZodiacSummer (centered on Herbal-B mean)
    R_hb = np.array([vec_r18(hb_ws[f]) for f in hb_fols])
    mu_hb = R_hb.mean(0)
    zod_hb = {f: float(np.dot(vec_r18(hb_ws[f]) - mu_hb, u_zod)) for f in hb_fols}
    zod_h2 = {f: zod_hb[f] for f in h2_fols}

    R_h2 = np.array([vec_r18(hb_ws[f]) for f in h2_fols])
    _, _, Vt_h2 = np.linalg.svd(R_h2 - R_h2.mean(0), full_matrices=False)
    u_h2_pc1 = Vt_h2[0]
    if float(np.dot(u_h2_pc1, u_zod)) < 0:
        u_h2_pc1 = -u_h2_pc1
    pc1_h2 = {f: float(np.dot(vec_r18(hb_ws[f]) - R_h2.mean(0), u_h2_pc1)) for f in h2_fols}

    R_st = np.array([vec_r18(stars_ws[f]) for f in st_fols])
    zod_st = np.array([float(np.dot(vec_r18(stars_ws[f]) - R_st.mean(0), u_zod)) for f in st_fols])

    # Part A: Bimodality vs Continuous Gradient inside Hand 2 (vs Stars reference)
    bimod_h2_zod = bootstrap_bimodality(np.array([zod_h2[f] for f in h2_fols]), n_boot=1000, seed=10691)
    bimod_h2_pc1 = bootstrap_bimodality(np.array([pc1_h2[f] for f in h2_fols]), n_boot=1000, seed=10692)
    bimod_hb_all = bootstrap_bimodality(np.array([zod_hb[f] for f in hb_fols]), n_boot=1000, seed=10693)
    bimod_stars = bootstrap_bimodality(zod_st, n_boot=1000, seed=10694)

    print(f"  [Part A] Hand-2 ZodiacSummer (n=20): Ashman D={bimod_h2_zod['ashman_d']} (boot p={bimod_h2_zod['boot_p_ashman']}), dBIC={bimod_h2_zod['dbic_1_minus_2']:+.2f} (boot p={bimod_h2_zod['boot_p_dbic']})")
    print(f"           Hand-2 Own R18 PC1  (n=20): Ashman D={bimod_h2_pc1['ashman_d']} (boot p={bimod_h2_pc1['boot_p_ashman']}), dBIC={bimod_h2_pc1['dbic_1_minus_2']:+.2f} (boot p={bimod_h2_pc1['boot_p_dbic']})")
    print(f"           Herbal-B All (n=32)       : Ashman D={bimod_hb_all['ashman_d']}, dBIC={bimod_hb_all['dbic_1_minus_2']:+.2f} (boot p={bimod_hb_all['boot_p_dbic']})")
    print(f"           Stars Ref    (n=25)       : Ashman D={bimod_stars['ashman_d']}, dBIC={bimod_stars['dbic_1_minus_2']:+.2f} (boot p={bimod_stars['boot_p_dbic']})")

    # Part B: Hierarchical Variance Decomposition inside Hand 2 (Quire vs Within-Quire Bifolium vs Leaf vs R/V)
    vdecomp_h2 = nested_variance_decomp(h2_fols, zod_h2, fmeta, n_perm=2000, seed=10695)
    vdecomp_hb_all = nested_variance_decomp(hb_fols, zod_hb, fmeta, n_perm=2000, seed=10696)

    print(f"  [Part B] Hand-2 Variance Decomp (n=20, Q={vdecomp_h2['n_quires']}, B={vdecomp_h2['n_bifolia']}): Quire={vdecomp_h2['pct_between_quire']:.1f}% | Bifolium-in-Quire={vdecomp_h2['pct_within_quire_between_bifolium']:.1f}% (perm p={vdecomp_h2['within_quire_bifolium_perm_p']:.4e}) | Leaf-in-Bif={vdecomp_h2['pct_within_bifolium_between_leaf']:.1f}% | R/V={vdecomp_h2['pct_within_leaf_rv']:.1f}%")
    print(f"           Hand-2 Conjoint r: raw={vdecomp_h2['conjoint_raw_r']:+.4f} (n={vdecomp_h2['n_conjoint_leaf_pairs']}, p={vdecomp_h2['conjoint_raw_p']:.4e}), q-dm={vdecomp_h2['conjoint_quire_demeaned_r']:+.4f} | Same-Leaf R/V r={vdecomp_h2['same_leaf_rv_r']:+.4f} (p={vdecomp_h2['same_leaf_rv_p']:.4e})")

    # Part C: 3-Scribe Quire/Bifolio Map & Hand-2 Confound Audit
    quire_map = {}
    q_groups = defaultdict(list)
    for f in hb_fols:
        q_groups[fmeta[f].get("Q", "?")].append(f)
    for q in sorted(q_groups.keys()):
        fs = q_groups[q]
        hands = Counter(fmeta[f].get("H", "?") for f in fs)
        bifs = defaultdict(list)
        for f in fs:
            bifs[fmeta[f].get("B", "?")].append({
                "folio": f,
                "hand": fmeta[f].get("H", "?"),
                "zodiac": round(zod_hb[f], 4),
            })
        quire_map[q] = {
            "n_folios": len(fs),
            "hands": dict(hands),
            "zodiac_mean": round(float(np.mean([zod_hb[f] for f in fs])), 4),
            "zodiac_sd": round(float(np.std([zod_hb[f] for f in fs])), 4),
            "bifolia": dict(bifs),
        }
        print(f"  [Part C] Quire {q}: n={len(fs):2d}, hands={dict(hands)}, mean_zod={quire_map[q]['zodiac_mean']:+.4f} (sd={quire_map[q]['zodiac_sd']:.4f})")

    # Hand-2 confound check
    y_h2 = np.array([zod_h2[f] for f in h2_fols])
    conf_h2 = {}
    for cn, fn in (
        ("mean_word_len", lambda ws, f: float(np.mean([len(w) for w in ws]))),
        ("n_tokens", lambda ws, f: float(len(ws))),
        ("words_per_line", lambda ws, f: float(len(ws) / max(1, hb_lines[f]))),
        ("rare_stem_rate", lambda ws, f: float(sum((strip_with_rings(w, r1_s, r3_s)[1] or w) not in top50_set for w in ws) / max(1, len(ws)))),
    ):
        xv = np.array([fn(hb_ws[f], f) for f in h2_fols])
        rp, pp = pearsonr(y_h2, xv)
        rs, ps = spearmanr(y_h2, xv)
        conf_h2[cn] = {"pearson_r": round(float(rp), 4), "pearson_p": float(f"{pp:.4e}"), "spearman_rho": round(float(rs), 4), "spearman_p": float(f"{ps:.4e}")}

    out = {
        "experiment": "Exp1069",
        "title": "Herbal-B Hand-2 Bimodality vs Gradient, Quire vs Bifolium Variance & 3-Scribe Quire Map",
        "part_a_bimodality": {
            "hand2_zodiac_summer": bimod_h2_zod,
            "hand2_own_r18_pc1": bimod_h2_pc1,
            "herbalB_all_32_zodiac": bimod_hb_all,
            "stars_ref_25_zodiac": bimod_stars,
        },
        "part_b_variance_decomposition": {
            "hand2_only_20": vdecomp_h2,
            "herbalB_all_32": vdecomp_hb_all,
        },
        "part_c_3scribe_quire_map_and_confounds": {
            "quire_map": quire_map,
            "hand2_confounds": conf_h2,
        },
    }
    out_path = ROOT / "results/exp1069_herbalB_hand2_bimodality_conjoint_bifolium_and_3scribe_quire_map.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1069()
