#!/usr/bin/env python3
"""
Exp1080 (Layer-4 Direct Content Test — Zodiac Summer/Winter Label Vocabulary Transfer to Currier B
Body Text [Stars Q20, Herbal-B, Balneo Q13] & Pharma Labels at Both Exact Raw-Word and Peeled-Stem Levels):
Previously, the Zodiac <-> Currier B (Stars/Herbal-B/Balneo) connection was measured only on the
Right-18 suffix axis (Exp1060/1061). This experiment directly tests whether the connection is
"suffix mode only" or whether actual seasonal/astronomical content vocabulary (peeled stems and
exact raw words) from Zodiac Summer (dec > 0 deg) vs Winter (dec < 0 deg) labels transfers into the
corresponding Summer-mode vs Winter-mode body prose of Stars Q20, Herbal-B, and Balneo Q13, plus
cross-checks Pharma (@Lf/@Lc) label vocabulary transfer.
All key tests use folio-level 5,000x permutation (immune to within-folio token clustering) alongside
2x2 Fisher exact odds ratios and shared-type log-odds correlations.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings

ZODIAC_MONTHS = [
    ("Pisces", ["f70v2"], -4.0),
    ("Aries", ["f70v1", "f71r"], +8.0),
    ("Taurus", ["f71v"], +18.0),
    ("Gemini", ["f72r1"], +23.0),
    ("Cancer", ["f72r2"], +21.5),
    ("Leo", ["f72r3"], +14.0),
    ("Virgo", ["f72v3"], +3.0),
    ("Libra", ["f72v2"], -8.5),
    ("Scorpio", ["f72v1"], -18.5),
    ("Sagittarius", ["f73r"], -23.0),
    ("Capricorn", ["f73v"], -21.0),
]
ZOD_SUMMER_FOLS = {"f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3"}
ZOD_WINTER_FOLS = {"f70v2", "f72v2", "f72v1", "f73r", "f73v"}


def run_exp1080() -> dict:
    print("=== Exp1080 (Layer-4 Direct Content): Zodiac Summer/Winter Stem & Raw Vocab Transfer to Currier B & Pharma ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    s_idx = {s: i for i, s in enumerate(suf_list)}

    def peel(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st if st else w

    def vec18_s(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        return v

    # Top-20 ultra-frequent global stems (for optional content-stem filtering)
    global_stems = Counter(peel(w) for w in all_p_ws)
    top20_stems = {s for s, _ in global_stems.most_common(20)}

    # 1. Freeze u_zod_summer strictly on Zodiac @L labels (exact Exp1061 protocol)
    z_vecs, z_decls = [], []
    for _, fols, decl in ZODIAC_MONTHS:
        ws_m = [t.word for r in lines if r.folio in fols and r.locus_class == "L" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws_m:
            z_vecs.append(vec18_s(ws_m))
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    z_decl = np.array(z_decls)
    zod_r = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod_summer = zod_r / max(1e-12, float(np.linalg.norm(zod_r)))

    # 2. Extract Zodiac Summer & Winter labels, Pharma labels, and Currier B body folios
    zod_s_raw, zod_w_raw = [], []
    pharma_lbl_raw = []
    sec_fol_ws = {"Stars_Q20": defaultdict(list), "Herbal_B": defaultdict(list), "Balneo_Q13": defaultdict(list)}
    all_fol_ws = defaultdict(list)

    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.locus_class == "L":
            if r.folio in ZOD_SUMMER_FOLS:
                zod_s_raw.extend(ws)
            elif r.folio in ZOD_WINTER_FOLS:
                zod_w_raw.extend(ws)
            elif r.section == "P":
                pharma_lbl_raw.extend(ws)
        if r.locus_class == "P":
            all_fol_ws[r.folio].extend(ws)
            if r.section == "S" and r.quire == "T":
                sec_fol_ws["Stars_Q20"][r.folio].extend(ws)
            elif r.section == "H" and r.language == "B":
                sec_fol_ws["Herbal_B"][r.folio].extend(ws)
            elif r.section == "B" and r.quire == "M":
                sec_fol_ws["Balneo_Q13"][r.folio].extend(ws)

    # Global centering for u_zod_summer
    g_mu = np.mean([vec18_s(ws) for ws in all_fol_ws.values()], axis=0)
    fol_zscore = {f: float(np.dot(vec18_s(ws) - g_mu, u_zod_summer)) for f, ws in all_fol_ws.items()}

    # Build Zodiac Summer vs Winter vocabulary sets at 3 levels:
    # (1) raw_word, (2) peeled_stem (all), (3) peeled_stem_non_top20 (content stems)
    def build_sets(s_tokens: list[str], w_tokens: list[str], exclude_set: set | None = None):
        cs = Counter(t for t in s_tokens if not exclude_set or t not in exclude_set)
        cw = Counter(t for t in w_tokens if not exclude_set or t not in exclude_set)
        s_excl = {t for t in cs if t not in cw}
        w_excl = {t for t in cw if t not in cs}
        # Continuous log-odds across all attested Zodiac types
        ns, nw = sum(cs.values()), sum(cw.values())
        all_t = set(cs) | set(cw)
        lodds = {t: float(np.log((cs[t] + 0.5) / (ns + 1.0) / ((cw[t] + 0.5) / (nw + 1.0)))) for t in all_t}
        return {"cs": cs, "cw": cw, "s_excl": s_excl, "w_excl": w_excl, "lodds": lodds}

    def peel_no_ae(w: str) -> str:
        st = peel(w)
        sk = re.sub(r"[ae]", "", st)
        return sk if sk else "<VOWEL_ONLY>"

    top20_sk = {s for s, _ in Counter(peel_no_ae(w) for w in all_p_ws).most_common(15)} | {"<VOWEL_ONLY>"}

    zod_s_stem = [peel(w) for w in zod_s_raw]
    zod_w_stem = [peel(w) for w in zod_w_raw]
    zod_s_noae = [peel_no_ae(w) for w in zod_s_raw]
    zod_w_noae = [peel_no_ae(w) for w in zod_w_raw]
    pharma_lbl_stem = [peel(w) for w in pharma_lbl_raw]

    levels = {
        "raw_word": (build_sets(zod_s_raw, zod_w_raw), lambda w: w, None),
        "peeled_stem": (build_sets(zod_s_stem, zod_w_stem), peel, None),
        "peeled_stem_content_no_top20": (build_sets(zod_s_stem, zod_w_stem, top20_stems), peel, top20_stems),
        "consonant_skeleton_no_ae": (build_sets(zod_s_noae, zod_w_noae, top20_sk), peel_no_ae, top20_sk),
    }

    print(
        f"  Zodiac @L tokens: Summer={len(zod_s_raw)} (raw types={len(set(zod_s_raw))}, stems={len(set(zod_s_stem))}) | "
        f"Winter={len(zod_w_raw)} (raw types={len(set(zod_w_raw))}, stems={len(set(zod_w_stem))})"
    )
    print(
        f"  Exclusive Zodiac vocab: RAW S={len(levels['raw_word'][0]['s_excl'])}/W={len(levels['raw_word'][0]['w_excl'])} | "
        f"STEM S={len(levels['peeled_stem'][0]['s_excl'])}/W={len(levels['peeled_stem'][0]['w_excl'])} | "
        f"CONTENT_STEM S={len(levels['peeled_stem_content_no_top20'][0]['s_excl'])}/W={len(levels['peeled_stem_content_no_top20'][0]['w_excl'])}"
    )

    # 3. Test transfer into Stars_Q20, Herbal_B, Balneo_Q13, and Pooled Currier B
    sec_fol_ws["CurrierB_Pooled"] = {}
    for sname in ("Stars_Q20", "Herbal_B", "Balneo_Q13"):
        sec_fol_ws["CurrierB_Pooled"].update(sec_fol_ws[sname])

    rng = np.random.default_rng(1080)
    n_perm = 5000
    part_a = {}

    for lvl_name, (zset, xform, excl) in levels.items():
        part_a[lvl_name] = {}
        s_excl, w_excl, z_lodds = zset["s_excl"], zset["w_excl"], zset["lodds"]
        for sname in ("Stars_Q20", "Herbal_B", "Balneo_Q13", "CurrierB_Pooled"):
            fdict = sec_fol_ws[sname]
            fols = sorted(fdict.keys())
            zscores = np.array([fol_zscore[f] for f in fols])
            med_z = float(np.median(zscores))
            is_sum_fol = zscores >= med_z  # Summer-mode vs Winter-mode folios

            # Per-folio counts of Zodiac-Summer-exclusive vs Zodiac-Winter-exclusive tokens
            fol_s_cnt = np.zeros(len(fols), dtype=float)
            fol_w_cnt = np.zeros(len(fols), dtype=float)
            fol_tot = np.zeros(len(fols), dtype=float)
            fol_mean_zlodds = np.zeros(len(fols), dtype=float)
            sum_body_c, win_body_c = Counter(), Counter()

            for i, f in enumerate(fols):
                toks = [xform(w) for w in fdict[f]]
                if excl:
                    toks = [t for t in toks if t not in excl]
                fol_tot[i] = max(len(toks), 1)
                sc = sum(1 for t in toks if t in s_excl)
                wc = sum(1 for t in toks if t in w_excl)
                fol_s_cnt[i] = sc
                fol_w_cnt[i] = wc
                # Mean Zodiac log-odds among matched Zodiac types on this folio
                zvals = [z_lodds[t] for t in toks if t in z_lodds]
                fol_mean_zlodds[i] = float(np.mean(zvals)) if zvals else 0.0
                if is_sum_fol[i]:
                    sum_body_c.update(toks)
                else:
                    win_body_c.update(toks)

            # 2x2 contingency table: [S_excl in Summer_fol, S_excl in Winter_fol; W_excl in Summer_fol, W_excl in Winter_fol]
            a = int(fol_s_cnt[is_sum_fol].sum())
            b = int(fol_s_cnt[~is_sum_fol].sum())
            c = int(fol_w_cnt[is_sum_fol].sum())
            d = int(fol_w_cnt[~is_sum_fol].sum())
            odds_r, p_fisher = fisher_exact([[a, b], [c, d]], alternative="greater")

            # Folio-level polarization score: (s_rate - w_rate) / (s_rate + w_rate) OR direct correlation with zscores
            fol_bias = (fol_s_cnt - fol_w_cnt) / np.maximum(fol_s_cnt + fol_w_cnt, 1.0)
            r_fol, p_fol_param = pearsonr(fol_bias, zscores) if np.std(fol_bias) > 1e-12 else (0.0, 1.0)
            r_lodds_fol, p_lodds_param = pearsonr(fol_mean_zlodds, zscores) if np.std(fol_mean_zlodds) > 1e-12 else (0.0, 1.0)

            # Folio-level 5,000x permutation test for (1) r(fol_bias, zscores) and (2) r(fol_mean_zlodds, zscores)
            z_c = zscores - zscores.mean()
            z_n = float(np.linalg.norm(z_c)) + 1e-12
            fb_c = fol_bias - fol_bias.mean()
            fb_n = float(np.linalg.norm(fb_c)) + 1e-12
            fl_c = fol_mean_zlodds - fol_mean_zlodds.mean()
            fl_n = float(np.linalg.norm(fl_c)) + 1e-12

            ge_b, ge_l = 0, 0
            for _ in range(n_perm):
                zp = rng.permutation(z_c)
                if float(np.dot(fb_c, zp) / (fb_n * z_n)) >= r_fol - 1e-15:
                    ge_b += 1
                if float(np.dot(fl_c, zp) / (fl_n * z_n)) >= r_lodds_fol - 1e-15:
                    ge_l += 1
            p_perm_bias = (ge_b + 1) / (n_perm + 1)
            p_perm_lodds = (ge_l + 1) / (n_perm + 1)

            # Type-level correlation across shared types (attested >= 1 in Zodiac and >= 3 in this Currier B section)
            ns_b, nw_b = sum(sum_body_c.values()), sum(win_body_c.values())
            shared_types = [t for t in z_lodds if (sum_body_c[t] + win_body_c[t]) >= 3]
            if len(shared_types) >= 8:
                zv = [z_lodds[t] for t in shared_types]
                bv = [float(np.log((sum_body_c[t] + 0.5) / (ns_b + 1.0) / ((win_body_c[t] + 0.5) / (nw_b + 1.0)))) for t in shared_types]
                rho_type, p_type = spearmanr(zv, bv)
            else:
                rho_type, p_type = 0.0, 1.0

            rec = {
                "n_folios": len(fols),
                "n_sum_folios": int(is_sum_fol.sum()),
                "n_win_folios": int((~is_sum_fol).sum()),
                "table_2x2_S_in_Sum_Win_vs_W_in_Sum_Win": [[a, b], [c, d]],
                "odds_ratio": round(float(odds_r), 3) if np.isfinite(odds_r) else None,
                "p_fisher_gt": float(f"{p_fisher:.4e}"),
                "folio_excl_bias_r": round(float(r_fol), 4),
                "p_folio_perm_excl_bias": float(f"{p_perm_bias:.4e}"),
                "folio_mean_zlodds_r": round(float(r_lodds_fol), 4),
                "p_folio_perm_zlodds": float(f"{p_perm_lodds:.4e}"),
                "n_shared_types_ge3": len(shared_types),
                "type_lodds_spearman_rho": round(float(rho_type), 4),
                "type_lodds_spearman_p": float(f"{p_type:.4e}"),
            }
            part_a[lvl_name][sname] = rec
            print(
                f"  [{lvl_name:28s} | {sname:15s}] 2x2=[[{a},{b}],[{c},{d}]] OR={rec['odds_ratio']} (Fisher p={p_fisher:.2e}) | "
                f"fol_bias r={r_fol:+.3f} (perm p={p_perm_bias:.4f}) | fol_zlodds r={r_lodds_fol:+.3f} (perm p={p_perm_lodds:.4f}) | "
                f"type rho={rho_type:+.3f} (n={len(shared_types)}, p={p_type:.3e})"
            )

    # 4. Part B: Pharma label vocabulary (@Lf/@Lc) -> Zodiac Summer/Winter & Currier B Summer/Winter
    part_b = {}
    for lvl_name, (zset, xform, excl) in levels.items():
        p_toks = [xform(w) for w in pharma_lbl_raw]
        if excl:
            p_toks = [t for t in p_toks if t not in excl]
        p_types = set(p_toks)
        # Overlap with Zodiac Summer-excl vs Winter-excl
        ov_s = len(p_types & zset["s_excl"])
        ov_w = len(p_types & zset["w_excl"])
        n_se, n_we = len(zset["s_excl"]), len(zset["w_excl"])
        or_pz, p_pz = fisher_exact([[ov_s, n_se - ov_s], [ov_w, n_we - ov_w]])

        # Folio-level correlation of Pharma-label-type token rate vs u_zod_summer in Currier B sections
        sec_p = {}
        for sname in ("Stars_Q20", "Herbal_B", "Balneo_Q13", "CurrierB_Pooled"):
            fdict = sec_fol_ws[sname]
            fols = sorted(fdict.keys())
            zscores = np.array([fol_zscore[f] for f in fols])
            rates = []
            for f in fols:
                toks = [xform(w) for w in fdict[f]]
                if excl:
                    toks = [t for t in toks if t not in excl]
                rates.append(sum(1 for t in toks if t in p_types) / max(len(toks), 1))
            rates = np.array(rates)
            r_p, _ = pearsonr(rates, zscores) if np.std(rates) > 1e-12 else (0.0, 1.0)
            zc = zscores - zscores.mean(); rc = rates - rates.mean()
            dn = (np.linalg.norm(zc) * np.linalg.norm(rc)) + 1e-12
            ge = sum(1 for _ in range(n_perm) if abs(float(np.dot(rc, rng.permutation(zc)) / dn)) >= abs(r_p) - 1e-15)
            sec_p[sname] = {"r": round(float(r_p), 4), "p_perm_2sided": float(f"{(ge + 1) / (n_perm + 1):.4e}"), "mean_rate": round(float(rates.mean()), 4)}

        part_b[lvl_name] = {
            "n_pharma_label_tokens": len(p_toks),
            "n_pharma_label_types": len(p_types),
            "overlap_zod_summer_excl": f"{ov_s}/{n_se}",
            "overlap_zod_winter_excl": f"{ov_w}/{n_we}",
            "odds_ratio_summer_vs_winter": round(float(or_pz), 3) if np.isfinite(or_pz) else None,
            "p_fisher_2sided": float(f"{p_pz:.4e}"),
            "currierB_folio_rate_vs_zodiac_axis": sec_p,
        }
        print(
            f"  [Part B Pharma->Zod/B {lvl_name:28s}] P_types={len(p_types)} | ZodS={ov_s}/{n_se} vs ZodW={ov_w}/{n_we} (OR={part_b[lvl_name]['odds_ratio_summer_vs_winter']}, p={p_pz:.3f}) | "
            f"CurrierB_Pooled r={sec_p['CurrierB_Pooled']['r']:+.3f} (p={sec_p['CurrierB_Pooled']['p_perm_2sided']:.4f})"
        )

    out = {
        "experiment": "Exp1080",
        "title": "Zodiac Summer/Winter Label Vocabulary Transfer to Currier B Body Text & Pharma Labels (Exact Raw Word vs Peeled Stem vs Content Stem)",
        "zodiac_label_counts": {
            "summer_tokens": len(zod_s_raw),
            "winter_tokens": len(zod_w_raw),
            "summer_raw_types": len(set(zod_s_raw)),
            "winter_raw_types": len(set(zod_w_raw)),
            "summer_stem_types": len(set(zod_s_stem)),
            "winter_stem_types": len(set(zod_w_stem)),
            "pharma_label_tokens": len(pharma_lbl_raw),
        },
        "part_a_zodiac_to_currierB": part_a,
        "part_b_pharma_labels": part_b,
    }
    out_path = ROOT / "results/exp1080_zodiac_summer_winter_stem_and_raw_vocab_transfer_to_currierB_and_pharma.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1080()
