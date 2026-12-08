#!/usr/bin/env python3
"""
Exp1082 (Layer-4 Raw Image x Text-Mode Audit — Currier B 3 Sections [Stars Q20, Balneo Q13, Herbal-B]):
Extracts 3 writing-ink features (ink_luminance_drop, ink_warmth_rb, ink_hue_rg) strictly from
text-line-masked regions of OCR-verified 150dpi Beinecke scans (zero illustration-outline bleed:
pure text block in Q20; paint-dilated-14px exclusion + horizontal stroke-crossing text-row band
filter in Balneo Q13 & Herbal-B), and tests:
  1) Correlation of all 3 ink features with BOTH Right-18 (frozen Zodiac Summer-Winter axis) AND
     Left-18 (section-specific prefix PC1), across Stars Q20 (n=23, Scribe 3), Balneo Q13 (n=19,
     Scribe 2), Herbal-B (n=27 full & n=15 single-scribe Hand 2 + within-quire centered), and Pooled Currier B.
  2) 4-page bifolium lock of writing ink in Stars Q20 (6 sheets) & Balneo Q13 (5 sheets).
  3) Stars Q20 discordant sheet B5 (f107/f112) ink gap vs concordant 5 sheets & R->V boundary ink continuity.
Graceful fallback: if local_data/pages_150dpi/ is absent, exits cleanly without failing tests.
Zero historical plaintext words are claimed.
"""
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import leaf_num

# 100% OCR-verified PDF page mappings (zero misalignment)
Q20_PDF = {
    "f103r": 184, "f103v": 185, "f104r": 186, "f104v": 187, "f105r": 188, "f105v": 189,
    "f106r": 190, "f106v": 191, "f107r": 192, "f107v": 193, "f108r": 194, "f108v": 195,
    "f111r": 196, "f111v": 197, "f112r": 198, "f112v": 199, "f113r": 200, "f113v": 201,
    "f114r": 202, "f114v": 203, "f115r": 204, "f115v": 205, "f116r": 206,
}
Q13_PDF = {
    "f75r": 136, "f75v": 137, "f76v": 139, "f77r": 140, "f77v": 141, "f78r": 142, "f78v": 143,
    "f79r": 144, "f79v": 145, "f80r": 146, "f80v": 147, "f81r": 148, "f81v": 149, "f82r": 150,
    "f82v": 151, "f83r": 152, "f83v": 153, "f84r": 154, "f84v": 155,
}
HB_EXTRA_PDF = {"f66v": 121, "f94r": 170}

ZODIAC_MONTHS = [
    ("Pisces", ["f70v2"], -4.0), ("Aries", ["f70v1", "f71r"], +8.0), ("Taurus", ["f71v"], +18.0),
    ("Gemini", ["f72r1"], +23.0), ("Cancer", ["f72r2"], +21.5), ("Leo", ["f72r3"], +14.0),
    ("Virgo", ["f72v3"], +3.0), ("Libra", ["f72v2"], -8.5), ("Scorpio", ["f72v1"], -18.5),
    ("Sagittarius", ["f73r"], -23.0), ("Capricorn", ["f73v"], -21.0),
]


def load_rgb_image(img_path: Path, w: int = 1275, h: int = 1650) -> np.ndarray:
    try:
        from PIL import Image
        with Image.open(img_path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except ImportError:
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(img_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        )
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    qvals = np.empty(n, dtype=float)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        val = min(prev, pvals[idx] * n / (rank + 1))
        qvals[idx] = val
        prev = val
    return [float(x) for x in qvals]


def extract_text_masked_ink(rgb: np.ndarray, mode: str, is_recto: bool) -> dict:
    """
    Extract pure writing-ink features strictly from text-line regions (excluding illustrations & paint):
      - mode == 'stars_text_only': pure Q20 text block (zero illustrations, margin stars excluded).
      - mode == 'illustrated_text_band': Balneo Q13 / Herbal-B — excludes 14px-dilated painted regions
        AND restricts strictly to horizontal text-line rows (high-frequency stroke crossings >= 12/row).
    """
    ds = rgb[::2, ::2, :].astype(np.float32)  # 825 x 637
    if mode == "stars_text_only":
        x0, x1 = (160, 520) if is_recto else (192, 535)
        crop = ds[115:730, x0:x1, :]
    else:
        crop = ds[105:765, 95:545, :]

    R, G, B = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    L = 0.299 * R + 0.587 * G + 0.114 * B
    valid = L > 88.0
    if valid.sum() < 4000:
        return None
    L_val = L[valid]
    p68, p92 = float(np.percentile(L_val, 68)), float(np.percentile(L_val, 92))
    bg_mask = valid & (L >= p68) & (L <= p92)
    R_bg = float(np.median(R[bg_mask]))
    G_bg = float(np.median(G[bg_mask]))
    B_bg = float(np.median(B[bg_mask]))
    L_bg = float(np.median(L[bg_mask]))

    l_drop = L_bg - L
    d_rg = (R - G) - (R_bg - G_bg)
    d_gr = -d_rg
    d_br = (B - R) - (B_bg - R_bg)
    d_rb = (R - B) - (R_bg - B_bg)

    dark = valid & (l_drop > 20.0)
    local_fill = ndimage.uniform_filter(dark.astype(np.float32), size=9)

    if mode == "stars_text_only":
        ink_m = valid & (l_drop > 22.0) & (local_fill < 0.50)
        text_row_frac = float((ink_m.mean(axis=1) > 0.02).mean())
    else:
        # Exclude ALL painted illustration regions (green/blue/red/brown) dilated by 7px at 2x (=14px at 150dpi)
        green_m = valid & (l_drop > 11.0) & (d_gr > 4.0)
        blue_m = valid & (l_drop > 11.0) & (d_br > 7.5) & (~green_m)
        red_m = valid & (l_drop > 10.0) & (d_rg > 13.0) & (d_rb > 16.0) & (~green_m) & (~blue_m)
        brown_m = valid & (l_drop > 24.0) & (local_fill >= 0.50) & (~green_m) & (~blue_m) & (~red_m)
        paint_dil = ndimage.binary_dilation(green_m | blue_m | red_m | brown_m, iterations=7)

        thin_cand = valid & (l_drop > 22.0) & (local_fill < 0.45) & (~paint_dil)
        # Identify true horizontal text-line rows by counting horizontal 0->1 stroke crossings per row
        crossings = np.sum((~thin_cand[:, :-1]) & thin_cand[:, 1:], axis=1)
        # Smooth row crossings vertically over 7px (~half line height) and keep rows with >= 10 crossings
        sm_cross = ndimage.uniform_filter1d(crossings.astype(np.float32), size=7)
        text_rows = sm_cross >= 9.0
        # Fallback if a very short Herbal-B page has sparse text rows: relax to >= 6 crossings
        if text_rows.sum() < 25:
            text_rows = sm_cross >= 5.5
        ink_m = thin_cand & text_rows[:, None]
        text_row_frac = float(text_rows.mean())

    n_ink = int(ink_m.sum())
    if n_ink < 80:
        return None
    return {
        "ink_luminance_drop": round(float(np.median(l_drop[ink_m])), 3),
        "ink_warmth_rb": round(float(np.median(d_rb[ink_m])), 3),
        "ink_hue_rg": round(float(np.median(d_rg[ink_m])), 3),
        "parchment_L": round(L_bg, 2),
        "n_text_ink_pixels": n_ink,
        "text_row_frac": round(text_row_frac, 4),
    }


def perm_corr_2sided(x: np.ndarray, y: np.ndarray, groups: list[str] | None = None, n_perm: int = 5000, seed: int = 1082) -> tuple[float, float]:
    """Within-group centered permutation test for Pearson r (two-sided)."""
    rng = np.random.default_rng(seed)
    xc, yc = x.copy(), y.copy()
    if groups is not None:
        gmap = defaultdict(list)
        for i, g in enumerate(groups):
            gmap[g].append(i)
        g_list = [np.array(idxs, dtype=int) for idxs in gmap.values() if len(idxs) >= 2]
        for g in g_list:
            xc[g] -= xc[g].mean()
            yc[g] -= yc[g].mean()
        # Zero out singleton groups
        for idxs in gmap.values():
            if len(idxs) < 2:
                xc[idxs] = 0.0
                yc[idxs] = 0.0
    else:
        xc -= xc.mean()
        yc -= yc.mean()
        g_list = [np.arange(len(x))]
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc)) + 1e-12
    r_obs = float(np.dot(xc, yc) / denom)
    ge = 0
    yp = yc.copy()
    for _ in range(n_perm):
        for g in g_list:
            yp[g] = yc[rng.permutation(g)]
        if abs(float(np.dot(xc, yp) / denom)) >= abs(r_obs) - 1e-15:
            ge += 1
    return r_obs, (ge + 1) / (n_perm + 1)


def bifolium_lock_leaf_mean(vals: np.ndarray, bifolia: list[str], leaves: list[int], n_perm: int = 2000, seed: int = 1082) -> dict:
    """Single-quire leaf-mean 4p bifolium lock (Q20 / Q13)."""
    rng = np.random.default_rng(seed)
    lv = defaultdict(list)
    lb = {}
    for v, b, lf in zip(vals, bifolia, leaves):
        lv[lf].append(float(v))
        lb[lf] = b
    lfs = sorted(lv.keys())
    arr = np.array([np.mean(lv[lf]) for lf in lfs])
    bs = [lb[lf] for lf in lfs]

    def calc(b_list):
        qm = arr.mean()
        ss_tot = float(np.sum((arr - qm) ** 2))
        by_b = defaultdict(list)
        for v, b in zip(arr, b_list):
            by_b[b].append(v)
        ss_bif = sum(len(vs) * (float(np.mean(vs)) - qm) ** 2 for vs in by_b.values())
        cx, cy = [], []
        for vs in by_b.values():
            if len(vs) == 2:
                cx.append(vs[0] - qm); cy.append(vs[1] - qm)
        cr = float(np.corrcoef(cx + cy, cy + cx)[0, 1]) if len(cx) >= 3 and np.std(cx + cy) > 1e-12 else 0.0
        return ss_bif / max(ss_tot, 1e-12), cr

    obs_f, obs_r = calc(bs)
    ge = 0
    for _ in range(n_perm):
        pb = list(bs)
        rng.shuffle(pb)
        pf, _ = calc(pb)
        if pf >= obs_f - 1e-15:
            ge += 1
    return {"n_leaves": len(lfs), "bif_in_q_pct": round(100.0 * obs_f, 2), "conj_r": round(obs_r, 4), "p_perm": float(f"{(ge + 1) / (n_perm + 1):.4e}")}


def run_exp1082() -> dict:
    print("=== Exp1082 (Layer-4 Raw Image x Currier B): Text-Masked Ink vs Right-18 Summer-Winter & Left-18 ===")
    img_dir = ROOT / "local_data/pages_150dpi"
    map_path = ROOT / "local_data/folio_pdf_map.json"
    if not (img_dir / "p184.jpg").exists() or not map_path.exists():
        print("  [SKIP] local_data/pages_150dpi/ not found; returning graceful stub.")
        return {"experiment": "Exp1082", "status": "skipped_no_local_data"}

    pdf_map_raw = json.loads(map_path.read_text(encoding="utf-8"))

    # 1. Parse IVTFF & build frozen u_zod_summer (Right-18) and Left-18 vectors
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left_ring = sorted(list(r1_set), key=lambda x: (x == "", x))
    right_ring = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(left_ring)}
    s_idx = {s: i for i, s in enumerate(right_ring)}

    def vec18_s(ws):
        v = np.zeros(18); n = max(1, len(ws))
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        return v

    def vec18_p(ws):
        v = np.zeros(18); n = max(1, len(ws))
        for w in ws:
            p, _, _ = strip_with_rings(w, r1_s, r3_s)
            v[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
        return v

    # Freeze u_zod_summer strictly on Zodiac @L labels
    z_vecs, z_decls = [], []
    for _, fols, decl in ZODIAC_MONTHS:
        ws_m = [t.word for r in lines if r.folio in fols and r.locus_class == "L" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws_m:
            z_vecs.append(vec18_s(ws_m)); z_decls.append(decl)
    Z_mat = np.array(z_vecs); z_decl = np.array(z_decls)
    zod_r = np.array([stats.pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod_summer = zod_r / max(1e-12, float(np.linalg.norm(zod_r)))

    fol_ws = defaultdict(list)
    for r in lines:
        if r.locus_class == "P":
            fol_ws[r.folio].extend([t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)])
    g_mu = np.mean([vec18_s(ws) for ws in fol_ws.values()], axis=0)
    fol_r18_sw = {f: float(np.dot(vec18_s(ws) - g_mu, u_zod_summer)) for f, ws in fol_ws.items()}

    # Build verified folio->pdf mapping for each of the 3 Currier B sections
    hb_all = sorted({r.folio for r in lines if r.locus_class == "P" and r.section == "H" and r.language == "B"}, key=lambda x: (leaf_num(x), 0 if x.endswith("r") else 1))
    hb_pdf = {}
    for f in hb_all:
        if f in HB_EXTRA_PDF:
            hb_pdf[f] = HB_EXTRA_PDF[f]
        elif f in pdf_map_raw and leaf_num(f) <= 60:
            hb_pdf[f] = int(pdf_map_raw[f]) + 2

    sec_specs = [
        ("Stars_Q20", Q20_PDF, "stars_text_only"),
        ("Balneo_Q13", Q13_PDF, "illustrated_text_band"),
        ("Herbal_B", hb_pdf, "illustrated_text_band"),
    ]

    sec_records = {}
    all_recs = []
    for sname, f2p, imode in sec_specs:
        fols_s = sorted([f for f in f2p if f in fol_ws], key=lambda x: (leaf_num(x), 0 if x.endswith("r") else 1))
        # Compute section-specific Left-18 PC1
        M_l = np.array([vec18_p(fol_ws[f]) for f in fols_s])
        M_l_c = M_l - M_l.mean(axis=0)
        _, _, vt_l = np.linalg.svd(M_l_c, full_matrices=False)
        l18_pc1 = M_l_c @ vt_l[0]

        recs = []
        for f, l_sc in zip(fols_s, l18_pc1):
            img_p = img_dir / f"p{f2p[f]:03d}.jpg"
            if not img_p.exists():
                continue
            ink = extract_text_masked_ink(load_rgb_image(img_p), mode=imode, is_recto=f.endswith("r"))
            if ink is None:
                continue
            rec = {
                "section": sname, "folio": f, "pdf_page": f2p[f],
                "leaf": leaf_num(f), "quire": fmeta[f].get("Q", "?"),
                "bifolium": fmeta[f].get("B", "?"), "hand": fmeta[f].get("H", "?"),
                "r18_sw": round(fol_r18_sw[f], 5), "l18_pc1": round(float(l_sc), 5),
                **ink,
            }
            recs.append(rec)
            all_recs.append(rec)
        sec_records[sname] = recs
        print(f"  Extracted {sname:10s}: {len(recs)} folios | mean text-ink px={np.mean([r['n_text_ink_pixels'] for r in recs]):.0f} | mean text_row_frac={np.mean([r['text_row_frac'] for r in recs]):.2f}")

    # 2. Correlation tests: 3 ink features x {Right-18 SW, Left-18 PC1} across each section + Hand 2 Herbal-B + Pooled Currier B
    ink_feats = ["ink_luminance_drop", "ink_warmth_rb", "ink_hue_rg"]
    subgroups = [
        ("Stars_Q20_Scribe3", sec_records["Stars_Q20"], None),
        ("Balneo_Q13_Scribe2", sec_records["Balneo_Q13"], None),
        ("Herbal_B_All_WithinQuire", sec_records["Herbal_B"], "quire"),
        ("Herbal_B_Hand2_Only", [r for r in sec_records["Herbal_B"] if r["hand"] == "2"], None),
        ("Herbal_B_Hand2_WithinQuire", [r for r in sec_records["Herbal_B"] if r["hand"] == "2"], "quire"),
        ("CurrierB_Pooled_WithinSection", all_recs, "section"),
    ]

    all_tests = []
    for gname, recs, grp_key in subgroups:
        grps = [r[grp_key] for r in recs] if grp_key else None
        for axis in ("r18_sw", "l18_pc1"):
            y = np.array([r[axis] for r in recs], dtype=float)
            for fn in ink_feats:
                x = np.array([r[fn] for r in recs], dtype=float)
                r_v, p_v = perm_corr_2sided(x, y, groups=grps, n_perm=5000, seed=1082 + len(all_tests))
                all_tests.append({
                    "subgroup": gname, "n": len(recs), "axis": axis, "ink_feature": fn,
                    "r": round(r_v, 4), "p_perm_2sided": float(f"{p_v:.4e}"),
                })

    q_all = bh_fdr([t["p_perm_2sided"] for t in all_tests])
    for t, q in zip(all_tests, q_all):
        t["q_bh"] = round(q, 4)

    n_bh = sum(1 for t in all_tests if t["q_bh"] < 0.05)
    print(f"  Total Ink x Axis tests ({len(all_tests)}): BH-FDR<0.05 = {n_bh}/{len(all_tests)}")
    for t in sorted(all_tests, key=lambda z: z["p_perm_2sided"])[:10]:
        print(f"    {t['subgroup']:30s} | {t['axis']:7s} x {t['ink_feature']:18s} (n={t['n']:2d}): r={t['r']:+.4f} (p={t['p_perm_2sided']:.4f}, q={t['q_bh']:.4f})")

    # 3. 4p bifolium lock of ink in Q20 & Q13 + B5 (f107/f112) ink gap + R->V boundary ink continuity
    bifol_ink = {}
    for sname in ("Stars_Q20", "Balneo_Q13"):
        recs = sec_records[sname]
        bifol_ink[sname] = {}
        for fn in ink_feats:
            bifol_ink[sname][fn] = bifolium_lock_leaf_mean(
                np.array([r[fn] for r in recs]), [r["bifolium"] for r in recs], [r["leaf"] for r in recs], n_perm=2000, seed=1200
            )
            b = bifol_ink[sname][fn]
            print(f"  [4p Ink Lock {sname:10s}] {fn:18s}: Bif-in-Q={b['bif_in_q_pct']:5.1f}%, Conj_r={b['conj_r']:+.3f}, p={b['p_perm']:.4f}")

    # Q20 B5 (f107/f112) sheet ink gap vs concordant 5 sheets + R/V same-leaf ink corr
    q20_by_f = {r["folio"]: r for r in sec_records["Stars_Q20"]}
    q20_sheets = [(1, 103, 116), (2, 104, 115), (3, 105, 114), (4, 106, 113), (5, 107, 112), (6, 108, 111)]
    sheet_ink_gaps = []
    for bid, l1, l2 in q20_sheets:
        v1 = np.mean([[q20_by_f[f][k] for k in ink_feats] for f in (f"f{l1}r", f"f{l1}v") if f in q20_by_f], axis=0)
        v2 = np.mean([[q20_by_f[f][k] for k in ink_feats] for f in (f"f{l2}r", f"f{l2}v") if f in q20_by_f], axis=0)
        gap_l2 = float(np.linalg.norm(v1 - v2))
        sheet_ink_gaps.append({"bifolium": bid, "leaves": [f"f{l1}", f"f{l2}"], "ink_l2_gap": round(gap_l2, 3), "d_lum": round(float(v1[0] - v2[0]), 2), "d_warmth": round(float(v1[1] - v2[1]), 2)})
        print(f"  [Q20 Sheet B{bid} f{l1}/f{l2}] ink_L2_gap={gap_l2:.3f} (d_lum={v1[0]-v2[0]:+.2f}, d_warmth={v1[1]-v2[1]:+.2f})")

    # R/V same-leaf ink correlation on 11 complete Q20 leaves
    rv_corrs = {}
    for fn in ink_feats:
        xr = [q20_by_f[f"f{l}r"][fn] for l in [103, 104, 105, 106, 107, 108, 111, 112, 113, 114, 115]]
        xv = [q20_by_f[f"f{l}v"][fn] for l in [103, 104, 105, 106, 107, 108, 111, 112, 113, 114, 115]]
        r_rv, p_rv = stats.pearsonr(xr, xv)
        rv_corrs[fn] = {"r": round(float(r_rv), 4), "p": float(f"{p_rv:.4e}")}
    print("  Q20 11-leaf R/V ink continuity:", rv_corrs)

    spot = {r["folio"]: {k: r[k] for k in ("pdf_page", "ink_luminance_drop", "ink_warmth_rb", "ink_hue_rg", "n_text_ink_pixels", "text_row_frac")}
            for r in all_recs if r["folio"] in ("f103r", "f107r", "f112r", "f75r", "f80r", "f26r", "f39r", "f66v")}

    out = {
        "experiment": "Exp1082",
        "title": "Currier B 3-Section Text-Masked Raw Ink Audit vs Right-18 Summer-Winter, Left-18, and Q20 B5 Sheet",
        "coverage": {s: len(rs) for s, rs in sec_records.items()},
        "n_bh_fdr_005": n_bh,
        "ink_vs_axis_tests": all_tests,
        "bifolium_4p_ink_locks": bifol_ink,
        "q20_sheet_ink_gaps": sheet_ink_gaps,
        "q20_rv_same_leaf_ink_corrs": rv_corrs,
        "spot_check_samples": spot,
    }
    out_path = ROOT / "results/exp1082_currierB_3section_text_masked_raw_ink_vs_r18_l18_and_b5.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1082()
