#!/usr/bin/env python3
"""
Exp1108 (Untapped Raw-Image Spatial Localization Audit — Balneological Q13 All 20 Pages
p134-p153 OCR-Verified Individual @Ln Nymph Label Coordinates, Visual Zones & Local Prose Echo):
Moves beyond Exp1090's whole-page averages to individual @Ln nymph label spatial extraction
across all 20 Q13 Balneological pages (f75r-f84v, OCR-verified 0/20 mismatches):
  Part 1 (OCR Verification & Individual @Ln Spatial Coordinate / Visual-Band Extraction):
    Detects green-pool water regions (verdigris chroma mask), prose-block bands, and isolated
    short ink-word components on every @Ln-bearing Q13 page; aligns IVTFF @Ln labels top-to-bottom
    to physical page coordinates (x_norm, y_norm), classifies each label into visual bands
    (Upper_Pool y<0.36 / Middle_Pipe 0.36<=y<0.66 / Lower_Pool y>=0.66), and measures local
    green-pool coverage (within +/-0.08H x +/-0.10W neighborhood) around each label.
  Part 2 (@Ln Linguistics vs Visual Band & Local Green-Pool Presence):
    Tests word length, -m ending rate, Left-18 / Right-18 Summer-Winter score, and a/e-stripped
    / pure consonant skeleton (NoAE, NoAEOYI) JSD across Upper/Middle/Lower bands and Local-Green
    High vs Low (both pooled and within-folio stratified 3,000x permutation).
  Part 3 (@Ln Local Reappearance in Nearest Same-Page @P Paragraph vs Frequency-Matched Baseline):
    Tests whether each @Ln label (raw word AND a/e-stripped consonant skeleton) reappears locally
    in its nearest same-page @P paragraph vs distant same-page paragraphs vs other Q13 pages,
    calibrated against both a 1,000x exact frequency-matched Q13 baseline and a 1,000x cross-folio
    label permutation null.
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import label as cc_label, uniform_filter, uniform_filter1d
from scipy.stats import fisher_exact, kruskal, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1092_raw_image_right_margin_crowding_vs_wlast_and_pre_gap_barrier import (
    crop_parchment_bbox,
    load_rgb_ffmpeg,
)


def strip_no_ae(w: str) -> str:
    return re.sub(r"[ae]", "", w)


def strip_no_aeoyi(w: str) -> str:
    return re.sub(r"[aeoyi]", "", w)


def jsd_counters(c1: Counter, c2: Counter) -> float:
    keys = set(c1.keys()) | set(c2.keys())
    n1, n2 = sum(c1.values()), sum(c2.values())
    if n1 == 0 or n2 == 0:
        return 0.0
    jsd = 0.0
    for k in keys:
        p = c1[k] / n1
        q = c2[k] / n2
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return jsd


def ocr_verify_q13_page(img_dir: Path, fol: str, est_p: int) -> tuple[int | None, str]:
    exp_num = fol[1:]  # e.g. "75r"
    # Known Beinecke header OCR quirk: f77v (p141) prints "77v" as "TIv" with exact Beinecke Image ID 1006213
    for cand in [est_p, est_p - 1, est_p + 1, est_p - 2, est_p + 2, est_p + 3, est_p - 3]:
        fp = img_dir / f"p{cand:03d}.jpg"
        if not fp.exists():
            continue
        cmd = f'ffmpeg -v error -i "{fp}" -vf "crop=iw:160:0:0" -f image2pipe -vcodec png - | tesseract stdin stdout --psm 6 2>/dev/null'
        hdr = subprocess.check_output(cmd, shell=True, text=True).strip()
        first_ln = hdr.splitlines()[0] if hdr else ""
        if re.search(rf"\b{re.escape(exp_num)}\b", first_ln.replace(" ", "")) or exp_num in hdr.replace(" ", ""):
            return cand, first_ln[:40]
        if fol == "f77v" and "1006213" in hdr:
            return cand, f"{first_ln[:25]} [ID:1006213]"
    return None, ""


def extract_q13_page_geometry(panel: np.ndarray, n_ln_expected: int) -> dict:
    """
    Extract green-pool mask, prose-band mask, and candidate isolated label ink blobs
    on a single Q13 parchment-cropped RGB image.
    """
    H, W, _ = panel.shape
    R = panel[:, :, 0].astype(float)
    G = panel[:, :, 1].astype(float)
    B = panel[:, :, 2].astype(float)
    lum = 0.299 * R + 0.587 * G + 0.114 * B

    # Verdigris green-pool mask (strictly excluding dark brown ink and parchment)
    green_ex = G - 0.5 * (R + B)
    green_mask = (green_ex > 6.5) & (G > R + 3.0) & (lum > 55.0) & (lum < 215.0)
    green_frac_total = float(green_mask.mean())
    green_by_y = [
        round(float(green_mask[:int(0.36 * H), :].mean()), 4),
        round(float(green_mask[int(0.36 * H):int(0.66 * H), :].mean()), 4),
        round(float(green_mask[int(0.66 * H):, :].mean()), 4),
    ]

    # Local background subtraction for dark gall ink
    bg = uniform_filter(lum, size=31)
    ink = (lum > 30.0) & ((bg - lum) > 18.0) & (~green_mask)

    # Identify dense prose rows using horizontal stroke-crossing density (prose has dense
    # vertical pen strokes across the line; illustrations + isolated @Ln labels have far fewer)
    trans = np.abs(np.diff(ink.astype(np.int8), axis=1)).sum(axis=1)
    trans_sm = uniform_filter1d(trans.astype(float), size=15)
    prose_row = trans_sm > 38.0

    # Candidate isolated label blobs outside dense prose rows
    non_prose_ink = ink.copy()
    non_prose_ink[prose_row, :] = False
    # Exclude extreme margins (top 4%, bottom 4%, left/right 4%)
    non_prose_ink[:int(0.04 * H), :] = False
    non_prose_ink[int(0.96 * H):, :] = False
    non_prose_ink[:, :int(0.04 * W)] = False
    non_prose_ink[:, int(0.96 * W):] = False

    # Group characters of a short label word using horizontal closing (window=13px, vertical=5px)
    sm_blob = uniform_filter(non_prose_ink.astype(float), size=(5, 13)) > 0.08
    labeled, n_cc = cc_label(sm_blob)
    blobs = []
    for cid in range(1, n_cc + 1):
        ys, xs = np.where(labeled == cid)
        if len(ys) < 35:
            continue
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        bh, bw = y1 - y0 + 1, x1 - x0 + 1
        aspect = bw / max(bh, 1)
        # Short horizontal label word geometry
        if 8 <= bh <= int(0.055 * H) and 20 <= bw <= int(0.28 * W) and 1.2 <= aspect <= 9.5:
            sub_ink = non_prose_ink[y0:y1 + 1, x0:x1 + 1]
            ink_dens = float(sub_ink.mean())
            if 0.06 <= ink_dens <= 0.55:
                cy = 0.5 * (y0 + y1)
                cx = 0.5 * (x0 + x1)
                # Local green-pool fraction around this label (+/-0.08H x +/-0.10W)
                gy0, gy1 = max(0, int(cy - 0.08 * H)), min(H, int(cy + 0.08 * H))
                gx0, gx1 = max(0, int(cx - 0.10 * W)), min(W, int(cx + 0.10 * W))
                loc_green = float(green_mask[gy0:gy1, gx0:gx1].mean())
                blobs.append({
                    "x_norm": round(cx / W, 4),
                    "y_norm": round(cy / H, 4),
                    "w_px": bw, "h_px": bh,
                    "ink_dens": round(ink_dens, 4),
                    "local_green_frac": round(loc_green, 4),
                    "score": float(sub_ink.sum()),
                })

    blobs.sort(key=lambda b: b["y_norm"])
    return {
        "H": H, "W": W,
        "green_frac_total": round(green_frac_total, 4),
        "green_by_y_bands": green_by_y,
        "prose_row_frac": round(float(prose_row.mean()), 4),
        "n_blobs_detected": len(blobs),
        "blobs": blobs,
    }


def run_exp1108() -> dict:
    print("=== Exp1108 (Balneo Q13 Raw-Image Spatial Localization Audit): All 20 Pages OCR, Individual @Ln Coordinates/Bands & Local Prose Echo ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def v_decomp(w: str):
        pr, st, su = strip_with_rings(w, r1_s, r3_s)
        return (pr or "<NULL>"), (st if st else w), (su or "<NULL>")

    # All 20 Q13 Balneological folios (f75r .. f84v)
    q13_folios = [f"f{n}{s}" for n in range(75, 85) for s in ("r", "v")]
    fmap_path = ROOT / "local_data/folio_pdf_map.json"
    fmap = json.loads(fmap_path.read_text(encoding="utf-8")) if fmap_path.exists() else {}
    img_dir = ROOT / "local_data/pages_150dpi"

    # =========================================================================
    # PART 1: OCR VERIFICATION OF ALL 20 Q13 PAGES + IVTFF @Ln & @P PARSING
    # =========================================================================
    q13_page_map = {}
    ocr_mismatches = 0
    ocr_log = []
    for idx_f, fol in enumerate(q13_folios):
        est_p = fmap.get(fol, 134 + idx_f)
        pdf_p, hdr_txt = ocr_verify_q13_page(img_dir, fol, est_p)
        if pdf_p is None:
            ocr_mismatches += 1
        else:
            q13_page_map[fol] = pdf_p
        ocr_log.append({"folio": fol, "pdf_page": pdf_p, "ocr_header": hdr_txt})
    print(f"\n  [Part 1: Q13 20-Page OCR Verification] verified={len(q13_page_map)}/20 | ocr_mismatches={ocr_mismatches}/20 (PDF pages p{min(q13_page_map.values())}-p{max(q13_page_map.values())})")

    # Parse raw ZL3b-n.txt for Q13 @Ln (nymph labels), @Lt (title/tub labels), and @P paragraphs with exact line indices
    q13_ln_items = defaultdict(list)  # fol -> list of {lno, tag, words, raw_word}
    q13_paras = defaultdict(list)     # fol -> list of {start_lno, end_lno, mid_lno, words}
    q13_all_lno_max = defaultdict(int)

    cur_fol = None
    cur_p = None
    with open(ROOT / "data/ZL3b-n.txt", encoding="utf-8", errors="ignore") as f:
        for raw_ln in f:
            m = re.match(r"<(f(?:7[5-9]|8[0-4])[rv])\.(\d+),([^>]+)>\s+(.*)", raw_ln)
            if not m:
                continue
            fol, lno_s, tag, body = m.groups()
            lno = int(lno_s)
            q13_all_lno_max[fol] = max(q13_all_lno_max[fol], lno)
            # Clean EVA tokens
            body_c = re.sub(r"<[^>]+>", " ", body)
            body_c = re.sub(r"\{[^}]+\}", "", body_c)
            body_c = body_c.replace(",", ".").replace("!", "").replace("*", "").replace("?", "")
            ws = [w for w in re.split(r"[\.\s]+", body_c) if re.match(r"^[a-z]+$", w)]
            if not ws:
                continue
            if "Ln" in tag:
                q13_ln_items[fol].append({"folio": fol, "lno": lno, "tag": tag, "words": ws, "word": ws[0]})
            elif "P" in tag:
                if ("P0" in tag) or (cur_p is None) or (fol != cur_fol) or (lno > cur_p["end_lno"] + 2):
                    if cur_p is not None:
                        cur_p["mid_lno"] = 0.5 * (cur_p["start_lno"] + cur_p["end_lno"])
                        q13_paras[cur_p["folio"]].append(cur_p)
                    cur_p = {"folio": fol, "start_lno": lno, "end_lno": lno, "words": list(ws)}
                    cur_fol = fol
                else:
                    cur_p["end_lno"] = lno
                    cur_p["words"].extend(ws)
    if cur_p is not None:
        cur_p["mid_lno"] = 0.5 * (cur_p["start_lno"] + cur_p["end_lno"])
        q13_paras[cur_p["folio"]].append(cur_p)

    # Extract raw image geometry for all 20 Q13 pages and align @Ln labels on @Ln-bearing folios
    page_geom = {}
    ln_records = []
    for fol in q13_folios:
        pdf_p = q13_page_map.get(fol)
        if pdf_p is None:
            continue
        rgb = load_rgb_ffmpeg(img_dir / f"p{pdf_p:03d}.jpg", target_w=1200)
        panel = crop_parchment_bbox(rgb)
        n_ln = len(q13_ln_items.get(fol, []))
        geom = extract_q13_page_geometry(panel, n_ln)
        page_geom[fol] = {
            "pdf_page": pdf_p,
            "n_ln_ivtff": n_ln,
            "n_blobs_detected": geom["n_blobs_detected"],
            "green_frac_total": geom["green_frac_total"],
            "green_by_y_bands": geom["green_by_y_bands"],
            "prose_row_frac": geom["prose_row_frac"],
        }
        if n_ln == 0:
            continue
        # Align n_ln IVTFF @Ln items (ordered top-to-bottom by lno) to detected blobs (ordered top-to-bottom by y_norm)
        # Use IVTFF normalized vertical position y_iv = lno / max_lno as soft guide to match closest detected blob!
        blobs = geom["blobs"]
        max_lno = max(q13_all_lno_max[fol], 1)
        used = set()
        for item in q13_ln_items[fol]:
            y_iv = item["lno"] / max_lno
            best_b = None
            best_d = 1e9
            for bi, b in enumerate(blobs):
                if bi in used:
                    continue
                d = abs(b["y_norm"] - y_iv)
                if d < best_d:
                    best_d = d
                    best_b = (bi, b)
            if best_b is not None and best_d <= 0.35:
                bi, b = best_b
                used.add(bi)
                yn = b["y_norm"]
                xn = b["x_norm"]
                loc_g = b["local_green_frac"]
                matched_blob = True
            else:
                # Fallback to IVTFF vertical rank on page & sample green pool at that y-band directly
                yn = round(y_iv, 4)
                xn = 0.50
                H = geom["H"]
                R = panel[:, :, 0].astype(float); G = panel[:, :, 1].astype(float); B = panel[:, :, 2].astype(float)
                lum = 0.299 * R + 0.587 * G + 0.114 * B
                gm = ((G - 0.5 * (R + B)) > 6.5) & (G > R + 3.0) & (lum > 55.0) & (lum < 215.0)
                y0, y1 = max(0, int((yn - 0.08) * H)), min(H, int((yn + 0.08) * H))
                loc_g = round(float(gm[y0:y1, :].mean()), 4)
                matched_blob = False

            band = "Upper_Pool" if yn < 0.36 else ("Middle_Pipe" if yn < 0.66 else "Lower_Pool")
            for w in item["words"]:
                pr, st, su = v_decomp(w)
                r_sw = 1.0 if ("a" in su or "i" in su or su in ("r", "ol", "or")) else (-1.0 if ("e" in su or su in ("dy", "y", "ey", "edy")) else 0.0)
                ln_records.append({
                    "folio": fol, "pdf_page": pdf_p, "lno": item["lno"], "tag": item["tag"],
                    "word": w, "word_len": len(w), "ends_m": int(w.endswith("m")),
                    "prefix": pr, "stem": st, "suffix": su, "r18_sw": r_sw,
                    "no_ae": strip_no_ae(w), "no_aeoyi": strip_no_aeoyi(w),
                    "x_norm": xn, "y_norm": yn, "band": band,
                    "local_green_frac": loc_g, "matched_blob": matched_blob,
                })

    n_ln_toks = len(ln_records)
    n_blob_matched = sum(1 for r in ln_records if r["matched_blob"])
    band_counts = Counter(r["band"] for r in ln_records)
    print(f"  [@Ln Spatial Extraction] folios_with_Ln={len(q13_ln_items)} | total @Ln tokens={n_ln_toks} (blob-matched={n_blob_matched}/{n_ln_toks}) | bands={dict(band_counts)}")

    # =========================================================================
    # PART 2: @Ln LINGUISTICS VS VISUAL BAND & LOCAL GREEN-POOL PRESENCE
    # =========================================================================
    rng = np.random.default_rng(1108)
    med_green = float(np.median([r["local_green_frac"] for r in ln_records]))
    for r in ln_records:
        r["green_high"] = int(r["local_green_frac"] > med_green)

    # Metric comparisons across Upper / Middle / Lower bands
    bands_ord = ["Upper_Pool", "Middle_Pipe", "Lower_Pool"]
    band_stats = {}
    for b in bands_ord:
        sub = [r for r in ln_records if r["band"] == b]
        band_stats[b] = {
            "n": len(sub),
            "mean_len": round(float(np.mean([r["word_len"] for r in sub])), 3) if sub else 0.0,
            "m_rate": round(float(np.mean([r["ends_m"] for r in sub])), 4) if sub else 0.0,
            "r18_sw_mean": round(float(np.mean([r["r18_sw"] for r in sub])), 4) if sub else 0.0,
            "local_green_mean": round(float(np.mean([r["local_green_frac"] for r in sub])), 4) if sub else 0.0,
        }

    def kw_test_field(field: str):
        groups = [[r[field] for r in ln_records if r["band"] == b] for b in bands_ord]
        groups = [g for g in groups if len(g) >= 3]
        if len(groups) < 2 or len(set(v for g in groups for v in g)) < 2:
            return {"H": 0.0, "p": 1.0}
        h, p = kruskal(*groups)
        return {"H": round(float(h), 3), "p": float(f"{p:.4e}")}

    def green_mw_test(field: str):
        hi = [r[field] for r in ln_records if r["green_high"] == 1]
        lo = [r[field] for r in ln_records if r["green_high"] == 0]
        if len(hi) < 3 or len(lo) < 3 or len(set(hi + lo)) < 2:
            return {"hi_mean": round(float(np.mean(hi)), 4) if hi else 0.0, "lo_mean": round(float(np.mean(lo)), 4) if lo else 0.0, "p": 1.0}
        _, p = mannwhitneyu(hi, lo, alternative="two-sided")
        return {"hi_mean": round(float(np.mean(hi)), 4), "lo_mean": round(float(np.mean(lo)), 4), "p": float(f"{p:.4e}")}

    # Within-folio stratified 3,000x permutation for character/skeleton JSD (Upper vs Lower, and Green High vs Low)
    def within_folio_jsd_perm(group_fn, char_field: str, n_perm: int = 3000) -> dict:
        by_f = defaultdict(list)
        for r in ln_records:
            g = group_fn(r)
            if g in (0, 1):
                by_f[r["folio"]].append((g, r[char_field]))
        def calc_jsd(pairs_by_f):
            c0, c1 = Counter(), Counter()
            for flist in pairs_by_f.values():
                for g, s in flist:
                    if g == 0:
                        c0.update(s)
                    else:
                        c1.update(s)
            return jsd_counters(c0, c1)

        obs = calc_jsd(by_f)
        nulls = []
        for _ in range(n_perm):
            sh = {}
            for fol, flist in by_f.items():
                gs = [x[0] for x in flist]
                ss = [x[1] for x in flist]
                gp = rng.permutation(gs)
                sh[fol] = list(zip(gp.tolist(), ss))
            nulls.append(calc_jsd(sh))
        nm, ns = float(np.mean(nulls)), float(np.std(nulls)) + 1e-12
        z = (obs - nm) / ns
        p = (sum(1 for v in nulls if v >= obs - 1e-15) + 1) / (n_perm + 1)
        n0 = sum(1 for fl in by_f.values() for g, _ in fl if g == 0)
        n1 = sum(1 for fl in by_f.values() for g, _ in fl if g == 1)
        return {"n0": n0, "n1": n1, "jsd_obs": round(obs, 5), "jsd_null": round(nm, 5), "z": round(z, 2), "p": float(f"{p:.4e}")}

    p2_band_kw = {
        "word_len": kw_test_field("word_len"),
        "ends_m": kw_test_field("ends_m"),
        "r18_sw": kw_test_field("r18_sw"),
    }
    p2_green_mw = {
        "word_len": green_mw_test("word_len"),
        "ends_m": green_mw_test("ends_m"),
        "r18_sw": green_mw_test("r18_sw"),
    }
    p2_jsd = {
        "Upper_vs_Lower_RawWord": within_folio_jsd_perm(lambda r: 0 if r["band"] == "Upper_Pool" else (1 if r["band"] == "Lower_Pool" else -1), "word"),
        "Upper_vs_Lower_NoAE": within_folio_jsd_perm(lambda r: 0 if r["band"] == "Upper_Pool" else (1 if r["band"] == "Lower_Pool" else -1), "no_ae"),
        "Upper_vs_Lower_NoAEOYI": within_folio_jsd_perm(lambda r: 0 if r["band"] == "Upper_Pool" else (1 if r["band"] == "Lower_Pool" else -1), "no_aeoyi"),
        "GreenHigh_vs_Low_RawWord": within_folio_jsd_perm(lambda r: r["green_high"], "word"),
        "GreenHigh_vs_Low_NoAE": within_folio_jsd_perm(lambda r: r["green_high"], "no_ae"),
        "GreenHigh_vs_Low_NoAEOYI": within_folio_jsd_perm(lambda r: r["green_high"], "no_aeoyi"),
    }

    print("\n  [Part 2: @Ln Linguistics vs Visual Bands & Local Green-Pool Presence]")
    for b, st in band_stats.items():
        print(f"    Band {b:12s} (n={st['n']:2d}): len={st['mean_len']:.3f} -m={st['m_rate']:.4f} R18_SW={st['r18_sw_mean']:+.4f} loc_green={st['local_green_mean']:.4f}")
    print(f"    KW across 3 bands: len p={p2_band_kw['word_len']['p']:.3e} | -m p={p2_band_kw['ends_m']['p']:.3e} | R18_SW p={p2_band_kw['r18_sw']['p']:.3e}")
    print(f"    MW Green High(>{med_green:.4f}) vs Low: len p={p2_green_mw['word_len']['p']:.3e} | -m p={p2_green_mw['ends_m']['p']:.3e} | R18_SW p={p2_green_mw['r18_sw']['p']:.3e}")
    for k, v in p2_jsd.items():
        print(f"    Within-folio JSD [{k:26s} n={v['n0']}/{v['n1']}]: obs={v['jsd_obs']:.5f} null={v['jsd_null']:.5f} z={v['z']:+.2f} p={v['p']:.3e}")

    # =========================================================================
    # PART 3: @Ln LOCAL REAPPEARANCE IN NEAREST SAME-PAGE @P PARAGRAPH
    # =========================================================================
    # Pool all Q13 @P tokens for frequency-matching
    q13_p_all_words = [w for plist in q13_paras.values() for p in plist for w in p["words"]]
    q13_raw_freq = Counter(q13_p_all_words)
    q13_noae_freq = Counter(strip_no_ae(w) for w in q13_p_all_words)

    def freq_bin(c: int) -> int:
        if c == 0:
            return 0
        if c == 1:
            return 1
        if c <= 3:
            return 2
        if c <= 10:
            return 3
        if c <= 30:
            return 4
        return 5

    raw_by_bin = defaultdict(list)
    for w, c in q13_raw_freq.items():
        raw_by_bin[freq_bin(c)].append(w)
    noae_by_bin = defaultdict(list)
    for w, c in q13_noae_freq.items():
        noae_by_bin[freq_bin(c)].append(w)

    def test_local_echo(rep_name: str, token_fn, freq_counter: Counter, pool_by_bin: dict, n_perm: int = 1000) -> dict:
        # For each @Ln token on a folio with >= 1 @P paragraph:
        #   - hit_nearest_para: appears in the nearest @P paragraph on the same folio
        #   - hit_same_page: appears in ANY @P paragraph on the same folio
        #   - hit_distant_same_page: appears in a non-nearest @P paragraph on the same folio (when folio has >=2 paras)
        eval_items = []
        for r in ln_records:
            plist = q13_paras.get(r["folio"], [])
            if not plist:
                continue
            tok = token_fn(r["word"])
            if not tok:
                continue
            # Nearest paragraph by IVTFF line number distance
            dists = [abs(p["mid_lno"] - r["lno"]) for p in plist]
            near_i = int(np.argmin(dists))
            near_set = set(token_fn(w) for w in plist[near_i]["words"])
            page_set = set(token_fn(w) for p in plist for w in p["words"])
            dist_sets = [set(token_fn(w) for w in p["words"]) for i, p in enumerate(plist) if i != near_i]
            eval_items.append({
                "folio": r["folio"], "tok": tok, "fbin": freq_bin(freq_counter[tok]),
                "near_set": near_set, "page_set": page_set, "dist_sets": dist_sets,
            })

        n_ev = len(eval_items)
        obs_near = sum(1 for it in eval_items if it["tok"] in it["near_set"])
        obs_page = sum(1 for it in eval_items if it["tok"] in it["page_set"])
        # Distant same-page mean hit rate per non-nearest paragraph
        multi_items = [it for it in eval_items if it["dist_sets"]]
        obs_near_m = sum(1 for it in multi_items if it["tok"] in it["near_set"])
        obs_dist_m = sum(np.mean([1.0 if it["tok"] in ds else 0.0 for ds in it["dist_sets"]]) for it in multi_items)

        # Baseline 1: 1,000x exact frequency-matched Q13 prose token draw
        fm_near_list, fm_page_list = [], []
        for _ in range(n_perm):
            fn_h = fp_h = 0
            for it in eval_items:
                pool = pool_by_bin.get(it["fbin"])
                if not pool:
                    continue  # fbin == 0 (never in Q13 prose) -> 0 hits
                draw = pool[int(rng.integers(0, len(pool)))]
                if draw in it["near_set"]:
                    fn_h += 1
                if draw in it["page_set"]:
                    fp_h += 1
            fm_near_list.append(fn_h)
            fm_page_list.append(fp_h)

        # Baseline 2: 1,000x cross-folio permutation of @Ln labels across Q13 pages
        all_q13_near_sets = [it["near_set"] for it in eval_items]
        all_q13_page_sets = [it["page_set"] for it in eval_items]
        cf_near_list, cf_page_list = [], []
        for _ in range(n_perm):
            perm = rng.permutation(n_ev)
            cn_h = cp_h = 0
            for i, j in enumerate(perm):
                tk = eval_items[j]["tok"]
                if tk in all_q13_near_sets[i]:
                    cn_h += 1
                if tk in all_q13_page_sets[i]:
                    cp_h += 1
            cf_near_list.append(cn_h)
            cf_page_list.append(cp_h)

        fm_near_m = float(np.mean(fm_near_list))
        fm_page_m = float(np.mean(fm_page_list))
        cf_near_m = float(np.mean(cf_near_list))
        cf_page_m = float(np.mean(cf_page_list))
        p_fm_near = (sum(1 for v in fm_near_list if v >= obs_near) + 1) / (n_perm + 1)
        p_fm_page = (sum(1 for v in fm_page_list if v >= obs_page) + 1) / (n_perm + 1)
        p_cf_near = (sum(1 for v in cf_near_list if v >= obs_near) + 1) / (n_perm + 1)
        p_cf_page = (sum(1 for v in cf_page_list if v >= obs_page) + 1) / (n_perm + 1)

        res = {
            "n_ln_evaluated": n_ev,
            "nearest_para_hits": obs_near,
            "nearest_para_rate": round(obs_near / max(n_ev, 1), 4),
            "freq_matched_nearest_null": round(fm_near_m, 2),
            "freq_matched_nearest_ratio": round(obs_near / max(fm_near_m, 1e-9), 3),
            "p_freq_matched_nearest": float(f"{p_fm_near:.4e}"),
            "cross_folio_nearest_null": round(cf_near_m, 2),
            "cross_folio_nearest_ratio": round(obs_near / max(cf_near_m, 1e-9), 3),
            "p_cross_folio_nearest": float(f"{p_cf_near:.4e}"),
            "same_page_hits": obs_page,
            "same_page_rate": round(obs_page / max(n_ev, 1), 4),
            "freq_matched_page_null": round(fm_page_m, 2),
            "freq_matched_page_ratio": round(obs_page / max(fm_page_m, 1e-9), 3),
            "p_freq_matched_page": float(f"{p_fm_page:.4e}"),
            "cross_folio_page_null": round(cf_page_m, 2),
            "cross_folio_page_ratio": round(obs_page / max(cf_page_m, 1e-9), 3),
            "p_cross_folio_page": float(f"{p_cf_page:.4e}"),
            "multi_para_nearest_rate": round(obs_near_m / max(len(multi_items), 1), 4),
            "multi_para_distant_same_page_rate": round(obs_dist_m / max(len(multi_items), 1), 4),
        }
        print(
            f"    [{rep_name:14s} n={n_ev}] NearestPara={obs_near}/{n_ev} ({res['nearest_para_rate']:.3f}) | "
            f"FreqMatch={fm_near_m:.1f} ({res['freq_matched_nearest_ratio']:.2f}x, p={p_fm_near:.3e}) | "
            f"CrossFol={cf_near_m:.1f} ({res['cross_folio_nearest_ratio']:.2f}x, p={p_cf_near:.3e}) | "
            f"SamePage={obs_page}/{n_ev} ({res['same_page_rate']:.3f}, FM={res['freq_matched_page_ratio']:.2f}x p={p_fm_page:.3e}, CF={res['cross_folio_page_ratio']:.2f}x p={p_cf_page:.3e}) | "
            f"Near vs DistSamePage={res['multi_para_nearest_rate']:.3f} vs {res['multi_para_distant_same_page_rate']:.3f}"
        )
        return res

    print("\n  [Part 3: @Ln Local Reappearance in Nearest Same-Page @P Paragraph vs Baselines]")
    p3_raw = test_local_echo("Raw_Word", lambda w: w, q13_raw_freq, raw_by_bin)
    p3_noae = test_local_echo("NoAE_Skeleton", strip_no_ae, q13_noae_freq, noae_by_bin)

    # Spot-check samples for audit block (4 pages + 6 individual @Ln labels)
    spot_pages = [
        {"folio": fol, **page_geom[fol]}
        for fol in ["f75v", "f80r", "f82r", "f84r"] if fol in page_geom
    ]
    spot_labels = [
        {k: r[k] for k in ["folio", "pdf_page", "lno", "word", "x_norm", "y_norm", "band", "local_green_frac", "matched_blob"]}
        for r in ln_records[:6]
    ]

    out = {
        "experiment": "Exp1108",
        "title": "Balneological Q13 All 20 Pages Raw-Image Spatial Localization of Individual @Ln Nymph Labels, Visual Bands & Local Prose Echo",
        "ocr_mismatches": ocr_mismatches,
        "n_pages_verified": len(q13_page_map),
        "pdf_page_range": [min(q13_page_map.values()), max(q13_page_map.values())],
        "n_ln_tokens": n_ln_toks,
        "n_ln_blob_matched": n_blob_matched,
        "part2_visual_band_and_green_audit": {
            "median_local_green_frac": round(med_green, 4),
            "band_stats": band_stats,
            "kruskal_across_3_bands": p2_band_kw,
            "mw_green_high_vs_low": p2_green_mw,
            "within_folio_jsd_perm": p2_jsd,
        },
        "part3_local_prose_echo": {
            "Raw_Word": p3_raw,
            "NoAE_Skeleton": p3_noae,
        },
        "spot_check_pages": spot_pages,
        "spot_check_labels": spot_labels,
        "ocr_log": ocr_log,
    }
    out_path = ROOT / "results/exp1108_balneo_q13_raw_image_ln_spatial_bands_and_local_echo.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1108()
