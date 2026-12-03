#!/usr/bin/env python3
"""
Project GHOST CODEX Extractor (`Exp186`):
Builds the full 164-leaf shift-tolerant (+/-2px), directed (A->B vs B->A) mirror-offset
contact network across all `(verso, recto)` pairs in Yale Beinecke MS 408.

Saves compact contact-network summary & top/bottom anomalies to
`data/ms408_ghost_codex_network_v790.json` so `exp186` runs deterministically without the PDF.
"""
import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from extract_ms408_visual_descriptors import build_verified_single_leaf_scan_table
from extract_ms408_line_margins_and_dinov2 import PROSE_ONLY_SINGLE_LEAF_SCANS
from extract_stratigraphy_features import _extract_page_maps


def _shift_corr_matrix(src_list: list[np.ndarray], sub_flip_list: list[np.ndarray]) -> np.ndarray:
    """
    Fast vectorized max mirror-offset correlation over 5x5 shifts (dy, dx in {-2..+2})
    between all N_v source maps and all N_r horizontally-flipped subtle stain maps.
    """
    Nv = len(src_list)
    Nr = len(sub_flip_list)
    H, W = src_list[0].shape
    # Center interior crop (4..H-4, 4..W-4) for fast shift-invariant dot product
    A = np.stack([m[2:H - 2, 2:W - 2].ravel() for m in src_list], axis=0).astype(np.float32)
    A -= A.mean(axis=1, keepdims=True)
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-6)

    best = np.full((Nv, Nr), -1.0, dtype=np.float32)
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            B = np.stack([m[2 + dy:H - 2 + dy, 2 + dx:W - 2 + dx].ravel() for m in sub_flip_list], axis=0).astype(np.float32)
            B -= B.mean(axis=1, keepdims=True)
            B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-6)
            C = A @ B.T
            best = np.maximum(best, C)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", default=str(ROOT / "data/ms408_ghost_codex_network_v790.json"))
    args = ap.parse_args()

    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    raw = Path(args.pdf).read_bytes()
    pdf_sha256 = hashlib.sha256(raw).hexdigest()

    sois = [m.start() for m in re.finditer(b"\xff\xd8\xff", raw)]
    streams = []
    for idx, s in enumerate(sois):
        lim = sois[idx + 1] if idx + 1 < len(sois) else len(raw)
        e = raw.rfind(b"\xff\xd9", s, lim)
        if e > s and (e + 2 - s) > 20000:
            streams.append(raw[s:e + 2])
    assert len(streams) == 213

    seen = set()
    table = [{"folio": "f1r", "scan_stream_1based": 3, "group": "Prose_Only"}]
    seen.add("f1r")
    for row in build_verified_single_leaf_scan_table(fmeta):
        if row["folio"] not in seen:
            table.append(row); seen.add(row["folio"])
    for fol, sno in PROSE_ONLY_SINGLE_LEAF_SCANS:
        if fol not in seen:
            table.append({"folio": fol, "scan_stream_1based": sno, "group": "Prose_Only"}); seen.add(fol)

    versos, rectos = [], []
    for row in table:
        fol = row["folio"]
        m = re.match(r"^f(\d+)([rv])$", fol)
        if not m:
            continue
        num, side = int(m.group(1)), m.group(2)
        im = Image.open(io.BytesIO(streams[row["scan_stream_1based"] - 1])).convert("RGB")
        sm, sub, _ = _extract_page_maps(np.asarray(im, dtype=np.uint8))
        rec = {
            "folio": fol, "num": num, "quire": fmeta.get(fol, {}).get("Q", "?"),
            "section": fmeta.get(fol, {}).get("I", "?"), "lang": fmeta.get(fol, {}).get("L", "?"),
            "src": sm, "sub_flip": sub[:, ::-1], "src_flip": sm[:, ::-1], "sub": sub,
        }
        (versos if side == "v" else rectos).append(rec)

    versos.sort(key=lambda r: r["num"])
    rectos.sort(key=lambda r: r["num"])

    # Directed shift-tolerant contact matrices:
    # C_v2r[i, j]: verso i ink/paint -> flipped recto j subtle stain
    # C_r2v[i, j]: recto j ink/paint -> flipped verso i subtle stain
    C_v2r = _shift_corr_matrix([v["src"] for v in versos], [r["sub_flip"] for r in rectos])
    C_r2v = _shift_corr_matrix([r["src"] for r in rectos], [v["sub_flip"] for v in versos]).T
    C_sym = 0.5 * (C_v2r + C_r2v)

    out = {
        "source_pdf_sha256": pdf_sha256,
        "n_versos": len(versos),
        "n_rectos": len(rectos),
        "versos": [{k: v[k] for k in ("folio", "num", "quire", "section", "lang")} for v in versos],
        "rectos": [{k: r[k] for k in ("folio", "num", "quire", "section", "lang")} for r in rectos],
        "C_v2r": [[round(float(x), 4) for x in row] for row in C_v2r],
        "C_r2v": [[round(float(x), 4) for x in row] for row in C_r2v],
        "C_sym": [[round(float(x), 4) for x in row] for row in C_sym],
    }
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"GHOST CODEX matrix extracted: {len(versos)}x{len(rectos)} pairs -> {args.out} ({Path(args.out).stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
